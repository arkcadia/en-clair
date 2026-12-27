use std::{
    collections::{HashMap, HashSet},
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use chrono::{SecondsFormat, Utc};
use duckdb::{params_from_iter, types::Value, Connection};
use serde::{Deserialize, Serialize};
use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, Board, CastlingMode, Chess, Color, EnPassantMode,
    FromSetup, Move, Position, Role, Square,
};
use specta::Type;
use tokio::sync::Mutex as AsyncMutex;
use vampirc_uci::{parse_one, uci::ScoreValue, UciMessage};

use crate::{
    chess::{parse_uci_attrs, BestMoves},
    engine::{BaseEngine, EngineOption, GoMode},
    error::Error,
};

use super::{
    classifier::{classify_moment, MomentClassificationInput},
    concepts::extract_position_facts,
    metrics::{classify_severity, detect_phase, white_pov_score_for_player_cp, win_chance},
    store::CoachState,
};

const DEFAULT_REFEREE_DEPTH: u32 = 10;
const DEFAULT_SCENARIO_LIMIT: u32 = 12;
const MAX_SCENARIO_LIMIT: u32 = 40;
const IMPULSIVE_MOVE_THRESHOLD_SEC: f64 = 2.5;
const WATCHED_BIAS_MIN_WC_LOSS: f64 = 15.0;
const SEVERE_BLUNDER_WC_LOSS: f64 = 25.0;
const SOUND_SACRIFICE_WC_LOSS_CEILING: f64 = 8.0;

static SPARRING_SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

const WATCHABLE_BIASES: &[&str] = &[
    "hanging_piece",
    "allowed_mate",
    "prophylaxis_failure",
    "impulsive_move",
    "missed_tactic",
    "bad_trade",
    "missed_mate",
];

// ---------------------------------------------------------------------------
// Public Specta-friendly types (zero u64/i64/usize fields to avoid BigInt)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Type, PartialEq, Eq)]
pub struct MaiaProfile {
    pub is_maia: bool,
    pub detected_elo: Option<u32>,
    pub recommended_go_mode: GoMode,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SparringScenariosRequest {
    pub player_name: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_db: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub category: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub tag_filter: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub limit: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringScenario {
    pub id: String,
    pub category: String,
    pub title: String,
    pub objective: String,
    pub source_moment_id: Option<String>,
    pub start_fen: String,
    pub player_color: String,
    pub eval_start_cp: i32,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub target_tags: Vec<String>,
    pub target_goal_plies: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringScenariosResponse {
    pub scenarios: Vec<SparringScenario>,
    pub recommended_watched_biases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SafetyNetConfig {
    pub enabled: bool,
    #[serde(default)]
    pub watched_biases: Vec<String>,
    #[serde(default = "default_true")]
    pub alert_on_severe_blunder: bool,
}

fn default_true() -> bool {
    true
}

impl Default for SafetyNetConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            watched_biases: vec![
                "hanging_piece".to_string(),
                "allowed_mate".to_string(),
                "prophylaxis_failure".to_string(),
            ],
            alert_on_severe_blunder: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SafetyNetVerdict {
    pub triggered: bool,
    pub matched_biases: Vec<String>,
    pub severity: Option<String>,
    pub warning_title: Option<String>,
    pub warning_message: Option<String>,
    pub focus_squares: Vec<String>,
    pub estimated_win_chance_loss: Option<f64>,
    pub used_referee: bool,
}

impl SafetyNetVerdict {
    pub fn silent(used_referee: bool) -> Self {
        Self {
            triggered: false,
            matched_biases: Vec::new(),
            severity: None,
            warning_title: None,
            warning_message: None,
            focus_squares: Vec::new(),
            estimated_win_chance_loss: None,
            used_referee,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct SparringStartRequest {
    pub player_name: String,
    pub scenario_kind: String,
    pub scenario_title: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_moment_id: Option<String>,
    pub start_fen: String,
    pub player_color: String,
    pub opponent_engine_path: PathBuf,
    pub opponent_engine_name: String,
    #[serde(default)]
    pub opponent_engine_options: Vec<EngineOption>,
    #[serde(default)]
    #[specta(optional)]
    pub opponent_go_mode: Option<GoMode>,
    #[serde(default)]
    #[specta(optional)]
    pub referee_engine_path: Option<PathBuf>,
    #[serde(default)]
    #[specta(optional)]
    pub referee_engine_name: Option<String>,
    #[serde(default)]
    pub referee_engine_options: Vec<EngineOption>,
    #[serde(default)]
    #[specta(optional)]
    pub referee_go_mode: Option<GoMode>,
    #[serde(default)]
    pub safety_net: SafetyNetConfig,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct SparringMoveRequest {
    pub session_id: String,
    pub candidate_uci: String,
    #[serde(default)]
    #[specta(optional)]
    pub move_time_sec: Option<f64>,
    #[serde(default)]
    pub bypass_safety_net: bool,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct SparringFinishRequest {
    pub session_id: String,
    pub action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringSessionSnapshot {
    pub session_id: String,
    pub player_name: String,
    pub scenario_kind: String,
    pub scenario_title: String,
    pub source_moment_id: Option<String>,
    pub start_fen: String,
    pub current_fen: String,
    pub player_color: String,
    pub opponent_engine_name: String,
    pub opponent_is_maia: bool,
    pub opponent_maia_elo: Option<u32>,
    pub referee_engine_name: Option<String>,
    pub watched_biases: Vec<String>,
    pub moves_uci: Vec<String>,
    pub moves_san: Vec<String>,
    pub last_move_uci: Option<String>,
    pub ply_count: u32,
    pub safety_net_triggers: u32,
    pub safety_net_heeded: u32,
    pub safety_net_ignored: u32,
    pub pending_warning: Option<SafetyNetVerdict>,
    pub pending_candidate_uci: Option<String>,
    pub status: String,
    pub result: Option<String>,
    pub termination: Option<String>,
    pub started_at: String,
    pub finished_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringMoveResponse {
    pub status: String,
    pub player_move_san: Option<String>,
    pub opponent_move_uci: Option<String>,
    pub opponent_move_san: Option<String>,
    pub warning: Option<SafetyNetVerdict>,
    pub snapshot: SparringSessionSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringSessionRecord {
    pub id: String,
    pub player_name: String,
    pub scenario_kind: String,
    pub scenario_title: String,
    pub source_moment_id: Option<String>,
    pub start_fen: String,
    pub player_color: String,
    pub opponent_engine_name: String,
    pub opponent_is_maia: bool,
    pub referee_engine_name: Option<String>,
    pub watched_biases: Vec<String>,
    pub moves_uci: Vec<String>,
    pub moves_san: Vec<String>,
    pub ply_count: u32,
    pub safety_net_triggers: u32,
    pub safety_net_heeded: u32,
    pub safety_net_ignored: u32,
    pub result: String,
    pub termination: String,
    pub started_at: String,
    pub finished_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, Type)]
pub struct SparringHistoryStats {
    pub total_sessions: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub total_triggers: u32,
    pub total_heeded: u32,
    pub total_ignored: u32,
    pub heeded_rate_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SparringHistoryResponse {
    pub stats: SparringHistoryStats,
    pub sessions: Vec<SparringSessionRecord>,
}

// ---------------------------------------------------------------------------
// Step 1.2A: Maia Chess Detection
// ---------------------------------------------------------------------------

fn extract_maia_elo_from_text(text: &str) -> Option<u32> {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;

    while let Some(rel_idx) = lower[search_from..].find("maia") {
        let mut cursor = search_from + rel_idx + 4;
        // Skip optional separators like '-', '_', ' ', '.', '/'
        while cursor < bytes.len()
            && matches!(bytes[cursor], b'-' | b'_' | b' ' | b'.' | b'/' | b'\\')
        {
            cursor += 1;
        }
        // Check if followed by 4 ASCII digits representing an Elo (1000..=2600)
        if cursor + 4 <= bytes.len()
            && bytes[cursor..cursor + 4]
                .iter()
                .all(|b| b.is_ascii_digit())
            && (cursor + 4 == bytes.len() || !bytes[cursor + 4].is_ascii_digit())
        {
            if let Ok(elo) = lower[cursor..cursor + 4].parse::<u32>() {
                if (1000..=2600).contains(&elo) {
                    return Some(elo);
                }
            }
        }
        search_from = search_from + rel_idx + 4;
    }

    None
}

/// Detects whether an engine configuration corresponds to Maia Chess (via name, binary path,
/// or `WeightsFile` option) and extracts its target Elo band if present.
pub fn detect_maia_profile(
    engine_name: &str,
    engine_path: &Path,
    options: &[EngineOption],
) -> MaiaProfile {
    let path_str = engine_path.to_string_lossy();
    let mut is_maia = engine_name.to_ascii_lowercase().contains("maia")
        || path_str.to_ascii_lowercase().contains("maia");

    let mut detected_elo = extract_maia_elo_from_text(engine_name)
        .or_else(|| extract_maia_elo_from_text(&path_str));

    for opt in options {
        let opt_name_low = opt.name.trim().to_ascii_lowercase();
        let opt_val_low = opt.value.to_ascii_lowercase();
        if opt_name_low == "weightsfile" || opt_val_low.contains("maia") {
            if opt_val_low.contains("maia") {
                is_maia = true;
                if detected_elo.is_none() {
                    detected_elo = extract_maia_elo_from_text(&opt.value);
                }
            }
        }
    }

    let recommended_go_mode = if is_maia {
        GoMode::Nodes(1)
    } else {
        GoMode::Time(500)
    };

    MaiaProfile {
        is_maia,
        detected_elo,
        recommended_go_mode,
    }
}

// ---------------------------------------------------------------------------
// Step 1.2B: Targeted Scenarios from `coach.duckdb`
// ---------------------------------------------------------------------------

struct RawScenarioRow {
    id: String,
    fen_before: String,
    eval_before_cp: i32,
    severity: String,
    phase: String,
    tactical_tags: Vec<String>,
    player_color: String,
    opening_eco: Option<String>,
    opening_name: Option<String>,
    ply: i32,
}

fn matches_category(row: &RawScenarioRow, category: &str, tag_filter: Option<&str>) -> bool {
    match category {
        "convert_advantage" => row.eval_before_cp >= 200 || row.severity == "missed_win",
        "defend_pressure" => {
            (-300..=-50).contains(&row.eval_before_cp)
                || row.tactical_tags.iter().any(|t| t == "prophylaxis_failure")
        }
        "endgame_drill" => row.phase == "endgame",
        "opening_trap" => row.phase == "opening",
        "bias_focus" => {
            if let Some(tag) = tag_filter {
                row.tactical_tags
                    .iter()
                    .any(|t| t.eq_ignore_ascii_case(tag))
            } else {
                row.tactical_tags
                    .iter()
                    .any(|t| WATCHABLE_BIASES.contains(&t.as_str()))
            }
        }
        _ => false,
    }
}

fn primary_category_for_row(row: &RawScenarioRow) -> &'static str {
    if row.eval_before_cp >= 200 || row.severity == "missed_win" {
        "convert_advantage"
    } else if row.phase == "endgame" {
        "endgame_drill"
    } else if (-300..=-50).contains(&row.eval_before_cp)
        || row.tactical_tags.iter().any(|t| t == "prophylaxis_failure")
    {
        "defend_pressure"
    } else if row.phase == "opening" {
        "opening_trap"
    } else {
        "bias_focus"
    }
}

fn build_scenario_from_row(row: &RawScenarioRow, category: &str) -> SparringScenario {
    let move_num = ((row.ply.max(1) + 1) / 2) as u32;
    let opening_label = match (&row.opening_eco, &row.opening_name) {
        (Some(eco), Some(name)) if !name.is_empty() => format!("{eco} {name}"),
        (_, Some(name)) if !name.is_empty() => name.clone(),
        (Some(eco), _) => eco.clone(),
        _ => "Position de partie".to_string(),
    };

    let (title, objective, target_goal_plies) = match category {
        "convert_advantage" => (
            format!("Convertir l'avantage — {opening_label} (coup {move_num})"),
            "Tu as un net avantage : convertis proprement sans lâcher de contre-jeu ni pièce en prise.".to_string(),
            20,
        ),
        "defend_pressure" => (
            format!("Défendre sous pression — {opening_label} (coup {move_num})"),
            "Position délicate : neutralise les menaces adverses par prophylaxie et stabilise la position.".to_string(),
            16,
        ),
        "endgame_drill" => (
            format!("Technique de finale — {opening_label} (coup {move_num})"),
            "Joue la finale avec précision : active ton roi, surveille les pions passés et évite les gaffes.".to_string(),
            24,
        ),
        "opening_trap" => (
            format!("Sortie d'ouverture — {opening_label} (coup {move_num})"),
            "Franchis le cap de l'ouverture sans tomber dans les pièges tactiques récurrents.".to_string(),
            12,
        ),
        _ => {
            let primary_tag = row
                .tactical_tags
                .first()
                .cloned()
                .unwrap_or_else(|| "vigilance".to_string());
            (
                format!("Focus biais ({primary_tag}) — {opening_label} (coup {move_num})"),
                "Reste attentif à ton biais ciblé et vérifie tes coups avant de les valider.".to_string(),
                16,
            )
        }
    };

    SparringScenario {
        id: format!("scenario:{category}:{}", row.id),
        category: category.to_string(),
        title,
        objective,
        source_moment_id: Some(row.id.clone()),
        start_fen: row.fen_before.clone(),
        player_color: row.player_color.clone(),
        eval_start_cp: row.eval_before_cp,
        opening_eco: row.opening_eco.clone(),
        opening_name: row.opening_name.clone(),
        target_tags: row.tactical_tags.clone(),
        target_goal_plies,
    }
}

/// Queries `critical_moments` + `analyzed_games` in `coach.duckdb` to build targeted
/// thematic sparring scenarios and the player's top 3–4 recommended watched biases.
pub fn list_sparring_scenarios_from_conn(
    conn: &Connection,
    request: &SparringScenariosRequest,
) -> Result<SparringScenariosResponse, Error> {
    let player = request.player_name.trim();
    if player.is_empty() {
        return Ok(SparringScenariosResponse {
            scenarios: Vec::new(),
            recommended_watched_biases: default_recommended_biases(),
        });
    }

    let limit = request
        .limit
        .unwrap_or(DEFAULT_SCENARIO_LIMIT)
        .clamp(1, MAX_SCENARIO_LIMIT) as usize;

    let mut sql = String::from(
        "SELECT
            cm.id,
            cm.fen_before,
            cm.eval_before_cp,
            cm.win_chance_loss,
            cm.severity,
            cm.phase,
            cm.tactical_tags,
            COALESCE(ag.player_color, 'white') AS player_color,
            ag.opening_eco,
            ag.opening_name,
            cm.ply
         FROM critical_moments cm
         LEFT JOIN analyzed_games ag
           ON ag.source_db = cm.source_db
          AND ag.source_game_id = cm.source_game_id
          AND lower(ag.player_name) = lower(cm.player_name)
         WHERE lower(cm.player_name) = lower(?)",
    );

    let mut bind_values: Vec<Value> = vec![Value::Text(player.to_string())];
    if let Some(ref db) = request.source_db {
        if !db.trim().is_empty() {
            sql.push_str(" AND cm.source_db = ?");
            bind_values.push(Value::Text(db.trim().to_string()));
        }
    }
    sql.push_str(" ORDER BY cm.win_chance_loss DESC, cm.id DESC LIMIT 300");

    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params_from_iter(bind_values.iter()))?;

    let mut raw_rows: Vec<RawScenarioRow> = Vec::new();
    let mut bias_loss_totals: HashMap<String, f64> = HashMap::new();

    while let Some(row) = rows.next()? {
        let tags_raw: Option<String> = row.get(6)?;
        let tactical_tags: Vec<String> = tags_raw
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
            .unwrap_or_default();
        let wc_loss: f64 = row.get(3)?;

        for tag in &tactical_tags {
            let low = tag.to_ascii_lowercase();
            if WATCHABLE_BIASES.contains(&low.as_str()) {
                *bias_loss_totals.entry(low).or_insert(0.0) += wc_loss.max(0.0);
            }
        }

        raw_rows.push(RawScenarioRow {
            id: row.get(0)?,
            fen_before: row.get(1)?,
            eval_before_cp: row.get(2)?,
            severity: row.get(4)?,
            phase: row.get(5)?,
            tactical_tags,
            player_color: row.get(7)?,
            opening_eco: row.get(8)?,
            opening_name: row.get(9)?,
            ply: row.get(10)?,
        });
    }

    let mut bias_ranked: Vec<(String, f64)> = bias_loss_totals.into_iter().collect();
    bias_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut recommended_watched_biases: Vec<String> = bias_ranked
        .into_iter()
        .take(4)
        .map(|(tag, _)| tag)
        .collect();
    if recommended_watched_biases.is_empty() {
        recommended_watched_biases = default_recommended_biases();
    }

    let cat_filter = request
        .category
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "all");
    let tag_filter = request
        .tag_filter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut scenarios: Vec<SparringScenario> = Vec::new();
    let mut seen_fens: HashSet<String> = HashSet::new();

    if let Some(cat) = cat_filter {
        for row in &raw_rows {
            if !matches_category(row, cat, tag_filter) {
                continue;
            }
            if let Some(tag) = tag_filter {
                if !row.tactical_tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
                    continue;
                }
            }
            let fen_key = normalize_fen_key(&row.fen_before);
            if !seen_fens.insert(fen_key) {
                continue;
            }
            scenarios.push(build_scenario_from_row(row, cat));
            if scenarios.len() >= limit {
                break;
            }
        }
    } else {
        // Mixed mode: first pick top representatives across categories for diversity,
        // then fill remaining slots by highest win_chance_loss.
        let mut used_ids: HashSet<String> = HashSet::new();
        let categories = [
            "convert_advantage",
            "defend_pressure",
            "endgame_drill",
            "opening_trap",
            "bias_focus",
        ];

        for cat in categories {
            for row in &raw_rows {
                if used_ids.contains(&row.id) {
                    continue;
                }
                if let Some(tag) = tag_filter {
                    if !row.tactical_tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
                        continue;
                    }
                }
                if !matches_category(row, cat, tag_filter) {
                    continue;
                }
                let fen_key = normalize_fen_key(&row.fen_before);
                if !seen_fens.insert(fen_key) {
                    continue;
                }
                used_ids.insert(row.id.clone());
                scenarios.push(build_scenario_from_row(row, cat));
                break;
            }
            if scenarios.len() >= limit {
                break;
            }
        }

        for row in &raw_rows {
            if scenarios.len() >= limit {
                break;
            }
            if used_ids.contains(&row.id) {
                continue;
            }
            if let Some(tag) = tag_filter {
                if !row.tactical_tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
                    continue;
                }
            }
            let fen_key = normalize_fen_key(&row.fen_before);
            if !seen_fens.insert(fen_key) {
                continue;
            }
            let cat = primary_category_for_row(row);
            used_ids.insert(row.id.clone());
            scenarios.push(build_scenario_from_row(row, cat));
        }
    }

    Ok(SparringScenariosResponse {
        scenarios,
        recommended_watched_biases,
    })
}

fn default_recommended_biases() -> Vec<String> {
    vec![
        "hanging_piece".to_string(),
        "allowed_mate".to_string(),
        "prophylaxis_failure".to_string(),
    ]
}

// ---------------------------------------------------------------------------
// Chess helpers for Safety Net & Session Lifecycle
// ---------------------------------------------------------------------------

fn normalize_fen_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

fn invalid_move_err(uci: &str) -> Error {
    std::io::Error::other(format!("Invalid UCI move '{uci}'")).into()
}

fn parse_chess_from_fen(fen_str: &str) -> Result<Chess, Error> {
    let fen: Fen = fen_str.trim().parse()?;
    let setup = fen.as_setup().clone();
    let mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)?;
    Ok(pos)
}

fn parse_player_color(raw: &str) -> Result<Color, Error> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "white" | "w" => Ok(Color::White),
        "black" | "b" => Ok(Color::Black),
        other => Err(Error::InvalidColor(other.to_string())),
    }
}

fn color_to_str(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

fn is_major_or_minor(role: Role) -> bool {
    matches!(
        role,
        Role::Knight | Role::Bishop | Role::Rook | Role::Queen
    )
}

fn is_piece_vulnerable(board: &Board, sq: Square, owner: Color) -> bool {
    if board.color_at(sq) != Some(owner) {
        return false;
    }
    let Some(role) = board.role_at(sq) else {
        return false;
    };
    if !is_major_or_minor(role) {
        return false;
    }

    let occupied = board.occupied();
    let attackers = board.attacks_to(sq, !owner, occupied);
    if attackers.is_empty() {
        return false;
    }
    let defenders = board.attacks_to(sq, owner, occupied);
    if defenders.is_empty() {
        return true;
    }

    let target_val = piece_value(role);
    attackers
        .into_iter()
        .any(|att_sq| board.role_at(att_sq).is_some_and(|r| piece_value(r) < target_val))
}

fn opponent_has_mate_in_one(pos_after: &Chess) -> bool {
    for reply in pos_after.legal_moves() {
        let mut next = pos_after.clone();
        next.play_unchecked(reply);
        if next.is_checkmate() {
            return true;
        }
    }
    false
}

fn detect_layer1_hanging_squares(
    pos_before: &Chess,
    pos_after: &Chess,
    played_move: &Move,
    player: Color,
) -> Vec<Square> {
    let board_before = pos_before.board();
    let board_after = pos_after.board();
    let moved_to = played_move.to();
    let mut squares = Vec::new();

    for sq in board_after.by_color(player) {
        if !is_piece_vulnerable(board_after, sq, player) {
            continue;
        }
        if sq == moved_to || !is_piece_vulnerable(board_before, sq, player) {
            squares.push(sq);
        }
    }
    squares
}

fn detect_layer1_prophylaxis_squares(
    pos_before: &Chess,
    pos_after: &Chess,
    player: Color,
) -> Vec<Square> {
    let board_before = pos_before.board();
    let board_after = pos_after.board();
    let mut ignored_threats = Vec::new();

    for sq in board_before.by_color(player) {
        if !is_piece_vulnerable(board_before, sq, player) {
            continue;
        }
        // Still vulnerable on the same square after player's candidate move?
        if is_piece_vulnerable(board_after, sq, player) {
            // Confirm that at least one legal move in `pos_before` could save this piece.
            let savable = pos_before.legal_moves().into_iter().any(|alt| {
                let mut alt_pos = pos_before.clone();
                alt_pos.play_unchecked(alt);
                if alt.from() == Some(sq) {
                    !is_piece_vulnerable(alt_pos.board(), alt.to(), player)
                } else {
                    !is_piece_vulnerable(alt_pos.board(), sq, player)
                }
            });
            if savable {
                ignored_threats.push(sq);
            }
        }
    }

    ignored_threats
}

// ---------------------------------------------------------------------------
// Decoupled Engine Traits (Mockable in tests with 0 external binaries)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EngineEvalResult {
    pub score_white_pov: ScoreValue,
    pub best_uci: Option<String>,
    pub pv_uci: Vec<String>,
}

pub trait SparringOpponent: Send {
    fn choose_move<'a>(
        &'a mut self,
        start_fen: &'a str,
        moves_uci: &'a [String],
        go_mode: &'a GoMode,
    ) -> Pin<Box<dyn Future<Output = Result<String, Error>> + Send + 'a>>;

    fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;
}

pub trait PositionEvaluator: Send {
    fn evaluate_position<'a>(
        &'a mut self,
        fen: &'a str,
        go_mode: &'a GoMode,
    ) -> Pin<Box<dyn Future<Output = Result<EngineEvalResult, Error>> + Send + 'a>>;

    fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;
}

struct UciSparringOpponent {
    base: BaseEngine,
    last_chess960: Option<bool>,
}

impl UciSparringOpponent {
    async fn spawn(path: PathBuf, options: &[EngineOption]) -> Result<Self, Error> {
        let mut base = BaseEngine::spawn(path).await?;
        base.disable_logging();
        base.init_uci().await?;
        for opt in options {
            if opt.name.trim().is_empty() {
                continue;
            }
            let _ = base.set_option(&opt.name, &opt.value).await;
        }
        base.send("ucinewgame").await?;
        base.send("isready").await?;
        base.wait_for("readyok").await?;
        Ok(Self {
            base,
            last_chess960: None,
        })
    }
}

impl SparringOpponent for UciSparringOpponent {
    fn choose_move<'a>(
        &'a mut self,
        start_fen: &'a str,
        moves_uci: &'a [String],
        go_mode: &'a GoMode,
    ) -> Pin<Box<dyn Future<Output = Result<String, Error>> + Send + 'a>> {
        Box::pin(async move {
            let is_960 = start_fen
                .parse::<Fen>()
                .ok()
                .map(|f| CastlingMode::detect(f.as_setup()).is_chess960())
                .unwrap_or(false);
            if self.last_chess960 != Some(is_960) {
                let _ = self
                    .base
                    .set_option("UCI_Chess960", if is_960 { "true" } else { "false" })
                    .await;
                self.last_chess960 = Some(is_960);
            }
            self.base.set_position(start_fen, moves_uci).await?;
            self.base.go(go_mode).await?;
            self.base.wait_for_bestmove().await
        })
    }

    fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            self.base.terminate().await;
        })
    }
}

struct UciPositionEvaluator {
    base: BaseEngine,
    last_chess960: Option<bool>,
}

impl UciPositionEvaluator {
    async fn spawn(path: PathBuf, options: &[EngineOption]) -> Result<Self, Error> {
        let mut base = BaseEngine::spawn(path).await?;
        base.disable_logging();
        base.init_uci().await?;
        for opt in options {
            if opt.name.trim().is_empty() || opt.name.eq_ignore_ascii_case("multipv") {
                continue;
            }
            let _ = base.set_option(&opt.name, &opt.value).await;
        }
        let _ = base.set_option("MultiPV", 1).await;
        base.send("ucinewgame").await?;
        base.send("isready").await?;
        base.wait_for("readyok").await?;
        Ok(Self {
            base,
            last_chess960: None,
        })
    }
}

impl PositionEvaluator for UciPositionEvaluator {
    fn evaluate_position<'a>(
        &'a mut self,
        fen: &'a str,
        go_mode: &'a GoMode,
    ) -> Pin<Box<dyn Future<Output = Result<EngineEvalResult, Error>> + Send + 'a>> {
        Box::pin(async move {
            let parsed_fen: Fen = fen.parse()?;
            let is_960 = CastlingMode::detect(parsed_fen.as_setup()).is_chess960();
            if self.last_chess960 != Some(is_960) {
                let _ = self
                    .base
                    .set_option("UCI_Chess960", if is_960 { "true" } else { "false" })
                    .await;
                self.last_chess960 = Some(is_960);
            }

            self.base.set_position(fen, &[]).await?;
            self.base.go(go_mode).await?;

            let mut best_line: Option<BestMoves> = None;
            let mut last_depth = 0u32;
            let mut bestmove_uci: Option<String> = None;

            let reader = self
                .base
                .reader_mut()
                .ok_or(Error::EngineDisconnected)?;

            while let Some(line) = reader.next_line().await? {
                match parse_one(&line) {
                    UciMessage::Info(attrs) => {
                        if let Ok(bm) = parse_uci_attrs(attrs, &parsed_fen, &[]) {
                            if bm.score.lower_bound == Some(true)
                                || bm.score.upper_bound == Some(true)
                            {
                                continue;
                            }
                            if bm.multipv == 1 && bm.depth >= last_depth {
                                last_depth = bm.depth;
                                best_line = Some(bm);
                            }
                        }
                    }
                    UciMessage::BestMove { best_move, .. } => {
                        bestmove_uci = Some(best_move.to_string());
                        break;
                    }
                    _ => {}
                }
            }

            let score_white_pov = best_line
                .as_ref()
                .map(|b| b.score.value.clone())
                .unwrap_or(ScoreValue::Cp(0));
            let pv_uci = best_line
                .as_ref()
                .map(|b| b.uci_moves.clone())
                .unwrap_or_default();
            let best_uci = bestmove_uci.or_else(|| pv_uci.first().cloned());

            Ok(EngineEvalResult {
                score_white_pov,
                best_uci,
                pv_uci,
            })
        })
    }

    fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            self.base.terminate().await;
        })
    }
}

fn terminal_white_pov_score(pos: &Chess) -> ScoreValue {
    if pos.is_checkmate() {
        if pos.turn() == Color::White {
            ScoreValue::Mate(-1)
        } else {
            ScoreValue::Mate(1)
        }
    } else {
        ScoreValue::Cp(0)
    }
}

// ---------------------------------------------------------------------------
// Step 1.3: Live 2-Layer Anti-Bias Safety Net (`evaluate_live_safety_net`)
// ---------------------------------------------------------------------------

fn build_warning_copy(
    matched_biases: &[String],
    severe_blunder_only: bool,
    language: &str,
) -> (String, String) {
    let is_en = language.trim().eq_ignore_ascii_case("en");
    let primary = matched_biases.first().map(String::as_str);

    if is_en {
        match primary {
            Some("allowed_mate") => (
                "Safety Net — Checkmate Threat".to_string(),
                "Pause and check your king's safety: this move allows an immediate checkmate threat.".to_string(),
            ),
            Some("hanging_piece") => (
                "Safety Net — Undefended Piece".to_string(),
                "Your watched bias (hanging piece) triggered: double-check whether one of your highlighted pieces is left undefended or under attack.".to_string(),
            ),
            Some("prophylaxis_failure") => (
                "Safety Net — Opponent Threat Ignored".to_string(),
                "Your watched bias (prophylaxis) triggered: your opponent already has a direct threat on the highlighted square(s).".to_string(),
            ),
            Some("impulsive_move") => (
                "Safety Net — Fast Move in a Critical Position".to_string(),
                "You played very quickly in a sharp position. Take a few seconds to verify the highlighted square(s) before committing.".to_string(),
            ),
            Some("bad_trade") => (
                "Safety Net — Unfavorable Trade".to_string(),
                "Your watched bias (bad trade) triggered: re-evaluate the resulting material and piece activity after this exchange.".to_string(),
            ),
            Some("missed_tactic") | Some("missed_mate") => (
                "Safety Net — Tactical Opportunity".to_string(),
                "Pause and scan forcing moves (checks, captures, threats) before finalizing this move.".to_string(),
            ),
            _ if severe_blunder_only => (
                "Safety Net — Major Blunder Alert".to_string(),
                "This move appears to drop significant winning chances. Re-check checks, captures, and undefended pieces on the highlighted square(s).".to_string(),
            ),
            _ => (
                "Safety Net — Double-Check Your Move".to_string(),
                "A watched bias pattern was detected on this move. Take a moment to re-check the highlighted square(s).".to_string(),
            ),
        }
    } else {
        match primary {
            Some("allowed_mate") => (
                "Filet de sécurité — Menace de mat".to_string(),
                "Vérifie la sécurité de ton roi : ce coup laisse une menace de mat immédiate à l'adversaire.".to_string(),
            ),
            Some("hanging_piece") => (
                "Filet de sécurité — Pièce en prise".to_string(),
                "Ton biais surveillé (pièce en prise) s'est déclenché : vérifie si une pièce sur les cases surlignées reste sans défense ou attaquée à perte.".to_string(),
            ),
            Some("prophylaxis_failure") => (
                "Filet de sécurité — Menace adverse ignorée".to_string(),
                "Ton biais surveillé (prophylaxie) s'est déclenché : l'adversaire dispose déjà d'une menace directe sur les cases surlignées.".to_string(),
            ),
            Some("impulsive_move") => (
                "Filet de sécurité — Coup joué très vite".to_string(),
                "Tu as joué très rapidement dans une position tactiquement sensible. Prends quelques secondes pour vérifier les cases surlignées.".to_string(),
            ),
            Some("bad_trade") => (
                "Filet de sécurité — Échange défavorable".to_string(),
                "Ton biais surveillé (mauvais échange) s'est déclenché : réévalue le bilan matériel et l'activité des pièces après cet échange.".to_string(),
            ),
            Some("missed_tactic") | Some("missed_mate") => (
                "Filet de sécurité — Ressource tactique".to_string(),
                "Fais une pause et vérifie les coups forcés (échecs, captures, menaces) avant de valider ce coup.".to_string(),
            ),
            _ if severe_blunder_only => (
                "Filet de sécurité — Risque de gaffe majeure".to_string(),
                "Ce coup semble coûter très cher en chances de gain. Revérifie les échecs, captures et pièces non défendues autour des cases surlignées.".to_string(),
            ),
            _ => (
                "Filet de sécurité — Vérification recommandée".to_string(),
                "Un de tes biais surveillés a été détecté sur ce coup. Prends un instant pour inspecter les cases surlignées.".to_string(),
            ),
        }
    }
}

/// Evaluates a candidate player move through the 2-layer anti-bias safety net:
/// - Layer 1 (0 ms, `shakmaty` only): `allowed_mate`, `hanging_piece`, `prophylaxis_failure`, `impulsive_move`.
/// - Layer 2 (optional referee engine): computes `win_chance_loss`, runs `classify_moment`,
///   suppresses Layer 1 false positives when `win_chance_loss < 8.0` (sound sacrifices), and
///   triggers on watched biases (`>= 15.0%`) or severe blunders (`>= 25.0%`).
/// Strict anti-spoiler: NEVER exposes `best_uci` or `best_san`.
pub async fn evaluate_live_safety_net(
    current_fen: &str,
    candidate_uci: &str,
    player_color: Color,
    ply_index: u32,
    move_time_sec: Option<f64>,
    config: &SafetyNetConfig,
    language: &str,
    mut referee: Option<&mut (dyn PositionEvaluator + '_)>,
    referee_go_mode: &GoMode,
    referee_cache: &mut HashMap<String, EngineEvalResult>,
) -> Result<SafetyNetVerdict, Error> {
    if !config.enabled {
        return Ok(SafetyNetVerdict::silent(false));
    }

    let pos_before = parse_chess_from_fen(current_fen)?;
    if pos_before.turn() != player_color {
        return Ok(SafetyNetVerdict::silent(false));
    }

    let uci = UciMove::from_ascii(candidate_uci.trim().as_bytes())
        .map_err(|_| invalid_move_err(candidate_uci))?;
    let played_move = uci
        .to_move(&pos_before)
        .map_err(|_| invalid_move_err(candidate_uci))?;

    let mut pos_after = pos_before.clone();
    pos_after.play_unchecked(played_move);
    let fen_after = Fen::from_position(&pos_after, EnPassantMode::Legal).to_string();

    let watched_set: HashSet<String> = config
        .watched_biases
        .iter()
        .map(|b| b.trim().to_ascii_lowercase())
        .filter(|b| !b.is_empty())
        .collect();

    // --- Layer 1 (0 ms, pure shakmaty) ---
    let layer1_allowed_mate = !pos_after.is_game_over() && opponent_has_mate_in_one(&pos_after);
    let mut layer1_hanging_squares =
        detect_layer1_hanging_squares(&pos_before, &pos_after, &played_move, player_color);
    let mut layer1_prophylaxis_squares =
        detect_layer1_prophylaxis_squares(&pos_before, &pos_after, player_color);

    let has_layer1_tactical_alert = layer1_allowed_mate
        || !layer1_hanging_squares.is_empty()
        || !layer1_prophylaxis_squares.is_empty();
    let mut layer1_impulsive = move_time_sec
        .is_some_and(|t| t >= 0.0 && t < IMPULSIVE_MOVE_THRESHOLD_SEC)
        && has_layer1_tactical_alert;

    // --- Layer 2 (optional referee engine) ---
    let mut used_referee = false;
    let mut estimated_wc_loss: Option<f64> = None;
    let mut referee_severity: Option<String> = None;
    let mut referee_tags: Vec<String> = Vec::new();

    if let Some(ref_engine) = referee.as_deref_mut() {
        let before_key = normalize_fen_key(current_fen);
        let eval_before = if let Some(cached) = referee_cache.get(&before_key) {
            Some(cached.clone())
        } else {
            match ref_engine.evaluate_position(current_fen, referee_go_mode).await {
                Ok(res) => {
                    referee_cache.insert(before_key, res.clone());
                    Some(res)
                }
                Err(_) => None,
            }
        };

        let eval_after = if pos_after.is_game_over() {
            Some(EngineEvalResult {
                score_white_pov: terminal_white_pov_score(&pos_after),
                best_uci: None,
                pv_uci: Vec::new(),
            })
        } else {
            let after_key = normalize_fen_key(&fen_after);
            if let Some(cached) = referee_cache.get(&after_key) {
                Some(cached.clone())
            } else {
                match ref_engine.evaluate_position(&fen_after, referee_go_mode).await {
                    Ok(res) => {
                        referee_cache.insert(after_key, res.clone());
                        Some(res)
                    }
                    Err(_) => None,
                }
            }
        };

        if let (Some(eb), Some(ea)) = (eval_before, eval_after) {
            used_referee = true;
            let eval_before_cp = white_pov_score_for_player_cp(&eb.score_white_pov, player_color);
            let eval_after_cp = white_pov_score_for_player_cp(&ea.score_white_pov, player_color);
            let wc_loss = (win_chance(eval_before_cp) - win_chance(eval_after_cp)).max(0.0);
            estimated_wc_loss = Some((wc_loss * 10.0).round() / 10.0);
            let sev = classify_severity(eval_before_cp, eval_after_cp);
            referee_severity = sev.map(ToString::to_string);

            // Anti-false-positive: if the referee confirms the move is sound (e.g. a healthy
            // tactical sacrifice with < 8% WinChance loss), suppress Layer 1 piece-hanging noise.
            if wc_loss < SOUND_SACRIFICE_WC_LOSS_CEILING && !layer1_allowed_mate {
                layer1_hanging_squares.clear();
                layer1_prophylaxis_squares.clear();
                layer1_impulsive = false;
            } else if wc_loss >= WATCHED_BIAS_MIN_WC_LOSS {
                let phase = detect_phase(current_fen, ply_index);
                let input = MomentClassificationInput {
                    fen_before: current_fen.to_string(),
                    played_uci: candidate_uci.trim().to_ascii_lowercase(),
                    best_uci: eb.best_uci.unwrap_or_default(),
                    best_pv_uci: eb.pv_uci.join(" "),
                    eval_before_cp,
                    eval_after_cp,
                    win_chance_loss: wc_loss,
                    severity: sev.unwrap_or("mistake").to_string(),
                    phase: phase.to_string(),
                    time_class: "rapid".to_string(),
                    clock_remaining_sec: None,
                    move_time_sec,
                    is_sacrifice: false,
                };
                referee_tags = classify_moment(&input);
                if move_time_sec.is_some_and(|t| t >= 0.0 && t < IMPULSIVE_MOVE_THRESHOLD_SEC)
                    && !referee_tags.iter().any(|t| t == "impulsive_move")
                {
                    referee_tags.push("impulsive_move".to_string());
                }
            }
        }
    }

    // --- Combine detected candidate tags ---
    let mut detected_tags: Vec<String> = Vec::new();
    let mut push_tag = |tag: &str| {
        if !detected_tags.iter().any(|t| t == tag) {
            detected_tags.push(tag.to_string());
        }
    };

    if layer1_allowed_mate {
        push_tag("allowed_mate");
    }
    if !layer1_hanging_squares.is_empty() {
        push_tag("hanging_piece");
    }
    if !layer1_prophylaxis_squares.is_empty() {
        push_tag("prophylaxis_failure");
    }
    if layer1_impulsive {
        push_tag("impulsive_move");
    }
    for tag in &referee_tags {
        push_tag(tag);
    }

    let matched_biases: Vec<String> = detected_tags
        .iter()
        .filter(|t| watched_set.contains(t.as_str()))
        .cloned()
        .collect();

    let wc_loss_val = estimated_wc_loss.unwrap_or(0.0);
    let severe_blunder_triggered = if used_referee {
        config.alert_on_severe_blunder && wc_loss_val >= SEVERE_BLUNDER_WC_LOSS
    } else {
        config.alert_on_severe_blunder && layer1_allowed_mate
    };

    let watched_bias_triggered = if used_referee {
        !matched_biases.is_empty()
            && (wc_loss_val >= WATCHED_BIAS_MIN_WC_LOSS || layer1_allowed_mate)
    } else {
        !matched_biases.is_empty()
    };

    if !watched_bias_triggered && !severe_blunder_triggered {
        return Ok(SafetyNetVerdict::silent(used_referee));
    }

    // --- Build anti-spoiler focus_squares (never revealing best_uci) ---
    let mut focus_squares: Vec<String> = Vec::new();
    fn push_unique_sq(target: &mut Vec<String>, sq: String) {
        if !target.contains(&sq) {
            target.push(sq);
        }
    }

    if layer1_allowed_mate {
        if let Some(king_sq) = pos_after.board().king_of(player_color) {
            push_unique_sq(&mut focus_squares, king_sq.to_string());
        }
    }
    for sq in &layer1_hanging_squares {
        push_unique_sq(&mut focus_squares, sq.to_string());
    }
    for sq in &layer1_prophylaxis_squares {
        push_unique_sq(&mut focus_squares, sq.to_string());
    }

    if focus_squares.is_empty() {
        if let Ok(facts_after) = extract_position_facts(&fen_after) {
            let side_str = color_to_str(player_color);
            for vuln in &facts_after.vulnerabilities {
                if vuln.color == side_str {
                    push_unique_sq(&mut focus_squares, vuln.square.clone());
                    if focus_squares.len() >= 3 {
                        break;
                    }
                }
            }
        }
    }
    if focus_squares.is_empty() {
        push_unique_sq(&mut focus_squares, played_move.to().to_string());
    }

    let severe_only = matched_biases.is_empty() && severe_blunder_triggered;
    let (warning_title, warning_message) =
        build_warning_copy(&matched_biases, severe_only, language);

    let severity = referee_severity.or_else(|| {
        if layer1_allowed_mate {
            Some("blunder".to_string())
        } else if !layer1_hanging_squares.is_empty() {
            Some("blunder".to_string())
        } else {
            Some("mistake".to_string())
        }
    });

    Ok(SafetyNetVerdict {
        triggered: true,
        matched_biases,
        severity,
        warning_title: Some(warning_title),
        warning_message: Some(warning_message),
        focus_squares,
        estimated_win_chance_loss: estimated_wc_loss,
        used_referee,
    })
}

// ---------------------------------------------------------------------------
// Step 1.4: Active Sparring Session & `SparringManager`
// ---------------------------------------------------------------------------

struct ActiveSparringSession {
    session_id: String,
    player_name: String,
    scenario_kind: String,
    scenario_title: String,
    source_moment_id: Option<String>,
    start_fen: String,
    current_pos: Chess,
    current_fen: String,
    player_color: Color,
    opponent_engine_name: String,
    opponent_is_maia: bool,
    opponent_maia_elo: Option<u32>,
    opponent_go_mode: GoMode,
    opponent: Box<dyn SparringOpponent>,
    referee_engine_name: Option<String>,
    referee_go_mode: GoMode,
    referee: Option<Box<dyn PositionEvaluator>>,
    referee_eval_cache: HashMap<String, EngineEvalResult>,
    safety_net: SafetyNetConfig,
    language: String,
    moves_uci: Vec<String>,
    moves_san: Vec<String>,
    position_counts: HashMap<String, u32>,
    safety_net_triggers: u32,
    safety_net_heeded: u32,
    safety_net_ignored: u32,
    pending_warning: Option<SafetyNetVerdict>,
    pending_candidate_uci: Option<String>,
    status: String,
    result: Option<String>,
    termination: Option<String>,
    started_at: String,
    finished_at: Option<String>,
    persisted: bool,
}

impl ActiveSparringSession {
    fn snapshot(&self) -> SparringSessionSnapshot {
        SparringSessionSnapshot {
            session_id: self.session_id.clone(),
            player_name: self.player_name.clone(),
            scenario_kind: self.scenario_kind.clone(),
            scenario_title: self.scenario_title.clone(),
            source_moment_id: self.source_moment_id.clone(),
            start_fen: self.start_fen.clone(),
            current_fen: self.current_fen.clone(),
            player_color: color_to_str(self.player_color).to_string(),
            opponent_engine_name: self.opponent_engine_name.clone(),
            opponent_is_maia: self.opponent_is_maia,
            opponent_maia_elo: self.opponent_maia_elo,
            referee_engine_name: self.referee_engine_name.clone(),
            watched_biases: self.safety_net.watched_biases.clone(),
            moves_uci: self.moves_uci.clone(),
            moves_san: self.moves_san.clone(),
            last_move_uci: self.moves_uci.last().cloned(),
            ply_count: self.moves_uci.len() as u32,
            safety_net_triggers: self.safety_net_triggers,
            safety_net_heeded: self.safety_net_heeded,
            safety_net_ignored: self.safety_net_ignored,
            pending_warning: self.pending_warning.clone(),
            pending_candidate_uci: self.pending_candidate_uci.clone(),
            status: self.status.clone(),
            result: self.result.clone(),
            termination: self.termination.clone(),
            started_at: self.started_at.clone(),
            finished_at: self.finished_at.clone(),
        }
    }

    fn to_record(&self) -> SparringSessionRecord {
        let finished_at = self
            .finished_at
            .clone()
            .unwrap_or_else(|| Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
        SparringSessionRecord {
            id: self.session_id.clone(),
            player_name: self.player_name.clone(),
            scenario_kind: self.scenario_kind.clone(),
            scenario_title: self.scenario_title.clone(),
            source_moment_id: self.source_moment_id.clone(),
            start_fen: self.start_fen.clone(),
            player_color: color_to_str(self.player_color).to_string(),
            opponent_engine_name: self.opponent_engine_name.clone(),
            opponent_is_maia: self.opponent_is_maia,
            referee_engine_name: self.referee_engine_name.clone(),
            watched_biases: self.safety_net.watched_biases.clone(),
            moves_uci: self.moves_uci.clone(),
            moves_san: self.moves_san.clone(),
            ply_count: self.moves_uci.len() as u32,
            safety_net_triggers: self.safety_net_triggers,
            safety_net_heeded: self.safety_net_heeded,
            safety_net_ignored: self.safety_net_ignored,
            result: self
                .result
                .clone()
                .unwrap_or_else(|| "draw".to_string()),
            termination: self
                .termination
                .clone()
                .unwrap_or_else(|| "complete_drill".to_string()),
            started_at: self.started_at.clone(),
            finished_at,
        }
    }

    fn apply_uci_move(&mut self, uci_str: &str) -> Result<(String, String), Error> {
        let trimmed = uci_str.trim().to_ascii_lowercase();
        let uci = UciMove::from_ascii(trimmed.as_bytes())
            .map_err(|_| invalid_move_err(uci_str))?;
        let mv = uci
            .to_move(&self.current_pos)
            .map_err(|_| invalid_move_err(uci_str))?;
        let san = SanPlus::from_move(self.current_pos.clone(), mv).to_string();
        self.current_pos.play_unchecked(mv);
        self.current_fen =
            Fen::from_position(&self.current_pos, EnPassantMode::Legal).to_string();
        self.moves_uci.push(trimmed.clone());
        self.moves_san.push(san.clone());

        let fen_key = normalize_fen_key(&self.current_fen);
        *self.position_counts.entry(fen_key).or_insert(0) += 1;

        Ok((trimmed, san))
    }

    fn detect_natural_game_over(&self) -> Option<(&'static str, &'static str)> {
        if self.current_pos.is_checkmate() {
            let result = if self.current_pos.turn() != self.player_color {
                "win"
            } else {
                "loss"
            };
            return Some((result, "checkmate"));
        }
        if self.current_pos.is_stalemate() {
            return Some(("draw", "stalemate"));
        }
        if self.current_pos.is_insufficient_material() {
            return Some(("draw", "insufficient_material"));
        }
        if self.current_pos.halfmoves() >= 100 {
            return Some(("draw", "fifty_moves"));
        }
        let fen_key = normalize_fen_key(&self.current_fen);
        if self.position_counts.get(&fen_key).copied().unwrap_or(0) >= 3 {
            return Some(("draw", "threefold_repetition"));
        }
        None
    }

    async fn shutdown_engines(&mut self) {
        self.opponent.shutdown().await;
        if let Some(ref mut ref_engine) = self.referee {
            ref_engine.shutdown().await;
        }
    }

    fn rebuild_position_from_moves(&mut self) -> Result<(), Error> {
        let mut pos = parse_chess_from_fen(&self.start_fen)?;
        let mut counts = HashMap::new();
        counts.insert(normalize_fen_key(&self.start_fen), 1u32);

        for uci_str in &self.moves_uci {
            let uci = UciMove::from_ascii(uci_str.as_bytes())
                .map_err(|_| invalid_move_err(uci_str))?;
            let mv = uci
                .to_move(&pos)
                .map_err(|_| invalid_move_err(uci_str))?;
            pos.play_unchecked(mv);
            let fen_after = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
            *counts.entry(normalize_fen_key(&fen_after)).or_insert(0) += 1;
        }

        self.current_fen = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
        self.current_pos = pos;
        self.position_counts = counts;
        Ok(())
    }
}

#[derive(Default, Clone)]
pub struct SparringManager {
    active: Arc<AsyncMutex<Option<ActiveSparringSession>>>,
}

impl SparringManager {
    /// Starts a production sparring session spawning `BaseEngine` for the opponent (and
    /// optionally a second `BaseEngine` for the Layer 2 referee).
    pub async fn start_session(
        &self,
        request: SparringStartRequest,
        coach_state: &CoachState,
        coach_db_path: &Path,
    ) -> Result<SparringSessionSnapshot, Error> {
        let maia = detect_maia_profile(
            &request.opponent_engine_name,
            &request.opponent_engine_path,
            &request.opponent_engine_options,
        );
        let opponent = UciSparringOpponent::spawn(
            request.opponent_engine_path.clone(),
            &request.opponent_engine_options,
        )
        .await?;

        let referee: Option<Box<dyn PositionEvaluator>> =
            if let Some(ref ref_path) = request.referee_engine_path {
                Some(Box::new(
                    UciPositionEvaluator::spawn(ref_path.clone(), &request.referee_engine_options)
                        .await?,
                ))
            } else {
                None
            };

        let language = load_coach_language(coach_state, coach_db_path).await;

        self.start_session_with_engines(
            request,
            maia,
            Box::new(opponent),
            referee,
            language,
            coach_state,
            coach_db_path,
        )
        .await
    }

    /// Starts a sparring session with injected `SparringOpponent` / `PositionEvaluator`
    /// implementations (used both in production and in binary-free Rust unit tests).
    #[allow(clippy::too_many_arguments)]
    pub async fn start_session_with_engines(
        &self,
        request: SparringStartRequest,
        maia: MaiaProfile,
        opponent: Box<dyn SparringOpponent>,
        referee: Option<Box<dyn PositionEvaluator>>,
        language: String,
        coach_state: &CoachState,
        coach_db_path: &Path,
    ) -> Result<SparringSessionSnapshot, Error> {
        let player_color = parse_player_color(&request.player_color)?;
        let start_pos = parse_chess_from_fen(&request.start_fen)?;
        let canonical_start_fen =
            Fen::from_position(&start_pos, EnPassantMode::Legal).to_string();

        let seq = SPARRING_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
        let now = Utc::now();
        let session_id = format!("sparring-{}-{seq}", now.timestamp_millis());

        let opponent_go_mode = request
            .opponent_go_mode
            .unwrap_or_else(|| maia.recommended_go_mode.clone());
        let referee_go_mode = request
            .referee_go_mode
            .unwrap_or(GoMode::Depth(DEFAULT_REFEREE_DEPTH));

        let mut position_counts = HashMap::new();
        position_counts.insert(normalize_fen_key(&canonical_start_fen), 1u32);

        let mut new_session = ActiveSparringSession {
            session_id,
            player_name: request.player_name.trim().to_string(),
            scenario_kind: request.scenario_kind,
            scenario_title: request.scenario_title,
            source_moment_id: request.source_moment_id,
            start_fen: canonical_start_fen.clone(),
            current_pos: start_pos,
            current_fen: canonical_start_fen,
            player_color,
            opponent_engine_name: request.opponent_engine_name,
            opponent_is_maia: maia.is_maia,
            opponent_maia_elo: maia.detected_elo,
            opponent_go_mode,
            opponent,
            referee_engine_name: request.referee_engine_name,
            referee_go_mode,
            referee,
            referee_eval_cache: HashMap::new(),
            safety_net: request.safety_net,
            language,
            moves_uci: Vec::new(),
            moves_san: Vec::new(),
            position_counts,
            safety_net_triggers: 0,
            safety_net_heeded: 0,
            safety_net_ignored: 0,
            pending_warning: None,
            pending_candidate_uci: None,
            status: "playing".to_string(),
            result: None,
            termination: None,
            started_at: now.to_rfc3339_opts(SecondsFormat::Secs, true),
            finished_at: None,
            persisted: false,
        };

        // Shut down any previous active session cleanly before replacing it.
        {
            let mut guard = self.active.lock().await;
            if let Some(mut prev) = guard.take() {
                prev.shutdown_engines().await;
            }
        }

        // If the starting FEN already has the opponent to move, play the opponent's first move immediately.
        let mut record_to_persist: Option<SparringSessionRecord> = None;
        if let Some((res, term)) = new_session.detect_natural_game_over() {
            new_session.status = "finished".to_string();
            new_session.result = Some(res.to_string());
            new_session.termination = Some(term.to_string());
            new_session.finished_at =
                Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
            new_session.shutdown_engines().await;
            new_session.persisted = true;
            record_to_persist = Some(new_session.to_record());
        } else if new_session.current_pos.turn() != new_session.player_color {
            let opp_uci = new_session
                .opponent
                .choose_move(
                    &new_session.start_fen,
                    &new_session.moves_uci,
                    &new_session.opponent_go_mode,
                )
                .await?;
            new_session.apply_uci_move(&opp_uci)?;
            if let Some((res, term)) = new_session.detect_natural_game_over() {
                new_session.status = "finished".to_string();
                new_session.result = Some(res.to_string());
                new_session.termination = Some(term.to_string());
                new_session.finished_at =
                    Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
                new_session.shutdown_engines().await;
                new_session.persisted = true;
                record_to_persist = Some(new_session.to_record());
            }
        }

        let snapshot = new_session.snapshot();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(new_session);
        }

        if let Some(record) = record_to_persist {
            persist_sparring_record(coach_state, coach_db_path, record).await?;
        }

        Ok(snapshot)
    }

    pub async fn submit_move(
        &self,
        request: SparringMoveRequest,
        coach_state: &CoachState,
        coach_db_path: &Path,
    ) -> Result<SparringMoveResponse, Error> {
        let mut record_to_persist: Option<SparringSessionRecord> = None;

        let response = {
            let mut guard = self.active.lock().await;
            let session = guard.as_mut().ok_or_else(|| {
                std::io::Error::other("No active sparring session. Start a session first.")
            })?;

            if session.session_id != request.session_id {
                return Err(std::io::Error::other(format!(
                    "Sparring session '{}' is not active",
                    request.session_id
                ))
                .into());
            }
            if session.status == "finished" {
                return Err(std::io::Error::other("Sparring session is already finished").into());
            }
            if session.current_pos.turn() != session.player_color {
                return Err(std::io::Error::other("It is not the player's turn").into());
            }

            let candidate_norm = request.candidate_uci.trim().to_ascii_lowercase();
            // Validate legality upfront before touching any counters.
            let uci_check = UciMove::from_ascii(candidate_norm.as_bytes())
                .map_err(|_| invalid_move_err(&request.candidate_uci))?;
            let _ = uci_check
                .to_move(&session.current_pos)
                .map_err(|_| invalid_move_err(&request.candidate_uci))?;

            let had_pending = session.pending_warning.is_some();
            let prev_candidate = session.pending_candidate_uci.clone();

            if request.bypass_safety_net {
                if had_pending {
                    session.safety_net_ignored += 1;
                }
                session.pending_warning = None;
                session.pending_candidate_uci = None;
                session.status = "playing".to_string();
            } else {
                let verdict = evaluate_live_safety_net(
                    &session.current_fen,
                    &candidate_norm,
                    session.player_color,
                    session.moves_uci.len() as u32,
                    request.move_time_sec,
                    &session.safety_net,
                    &session.language,
                    session.referee.as_deref_mut(),
                    &session.referee_go_mode,
                    &mut session.referee_eval_cache,
                )
                .await?;

                if verdict.triggered {
                    session.safety_net_triggers += 1;
                    session.pending_warning = Some(verdict.clone());
                    session.pending_candidate_uci = Some(candidate_norm);
                    session.status = "safety_warning".to_string();

                    let snapshot = session.snapshot();
                    return Ok(SparringMoveResponse {
                        status: "safety_warning".to_string(),
                        player_move_san: None,
                        opponent_move_uci: None,
                        opponent_move_san: None,
                        warning: Some(verdict),
                        snapshot,
                    });
                }

                // Move is safe! If there was a pending warning for another move, the player heeded it.
                if had_pending && prev_candidate.as_deref() != Some(candidate_norm.as_str()) {
                    session.safety_net_heeded += 1;
                }
                session.pending_warning = None;
                session.pending_candidate_uci = None;
                session.status = "playing".to_string();
            }

            // Commit the player's move on the board.
            let (_, player_san) = session.apply_uci_move(&candidate_norm)?;

            if let Some((res, term)) = session.detect_natural_game_over() {
                session.status = "finished".to_string();
                session.result = Some(res.to_string());
                session.termination = Some(term.to_string());
                session.finished_at =
                    Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
                session.shutdown_engines().await;
                session.persisted = true;
                record_to_persist = Some(session.to_record());

                let snapshot = session.snapshot();
                SparringMoveResponse {
                    status: "finished".to_string(),
                    player_move_san: Some(player_san),
                    opponent_move_uci: None,
                    opponent_move_san: None,
                    warning: None,
                    snapshot,
                }
            } else {
                // Request opponent's reply.
                let opp_uci_raw = session
                    .opponent
                    .choose_move(
                        &session.start_fen,
                        &session.moves_uci,
                        &session.opponent_go_mode,
                    )
                    .await?;
                let (opp_uci, opp_san) = session.apply_uci_move(&opp_uci_raw)?;

                if let Some((res, term)) = session.detect_natural_game_over() {
                    session.status = "finished".to_string();
                    session.result = Some(res.to_string());
                    session.termination = Some(term.to_string());
                    session.finished_at =
                        Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
                    session.shutdown_engines().await;
                    session.persisted = true;
                    record_to_persist = Some(session.to_record());

                    let snapshot = session.snapshot();
                    SparringMoveResponse {
                        status: "finished".to_string(),
                        player_move_san: Some(player_san),
                        opponent_move_uci: Some(opp_uci),
                        opponent_move_san: Some(opp_san),
                        warning: None,
                        snapshot,
                    }
                } else {
                    let snapshot = session.snapshot();
                    SparringMoveResponse {
                        status: "played".to_string(),
                        player_move_san: Some(player_san),
                        opponent_move_uci: Some(opp_uci),
                        opponent_move_san: Some(opp_san),
                        warning: None,
                        snapshot,
                    }
                }
            }
        };

        if let Some(record) = record_to_persist {
            persist_sparring_record(coach_state, coach_db_path, record).await?;
        }

        Ok(response)
    }

    pub async fn takeback_move(
        &self,
        session_id: &str,
    ) -> Result<SparringSessionSnapshot, Error> {
        let mut guard = self.active.lock().await;
        let session = guard.as_mut().ok_or_else(|| {
            std::io::Error::other("No active sparring session")
        })?;

        if session.session_id != session_id {
            return Err(std::io::Error::other(format!(
                "Sparring session '{session_id}' is not active"
            ))
            .into());
        }
        if session.status == "finished" {
            return Err(std::io::Error::other("Cannot take back on a finished session").into());
        }

        // If a safety-net warning is pending, cancelling/reconsidering counts as heeded.
        if session.pending_warning.is_some() {
            session.pending_warning = None;
            session.pending_candidate_uci = None;
            session.safety_net_heeded += 1;
            session.status = "playing".to_string();
            return Ok(session.snapshot());
        }

        // Otherwise pop back to the player's previous turn (typically 2 plies: opponent + player).
        let start_pos = parse_chess_from_fen(&session.start_fen)?;
        let min_plies = if start_pos.turn() != session.player_color {
            1usize
        } else {
            0usize
        };

        if session.moves_uci.len() >= min_plies + 2 {
            session.moves_uci.pop();
            session.moves_san.pop();
            session.moves_uci.pop();
            session.moves_san.pop();
            session.rebuild_position_from_moves()?;
        } else if session.moves_uci.len() > min_plies
            && session.current_pos.turn() != session.player_color
        {
            session.moves_uci.pop();
            session.moves_san.pop();
            session.rebuild_position_from_moves()?;
        }

        Ok(session.snapshot())
    }

    pub async fn finish_session(
        &self,
        request: SparringFinishRequest,
        coach_state: &CoachState,
        coach_db_path: &Path,
    ) -> Result<SparringSessionSnapshot, Error> {
        let action_norm = request.action.trim().to_ascii_lowercase();
        let (result, termination, should_persist) = match action_norm.as_str() {
            "complete_drill" => ("draw", "complete_drill", true),
            "resign" => ("loss", "resign", true),
            "abort" => ("aborted", "abort", false),
            other => {
                return Err(std::io::Error::other(format!(
                    "Unsupported sparring finish action '{other}' (expected 'complete_drill', 'resign', or 'abort')"
                ))
                .into());
            }
        };

        let (snapshot, record_to_persist) = {
            let mut guard = self.active.lock().await;
            let session = guard.as_mut().ok_or_else(|| {
                std::io::Error::other("No active sparring session")
            })?;
            if session.session_id != request.session_id {
                return Err(std::io::Error::other(format!(
                    "Sparring session '{}' is not active",
                    request.session_id
                ))
                .into());
            }

            if session.status != "finished" {
                session.pending_warning = None;
                session.pending_candidate_uci = None;
                session.status = "finished".to_string();
                session.result = Some(result.to_string());
                session.termination = Some(termination.to_string());
                session.finished_at =
                    Some(Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true));
                session.shutdown_engines().await;
            }

            let rec = if should_persist && !session.persisted {
                session.persisted = true;
                Some(session.to_record())
            } else {
                None
            };
            (session.snapshot(), rec)
        };

        if let Some(record) = record_to_persist {
            persist_sparring_record(coach_state, coach_db_path, record).await?;
        }

        Ok(snapshot)
    }
}

async fn load_coach_language(coach_state: &CoachState, coach_db_path: &Path) -> String {
    let state = coach_state.clone();
    let db = coach_db_path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        state
            .with_store(&db, |store| store.get_llm_config())
            .map(|cfg| cfg.language)
    })
    .await
    .ok()
    .and_then(Result::ok)
    .unwrap_or_else(|| "fr".to_string())
}

async fn persist_sparring_record(
    coach_state: &CoachState,
    coach_db_path: &Path,
    record: SparringSessionRecord,
) -> Result<(), Error> {
    let state = coach_state.clone();
    let db = coach_db_path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        state.with_store(&db, |store| store.save_sparring_session(&record))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

// ---------------------------------------------------------------------------
// Unit Tests (Zero external engine binaries)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coach::store::{AnalyzedGameRecord, CoachStore, CriticalMomentRecord};

    struct MockOpponent {
        replies: Vec<String>,
        cursor: usize,
    }

    impl MockOpponent {
        fn new(replies: Vec<&str>) -> Self {
            Self {
                replies: replies.into_iter().map(ToString::to_string).collect(),
                cursor: 0,
            }
        }
    }

    impl SparringOpponent for MockOpponent {
        fn choose_move<'a>(
            &'a mut self,
            _start_fen: &'a str,
            _moves_uci: &'a [String],
            _go_mode: &'a GoMode,
        ) -> Pin<Box<dyn Future<Output = Result<String, Error>> + Send + 'a>> {
            Box::pin(async move {
                let mv = self
                    .replies
                    .get(self.cursor)
                    .cloned()
                    .ok_or_else(|| std::io::Error::other("MockOpponent exhausted"))?;
                self.cursor += 1;
                Ok(mv)
            })
        }

        fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(async {})
        }
    }

    struct MockEvaluator {
        evals: HashMap<String, EngineEvalResult>,
        default_cp: i32,
    }

    impl MockEvaluator {
        fn new(default_cp: i32) -> Self {
            Self {
                evals: HashMap::new(),
                default_cp,
            }
        }

        fn with_fen(mut self, fen: &str, cp: i32, best_uci: Option<&str>) -> Self {
            self.evals.insert(
                normalize_fen_key(fen),
                EngineEvalResult {
                    score_white_pov: ScoreValue::Cp(cp),
                    best_uci: best_uci.map(ToString::to_string),
                    pv_uci: best_uci.map(|b| vec![b.to_string()]).unwrap_or_default(),
                },
            );
            self
        }
    }

    impl PositionEvaluator for MockEvaluator {
        fn evaluate_position<'a>(
            &'a mut self,
            fen: &'a str,
            _go_mode: &'a GoMode,
        ) -> Pin<Box<dyn Future<Output = Result<EngineEvalResult, Error>> + Send + 'a>> {
            Box::pin(async move {
                let key = normalize_fen_key(fen);
                Ok(self.evals.get(&key).cloned().unwrap_or(EngineEvalResult {
                    score_white_pov: ScoreValue::Cp(self.default_cp),
                    best_uci: None,
                    pv_uci: Vec::new(),
                }))
            })
        }

        fn shutdown<'a>(&'a mut self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(async {})
        }
    }

    #[test]
    fn detect_maia_profile_identifies_maia_name_weights_and_stockfish() {
        let maia_by_name = detect_maia_profile(
            "Maia 1500",
            Path::new("/engines/lc0"),
            &[],
        );
        assert!(maia_by_name.is_maia);
        assert_eq!(maia_by_name.detected_elo, Some(1500));
        assert_eq!(maia_by_name.recommended_go_mode, GoMode::Nodes(1));

        let maia_by_weights = detect_maia_profile(
            "Lc0",
            Path::new("/engines/lc0"),
            &[EngineOption {
                name: "WeightsFile".to_string(),
                value: "/weights/maia-1900.pb.gz".to_string(),
            }],
        );
        assert!(maia_by_weights.is_maia);
        assert_eq!(maia_by_weights.detected_elo, Some(1900));
        assert_eq!(maia_by_weights.recommended_go_mode, GoMode::Nodes(1));

        let stockfish = detect_maia_profile(
            "Stockfish 17",
            Path::new("/engines/stockfish"),
            &[EngineOption {
                name: "Threads".to_string(),
                value: "4".to_string(),
            }],
        );
        assert!(!stockfish.is_maia);
        assert_eq!(stockfish.detected_elo, None);
        assert_eq!(stockfish.recommended_go_mode, GoMode::Time(500));
    }

    #[tokio::test]
    async fn safety_net_covers_clean_move_hanging_unwatched_sound_sacrifice_and_mate_in_one() {
        let mut cache = HashMap::new();

        // 1. Clean move from starting position -> silent
        let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let cfg = SafetyNetConfig {
            enabled: true,
            watched_biases: vec!["hanging_piece".to_string(), "allowed_mate".to_string()],
            alert_on_severe_blunder: true,
        };
        let clean = evaluate_live_safety_net(
            start_fen,
            "e2e4",
            Color::White,
            0,
            Some(4.0),
            &cfg,
            "fr",
            None,
            &GoMode::Depth(10),
            &mut cache,
        )
        .await
        .unwrap();
        assert!(!clean.triggered);

        // 2. Hanging piece watched -> triggers with focus_squares and no spoiler
        // After 1. e4 e5, White plays Nf3-g5? Wait: let's place a White knight on f3 and move it to e5 (undefended, attacked by Black's knight on c6).
        let hang_fen = "r1bqkbnr/pppp1ppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3";
        let hung = evaluate_live_safety_net(
            hang_fen,
            "f3e5",
            Color::White,
            4,
            Some(5.0),
            &cfg,
            "fr",
            None,
            &GoMode::Depth(10),
            &mut cache,
        )
        .await
        .unwrap();
        assert!(hung.triggered);
        assert!(hung.matched_biases.contains(&"hanging_piece".to_string()));
        assert!(hung.focus_squares.contains(&"e5".to_string()));
        assert!(hung.warning_message.as_deref().unwrap_or("").len() > 10);

        // 3. Same hanging move when `hanging_piece` is NOT watched -> silent (without referee)
        let unwatched_cfg = SafetyNetConfig {
            enabled: true,
            watched_biases: vec!["prophylaxis_failure".to_string()],
            alert_on_severe_blunder: true,
        };
        let unwatched = evaluate_live_safety_net(
            hang_fen,
            "f3e5",
            Color::White,
            4,
            Some(5.0),
            &unwatched_cfg,
            "fr",
            None,
            &GoMode::Depth(10),
            &mut cache,
        )
        .await
        .unwrap();
        assert!(!unwatched.triggered);

        // 4. Sound tactical sacrifice confirmed by mocked referee (win_chance_loss ~ 2%) -> suppresses Layer 1 false positive
        let mut pos_after = parse_chess_from_fen(hang_fen).unwrap();
        let mv = UciMove::from_ascii(b"f3e5")
            .unwrap()
            .to_move(&pos_after)
            .unwrap();
        pos_after.play_unchecked(mv);
        let fen_after_sac = Fen::from_position(&pos_after, EnPassantMode::Legal).to_string();

        // +100 cp -> +78 cp is ~2.0% WinChance loss (< 8.0%)
        let mut mock_ref = MockEvaluator::new(0)
            .with_fen(hang_fen, 100, Some("d2d4"))
            .with_fen(&fen_after_sac, 78, None);
        let mut sac_cache = HashMap::new();
        let sound_sac = evaluate_live_safety_net(
            hang_fen,
            "f3e5",
            Color::White,
            4,
            Some(5.0),
            &cfg,
            "fr",
            Some(&mut mock_ref),
            &GoMode::Depth(10),
            &mut sac_cache,
        )
        .await
        .unwrap();
        assert!(sound_sac.used_referee);
        assert!(
            !sound_sac.triggered,
            "Healthy sacrifice confirmed by referee must suppress hanging_piece false positive"
        );

        // 5. Allowed mate in 1 detected without referee (Fool's mate setup: 1. f3 e5 2. g4?? -> Qh4#)
        let mate_setup_fen = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2";
        let allowed_mate = evaluate_live_safety_net(
            mate_setup_fen,
            "g2g4",
            Color::White,
            2,
            Some(3.0),
            &cfg,
            "fr",
            None,
            &GoMode::Depth(10),
            &mut cache,
        )
        .await
        .unwrap();
        assert!(allowed_mate.triggered);
        assert!(allowed_mate.matched_biases.contains(&"allowed_mate".to_string()));
        assert!(allowed_mate.focus_squares.contains(&"e1".to_string()));
    }

    #[tokio::test]
    async fn full_mocked_sparring_lifecycle_and_history_stats() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let coach_state = CoachState::default();

        // Initialize coach.duckdb
        coach_state
            .with_store(&db_path, |store| store.status().map(|_| ()))
            .unwrap();

        let manager = SparringManager::default();
        let start_fen = "r1bqkbnr/pppp1ppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3";
        let req = SparringStartRequest {
            player_name: "Alice".to_string(),
            scenario_kind: "bias_focus".to_string(),
            scenario_title: "Ne pas lâcher le cavalier".to_string(),
            source_moment_id: Some("db:1:5".to_string()),
            start_fen: start_fen.to_string(),
            player_color: "white".to_string(),
            opponent_engine_path: PathBuf::from("/mock/maia"),
            opponent_engine_name: "Maia 1500".to_string(),
            opponent_engine_options: Vec::new(),
            opponent_go_mode: Some(GoMode::Nodes(1)),
            referee_engine_path: None,
            referee_engine_name: None,
            referee_engine_options: Vec::new(),
            referee_go_mode: None,
            safety_net: SafetyNetConfig {
                enabled: true,
                watched_biases: vec!["hanging_piece".to_string()],
                alert_on_severe_blunder: true,
            },
        };

        let maia = MaiaProfile {
            is_maia: true,
            detected_elo: Some(1500),
            recommended_go_mode: GoMode::Nodes(1),
        };
        let snap0 = manager
            .start_session_with_engines(
                req,
                maia,
                Box::new(MockOpponent::new(vec!["g8f6"])),
                None,
                "fr".to_string(),
                &coach_state,
                &db_path,
            )
            .await
            .unwrap();
        assert_eq!(snap0.status, "playing");
        assert!(snap0.opponent_is_maia);
        assert_eq!(snap0.opponent_maia_elo, Some(1500));

        // 1. Player attempts hanging blunder f3e5 -> intercepted, board intact!
        let warn_res = manager
            .submit_move(
                SparringMoveRequest {
                    session_id: snap0.session_id.clone(),
                    candidate_uci: "f3e5".to_string(),
                    move_time_sec: Some(4.0),
                    bypass_safety_net: false,
                },
                &coach_state,
                &db_path,
            )
            .await
            .unwrap();
        assert_eq!(warn_res.status, "safety_warning");
        assert!(warn_res.warning.is_some());
        assert_eq!(warn_res.snapshot.safety_net_triggers, 1);
        assert_eq!(warn_res.snapshot.ply_count, 0);
        assert_eq!(warn_res.snapshot.current_fen, snap0.current_fen);

        // 2. Player chooses safe alternative d2d4 -> heeded = 1 + opponent plays g8f6
        let play_res = manager
            .submit_move(
                SparringMoveRequest {
                    session_id: snap0.session_id.clone(),
                    candidate_uci: "d2d4".to_string(),
                    move_time_sec: Some(6.0),
                    bypass_safety_net: false,
                },
                &coach_state,
                &db_path,
            )
            .await
            .unwrap();
        assert_eq!(play_res.status, "played");
        assert_eq!(play_res.player_move_san.as_deref(), Some("d4"));
        assert_eq!(play_res.opponent_move_uci.as_deref(), Some("g8f6"));
        assert_eq!(play_res.opponent_move_san.as_deref(), Some("Nf6"));
        assert_eq!(play_res.snapshot.safety_net_triggers, 1);
        assert_eq!(play_res.snapshot.safety_net_heeded, 1);
        assert_eq!(play_res.snapshot.safety_net_ignored, 0);
        assert_eq!(play_res.snapshot.ply_count, 2);

        // 3. Finish session (complete_drill) -> persisted in sparring_sessions
        let done_snap = manager
            .finish_session(
                SparringFinishRequest {
                    session_id: snap0.session_id.clone(),
                    action: "complete_drill".to_string(),
                },
                &coach_state,
                &db_path,
            )
            .await
            .unwrap();
        assert_eq!(done_snap.status, "finished");
        assert_eq!(done_snap.result.as_deref(), Some("draw"));
        assert_eq!(done_snap.termination.as_deref(), Some("complete_drill"));

        // 4. Verify history & aggregated heeded_rate_pct == 100.0
        let history = coach_state
            .with_store(&db_path, |store| store.list_sparring_sessions("Alice", 20))
            .unwrap();
        assert_eq!(history.stats.total_sessions, 1);
        assert_eq!(history.stats.draws, 1);
        assert_eq!(history.stats.total_triggers, 1);
        assert_eq!(history.stats.total_heeded, 1);
        assert_eq!(history.stats.total_ignored, 0);
        assert!((history.stats.heeded_rate_pct - 100.0).abs() < 1e-6);
        assert_eq!(history.sessions.len(), 1);
        assert_eq!(history.sessions[0].moves_uci, vec!["d2d4", "g8f6"]);
        assert_eq!(history.sessions[0].moves_san, vec!["d4", "Nf6"]);
    }

    #[test]
    fn list_sparring_scenarios_filters_categories_and_ranks_recommended_biases() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let mut store = CoachStore::open_or_init(&db_path).unwrap();

        let game = AnalyzedGameRecord {
            source_db: "/tmp/games.duckdb".to_string(),
            source_game_id: 101,
            player_name: "Bob".to_string(),
            player_color: "white".to_string(),
            opponent_name: Some("Opponent".to_string()),
            player_elo: Some(1550),
            opponent_elo: Some(1540),
            result: "loss".to_string(),
            time_control: Some("600+0".to_string()),
            time_class: "rapid".to_string(),
            played_at: Some("2026-04-10 18:00:00".to_string()),
            ply_count: Some(60),
            opening_eco: Some("C50".to_string()),
            opening_name: Some("Italian Game".to_string()),
            acpl: Some(42.0),
            accuracy: Some(78.0),
            blunders: 2,
            mistakes: 2,
            inaccuracies: 1,
            engine_name: Some("Stockfish".to_string()),
            analysis_depth: Some(14),
        };

        let moments = vec![
            CriticalMomentRecord {
                id: "m1".to_string(),
                source_db: "/tmp/games.duckdb".to_string(),
                source_game_id: 101,
                player_name: "Bob".to_string(),
                ply: 25,
                fen_before: "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 13".to_string(),
                played_uci: "e2e3".to_string(),
                played_san: "Qe3".to_string(),
                best_uci: "e2e7".to_string(),
                best_san: "Qe7#".to_string(),
                best_pv_uci: "e2e7".to_string(),
                eval_before_cp: 450,
                eval_after_cp: 30,
                win_chance_loss: 38.0,
                severity: "missed_win".to_string(),
                phase: "middlegame".to_string(),
                clock_remaining_sec: Some(200.0),
                move_time_sec: Some(5.0),
                is_sacrifice: false,
                tactical_tags: r#"["hanging_piece"]"#.to_string(),
                concepts_json: None,
                explanation_md: None,
            },
            CriticalMomentRecord {
                id: "m2".to_string(),
                source_db: "/tmp/games.duckdb".to_string(),
                source_game_id: 101,
                player_name: "Bob".to_string(),
                ply: 55,
                fen_before: "8/5pk1/6p1/8/8/6P1/5PK1/4R3 w - - 0 28".to_string(),
                played_uci: "e1e2".to_string(),
                played_san: "Re2".to_string(),
                best_uci: "e1e7".to_string(),
                best_san: "Re7".to_string(),
                best_pv_uci: "e1e7".to_string(),
                eval_before_cp: 60,
                eval_after_cp: -120,
                win_chance_loss: 22.0,
                severity: "blunder".to_string(),
                phase: "endgame".to_string(),
                clock_remaining_sec: Some(80.0),
                move_time_sec: Some(8.0),
                is_sacrifice: false,
                tactical_tags: r#"["endgame_rook","hanging_piece"]"#.to_string(),
                concepts_json: None,
                explanation_md: None,
            },
            CriticalMomentRecord {
                id: "m3".to_string(),
                source_db: "/tmp/games.duckdb".to_string(),
                source_game_id: 101,
                player_name: "Bob".to_string(),
                ply: 19,
                fen_before: "r1bq1rk1/ppp2ppp/2n2n2/3p4/3P4/2N2N2/PPP2PPP/R1BQ1RK1 w - - 0 10"
                    .to_string(),
                played_uci: "a2a3".to_string(),
                played_san: "a3".to_string(),
                best_uci: "c1g5".to_string(),
                best_san: "Bg5".to_string(),
                best_pv_uci: "c1g5".to_string(),
                eval_before_cp: -140,
                eval_after_cp: -320,
                win_chance_loss: 18.0,
                severity: "mistake".to_string(),
                phase: "middlegame".to_string(),
                clock_remaining_sec: Some(300.0),
                move_time_sec: Some(6.0),
                is_sacrifice: false,
                tactical_tags: r#"["prophylaxis_failure"]"#.to_string(),
                concepts_json: None,
                explanation_md: None,
            },
            CriticalMomentRecord {
                id: "m4".to_string(),
                source_db: "/tmp/games.duckdb".to_string(),
                source_game_id: 101,
                player_name: "Bob".to_string(),
                ply: 7,
                fen_before: "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 4"
                    .to_string(),
                played_uci: "b1c3".to_string(),
                played_san: "Nc3".to_string(),
                best_uci: "c2c3".to_string(),
                best_san: "c3".to_string(),
                best_pv_uci: "c2c3".to_string(),
                eval_before_cp: 20,
                eval_after_cp: -110,
                win_chance_loss: 15.0,
                severity: "mistake".to_string(),
                phase: "opening".to_string(),
                clock_remaining_sec: Some(580.0),
                move_time_sec: Some(1.5),
                is_sacrifice: false,
                tactical_tags: r#"["impulsive_move"]"#.to_string(),
                concepts_json: None,
                explanation_md: None,
            },
        ];

        store.save_game_analysis(&game, &moments).unwrap();

        // Verify recommended biases sorted by total loss: hanging_piece (60.0) > prophylaxis_failure (18.0) > impulsive_move (15.0)
        let all = store
            .list_sparring_scenarios(&SparringScenariosRequest {
                player_name: "Bob".to_string(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(all.scenarios.len(), 4);
        assert_eq!(
            all.recommended_watched_biases,
            vec!["hanging_piece", "prophylaxis_failure", "impulsive_move"]
        );

        // Verify category filters
        let convert = store
            .list_sparring_scenarios(&SparringScenariosRequest {
                player_name: "Bob".to_string(),
                category: Some("convert_advantage".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(convert.scenarios.len(), 1);
        assert_eq!(convert.scenarios[0].source_moment_id.as_deref(), Some("m1"));

        let endgame = store
            .list_sparring_scenarios(&SparringScenariosRequest {
                player_name: "Bob".to_string(),
                category: Some("endgame_drill".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(endgame.scenarios.len(), 1);
        assert_eq!(endgame.scenarios[0].source_moment_id.as_deref(), Some("m2"));

        let defend = store
            .list_sparring_scenarios(&SparringScenariosRequest {
                player_name: "Bob".to_string(),
                category: Some("defend_pressure".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(defend.scenarios.len(), 1);
        assert_eq!(defend.scenarios[0].source_moment_id.as_deref(), Some("m3"));

        let opening = store
            .list_sparring_scenarios(&SparringScenariosRequest {
                player_name: "Bob".to_string(),
                category: Some("opening_trap".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(opening.scenarios.len(), 1);
        assert_eq!(opening.scenarios[0].source_moment_id.as_deref(), Some("m4"));
    }
}
