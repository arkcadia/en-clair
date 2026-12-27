use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    future::Future,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, Color, EnPassantMode, File,
    FromSetup, Move, Position, Role, Square,
};
use specta::Type;
use tokio::sync::Notify;
use vampirc_uci::{
    parse_one,
    uci::{Score, ScoreValue, UciInfoAttribute},
    UciMessage,
};

use crate::{
    chess::BestMoves,
    engine::{BaseEngine, EngineOption, EngineReader, GoMode},
    error::Error,
    opening::get_opening_info_from_fens,
};

pub use super::analyzer::EvaluatedPosition;
use super::{
    analyzer::{clamp_batch_engine_options, terminal_evaluation},
    concepts::{
        extract_move_comparison, extract_position_facts_from_chess, ConceptDelta,
        ConceptExtractInput, MoveComparisonConcepts, PositionFacts, TacticalMotif,
    },
    llm::ConceptArrow,
    metrics::{compute_game_phases, game_accuracy, move_accuracy, white_pov_score_for_player_cp},
};

const STANDARD_START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const OPENING_LOOKUP_MAX_PLIES: usize = 36;
const MAX_PV_LEN: usize = 8;
const MAX_THREAT_PV_LEN: usize = 6;
const MAX_NULL_MOVE_PROBES: usize = 12;
const NULL_MOVE_PROBE_DEPTH: u32 = 8;
const MAX_QSEARCH_DEPTH: u8 = 4;
const QSEARCH_INF: i32 = 100_000;
const DEFAULT_CALIBRATED_ELO: i32 = 1500;
const MIN_CALIBRATED_ELO: i32 = 600;
const MAX_CALIBRATED_ELO: i32 = 2600;
const READY_TIMEOUT: Duration = Duration::from_secs(10);
const MAIN_EVAL_TIMEOUT: Duration = Duration::from_secs(20);
const THREAT_EVAL_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

// ---------------------------------------------------------------------------
// Public specta-safe types (ZERO u64/i64/usize fields to avoid BigInt issues)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct OpeningPersonalRecord {
    pub games: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BookMoveContext {
    pub eco: Option<String>,
    pub name: String,
    pub personal_games: u32,
    pub personal_wins: u32,
    pub personal_draws: u32,
    pub personal_losses: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BubbleToken {
    pub text: String,
    pub highlight_squares: Vec<String>,
    pub arrows: Vec<ConceptArrow>,
    pub emphasis: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ReviewShowAction {
    pub label: String,
    pub kind: String,
    pub start_fen: String,
    pub pv_uci: Vec<String>,
    pub pv_san: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct GameReviewPly {
    pub ply: u32,
    pub mover_color: String,
    pub fen_before: String,
    pub fen_after: String,
    pub played_uci: String,
    pub played_san: String,
    pub dest_square: String,
    pub best_uci: String,
    pub best_san: String,
    pub best_pv_uci: Vec<String>,
    pub best_pv_san: Vec<String>,
    pub refutation_pv_uci: Vec<String>,
    pub refutation_pv_san: Vec<String>,
    pub null_move_threat_uci: Vec<String>,
    pub null_move_threat_san: Vec<String>,
    pub threat_summary: Option<String>,
    pub eval_before_cp: i32,
    pub eval_after_cp: i32,
    pub eval_after_white_cp: i32,
    pub mate_after_white: Option<i32>,
    pub expected_points_before: f64,
    pub expected_points_after: f64,
    pub expected_points_loss: f64,
    pub expected_points_white: f64,
    pub phase: String,
    pub classification: String,
    pub is_key_move: bool,
    pub is_last_book_move: bool,
    pub headline: String,
    pub tokens: Vec<BubbleToken>,
    pub show_action: Option<ReviewShowAction>,
    pub best_line_action: Option<ReviewShowAction>,
    pub retry_eligible: bool,
    pub retry_acceptable_ucis: Vec<String>,
    pub opening_context: Option<BookMoveContext>,
    pub concepts_summary_tags: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ClassificationCounts {
    pub book: u32,
    pub brilliant: u32,
    pub great: u32,
    pub best: u32,
    pub excellent: u32,
    pub good: u32,
    pub inaccuracy: u32,
    pub mistake: u32,
    pub miss: u32,
    pub blunder: u32,
    pub tricky: u32,
}

impl ClassificationCounts {
    fn record(&mut self, classification: &str) {
        match classification {
            "book" => self.book += 1,
            "brilliant" => self.brilliant += 1,
            "great" => self.great += 1,
            "best" => self.best += 1,
            "excellent" => self.excellent += 1,
            "good" => self.good += 1,
            "inaccuracy" => self.inaccuracy += 1,
            "mistake" => self.mistake += 1,
            "miss" => self.miss += 1,
            "blunder" => self.blunder += 1,
            "tricky" => self.tricky += 1,
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct PhaseGrade {
    pub phase: String,
    pub accuracy: Option<f64>,
    pub grade: Option<String>,
    pub moves_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SideReviewSummary {
    pub accuracy: f64,
    pub estimated_rating: i32,
    pub counts: ClassificationCounts,
    pub phase_grades: Vec<PhaseGrade>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct GameReviewReport {
    pub review_key: String,
    pub start_fen: String,
    pub engine_name: String,
    pub analysis_depth: i32,
    pub language: String,
    pub tone: String,
    pub from_cache: bool,
    pub summary_line: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub white: SideReviewSummary,
    pub black: SideReviewSummary,
    pub key_move_plies: Vec<u32>,
    pub plies: Vec<GameReviewPly>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, Type)]
pub struct PrecomputedLine {
    pub depth: u32,
    #[serde(default)]
    #[specta(optional)]
    pub score_cp: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub score_mate: Option<i32>,
    #[serde(default)]
    pub uci_moves: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, Type)]
pub struct PrecomputedPositionEval {
    #[serde(default)]
    pub lines: Vec<PrecomputedLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct GameReviewRequest {
    pub start_fen: String,
    pub moves_uci: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub white_name: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub black_name: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub white_elo: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub black_elo: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub player_name: Option<String>,
    pub engine_path: PathBuf,
    pub engine_name: String,
    #[serde(default)]
    pub engine_options: Vec<EngineOption>,
    pub go_mode: GoMode,
    #[serde(default)]
    #[specta(optional)]
    pub tone: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub enable_null_move_threat: Option<bool>,
    #[serde(default)]
    pub force_recompute: bool,
    #[serde(default)]
    #[specta(optional)]
    pub precomputed_evals: Option<Vec<PrecomputedPositionEval>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct GameReviewProgress {
    pub stage: String,
    pub completed_steps: u32,
    pub total_steps: u32,
    pub current_ply: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ReviewRetryMoveRequest {
    pub fen_before: String,
    pub played_uci: String,
    pub best_uci: String,
    #[serde(default)]
    pub acceptable_ucis: Vec<String>,
    pub candidate_uci: String,
    #[serde(default)]
    #[specta(optional)]
    pub language: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub tone: Option<String>,
    #[serde(default)]
    pub reveal_solution: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ReviewRetryMoveResult {
    pub outcome: String,
    pub move_san: Option<String>,
    pub feedback_tokens: Vec<BubbleToken>,
    pub arrows: Vec<ConceptArrow>,
}

// ---------------------------------------------------------------------------
// Normalization & deterministic FNV-1a review cache key
// ---------------------------------------------------------------------------

pub fn normalize_review_language(language: &str) -> &'static str {
    let trimmed = language.trim();
    if trimmed.len() >= 2 && trimmed[..2].eq_ignore_ascii_case("en") {
        "en"
    } else {
        "fr"
    }
}

pub fn normalize_review_tone(tone: Option<&str>) -> &'static str {
    match tone.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("direct") => "direct",
        Some("socratic") => "socratic",
        _ => "classic",
    }
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

/// Computes a deterministic 64-bit FNV-1a hex cache key for a game review request.
pub fn compute_review_key(
    start_fen: &str,
    moves_uci: &[String],
    go_mode: &GoMode,
    language: &str,
    tone: &str,
) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hash = FNV_OFFSET_BASIS;

    let canonical_fen = {
        let trimmed = start_fen.trim();
        if trimmed.is_empty() {
            STANDARD_START_FEN
        } else {
            trimmed
        }
    };
    let lang = normalize_review_language(language);
    let tone_norm = normalize_review_tone(Some(tone));
    let go_str = go_mode.to_uci_string();

    fnv1a_update(&mut hash, b"review:v1\0");
    fnv1a_update(&mut hash, canonical_fen.as_bytes());
    fnv1a_update(&mut hash, b"\0");
    for mv in moves_uci {
        fnv1a_update(&mut hash, mv.trim().to_ascii_lowercase().as_bytes());
        fnv1a_update(&mut hash, b"\x1f");
    }
    fnv1a_update(&mut hash, b"\0");
    fnv1a_update(&mut hash, go_str.as_bytes());
    fnv1a_update(&mut hash, b"\0");
    fnv1a_update(&mut hash, lang.as_bytes());
    fnv1a_update(&mut hash, b"\0");
    fnv1a_update(&mut hash, tone_norm.as_bytes());

    format!("{hash:016x}")
}

// ---------------------------------------------------------------------------
// Expected points, Elo calibration, accuracy, phase grades & rating estimate
// ---------------------------------------------------------------------------

/// Elo-calibrated expected points sigmoid in `[0.0, 1.0]`.
/// Exact `0.5` at `cp == 0`; steeper slope at higher Elo and gentler slope at lower Elo.
pub fn expected_points(cp: i32, elo: Option<i32>) -> f64 {
    if cp == 0 {
        return 0.5;
    }
    let effective_elo = elo
        .unwrap_or(DEFAULT_CALIBRATED_ELO)
        .clamp(MIN_CALIBRATED_ELO, MAX_CALIBRATED_ELO);
    let t = (effective_elo - MIN_CALIBRATED_ELO) as f64
        / (MAX_CALIBRATED_ELO - MIN_CALIBRATED_ELO) as f64;
    let k = 0.0020 + 0.0036 * t;
    let raw = 1.0 / (1.0 + (-k * cp as f64).exp());
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else if cp > 0 {
        1.0
    } else {
        0.0
    }
}

/// Non-negative expected points loss from a single move.
pub fn expected_points_loss(ep_before: f64, ep_after: f64) -> f64 {
    let diff = ep_before - ep_after;
    if diff.is_finite() {
        diff.max(0.0)
    } else {
        0.0
    }
}

fn blended_accuracy(move_accuracies: &[f64]) -> Option<f64> {
    if move_accuracies.is_empty() {
        return None;
    }
    let arithmetic = move_accuracies.iter().copied().sum::<f64>() / move_accuracies.len() as f64;
    let harmonic = game_accuracy(move_accuracies).unwrap_or(arithmetic);
    Some((0.5 * harmonic + 0.5 * arithmetic).clamp(0.0, 100.0))
}

fn grade_for_accuracy(accuracy: f64) -> &'static str {
    if accuracy >= 95.0 {
        "A+"
    } else if accuracy >= 90.0 {
        "A"
    } else if accuracy >= 85.0 {
        "A-"
    } else if accuracy >= 80.0 {
        "B+"
    } else if accuracy >= 75.0 {
        "B"
    } else if accuracy >= 70.0 {
        "B-"
    } else if accuracy >= 62.0 {
        "C+"
    } else if accuracy >= 54.0 {
        "C"
    } else if accuracy >= 45.0 {
        "D"
    } else {
        "F"
    }
}

/// Estimates a Chess.com-style game performance rating in `[200, 3200]`
/// from move accuracy and optional player / opponent Elo context.
pub fn estimate_game_rating(
    accuracy: f64,
    player_elo: Option<i32>,
    opponent_elo: Option<i32>,
) -> i32 {
    let acc = if accuracy.is_finite() {
        accuracy.clamp(0.0, 100.0)
    } else {
        50.0
    };
    let norm = acc / 100.0;
    let intrinsic = 200.0 + 2800.0 * norm.powf(1.9);

    let raw = match (player_elo, opponent_elo) {
        (Some(p), Some(o)) => {
            let base = (p.saturating_add(o) / 2).clamp(400, 2900) as f64;
            0.60 * intrinsic + 0.40 * (base + (acc - 75.0) * 12.0)
        }
        (Some(e), None) | (None, Some(e)) => {
            let base = e.clamp(400, 2900) as f64;
            0.60 * intrinsic + 0.40 * (base + (acc - 75.0) * 12.0)
        }
        (None, None) => intrinsic,
    };

    (raw.round() as i32).clamp(200, 3200)
}

fn build_phase_grades(
    opening_accs: &[f64],
    middlegame_accs: &[f64],
    endgame_accs: &[f64],
) -> Vec<PhaseGrade> {
    let phases = [
        ("opening", opening_accs),
        ("middlegame", middlegame_accs),
        ("endgame", endgame_accs),
    ];
    phases
        .into_iter()
        .map(|(phase, accs)| {
            let accuracy = blended_accuracy(accs);
            let grade = accuracy.map(|a| grade_for_accuracy(a).to_string());
            PhaseGrade {
                phase: phase.to_string(),
                accuracy,
                grade,
                moves_count: accs.len() as u32,
            }
        })
        .collect()
}

fn build_summary_line(
    white: &SideReviewSummary,
    black: &SideReviewSummary,
    opening_name: Option<&str>,
    plies: &[GameReviewPly],
    lang: &str,
) -> String {
    let is_en = lang == "en";
    if plies.is_empty() {
        return if is_en {
            "No moves to review in this game.".to_string()
        } else {
            "Aucun coup à analyser dans cette partie.".to_string()
        };
    }

    let total_blunders = white.counts.blunder + black.counts.blunder;
    let total_misses = white.counts.miss + black.counts.miss;
    let total_brilliants = white.counts.brilliant + black.counts.brilliant;

    if total_brilliants > 0 {
        let brilliant_ply = plies.iter().find(|p| p.classification == "brilliant");
        if let Some(bp) = brilliant_ply {
            let side_label = match (bp.mover_color.as_str(), is_en) {
                ("white", true) => "White",
                (_, true) => "Black",
                ("white", false) => "Les Blancs",
                (_, false) => "Les Noirs",
            };
            return if is_en {
                format!(
                    "{side_label} sparkled with a brilliant move ({}) in a {:.1}% vs {:.1}% accuracy battle.",
                    bp.played_san, white.accuracy, black.accuracy
                )
            } else {
                format!(
                    "{side_label} ont brillé avec un coup brillant ({}) dans un duel à {:.1}% contre {:.1}% de précision.",
                    bp.played_san, white.accuracy, black.accuracy
                )
            };
        }
    }

    if total_blunders == 0 && total_misses == 0 && white.accuracy >= 88.0 && black.accuracy >= 88.0
    {
        return if is_en {
            format!(
                "A high-precision game from both sides ({:.1}% vs {:.1}%) with no major blunders.",
                white.accuracy, black.accuracy
            )
        } else {
            format!(
                "Partie très précise des deux côtés ({:.1}% contre {:.1}%) sans gaffe majeure.",
                white.accuracy, black.accuracy
            )
        };
    }

    if let Some(first_turning) = plies
        .iter()
        .find(|p| matches!(p.classification.as_str(), "blunder" | "miss"))
    {
        let move_num = first_turning.ply.div_ceil(2);
        let prefix = if first_turning.mover_color == "white" {
            format!("{move_num}.")
        } else {
            format!("{move_num}...")
        };
        if total_blunders + total_misses >= 3 {
            return if is_en {
                format!(
                    "A wild tactical battle turning on {prefix}{} with chances for both sides ({:.1}% vs {:.1}%).",
                    first_turning.played_san, white.accuracy, black.accuracy
                )
            } else {
                format!(
                    "Bataille tactique animée basculant sur {prefix}{} avec des occasions des deux côtés ({:.1}% contre {:.1}%).",
                    first_turning.played_san, white.accuracy, black.accuracy
                )
            };
        }
        return if is_en {
            format!(
                "The decisive turning point came on {prefix}{} ({:.1}% vs {:.1}% accuracy).",
                first_turning.played_san, white.accuracy, black.accuracy
            )
        } else {
            format!(
                "Le tournant décisif s'est joué sur {prefix}{} ({:.1}% contre {:.1}% de précision).",
                first_turning.played_san, white.accuracy, black.accuracy
            )
        };
    }

    if let Some(opening) = opening_name {
        return if is_en {
            format!(
                "Solid struggle in the {opening} with {:.1}% accuracy for White and {:.1}% for Black.",
                white.accuracy, black.accuracy
            )
        } else {
            format!(
                "Combat solide dans {opening} ({:.1}% de précision pour les Blancs, {:.1}% pour les Noirs).",
                white.accuracy, black.accuracy
            )
        };
    }

    if is_en {
        format!(
            "White finished at {:.1}% accuracy and Black at {:.1}%.",
            white.accuracy, black.accuracy
        )
    } else {
        format!(
            "Les Blancs terminent à {:.1}% de précision et les Noirs à {:.1}%.",
            white.accuracy, black.accuracy
        )
    }
}

// ---------------------------------------------------------------------------
// Chess position, sacrifice & tactical helpers
// ---------------------------------------------------------------------------

fn parse_position(fen_str: &str) -> Result<(Chess, CastlingMode), Error> {
    let trimmed = fen_str.trim();
    let effective = if trimmed.is_empty() {
        STANDARD_START_FEN
    } else {
        trimmed
    };
    let fen: Fen = effective.parse()?;
    let setup = fen.as_setup().clone();
    let castling_mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)?;
    Ok((pos, castling_mode))
}

fn normalize_uci_str(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn parse_uci_move(pos: &Chess, raw_uci: &str) -> Option<Move> {
    let norm = normalize_uci_str(raw_uci);
    if norm.is_empty() {
        return None;
    }
    let uci = UciMove::from_ascii(norm.as_bytes()).ok()?;
    uci.to_move(pos).ok()
}

fn move_dest_square(mv: &Move) -> Square {
    match *mv {
        Move::Castle { king, rook } => {
            let file = if rook.file() > king.file() {
                File::G
            } else {
                File::C
            };
            Square::from_coords(file, king.rank())
        }
        other => other.to(),
    }
}

fn move_endpoints(mv: &Move) -> Option<(String, String)> {
    let from = mv.from()?;
    let to = move_dest_square(mv);
    Some((from.to_string(), to.to_string()))
}

fn uci_arrow(pos: &Chess, raw_uci: &str, color: &str) -> Option<ConceptArrow> {
    let mv = parse_uci_move(pos, raw_uci)?;
    let (from, to) = move_endpoints(&mv)?;
    Some(ConceptArrow {
        from,
        to,
        color: color.to_string(),
    })
}

/// Builds the null-move position (flipping side-to-move and clearing en passant square).
/// Returns `None` if the side to move is in check or the resulting position is illegal/game-over.
pub fn build_null_move_position(pos: &Chess) -> Option<(Chess, String)> {
    if pos.is_check() || pos.is_game_over() {
        return None;
    }
    let mut setup = pos.to_setup(EnPassantMode::Legal);
    setup.turn = !setup.turn;
    setup.ep_square = None;
    let castling_mode = CastlingMode::detect(&setup);
    let flipped = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
        .ok()?;
    if flipped.is_game_over() {
        return None;
    }
    let flipped_fen = Fen::from_position(&flipped, EnPassantMode::Legal).to_string();
    Some((flipped, flipped_fen))
}

fn piece_cp_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 0,
    }
}

fn piece_unit_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

fn material_units_for_side(pos: &Chess, side: Color) -> i32 {
    let m = pos.board().material().map(|p| {
        p.pawn as i32
            + p.knight as i32 * 3
            + p.bishop as i32 * 3
            + p.rook as i32 * 5
            + p.queen as i32 * 9
    });
    if side == Color::White {
        m.white - m.black
    } else {
        m.black - m.white
    }
}

fn material_eval_cp_pov(pos: &Chess) -> i32 {
    if pos.is_checkmate() {
        return -10_000;
    }
    let board = pos.board();
    let score_side = |c: Color| -> i32 {
        let mut total = 0;
        for role in [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
        ] {
            total +=
                (board.by_role(role) & board.by_color(c)).count() as i32 * piece_cp_value(role);
        }
        total
    };
    score_side(pos.turn()) - score_side(!pos.turn())
}

fn bounded_qsearch(pos: &Chess, mut alpha: i32, beta: i32, depth_left: u8) -> i32 {
    let stand_pat = material_eval_cp_pov(pos);
    if depth_left == 0 || stand_pat >= beta {
        return stand_pat.min(beta);
    }
    if alpha < stand_pat {
        alpha = stand_pat;
    }

    let mut captures: Vec<Move> = pos
        .legal_moves()
        .into_iter()
        .filter(|m| m.is_capture())
        .collect();
    captures.sort_by(|a, b| {
        let av = a.capture().map(piece_cp_value).unwrap_or(0);
        let bv = b.capture().map(piece_cp_value).unwrap_or(0);
        bv.cmp(&av)
    });

    for capture in captures {
        let mut next = pos.clone();
        next.play_unchecked(capture);
        let score = -bounded_qsearch(&next, -beta, -alpha, depth_left - 1);
        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }

    alpha
}

fn naive_eval_bounded(pos: &Chess) -> i32 {
    let legal = pos.legal_moves();
    if legal.is_empty() {
        return if pos.is_checkmate() { -10_000 } else { 0 };
    }
    let mut best = -QSEARCH_INF;
    for mv in legal {
        let mut next = pos.clone();
        next.play_unchecked(mv);
        let score = -bounded_qsearch(&next, -QSEARCH_INF, -best, MAX_QSEARCH_DEPTH);
        if score > best {
            best = score;
        }
    }
    best
}

/// Depth-bounded sacrifice detector matching `crate::chess::naive_eval`'s material sacrifice
/// semantics (`prev_eval > cur_eval + 100`) while guaranteeing bounded execution time.
pub fn is_sacrifice_move(prev_pos: &Chess, cur_pos: &Chess) -> bool {
    if cur_pos.is_game_over() {
        return false;
    }
    let prev_eval = naive_eval_bounded(prev_pos);
    let cur_eval = -naive_eval_bounded(cur_pos);
    prev_eval > cur_eval + 100
}

fn is_piece_vulnerable_on(pos: &Chess, sq: Square, owner: Color) -> bool {
    let board = pos.board();
    if board.color_at(sq) != Some(owner) {
        return false;
    }
    let Some(role) = board.role_at(sq) else {
        return false;
    };
    if !matches!(role, Role::Knight | Role::Bishop | Role::Rook | Role::Queen) {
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
    let target_val = piece_unit_value(role);
    attackers.into_iter().any(|att_sq| {
        board
            .role_at(att_sq)
            .is_some_and(|r| piece_unit_value(r) < target_val)
    })
}

fn best_pv_has_tactical_gain(
    pos_before: &Chess,
    best_move: Option<&Move>,
    best_pv_uci: &[String],
    mover: Color,
) -> bool {
    let start_mat = material_units_for_side(pos_before, mover);

    let mut sim_pos = pos_before.clone();
    let mut plies_played = 0usize;
    let mut last_to: Option<Square> = None;
    let mut last_mover_val = 0i32;

    for token in best_pv_uci.iter().take(6) {
        let Some(mv) = parse_uci_move(&sim_pos, token) else {
            break;
        };
        last_to = Some(move_dest_square(&mv));
        last_mover_val = piece_unit_value(mv.role());
        sim_pos.play_unchecked(mv);
        plies_played += 1;
    }

    if plies_played > 0 {
        if sim_pos.is_checkmate() && sim_pos.turn() != mover {
            return true;
        }
        let mut net_gain = material_units_for_side(&sim_pos, mover) - start_mat;
        if sim_pos.turn() != mover {
            if let Some(sq) = last_to {
                let opp_recaptures =
                    sim_pos
                        .board()
                        .attacks_to(sq, !mover, sim_pos.board().occupied());
                if !opp_recaptures.is_empty() {
                    net_gain -= last_mover_val;
                }
            }
        }
        if net_gain >= 2 {
            return true;
        }
    }

    if let Some(bm) = best_move {
        let mut after_best = pos_before.clone();
        after_best.play_unchecked(*bm);
        if after_best.is_checkmate() {
            return true;
        }
        if let Some(captured_role) = bm.capture() {
            let captured_val = piece_unit_value(captured_role);
            let attacker_val = piece_unit_value(bm.role());
            let opp_recaptures = after_best.board().attacks_to(
                move_dest_square(bm),
                !mover,
                after_best.board().occupied(),
            );
            let safe_gain = if opp_recaptures.is_empty() {
                captured_val
            } else {
                captured_val - attacker_val
            };
            if safe_gain >= 2 {
                return true;
            }
        }
        if after_best.is_check() {
            let board = after_best.board();
            let creates_fork = board.by_color(!mover).into_iter().any(|sq| {
                is_piece_vulnerable_on(&after_best, sq, !mover)
                    && !is_piece_vulnerable_on(pos_before, sq, !mover)
            });
            if creates_fork {
                return true;
            }
        }
    }

    false
}

fn is_simple_retreat(pos_after: &Chess, mv: &Move, mover: Color) -> bool {
    if mv.is_capture() || pos_after.is_check() || mv.is_castle() {
        return false;
    }
    let Some(from) = mv.from() else {
        return false;
    };
    let to = move_dest_square(mv);
    match mover {
        Color::White => to.rank() < from.rank(),
        Color::Black => to.rank() > from.rank(),
    }
}

fn has_mate_in_1(pos: &Chess) -> bool {
    for mv in pos.legal_moves() {
        let mut next = pos.clone();
        next.play_unchecked(mv);
        if next.is_checkmate() {
            return true;
        }
    }
    false
}

fn creates_direct_mate_in_1_threat(pos_before: &Chess, pos_after: &Chess) -> bool {
    if pos_after.is_game_over() || pos_after.is_check() {
        return false;
    }
    let Some((flipped_after, _)) = build_null_move_position(pos_after) else {
        return false;
    };
    has_mate_in_1(&flipped_after) && !has_mate_in_1(pos_before)
}

fn motif_identity(m: &TacticalMotif) -> String {
    match m {
        TacticalMotif::AbsolutePin {
            color,
            pinner_square,
            pinned_square,
            target_square,
            ..
        } => format!("ap:{color}:{pinner_square}:{pinned_square}:{target_square}"),
        TacticalMotif::RelativePin {
            color,
            pinner_square,
            pinned_square,
            target_square,
            ..
        } => format!("rp:{color}:{pinner_square}:{pinned_square}:{target_square}"),
        TacticalMotif::Fork {
            color,
            attacker_square,
            target_squares,
            ..
        } => format!("fk:{color}:{attacker_square}:{}", target_squares.join(",")),
        TacticalMotif::OverloadedDefender {
            color,
            defender_square,
            defended_squares,
            ..
        } => format!(
            "ov:{color}:{defender_square}:{}",
            defended_squares.join(",")
        ),
    }
}

fn creates_new_mover_tactical_motif(
    before_facts: &PositionFacts,
    after_facts: &PositionFacts,
    mover: Color,
) -> bool {
    let mover_str = if mover == Color::White {
        "white"
    } else {
        "black"
    };
    let opp_str = if mover == Color::White {
        "black"
    } else {
        "white"
    };
    let before_keys: BTreeSet<String> = before_facts
        .tactical_motifs
        .iter()
        .map(motif_identity)
        .collect();

    after_facts.tactical_motifs.iter().any(|m| {
        if before_keys.contains(&motif_identity(m)) {
            return false;
        }
        match m {
            TacticalMotif::AbsolutePin { color, .. }
            | TacticalMotif::RelativePin { color, .. }
            | TacticalMotif::Fork { color, .. } => color == mover_str,
            TacticalMotif::OverloadedDefender { color, .. } => color == opp_str,
        }
    })
}

fn status_bucket(ep: f64) -> i8 {
    if ep < 0.35 {
        -1
    } else if ep > 0.65 {
        1
    } else {
        0
    }
}

fn is_uci_move_capture(pos: &Chess, uci_opt: Option<&String>) -> bool {
    let Some(uci_str) = uci_opt else {
        return false;
    };
    parse_uci_move(pos, uci_str)
        .map(|m| m.is_capture())
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// 11-class pure move classification engine
// ---------------------------------------------------------------------------

pub struct MoveClassificationContext<'a> {
    pub pos_before: &'a Chess,
    pub pos_after: &'a Chess,
    pub castling_mode: CastlingMode,
    pub played_move: Move,
    pub played_uci: &'a str,
    pub best_uci: &'a str,
    pub best_pv_uci: &'a [String],
    pub eval_before_cp: i32,
    pub ep_before: f64,
    pub ep_after: f64,
    pub ep_loss: f64,
    pub ep_second_best: Option<f64>,
    pub after_opp_ep_gap: Option<f64>,
    pub prev_ply_ep_loss: f64,
    pub prev_move_was_capture: bool,
    pub prev_move_dest: Option<Square>,
    pub in_book_prefix: bool,
    pub is_sacrifice: bool,
}

/// Deterministic 11-class Chess.com-inspired move classifier:
/// `book`, `brilliant`, `great`, `best`, `excellent`, `good`,
/// `inaccuracy`, `mistake`, `miss`, `blunder`, `tricky`.
pub fn classify_review_move(ctx: &MoveClassificationContext<'_>) -> &'static str {
    let mover = ctx.pos_before.turn();
    let best_move = parse_uci_move(ctx.pos_before, ctx.best_uci);
    let played_matches_best = best_move
        .map(|bm| bm == ctx.played_move)
        .unwrap_or_else(|| {
            !ctx.best_uci.trim().is_empty()
                && normalize_uci_str(ctx.played_uci) == normalize_uci_str(ctx.best_uci)
        });

    // 1. Book (contiguous from ply 1, recognized opening, non-blunderous theory move)
    if ctx.in_book_prefix && ctx.ep_after >= 0.35 && ctx.ep_loss <= 0.08 {
        return "book";
    }

    // 2. Brilliant (accurate, critical material sacrifice — must be the best move,
    //    not already trivially crushing, not losing, and meaningfully better than PV2 when known)
    let brilliant_is_critical = ctx
        .ep_second_best
        .is_none_or(|ep2| (ctx.ep_before - ep2) >= 0.08);
    if played_matches_best
        && ctx.ep_loss <= 0.015
        && ctx.is_sacrifice
        && ctx.eval_before_cp < 350
        && ctx.ep_before < 0.82
        && ctx.ep_after >= 0.45
        && brilliant_is_critical
    {
        return "brilliant";
    }

    // 3. Great (MultiPV >= 2 unique best move that flips game status: losing->equal or equal->winning)
    if played_matches_best && ctx.ep_loss <= 0.05 {
        if let Some(ep_second) = ctx.ep_second_best {
            if (ctx.ep_before - ep_second) >= 0.15
                && status_bucket(ctx.ep_before) > status_bucket(ep_second)
            {
                return "great";
            }
        }
    }

    // 4. Miss (ep_loss >= 0.12 missing forced mate, tactical material gain, or punishing opponent's mistake)
    if !played_matches_best && ctx.ep_loss >= 0.12 {
        let missed_mate = ctx.eval_before_cp >= 950;
        let missed_opponent_blunder = ctx.prev_ply_ep_loss >= 0.15;
        let missed_tactical_gain =
            best_pv_has_tactical_gain(ctx.pos_before, best_move.as_ref(), ctx.best_pv_uci, mover);
        if missed_mate || missed_opponent_blunder || missed_tactical_gain {
            return "miss";
        }
    }

    // 5. Tricky (0.02 < ep_loss <= 0.10, not simple recapture/retreat, sacrifice or tactical motif/mate threat)
    if !played_matches_best && ctx.ep_loss > 0.02 && ctx.ep_loss <= 0.10 {
        let dest = move_dest_square(&ctx.played_move);
        let is_simple_recapture = ctx.played_move.is_capture()
            && ctx.prev_move_was_capture
            && ctx.prev_move_dest == Some(dest);
        let is_retreat = is_simple_retreat(ctx.pos_after, &ctx.played_move, mover);

        if !is_simple_recapture && !is_retreat {
            let demands_accurate_reply = ctx.after_opp_ep_gap.is_none_or(|gap| gap >= 0.06);
            if demands_accurate_reply {
                let creates_pressure = if ctx.is_sacrifice
                    || creates_direct_mate_in_1_threat(ctx.pos_before, ctx.pos_after)
                {
                    true
                } else {
                    let before_facts =
                        extract_position_facts_from_chess(ctx.pos_before, ctx.castling_mode);
                    let after_facts =
                        extract_position_facts_from_chess(ctx.pos_after, ctx.castling_mode);
                    creates_new_mover_tactical_motif(&before_facts, &after_facts, mover)
                };
                if creates_pressure {
                    return "tricky";
                }
            }
        }
    }

    // 6. Standard expected-points-loss thresholds
    if played_matches_best || ctx.ep_loss <= 0.005 {
        "best"
    } else if ctx.ep_loss <= 0.02 {
        "excellent"
    } else if ctx.ep_loss <= 0.05 {
        "good"
    } else if ctx.ep_loss <= 0.10 {
        "inaccuracy"
    } else if ctx.ep_loss <= 0.20 {
        "mistake"
    } else {
        "blunder"
    }
}

fn is_key_move_classification(classification: &str, ep_loss: f64) -> bool {
    matches!(
        classification,
        "brilliant" | "great" | "blunder" | "miss" | "mistake" | "tricky"
    ) || (classification == "inaccuracy" && ep_loss >= 0.07)
}

// ---------------------------------------------------------------------------
// ReviewEvaluator trait & UciReviewEvaluator (single-pass MultiPV=2 + threats)
// ---------------------------------------------------------------------------

pub trait ReviewEvaluator: Send {
    fn new_game(
        &mut self,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    fn evaluate(
        &mut self,
        position_fen: &str,
        start_fen: &str,
        moves: &[String],
        pos: &Chess,
        multipv: u16,
        go_mode: &GoMode,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> impl Future<Output = Result<EvaluatedPosition, Error>> + Send;

    fn shutdown(&mut self) -> impl Future<Output = Result<(), Error>> + Send;
}

#[derive(Debug, Clone)]
struct RawUciLine {
    multipv: u16,
    depth: u32,
    nodes: u64,
    nps: u32,
    score: Score,
    pv_uci: Vec<String>,
}

fn extract_raw_uci_line(attrs: Vec<UciInfoAttribute>) -> Option<RawUciLine> {
    let mut multipv: u16 = 1;
    let mut depth: u32 = 0;
    let mut nodes: u64 = 0;
    let mut nps: u32 = 0;
    let mut score: Option<Score> = None;
    let mut pv_uci: Vec<String> = Vec::new();

    for attr in attrs {
        match attr {
            UciInfoAttribute::MultiPv(mpv) => multipv = mpv,
            UciInfoAttribute::Depth(d) => depth = d,
            UciInfoAttribute::Nodes(n) => nodes = n,
            UciInfoAttribute::Nps(n) => nps = n.min(u64::from(u32::MAX)) as u32,
            UciInfoAttribute::Score(s) => score = Some(s),
            UciInfoAttribute::Pv(moves) => {
                pv_uci = moves
                    .into_iter()
                    .take(MAX_PV_LEN)
                    .map(|m| m.to_string())
                    .collect();
            }
            _ => {}
        }
    }

    let score = score?;
    if pv_uci.is_empty() {
        return None;
    }
    if score.lower_bound == Some(true) || score.upper_bound == Some(true) {
        return None;
    }

    Some(RawUciLine {
        multipv,
        depth,
        nodes,
        nps,
        score,
        pv_uci,
    })
}

fn invert_white_pov_score(score: Score) -> Score {
    let new_value = match score.value {
        ScoreValue::Cp(x) => ScoreValue::Cp(x.saturating_neg()),
        ScoreValue::Mate(x) => ScoreValue::Mate(x.saturating_neg()),
    };
    let new_wdl = score.wdl.map(|(w, d, l)| (l, d, w));
    Score {
        value: new_value,
        wdl: new_wdl,
        ..score
    }
}

fn finalize_raw_uci_line(raw: RawUciLine, pos: &Chess) -> Option<BestMoves> {
    let mut sim = pos.clone();
    let turn = sim.turn();
    let mut san_moves = Vec::with_capacity(raw.pv_uci.len());
    let mut uci_moves = Vec::with_capacity(raw.pv_uci.len());

    for uci_str in &raw.pv_uci {
        let Ok(uci) = UciMove::from_ascii(uci_str.as_bytes()) else {
            break;
        };
        let Ok(mv) = uci.to_move(&sim) else {
            break;
        };
        let san = SanPlus::from_move_and_play_unchecked(&mut sim, mv);
        san_moves.push(san.to_string());
        uci_moves.push(uci_str.clone());
    }

    if san_moves.is_empty() {
        return None;
    }

    let score = if turn == Color::Black {
        invert_white_pov_score(raw.score)
    } else {
        raw.score
    };

    Some(BestMoves {
        nodes: raw.nodes,
        depth: raw.depth,
        score,
        uci_moves,
        san_moves,
        multipv: raw.multipv,
        nps: raw.nps,
    })
}

/// Persistent single-process UCI evaluator for Game Review.
/// Supports dynamic MultiPV switching (MultiPV=2 main pass, MultiPV=1 threat probes),
/// disabled UCI logging, clamped Hash/Threads, preemptive `Notify` cancel, and clean termination.
pub struct UciReviewEvaluator {
    base: BaseEngine,
    reader: EngineReader,
    current_multipv: u16,
    last_chess960: Option<bool>,
}

impl UciReviewEvaluator {
    pub async fn spawn(
        engine_path: PathBuf,
        engine_options: &[EngineOption],
    ) -> Result<Self, Error> {
        let mut base = BaseEngine::spawn(engine_path).await?;
        base.disable_logging();
        base.init_uci().await?;

        let cpu_count = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let safe_options = clamp_batch_engine_options(engine_options, cpu_count);

        for opt in &safe_options {
            let _ = base.set_option(&opt.name, &opt.value).await;
        }
        base.set_option("MultiPV", 2u16).await?;
        base.send("isready").await?;
        base.wait_for("readyok").await?;

        let reader = base.take_reader().ok_or(Error::EngineDisconnected)?;

        Ok(Self {
            base,
            reader,
            current_multipv: 2,
            last_chess960: None,
        })
    }

    async fn wait_ready(
        &mut self,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> Result<(), Error> {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }

        self.base.send("isready").await?;
        let deadline = tokio::time::sleep(READY_TIMEOUT);
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                biased;
                _ = &mut notified => {
                    let _ = self.base.stop().await;
                    return Err(Error::AnalysisCancelled);
                }
                _ = &mut deadline => {
                    let _ = self.base.stop().await;
                    return Err(Error::EngineDisconnected);
                }
                line_res = self.reader.next_line() => {
                    let Some(line) = line_res? else {
                        return Err(Error::EngineDisconnected);
                    };
                    if line.trim_start().starts_with("readyok") {
                        return Ok(());
                    }
                }
            }
        }
    }
}

fn is_bestmove_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed == "bestmove" || trimmed.starts_with("bestmove ")
}

fn draw_fallback_evaluation() -> EvaluatedPosition {
    EvaluatedPosition {
        best_lines: vec![BestMoves {
            depth: 0,
            score: Score {
                value: ScoreValue::Cp(0),
                wdl: None,
                lower_bound: None,
                upper_bound: None,
            },
            uci_moves: Vec::new(),
            san_moves: Vec::new(),
            multipv: 1,
            ..BestMoves::default()
        }],
    }
}

impl ReviewEvaluator for UciReviewEvaluator {
    async fn new_game(&mut self, cancel: &AtomicBool, cancel_notify: &Notify) -> Result<(), Error> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }
        self.base.send("ucinewgame").await?;
        self.wait_ready(cancel, cancel_notify).await
    }

    async fn evaluate(
        &mut self,
        position_fen: &str,
        start_fen: &str,
        moves: &[String],
        pos: &Chess,
        multipv: u16,
        go_mode: &GoMode,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> Result<EvaluatedPosition, Error> {
        if pos.is_game_over() {
            return Ok(terminal_evaluation(pos));
        }

        let is_960 = start_fen
            .parse::<Fen>()
            .or_else(|_| position_fen.parse::<Fen>())
            .ok()
            .map(|f| CastlingMode::detect(f.as_setup()).is_chess960())
            .unwrap_or(false);
        let real_multipv = multipv.min(pos.legal_moves().len() as u16).max(1);
        let mut options_changed = false;

        if self.last_chess960 != Some(is_960) {
            self.base
                .set_option("UCI_Chess960", if is_960 { "true" } else { "false" })
                .await?;
            self.last_chess960 = Some(is_960);
            options_changed = true;
        }

        if self.current_multipv != real_multipv {
            self.base.set_option("MultiPV", real_multipv).await?;
            self.current_multipv = real_multipv;
            options_changed = true;
        }

        if options_changed {
            self.wait_ready(cancel, cancel_notify).await?;
        }

        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }

        // Send full game move history (start_fen + moves) so Stockfish accurately
        // detects 3-fold repetitions, perpetual checks, and 50-move rule draws.
        self.base.set_position(start_fen, moves).await?;
        self.base.go(go_mode).await?;

        let eval_timeout = match go_mode {
            GoMode::Depth(d) if *d <= NULL_MOVE_PROBE_DEPTH => THREAT_EVAL_TIMEOUT,
            GoMode::Time(ms) => Duration::from_millis((*ms as u64).saturating_add(5_000)),
            _ => MAIN_EVAL_TIMEOUT,
        };
        let eval_deadline = tokio::time::sleep(eval_timeout);
        tokio::pin!(eval_deadline);

        let mut best_raw: Vec<RawUciLine> = Vec::new();
        let mut pending: Vec<RawUciLine> = Vec::new();
        let mut latest_by_mpv: BTreeMap<u16, RawUciLine> = BTreeMap::new();
        let mut last_depth = 0u32;
        let mut timed_out = false;

        loop {
            tokio::select! {
                biased;
                _ = &mut notified => {
                    let _ = self.base.stop().await;
                    return Err(Error::AnalysisCancelled);
                }
                _ = &mut eval_deadline => {
                    timed_out = true;
                    let _ = self.base.stop().await;
                    break;
                }
                line_res = self.reader.next_line() => {
                    let Some(line) = line_res? else {
                        return Err(Error::EngineDisconnected);
                    };
                    if is_bestmove_line(&line) {
                        if best_raw.is_empty() && !pending.is_empty() {
                            best_raw = pending;
                        }
                        break;
                    }
                    if let UciMessage::Info(attrs) = parse_one(&line) {
                        if let Some(raw) = extract_raw_uci_line(attrs) {
                            let cur_multipv = raw.multipv;
                            let cur_depth = raw.depth;
                            latest_by_mpv.insert(cur_multipv, raw.clone());
                            if cur_multipv as usize == pending.len() + 1 {
                                pending.push(raw);
                                if cur_multipv == real_multipv {
                                    if pending.iter().all(|x| x.depth == cur_depth)
                                        && cur_depth >= last_depth
                                    {
                                        best_raw = pending.clone();
                                        last_depth = cur_depth;
                                    }
                                    pending.clear();
                                }
                            } else if cur_multipv == 1 {
                                pending.clear();
                                pending.push(raw);
                                if real_multipv == 1 && cur_depth >= last_depth {
                                    best_raw = pending.clone();
                                    last_depth = cur_depth;
                                    pending.clear();
                                }
                            }
                        }
                    }
                }
            }
        }

        // If a single position hit its safety timeout, drain until `bestmove` arrives
        // so the engine stays synchronized for the remaining positions in the game.
        if timed_out {
            let drain_deadline = tokio::time::sleep(STOP_DRAIN_TIMEOUT);
            tokio::pin!(drain_deadline);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut notified => {
                        return Err(Error::AnalysisCancelled);
                    }
                    _ = &mut drain_deadline => {
                        break;
                    }
                    line_res = self.reader.next_line() => {
                        let Some(line) = line_res? else {
                            return Err(Error::EngineDisconnected);
                        };
                        if is_bestmove_line(&line) {
                            break;
                        }
                        if let UciMessage::Info(attrs) = parse_one(&line) {
                            if let Some(raw) = extract_raw_uci_line(attrs) {
                                latest_by_mpv.insert(raw.multipv, raw);
                            }
                        }
                    }
                }
            }
        }

        if best_raw.is_empty() && !latest_by_mpv.is_empty() {
            best_raw = latest_by_mpv
                .into_values()
                .take(real_multipv as usize)
                .collect();
        }

        let best_lines: Vec<BestMoves> = best_raw
            .into_iter()
            .filter_map(|raw| finalize_raw_uci_line(raw, pos))
            .collect();

        if best_lines.is_empty() {
            return Ok(draw_fallback_evaluation());
        }

        Ok(EvaluatedPosition { best_lines })
    }

    async fn shutdown(&mut self) -> Result<(), Error> {
        self.base.terminate().await;
        Ok(())
    }
}

/// Zero-subprocess evaluator backed by precomputed evaluations (e.g. from en-croissant's
/// native Analysis Report or already-evaluated TreeNodes).
struct PrecomputedReviewEvaluator<'a> {
    evals: &'a [PrecomputedPositionEval],
}

impl<'a> PrecomputedReviewEvaluator<'a> {
    fn new(evals: &'a [PrecomputedPositionEval]) -> Self {
        Self { evals }
    }
}

fn precomputed_to_evaluated(pre: &PrecomputedPositionEval, pos: &Chess) -> EvaluatedPosition {
    let mut best_lines: Vec<BestMoves> = Vec::with_capacity(pre.lines.len());
    for (idx, line) in pre.lines.iter().enumerate() {
        let score_value = if let Some(m) = line.score_mate {
            ScoreValue::Mate(m)
        } else if let Some(cp) = line.score_cp {
            ScoreValue::Cp(cp)
        } else {
            continue;
        };

        let mut sim = pos.clone();
        let mut uci_moves = Vec::with_capacity(line.uci_moves.len().min(MAX_PV_LEN));
        let mut san_moves = Vec::with_capacity(line.uci_moves.len().min(MAX_PV_LEN));
        for raw_uci in line.uci_moves.iter().take(MAX_PV_LEN) {
            let norm = normalize_uci_str(raw_uci);
            let Ok(uci) = UciMove::from_ascii(norm.as_bytes()) else {
                break;
            };
            let Ok(mv) = uci.to_move(&sim) else {
                break;
            };
            let san = SanPlus::from_move_and_play_unchecked(&mut sim, mv);
            uci_moves.push(norm);
            san_moves.push(san.to_string());
        }

        best_lines.push(BestMoves {
            depth: line.depth,
            score: Score {
                value: score_value,
                wdl: None,
                lower_bound: None,
                upper_bound: None,
            },
            uci_moves,
            san_moves,
            multipv: (idx + 1) as u16,
            ..BestMoves::default()
        });
    }

    if best_lines.is_empty() {
        draw_fallback_evaluation()
    } else {
        EvaluatedPosition { best_lines }
    }
}

impl ReviewEvaluator for PrecomputedReviewEvaluator<'_> {
    async fn new_game(&mut self, cancel: &AtomicBool, _cancel_notify: &Notify) -> Result<(), Error> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }
        Ok(())
    }

    async fn evaluate(
        &mut self,
        _position_fen: &str,
        _start_fen: &str,
        moves: &[String],
        pos: &Chess,
        _multipv: u16,
        _go_mode: &GoMode,
        cancel: &AtomicBool,
        _cancel_notify: &Notify,
    ) -> Result<EvaluatedPosition, Error> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }
        if pos.is_game_over() {
            return Ok(terminal_evaluation(pos));
        }
        let idx = moves.len();
        if let Some(pre) = self.evals.get(idx) {
            Ok(precomputed_to_evaluated(pre, pos))
        } else {
            Ok(draw_fallback_evaluation())
        }
    }

    async fn shutdown(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Instant 0ms Coach Bubble, Interactive Tokens & Dynamic Show Actions
// ---------------------------------------------------------------------------

fn plain_token(text: impl Into<String>) -> BubbleToken {
    BubbleToken {
        text: text.into(),
        highlight_squares: Vec::new(),
        arrows: Vec::new(),
        emphasis: None,
    }
}

fn interactive_token(
    text: impl Into<String>,
    highlight_squares: Vec<String>,
    arrows: Vec<ConceptArrow>,
    emphasis: &str,
) -> BubbleToken {
    BubbleToken {
        text: text.into(),
        highlight_squares,
        arrows,
        emphasis: Some(emphasis.to_string()),
    }
}

fn build_threat_summary(
    threat_san: &[String],
    score: &ScoreValue,
    opponent: Color,
    lang: &str,
) -> String {
    let first = threat_san.first().map(String::as_str).unwrap_or("...");
    let line_preview = threat_san
        .iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let is_mate = match *score {
        ScoreValue::Mate(m) => {
            (opponent == Color::White && m > 0) || (opponent == Color::Black && m < 0)
        }
        ScoreValue::Cp(_) => false,
    };

    if lang == "en" {
        if is_mate {
            format!("Opponent threatens forced mate starting with {line_preview}.")
        } else {
            format!("Opponent threatens {first} ({line_preview}).")
        }
    } else if is_mate {
        format!("L'adversaire menace un mat forcé via {line_preview}.")
    } else {
        format!("L'adversaire menace {first} ({line_preview}).")
    }
}

fn build_headline(
    classification: &str,
    played_san: &str,
    is_last_book_move: bool,
    lang: &str,
) -> String {
    let is_en = lang == "en";
    match classification {
        "book" => {
            if is_last_book_move {
                if is_en {
                    format!("Last book move: {played_san}")
                } else {
                    format!("Dernier coup théorique : {played_san}")
                }
            } else if is_en {
                format!("{played_san} is a book move")
            } else {
                format!("{played_san} est un coup théorique")
            }
        }
        "brilliant" => {
            if is_en {
                format!("{played_san} is a brilliant move!!")
            } else {
                format!("{played_san} est un coup brillant !!")
            }
        }
        "great" => {
            if is_en {
                format!("{played_san} is a great move!")
            } else {
                format!("{played_san} est un coup remarquable !")
            }
        }
        "best" => {
            if is_en {
                format!("{played_san} is the best move")
            } else {
                format!("{played_san} est le meilleur coup")
            }
        }
        "excellent" => {
            if is_en {
                format!("{played_san} is an excellent move")
            } else {
                format!("{played_san} est un excellent coup")
            }
        }
        "good" => {
            if is_en {
                format!("{played_san} is a good move")
            } else {
                format!("{played_san} est un bon coup")
            }
        }
        "tricky" => {
            if is_en {
                format!("{played_san} sets a tactical trap")
            } else {
                format!("{played_san} tend un piège tactique")
            }
        }
        "inaccuracy" => {
            if is_en {
                format!("{played_san} is an inaccuracy")
            } else {
                format!("{played_san} est une imprécision")
            }
        }
        "mistake" => {
            if is_en {
                format!("{played_san} is a mistake")
            } else {
                format!("{played_san} est une erreur")
            }
        }
        "miss" => {
            if is_en {
                format!("{played_san} misses a key opportunity")
            } else {
                format!("{played_san} manque une occasion décisive")
            }
        }
        _ => {
            if is_en {
                format!("{played_san} is a blunder")
            } else {
                format!("{played_san} est une gaffe")
            }
        }
    }
}

fn extract_concepts_summary_tags(
    classification: &str,
    concepts: Option<&MoveComparisonConcepts>,
    is_sacrifice: bool,
    has_null_threat: bool,
) -> Vec<String> {
    let mut tags: BTreeSet<String> = BTreeSet::new();

    if classification == "book" {
        tags.insert("opening_book".to_string());
    }
    if is_sacrifice && matches!(classification, "brilliant" | "tricky") {
        tags.insert("sacrifice".to_string());
    }
    if has_null_threat {
        tags.insert("opponent_threat".to_string());
    }

    if let Some(c) = concepts {
        for d in &c.deltas {
            match d.code.as_str() {
                "played_allows_mate" => {
                    tags.insert("allowed_mate".to_string());
                }
                "best_forces_checkmate" => {
                    tags.insert("missed_mate".to_string());
                }
                "new_vulnerable_piece" => {
                    tags.insert("hanging_piece".to_string());
                }
                "allows_fork" | "best_creates_fork" => {
                    tags.insert("fork".to_string());
                }
                "allows_absolute_pin"
                | "allows_relative_pin"
                | "best_creates_absolute_pin"
                | "best_creates_relative_pin" => {
                    tags.insert("pin".to_string());
                }
                "creates_overloaded_defender" | "best_overloads_defender" => {
                    tags.insert("overloaded_defender".to_string());
                }
                "threat_neutralized_by_best" => {
                    tags.insert("prophylaxis".to_string());
                }
                "best_wins_material" => {
                    tags.insert("material_gain".to_string());
                }
                "king_shield_weakened"
                | "king_file_opened"
                | "king_ring_pressure_increased"
                | "best_castles_king"
                | "best_reduces_king_pressure"
                | "best_attacks_enemy_king" => {
                    tags.insert("king_safety".to_string());
                }
                "best_creates_passed_pawn" => {
                    tags.insert("passed_pawn".to_string());
                }
                "structure_weakened_isolated" | "structure_weakened_doubled" => {
                    tags.insert("pawn_structure".to_string());
                }
                "best_develops_minor" => {
                    tags.insert("development".to_string());
                }
                "best_rook_to_seventh" | "best_rook_open_file" => {
                    tags.insert("rook_activity".to_string());
                }
                _ => {}
            }
        }
        if c.refutation_outcome
            .as_ref()
            .is_some_and(|r| r.ends_in_checkmate)
        {
            tags.insert("allowed_mate".to_string());
        }
    }

    tags.into_iter().take(5).collect()
}

fn has_delta(concepts: Option<&MoveComparisonConcepts>, codes: &[&str]) -> bool {
    concepts.is_some_and(|c| c.deltas.iter().any(|d| codes.contains(&d.code.as_str())))
}

fn find_delta<'a>(
    concepts: Option<&'a MoveComparisonConcepts>,
    codes: &[&str],
) -> Option<&'a ConceptDelta> {
    concepts.and_then(|c| c.deltas.iter().find(|d| codes.contains(&d.code.as_str())))
}

fn label_show(kind_key: &str, lang: &str) -> String {
    let is_en = lang == "en";
    match kind_key {
        "mate" => {
            if is_en {
                "Show mate"
            } else {
                "Voir le mat"
            }
        }
        "fork" => {
            if is_en {
                "Show fork"
            } else {
                "Voir la fourchette"
            }
        }
        "pin" => {
            if is_en {
                "Show pin"
            } else {
                "Voir le clouage"
            }
        }
        "lost_piece" => {
            if is_en {
                "Show lost piece"
            } else {
                "Voir la pièce perdue"
            }
        }
        "threat" => {
            if is_en {
                "Show threat"
            } else {
                "Voir la menace"
            }
        }
        "refutation" => {
            if is_en {
                "Show refutation"
            } else {
                "Voir la réfutation"
            }
        }
        "best_line" => {
            if is_en {
                "Best line"
            } else {
                "Meilleure suite"
            }
        }
        _ => {
            if is_en {
                "Show idea"
            } else {
                "Voir l'idée"
            }
        }
    }
    .to_string()
}

fn white_pov_is_forced_mate_for(score: &ScoreValue, side: Color) -> bool {
    match *score {
        ScoreValue::Mate(m) => match side {
            Color::White => m > 0,
            Color::Black => m < 0,
        },
        ScoreValue::Cp(_) => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_show_and_best_actions(
    classification: &str,
    played_matches_best: bool,
    before_mover_has_mate: bool,
    after_opponent_has_mate: bool,
    after_mover_has_mate: bool,
    fen_before: &str,
    fen_after: &str,
    flipped_fen: Option<&str>,
    best_pv_uci: &[String],
    best_pv_san: &[String],
    refutation_pv_uci: &[String],
    refutation_pv_san: &[String],
    null_move_threat_uci: &[String],
    null_move_threat_san: &[String],
    concepts: Option<&MoveComparisonConcepts>,
    lang: &str,
) -> (Option<ReviewShowAction>, Option<ReviewShowAction>) {
    let best_line_action =
        if !played_matches_best && !best_pv_uci.is_empty() && classification != "book" {
            Some(ReviewShowAction {
                label: label_show("best_line", lang),
                kind: "best_line".to_string(),
                start_fen: fen_before.to_string(),
                pv_uci: best_pv_uci.to_vec(),
                pv_san: best_pv_san.to_vec(),
            })
        } else {
            None
        };

    let refutation_is_mate = after_opponent_has_mate
        || concepts
            .and_then(|c| c.refutation_outcome.as_ref())
            .is_some_and(|r| r.ends_in_checkmate);
    let best_is_mate = before_mover_has_mate
        || concepts
            .and_then(|c| c.pv_outcome.as_ref())
            .is_some_and(|p| p.ends_in_checkmate);
    let refutation_wins_piece = has_delta(concepts, &["new_vulnerable_piece"])
        || concepts
            .and_then(|c| c.refutation_outcome.as_ref())
            .is_some_and(|r| r.material_delta_for_mover >= 2);

    let show_action = match classification {
        "book" => None,
        "miss" => {
            if !best_pv_uci.is_empty() {
                let lbl = if best_is_mate {
                    label_show("mate", lang)
                } else if has_delta(concepts, &["best_creates_fork"]) {
                    label_show("fork", lang)
                } else if has_delta(
                    concepts,
                    &["best_creates_absolute_pin", "best_creates_relative_pin"],
                ) {
                    label_show("pin", lang)
                } else if concepts
                    .and_then(|c| c.pv_outcome.as_ref())
                    .is_some_and(|p| p.material_delta_for_mover >= 2)
                {
                    label_show("lost_piece", lang)
                } else {
                    label_show("idea", lang)
                };
                Some(ReviewShowAction {
                    label: lbl,
                    kind: "best_line".to_string(),
                    start_fen: fen_before.to_string(),
                    pv_uci: best_pv_uci.to_vec(),
                    pv_san: best_pv_san.to_vec(),
                })
            } else {
                None
            }
        }
        "blunder" | "mistake" | "inaccuracy" => {
            if refutation_is_mate && !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("mate", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else if has_delta(concepts, &["allows_fork"]) && !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("fork", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else if has_delta(concepts, &["allows_absolute_pin", "allows_relative_pin"])
                && !refutation_pv_uci.is_empty()
            {
                Some(ReviewShowAction {
                    label: label_show("pin", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else if refutation_wins_piece && !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("lost_piece", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else if !null_move_threat_uci.is_empty()
                && flipped_fen.is_some()
                && (has_delta(concepts, &["threat_neutralized_by_best"])
                    || concepts
                        .and_then(|c| c.threat_outcome.as_ref())
                        .is_some_and(|t| t.ends_in_checkmate || t.material_delta_for_mover >= 2)
                    || refutation_pv_uci.is_empty())
            {
                Some(ReviewShowAction {
                    label: label_show("threat", lang),
                    kind: "threat".to_string(),
                    start_fen: flipped_fen.unwrap_or(fen_before).to_string(),
                    pv_uci: null_move_threat_uci.to_vec(),
                    pv_san: null_move_threat_san.to_vec(),
                })
            } else if !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("refutation", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else if !null_move_threat_uci.is_empty() && flipped_fen.is_some() {
                Some(ReviewShowAction {
                    label: label_show("threat", lang),
                    kind: "threat".to_string(),
                    start_fen: flipped_fen.unwrap_or(fen_before).to_string(),
                    pv_uci: null_move_threat_uci.to_vec(),
                    pv_san: null_move_threat_san.to_vec(),
                })
            } else {
                None
            }
        }
        "brilliant" | "great" => {
            let lbl = if best_is_mate || after_mover_has_mate {
                label_show("mate", lang)
            } else if has_delta(concepts, &["best_creates_fork"]) {
                label_show("fork", lang)
            } else if has_delta(
                concepts,
                &["best_creates_absolute_pin", "best_creates_relative_pin"],
            ) {
                label_show("pin", lang)
            } else {
                label_show("idea", lang)
            };

            if played_matches_best && !best_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: lbl,
                    kind: "idea".to_string(),
                    start_fen: fen_before.to_string(),
                    pv_uci: best_pv_uci.to_vec(),
                    pv_san: best_pv_san.to_vec(),
                })
            } else if !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: lbl,
                    kind: "idea".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else {
                None
            }
        }
        "tricky" => {
            if !refutation_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("refutation", lang),
                    kind: "refutation".to_string(),
                    start_fen: fen_after.to_string(),
                    pv_uci: refutation_pv_uci.to_vec(),
                    pv_san: refutation_pv_san.to_vec(),
                })
            } else {
                None
            }
        }
        "best" => {
            if best_is_mate && !best_pv_uci.is_empty() {
                Some(ReviewShowAction {
                    label: label_show("mate", lang),
                    kind: "idea".to_string(),
                    start_fen: fen_before.to_string(),
                    pv_uci: best_pv_uci.to_vec(),
                    pv_san: best_pv_san.to_vec(),
                })
            } else {
                None
            }
        }
        _ => None,
    };

    (show_action, best_line_action)
}

#[allow(clippy::too_many_arguments)]
fn build_coach_bubble_tokens(
    classification: &str,
    pos_before: &Chess,
    pos_after: &Chess,
    played_move: &Move,
    played_san: &str,
    best_uci: &str,
    best_san: &str,
    refutation_pv_uci: &[String],
    refutation_pv_san: &[String],
    null_move_threat_uci: &[String],
    null_move_threat_san: &[String],
    opening_context: Option<&BookMoveContext>,
    concepts: Option<&MoveComparisonConcepts>,
    is_last_book_move: bool,
    lang: &str,
    tone: &str,
) -> Vec<BubbleToken> {
    let is_en = lang == "en";
    let dest_sq = move_dest_square(played_move).to_string();
    let played_arrow = move_endpoints(played_move).map(|(from, to)| ConceptArrow {
        from,
        to,
        color: match classification {
            "blunder" | "mistake" | "miss" => "red".to_string(),
            "inaccuracy" | "tricky" => "yellow".to_string(),
            "brilliant" | "great" | "best" => "green".to_string(),
            _ => "blue".to_string(),
        },
    });
    let best_arrow = uci_arrow(pos_before, best_uci, "green");
    let best_dest = parse_uci_move(pos_before, best_uci).map(|m| move_dest_square(&m).to_string());
    let ref_first_san = refutation_pv_san.first().map(String::as_str);
    let ref_first_arrow = refutation_pv_uci
        .first()
        .and_then(|u| uci_arrow(pos_after, u, "red"));
    let ref_first_dest = refutation_pv_uci
        .first()
        .and_then(|u| parse_uci_move(pos_after, u))
        .map(|m| move_dest_square(&m).to_string());

    let mut tokens: Vec<BubbleToken> = Vec::new();

    match classification {
        "book" => {
            if let Some(ctx) = opening_context {
                let opening_label = match &ctx.eco {
                    Some(eco) => format!("{} ({eco})", ctx.name),
                    None => ctx.name.clone(),
                };
                tokens.push(interactive_token(
                    played_san,
                    vec![dest_sq.clone()],
                    played_arrow.into_iter().collect(),
                    "opening",
                ));
                if is_en {
                    if is_last_book_move {
                        tokens.push(plain_token(" concludes the opening theory of "));
                    } else {
                        tokens.push(plain_token(" follows standard theory in "));
                    }
                } else if is_last_book_move {
                    tokens.push(plain_token(" conclut la séquence théorique de "));
                } else {
                    tokens.push(plain_token(" suit la théorie de "));
                }
                tokens.push(interactive_token(
                    opening_label,
                    vec![dest_sq],
                    Vec::new(),
                    "opening",
                ));
                tokens.push(plain_token("."));
                if ctx.personal_games > 0 {
                    if is_en {
                        tokens.push(plain_token(format!(
                            " Your record here: {} games ({}W-{}D-{}L).",
                            ctx.personal_games,
                            ctx.personal_wins,
                            ctx.personal_draws,
                            ctx.personal_losses
                        )));
                    } else {
                        tokens.push(plain_token(format!(
                            " Votre bilan ici : {} parties ({}V-{}N-{}D).",
                            ctx.personal_games,
                            ctx.personal_wins,
                            ctx.personal_draws,
                            ctx.personal_losses
                        )));
                    }
                }
            } else {
                tokens.push(interactive_token(
                    played_san,
                    vec![dest_sq],
                    played_arrow.into_iter().collect(),
                    "opening",
                ));
                tokens.push(plain_token(if is_en {
                    " is a standard opening book move."
                } else {
                    " est un coup théorique classique."
                }));
            }
            return tokens;
        }
        "brilliant" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "best",
            ));
            let msg = match (tone, is_en) {
                ("direct", true) => " is a decisive sacrifice that keeps full compensation and seizes the initiative.",
                ("direct", false) => " est un sacrifice décisif qui maintient une compensation totale et prend l'initiative.",
                ("socratic", true) => " sacrifices material with purpose — can you see why accepting it fails?",
                ("socratic", false) => " sacrifie du matériel avec justesse — voyez-vous pourquoi l'accepter échoue ?",
                (_, true) => " is a brilliant sacrifice! You spotted a creative tactical blow that works cleanly.",
                (_, false) => " est un sacrifice brillant ! Vous avez trouvé une idée tactique remarquable qui fonctionne parfaitement.",
            };
            tokens.push(plain_token(msg));
            return tokens;
        }
        "great" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "best",
            ));
            let msg = match (tone, is_en) {
                ("direct", true) => " is the only move that swings the evaluation in your favor.",
                ("direct", false) => " est le seul coup qui fait basculer l'évaluation en votre faveur.",
                ("socratic", true) => " finds the single resource in a sharp position — notice how every alternative fell short.",
                ("socratic", false) => " trouve l'unique ressource de la position — observez pourquoi toutes les alternatives échouaient.",
                (_, true) => " is a great find! It was the only move to turn the tide in this critical position.",
                (_, false) => " est un coup remarquable ! C'était le seul coup pour renverser ou verrouiller cette position critique.",
            };
            tokens.push(plain_token(msg));
            return tokens;
        }
        "best" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "best",
            ));
            let msg = match (tone, is_en) {
                ("direct", true) => " is the top engine choice.",
                ("direct", false) => " est le premier choix du moteur.",
                ("socratic", true) => " hits the mark — what follow-up plan does it prepare?",
                ("socratic", false) => " vise juste — quel plan prépare-t-il pour la suite ?",
                (_, true) => " is the strongest move in the position.",
                (_, false) => " est le meilleur coup de la position.",
            };
            tokens.push(plain_token(msg));
            return tokens;
        }
        "excellent" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "best",
            ));
            tokens.push(plain_token(if is_en {
                " keeps your position right on track."
            } else {
                " maintient très bien votre position."
            }));
            return tokens;
        }
        "good" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "played",
            ));
            if !best_san.is_empty() && best_san != played_san {
                tokens.push(plain_token(if is_en {
                    " is solid, though "
                } else {
                    " est solide, même si "
                }));
                tokens.push(interactive_token(
                    best_san,
                    best_dest.into_iter().collect(),
                    best_arrow.into_iter().collect(),
                    "best",
                ));
                tokens.push(plain_token(if is_en {
                    " was slightly more precise."
                } else {
                    " était légèrement plus précis."
                }));
            } else {
                tokens.push(plain_token(if is_en {
                    " is a reasonable move."
                } else {
                    " est un coup raisonnable."
                }));
            }
            return tokens;
        }
        "tricky" => {
            tokens.push(interactive_token(
                played_san,
                vec![dest_sq],
                played_arrow.into_iter().collect(),
                "tactic",
            ));
            tokens.push(plain_token(if is_en {
                " poses practical problems"
            } else {
                " pose des problèmes pratiques"
            }));
            if let Some(ref_san) = ref_first_san {
                tokens.push(plain_token(if is_en {
                    ", though accurate play with "
                } else {
                    ", même si une défense précise par "
                }));
                tokens.push(interactive_token(
                    ref_san,
                    ref_first_dest.into_iter().collect(),
                    ref_first_arrow.into_iter().collect(),
                    "threat",
                ));
                tokens.push(plain_token(if is_en {
                    " neutralizes it."
                } else {
                    " la neutralise."
                }));
            } else {
                tokens.push(plain_token("."));
            }
            return tokens;
        }
        _ => {}
    }

    // Error classifications: inaccuracy, mistake, miss, blunder
    let primary_delta = find_delta(
        concepts,
        &[
            "played_allows_mate",
            "best_forces_checkmate",
            "new_vulnerable_piece",
            "allows_fork",
            "allows_absolute_pin",
            "allows_relative_pin",
            "best_creates_fork",
            "best_creates_absolute_pin",
            "best_wins_material",
            "threat_neutralized_by_best",
            "king_shield_weakened",
        ],
    );

    let key_squares: Vec<String> = primary_delta
        .map(|d| d.squares.iter().take(2).cloned().collect())
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| vec![dest_sq.clone()]);

    if tone == "socratic" {
        tokens.push(interactive_token(
            played_san,
            vec![dest_sq.clone()],
            played_arrow.into_iter().collect(),
            "played",
        ));
        if classification == "miss" {
            let focus_sq = key_squares
                .first()
                .cloned()
                .unwrap_or_else(|| dest_sq.clone());
            if is_en {
                tokens.push(plain_token(" lets a big chance slip. Look closely at "));
                tokens.push(interactive_token(
                    focus_sq.clone(),
                    vec![focus_sq],
                    Vec::new(),
                    "tactic",
                ));
                tokens.push(plain_token(" — what forcing move did you overlook?"));
            } else {
                tokens.push(plain_token(
                    " laisse filer une belle occasion. Regardez bien ",
                ));
                tokens.push(interactive_token(
                    focus_sq.clone(),
                    vec![focus_sq],
                    Vec::new(),
                    "tactic",
                ));
                tokens.push(plain_token(" — quel coup forçant pouviez-vous jouer ?"));
            }
        } else if let Some(ref_san) = ref_first_san {
            if is_en {
                tokens.push(plain_token(" runs into trouble — how would you meet "));
                tokens.push(interactive_token(
                    ref_san,
                    ref_first_dest.into_iter().collect(),
                    ref_first_arrow.into_iter().collect(),
                    "threat",
                ));
                tokens.push(plain_token("? Try looking for a safer candidate."));
            } else {
                tokens.push(plain_token(
                    " s'expose à une réplique gênante — comment répondre à ",
                ));
                tokens.push(interactive_token(
                    ref_san,
                    ref_first_dest.into_iter().collect(),
                    ref_first_arrow.into_iter().collect(),
                    "threat",
                ));
                tokens.push(plain_token(" ? Cherchez un coup plus sûr."));
            }
        } else {
            let focus_sq = key_squares
                .first()
                .cloned()
                .unwrap_or_else(|| dest_sq.clone());
            if is_en {
                tokens.push(plain_token(" concedes ground around "));
                tokens.push(interactive_token(
                    focus_sq.clone(),
                    vec![focus_sq],
                    Vec::new(),
                    "tactic",
                ));
                tokens.push(plain_token(". Which piece could be better placed here?"));
            } else {
                tokens.push(plain_token(" cède du terrain autour de "));
                tokens.push(interactive_token(
                    focus_sq.clone(),
                    vec![focus_sq],
                    Vec::new(),
                    "tactic",
                ));
                tokens.push(plain_token(". Quelle pièce pouvait mieux s'activer ici ?"));
            }
        }
        return tokens;
    }

    // Classic & Direct tones for inaccuracy / mistake / miss / blunder
    tokens.push(interactive_token(
        played_san,
        vec![dest_sq.clone()],
        played_arrow.into_iter().collect(),
        "played",
    ));

    let reason_written = if let Some(d) = primary_delta {
        let target_sq = d
            .squares
            .first()
            .cloned()
            .unwrap_or_else(|| dest_sq.clone());
        match d.code.as_str() {
            "played_allows_mate" => {
                tokens.push(plain_token(if is_en {
                    " allows a forced checkmate against your king on "
                } else {
                    " permet un mat forcé contre votre roi en "
                }));
                tokens.push(interactive_token(
                    target_sq.clone(),
                    vec![target_sq],
                    ref_first_arrow.clone().into_iter().collect(),
                    "threat",
                ));
                tokens.push(plain_token("."));
                true
            }
            "best_forces_checkmate" => {
                tokens.push(plain_token(if is_en {
                    " misses a forced checkmate."
                } else {
                    " manque un mat forcé."
                }));
                true
            }
            "new_vulnerable_piece" => {
                tokens.push(plain_token(if is_en {
                    " leaves a piece exposed on "
                } else {
                    " laisse une pièce exposée en "
                }));
                tokens.push(interactive_token(
                    target_sq.clone(),
                    vec![target_sq],
                    ref_first_arrow.clone().into_iter().collect(),
                    "threat",
                ));
                tokens.push(plain_token("."));
                true
            }
            "allows_fork" => {
                tokens.push(plain_token(if is_en {
                    " walks into a "
                } else {
                    " s'expose à une "
                }));
                tokens.push(interactive_token(
                    if is_en { "fork" } else { "fourchette" },
                    d.squares.clone(),
                    ref_first_arrow.clone().into_iter().collect(),
                    "tactic",
                ));
                tokens.push(plain_token("."));
                true
            }
            "allows_absolute_pin" | "allows_relative_pin" => {
                tokens.push(plain_token(if is_en {
                    " allows a painful "
                } else {
                    " autorise un "
                }));
                tokens.push(interactive_token(
                    if is_en { "pin" } else { "clouage" },
                    d.squares.clone(),
                    ref_first_arrow.clone().into_iter().collect(),
                    "tactic",
                ));
                tokens.push(plain_token("."));
                true
            }
            "best_creates_fork" => {
                tokens.push(plain_token(if is_en {
                    " misses a winning "
                } else {
                    " manque une "
                }));
                tokens.push(interactive_token(
                    if is_en {
                        "fork"
                    } else {
                        "fourchette décisive"
                    },
                    d.squares.clone(),
                    best_arrow.clone().into_iter().collect(),
                    "tactic",
                ));
                tokens.push(plain_token("."));
                true
            }
            "best_creates_absolute_pin" => {
                tokens.push(plain_token(if is_en {
                    " overlooks a strong "
                } else {
                    " manque un "
                }));
                tokens.push(interactive_token(
                    if is_en { "pin" } else { "clouage décisif" },
                    d.squares.clone(),
                    best_arrow.clone().into_iter().collect(),
                    "tactic",
                ));
                tokens.push(plain_token("."));
                true
            }
            "threat_neutralized_by_best" => {
                tokens.push(plain_token(if is_en {
                    " ignores the opponent's threat on "
                } else {
                    " ignore la menace adverse sur "
                }));
                tokens.push(interactive_token(
                    target_sq.clone(),
                    vec![target_sq],
                    Vec::new(),
                    "threat",
                ));
                tokens.push(plain_token("."));
                true
            }
            _ => false,
        }
    } else {
        false
    };

    if !reason_written {
        if classification == "miss" {
            tokens.push(plain_token(if is_en {
                " misses a concrete tactical opportunity."
            } else {
                " manque une opportunité tactique concrète."
            }));
        } else if let Some(ref_san) = ref_first_san {
            tokens.push(plain_token(if is_en { " allows " } else { " permet " }));
            tokens.push(interactive_token(
                ref_san,
                ref_first_dest.into_iter().collect(),
                ref_first_arrow.into_iter().collect(),
                "threat",
            ));
            tokens.push(plain_token("."));
        } else if let Some(threat_san) = null_move_threat_san.first() {
            let threat_sq = null_move_threat_uci
                .first()
                .filter(|u| u.is_ascii() && u.len() >= 4)
                .map(|u| u[2..4].to_string());
            tokens.push(plain_token(if is_en {
                " fails to stop the threat "
            } else {
                " ne pare pas la menace "
            }));
            tokens.push(interactive_token(
                threat_san,
                threat_sq.into_iter().collect(),
                Vec::new(),
                "threat",
            ));
            tokens.push(plain_token("."));
        } else {
            tokens.push(plain_token(if is_en {
                " gives up part of your advantage."
            } else {
                " concède une partie de l'avantage."
            }));
        }
    }

    if !best_san.is_empty() && best_san != played_san {
        let lead_in = match (tone, is_en) {
            ("direct", true) => " Best: ",
            ("direct", false) => " Meilleur coup : ",
            (_, true) => " Better was ",
            (_, false) => " Il valait mieux jouer ",
        };
        tokens.push(plain_token(lead_in));
        tokens.push(interactive_token(
            best_san,
            best_dest.into_iter().collect(),
            best_arrow.into_iter().collect(),
            "best",
        ));
        tokens.push(plain_token("."));
    }

    tokens
}

// ---------------------------------------------------------------------------
// Core Game Review pipeline (parameterized over ReviewEvaluator)
// ---------------------------------------------------------------------------

struct DraftPly {
    ply: u32,
    mover: Color,
    played_move: Move,
    played_uci: String,
    played_san: String,
    dest_square: String,
    best_uci: String,
    best_san: String,
    best_pv_uci: Vec<String>,
    best_pv_san: Vec<String>,
    refutation_pv_uci: Vec<String>,
    refutation_pv_san: Vec<String>,
    null_move_threat_uci: Vec<String>,
    null_move_threat_san: Vec<String>,
    threat_summary: Option<String>,
    flipped_fen: Option<String>,
    eval_before_cp: i32,
    eval_after_cp: i32,
    eval_after_white_cp: i32,
    mate_after_white: Option<i32>,
    before_mover_has_mate: bool,
    after_opponent_has_mate: bool,
    after_mover_has_mate: bool,
    ep_before: f64,
    ep_after: f64,
    ep_loss: f64,
    ep_white: f64,
    phase: String,
    classification: String,
    played_matches_best: bool,
    is_sacrifice: bool,
    is_key_move: bool,
    is_last_book_move: bool,
    retry_eligible: bool,
    retry_acceptable_ucis: Vec<String>,
    book_info: Option<(Option<String>, String)>,
}

/// Runs the complete single-pass MultiPV=2 + targeted Null-Move Threat Game Review pipeline
/// using any `ReviewEvaluator` (production `UciReviewEvaluator` or mocked evaluator in tests).
///
/// Guarantees `evaluator.shutdown().await` on completion, error, and cancellation.
#[allow(clippy::too_many_arguments)]
pub async fn run_game_review_with_evaluator<E, F, O>(
    request: &GameReviewRequest,
    language: &str,
    evaluator: &mut E,
    cancel: &AtomicBool,
    cancel_notify: &Notify,
    mut on_progress: F,
    opening_record_lookup: O,
) -> Result<GameReviewReport, Error>
where
    E: ReviewEvaluator,
    F: FnMut(GameReviewProgress),
    O: Fn(&str) -> Option<OpeningPersonalRecord>,
{
    let lang = normalize_review_language(language);
    let tone = normalize_review_tone(request.tone.as_deref());
    let review_key = compute_review_key(
        &request.start_fen,
        &request.moves_uci,
        &request.go_mode,
        lang,
        tone,
    );

    let (start_pos, castling_mode) = parse_position(&request.start_fen)?;
    let start_fen = Fen::from_position(&start_pos, EnPassantMode::Legal).to_string();

    let mut chess = start_pos;
    let total_moves = request.moves_uci.len();
    let mut positions: Vec<Chess> = Vec::with_capacity(total_moves + 1);
    let mut fens: Vec<String> = Vec::with_capacity(total_moves + 1);
    let mut parsed_moves: Vec<Move> = Vec::with_capacity(total_moves);
    let mut played_ucis: Vec<String> = Vec::with_capacity(total_moves);
    let mut played_sans: Vec<String> = Vec::with_capacity(total_moves);
    let mut dest_squares: Vec<String> = Vec::with_capacity(total_moves);

    positions.push(chess.clone());
    fens.push(start_fen.clone());

    for raw_uci in &request.moves_uci {
        let norm = normalize_uci_str(raw_uci);
        let uci = UciMove::from_ascii(norm.as_bytes())?;
        let mv = uci.to_move(&chess)?;
        let san = SanPlus::from_move(chess.clone(), mv).to_string();
        let canonical_uci = UciMove::from_move(mv, castling_mode).to_string();
        let dest_sq = move_dest_square(&mv).to_string();
        chess.play_unchecked(mv);

        parsed_moves.push(mv);
        played_ucis.push(canonical_uci);
        played_sans.push(san);
        dest_squares.push(dest_sq);
        positions.push(chess.clone());
        fens.push(Fen::from_position(&chess, EnPassantMode::Legal).to_string());
    }

    if total_moves == 0 {
        let _ = evaluator.shutdown().await;
        let empty_white = SideReviewSummary {
            accuracy: 0.0,
            estimated_rating: estimate_game_rating(0.0, request.white_elo, request.black_elo),
            counts: ClassificationCounts::default(),
            phase_grades: build_phase_grades(&[], &[], &[]),
        };
        let empty_black = SideReviewSummary {
            accuracy: 0.0,
            estimated_rating: estimate_game_rating(0.0, request.black_elo, request.white_elo),
            counts: ClassificationCounts::default(),
            phase_grades: build_phase_grades(&[], &[], &[]),
        };
        let summary_line = build_summary_line(&empty_white, &empty_black, None, &[], lang);
        return Ok(GameReviewReport {
            review_key,
            start_fen,
            engine_name: request.engine_name.clone(),
            analysis_depth: 0,
            language: lang.to_string(),
            tone: tone.to_string(),
            from_cache: false,
            summary_line,
            opening_eco: None,
            opening_name: None,
            white: empty_white,
            black: empty_black,
            key_move_plies: Vec::new(),
            plies: Vec::new(),
        });
    }

    if let Err(err) = evaluator.new_game(cancel, cancel_notify).await {
        let _ = evaluator.shutdown().await;
        return Err(err);
    }

    // Stage 1: Single-pass reverse-order MultiPV=2 evaluation
    let total_positions = positions.len();
    let mut evaluations: Vec<Option<EvaluatedPosition>> = vec![None; total_positions];
    let mut max_depth: i32 = 0;

    on_progress(GameReviewProgress {
        stage: "evaluating".to_string(),
        completed_steps: 0,
        total_steps: total_positions as u32,
        current_ply: total_moves as u32,
    });

    let mut evaluated_count = 0u32;
    for idx in (0..total_positions).rev() {
        if cancel.load(Ordering::SeqCst) {
            let _ = evaluator.shutdown().await;
            return Err(Error::AnalysisCancelled);
        }

        let eval = if positions[idx].is_game_over() {
            terminal_evaluation(&positions[idx])
        } else {
            match evaluator
                .evaluate(
                    &fens[idx],
                    &start_fen,
                    &played_ucis[..idx],
                    &positions[idx],
                    2,
                    &request.go_mode,
                    cancel,
                    cancel_notify,
                )
                .await
            {
                Ok(e) => e,
                Err(err) => {
                    let _ = evaluator.shutdown().await;
                    return Err(err);
                }
            }
        };

        if let Some(first) = eval.best_lines.first() {
            max_depth = max_depth.max(first.depth as i32);
        }
        evaluations[idx] = Some(eval);
        evaluated_count += 1;

        on_progress(GameReviewProgress {
            stage: "evaluating".to_string(),
            completed_steps: evaluated_count,
            total_steps: total_positions as u32,
            current_ply: idx as u32,
        });
    }

    // Opening recognition across opening horizon
    let opening_horizon = total_moves.min(OPENING_LOOKUP_MAX_PLIES);
    let mut exact_openings: Vec<Option<(Option<String>, String)>> = vec![None; opening_horizon + 1];
    let mut last_eco_ply: usize = 0;
    for ply_idx in 1..=opening_horizon {
        if let Some(info) = get_opening_info_from_fens(&fens[ply_idx..=ply_idx]) {
            exact_openings[ply_idx] = Some(info);
            last_eco_ply = ply_idx;
        }
    }
    let (opening_eco, opening_name) = if last_eco_ply > 0 {
        match exact_openings[last_eco_ply].clone() {
            Some((eco, name)) => (eco, Some(name)),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let phases = compute_game_phases(&positions);
    let avg_game_elo = match (request.white_elo, request.black_elo) {
        (Some(w), Some(b)) => Some(w.saturating_add(b) / 2),
        (Some(w), None) => Some(w),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    // Forward pass: classify every ply & prepare candidates for Null-Move Threat
    let mut drafts: Vec<DraftPly> = Vec::with_capacity(total_moves);
    let mut still_in_book = last_eco_ply > 0;
    let mut latest_book_info: Option<(Option<String>, String)> = None;
    let mut prev_ply_ep_loss = 0.0f64;
    let mut prev_move_was_capture = false;
    let mut prev_move_dest: Option<Square> = None;

    for i in 0..total_moves {
        let ply_num = (i + 1) as u32;
        let mover = positions[i].turn();
        let mover_elo = match mover {
            Color::White => request.white_elo.or(request.black_elo),
            Color::Black => request.black_elo.or(request.white_elo),
        };
        let opp_elo = match mover {
            Color::White => request.black_elo.or(request.white_elo),
            Color::Black => request.white_elo.or(request.black_elo),
        };

        let before_eval = evaluations[i].as_ref();
        let after_eval = evaluations[i + 1].as_ref();
        let before_best = before_eval.and_then(|e| e.best_lines.first());
        let before_second = before_eval.and_then(|e| e.best_lines.get(1));
        let after_best = after_eval.and_then(|e| e.best_lines.first());
        let after_second = after_eval.and_then(|e| e.best_lines.get(1));

        let eval_before_cp = before_best
            .map(|b| white_pov_score_for_player_cp(&b.score.value, mover))
            .unwrap_or(0);
        let eval_after_cp = after_best
            .map(|b| white_pov_score_for_player_cp(&b.score.value, mover))
            .unwrap_or(0);
        let eval_after_white_cp = after_best
            .map(|b| white_pov_score_for_player_cp(&b.score.value, Color::White))
            .unwrap_or(0);
        let mate_after_white = after_best.and_then(|b| match b.score.value {
            ScoreValue::Mate(m) => Some(m),
            ScoreValue::Cp(_) => None,
        });
        let before_mover_has_mate = before_best
            .is_some_and(|b| white_pov_is_forced_mate_for(&b.score.value, mover));
        let after_opponent_has_mate = after_best
            .is_some_and(|b| white_pov_is_forced_mate_for(&b.score.value, !mover));
        let after_mover_has_mate = after_best
            .is_some_and(|b| white_pov_is_forced_mate_for(&b.score.value, mover));

        let ep_before = expected_points(eval_before_cp, mover_elo);
        let ep_after = expected_points(eval_after_cp, mover_elo);
        let ep_loss = expected_points_loss(ep_before, ep_after);
        let ep_white = expected_points(eval_after_white_cp, avg_game_elo);

        let ep_second_best = before_second.map(|b| {
            let cp2 = white_pov_score_for_player_cp(&b.score.value, mover);
            expected_points(cp2, mover_elo)
        });

        let after_opp_ep_gap = match (after_best, after_second) {
            (Some(ab1), Some(ab2)) => {
                let opp_cp1 = white_pov_score_for_player_cp(&ab1.score.value, !mover);
                let opp_cp2 = white_pov_score_for_player_cp(&ab2.score.value, !mover);
                let g = (expected_points(opp_cp1, opp_elo) - expected_points(opp_cp2, opp_elo))
                    .max(0.0);
                Some(g)
            }
            _ => None,
        };

        let best_pv_uci: Vec<String> = before_best
            .map(|b| b.uci_moves.iter().take(MAX_PV_LEN).cloned().collect())
            .unwrap_or_default();
        let best_pv_san: Vec<String> = before_best
            .map(|b| b.san_moves.iter().take(MAX_PV_LEN).cloned().collect())
            .unwrap_or_default();
        let best_uci = best_pv_uci.first().cloned().unwrap_or_default();
        let best_san = best_pv_san.first().cloned().unwrap_or_default();

        // Refutation PV is FREE from position i+1's PV1!
        let refutation_pv_uci: Vec<String> = after_best
            .map(|b| b.uci_moves.iter().take(MAX_PV_LEN).cloned().collect())
            .unwrap_or_default();
        let refutation_pv_san: Vec<String> = after_best
            .map(|b| b.san_moves.iter().take(MAX_PV_LEN).cloned().collect())
            .unwrap_or_default();

        let best_move_parsed = parse_uci_move(&positions[i], &best_uci);
        let played_matches_best = best_move_parsed
            .map(|bm| bm == parsed_moves[i])
            .unwrap_or_else(|| {
                !best_uci.is_empty() && played_ucis[i] == normalize_uci_str(&best_uci)
            });

        let in_book_prefix = still_in_book && (i + 1) <= last_eco_ply;
        if in_book_prefix {
            if let Some(info) = exact_openings.get(i + 1).and_then(|o| o.clone()) {
                latest_book_info = Some(info);
            } else if latest_book_info.is_none() {
                // First ply of an ECO line whose first named entry is a ply ahead
                latest_book_info = exact_openings.iter().skip(i + 1).find_map(|o| o.clone());
            }
        }

        // Compute bounded sacrifice check lazily only in the band where brilliant/tricky can fire
        let is_sacrifice = if !in_book_prefix && ep_loss <= 0.10 {
            is_sacrifice_move(&positions[i], &positions[i + 1])
        } else {
            false
        };

        let classification = classify_review_move(&MoveClassificationContext {
            pos_before: &positions[i],
            pos_after: &positions[i + 1],
            castling_mode,
            played_move: parsed_moves[i],
            played_uci: &played_ucis[i],
            best_uci: &best_uci,
            best_pv_uci: &best_pv_uci,
            eval_before_cp,
            ep_before,
            ep_after,
            ep_loss,
            ep_second_best,
            after_opp_ep_gap,
            prev_ply_ep_loss,
            prev_move_was_capture,
            prev_move_dest,
            in_book_prefix,
            is_sacrifice,
        });

        let book_info = if classification == "book" {
            latest_book_info.clone()
        } else {
            still_in_book = false;
            None
        };

        let is_key_move = is_key_move_classification(classification, ep_loss);
        let retry_eligible = matches!(
            classification,
            "blunder" | "mistake" | "miss" | "inaccuracy"
        ) && !best_uci.is_empty()
            && !played_matches_best;

        let mut retry_acceptable_ucis: Vec<String> = Vec::new();
        if !best_uci.is_empty() {
            retry_acceptable_ucis.push(normalize_uci_str(&best_uci));
        }
        if let (Some(second_line), Some(ep2)) = (before_second, ep_second_best) {
            if (ep_before - ep2) <= 0.02 {
                if let Some(u2) = second_line.uci_moves.first() {
                    let norm2 = normalize_uci_str(u2);
                    if !norm2.is_empty() && !retry_acceptable_ucis.contains(&norm2) {
                        retry_acceptable_ucis.push(norm2);
                    }
                }
            }
        }

        drafts.push(DraftPly {
            ply: ply_num,
            mover,
            played_move: parsed_moves[i],
            played_uci: played_ucis[i].clone(),
            played_san: played_sans[i].clone(),
            dest_square: dest_squares[i].clone(),
            best_uci,
            best_san,
            best_pv_uci,
            best_pv_san,
            refutation_pv_uci,
            refutation_pv_san,
            null_move_threat_uci: Vec::new(),
            null_move_threat_san: Vec::new(),
            threat_summary: None,
            flipped_fen: None,
            eval_before_cp,
            eval_after_cp,
            eval_after_white_cp,
            mate_after_white,
            before_mover_has_mate,
            after_opponent_has_mate,
            after_mover_has_mate,
            ep_before,
            ep_after,
            ep_loss,
            ep_white,
            phase: phases[i].to_string(),
            classification: classification.to_string(),
            played_matches_best,
            is_sacrifice,
            is_key_move,
            is_last_book_move: false,
            retry_eligible,
            retry_acceptable_ucis,
            book_info,
        });

        prev_ply_ep_loss = ep_loss;
        prev_move_was_capture = parsed_moves[i].is_capture();
        prev_move_dest = Some(move_dest_square(&parsed_moves[i]));
    }

    if let Some(last_book) = drafts.iter_mut().rev().find(|d| d.classification == "book") {
        last_book.is_last_book_move = true;
    }

    // Stage 2: Targeted Null-Move Threat probes on quiet Key Moves (max 12, Depth(8), MultiPV=1)
    let enable_threats = request.enable_null_move_threat.unwrap_or(true);
    if enable_threats {
        let mut candidates: Vec<(usize, f64, Chess, String)> = Vec::new();
        for (i, draft) in drafts.iter().enumerate() {
            if !draft.is_key_move || draft.classification == "book" {
                continue;
            }
            if positions[i].is_check() {
                continue;
            }
            if is_uci_move_capture(&positions[i], draft.best_pv_uci.first()) {
                continue;
            }
            if is_uci_move_capture(&positions[i + 1], draft.refutation_pv_uci.first()) {
                continue;
            }
            if let Some((flipped_pos, flipped_fen)) = build_null_move_position(&positions[i]) {
                candidates.push((i, draft.ep_loss, flipped_pos, flipped_fen));
            }
        }

        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(MAX_NULL_MOVE_PROBES);
        candidates.sort_by_key(|c| c.0);

        let total_threats = candidates.len() as u32;
        if total_threats > 0 {
            on_progress(GameReviewProgress {
                stage: "threats".to_string(),
                completed_steps: 0,
                total_steps: total_threats,
                current_ply: drafts[candidates[0].0].ply,
            });
        }

        let probe_mode = GoMode::Depth(NULL_MOVE_PROBE_DEPTH);
        for (step, (idx, _loss, flipped_pos, flipped_fen)) in candidates.into_iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                let _ = evaluator.shutdown().await;
                return Err(Error::AnalysisCancelled);
            }

            let threat_eval = match evaluator
                .evaluate(
                    &flipped_fen,
                    &flipped_fen,
                    &[],
                    &flipped_pos,
                    1,
                    &probe_mode,
                    cancel,
                    cancel_notify,
                )
                .await
            {
                Ok(e) => e,
                Err(err) => {
                    let _ = evaluator.shutdown().await;
                    return Err(err);
                }
            };

            if let Some(line) = threat_eval.best_lines.first() {
                let opponent = !drafts[idx].mover;
                let opp_threat_cp = white_pov_score_for_player_cp(&line.score.value, opponent);
                let opp_before_cp = -drafts[idx].eval_before_cp;
                let is_mate_threat = match line.score.value {
                    ScoreValue::Mate(m) => {
                        (opponent == Color::White && m > 0) || (opponent == Color::Black && m < 0)
                    }
                    ScoreValue::Cp(_) => false,
                };
                let first_is_forcing = line
                    .uci_moves
                    .first()
                    .and_then(|u| parse_uci_move(&flipped_pos, u))
                    .is_some_and(|m| {
                        if m.is_capture() {
                            return true;
                        }
                        let mut next = flipped_pos.clone();
                        next.play_unchecked(m);
                        next.is_check()
                    });

                if !line.uci_moves.is_empty()
                    && (is_mate_threat || opp_threat_cp >= opp_before_cp + 120 || first_is_forcing)
                {
                    let threat_uci: Vec<String> = line
                        .uci_moves
                        .iter()
                        .take(MAX_THREAT_PV_LEN)
                        .cloned()
                        .collect();
                    let threat_san: Vec<String> = line
                        .san_moves
                        .iter()
                        .take(MAX_THREAT_PV_LEN)
                        .cloned()
                        .collect();
                    let summary =
                        build_threat_summary(&threat_san, &line.score.value, opponent, lang);
                    drafts[idx].null_move_threat_uci = threat_uci;
                    drafts[idx].null_move_threat_san = threat_san;
                    drafts[idx].threat_summary = Some(summary);
                    drafts[idx].flipped_fen = Some(flipped_fen);
                }
            }

            on_progress(GameReviewProgress {
                stage: "threats".to_string(),
                completed_steps: (step + 1) as u32,
                total_steps: total_threats,
                current_ply: drafts[idx].ply,
            });
        }
    }

    // Engine work is complete — reclaim subprocess CPU & Hash RAM immediately!
    let _ = evaluator.shutdown().await;

    // Stage 3: Build Coach Bubbles, interactive tokens, phase grades & summaries
    on_progress(GameReviewProgress {
        stage: "building_report".to_string(),
        completed_steps: 0,
        total_steps: total_moves as u32,
        current_ply: 1,
    });

    let mut opening_record_cache: HashMap<String, Option<OpeningPersonalRecord>> = HashMap::new();
    let mut white_counts = ClassificationCounts::default();
    let mut black_counts = ClassificationCounts::default();
    let mut white_accs: Vec<f64> = Vec::new();
    let mut black_accs: Vec<f64> = Vec::new();
    let mut white_phase_accs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut black_phase_accs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut key_move_plies: Vec<u32> = Vec::new();
    let mut plies: Vec<GameReviewPly> = Vec::with_capacity(total_moves);

    for (i, draft) in drafts.into_iter().enumerate() {
        let opening_context = draft.book_info.map(|(eco, name)| {
            let rec = opening_record_cache
                .entry(name.clone())
                .or_insert_with(|| {
                    opening_record_lookup(&name)
                        .or_else(|| eco.as_deref().and_then(&opening_record_lookup))
                })
                .clone();
            BookMoveContext {
                eco,
                name,
                personal_games: rec.as_ref().map(|r| r.games).unwrap_or(0),
                personal_wins: rec.as_ref().map(|r| r.wins).unwrap_or(0),
                personal_draws: rec.as_ref().map(|r| r.draws).unwrap_or(0),
                personal_losses: rec.as_ref().map(|r| r.losses).unwrap_or(0),
            }
        });

        // Deterministic symbolic concept extraction for non-book plies (instant ~0.1ms)
        let concepts = if draft.classification != "book" {
            let input = ConceptExtractInput {
                fen_before: fens[i].clone(),
                played_uci: Some(draft.played_uci.clone()),
                best_uci: (!draft.best_uci.is_empty()).then(|| draft.best_uci.clone()),
                best_pv_uci: draft.best_pv_uci.clone(),
                refutation_pv_uci: draft.refutation_pv_uci.clone(),
                null_move_threat_uci: draft.null_move_threat_uci.clone(),
                eval_before_cp: Some(draft.eval_before_cp),
                eval_after_cp: Some(draft.eval_after_cp),
                win_chance_loss: Some(draft.ep_loss * 100.0),
                ..ConceptExtractInput::default()
            };
            extract_move_comparison(&input).ok()
        } else {
            None
        };

        let concepts_summary_tags = extract_concepts_summary_tags(
            &draft.classification,
            concepts.as_ref(),
            draft.is_sacrifice,
            !draft.null_move_threat_uci.is_empty(),
        );

        let (show_action, best_line_action) = build_show_and_best_actions(
            &draft.classification,
            draft.played_matches_best,
            draft.before_mover_has_mate,
            draft.after_opponent_has_mate,
            draft.after_mover_has_mate,
            &fens[i],
            &fens[i + 1],
            draft.flipped_fen.as_deref(),
            &draft.best_pv_uci,
            &draft.best_pv_san,
            &draft.refutation_pv_uci,
            &draft.refutation_pv_san,
            &draft.null_move_threat_uci,
            &draft.null_move_threat_san,
            concepts.as_ref(),
            lang,
        );

        let headline = build_headline(
            &draft.classification,
            &draft.played_san,
            draft.is_last_book_move,
            lang,
        );

        let tokens = build_coach_bubble_tokens(
            &draft.classification,
            &positions[i],
            &positions[i + 1],
            &draft.played_move,
            &draft.played_san,
            &draft.best_uci,
            &draft.best_san,
            &draft.refutation_pv_uci,
            &draft.refutation_pv_san,
            &draft.null_move_threat_uci,
            &draft.null_move_threat_san,
            opening_context.as_ref(),
            concepts.as_ref(),
            draft.is_last_book_move,
            lang,
            tone,
        );

        let ply_acc = if draft.classification == "book" {
            100.0
        } else {
            move_accuracy(draft.ep_loss * 100.0)
        };
        let phase_idx = match draft.phase.as_str() {
            "opening" => 0,
            "middlegame" => 1,
            _ => 2,
        };

        match draft.mover {
            Color::White => {
                white_counts.record(&draft.classification);
                white_accs.push(ply_acc);
                white_phase_accs[phase_idx].push(ply_acc);
            }
            Color::Black => {
                black_counts.record(&draft.classification);
                black_accs.push(ply_acc);
                black_phase_accs[phase_idx].push(ply_acc);
            }
        }

        if draft.is_key_move {
            key_move_plies.push(draft.ply);
        }

        plies.push(GameReviewPly {
            ply: draft.ply,
            mover_color: if draft.mover == Color::White {
                "white".to_string()
            } else {
                "black".to_string()
            },
            fen_before: fens[i].clone(),
            fen_after: fens[i + 1].clone(),
            played_uci: draft.played_uci,
            played_san: draft.played_san,
            dest_square: draft.dest_square,
            best_uci: draft.best_uci,
            best_san: draft.best_san,
            best_pv_uci: draft.best_pv_uci,
            best_pv_san: draft.best_pv_san,
            refutation_pv_uci: draft.refutation_pv_uci,
            refutation_pv_san: draft.refutation_pv_san,
            null_move_threat_uci: draft.null_move_threat_uci,
            null_move_threat_san: draft.null_move_threat_san,
            threat_summary: draft.threat_summary,
            eval_before_cp: draft.eval_before_cp,
            eval_after_cp: draft.eval_after_cp,
            eval_after_white_cp: draft.eval_after_white_cp,
            mate_after_white: draft.mate_after_white,
            expected_points_before: draft.ep_before,
            expected_points_after: draft.ep_after,
            expected_points_loss: draft.ep_loss,
            expected_points_white: draft.ep_white,
            phase: draft.phase,
            classification: draft.classification,
            is_key_move: draft.is_key_move,
            is_last_book_move: draft.is_last_book_move,
            headline,
            tokens,
            show_action,
            best_line_action,
            retry_eligible: draft.retry_eligible,
            retry_acceptable_ucis: draft.retry_acceptable_ucis,
            opening_context,
            concepts_summary_tags,
        });
    }

    on_progress(GameReviewProgress {
        stage: "building_report".to_string(),
        completed_steps: total_moves as u32,
        total_steps: total_moves as u32,
        current_ply: total_moves as u32,
    });

    let white_accuracy = blended_accuracy(&white_accs).unwrap_or(0.0);
    let black_accuracy = blended_accuracy(&black_accs).unwrap_or(0.0);

    let white = SideReviewSummary {
        accuracy: white_accuracy,
        estimated_rating: estimate_game_rating(
            white_accuracy,
            request.white_elo,
            request.black_elo,
        ),
        counts: white_counts,
        phase_grades: build_phase_grades(
            &white_phase_accs[0],
            &white_phase_accs[1],
            &white_phase_accs[2],
        ),
    };
    let black = SideReviewSummary {
        accuracy: black_accuracy,
        estimated_rating: estimate_game_rating(
            black_accuracy,
            request.black_elo,
            request.white_elo,
        ),
        counts: black_counts,
        phase_grades: build_phase_grades(
            &black_phase_accs[0],
            &black_phase_accs[1],
            &black_phase_accs[2],
        ),
    };

    let summary_line = build_summary_line(&white, &black, opening_name.as_deref(), &plies, lang);

    Ok(GameReviewReport {
        review_key,
        start_fen,
        engine_name: request.engine_name.clone(),
        analysis_depth: max_depth,
        language: lang.to_string(),
        tone: tone.to_string(),
        from_cache: false,
        summary_line,
        opening_eco,
        opening_name,
        white,
        black,
        key_move_plies,
        plies,
    })
}

/// Convenience wrapper spawning a `UciReviewEvaluator` for production Tauri commands,
/// or using a zero-subprocess `PrecomputedReviewEvaluator` when `request.precomputed_evals`
/// already supplies evaluations for every mainline position (e.g. from the native Analysis Report).
#[allow(dead_code)]
pub async fn run_game_review_with_uci<F, O>(
    request: &GameReviewRequest,
    language: &str,
    cancel: &AtomicBool,
    cancel_notify: &Notify,
    on_progress: F,
    opening_record_lookup: O,
) -> Result<GameReviewReport, Error>
where
    F: FnMut(GameReviewProgress),
    O: Fn(&str) -> Option<OpeningPersonalRecord>,
{
    if let Some(precomputed) = request.precomputed_evals.as_ref() {
        if precomputed.len() == request.moves_uci.len() + 1 {
            let mut evaluator = PrecomputedReviewEvaluator::new(precomputed);
            let mut precomputed_req = request.clone();
            precomputed_req.enable_null_move_threat = Some(false);
            return run_game_review_with_evaluator(
                &precomputed_req,
                language,
                &mut evaluator,
                cancel,
                cancel_notify,
                on_progress,
                opening_record_lookup,
            )
            .await;
        }
    }

    let mut evaluator =
        UciReviewEvaluator::spawn(request.engine_path.clone(), &request.engine_options).await?;
    run_game_review_with_evaluator(
        request,
        language,
        &mut evaluator,
        cancel,
        cancel_notify,
        on_progress,
        opening_record_lookup,
    )
    .await
}

// ---------------------------------------------------------------------------
// Pure Retry Move Evaluator (strict anti-spoiler)
// ---------------------------------------------------------------------------

/// Evaluates a user's retry attempt on a review key move.
/// Outcomes: `"best"`, `"acceptable"`, `"repeated_mistake"`, `"incorrect"`, `"illegal"`.
///
/// Strict anti-spoiler invariant: `arrows` (and all arrows inside `feedback_tokens`) remain
/// strictly empty AND `best_san`/`best_uci` is never disclosed unless `outcome` is `"best"` /
/// `"acceptable"` or `request.reveal_solution == true`.
pub fn check_review_retry_move(
    request: &ReviewRetryMoveRequest,
) -> Result<ReviewRetryMoveResult, Error> {
    let lang = normalize_review_language(request.language.as_deref().unwrap_or("fr"));
    let tone = normalize_review_tone(request.tone.as_deref());
    let is_en = lang == "en";

    let (pos_before, castling_mode) = parse_position(&request.fen_before)?;
    let best_move = parse_uci_move(&pos_before, &request.best_uci);
    let played_move = parse_uci_move(&pos_before, &request.played_uci);

    let best_san = best_move.map(|m| SanPlus::from_move(pos_before.clone(), m).to_string());
    let best_arrow = best_move.and_then(|m| {
        move_endpoints(&m).map(|(from, to)| ConceptArrow {
            from,
            to,
            color: "green".to_string(),
        })
    });
    let best_dest = best_move.map(|m| move_dest_square(&m).to_string());

    let cand_norm = normalize_uci_str(&request.candidate_uci);
    let cand_move = parse_uci_move(&pos_before, &cand_norm);

    let Some(cand_mv) = cand_move else {
        let mut arrows = Vec::new();
        let mut feedback_tokens = vec![plain_token(if is_en {
            "That move is not legal in this position."
        } else {
            "Ce coup n'est pas légal dans cette position."
        })];

        if request.reveal_solution {
            if let Some(arr) = best_arrow {
                arrows.push(arr.clone());
                if let Some(bs) = best_san {
                    feedback_tokens.push(plain_token(if is_en {
                        " The best move was "
                    } else {
                        " Le meilleur coup était "
                    }));
                    feedback_tokens.push(interactive_token(
                        bs,
                        best_dest.into_iter().collect(),
                        vec![arr],
                        "best",
                    ));
                    feedback_tokens.push(plain_token("."));
                }
            }
        }

        return Ok(ReviewRetryMoveResult {
            outcome: "illegal".to_string(),
            move_san: None,
            feedback_tokens,
            arrows,
        });
    };

    let cand_san = SanPlus::from_move(pos_before.clone(), cand_mv).to_string();
    let cand_dest = move_dest_square(&cand_mv).to_string();
    let cand_canonical_uci = UciMove::from_move(cand_mv, castling_mode).to_string();

    let is_best = best_move.map(|bm| bm == cand_mv).unwrap_or_else(|| {
        !request.best_uci.trim().is_empty() && cand_norm == normalize_uci_str(&request.best_uci)
    });

    if is_best {
        let arr = move_endpoints(&cand_mv)
            .map(|(from, to)| ConceptArrow {
                from,
                to,
                color: "green".to_string(),
            })
            .or(best_arrow);
        let arrows: Vec<ConceptArrow> = arr.clone().into_iter().collect();

        let mut feedback_tokens = vec![interactive_token(
            cand_san.clone(),
            vec![cand_dest],
            arr.into_iter().collect(),
            "best",
        )];
        let praise = match (tone, is_en) {
            ("direct", true) => " — exact best move!",
            ("direct", false) => " — exactement le meilleur coup !",
            ("socratic", true) => " — well spotted! You found the strongest idea in the position.",
            ("socratic", false) => {
                " — bien vu ! Vous avez trouvé l'idée la plus forte de la position."
            }
            (_, true) => " is the best move! Great correction.",
            (_, false) => " est le meilleur coup ! Belle correction.",
        };
        feedback_tokens.push(plain_token(praise));

        return Ok(ReviewRetryMoveResult {
            outcome: "best".to_string(),
            move_san: Some(cand_san),
            feedback_tokens,
            arrows,
        });
    }

    let is_repeated_mistake = played_move.map(|pm| pm == cand_mv).unwrap_or_else(|| {
        !request.played_uci.trim().is_empty()
            && (cand_norm == normalize_uci_str(&request.played_uci)
                || cand_canonical_uci == normalize_uci_str(&request.played_uci))
    });

    if is_repeated_mistake {
        let mut arrows = Vec::new();
        let mut feedback_tokens = vec![interactive_token(
            cand_san.clone(),
            vec![cand_dest],
            Vec::new(),
            "played",
        )];
        let msg = match (tone, is_en) {
            ("direct", true) => " repeats the game mistake. Try a different move.",
            ("direct", false) => " répète l'erreur de la partie. Essayez un autre coup.",
            ("socratic", true) => {
                " is the exact move played in the game — what else could you try here?"
            }
            ("socratic", false) => {
                " est exactement le coup joué dans la partie — quelle autre option voyez-vous ?"
            }
            (_, true) => " was the move played in the game. Try finding a stronger alternative!",
            (_, false) => {
                " est le coup joué pendant la partie. Cherchez une meilleure alternative !"
            }
        };
        feedback_tokens.push(plain_token(msg));

        if request.reveal_solution {
            if let Some(arr) = best_arrow {
                arrows.push(arr.clone());
                if let Some(bs) = best_san {
                    feedback_tokens.push(plain_token(if is_en {
                        " Solution: "
                    } else {
                        " Solution : "
                    }));
                    feedback_tokens.push(interactive_token(
                        bs,
                        best_dest.into_iter().collect(),
                        vec![arr],
                        "best",
                    ));
                    feedback_tokens.push(plain_token("."));
                }
            }
        }

        return Ok(ReviewRetryMoveResult {
            outcome: "repeated_mistake".to_string(),
            move_san: Some(cand_san),
            feedback_tokens,
            arrows,
        });
    }

    let is_acceptable = request.acceptable_ucis.iter().any(|acc| {
        let acc_norm = normalize_uci_str(acc);
        if acc_norm.is_empty() {
            return false;
        }
        parse_uci_move(&pos_before, &acc_norm)
            .map(|am| am == cand_mv)
            .unwrap_or_else(|| acc_norm == cand_norm || acc_norm == cand_canonical_uci)
    });

    if is_acceptable {
        let cand_arrow = move_endpoints(&cand_mv).map(|(from, to)| ConceptArrow {
            from,
            to,
            color: "blue".to_string(),
        });
        let mut arrows = Vec::new();
        if let Some(ca) = cand_arrow.clone() {
            arrows.push(ca);
        }
        if let Some(ba) = best_arrow.clone() {
            if !arrows.contains(&ba) {
                arrows.push(ba);
            }
        }

        let mut feedback_tokens = vec![interactive_token(
            cand_san.clone(),
            vec![cand_dest],
            cand_arrow.into_iter().collect(),
            "best",
        )];
        if let Some(bs) = best_san {
            feedback_tokens.push(plain_token(if is_en {
                " is a strong acceptable alternative! Top engine choice was "
            } else {
                " est une très bonne alternative ! Le premier choix du moteur était "
            }));
            feedback_tokens.push(interactive_token(
                bs,
                best_dest.into_iter().collect(),
                best_arrow.into_iter().collect(),
                "best",
            ));
            feedback_tokens.push(plain_token("."));
        } else {
            feedback_tokens.push(plain_token(if is_en {
                " is a strong acceptable alternative!"
            } else {
                " est une très bonne alternative !"
            }));
        }

        return Ok(ReviewRetryMoveResult {
            outcome: "acceptable".to_string(),
            move_san: Some(cand_san),
            feedback_tokens,
            arrows,
        });
    }

    // Outcome: "incorrect" (legal move, neither best nor acceptable nor repeated mistake)
    let mut after_cand = pos_before.clone();
    after_cand.play_unchecked(cand_mv);
    let leaves_dest_vulnerable =
        is_piece_vulnerable_on(&after_cand, move_dest_square(&cand_mv), pos_before.turn());

    let mut arrows = Vec::new();
    let mut feedback_tokens = vec![interactive_token(
        cand_san.clone(),
        vec![cand_dest],
        Vec::new(),
        "played",
    )];

    if leaves_dest_vulnerable {
        feedback_tokens.push(plain_token(if is_en {
            " leaves your piece vulnerable — look for a safer or more forcing move."
        } else {
            " laisse votre pièce vulnérable — cherchez un coup plus sûr ou plus forçant."
        }));
    } else {
        let nudge = match (tone, is_en) {
            ("direct", true) => " is not the best continuation. Try another move.",
            ("direct", false) => " n'est pas la meilleure continuation. Essayez un autre coup.",
            ("socratic", true) => " doesn't quite solve the position — what forcing checks, captures, or threats are available?",
            ("socratic", false) => " ne résout pas le problème — quels échecs, captures ou menaces avez-vous observés ?",
            (_, true) => " isn't quite right. Look closer for a stronger move!",
            (_, false) => " n'est pas encore le bon coup. Cherchez un coup plus précis !",
        };
        feedback_tokens.push(plain_token(nudge));
    }

    if request.reveal_solution {
        if let Some(arr) = best_arrow {
            arrows.push(arr.clone());
            if let Some(bs) = best_san {
                feedback_tokens.push(plain_token(if is_en {
                    " The best move was "
                } else {
                    " Le meilleur coup était "
                }));
                feedback_tokens.push(interactive_token(
                    bs,
                    best_dest.into_iter().collect(),
                    vec![arr],
                    "best",
                ));
                feedback_tokens.push(plain_token("."));
            }
        }
    }

    Ok(ReviewRetryMoveResult {
        outcome: "incorrect".to_string(),
        move_san: Some(cand_san),
        feedback_tokens,
        arrows,
    })
}

// ---------------------------------------------------------------------------
// Deterministic unit tests (zero external engine binary)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_best_line(
        score: ScoreValue,
        uci_moves: &[&str],
        san_moves: &[&str],
        multipv: u16,
        depth: u32,
    ) -> BestMoves {
        BestMoves {
            nodes: 10_000,
            depth,
            score: Score {
                value: score,
                wdl: None,
                lower_bound: None,
                upper_bound: None,
            },
            uci_moves: uci_moves.iter().map(|s| s.to_string()).collect(),
            san_moves: san_moves.iter().map(|s| s.to_string()).collect(),
            multipv,
            nps: 500_000,
        }
    }

    fn parse_pos_and_move(fen: &str, uci: &str) -> (Chess, Chess, CastlingMode, Move) {
        let (pos_before, mode) = parse_position(fen).expect("valid fen");
        let mv = parse_uci_move(&pos_before, uci).expect("legal move");
        let mut pos_after = pos_before.clone();
        pos_after.play_unchecked(mv);
        (pos_before, pos_after, mode, mv)
    }

    #[test]
    fn expected_points_monotonicity_zero_and_elo_sensitivity() {
        // Exact 0.5 at 0 cp across all Elos
        assert_eq!(expected_points(0, None), 0.5);
        assert_eq!(expected_points(0, Some(800)), 0.5);
        assert_eq!(expected_points(0, Some(2200)), 0.5);

        // Strict monotonicity in centipawns
        let cps = [-1000, -500, -200, -50, 0, 50, 200, 500, 1000];
        for elo in [Some(800), Some(1500), Some(2200)] {
            for pair in cps.windows(2) {
                let a = expected_points(pair[0], elo);
                let b = expected_points(pair[1], elo);
                assert!((0.0..=1.0).contains(&a));
                assert!((0.0..=1.0).contains(&b));
                assert!(
                    a < b,
                    "expected {a} < {b} for cp {} -> {}",
                    pair[0],
                    pair[1]
                );
            }
        }

        // Higher Elo has steeper slope (greater EP for +200 cp, lower EP for -200 cp)
        let ep_800_pos = expected_points(200, Some(800));
        let ep_2200_pos = expected_points(200, Some(2200));
        assert!(
            ep_2200_pos > ep_800_pos + 0.05,
            "expected steeper slope at 2200 ({ep_2200_pos}) vs 800 ({ep_800_pos})"
        );

        let ep_800_neg = expected_points(-200, Some(800));
        let ep_2200_neg = expected_points(-200, Some(2200));
        assert!(
            ep_2200_neg < ep_800_neg - 0.05,
            "expected steeper negative slope at 2200 ({ep_2200_neg}) vs 800 ({ep_800_neg})"
        );

        // Symmetry & non-negative loss
        assert!(
            (expected_points(300, Some(1500)) + expected_points(-300, Some(1500)) - 1.0).abs()
                < 1e-12
        );
        assert_eq!(expected_points_loss(0.4, 0.7), 0.0);
        assert!((expected_points_loss(0.8, 0.5) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn compute_review_key_is_deterministic_and_sensitive_to_inputs() {
        let moves = vec!["e2e4".to_string(), "e7e5".to_string()];
        let k1 = compute_review_key(
            STANDARD_START_FEN,
            &moves,
            &GoMode::Depth(16),
            "fr",
            "classic",
        );
        let k2 = compute_review_key(
            STANDARD_START_FEN,
            &moves,
            &GoMode::Depth(16),
            "FR",
            "CLASSIC",
        );
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 16);

        let k_lang = compute_review_key(
            STANDARD_START_FEN,
            &moves,
            &GoMode::Depth(16),
            "en",
            "classic",
        );
        let k_tone = compute_review_key(
            STANDARD_START_FEN,
            &moves,
            &GoMode::Depth(16),
            "fr",
            "socratic",
        );
        let k_depth = compute_review_key(
            STANDARD_START_FEN,
            &moves,
            &GoMode::Depth(18),
            "fr",
            "classic",
        );
        assert_ne!(k1, k_lang);
        assert_ne!(k1, k_tone);
        assert_ne!(k1, k_depth);
    }

    #[test]
    fn estimate_game_rating_is_bounded_and_monotonic() {
        assert!((200..=3200).contains(&estimate_game_rating(0.0, Some(400), Some(400))));
        assert!((200..=3200).contains(&estimate_game_rating(100.0, Some(2800), Some(2800))));
        assert!((200..=3200).contains(&estimate_game_rating(f64::NAN, None, None)));

        let r50 = estimate_game_rating(50.0, Some(1500), Some(1500));
        let r75 = estimate_game_rating(75.0, Some(1500), Some(1500));
        let r95 = estimate_game_rating(95.0, Some(1500), Some(1500));
        assert!(r50 < r75 && r75 < r95, "expected {r50} < {r75} < {r95}");
    }

    #[test]
    fn classifies_all_eleven_move_categories_deterministically() {
        // 1. book
        let (pb, pa, mode, mv) = parse_pos_and_move(STANDARD_START_FEN, "e2e4");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "e2e4",
                best_uci: "e2e4",
                best_pv_uci: &["e2e4".to_string()],
                eval_before_cp: 20,
                ep_before: 0.52,
                ep_after: 0.52,
                ep_loss: 0.0,
                ep_second_best: Some(0.51),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: true,
                is_sacrifice: false,
            }),
            "book"
        );

        // Bongcloud-like blunder in book prefix fails ep_after >= 0.35 && ep_loss <= 0.08 -> NOT book!
        let (pb, pa, mode, mv) = parse_pos_and_move(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "e1e2",
        );
        assert_ne!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "e1e2",
                best_uci: "g1f3",
                best_pv_uci: &["g1f3".to_string()],
                eval_before_cp: 25,
                ep_before: 0.52,
                ep_after: 0.28,
                ep_loss: 0.24,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: true,
                is_sacrifice: false,
            }),
            "book"
        );

        // 2. brilliant (Greek gift Bxh7+! real sacrifice detected by is_sacrifice_move)
        let greek_gift_fen = "r1bq1rk1/ppp2ppp/2n1pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQ1RK1 w - - 0 8";
        let (pb, pa, mode, mv) = parse_pos_and_move(greek_gift_fen, "d3h7");
        let sac = is_sacrifice_move(&pb, &pa);
        assert!(sac, "Bxh7+ must be detected as a sacrifice");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "d3h7",
                best_uci: "d3h7",
                best_pv_uci: &["d3h7".to_string(), "g8h7".to_string()],
                eval_before_cp: 150,
                ep_before: 0.63,
                ep_after: 0.63,
                ep_loss: 0.0,
                ep_second_best: Some(0.52),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: sac,
            }),
            "brilliant"
        );

        // Non-critical sacrifice (PV2 almost equally good) or non-best sacrifice must NOT be "brilliant"
        assert_ne!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "d3h7",
                best_uci: "d3h7",
                best_pv_uci: &["d3h7".to_string(), "g8h7".to_string()],
                eval_before_cp: 150,
                ep_before: 0.63,
                ep_after: 0.63,
                ep_loss: 0.0,
                ep_second_best: Some(0.61), // PV2 equally good -> not brilliant
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: sac,
            }),
            "brilliant"
        );
        assert_ne!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "d3h7",
                best_uci: "c1d2", // played move is not the engine's best move -> not brilliant
                best_pv_uci: &["c1d2".to_string()],
                eval_before_cp: 150,
                ep_before: 0.63,
                ep_after: 0.62,
                ep_loss: 0.01,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: sac,
            }),
            "brilliant"
        );

        // 3. great (unique MultiPV>=2 move flipping losing -> equal or equal -> winning)
        let (pb, pa, mode, mv) = parse_pos_and_move(greek_gift_fen, "c1d2");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "c1d2",
                best_pv_uci: &["c1d2".to_string()],
                eval_before_cp: 280,
                ep_before: 0.74,
                ep_after: 0.74,
                ep_loss: 0.0,
                ep_second_best: Some(0.50), // equal -> winning flip with gap 0.24 >= 0.15
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "great"
        );
        // great also fires on losing -> equal flip
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "c1d2",
                best_pv_uci: &["c1d2".to_string()],
                eval_before_cp: 0,
                ep_before: 0.50,
                ep_after: 0.50,
                ep_loss: 0.0,
                ep_second_best: Some(0.22), // losing -> equal flip with gap 0.28 >= 0.15
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "great"
        );
        // Already winning -> winning without status flip stays "best", NOT "great"
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "c1d2",
                best_pv_uci: &["c1d2".to_string()],
                eval_before_cp: 700,
                ep_before: 0.93,
                ep_after: 0.93,
                ep_loss: 0.0,
                ep_second_best: Some(0.74), // both winning -> no flip
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "best"
        );

        // 4. best
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "c1d2",
                best_pv_uci: &["c1d2".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.54,
                ep_loss: 0.0,
                ep_second_best: Some(0.53),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "best"
        );

        // 5. excellent (0.005 < ep_loss <= 0.02)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.525,
                ep_loss: 0.015,
                ep_second_best: Some(0.525),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "excellent"
        );

        // 6. good (0.02 < ep_loss <= 0.05, quiet non-tricky)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.50,
                ep_loss: 0.04,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: Some(0.01),
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "good"
        );

        // 7. inaccuracy (0.05 < ep_loss <= 0.10, non-tricky)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.46,
                ep_loss: 0.08,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: Some(0.01),
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "inaccuracy"
        );

        // 8. mistake (0.10 < ep_loss <= 0.20, no missed tactical opportunity)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.39,
                ep_loss: 0.15,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "mistake"
        );

        // 9. miss (ep_loss >= 0.12 missing knight fork winning a rook in best_pv_uci)
        let fork_fen = "r3k2r/ppp2ppp/8/3N4/8/8/PPP2PPP/R3K2R w KQkq - 0 15";
        let (pb_f, pa_f, mode_f, mv_f) = parse_pos_and_move(fork_fen, "e1g1");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb_f,
                pos_after: &pa_f,
                castling_mode: mode_f,
                played_move: mv_f,
                played_uci: "e1g1",
                best_uci: "d5c7",
                best_pv_uci: &["d5c7".to_string(), "e8d7".to_string(), "c7a8".to_string()],
                eval_before_cp: 500,
                ep_before: 0.86,
                ep_after: 0.50,
                ep_loss: 0.36,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "miss"
        );

        // 10. blunder (ep_loss > 0.20, no missed tactical win / opponent mistake)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 40,
                ep_before: 0.54,
                ep_after: 0.22,
                ep_loss: 0.32,
                ep_second_best: Some(0.50),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "blunder"
        );

        // 11. tricky (0.02 < ep_loss <= 0.10, creates Scholar's mate-in-1 threat Qh5 threatening Qxf7#)
        let scholar_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3";
        let (pb_t, pa_t, mode_t, mv_t) = parse_pos_and_move(scholar_fen, "d1h5");
        assert!(creates_direct_mate_in_1_threat(&pb_t, &pa_t));
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb_t,
                pos_after: &pa_t,
                castling_mode: mode_t,
                played_move: mv_t,
                played_uci: "d1h5",
                best_uci: "g1f3",
                best_pv_uci: &["g1f3".to_string()],
                eval_before_cp: 30,
                ep_before: 0.53,
                ep_after: 0.47,
                ep_loss: 0.06,
                ep_second_best: Some(0.51),
                after_opp_ep_gap: Some(0.25), // opponent must find g6!
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "tricky"
        );

        // Simple retreat is NOT tricky (even if ep_loss is in (0.02, 0.10])
        let (pb_ret, pa_ret, mode_ret, mv_ret) = parse_pos_and_move(scholar_fen, "c4b3");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb_ret,
                pos_after: &pa_ret,
                castling_mode: mode_ret,
                played_move: mv_ret,
                played_uci: "c4b3",
                best_uci: "g1f3",
                best_pv_uci: &["g1f3".to_string()],
                eval_before_cp: 30,
                ep_before: 0.53,
                ep_after: 0.47,
                ep_loss: 0.06,
                ep_second_best: Some(0.51),
                after_opp_ep_gap: Some(0.20),
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: true,
            }),
            "inaccuracy"
        );

        // Simple recapture is NOT tricky
        let recap_fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
        let (pb_rc, pa_rc, mode_rc, mv_rc) = parse_pos_and_move(recap_fen, "e4d5");
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb_rc,
                pos_after: &pa_rc,
                castling_mode: mode_rc,
                played_move: mv_rc,
                played_uci: "e4d5",
                best_uci: "b1c3",
                best_pv_uci: &["b1c3".to_string()],
                eval_before_cp: 30,
                ep_before: 0.53,
                ep_after: 0.47,
                ep_loss: 0.06,
                ep_second_best: Some(0.51),
                after_opp_ep_gap: Some(0.20),
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: true,
                prev_move_dest: Some(Square::D5),
                in_book_prefix: false,
                is_sacrifice: true,
            }),
            "inaccuracy"
        );

        // Miss also fires on missed forced mate (eval_before_cp >= 950)
        assert_eq!(
            classify_review_move(&MoveClassificationContext {
                pos_before: &pb,
                pos_after: &pa,
                castling_mode: mode,
                played_move: mv,
                played_uci: "c1d2",
                best_uci: "e3e4",
                best_pv_uci: &["e3e4".to_string()],
                eval_before_cp: 1000,
                ep_before: 0.97,
                ep_after: 0.70,
                ep_loss: 0.27,
                ep_second_best: Some(0.70),
                after_opp_ep_gap: None,
                prev_ply_ep_loss: 0.0,
                prev_move_was_capture: false,
                prev_move_dest: None,
                in_book_prefix: false,
                is_sacrifice: false,
            }),
            "miss"
        );
    }

    #[test]
    fn null_move_position_clears_ep_square_and_skips_in_check() {
        // Position with legal en passant square d6 (1. e4 c5 2. e5 d5)
        let ep_fen = "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3";
        let (pos, _) = parse_position(ep_fen).unwrap();
        let (flipped, flipped_fen) = build_null_move_position(&pos).expect("valid null move");
        assert_eq!(flipped.turn(), Color::Black);
        assert!(
            flipped_fen.contains(" b KQkq - "),
            "ep_square must be cleared in null-move FEN: {flipped_fen}"
        );

        // Position where side to move is in check -> must return None
        let check_fen = "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2";
        let (pos_chk, _) = parse_position(check_fen).unwrap();
        assert!(pos_chk.is_check());
        assert!(build_null_move_position(&pos_chk).is_none());
    }

    #[test]
    fn dynamic_show_action_labels_and_tones_work_in_fr_and_en() {
        assert_eq!(label_show("mate", "fr"), "Voir le mat");
        assert_eq!(label_show("fork", "fr"), "Voir la fourchette");
        assert_eq!(label_show("pin", "fr"), "Voir le clouage");
        assert_eq!(label_show("lost_piece", "fr"), "Voir la pièce perdue");
        assert_eq!(label_show("threat", "fr"), "Voir la menace");
        assert_eq!(label_show("refutation", "fr"), "Voir la réfutation");
        assert_eq!(label_show("idea", "fr"), "Voir l'idée");

        assert_eq!(label_show("mate", "en"), "Show mate");
        assert_eq!(label_show("fork", "en"), "Show fork");
        assert_eq!(label_show("pin", "en"), "Show pin");
        assert_eq!(label_show("lost_piece", "en"), "Show lost piece");
        assert_eq!(label_show("threat", "en"), "Show threat");
        assert_eq!(label_show("refutation", "en"), "Show refutation");
        assert_eq!(label_show("idea", "en"), "Show idea");

        let fen = "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4";
        let (pb, pa, _mode, mv) = parse_pos_and_move(fen, "f3g5");
        for lang in ["fr", "en"] {
            for tone in ["classic", "direct", "socratic"] {
                let tokens = build_coach_bubble_tokens(
                    "blunder",
                    &pb,
                    &pa,
                    &mv,
                    "Ng5",
                    "d2d3",
                    "d3",
                    &["d8g5".to_string()],
                    &["Qxg5".to_string()],
                    &[],
                    &[],
                    None,
                    None,
                    false,
                    lang,
                    tone,
                );
                let joined: String = tokens.iter().map(|t| t.text.as_str()).collect();
                assert!(!joined.trim().is_empty(), "empty bubble for {lang}/{tone}");
                assert!(
                    tokens.iter().any(|t| !t.highlight_squares.is_empty()),
                    "missing interactive token for {lang}/{tone}"
                );
            }
        }
    }

    struct MockReviewEvaluator {
        responses: HashMap<(String, u16), EvaluatedPosition>,
        calls: Vec<(String, u16, GoMode)>,
        shutdown_called: bool,
    }

    impl MockReviewEvaluator {
        fn new() -> Self {
            Self {
                responses: HashMap::new(),
                calls: Vec::new(),
                shutdown_called: false,
            }
        }

        fn insert(&mut self, fen: &str, multipv: u16, eval: EvaluatedPosition) {
            self.responses.insert((fen.to_string(), multipv), eval);
        }
    }

    impl ReviewEvaluator for MockReviewEvaluator {
        async fn new_game(
            &mut self,
            cancel: &AtomicBool,
            _cancel_notify: &Notify,
        ) -> Result<(), Error> {
            if cancel.load(Ordering::SeqCst) {
                return Err(Error::AnalysisCancelled);
            }
            Ok(())
        }

        async fn evaluate(
            &mut self,
            position_fen: &str,
            _start_fen: &str,
            _moves: &[String],
            pos: &Chess,
            multipv: u16,
            go_mode: &GoMode,
            cancel: &AtomicBool,
            _cancel_notify: &Notify,
        ) -> Result<EvaluatedPosition, Error> {
            if cancel.load(Ordering::SeqCst) {
                return Err(Error::AnalysisCancelled);
            }
            self.calls
                .push((position_fen.to_string(), multipv, go_mode.clone()));
            if let Some(eval) = self.responses.get(&(position_fen.to_string(), multipv)) {
                return Ok(eval.clone());
            }
            let fallback_move = pos.legal_moves().into_iter().next();
            let (uci_moves, san_moves) = if let Some(mv) = fallback_move {
                let uci = UciMove::from_move(mv, CastlingMode::Standard).to_string();
                let san = SanPlus::from_move(pos.clone(), mv).to_string();
                (vec![uci], vec![san])
            } else {
                (vec![], vec![])
            };
            Ok(EvaluatedPosition {
                best_lines: vec![BestMoves {
                    depth: 16,
                    score: Score {
                        value: ScoreValue::Cp(0),
                        wdl: None,
                        lower_bound: None,
                        upper_bound: None,
                    },
                    uci_moves,
                    san_moves,
                    multipv: 1,
                    ..BestMoves::default()
                }],
            })
        }

        async fn shutdown(&mut self) -> Result<(), Error> {
            self.shutdown_called = true;
            Ok(())
        }
    }

    #[tokio::test]
    async fn run_game_review_with_mocked_multipv2_evaluator_full_pipeline() {
        // 1. e4 e5 2. Nf3 Nc6 3. Bc4 d6 4. Ng5?! (hangs knight to Qxg5)
        // Wait: on ply 7, let's also include a quiet blunder ply 5 (3. a3?) where Black has a quiet null-move threat!
        // Let's play: 1. e4 e5 2. Nf3 Nc6 3. Bb5 (book!) 3... a6 (book!) 4. Ba4 (book!) 4... f6?? (quiet blunder -> quiet refutation + null-move threat)
        // Actually even better: 4... g5?? allows quiet or tactical refutation, or:
        // Ply 1: e2e4 (book), Ply 2: e7e5 (book), Ply 3: g1f3 (book), Ply 4: b8c6 (book),
        // Ply 5: f1c4 (book), Ply 6: d7d6 (book),
        // Ply 7: a2a3 (quiet mistake: best is d2d3, refutation is quiet c8g4, null-move threat is quiet c8g4!)
        // Ply 8: f7f6 (blunder: hangs mate/tactic, refutation is d1h5)
        let moves_uci = vec![
            "e2e4".to_string(),
            "e7e5".to_string(),
            "g1f3".to_string(),
            "b8c6".to_string(),
            "f1c4".to_string(),
            "d7d6".to_string(),
            "a2a3".to_string(),
            "f7f6".to_string(),
        ];

        // Precompute exact FENs along the game
        let mut pos = Chess::new();
        let mut fens = vec![Fen::from_position(&pos, EnPassantMode::Legal).to_string()];
        let mut positions = vec![pos.clone()];
        for u in &moves_uci {
            let mv = parse_uci_move(&pos, u).unwrap();
            pos.play_unchecked(mv);
            positions.push(pos.clone());
            fens.push(Fen::from_position(&pos, EnPassantMode::Legal).to_string());
        }

        let mut mock = MockReviewEvaluator::new();
        // Plies 0..6: balanced opening book evaluations
        mock.insert(
            &fens[0],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(20), &["e2e4", "e7e5"], &["e4", "e5"], 1, 18),
                    mk_best_line(ScoreValue::Cp(15), &["d2d4", "d7d5"], &["d4", "d5"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[1],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(20), &["e7e5", "g1f3"], &["e5", "Nf3"], 1, 18),
                    mk_best_line(ScoreValue::Cp(25), &["c7c5"], &["c5"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[2],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(
                        ScoreValue::Cp(25),
                        &["g1f3", "b8c6"],
                        &["Nf3", "Nc6"],
                        1,
                        18,
                    ),
                    mk_best_line(ScoreValue::Cp(20), &["b1c3"], &["Nc3"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[3],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(
                        ScoreValue::Cp(25),
                        &["b8c6", "f1c4"],
                        &["Nc6", "Bc4"],
                        1,
                        18,
                    ),
                    mk_best_line(ScoreValue::Cp(30), &["g8f6"], &["Nf6"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[4],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(30), &["f1c4", "d7d6"], &["Bc4", "d6"], 1, 18),
                    mk_best_line(ScoreValue::Cp(28), &["f1b5"], &["Bb5"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[5],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(35), &["d7d6", "d2d3"], &["d6", "d3"], 1, 18),
                    mk_best_line(ScoreValue::Cp(30), &["f8c5"], &["Bc5"], 2, 18),
                ],
            },
        );
        // Ply 7 (index 6 -> 7): White plays quiet mistake a2a3 (best is quiet d2d3 + acceptable c2c3)
        // Eval before: +40 cp; Eval after: -150 cp (White POV) -> EP loss ~0.16 (mistake, quiet refutation c8g4!)
        mock.insert(
            &fens[6],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(40), &["d2d3", "g8f6"], &["d3", "Nf6"], 1, 18),
                    mk_best_line(ScoreValue::Cp(32), &["c2c3", "g8f6"], &["c3", "Nf6"], 2, 18),
                ],
            },
        );
        mock.insert(
            &fens[7],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(
                        ScoreValue::Cp(-150),
                        &["c8g4", "h2h3"],
                        &["Bg4", "h3"],
                        1,
                        18,
                    ),
                    mk_best_line(ScoreValue::Cp(-110), &["g8f6"], &["Nf6"], 2, 18),
                ],
            },
        );
        // Ply 8 (index 7 -> 8): Black plays f7f6 (blunder! Eval jumps from -150 to +380 White POV)
        mock.insert(
            &fens[8],
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(
                        ScoreValue::Cp(380),
                        &["f3h4", "g7g6", "d1h5"],
                        &["Nh4", "g6", "Qh5"],
                        1,
                        18,
                    ),
                    mk_best_line(ScoreValue::Cp(250), &["d2d4"], &["d4"], 2, 18),
                ],
            },
        );

        // Targeted Null-Move Threat for quiet Key Move ply 7 (index 6): Black to move gets free Bg4!
        let (_flipped6, flipped_fen6) = build_null_move_position(&positions[6]).unwrap();
        mock.insert(
            &flipped_fen6,
            1,
            EvaluatedPosition {
                best_lines: vec![mk_best_line(
                    ScoreValue::Cp(-240), // White POV = -240 -> Black POV = +240 >= -40 + 120
                    &["c8g4", "h2h3", "g4h5"],
                    &["Bg4", "h3", "Bh5"],
                    1,
                    8,
                )],
            },
        );

        let request = GameReviewRequest {
            start_fen: STANDARD_START_FEN.to_string(),
            moves_uci,
            white_name: Some("Alice".to_string()),
            black_name: Some("Bob".to_string()),
            white_elo: Some(1500),
            black_elo: Some(1550),
            player_name: Some("Alice".to_string()),
            engine_path: PathBuf::from("/fake/stockfish"),
            engine_name: "MockFish".to_string(),
            engine_options: Vec::new(),
            go_mode: GoMode::Depth(18),
            tone: Some("classic".to_string()),
            enable_null_move_threat: Some(true),
            force_recompute: false,
            precomputed_evals: None,
        };

        let cancel = AtomicBool::new(false);
        let cancel_notify = Notify::new();
        let mut progress_stages: Vec<String> = Vec::new();

        let report = run_game_review_with_evaluator(
            &request,
            "fr",
            &mut mock,
            &cancel,
            &cancel_notify,
            |p| progress_stages.push(p.stage),
            |_opening_name| {
                Some(OpeningPersonalRecord {
                    games: 12,
                    wins: 7,
                    draws: 2,
                    losses: 3,
                })
            },
        )
        .await
        .expect("review succeeds");

        assert!(mock.shutdown_called, "evaluator must be shut down cleanly");
        assert_eq!(report.plies.len(), 8);
        assert_eq!(report.analysis_depth, 18);
        assert_eq!(report.language, "fr");
        assert_eq!(report.tone, "classic");
        assert!(!report.from_cache);
        assert!(!report.summary_line.is_empty());

        // Verify reverse-order evaluation on main pass (first call is fens[8] with multipv=2)
        assert_eq!(mock.calls[0].0, fens[8]);
        assert_eq!(mock.calls[0].1, 2);

        // Verify opening book detection + personal record + single is_last_book_move
        assert!(report.opening_name.is_some());
        let last_book_plies: Vec<u32> = report
            .plies
            .iter()
            .filter(|p| p.is_last_book_move)
            .map(|p| p.ply)
            .collect();
        assert_eq!(last_book_plies.len(), 1);
        let first_book = &report.plies[0];
        assert_eq!(first_book.classification, "book");
        let ctx = first_book.opening_context.as_ref().expect("book context");
        assert_eq!(ctx.personal_games, 12);
        assert_eq!(ctx.personal_wins, 7);

        // Verify ply 7 (index 6): mistake with best_pv, FREE refutation_pv, retry_acceptable_ucis, and Null-Move Threat!
        let ply7 = &report.plies[6];
        assert_eq!(ply7.classification, "mistake");
        assert!(ply7.is_key_move);
        assert!(ply7.retry_eligible);
        assert_eq!(ply7.best_pv_uci, vec!["d2d3", "g8f6"]);
        assert_eq!(ply7.refutation_pv_uci, vec!["c8g4", "h2h3"]);
        assert!(ply7.retry_acceptable_ucis.contains(&"d2d3".to_string()));
        assert!(ply7.retry_acceptable_ucis.contains(&"c2c3".to_string()));
        assert_eq!(ply7.null_move_threat_uci, vec!["c8g4", "h2h3", "g4h5"]);
        assert!(ply7.threat_summary.is_some());
        assert!(ply7.show_action.is_some());
        assert!(ply7.best_line_action.is_some());
        assert!(
            ply7.tokens
                .iter()
                .any(|t| !t.highlight_squares.is_empty() || !t.arrows.is_empty()),
            "expected interactive bubble tokens with squares/arrows"
        );

        // Verify ply 8 (index 7): blunder (or miss because prev ply lost 0.16 >= 0.15! -> miss!)
        let ply8 = &report.plies[7];
        assert_eq!(ply8.classification, "miss");
        assert!(ply8.is_key_move);
        assert!(report.key_move_plies.contains(&7));
        assert!(report.key_move_plies.contains(&8));

        // Verify phase grades & rating estimates
        assert_eq!(report.white.phase_grades.len(), 3);
        assert_eq!(report.black.phase_grades.len(), 3);
        assert!((200..=3200).contains(&report.white.estimated_rating));
        assert!((200..=3200).contains(&report.black.estimated_rating));
        assert!(progress_stages.contains(&"evaluating".to_string()));
        assert!(progress_stages.contains(&"threats".to_string()));
        assert!(progress_stages.contains(&"building_report".to_string()));
    }

    #[tokio::test]
    async fn run_game_review_respects_cancellation_and_shuts_down() {
        let mut mock = MockReviewEvaluator::new();
        let request = GameReviewRequest {
            start_fen: STANDARD_START_FEN.to_string(),
            moves_uci: vec!["e2e4".to_string(), "e7e5".to_string()],
            white_name: None,
            black_name: None,
            white_elo: None,
            black_elo: None,
            player_name: None,
            engine_path: PathBuf::from("/fake/stockfish"),
            engine_name: "MockFish".to_string(),
            engine_options: Vec::new(),
            go_mode: GoMode::Depth(12),
            tone: None,
            enable_null_move_threat: Some(false),
            force_recompute: false,
            precomputed_evals: None,
        };
        let cancel = AtomicBool::new(true);
        let notify = Notify::new();
        let res = run_game_review_with_evaluator(
            &request,
            "en",
            &mut mock,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await;
        assert!(matches!(res, Err(Error::AnalysisCancelled)));
        assert!(mock.shutdown_called);
    }

    #[test]
    fn check_review_retry_move_covers_all_five_outcomes_and_strict_anti_spoiler() {
        let fen = "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4";
        let base = |candidate: &str, reveal: bool| ReviewRetryMoveRequest {
            fen_before: fen.to_string(),
            played_uci: "f3g5".to_string(), // mistake played in game
            best_uci: "d2d3".to_string(),
            acceptable_ucis: vec!["d2d3".to_string(), "c2c3".to_string()],
            candidate_uci: candidate.to_string(),
            language: Some("fr".to_string()),
            tone: Some("classic".to_string()),
            reveal_solution: reveal,
        };

        // 1. best
        let res_best = check_review_retry_move(&base("d2d3", false)).unwrap();
        assert_eq!(res_best.outcome, "best");
        assert_eq!(res_best.move_san.as_deref(), Some("d3"));
        assert_eq!(res_best.arrows.len(), 1);
        assert_eq!(res_best.arrows[0].color, "green");

        // 2. acceptable
        let res_acc = check_review_retry_move(&base("c2c3", false)).unwrap();
        assert_eq!(res_acc.outcome, "acceptable");
        assert_eq!(res_acc.move_san.as_deref(), Some("c3"));
        assert!(!res_acc.arrows.is_empty());

        // 3. repeated_mistake (anti-spoiler when reveal=false)
        let res_rep = check_review_retry_move(&base("f3g5", false)).unwrap();
        assert_eq!(res_rep.outcome, "repeated_mistake");
        assert_eq!(res_rep.move_san.as_deref(), Some("Ng5"));
        assert!(
            res_rep.arrows.is_empty(),
            "anti-spoiler: arrows must be empty"
        );
        assert!(res_rep.feedback_tokens.iter().all(|t| t.arrows.is_empty()));
        let joined_rep: String = res_rep
            .feedback_tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        assert!(
            !joined_rep.contains("d3"),
            "must not leak best move SAN: {joined_rep}"
        );

        // 4. incorrect (anti-spoiler when reveal=false, reveals when reveal=true)
        let res_inc = check_review_retry_move(&base("a2a3", false)).unwrap();
        assert_eq!(res_inc.outcome, "incorrect");
        assert_eq!(res_inc.move_san.as_deref(), Some("a3"));
        assert!(
            res_inc.arrows.is_empty(),
            "anti-spoiler: arrows must be empty"
        );
        assert!(res_inc.feedback_tokens.iter().all(|t| t.arrows.is_empty()));
        let joined_inc: String = res_inc
            .feedback_tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect();
        assert!(
            !joined_inc.contains("d3"),
            "must not leak best move SAN: {joined_inc}"
        );

        let res_inc_reveal = check_review_retry_move(&base("a2a3", true)).unwrap();
        assert_eq!(res_inc_reveal.outcome, "incorrect");
        assert_eq!(res_inc_reveal.arrows.len(), 1);
        assert_eq!(res_inc_reveal.arrows[0].from, "d2");
        assert_eq!(res_inc_reveal.arrows[0].to, "d3");

        // 5. illegal (anti-spoiler when reveal=false)
        let res_ill = check_review_retry_move(&base("e1e8", false)).unwrap();
        assert_eq!(res_ill.outcome, "illegal");
        assert_eq!(res_ill.move_san, None);
        assert!(
            res_ill.arrows.is_empty(),
            "anti-spoiler: arrows must be empty"
        );
        assert!(res_ill.feedback_tokens.iter().all(|t| t.arrows.is_empty()));

        // Promotion case normalization test (uppercase Q -> q)
        let promo_fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        let promo_req = ReviewRetryMoveRequest {
            fen_before: promo_fen.to_string(),
            played_uci: "e1d1".to_string(),
            best_uci: "a7a8q".to_string(),
            acceptable_ucis: vec!["a7a8q".to_string()],
            candidate_uci: "a7a8Q".to_string(),
            language: Some("en".to_string()),
            tone: Some("direct".to_string()),
            reveal_solution: false,
        };
        let res_promo = check_review_retry_move(&promo_req).unwrap();
        assert_eq!(res_promo.outcome, "best");
        assert_eq!(res_promo.move_san.as_deref(), Some("a8=Q+"));
    }

    #[tokio::test]
    async fn show_action_mate_label_requires_real_mate_not_cp_ceiling() {
        // 1-ply game from a quiet middlegame position where White plays a2a3.
        let start_fen = "r1bq1rk1/ppp2ppp/2n1pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQ1RK1 w - - 0 8";
        let (pos0, _) = parse_position(start_fen).unwrap();
        let mv = parse_uci_move(&pos0, "a2a3").unwrap();
        let mut pos1 = pos0.clone();
        pos1.play_unchecked(mv);
        let fen0 = Fen::from_position(&pos0, EnPassantMode::Legal).to_string();
        let fen1 = Fen::from_position(&pos1, EnPassantMode::Legal).to_string();

        let make_request = || GameReviewRequest {
            start_fen: start_fen.to_string(),
            moves_uci: vec!["a2a3".to_string()],
            white_name: None,
            black_name: None,
            white_elo: Some(1500),
            black_elo: Some(1500),
            player_name: None,
            engine_path: PathBuf::from("/fake/stockfish"),
            engine_name: "MockFish".to_string(),
            engine_options: Vec::new(),
            go_mode: GoMode::Depth(16),
            tone: Some("classic".to_string()),
            enable_null_move_threat: Some(false),
            force_recompute: false,
            precomputed_evals: None,
        };

        // Case 1: Non-mate ScoreValue::Cp(1000) -> ScoreValue::Cp(-1000) must NOT label "Voir le mat" / "Show mate"
        let mut mock_cp = MockReviewEvaluator::new();
        mock_cp.insert(
            &fen0,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(1000), &["e3e4"], &["e4"], 1, 16),
                    mk_best_line(ScoreValue::Cp(100), &["c1d2"], &["Bd2"], 2, 16),
                ],
            },
        );
        mock_cp.insert(
            &fen1,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(-1000), &["b7b6"], &["b6"], 1, 16),
                    mk_best_line(ScoreValue::Cp(-500), &["h7h6"], &["h6"], 2, 16),
                ],
            },
        );

        let cancel = AtomicBool::new(false);
        let notify = Notify::new();
        let report_cp_fr = run_game_review_with_evaluator(
            &make_request(),
            "fr",
            &mut mock_cp,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .unwrap();
        let label_cp_fr = report_cp_fr.plies[0]
            .show_action
            .as_ref()
            .expect("show_action present")
            .label
            .as_str();
        assert_ne!(
            label_cp_fr, "Voir le mat",
            "non-mate Cp(±1000) must not be labeled Voir le mat"
        );

        let report_cp_en = run_game_review_with_evaluator(
            &make_request(),
            "en",
            &mut mock_cp,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .unwrap();
        let label_cp_en = report_cp_en.plies[0]
            .show_action
            .as_ref()
            .expect("show_action present")
            .label
            .as_str();
        assert_ne!(
            label_cp_en, "Show mate",
            "non-mate Cp(±1000) must not be labeled Show mate"
        );

        // Case 2: Real ScoreValue::Mate(-2) (Black has forced mate after White's blunder) DOES label "Voir le mat" / "Show mate"
        let mut mock_mate = MockReviewEvaluator::new();
        mock_mate.insert(
            &fen0,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(0), &["e3e4"], &["e4"], 1, 16),
                    mk_best_line(ScoreValue::Cp(-20), &["c1d2"], &["Bd2"], 2, 16),
                ],
            },
        );
        mock_mate.insert(
            &fen1,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Mate(-2), &["b7b6"], &["b6"], 1, 16),
                    mk_best_line(ScoreValue::Cp(-300), &["h7h6"], &["h6"], 2, 16),
                ],
            },
        );

        let report_mate_fr = run_game_review_with_evaluator(
            &make_request(),
            "fr",
            &mut mock_mate,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .unwrap();
        assert_eq!(
            report_mate_fr.plies[0]
                .show_action
                .as_ref()
                .map(|a| a.label.as_str()),
            Some("Voir le mat")
        );

        let report_mate_en = run_game_review_with_evaluator(
            &make_request(),
            "en",
            &mut mock_mate,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .unwrap();
        assert_eq!(
            report_mate_en.plies[0]
                .show_action
                .as_ref()
                .map(|a| a.label.as_str()),
            Some("Show mate")
        );

        // Case 3: Real ScoreValue::Mate(3) missed by White (classification = miss) DOES label "Voir le mat"
        let mut mock_missed_mate = MockReviewEvaluator::new();
        mock_missed_mate.insert(
            &fen0,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Mate(3), &["e3e4"], &["e4"], 1, 16),
                    mk_best_line(ScoreValue::Cp(50), &["c1d2"], &["Bd2"], 2, 16),
                ],
            },
        );
        mock_missed_mate.insert(
            &fen1,
            2,
            EvaluatedPosition {
                best_lines: vec![
                    mk_best_line(ScoreValue::Cp(0), &["b7b6"], &["b6"], 1, 16),
                    mk_best_line(ScoreValue::Cp(10), &["h7h6"], &["h6"], 2, 16),
                ],
            },
        );

        let report_missed_mate = run_game_review_with_evaluator(
            &make_request(),
            "fr",
            &mut mock_missed_mate,
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .unwrap();
        assert_eq!(report_missed_mate.plies[0].classification, "miss");
        assert_eq!(
            report_missed_mate.plies[0]
                .show_action
                .as_ref()
                .map(|a| a.label.as_str()),
            Some("Voir le mat")
        );
    }

    #[test]
    fn bestmove_line_detection_handles_none_and_standard() {
        assert!(is_bestmove_line("bestmove e2e4 ponder e7e5"));
        assert!(is_bestmove_line("bestmove (none)"));
        assert!(is_bestmove_line("bestmove 0000"));
        assert!(is_bestmove_line("  bestmove (none)"));
        assert!(!is_bestmove_line("info depth 14 score cp 25 pv e2e4"));
        assert!(!is_bestmove_line("readyok"));
    }

    #[tokio::test]
    async fn precomputed_evals_builds_full_review_without_spawning_engine() {
        // Non-existent engine path proves zero subprocesses are spawned when precomputed_evals is supplied.
        let request = GameReviewRequest {
            start_fen: STANDARD_START_FEN.to_string(),
            moves_uci: vec!["e2e4".to_string(), "e7e5".to_string()],
            white_name: Some("White".to_string()),
            black_name: Some("Black".to_string()),
            white_elo: Some(1500),
            black_elo: Some(1500),
            player_name: None,
            engine_path: PathBuf::from("/nonexistent/should-not-spawn"),
            engine_name: "Rapport d'analyse".to_string(),
            engine_options: Vec::new(),
            go_mode: GoMode::Depth(18),
            tone: Some("classic".to_string()),
            enable_null_move_threat: Some(true),
            force_recompute: true,
            precomputed_evals: Some(vec![
                PrecomputedPositionEval {
                    lines: vec![PrecomputedLine {
                        depth: 18,
                        score_cp: Some(30),
                        score_mate: None,
                        uci_moves: vec!["e2e4".to_string(), "e7e5".to_string()],
                    }],
                },
                PrecomputedPositionEval {
                    lines: vec![PrecomputedLine {
                        depth: 18,
                        score_cp: Some(25),
                        score_mate: None,
                        uci_moves: vec!["e7e5".to_string(), "g1f3".to_string()],
                    }],
                },
                PrecomputedPositionEval {
                    lines: vec![PrecomputedLine {
                        depth: 18,
                        score_cp: Some(35),
                        score_mate: None,
                        uci_moves: vec!["g1f3".to_string(), "b8c6".to_string()],
                    }],
                },
            ]),
        };

        let cancel = AtomicBool::new(false);
        let notify = Notify::new();
        let report = run_game_review_with_uci(
            &request,
            "fr",
            &cancel,
            &notify,
            |_| {},
            |_| None,
        )
        .await
        .expect("precomputed review should succeed without spawning UCI binary");

        assert_eq!(report.plies.len(), 2);
        assert_eq!(report.analysis_depth, 18);
        assert_eq!(report.plies[0].best_san, "e4");
        assert_eq!(report.plies[1].best_san, "e5");
        assert_eq!(report.plies[0].refutation_pv_san.first().map(String::as_str), Some("e5"));
    }
}
