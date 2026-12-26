use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    fs,
    future::Future,
    io,
    ops::ControlFlow,
    path::{Path, PathBuf},
    pin::Pin,
    time::Duration,
};

use duckdb::{params, Connection};
use pgn_reader::{RawComment, RawTag, Reader, SanPlus as PgnSanPlus, Skip, Visitor};
use serde::{Deserialize, Serialize};
use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, Color, EnPassantMode, FromSetup,
    Position,
};
use specta::Type;

use crate::{
    db::get_duckdb_pool,
    error::Error,
    opening::get_opening_info_from_fens,
    AppState,
};

use super::{
    concepts::{
        extract_move_comparison, ConceptExtractInput, MoveComparisonConcepts, PositionFacts,
        PvOutcomeFacts,
    },
    llm::{verify_grounding, ChatMessage, CoachExplainMode, LlmRuntimeConfig, LlmTransport},
    reader::extract_mainline_moves,
    store::{CachedRepertoireSheet, CoachState, OpeningTrapSample},
};

const STANDARD_START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const MAX_SCAN_DIR_DEPTH: usize = 4;
const DEFAULT_MAX_PLY: u32 = 16;
const MIN_MAX_PLY: u32 = 4;
const MAX_ALLOWED_PLY: u32 = 24;
const DEFAULT_MIN_PERSONAL_GAMES: u32 = 3;
const DEFAULT_MIN_REACH_PCT: f64 = 0.5;
const DEFAULT_MAX_RECOMMENDED_PLY: u32 = 16;
const DEFAULT_MAX_EXPLORER_REQUESTS: u32 = 25;
const MAX_EXPLORER_REQUESTS_CAP: u32 = 60;
const EXPLORER_CACHE_TTL_DAYS: u32 = 30;
const EXPLORER_POLITE_DELAY_MS: u64 = 150;
const MAX_GAPS_RETURNED: usize = 20;
const MAX_PRUNING_RETURNED: usize = 20;
const COVERAGE_CHECK_MAX_PLY: usize = 10;

// ---------------------------------------------------------------------------
// Public specta-friendly types (zero u64/i64/usize fields to avoid BigInt)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoireFileInfo {
    pub path: String,
    pub name: String,
    pub tags: Vec<String>,
    pub games_count: u32,
    pub inferred_color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ExplorerMoveOption {
    pub uci: String,
    pub san: String,
    pub total_games: u32,
    pub play_rate_pct: f64,
    pub white_win_pct: f64,
    pub draw_pct: f64,
    pub black_win_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ExplorerPositionStats {
    pub fen: String,
    pub total_games: u32,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub moves: Vec<ExplorerMoveOption>,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct RepertoireAuditRequest {
    pub source_db: PathBuf,
    pub player_name: String,
    pub player_color: String,
    #[serde(default)]
    #[specta(optional)]
    pub repertoire_path: Option<PathBuf>,
    #[serde(default)]
    pub ratings: Vec<u32>,
    #[serde(default)]
    pub speeds: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub max_ply: Option<u32>,
    #[serde(default)]
    #[specta(optional)]
    pub min_personal_games: Option<u32>,
    #[serde(default)]
    #[specta(optional)]
    pub min_reach_pct: Option<f64>,
    #[serde(default)]
    #[specta(optional)]
    pub max_recommended_ply: Option<u32>,
    #[serde(default)]
    #[specta(optional)]
    pub max_explorer_requests: Option<u32>,
    #[serde(default)]
    #[specta(optional)]
    pub use_explorer: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoireGap {
    pub id: String,
    pub gap_kind: String,
    pub fen: String,
    pub line_san: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub trigger_move_uci: String,
    pub trigger_move_san: String,
    pub player_games: u32,
    pub player_score_pct: f64,
    pub explorer_play_rate_pct: Option<f64>,
    pub estimated_reach_pct: Option<f64>,
    pub opening_errors_count: u32,
    pub recommended_moves: Vec<ExplorerMoveOption>,
    pub priority_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoirePruningCandidate {
    pub fen: String,
    pub line_san: String,
    pub depth_ply: u32,
    pub reason: String,
    pub estimated_reach_pct: Option<f64>,
    pub subtree_nodes_saved: u32,
    pub player_games: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoireAuditSummary {
    pub player_color: String,
    pub repertoire_name: Option<String>,
    pub repertoire_nodes: u32,
    pub player_games_scanned: u32,
    pub covered_games_pct: f64,
    pub gaps_count: u32,
    pub pruning_candidates_count: u32,
    pub explorer_requests_used: u32,
    pub explorer_cache_hits: u32,
    pub explorer_offline_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoireAuditReport {
    pub summary: RepertoireAuditSummary,
    pub gaps: Vec<RepertoireGap>,
    pub pruning_candidates: Vec<RepertoirePruningCandidate>,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct RepertoireSheetRequest {
    pub fen: String,
    pub player_color: String,
    pub line_san: String,
    #[serde(default)]
    #[specta(optional)]
    pub opening_eco: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub opening_name: Option<String>,
    #[serde(default)]
    pub common_opponent_replies: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub player_name: Option<String>,
    #[serde(default)]
    pub force_regenerate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RepertoireSheetResult {
    pub sheet_key: String,
    pub fen: String,
    pub player_color: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub line_san: String,
    pub sheet_md: String,
    pub provider_used: String,
    pub model_used: String,
    pub from_cache: bool,
    pub used_fallback: bool,
    pub repaired: bool,
    pub grounding_warnings: Vec<String>,
    pub facts: PositionFacts,
}

// ---------------------------------------------------------------------------
// Internal helpers & key normalization
// ---------------------------------------------------------------------------

pub fn normalize_fen_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

pub fn explorer_cache_key(fen: &str, ratings: &[u32], speeds: &[String]) -> String {
    let fen_key = normalize_fen_key(fen);
    let mut r: Vec<u32> = ratings.to_vec();
    r.sort_unstable();
    r.dedup();
    let ratings_csv = r
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");

    let mut s: Vec<String> = speeds
        .iter()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .collect();
    s.sort();
    s.dedup();
    let speeds_csv = s.join(",");

    format!("{fen_key}|{ratings_csv}|{speeds_csv}")
}

pub fn repertoire_sheet_key(fen: &str, player_color: &str, language: &str) -> String {
    format!(
        "{}|{}|{}",
        normalize_fen_key(fen),
        player_color.trim().to_ascii_lowercase(),
        language.trim().to_ascii_lowercase()
    )
}

fn parse_player_color(raw: &str) -> Result<Color, Error> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "white" | "w" => Ok(Color::White),
        "black" | "b" => Ok(Color::Black),
        other => Err(Error::InvalidColor(other.to_string())),
    }
}

fn color_str(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

fn format_line_san(sans: &[String]) -> String {
    let mut parts = Vec::with_capacity(sans.len());
    for (idx, san) in sans.iter().enumerate() {
        let move_num = idx / 2 + 1;
        if idx % 2 == 0 {
            parts.push(format!("{move_num}. {san}"));
        } else {
            parts.push(san.clone());
        }
    }
    parts.join(" ")
}

fn parse_chess_from_fen(fen_str: &str) -> Result<Chess, Error> {
    let fen: Fen = fen_str.trim().parse()?;
    let setup = fen.as_setup().clone();
    let mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)?;
    Ok(pos)
}

fn apply_uci_on_fen(fen: &str, uci_str: &str) -> Option<(String, String, String)> {
    let pos = parse_chess_from_fen(fen).ok()?;
    let uci = UciMove::from_ascii(uci_str.trim().as_bytes()).ok()?;
    let mv = uci.to_move(&pos).ok()?;
    let san = SanPlus::from_move(pos.clone(), mv).to_string();
    let mut next = pos;
    next.play_unchecked(mv);
    let next_fen = Fen::from_position(&next, EnPassantMode::Legal).to_string();
    let next_key = normalize_fen_key(&next_fen);
    Some((next_fen, next_key, san))
}

fn percent_encode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                out.push_str(&format!("{b:02X}"));
            }
        }
    }
    out
}

fn u64_to_u32_sat(v: u64) -> u32 {
    v.min(u64::from(u32::MAX)) as u32
}

// ---------------------------------------------------------------------------
// Step 2A: Discovery & Multi-Variation PGN Repertoire Tree Parser
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SidecarInfoFile {
    #[serde(rename = "type")]
    file_type: String,
    #[serde(default)]
    tags: Vec<String>,
}

fn infer_color_from_hints(
    orientation_header: Option<&str>,
    tags: &[String],
    file_name: &str,
) -> Option<String> {
    if let Some(orient) = orientation_header {
        let low = orient.trim().to_ascii_lowercase();
        if low == "white" || low == "black" {
            return Some(low);
        }
    }
    for tag in tags {
        let low = tag.trim().to_ascii_lowercase();
        if low == "white" || low == "blancs" || low == "blanc" {
            return Some("white".to_string());
        }
        if low == "black" || low == "noirs" || low == "noir" {
            return Some("black".to_string());
        }
    }
    let name_low = file_name.to_ascii_lowercase();
    let mentions_white = name_low.contains("white") || name_low.contains("blanc");
    let mentions_black = name_low.contains("black") || name_low.contains("noir");
    match (mentions_white, mentions_black) {
        (true, false) => Some("white".to_string()),
        (false, true) => Some("black".to_string()),
        _ => None,
    }
}

struct QuickHeaderScanner {
    games_count: u32,
    orientation: Option<String>,
}

impl QuickHeaderScanner {
    fn new() -> Self {
        Self {
            games_count: 0,
            orientation: None,
        }
    }
}

impl Visitor for QuickHeaderScanner {
    type Tags = ();
    type Movetext = ();
    type Output = ();

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(())
    }

    fn tag(
        &mut self,
        _tags: &mut Self::Tags,
        key: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        if self.orientation.is_none() && key.eq_ignore_ascii_case(b"Orientation") {
            let val = String::from_utf8_lossy(value.decode().as_ref())
                .trim()
                .to_ascii_lowercase();
            if val == "white" || val == "black" {
                self.orientation = Some(val);
            }
        }
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, _tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        self.games_count = self.games_count.saturating_add(1);
        ControlFlow::Continue(())
    }

    fn begin_variation(
        &mut self,
        _movetext: &mut Self::Movetext,
    ) -> ControlFlow<Self::Output, Skip> {
        ControlFlow::Continue(Skip(true))
    }

    fn end_game(&mut self, _movetext: Self::Movetext) -> Self::Output {}
}

fn scan_repertoire_dir(
    dir: &Path,
    depth: usize,
    out: &mut Vec<RepertoireFileInfo>,
) -> Result<(), Error> {
    if depth > MAX_SCAN_DIR_DEPTH || !dir.exists() {
        return Ok(());
    }

    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            scan_repertoire_dir(&path, depth + 1, out)?;
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let is_pgn = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pgn"));
        if !is_pgn {
            continue;
        }

        let info_path = path.with_extension("info");
        if !info_path.is_file() {
            continue;
        }
        let Ok(raw_info) = fs::read_to_string(&info_path) else {
            continue;
        };
        let Ok(info) = serde_json::from_str::<SidecarInfoFile>(&raw_info) else {
            continue;
        };
        if !info.file_type.eq_ignore_ascii_case("repertoire") {
            continue;
        }

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("repertoire")
            .to_string();

        let (games_count, orientation_header) = match fs::read(&path) {
            Ok(bytes) => {
                let mut scanner = QuickHeaderScanner::new();
                let mut reader = Reader::new(bytes.as_slice());
                while matches!(reader.read_game(&mut scanner), Ok(Some(()))) {}
                (scanner.games_count, scanner.orientation)
            }
            Err(_) => (0, None),
        };

        let inferred_color =
            infer_color_from_hints(orientation_header.as_deref(), &info.tags, &name);

        out.push(RepertoireFileInfo {
            path: path.to_string_lossy().into_owned(),
            name,
            tags: info.tags,
            games_count,
            inferred_color,
        });
    }

    Ok(())
}

/// Discovers `.pgn` repertoire files (with sidecar `.info` having `type == "repertoire"`)
/// inside `documents_dir` up to depth 4.
pub fn list_repertoire_files(documents_dir: &Path) -> Result<Vec<RepertoireFileInfo>, Error> {
    let mut files = Vec::new();
    scan_repertoire_dir(documents_dir, 0, &mut files)?;
    files.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(files)
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RepertoireMoveEdge {
    pub uci: String,
    pub san: String,
    pub target_fen_key: String,
    pub comment: Option<String>,
    pub min_ply: u32,
    pub max_subtree_ply: u32,
    pub sample_line_san: String,
}

#[derive(Debug, Clone)]
pub struct RepertoireNode {
    pub fen: String,
    pub fen_key: String,
    pub turn: Color,
    pub min_ply: u32,
    pub sample_line_san: String,
    pub moves: BTreeMap<String, RepertoireMoveEdge>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RepertoireTree {
    pub player_color: Color,
    pub root_fen_key: String,
    pub positions: HashMap<String, RepertoireNode>,
    pub total_positions: u32,
    pub player_decision_nodes: u32,
    pub max_depth_ply: u32,
    pub leaf_count: u32,
}

impl RepertoireTree {
    pub fn prepared_player_moves(&self, fen_key: &str) -> Vec<&RepertoireMoveEdge> {
        self.positions
            .get(fen_key)
            .filter(|node| node.turn == self.player_color)
            .map(|node| node.moves.values().collect())
            .unwrap_or_default()
    }

    #[allow(dead_code)]
    pub fn covered_opponent_moves(&self, fen_key: &str) -> Vec<&RepertoireMoveEdge> {
        self.positions
            .get(fen_key)
            .filter(|node| node.turn != self.player_color)
            .map(|node| node.moves.values().collect())
            .unwrap_or_default()
    }

    /// Counts distinct repertoire nodes reachable strictly inside the subtree rooted at `start_key`.
    pub fn subtree_node_count(&self, start_key: &str) -> u32 {
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue = VecDeque::new();
        if self.positions.contains_key(start_key) {
            visited.insert(start_key.to_string());
            queue.push_back(start_key.to_string());
        }
        while let Some(key) = queue.pop_front() {
            if let Some(node) = self.positions.get(&key) {
                for edge in node.moves.values() {
                    if self.positions.contains_key(&edge.target_fen_key)
                        && visited.insert(edge.target_fen_key.clone())
                    {
                        queue.push_back(edge.target_fen_key.clone());
                    }
                }
            }
        }
        visited.len() as u32
    }
}

#[derive(Clone)]
struct RepertoireBranchState {
    pos: Chess,
    ply: u32,
    line_sans: Vec<String>,
    prev_state: Option<(Chess, u32, Vec<String>)>,
    last_move_edge: Option<(String, String)>,
    corrupted: bool,
}

struct RepertoireMovetext {
    pos: Chess,
    ply: u32,
    line_sans: Vec<String>,
    prev_state: Option<(Chess, u32, Vec<String>)>,
    last_move_edge: Option<(String, String)>,
    variation_stack: Vec<RepertoireBranchState>,
    pending_comment: String,
    corrupted: bool,
}

struct RepertoireTags {
    initial_fen: Option<String>,
}

struct RepertoirePgnVisitor {
    max_ply: u32,
    positions: HashMap<String, RepertoireNode>,
    root_fen_key: Option<String>,
}

impl RepertoirePgnVisitor {
    fn new(max_ply: u32) -> Self {
        Self {
            max_ply,
            positions: HashMap::new(),
            root_fen_key: None,
        }
    }

    fn ensure_node(&mut self, pos: &Chess, ply: u32, line_sans: &[String]) -> String {
        let fen = Fen::from_position(pos, EnPassantMode::Legal).to_string();
        let fen_key = normalize_fen_key(&fen);
        let sample_line = format_line_san(line_sans);
        let entry = self
            .positions
            .entry(fen_key.clone())
            .or_insert_with(|| RepertoireNode {
                fen,
                fen_key: fen_key.clone(),
                turn: pos.turn(),
                min_ply: ply,
                sample_line_san: sample_line.clone(),
                moves: BTreeMap::new(),
            });
        if ply < entry.min_ply {
            entry.min_ply = ply;
            if !sample_line.is_empty() {
                entry.sample_line_san = sample_line;
            }
        }
        fen_key
    }
}

impl Visitor for RepertoirePgnVisitor {
    type Tags = RepertoireTags;
    type Movetext = RepertoireMovetext;
    type Output = ();

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(RepertoireTags { initial_fen: None })
    }

    fn tag(
        &mut self,
        tags: &mut Self::Tags,
        key: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        if key.eq_ignore_ascii_case(b"FEN") {
            let decoded = String::from_utf8_lossy(value.decode().as_ref())
                .trim()
                .to_string();
            if !decoded.is_empty() {
                tags.initial_fen = Some(decoded);
            }
        }
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        let pos = match tags.initial_fen.as_deref() {
            Some(fen) => parse_chess_from_fen(fen).unwrap_or_default(),
            None => Chess::new(),
        };
        let root_key = self.ensure_node(&pos, 0, &[]);
        if self.root_fen_key.is_none() {
            self.root_fen_key = Some(root_key);
        }

        ControlFlow::Continue(RepertoireMovetext {
            pos,
            ply: 0,
            line_sans: Vec::new(),
            prev_state: None,
            last_move_edge: None,
            variation_stack: Vec::new(),
            pending_comment: String::new(),
            corrupted: false,
        })
    }

    fn san(
        &mut self,
        mt: &mut Self::Movetext,
        san_plus: PgnSanPlus,
    ) -> ControlFlow<Self::Output> {
        if mt.corrupted {
            return ControlFlow::Continue(());
        }

        let prev_pos = mt.pos.clone();
        let prev_ply = mt.ply;
        let prev_line = mt.line_sans.clone();

        let Ok(mv) = san_plus.san.to_move(&prev_pos) else {
            mt.corrupted = true;
            return ControlFlow::Continue(());
        };

        let san_str = SanPlus::from_move(prev_pos.clone(), mv).to_string();
        let uci_str = UciMove::from_standard(mv).to_string();

        let mut next_pos = prev_pos.clone();
        next_pos.play_unchecked(mv);
        let next_ply = prev_ply.saturating_add(1);
        let mut next_line = prev_line.clone();
        next_line.push(san_str.clone());

        mt.prev_state = Some((prev_pos.clone(), prev_ply, prev_line.clone()));

        if prev_ply < self.max_ply {
            let parent_key = self.ensure_node(&prev_pos, prev_ply, &prev_line);
            let target_key = self.ensure_node(&next_pos, next_ply, &next_line);
            let line_str = format_line_san(&next_line);

            if let Some(parent_node) = self.positions.get_mut(&parent_key) {
                let edge = parent_node
                    .moves
                    .entry(uci_str.clone())
                    .or_insert_with(|| RepertoireMoveEdge {
                        uci: uci_str.clone(),
                        san: san_str.clone(),
                        target_fen_key: target_key.clone(),
                        comment: None,
                        min_ply: next_ply,
                        max_subtree_ply: next_ply,
                        sample_line_san: line_str.clone(),
                    });
                if next_ply < edge.min_ply {
                    edge.min_ply = next_ply;
                    edge.sample_line_san = line_str;
                }
            }
            mt.last_move_edge = Some((parent_key, uci_str));
        } else {
            mt.last_move_edge = None;
        }

        mt.pos = next_pos;
        mt.ply = next_ply;
        mt.line_sans = next_line;
        ControlFlow::Continue(())
    }

    fn begin_variation(
        &mut self,
        mt: &mut Self::Movetext,
    ) -> ControlFlow<Self::Output, Skip> {
        mt.variation_stack.push(RepertoireBranchState {
            pos: mt.pos.clone(),
            ply: mt.ply,
            line_sans: mt.line_sans.clone(),
            prev_state: mt.prev_state.clone(),
            last_move_edge: mt.last_move_edge.clone(),
            corrupted: mt.corrupted,
        });

        if let Some((ref branch_pos, branch_ply, ref branch_line)) = mt.prev_state {
            mt.pos = branch_pos.clone();
            mt.ply = branch_ply;
            mt.line_sans = branch_line.clone();
            mt.corrupted = false;
        } else {
            mt.corrupted = true;
        }
        mt.last_move_edge = None;
        mt.pending_comment.clear();

        ControlFlow::Continue(Skip(false))
    }

    fn end_variation(&mut self, mt: &mut Self::Movetext) -> ControlFlow<Self::Output> {
        if let Some(saved) = mt.variation_stack.pop() {
            mt.pos = saved.pos;
            mt.ply = saved.ply;
            mt.line_sans = saved.line_sans;
            mt.prev_state = saved.prev_state;
            mt.last_move_edge = saved.last_move_edge;
            mt.corrupted = saved.corrupted;
        }
        mt.pending_comment.clear();
        ControlFlow::Continue(())
    }

    fn partial_comment(
        &mut self,
        mt: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        mt.pending_comment
            .push_str(&String::from_utf8_lossy(comment.as_bytes()));
        ControlFlow::Continue(())
    }

    fn comment(
        &mut self,
        mt: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        let mut text = std::mem::take(&mut mt.pending_comment);
        text.push_str(&String::from_utf8_lossy(comment.as_bytes()));
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            if let Some((ref parent_key, ref uci)) = mt.last_move_edge {
                if let Some(node) = self.positions.get_mut(parent_key) {
                    if let Some(edge) = node.moves.get_mut(uci) {
                        if edge.comment.is_none() {
                            edge.comment = Some(trimmed.to_string());
                        }
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn end_game(&mut self, _movetext: Self::Movetext) -> Self::Output {}
}

fn compute_max_subtree_ply(
    key: &str,
    positions: &HashMap<String, RepertoireNode>,
    memo: &mut HashMap<String, u32>,
    visiting: &mut HashSet<String>,
) -> u32 {
    if let Some(&cached) = memo.get(key) {
        return cached;
    }
    let Some(node) = positions.get(key) else {
        return 0;
    };
    if !visiting.insert(key.to_string()) {
        return node.min_ply;
    }
    let mut best = node.min_ply;
    for edge in node.moves.values() {
        let child_max = compute_max_subtree_ply(&edge.target_fen_key, positions, memo, visiting);
        best = best.max(child_max.max(edge.min_ply));
    }
    visiting.remove(key);
    memo.insert(key.to_string(), best);
    best
}

/// Parses a repertoire PGN (including all arbitrarily nested `(...)` variations) into a
/// transposition-aware `RepertoireTree` indexed by normalized 4-field `fen_key`.
pub fn parse_repertoire_pgn(
    pgn_content: &str,
    player_color: Color,
    max_ply: u32,
) -> Result<RepertoireTree, Error> {
    let clamped_max_ply = max_ply.clamp(MIN_MAX_PLY, MAX_ALLOWED_PLY);
    let mut visitor = RepertoirePgnVisitor::new(clamped_max_ply);
    let mut reader = Reader::new(pgn_content.as_bytes());
    while reader.read_game(&mut visitor)?.is_some() {}

    let root_fen_key = visitor
        .root_fen_key
        .unwrap_or_else(|| normalize_fen_key(STANDARD_START_FEN));

    if visitor.positions.is_empty() {
        visitor.positions.insert(
            root_fen_key.clone(),
            RepertoireNode {
                fen: STANDARD_START_FEN.to_string(),
                fen_key: root_fen_key.clone(),
                turn: Color::White,
                min_ply: 0,
                sample_line_san: String::new(),
                moves: BTreeMap::new(),
            },
        );
    }

    let mut memo = HashMap::new();
    let mut visiting = HashSet::new();
    let all_keys: Vec<String> = visitor.positions.keys().cloned().collect();
    for key in &all_keys {
        let _ = compute_max_subtree_ply(key, &visitor.positions, &mut memo, &mut visiting);
    }

    for node in visitor.positions.values_mut() {
        for edge in node.moves.values_mut() {
            if let Some(&sub_max) = memo.get(&edge.target_fen_key) {
                edge.max_subtree_ply = sub_max.max(edge.min_ply);
            }
        }
    }

    let total_positions = visitor.positions.len() as u32;
    let player_decision_nodes = visitor
        .positions
        .values()
        .filter(|n| n.turn == player_color && !n.moves.is_empty())
        .count() as u32;
    let max_depth_ply = visitor
        .positions
        .values()
        .map(|n| n.min_ply)
        .max()
        .unwrap_or(0);
    let leaf_count = visitor
        .positions
        .values()
        .filter(|n| n.moves.is_empty())
        .count() as u32;

    Ok(RepertoireTree {
        player_color,
        root_fen_key,
        positions: visitor.positions,
        total_positions,
        player_decision_nodes,
        max_depth_ply,
        leaf_count,
    })
}

// ---------------------------------------------------------------------------
// Step 2B: Player Real Games Opening Tree (`build_player_opening_stats`)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct MoveResultStat {
    pub uci: String,
    pub san: String,
    pub target_fen_key: String,
    pub target_fen: String,
    pub count: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub win_rate_pct: f64,
    pub score_pct: f64,
    pub sample_line_san: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PlayerOpeningNode {
    pub fen: String,
    pub fen_key: String,
    pub turn: Color,
    pub min_ply: u32,
    pub games_reached: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub opening_errors_count: u32,
    pub opening_loss_sum: f64,
    pub accuracy_sum: f64,
    pub accuracy_count: u32,
    pub sample_line_san: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub moves_played: HashMap<String, MoveResultStat>,
}

impl PlayerOpeningNode {
    pub fn score_pct(&self) -> f64 {
        if self.games_reached == 0 {
            return 0.0;
        }
        ((self.wins as f64 + 0.5 * self.draws as f64) / self.games_reached as f64) * 100.0
    }
}

#[derive(Debug, Clone, Default)]
pub struct PlayerOpeningStats {
    pub games_scanned: u32,
    pub total_wins: u32,
    pub total_draws: u32,
    pub total_losses: u32,
    pub positions: HashMap<String, PlayerOpeningNode>,
    /// Per scanned game: sequence of `(fen_key_before, uci)` for the first `<= 10` plies.
    pub game_opening_paths: Vec<Vec<(String, String)>>,
}

impl PlayerOpeningStats {
    pub fn overall_score_pct(&self) -> f64 {
        let total = self.total_wins + self.total_draws + self.total_losses;
        if total == 0 {
            return 50.0;
        }
        ((self.total_wins as f64 + 0.5 * self.total_draws as f64) / total as f64) * 100.0
    }
}

struct CoachGameMeta {
    accuracy: Option<f64>,
    opening_eco: Option<String>,
    opening_name: Option<String>,
}

fn load_coach_opening_overlays(
    coach_conn: Option<&Connection>,
    source_db_key: &str,
    player_name: &str,
    player_color: Color,
) -> (HashMap<i32, CoachGameMeta>, HashMap<String, (u32, f64)>) {
    let mut game_meta: HashMap<i32, CoachGameMeta> = HashMap::new();
    let mut fen_errors: HashMap<String, (u32, f64)> = HashMap::new();

    let Some(conn) = coach_conn else {
        return (game_meta, fen_errors);
    };
    let color = color_str(player_color);

    if let Ok(mut stmt) = conn.prepare(
        "SELECT source_game_id, accuracy, opening_eco, opening_name
         FROM analyzed_games
         WHERE source_db = ?
           AND lower(player_name) = lower(?)
           AND lower(player_color) = lower(?)",
    ) {
        if let Ok(mut rows) = stmt.query(params![source_db_key, player_name, color]) {
            while let Ok(Some(row)) = rows.next() {
                if let Ok(gid) = row.get::<_, i32>(0) {
                    game_meta.insert(
                        gid,
                        CoachGameMeta {
                            accuracy: row.get(1).ok().flatten(),
                            opening_eco: row.get(2).ok().flatten(),
                            opening_name: row.get(3).ok().flatten(),
                        },
                    );
                }
            }
        }
    }

    if let Ok(mut stmt) = conn.prepare(
        "SELECT cm.fen_before, cm.win_chance_loss
         FROM critical_moments cm
         LEFT JOIN analyzed_games ag
           ON ag.source_db = cm.source_db
          AND ag.source_game_id = cm.source_game_id
          AND lower(ag.player_name) = lower(cm.player_name)
         WHERE cm.source_db = ?
           AND lower(cm.player_name) = lower(?)
           AND lower(COALESCE(ag.player_color, ?)) = lower(?)
           AND cm.phase = 'opening'",
    ) {
        if let Ok(mut rows) = stmt.query(params![source_db_key, player_name, color, color]) {
            while let Ok(Some(row)) = rows.next() {
                if let (Ok(fen), Ok(loss)) = (row.get::<_, String>(0), row.get::<_, f64>(1)) {
                    let key = normalize_fen_key(&fen);
                    let entry = fen_errors.entry(key).or_insert((0, 0.0));
                    entry.0 += 1;
                    entry.1 += loss;
                }
            }
        }
    }

    (game_meta, fen_errors)
}

/// Builds aggregated opening-phase statistics from the player's real games in `source_db_conn`,
/// optionally enriched with opening accuracy & error data from `coach_conn`.
pub fn build_player_opening_stats(
    source_db_conn: &Connection,
    coach_conn: Option<&Connection>,
    source_db_key: &str,
    player_name: &str,
    player_color: Color,
    max_ply: u32,
) -> Result<PlayerOpeningStats, Error> {
    let clamped_max_ply = max_ply.clamp(MIN_MAX_PLY, MAX_ALLOWED_PLY) as usize;
    let (coach_game_meta, coach_fen_errors) =
        load_coach_opening_overlays(coach_conn, source_db_key, player_name, player_color);

    let where_col = match player_color {
        Color::White => "lower(white) = lower(?)",
        Color::Black => "lower(black) = lower(?)",
    };
    let sql = format!(
        "SELECT id, result, fen, movedata, annotations
         FROM games
         WHERE {where_col}
         ORDER BY utc_timestamp DESC NULLS LAST, id DESC"
    );

    let mut stmt = source_db_conn.prepare(&sql)?;
    let mut rows = stmt.query(params![player_name])?;
    let mut stats = PlayerOpeningStats::default();

    while let Some(row) = rows.next()? {
        let game_id: i32 = row.get(0)?;
        let result_str: String = row.get::<_, Option<String>>(1)?.unwrap_or_default();
        let initial_fen: Option<String> = row.get(2)?;
        let movedata: Vec<u8> = row.get::<_, Option<Vec<u8>>>(3)?.unwrap_or_default();
        let annotations_blob: Option<Vec<u8>> = row.get(4)?;

        let moves = match extract_mainline_moves(
            &movedata,
            annotations_blob.as_deref(),
            initial_fen.as_deref(),
        ) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if moves.is_empty() {
            continue;
        }

        let (win, draw, loss) = match (result_str.trim(), player_color) {
            ("1-0", Color::White) | ("0-1", Color::Black) => (1u32, 0u32, 0u32),
            ("0-1", Color::White) | ("1-0", Color::Black) => (0u32, 0u32, 1u32),
            ("1/2-1/2", _) => (0u32, 1u32, 0u32),
            _ => (0u32, 0u32, 0u32),
        };

        stats.games_scanned += 1;
        stats.total_wins += win;
        stats.total_draws += draw;
        stats.total_losses += loss;

        let overlay = coach_game_meta.get(&game_id);
        let mut game_eco = overlay.and_then(|m| m.opening_eco.clone());
        let mut game_opening = overlay.and_then(|m| m.opening_name.clone());
        let game_acc = overlay.and_then(|m| m.accuracy);

        let prefix_len = moves.len().min(clamped_max_ply);
        let mut fens_prefix = Vec::with_capacity(prefix_len + 1);
        for mv in moves.iter().take(prefix_len) {
            fens_prefix.push(mv.fen_before.clone());
        }
        if let Some(last_mv) = moves.get(prefix_len.saturating_sub(1)) {
            if let Some((after_fen, _, _)) = apply_uci_on_fen(&last_mv.fen_before, &last_mv.uci) {
                fens_prefix.push(after_fen);
            }
        }
        if game_opening.is_none() {
            if let Some((eco, name)) = get_opening_info_from_fens(&fens_prefix) {
                game_eco = eco;
                game_opening = Some(name);
            }
        }

        let mut running_sans: Vec<String> = Vec::with_capacity(prefix_len);
        let mut game_path: Vec<(String, String)> = Vec::with_capacity(COVERAGE_CHECK_MAX_PLY);
        let mut visited_in_game: HashSet<String> = HashSet::new();

        for (idx, hm) in moves.iter().take(prefix_len).enumerate() {
            let ply = idx as u32;
            let fen_before = hm.fen_before.clone();
            let fen_key = normalize_fen_key(&fen_before);
            let turn = if idx % 2 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let line_before = format_line_san(&running_sans);

            if idx < COVERAGE_CHECK_MAX_PLY {
                game_path.push((fen_key.clone(), hm.uci.clone()));
            }

            let target_fen = moves
                .get(idx + 1)
                .map(|next| next.fen_before.clone())
                .or_else(|| apply_uci_on_fen(&fen_before, &hm.uci).map(|(f, _, _)| f))
                .unwrap_or_default();
            let target_fen_key = normalize_fen_key(&target_fen);

            running_sans.push(hm.san.clone());
            let line_after = format_line_san(&running_sans);

            let first_visit = visited_in_game.insert(fen_key.clone());
            let node = stats
                .positions
                .entry(fen_key.clone())
                .or_insert_with(|| PlayerOpeningNode {
                    fen: fen_before.clone(),
                    fen_key: fen_key.clone(),
                    turn,
                    min_ply: ply,
                    games_reached: 0,
                    wins: 0,
                    draws: 0,
                    losses: 0,
                    opening_errors_count: 0,
                    opening_loss_sum: 0.0,
                    accuracy_sum: 0.0,
                    accuracy_count: 0,
                    sample_line_san: line_before.clone(),
                    opening_eco: game_eco.clone(),
                    opening_name: game_opening.clone(),
                    moves_played: HashMap::new(),
                });

            if first_visit {
                node.games_reached += 1;
                node.wins += win;
                node.draws += draw;
                node.losses += loss;
                if let Some(acc) = game_acc {
                    node.accuracy_sum += acc;
                    node.accuracy_count += 1;
                }
            }
            if ply < node.min_ply {
                node.min_ply = ply;
                node.sample_line_san = line_before;
            }
            if node.opening_eco.is_none() {
                node.opening_eco = game_eco.clone();
            }
            if node.opening_name.is_none() {
                node.opening_name = game_opening.clone();
            }

            let mstat = node
                .moves_played
                .entry(hm.uci.clone())
                .or_insert_with(|| MoveResultStat {
                    uci: hm.uci.clone(),
                    san: hm.san.clone(),
                    target_fen_key: target_fen_key.clone(),
                    target_fen: target_fen.clone(),
                    sample_line_san: line_after.clone(),
                    opening_eco: game_eco.clone(),
                    opening_name: game_opening.clone(),
                    ..MoveResultStat::default()
                });
            mstat.count += 1;
            mstat.wins += win;
            mstat.draws += draw;
            mstat.losses += loss;
            mstat.win_rate_pct = (mstat.wins as f64 / mstat.count as f64) * 100.0;
            mstat.score_pct =
                ((mstat.wins as f64 + 0.5 * mstat.draws as f64) / mstat.count as f64) * 100.0;
            if mstat.opening_eco.is_none() {
                mstat.opening_eco = game_eco.clone();
            }
            if mstat.opening_name.is_none() {
                mstat.opening_name = game_opening.clone();
            }
        }

        // Also record the final reached position after `prefix_len` moves for result tracking.
        if let Some(last_fen) = fens_prefix.last() {
            let final_key = normalize_fen_key(last_fen);
            let final_ply = prefix_len as u32;
            let final_turn = if prefix_len % 2 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let final_line = format_line_san(&running_sans);
            if visited_in_game.insert(final_key.clone()) {
                let node = stats
                    .positions
                    .entry(final_key.clone())
                    .or_insert_with(|| PlayerOpeningNode {
                        fen: last_fen.clone(),
                        fen_key: final_key,
                        turn: final_turn,
                        min_ply: final_ply,
                        games_reached: 0,
                        wins: 0,
                        draws: 0,
                        losses: 0,
                        opening_errors_count: 0,
                        opening_loss_sum: 0.0,
                        accuracy_sum: 0.0,
                        accuracy_count: 0,
                        sample_line_san: final_line,
                        opening_eco: game_eco.clone(),
                        opening_name: game_opening.clone(),
                        moves_played: HashMap::new(),
                    });
                node.games_reached += 1;
                node.wins += win;
                node.draws += draw;
                node.losses += loss;
                if let Some(acc) = game_acc {
                    node.accuracy_sum += acc;
                    node.accuracy_count += 1;
                }
            }
        }

        stats.game_opening_paths.push(game_path);
    }

    // Attach coach.duckdb opening errors to matching positions.
    for (fen_key, (err_count, loss_sum)) in coach_fen_errors {
        if let Some(node) = stats.positions.get_mut(&fen_key) {
            node.opening_errors_count = err_count;
            node.opening_loss_sum = loss_sum;
        }
    }

    Ok(stats)
}

// ---------------------------------------------------------------------------
// Step 2C: Decoupled Lichess Opening Explorer Client + Cache Wrapper
// ---------------------------------------------------------------------------

pub trait OpeningExplorerClient: Send + Sync {
    fn fetch_position<'a>(
        &'a self,
        fen: &'a str,
        ratings: &'a [u32],
        speeds: &'a [String],
    ) -> Pin<Box<dyn Future<Output = Result<ExplorerPositionStats, String>> + Send + 'a>>;
}

#[derive(Debug, Default, Clone)]
pub struct HttpLichessExplorerClient;

#[derive(Deserialize)]
struct RawLichessOpening {
    eco: Option<String>,
    name: Option<String>,
}

#[derive(Deserialize)]
struct RawLichessMove {
    uci: String,
    san: String,
    #[serde(default)]
    white: u64,
    #[serde(default)]
    draws: u64,
    #[serde(default)]
    black: u64,
}

#[derive(Deserialize)]
struct RawLichessExplorerResponse {
    #[serde(default)]
    white: u64,
    #[serde(default)]
    draws: u64,
    #[serde(default)]
    black: u64,
    opening: Option<RawLichessOpening>,
    #[serde(default)]
    moves: Vec<RawLichessMove>,
}

impl HttpLichessExplorerClient {
    pub fn build_url(fen: &str, ratings: &[u32], speeds: &[String]) -> String {
        let encoded_fen = percent_encode_query(fen.trim());
        let ratings_csv = ratings
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let speeds_csv = speeds
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "https://explorer.lichess.ovh/lichess?variant=standard&fen={encoded_fen}&ratings={ratings_csv}&speeds={speeds_csv}&moves=12"
        )
    }

    fn parse_response(
        fen: &str,
        raw: RawLichessExplorerResponse,
    ) -> ExplorerPositionStats {
        let total = raw.white.saturating_add(raw.draws).saturating_add(raw.black);
        let moves = raw
            .moves
            .into_iter()
            .filter_map(|m| {
                let mv_total = m.white.saturating_add(m.draws).saturating_add(m.black);
                if mv_total == 0 {
                    return None;
                }
                let play_rate_pct = if total > 0 {
                    (mv_total as f64 / total as f64) * 100.0
                } else {
                    0.0
                };
                Some(ExplorerMoveOption {
                    uci: m.uci,
                    san: m.san,
                    total_games: u64_to_u32_sat(mv_total),
                    play_rate_pct,
                    white_win_pct: (m.white as f64 / mv_total as f64) * 100.0,
                    draw_pct: (m.draws as f64 / mv_total as f64) * 100.0,
                    black_win_pct: (m.black as f64 / mv_total as f64) * 100.0,
                })
            })
            .collect();

        ExplorerPositionStats {
            fen: fen.to_string(),
            total_games: u64_to_u32_sat(total),
            opening_eco: raw.opening.as_ref().and_then(|o| o.eco.clone()),
            opening_name: raw.opening.as_ref().and_then(|o| o.name.clone()),
            moves,
        }
    }
}

impl OpeningExplorerClient for HttpLichessExplorerClient {
    fn fetch_position<'a>(
        &'a self,
        fen: &'a str,
        ratings: &'a [u32],
        speeds: &'a [String],
    ) -> Pin<Box<dyn Future<Output = Result<ExplorerPositionStats, String>> + Send + 'a>> {
        let url = Self::build_url(fen, ratings, speeds);
        let fen_owned = fen.to_string();

        Box::pin(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .user_agent("en-croissant-coach/0.16.2")
                .build()
                .map_err(|err| format!("failed to build HTTP client: {err}"))?;

            let resp = client
                .get(&url)
                .send()
                .await
                .map_err(|err| format!("Lichess Explorer request failed: {err}"))?;

            let status = resp.status();
            if !status.is_success() {
                return Err(format!("Lichess Explorer HTTP {}", status.as_u16()));
            }

            let raw: RawLichessExplorerResponse = resp
                .json()
                .await
                .map_err(|err| format!("invalid Lichess Explorer JSON: {err}"))?;

            Ok(Self::parse_response(&fen_owned, raw))
        })
    }
}

struct CachedExplorerSession<'a, C: OpeningExplorerClient> {
    coach_state: &'a CoachState,
    coach_db_path: &'a Path,
    client: &'a C,
    ratings: Vec<u32>,
    speeds: Vec<String>,
    enabled: bool,
    max_requests: u32,
    polite_delay_ms: u64,
    requests_used: u32,
    cache_hits: u32,
    offline_fallback: bool,
    mem_cache: HashMap<String, ExplorerPositionStats>,
}

impl<'a, C: OpeningExplorerClient> CachedExplorerSession<'a, C> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        coach_state: &'a CoachState,
        coach_db_path: &'a Path,
        client: &'a C,
        ratings: Vec<u32>,
        speeds: Vec<String>,
        enabled: bool,
        max_requests: u32,
        polite_delay_ms: u64,
    ) -> Self {
        Self {
            coach_state,
            coach_db_path,
            client,
            ratings,
            speeds,
            enabled,
            max_requests,
            polite_delay_ms,
            requests_used: 0,
            cache_hits: 0,
            offline_fallback: false,
            mem_cache: HashMap::new(),
        }
    }

    async fn get(&mut self, fen: &str) -> Option<ExplorerPositionStats> {
        if !self.enabled {
            return None;
        }
        let cache_key = explorer_cache_key(fen, &self.ratings, &self.speeds);
        if let Some(in_mem) = self.mem_cache.get(&cache_key) {
            return Some(in_mem.clone());
        }

        // 1. Check DuckDB explorer_cache synchronously inside spawn_blocking.
        let state_read = self.coach_state.clone();
        let db_read = self.coach_db_path.to_path_buf();
        let key_read = cache_key.clone();
        let cached_json = tokio::task::spawn_blocking(move || {
            state_read.with_store(&db_read, |store| {
                store.get_explorer_cache(&key_read, EXPLORER_CACHE_TTL_DAYS)
            })
        })
        .await
        .ok()
        .and_then(Result::ok)
        .flatten();

        if let Some(raw_json) = cached_json {
            if let Ok(parsed) = serde_json::from_str::<ExplorerPositionStats>(&raw_json) {
                self.cache_hits += 1;
                self.mem_cache.insert(cache_key, parsed.clone());
                return Some(parsed);
            }
        }

        if self.offline_fallback || self.requests_used >= self.max_requests {
            return None;
        }

        if self.requests_used > 0 && self.polite_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.polite_delay_ms)).await;
        }

        self.requests_used += 1;
        match self
            .client
            .fetch_position(fen, &self.ratings, &self.speeds)
            .await
        {
            Ok(stats) => {
                if let Ok(serialized) = serde_json::to_string(&stats) {
                    let state_write = self.coach_state.clone();
                    let db_write = self.coach_db_path.to_path_buf();
                    let key_write = cache_key.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        state_write.with_store(&db_write, |store| {
                            store.save_explorer_cache(&key_write, &serialized)
                        })
                    })
                    .await;
                }
                self.mem_cache.insert(cache_key, stats.clone());
                Some(stats)
            }
            Err(_) => {
                self.offline_fallback = true;
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step 3: Real-Life Gap Detection & Intelligent Pruning (`audit_repertoire`)
// ---------------------------------------------------------------------------

fn score_explorer_move_for_color(mv: &ExplorerMoveOption, player_color: Color) -> f64 {
    let win_score = match player_color {
        Color::White => mv.white_win_pct + 0.5 * mv.draw_pct,
        Color::Black => mv.black_win_pct + 0.5 * mv.draw_pct,
    };
    win_score + mv.play_rate_pct * 0.25
}

fn select_recommended_moves(
    explorer: Option<&ExplorerPositionStats>,
    player_color: Color,
    max_moves: usize,
) -> Vec<ExplorerMoveOption> {
    let Some(stats) = explorer else {
        return Vec::new();
    };
    let mut candidates: Vec<ExplorerMoveOption> = stats
        .moves
        .iter()
        .filter(|m| m.play_rate_pct >= 2.0 || m.total_games >= 10)
        .cloned()
        .collect();
    if candidates.is_empty() {
        candidates = stats.moves.clone();
    }
    candidates.sort_by(|a, b| {
        score_explorer_move_for_color(b, player_color)
            .total_cmp(&score_explorer_move_for_color(a, player_color))
            .then_with(|| b.total_games.cmp(&a.total_games))
    });
    candidates.truncate(max_moves);
    candidates
}

fn compute_covered_games_pct(
    repertoire: Option<&RepertoireTree>,
    player_stats: &PlayerOpeningStats,
) -> f64 {
    let Some(rep) = repertoire else {
        return 0.0;
    };
    if player_stats.game_opening_paths.is_empty() {
        return 0.0;
    }

    let mut covered = 0u32;
    for path in &player_stats.game_opening_paths {
        if path.is_empty() {
            continue;
        }
        let mut stayed_in_book = true;
        for (fen_key, uci) in path {
            let Some(node) = rep.positions.get(fen_key) else {
                stayed_in_book = false;
                break;
            };
            if !node.moves.contains_key(uci) {
                stayed_in_book = false;
                break;
            }
        }
        if stayed_in_book {
            covered += 1;
        }
    }

    (covered as f64 / player_stats.game_opening_paths.len() as f64) * 100.0
}

fn append_san_to_line(base_line: &str, ply_index: u32, san: &str) -> String {
    let move_num = ply_index / 2 + 1;
    let formatted = if ply_index % 2 == 0 {
        format!("{move_num}. {san}")
    } else if base_line.is_empty() {
        format!("{move_num}... {san}")
    } else {
        san.to_string()
    };
    if base_line.is_empty() {
        formatted
    } else {
        format!("{base_line} {formatted}")
    }
}

/// Core repertoire auditor decoupled from HTTP & Tauri AppHandle so tests can inject a
/// deterministic `OpeningExplorerClient` and temporary DuckDB databases.
pub async fn audit_repertoire_with_client<C: OpeningExplorerClient>(
    request: &RepertoireAuditRequest,
    coach_state: &CoachState,
    coach_db_path: &Path,
    player_stats: PlayerOpeningStats,
    repertoire: Option<(String, RepertoireTree)>,
    explorer_client: &C,
    polite_delay_ms: u64,
) -> Result<RepertoireAuditReport, Error> {
    let player_color = parse_player_color(&request.player_color)?;
    let max_ply = request
        .max_ply
        .unwrap_or(DEFAULT_MAX_PLY)
        .clamp(MIN_MAX_PLY, MAX_ALLOWED_PLY);
    let min_personal_games = request
        .min_personal_games
        .unwrap_or(DEFAULT_MIN_PERSONAL_GAMES)
        .max(1);
    let min_reach_pct = request
        .min_reach_pct
        .unwrap_or(DEFAULT_MIN_REACH_PCT)
        .clamp(0.05, 50.0);
    let max_recommended_ply = request
        .max_recommended_ply
        .unwrap_or(DEFAULT_MAX_RECOMMENDED_PLY)
        .clamp(6, MAX_ALLOWED_PLY);
    let max_explorer_requests = request
        .max_explorer_requests
        .unwrap_or(DEFAULT_MAX_EXPLORER_REQUESTS)
        .min(MAX_EXPLORER_REQUESTS_CAP);
    let use_explorer = request.use_explorer.unwrap_or(true);

    let ratings = if request.ratings.is_empty() {
        vec![1200, 1400, 1600, 1800]
    } else {
        request.ratings.clone()
    };
    let speeds = if request.speeds.is_empty() {
        vec!["blitz".to_string(), "rapid".to_string()]
    } else {
        request.speeds.clone()
    };

    let mut explorer = CachedExplorerSession::new(
        coach_state,
        coach_db_path,
        explorer_client,
        ratings,
        speeds,
        use_explorer,
        max_explorer_requests,
        polite_delay_ms,
    );

    let rep_name = repertoire.as_ref().map(|(n, _)| n.clone());
    let rep_tree = repertoire.as_ref().map(|(_, t)| t);

    // 1. Propagate cumulative reach probabilities through the repertoire tree from root.
    let mut reach_probs: HashMap<String, f64> = HashMap::new();
    let mut explorer_by_fen_key: HashMap<String, ExplorerPositionStats> = HashMap::new();

    if let Some(tree) = rep_tree {
        reach_probs.insert(tree.root_fen_key.clone(), 1.0);
        let mut nodes_by_ply: Vec<&RepertoireNode> = tree.positions.values().collect();
        nodes_by_ply.sort_by(|a, b| a.min_ply.cmp(&b.min_ply).then_with(|| a.fen_key.cmp(&b.fen_key)));

        for node in nodes_by_ply {
            let parent_prob = *reach_probs.get(&node.fen_key).unwrap_or(&0.0);
            if parent_prob <= 0.0 || node.min_ply >= max_ply {
                continue;
            }

            if node.turn == player_color {
                // Player chooses among prepared moves (split equally if multiple alternatives).
                let n_moves = node.moves.len();
                if n_moves > 0 {
                    let share = parent_prob / n_moves as f64;
                    for edge in node.moves.values() {
                        let entry = reach_probs.entry(edge.target_fen_key.clone()).or_insert(0.0);
                        *entry = (*entry + share).min(1.0);
                    }
                }
            } else {
                // Opponent's turn: estimate reply distribution from Explorer (or personal games).
                let p_games = player_stats
                    .positions
                    .get(&node.fen_key)
                    .map(|p| p.games_reached)
                    .unwrap_or(0);
                let should_query = parent_prob * 100.0 >= (min_reach_pct * 0.5) || p_games >= 1;
                let exp_opt = if should_query {
                    if let Some(stats) = explorer.get(&node.fen).await {
                        explorer_by_fen_key.insert(node.fen_key.clone(), stats.clone());
                        Some(stats)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(exp) = exp_opt {
                    let exp_rates: HashMap<&str, f64> = exp
                        .moves
                        .iter()
                        .map(|m| (m.uci.as_str(), m.play_rate_pct / 100.0))
                        .collect();
                    for edge in node.moves.values() {
                        let rate = exp_rates.get(edge.uci.as_str()).copied().unwrap_or(0.001);
                        let child_prob = parent_prob * rate;
                        let entry = reach_probs.entry(edge.target_fen_key.clone()).or_insert(0.0);
                        *entry = (*entry + child_prob).min(1.0);
                    }
                } else if let Some(p_node) = player_stats.positions.get(&node.fen_key) {
                    let denom = p_node.games_reached.max(1) as f64;
                    for edge in node.moves.values() {
                        let c = p_node
                            .moves_played
                            .get(&edge.uci)
                            .map(|m| m.count)
                            .unwrap_or(0);
                        let rate = (c as f64 / denom).max(0.001);
                        let child_prob = parent_prob * rate;
                        let entry = reach_probs.entry(edge.target_fen_key.clone()).or_insert(0.0);
                        *entry = (*entry + child_prob).min(1.0);
                    }
                } else {
                    // No Explorer and no personal games at this deep node -> low default decay.
                    let n_moves = node.moves.len().max(1) as f64;
                    let child_prob = parent_prob * (0.05 / n_moves);
                    for edge in node.moves.values() {
                        let entry = reach_probs.entry(edge.target_fen_key.clone()).or_insert(0.0);
                        *entry = (*entry + child_prob).min(1.0);
                    }
                }
            }
        }
    }

    // 2. Detect real gaps (`uncovered_opponent_move` + `underperforming_line`).
    let mut gaps: Vec<RepertoireGap> = Vec::new();
    let mut seen_gap_keys: HashSet<(String, String, String)> = HashSet::new();

    // 2a. Uncovered opponent moves in the repertoire tree.
    if let Some(tree) = rep_tree {
        let mut opp_nodes: Vec<&RepertoireNode> = tree
            .positions
            .values()
            .filter(|n| n.turn != player_color && n.min_ply < max_ply)
            .collect();
        opp_nodes.sort_by(|a, b| a.min_ply.cmp(&b.min_ply).then_with(|| a.fen_key.cmp(&b.fen_key)));

        for opp_node in opp_nodes {
            let parent_prob = *reach_probs.get(&opp_node.fen_key).unwrap_or(&0.0);
            let personal_node = player_stats.positions.get(&opp_node.fen_key);
            let exp_stats = explorer_by_fen_key.get(&opp_node.fen_key);

            // Candidate opponent replies: union of personal replies + Explorer replies.
            #[derive(Default)]
            struct OppReplyCandidate {
                uci: String,
                san: String,
                personal_games: u32,
                personal_score_pct: f64,
                explorer_play_rate_pct: Option<f64>,
                estimated_reach_pct: Option<f64>,
                opening_eco: Option<String>,
                opening_name: Option<String>,
            }

            let mut candidates: BTreeMap<String, OppReplyCandidate> = BTreeMap::new();

            if let Some(p_node) = personal_node {
                for m in p_node.moves_played.values() {
                    let entry = candidates
                        .entry(m.uci.clone())
                        .or_insert_with(|| OppReplyCandidate {
                            uci: m.uci.clone(),
                            san: m.san.clone(),
                            ..OppReplyCandidate::default()
                        });
                    entry.personal_games = m.count;
                    entry.personal_score_pct = m.score_pct;
                    entry.opening_eco = m.opening_eco.clone().or_else(|| p_node.opening_eco.clone());
                    entry.opening_name = m
                        .opening_name
                        .clone()
                        .or_else(|| p_node.opening_name.clone());
                }
            }

            if let Some(exp) = exp_stats {
                for m in &exp.moves {
                    let reach_pct = parent_prob * m.play_rate_pct;
                    let entry = candidates
                        .entry(m.uci.clone())
                        .or_insert_with(|| OppReplyCandidate {
                            uci: m.uci.clone(),
                            san: m.san.clone(),
                            ..OppReplyCandidate::default()
                        });
                    entry.explorer_play_rate_pct = Some(m.play_rate_pct);
                    entry.estimated_reach_pct = Some(reach_pct);
                    if entry.opening_eco.is_none() {
                        entry.opening_eco = exp.opening_eco.clone();
                    }
                    if entry.opening_name.is_none() {
                        entry.opening_name = exp.opening_name.clone();
                    }
                }
            }

            for cand in candidates.into_values() {
                let frequent_personally = cand.personal_games >= min_personal_games;
                let frequent_in_explorer = cand
                    .estimated_reach_pct
                    .is_some_and(|r| r >= min_reach_pct)
                    && cand.explorer_play_rate_pct.is_some_and(|p| p >= 5.0);
                if !frequent_personally && !frequent_in_explorer {
                    continue;
                }

                // Check whether repertoire has a prepared player reply AFTER this opponent move.
                let has_prepared_reply = match opp_node.moves.get(&cand.uci) {
                    None => false,
                    Some(edge) => !tree.prepared_player_moves(&edge.target_fen_key).is_empty(),
                };
                if has_prepared_reply {
                    continue;
                }

                let Some((target_fen, target_key, san)) =
                    apply_uci_on_fen(&opp_node.fen, &cand.uci)
                else {
                    continue;
                };
                let trigger_san = if cand.san.is_empty() { san } else { cand.san };

                let gap_key = (
                    "uncovered_opponent_move".to_string(),
                    target_key.clone(),
                    cand.uci.clone(),
                );
                if !seen_gap_keys.insert(gap_key) {
                    continue;
                }

                let target_explorer = explorer.get(&target_fen).await;
                let recommended_moves =
                    select_recommended_moves(target_explorer.as_ref(), player_color, 3);
                let target_personal = player_stats.positions.get(&target_key);
                let opening_errors_count = target_personal
                    .map(|p| p.opening_errors_count)
                    .unwrap_or(0);
                let player_score_pct = target_personal
                    .map(PlayerOpeningNode::score_pct)
                    .unwrap_or(cand.personal_score_pct);

                let opening_eco = cand
                    .opening_eco
                    .or_else(|| target_explorer.as_ref().and_then(|e| e.opening_eco.clone()))
                    .or_else(|| target_personal.and_then(|p| p.opening_eco.clone()));
                let opening_name = cand
                    .opening_name
                    .or_else(|| target_explorer.as_ref().and_then(|e| e.opening_name.clone()))
                    .or_else(|| target_personal.and_then(|p| p.opening_name.clone()));

                let line_san =
                    append_san_to_line(&opp_node.sample_line_san, opp_node.min_ply, &trigger_san);

                let priority_score = cand.personal_games as f64 * 12.0
                    + cand.estimated_reach_pct.unwrap_or(0.0) * 5.0
                    + cand.explorer_play_rate_pct.unwrap_or(0.0) * 0.4
                    + opening_errors_count as f64 * 6.0;

                gaps.push(RepertoireGap {
                    id: format!("uncovered:{target_key}:{}", cand.uci),
                    gap_kind: "uncovered_opponent_move".to_string(),
                    fen: target_fen,
                    line_san,
                    opening_eco,
                    opening_name,
                    trigger_move_uci: cand.uci,
                    trigger_move_san: trigger_san,
                    player_games: cand.personal_games,
                    player_score_pct,
                    explorer_play_rate_pct: cand.explorer_play_rate_pct,
                    estimated_reach_pct: cand.estimated_reach_pct,
                    opening_errors_count,
                    recommended_moves,
                    priority_score,
                });
            }
        }
    }

    // 2b. Underperforming lines from player's real games (works WITH or WITHOUT repertoire!).
    let overall_score = player_stats.overall_score_pct();
    let mut perf_nodes: Vec<&PlayerOpeningNode> = player_stats
        .positions
        .values()
        .filter(|n| n.games_reached >= min_personal_games && n.min_ply >= 2 && n.min_ply <= max_ply)
        .collect();
    perf_nodes.sort_by(|a, b| {
        b.games_reached
            .cmp(&a.games_reached)
            .then_with(|| a.min_ply.cmp(&b.min_ply))
    });

    for p_node in perf_nodes {
        let score_pct = p_node.score_pct();
        let low_score = score_pct < 45.0;
        let below_baseline = overall_score - score_pct >= 12.0 && score_pct < 52.0;
        let heavy_opening_errors = p_node.opening_errors_count >= 2 && p_node.opening_loss_sum >= 25.0;
        if !low_score && !below_baseline && !heavy_opening_errors {
            continue;
        }

        // Prefer nodes where it's the player's decision turn (so recommended_moves are player's moves),
        // or nodes where we have a clear played move to highlight.
        let top_played = p_node
            .moves_played
            .values()
            .max_by(|a, b| a.count.cmp(&b.count).then_with(|| a.uci.cmp(&b.uci)));

        let (trigger_uci, trigger_san) = match top_played {
            Some(m) => (m.uci.clone(), m.san.clone()),
            None => (String::new(), String::new()),
        };

        let gap_key = (
            "underperforming_line".to_string(),
            p_node.fen_key.clone(),
            trigger_uci.clone(),
        );
        if !seen_gap_keys.insert(gap_key) {
            continue;
        }

        let exp_here = if p_node.turn == player_color {
            explorer.get(&p_node.fen).await
        } else {
            None
        };
        let recommended_moves = select_recommended_moves(exp_here.as_ref(), player_color, 3);
        let explorer_play_rate_pct = exp_here.as_ref().and_then(|e| {
            e.moves
                .iter()
                .find(|m| m.uci == trigger_uci)
                .map(|m| m.play_rate_pct)
        });

        let score_deficit = (50.0 - score_pct).max(5.0);
        let priority_score = p_node.games_reached as f64 * (score_deficit / 4.0)
            + p_node.opening_errors_count as f64 * 8.0
            + p_node.opening_loss_sum * 0.25;

        let line_san = if p_node.sample_line_san.is_empty() && !trigger_san.is_empty() {
            append_san_to_line("", p_node.min_ply, &trigger_san)
        } else {
            p_node.sample_line_san.clone()
        };

        gaps.push(RepertoireGap {
            id: format!("underperforming:{}:{}", p_node.fen_key, trigger_uci),
            gap_kind: "underperforming_line".to_string(),
            fen: p_node.fen.clone(),
            line_san,
            opening_eco: p_node
                .opening_eco
                .clone()
                .or_else(|| exp_here.as_ref().and_then(|e| e.opening_eco.clone())),
            opening_name: p_node
                .opening_name
                .clone()
                .or_else(|| exp_here.as_ref().and_then(|e| e.opening_name.clone())),
            trigger_move_uci: trigger_uci,
            trigger_move_san: trigger_san,
            player_games: p_node.games_reached,
            player_score_pct: score_pct,
            explorer_play_rate_pct,
            estimated_reach_pct: reach_probs.get(&p_node.fen_key).map(|p| p * 100.0),
            opening_errors_count: p_node.opening_errors_count,
            recommended_moves,
            priority_score,
        });
    }

    gaps.sort_by(|a, b| {
        b.priority_score
            .total_cmp(&a.priority_score)
            .then_with(|| a.id.cmp(&b.id))
    });
    gaps.truncate(MAX_GAPS_RETURNED);

    // 3. Intelligent pruning candidates (only when a repertoire PGN is provided).
    let mut pruning_candidates: Vec<RepertoirePruningCandidate> = Vec::new();
    if let Some(tree) = rep_tree {
        // BFS from root: if a node is flagged for pruning, don't recurse into its children
        // so we report the highest-leverage branch root with the full `subtree_nodes_saved`.
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        visited.insert(tree.root_fen_key.clone());
        queue.push_back(tree.root_fen_key.clone());

        while let Some(key) = queue.pop_front() {
            let Some(node) = tree.positions.get(&key) else {
                continue;
            };

            let p_games = player_stats
                .positions
                .get(&key)
                .map(|p| p.games_reached)
                .unwrap_or(0);
            let est_reach_pct = reach_probs.get(&key).map(|p| p * 100.0);

            let is_too_rare = node.min_ply >= 6
                && p_games == 0
                && est_reach_pct.is_some_and(|pct| pct < min_reach_pct);
            let is_too_deep = node.min_ply > max_recommended_ply && p_games == 0;

            if is_too_rare || is_too_deep {
                let reason = if is_too_rare { "too_rare" } else { "too_deep" };
                let subtree_nodes_saved = tree.subtree_node_count(&key).max(1);
                pruning_candidates.push(RepertoirePruningCandidate {
                    fen: node.fen.clone(),
                    line_san: node.sample_line_san.clone(),
                    depth_ply: node.min_ply,
                    reason: reason.to_string(),
                    estimated_reach_pct: est_reach_pct,
                    subtree_nodes_saved,
                    player_games: p_games,
                });
                continue;
            }

            for edge in node.moves.values() {
                if visited.insert(edge.target_fen_key.clone()) {
                    queue.push_back(edge.target_fen_key.clone());
                }
            }
        }

        pruning_candidates.sort_by(|a, b| {
            b.subtree_nodes_saved
                .cmp(&a.subtree_nodes_saved)
                .then_with(|| b.depth_ply.cmp(&a.depth_ply))
                .then_with(|| a.line_san.cmp(&b.line_san))
        });
        pruning_candidates.truncate(MAX_PRUNING_RETURNED);
    }

    let covered_games_pct = compute_covered_games_pct(rep_tree, &player_stats);

    let summary = RepertoireAuditSummary {
        player_color: color_str(player_color).to_string(),
        repertoire_name: rep_name,
        repertoire_nodes: rep_tree.map(|t| t.total_positions).unwrap_or(0),
        player_games_scanned: player_stats.games_scanned,
        covered_games_pct,
        gaps_count: gaps.len() as u32,
        pruning_candidates_count: pruning_candidates.len() as u32,
        explorer_requests_used: explorer.requests_used,
        explorer_cache_hits: explorer.cache_hits,
        explorer_offline_fallback: explorer.offline_fallback,
    };

    Ok(RepertoireAuditReport {
        summary,
        gaps,
        pruning_candidates,
    })
}

/// High-level Tauri entry point for `coach_audit_repertoire`: loads PGN repertoire + source
/// DuckDB stats synchronously (never holding DuckDB locks across `.await`), then runs the
/// audit with `HttpLichessExplorerClient`.
pub async fn run_audit_repertoire(
    request: RepertoireAuditRequest,
    coach_db_path: PathBuf,
    app_state: &AppState,
) -> Result<RepertoireAuditReport, Error> {
    let player_color = parse_player_color(&request.player_color)?;
    let max_ply = request
        .max_ply
        .unwrap_or(DEFAULT_MAX_PLY)
        .clamp(MIN_MAX_PLY, MAX_ALLOWED_PLY);

    // 1. Parse optional PGN repertoire file.
    let repertoire: Option<(String, RepertoireTree)> = if let Some(ref rep_path) =
        request.repertoire_path
    {
        let content = fs::read_to_string(rep_path)?;
        let name = rep_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("repertoire")
            .to_string();
        let tree = parse_repertoire_pgn(&content, player_color, max_ply)?;
        Some((name, tree))
    } else {
        None
    };

    // 2. Load source DuckDB pool & aggregate player opening stats cleanly in spawn_blocking.
    let source_pool = get_duckdb_pool(app_state, &request.source_db)?;
    let source_db_key = request.source_db.to_string_lossy().into_owned();
    let player_name = request.player_name.clone();
    let coach_state = app_state.coach.clone();
    let coach_db_for_stats = coach_db_path.clone();

    let player_stats = tokio::task::spawn_blocking(move || -> Result<PlayerOpeningStats, Error> {
        let source_conn = source_pool.get()?;
        coach_state.with_store(&coach_db_for_stats, |store| {
            build_player_opening_stats(
                &source_conn,
                Some(store.conn()),
                &source_db_key,
                &player_name,
                player_color,
                max_ply,
            )
        })
    })
    .await
    .map_err(|err| io::Error::other(err.to_string()))??;

    let http_client = HttpLichessExplorerClient;
    audit_repertoire_with_client(
        &request,
        &app_state.coach,
        &coach_db_path,
        player_stats,
        repertoire,
        &http_client,
        EXPLORER_POLITE_DELAY_MS,
    )
    .await
}

// ---------------------------------------------------------------------------
// Step 4: Grounded Strategic Repertoire Idea Sheets (`generate_repertoire_sheet`)
// ---------------------------------------------------------------------------

fn extract_sans_from_line(line_san: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in line_san.split_whitespace() {
        let cleaned = raw.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ';'));
        if cleaned.is_empty() {
            continue;
        }
        // Skip move numbers like "1.", "12...", "3."
        if cleaned.chars().all(|c| c.is_ascii_digit() || c == '.') {
            continue;
        }
        // Strip leading move number glued without space, e.g. "1.e4" or "1...c5"
        let stripped = cleaned.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if !stripped.is_empty() {
            out.push(stripped.to_string());
        }
    }
    out
}

fn build_sheet_validation_context(
    base_concepts: &MoveComparisonConcepts,
    request: &RepertoireSheetRequest,
    traps: &[OpeningTrapSample],
) -> (MoveComparisonConcepts, ConceptExtractInput) {
    let mut allowed_sans: Vec<String> = extract_sans_from_line(&request.line_san);
    for reply in &request.common_opponent_replies {
        let t = reply.trim();
        if !t.is_empty() {
            allowed_sans.push(t.to_string());
        }
    }
    for trap in traps {
        if !trap.played_san.trim().is_empty() {
            allowed_sans.push(trap.played_san.trim().to_string());
        }
        if !trap.best_san.trim().is_empty() {
            allowed_sans.push(trap.best_san.trim().to_string());
        }
    }

    let mut validation_concepts = base_concepts.clone();
    validation_concepts.pv_outcome = Some(PvOutcomeFacts {
        pv_san: allowed_sans,
        material_delta_for_mover: 0,
        ends_in_checkmate: false,
        captures: Vec::new(),
        checks_count: 0,
    });

    let validation_input = ConceptExtractInput {
        fen_before: request.fen.clone(),
        ..ConceptExtractInput::default()
    };

    (validation_concepts, validation_input)
}

/// Pure deterministic 4-section strategic repertoire sheet (FR or EN), strictly grounded in
/// `PositionFacts`, `line_san`, `common_opponent_replies`, and real player traps.
pub fn render_offline_repertoire_sheet(
    request: &RepertoireSheetRequest,
    facts: &PositionFacts,
    traps: &[OpeningTrapSample],
    language: &str,
) -> String {
    let fr = !language.trim().eq_ignore_ascii_case("en");
    let is_white = request.player_color.trim().eq_ignore_ascii_case("white");

    let (my_ks, opp_ks) = if is_white {
        (&facts.king_safety.white, &facts.king_safety.black)
    } else {
        (&facts.king_safety.black, &facts.king_safety.white)
    };
    let (my_ps, opp_ps) = if is_white {
        (&facts.pawn_structure.white, &facts.pawn_structure.black)
    } else {
        (&facts.pawn_structure.black, &facts.pawn_structure.white)
    };
    let my_act = if is_white {
        &facts.activity.white
    } else {
        &facts.activity.black
    };

    let title_opening = match (&request.opening_eco, &request.opening_name) {
        (Some(eco), Some(name)) if !eco.is_empty() && !name.is_empty() => format!("{eco} — {name}"),
        (_, Some(name)) if !name.is_empty() => name.clone(),
        (Some(eco), _) if !eco.is_empty() => eco.clone(),
        _ => {
            if fr {
                "Ligne du répertoire".to_string()
            } else {
                "Repertoire Line".to_string()
            }
        }
    };

    let mut sections: Vec<String> = Vec::new();
    if !request.line_san.trim().is_empty() {
        sections.push(format!("### {title_opening}\n`{}`", request.line_san.trim()));
    } else {
        sections.push(format!("### {title_opening}"));
    }

    // 1. Objective of the position
    let mut obj_points = Vec::new();
    if !my_act.undeveloped_minors.is_empty() {
        if fr {
            obj_points.push(format!(
                "Compléter le développement des pièces mineures encore sur leurs cases initiales ({}).",
                my_act.undeveloped_minors.join(", ")
            ));
        } else {
            obj_points.push(format!(
                "Complete development of minor pieces still on starting squares ({}).",
                my_act.undeveloped_minors.join(", ")
            ));
        }
    }
    if my_ks.can_castle_kingside || my_ks.can_castle_queenside {
        if fr {
            obj_points.push(format!(
                "Mettre le roi en sécurité (actuellement sur {}, roque encore disponible).",
                my_ks.king_square
            ));
        } else {
            obj_points.push(format!(
                "Bring the king to safety (currently on {}, castling still available).",
                my_ks.king_square
            ));
        }
    } else if fr {
        obj_points.push(format!(
            "Préserver la sécurité du roi sur {} (bouclier de {} pion(s)) et exploiter la structure.",
            my_ks.king_square, my_ks.pawn_shield_count
        ));
    } else {
        obj_points.push(format!(
            "Maintain king safety on {} ({} shield pawn(s)) and play according to the pawn structure.",
            my_ks.king_square, my_ks.pawn_shield_count
        ));
    }

    if fr {
        obj_points.push(format!(
            "Contrôle central actuel : {} attaques sur le centre ; solde matériel Blancs : {}.",
            my_act.center_control_count, facts.material.balance_white
        ));
        sections.push(format!(
            "#### 1. Objectif de la position\n{}",
            obj_points
                .iter()
                .map(|p| format!("- {p}"))
                .collect::<Vec<_>>()
                .join("\n")
        ));
    } else {
        obj_points.push(format!(
            "Current central control: {} attacks on central squares; White material balance: {}.",
            my_act.center_control_count, facts.material.balance_white
        ));
        sections.push(format!(
            "#### 1. Objective of the position\n{}",
            obj_points
                .iter()
                .map(|p| format!("- {p}"))
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }

    // 2. Key pieces to activate / trade
    let mut piece_points = Vec::new();
    if !my_act.undeveloped_minors.is_empty() {
        if fr {
            piece_points.push(format!(
                "Activer en priorité les pièces mineures en {}.",
                my_act.undeveloped_minors.join(", ")
            ));
        } else {
            piece_points.push(format!(
                "Prioritize activating minor pieces on {}.",
                my_act.undeveloped_minors.join(", ")
            ));
        }
    }
    if !my_act.rooks_on_open_files.is_empty() || !my_act.rooks_on_semi_open_files.is_empty() {
        let mut active_rooks = my_act.rooks_on_open_files.clone();
        active_rooks.extend(my_act.rooks_on_semi_open_files.iter().cloned());
        if fr {
            piece_points.push(format!(
                "Valoriser les tours déjà actives en {}.",
                active_rooks.join(", ")
            ));
        } else {
            piece_points.push(format!(
                "Capitalize on active rooks already placed on {}.",
                active_rooks.join(", ")
            ));
        }
    }
    let has_bishop_pair = if is_white {
        facts.material.white_bishop_pair
    } else {
        facts.material.black_bishop_pair
    };
    if has_bishop_pair {
        if fr {
            piece_points.push(
                "Conserver la paire de fous et chercher à ouvrir des diagonales si la position se fluidifie."
                    .to_string(),
            );
        } else {
            piece_points.push(
                "Preserve the bishop pair and look to open diagonals when favorable.".to_string(),
            );
        }
    }
    if piece_points.is_empty() {
        if fr {
            piece_points.push(
                "Améliorer la pièce la moins active et coordonner les tours vers les colonnes centrales."
                    .to_string(),
            );
        } else {
            piece_points.push(
                "Improve the least active piece and connect rooks toward central files."
                    .to_string(),
            );
        }
    }
    sections.push(format!(
        "#### 2. {}\n{}",
        if fr {
            "Pièces clés à activer / échanger"
        } else {
            "Key pieces to activate / trade"
        },
        piece_points
            .iter()
            .map(|p| format!("- {p}"))
            .collect::<Vec<_>>()
            .join("\n")
    ));

    // 3. Typical squares & files
    let mut sq_points = Vec::new();
    if !my_ps.passed_pawns.is_empty() {
        sq_points.push(if fr {
            format!("Pion(s) passé(s) allié(s) à soutenir : {}.", my_ps.passed_pawns.join(", "))
        } else {
            format!("Allied passed pawn(s) to support: {}.", my_ps.passed_pawns.join(", "))
        });
    }
    if !opp_ps.isolated_pawns.is_empty() || !opp_ps.doubled_pawns.is_empty() {
        let mut opp_weak = opp_ps.isolated_pawns.clone();
        opp_weak.extend(opp_ps.doubled_pawns.iter().cloned());
        opp_weak.sort();
        opp_weak.dedup();
        sq_points.push(if fr {
            format!("Faiblesses de pions adverses à viser : {}.", opp_weak.join(", "))
        } else {
            format!("Opponent pawn weaknesses to target: {}.", opp_weak.join(", "))
        });
    }
    if !my_ps.isolated_pawns.is_empty() || !my_ps.doubled_pawns.is_empty() {
        let mut my_weak = my_ps.isolated_pawns.clone();
        my_weak.extend(my_ps.doubled_pawns.iter().cloned());
        my_weak.sort();
        my_weak.dedup();
        sq_points.push(if fr {
            format!("Faiblesses de structure à surveiller de votre côté : {}.", my_weak.join(", "))
        } else {
            format!("Own structural weaknesses to defend: {}.", my_weak.join(", "))
        });
    }
    if !opp_ks.open_files_near_king.is_empty() {
        sq_points.push(if fr {
            format!(
                "Colonne(s) ouverte(s) près du roi adverse ({}) : {}.",
                opp_ks.king_square,
                opp_ks.open_files_near_king.join(", ")
            )
        } else {
            format!(
                "Open file(s) near opponent king ({}): {}.",
                opp_ks.king_square,
                opp_ks.open_files_near_king.join(", ")
            )
        });
    }
    if sq_points.is_empty() {
        sq_points.push(if fr {
            "Disputer le contrôle du centre et préparer la prise des premières colonnes ouvertes."
                .to_string()
        } else {
            "Contest central control and prepare to claim the first open files.".to_string()
        });
    }
    sections.push(format!(
        "#### 3. {}\n{}",
        if fr {
            "Cases et colonnes typiques"
        } else {
            "Typical squares and files"
        },
        sq_points
            .iter()
            .map(|p| format!("- {p}"))
            .collect::<Vec<_>>()
            .join("\n")
    ));

    // 4. Vigilance points & frequent traps
    let mut vig_points = Vec::new();
    let my_color_str = if is_white { "white" } else { "black" };
    for v in facts
        .vulnerabilities
        .iter()
        .filter(|v| v.color == my_color_str)
        .take(3)
    {
        vig_points.push(if fr {
            format!(
                "Surveiller votre pièce vulnérable sur {} (attaquée depuis {}).",
                v.square,
                v.attackers.join(", ")
            )
        } else {
            format!(
                "Watch your vulnerable {} on {} (attacked from {}).",
                v.piece,
                v.square,
                v.attackers.join(", ")
            )
        });
    }
    if !request.common_opponent_replies.is_empty() {
        let replies: Vec<String> = request
            .common_opponent_replies
            .iter()
            .map(|r| format!("`{}`", r.trim()))
            .filter(|r| r != "``")
            .take(4)
            .collect();
        if !replies.is_empty() {
            vig_points.push(if fr {
                format!("Réponses adverses fréquentes à préparer : {}.", replies.join(", "))
            } else {
                format!("Common opponent replies to prepare: {}.", replies.join(", "))
            });
        }
    }
    for trap in traps.iter().take(2) {
        let move_num = (trap.ply.max(1) + 1) / 2;
        vig_points.push(if fr {
            format!(
                "Erreur personnelle récurrente au coup {} : éviter `{}` au profit de `{}` (-{:.1}% WC).",
                move_num, trap.played_san, trap.best_san, trap.win_chance_loss
            )
        } else {
            format!(
                "Recurring personal mistake on move {}: avoid `{}` and prefer `{}` (-{:.1}% WC).",
                move_num, trap.played_san, trap.best_san, trap.win_chance_loss
            )
        });
    }
    if vig_points.is_empty() {
        vig_points.push(if fr {
            "Vérifier systématiquement la sécurité des pièces non défendues avant d'engager un plan."
                .to_string()
        } else {
            "Check undefended pieces and opponent tactical threats before committing to a plan."
                .to_string()
        });
    }
    sections.push(format!(
        "#### 4. {}\n{}",
        if fr {
            "Points de vigilance / pièges fréquents"
        } else {
            "Vigilance points & frequent traps"
        },
        vig_points
            .iter()
            .map(|p| format!("- {p}"))
            .collect::<Vec<_>>()
            .join("\n")
    ));

    sections.join("\n\n")
}

fn build_repertoire_sheet_prompt(
    request: &RepertoireSheetRequest,
    facts: &PositionFacts,
    traps: &[OpeningTrapSample],
    language: &str,
) -> Vec<ChatMessage> {
    let fr = !language.trim().eq_ignore_ascii_case("en");
    let system = if fr {
        "Tu es un coach d'échecs pédagogue. Rédige une fiche d'idées stratégique concise (~180 mots max) en français structurée exactement en 4 sections Markdown : \
1. Objectif de la position, 2. Pièces clés à activer / échanger, 3. Cases et colonnes typiques, 4. Points de vigilance / pièges fréquents. \
RÈGLE ABSOLUE : N'invente AUCUN coup SAN, variante ou case absent du dossier factuel ci-dessous. Cite uniquement les coups et cases explicitement fournis."
    } else {
        "You are a concise chess coach. Write a strategic idea sheet (~180 words max) in English structured in 4 Markdown sections: \
1. Objective of the position, 2. Key pieces to activate / trade, 3. Typical squares and files, 4. Vigilance points & frequent traps. \
STRICT RULE: NEVER invent any SAN move, line, or square absent from the factual dossier below. Only cite moves and squares explicitly provided."
    };

    let is_white = request.player_color.trim().eq_ignore_ascii_case("white");
    let (my_ks, opp_ks) = if is_white {
        (&facts.king_safety.white, &facts.king_safety.black)
    } else {
        (&facts.king_safety.black, &facts.king_safety.white)
    };
    let (my_ps, opp_ps) = if is_white {
        (&facts.pawn_structure.white, &facts.pawn_structure.black)
    } else {
        (&facts.pawn_structure.black, &facts.pawn_structure.white)
    };
    let my_act = if is_white {
        &facts.activity.white
    } else {
        &facts.activity.black
    };

    let mut dossier = vec![
        format!("player_color={}", request.player_color),
        format!(
            "opening={} {}",
            request.opening_eco.as_deref().unwrap_or(""),
            request.opening_name.as_deref().unwrap_or("")
        ),
        format!("line_san={}", request.line_san),
        format!(
            "common_opponent_replies={}",
            request.common_opponent_replies.join(", ")
        ),
        format!(
            "material_balance_white={} white_bishop_pair={} black_bishop_pair={}",
            facts.material.balance_white,
            facts.material.white_bishop_pair,
            facts.material.black_bishop_pair
        ),
        format!(
            "my_king: sq={} shield={} open_files={:?} can_castle=({}, {})",
            my_ks.king_square,
            my_ks.pawn_shield_count,
            my_ks.open_files_near_king,
            my_ks.can_castle_kingside,
            my_ks.can_castle_queenside
        ),
        format!(
            "opp_king: sq={} shield={} open_files={:?}",
            opp_ks.king_square, opp_ks.pawn_shield_count, opp_ks.open_files_near_king
        ),
        format!(
            "my_pawns: isolated={:?} doubled={:?} passed={:?}",
            my_ps.isolated_pawns, my_ps.doubled_pawns, my_ps.passed_pawns
        ),
        format!(
            "opp_pawns: isolated={:?} doubled={:?} passed={:?}",
            opp_ps.isolated_pawns, opp_ps.doubled_pawns, opp_ps.passed_pawns
        ),
        format!(
            "my_activity: undeveloped={:?} rooks_open={:?} rooks_semi_open={:?} rooks_7th={:?} center_control={}",
            my_act.undeveloped_minors,
            my_act.rooks_on_open_files,
            my_act.rooks_on_semi_open_files,
            my_act.rooks_on_seventh,
            my_act.center_control_count
        ),
    ];

    if !facts.vulnerabilities.is_empty() {
        let vulns: Vec<String> = facts
            .vulnerabilities
            .iter()
            .take(5)
            .map(|v| {
                format!(
                    "{} {} on {} ({}, attackers={})",
                    v.color,
                    v.piece,
                    v.square,
                    v.status,
                    v.attackers.join(",")
                )
            })
            .collect();
        dossier.push(format!("vulnerabilities: {}", vulns.join("; ")));
    }

    if !traps.is_empty() {
        let trap_lines: Vec<String> = traps
            .iter()
            .take(3)
            .map(|t| {
                format!(
                    "ply {}: played {} instead of {} (-{:.1}% WC, tags={:?})",
                    t.ply, t.played_san, t.best_san, t.win_chance_loss, t.tactical_tags
                )
            })
            .collect();
        dossier.push(format!("player_past_mistakes: {}", trap_lines.join(" | ")));
    }

    vec![
        ChatMessage {
            role: "system".to_string(),
            content: system.to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: dossier.join("\n"),
        },
    ]
}

/// Generates a grounded strategic repertoire sheet (with cache read/write in `repertoire_sheets`,
/// max 1 repair retry on grounding violations, and deterministic offline fallback).
/// Never holds `CoachStore` across `.await`.
pub async fn generate_repertoire_sheet_with_transport<T: LlmTransport>(
    coach_state: &CoachState,
    coach_db_path: &Path,
    transport: &T,
    request: &RepertoireSheetRequest,
) -> Result<RepertoireSheetResult, Error> {
    let player_color = parse_player_color(&request.player_color)?;
    let color_norm = color_str(player_color).to_string();

    // 1. Extract deterministic PositionFacts from `request.fen`.
    let extract_input = ConceptExtractInput {
        fen_before: request.fen.clone(),
        ..ConceptExtractInput::default()
    };
    let concepts = extract_move_comparison(&extract_input)?;
    let facts = concepts.before.clone();
    let fen_key = normalize_fen_key(&request.fen);

    // 2. Load runtime LLM config, optional cache hit, and player's real opening traps cleanly.
    let state_load = coach_state.clone();
    let db_load = coach_db_path.to_path_buf();
    let fen_for_key = request.fen.clone();
    let color_for_load = color_norm.clone();
    let force_regen = request.force_regenerate;
    let player_name_opt = request.player_name.clone();
    let eco_opt = request.opening_eco.clone();
    let fen_key_for_traps = fen_key.clone();

    let (runtime_config, sheet_key, cached_sheet, traps) =
        tokio::task::spawn_blocking(move || -> Result<_, Error> {
            state_load.with_store(&db_load, |store| {
                let cfg = store.get_llm_runtime_config()?;
                let key = repertoire_sheet_key(&fen_for_key, &color_for_load, &cfg.language);
                let cached = if !force_regen {
                    store.get_repertoire_sheet(&key)?
                } else {
                    None
                };
                let traps = if let Some(ref player) = player_name_opt {
                    if !player.trim().is_empty() {
                        store.load_player_opening_traps(
                            player.trim(),
                            &color_for_load,
                            eco_opt.as_deref(),
                            &fen_key_for_traps,
                            5,
                        )?
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                Ok((cfg, key, cached, traps))
            })
        })
        .await
        .map_err(|err| io::Error::other(err.to_string()))??;

    if let Some(cached) = cached_sheet {
        return Ok(RepertoireSheetResult {
            sheet_key: cached.sheet_key,
            fen: cached.fen,
            player_color: cached.player_color,
            opening_eco: cached.opening_eco,
            opening_name: cached.opening_name,
            line_san: cached.line_san,
            sheet_md: cached.sheet_md,
            provider_used: cached.provider_used,
            model_used: cached.model_used,
            from_cache: true,
            used_fallback: false,
            repaired: false,
            grounding_warnings: Vec::new(),
            facts,
        });
    }

    let (validation_concepts, validation_input) =
        build_sheet_validation_context(&concepts, request, &traps);

    let (sheet_md, provider_used, model_used, used_fallback, repaired, grounding_warnings) =
        if runtime_config.provider.eq_ignore_ascii_case("offline") {
            let offline_md =
                render_offline_repertoire_sheet(request, &facts, &traps, &runtime_config.language);
            let report = verify_grounding(
                &offline_md,
                &validation_concepts,
                &validation_input,
                CoachExplainMode::Explain,
            );
            let mut warnings = report.blocking_violations;
            warnings.extend(report.warnings);
            (
                offline_md,
                "offline".to_string(),
                "deterministic".to_string(),
                false,
                false,
                warnings,
            )
        } else {
            generate_llm_sheet_with_repair(
                transport,
                &runtime_config,
                request,
                &facts,
                &traps,
                &validation_concepts,
                &validation_input,
            )
            .await
        };

    // Persist in `repertoire_sheets` cache only when grounded and not a fallback.
    if !used_fallback && grounding_warnings.is_empty() {
        let state_save = coach_state.clone();
        let db_save = coach_db_path.to_path_buf();
        let to_save = CachedRepertoireSheet {
            sheet_key: sheet_key.clone(),
            fen: request.fen.clone(),
            player_color: color_norm.clone(),
            opening_eco: request.opening_eco.clone(),
            opening_name: request.opening_name.clone(),
            line_san: request.line_san.clone(),
            sheet_md: sheet_md.clone(),
            provider_used: provider_used.clone(),
            model_used: model_used.clone(),
            generated_at: None,
        };
        tokio::task::spawn_blocking(move || {
            state_save.with_store(&db_save, |store| store.save_repertoire_sheet(&to_save))
        })
        .await
        .map_err(|err| io::Error::other(err.to_string()))??;
    }

    Ok(RepertoireSheetResult {
        sheet_key,
        fen: request.fen.clone(),
        player_color: color_norm,
        opening_eco: request.opening_eco.clone(),
        opening_name: request.opening_name.clone(),
        line_san: request.line_san.clone(),
        sheet_md,
        provider_used,
        model_used,
        from_cache: false,
        used_fallback,
        repaired,
        grounding_warnings,
        facts,
    })
}

async fn generate_llm_sheet_with_repair<T: LlmTransport>(
    transport: &T,
    config: &LlmRuntimeConfig,
    request: &RepertoireSheetRequest,
    facts: &PositionFacts,
    traps: &[OpeningTrapSample],
    validation_concepts: &MoveComparisonConcepts,
    validation_input: &ConceptExtractInput,
) -> (String, String, String, bool, bool, Vec<String>) {
    let base_messages = build_repertoire_sheet_prompt(request, facts, traps, &config.language);

    let first_reply = match transport.chat(config, &base_messages).await {
        Ok(text) if !text.trim().is_empty() => text.trim().to_string(),
        Ok(_) => {
            let offline = render_offline_repertoire_sheet(request, facts, traps, &config.language);
            return (
                offline,
                "offline".to_string(),
                "deterministic".to_string(),
                true,
                false,
                vec!["llm_empty_response".to_string()],
            );
        }
        Err(err) => {
            let offline = render_offline_repertoire_sheet(request, facts, traps, &config.language);
            return (
                offline,
                "offline".to_string(),
                "deterministic".to_string(),
                true,
                false,
                vec![format!("llm_transport_error:{err}")],
            );
        }
    };

    let report1 = verify_grounding(
        &first_reply,
        validation_concepts,
        validation_input,
        CoachExplainMode::Explain,
    );
    if report1.blocking_violations.is_empty() {
        return (
            first_reply,
            config.provider.clone(),
            config.model.clone(),
            false,
            false,
            report1.warnings,
        );
    }

    // 1 single repair attempt passing exact grounding violations back to the LLM.
    let mut repair_messages = base_messages;
    repair_messages.push(ChatMessage {
        role: "assistant".to_string(),
        content: first_reply,
    });
    repair_messages.push(ChatMessage {
        role: "user".to_string(),
        content: format!(
            "Your previous answer violated grounding rules: {}. Rewrite the 4-section sheet strictly using ONLY moves and squares present in the factual dossier.",
            report1.blocking_violations.join(", ")
        ),
    });

    match transport.chat(config, &repair_messages).await {
        Ok(second_reply) if !second_reply.trim().is_empty() => {
            let trimmed = second_reply.trim().to_string();
            let report2 = verify_grounding(
                &trimmed,
                validation_concepts,
                validation_input,
                CoachExplainMode::Explain,
            );
            if report2.blocking_violations.is_empty() {
                return (
                    trimmed,
                    config.provider.clone(),
                    config.model.clone(),
                    false,
                    true,
                    report2.warnings,
                );
            }
            let mut all_warnings = report2.blocking_violations;
            all_warnings.extend(report2.warnings);
            let offline = render_offline_repertoire_sheet(request, facts, traps, &config.language);
            (
                offline,
                "offline".to_string(),
                "deterministic".to_string(),
                true,
                false,
                all_warnings,
            )
        }
        Ok(_) => {
            let offline = render_offline_repertoire_sheet(request, facts, traps, &config.language);
            (
                offline,
                "offline".to_string(),
                "deterministic".to_string(),
                true,
                false,
                report1.blocking_violations,
            )
        }
        Err(err) => {
            let mut warnings = report1.blocking_violations;
            warnings.push(format!("llm_repair_error:{err}"));
            let offline = render_offline_repertoire_sheet(request, facts, traps, &config.language);
            (
                offline,
                "offline".to_string(),
                "deterministic".to_string(),
                true,
                false,
                warnings,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (zero real network calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    use aix_chess_compression::{CompressionLevel, Encode, Encoder};
    use duckdb::params;

    use crate::coach::{
        llm::CoachLlmConfigInput,
        store::{AnalyzedGameRecord, CoachStore, CriticalMomentRecord},
    };

    use super::*;

    struct MockExplorerClient {
        responses: HashMap<String, ExplorerPositionStats>,
        calls: AtomicUsize,
    }

    impl MockExplorerClient {
        fn new(responses: HashMap<String, ExplorerPositionStats>) -> Self {
            Self {
                responses,
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl OpeningExplorerClient for MockExplorerClient {
        fn fetch_position<'a>(
            &'a self,
            fen: &'a str,
            _ratings: &'a [u32],
            _speeds: &'a [String],
        ) -> Pin<Box<dyn Future<Output = Result<ExplorerPositionStats, String>> + Send + 'a>>
        {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let key = normalize_fen_key(fen);
            let fen_owned = fen.to_string();
            let stats = self.responses.get(&key).cloned().unwrap_or_else(|| {
                ExplorerPositionStats {
                    fen: fen_owned,
                    total_games: 0,
                    opening_eco: None,
                    opening_name: None,
                    moves: Vec::new(),
                }
            });
            Box::pin(async move { Ok(stats) })
        }
    }

    struct SequenceMockTransport {
        replies: Mutex<VecDeque<Result<String, String>>>,
        calls: Arc<AtomicUsize>,
    }

    impl SequenceMockTransport {
        fn new(replies: Vec<Result<String, String>>) -> Self {
            Self {
                replies: Mutex::new(VecDeque::from(replies)),
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl LlmTransport for SequenceMockTransport {
        fn chat<'a>(
            &'a self,
            _config: &'a LlmRuntimeConfig,
            _messages: &'a [ChatMessage],
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let next = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err("no more mock replies".to_string()));
            Box::pin(async move { next })
        }
    }

    fn encode_uci_game(ucis: &[&str]) -> Vec<u8> {
        let mut pos = Chess::new();
        let mut encoder = Encoder::new_with_initial_fen(CompressionLevel::Low, None).unwrap();
        for uci_str in ucis {
            let uci = UciMove::from_ascii(uci_str.as_bytes()).expect("valid uci");
            let mv = uci.to_move(&pos).expect("legal move");
            encoder.encode_move(mv).expect("encode move");
            pos.play_unchecked(mv);
        }
        encoder.finish().into_bytes()
    }

    fn create_test_source_db(path: &Path, games: &[(i32, &str, &str, &str, Vec<&str>)]) -> Connection {
        let conn = Connection::open(path).expect("open test source duckdb");
        conn.execute_batch(
            "CREATE TABLE games (
                id INTEGER PRIMARY KEY,
                white VARCHAR,
                black VARCHAR,
                white_rating INTEGER,
                black_rating INTEGER,
                result VARCHAR,
                time_control VARCHAR,
                utc_timestamp TIMESTAMP,
                fen VARCHAR,
                ply_count INTEGER,
                movedata BLOB,
                annotations BLOB
            );",
        )
        .expect("create games schema");

        for (id, white, black, result, moves) in games {
            let blob = encode_uci_game(moves);
            let ply_count = moves.len() as i32;
            conn.execute(
                "INSERT INTO games (id, white, black, white_rating, black_rating, result, time_control, utc_timestamp, fen, ply_count, movedata, annotations)
                 VALUES (?, ?, ?, 1500, 1500, ?, '180+2', TIMESTAMP '2026-12-20 12:00:00', NULL, ?, ?, NULL)",
                params![id, white, black, result, ply_count, blob],
            )
            .expect("insert test game");
        }
        conn
    }

    #[test]
    fn parses_nested_variations_repertoire_pgn_and_discovers_sidecar_files() {
        let pgn = r#"[Event "My White Repertoire"]
[Orientation "white"]
[Result "*"]

1. e4 {King's Pawn} c5 2. Nf3 (2. Nc3 Nc6 (2... d6 3. g3)) 2... d6 3. d4 *
"#;
        let tree = parse_repertoire_pgn(pgn, Color::White, 16).expect("parse nested pgn");

        // Root position (White to move): prepared e2e4 with comment.
        let root_moves = tree.prepared_player_moves(&tree.root_fen_key);
        assert_eq!(root_moves.len(), 1);
        assert_eq!(root_moves[0].uci, "e2e4");
        assert_eq!(root_moves[0].san, "e4");
        assert_eq!(root_moves[0].comment.as_deref(), Some("King's Pawn"));

        // After 1. e4 c5 (White to move): BOTH 2. Nf3 AND variation 2. Nc3 must be indexed!
        let after_e4_key = &root_moves[0].target_fen_key;
        let opp_c5 = tree.covered_opponent_moves(after_e4_key);
        assert_eq!(opp_c5.len(), 1);
        assert_eq!(opp_c5[0].uci, "c7c5");

        let after_c5_key = &opp_c5[0].target_fen_key;
        let white_move2: Vec<&str> = tree
            .prepared_player_moves(after_c5_key)
            .iter()
            .map(|e| e.san.as_str())
            .collect();
        assert_eq!(white_move2, vec!["Nc3", "Nf3"]);

        // Inside variation 2. Nc3, Black has BOTH 2... Nc6 and nested variation 2... d6!
        let after_nc3_key = &tree
            .prepared_player_moves(after_c5_key)
            .into_iter()
            .find(|e| e.san == "Nc3")
            .unwrap()
            .target_fen_key;
        let black_after_nc3: Vec<&str> = tree
            .covered_opponent_moves(after_nc3_key)
            .iter()
            .map(|e| e.san.as_str())
            .collect();
        assert_eq!(black_after_nc3, vec!["Nc6", "d6"]);

        // Check tree structure counters.
        assert!(tree.total_positions >= 8);
        assert!(tree.player_decision_nodes >= 4);
        assert_eq!(tree.max_depth_ply, 5);
        assert!(tree.leaf_count >= 3);

        // Discovery test with sidecar `.info` files.
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("openings");
        fs::create_dir_all(&nested).unwrap();
        let rep_pgn = nested.join("white_e4.pgn");
        fs::write(&rep_pgn, pgn).unwrap();
        fs::write(
            nested.join("white_e4.info"),
            r#"{"type":"repertoire","tags":["e4","Sicilian"]}"#,
        )
        .unwrap();

        let other_pgn = nested.join("casual.pgn");
        fs::write(&other_pgn, pgn).unwrap();
        fs::write(nested.join("casual.info"), r#"{"type":"game","tags":[]}"#).unwrap();

        let found = list_repertoire_files(dir.path()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "white_e4");
        assert_eq!(found[0].games_count, 1);
        assert_eq!(found[0].inferred_color.as_deref(), Some("white"));
        assert_eq!(found[0].tags, vec!["e4", "Sicilian"]);
    }

    #[tokio::test]
    async fn audits_uncovered_gaps_underperforming_lines_pruning_and_explorer_cache() {
        let dir = tempfile::tempdir().unwrap();
        let source_db_path = dir.path().join("player_games.duckdb");
        let coach_db_path = dir.path().join("coach.duckdb");

        // White repertoire covers 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 (12 plies deep!)
        // It does NOT cover 1. e4 c5 (frequent opponent reply!).
        let rep_pgn = r#"[Event "Ruy Lopez"]
[Orientation "white"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 *
"#;
        let rep_tree = parse_repertoire_pgn(rep_pgn, Color::White, 16).unwrap();

        // Player games:
        // - 4 games against 1... c5 (uncovered in repertoire AND player loses 3/4 -> underperforming too!)
        // - 2 games against 1... e5 (covered in repertoire, wins both)
        let games = vec![
            (1, "Alice", "Opp1", "0-1", vec!["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"]),
            (2, "Alice", "Opp2", "0-1", vec!["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"]),
            (3, "Alice", "Opp3", "0-1", vec!["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"]),
            (4, "Alice", "Opp4", "1-0", vec!["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"]),
            (5, "Alice", "Opp5", "1-0", vec!["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
            (6, "Alice", "Opp6", "1-0", vec!["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
        ];
        let source_conn = create_test_source_db(&source_db_path, &games);

        // Initialize coach.duckdb with an opening critical moment on game 1.
        let coach_state = CoachState::default();
        let source_key = source_db_path.to_string_lossy().into_owned();
        coach_state
            .with_store(&coach_db_path, |store| {
                store.save_game_analysis(
                    &AnalyzedGameRecord {
                        source_db: source_key.clone(),
                        source_game_id: 1,
                        player_name: "Alice".into(),
                        player_color: "white".into(),
                        opponent_name: Some("Opp1".into()),
                        player_elo: Some(1500),
                        opponent_elo: Some(1520),
                        result: "loss".into(),
                        time_control: Some("180+2".into()),
                        time_class: "blitz".into(),
                        played_at: Some("2026-12-20 12:00:00".into()),
                        ply_count: Some(6),
                        opening_eco: Some("B50".into()),
                        opening_name: Some("Sicilian Defense".into()),
                        acpl: Some(70.0),
                        accuracy: Some(65.0),
                        blunders: 1,
                        mistakes: 0,
                        inaccuracies: 0,
                        engine_name: Some("Stockfish".into()),
                        analysis_depth: Some(14),
                    },
                    &[CriticalMomentRecord {
                        id: format!("{source_key}:1:5"),
                        source_db: source_key.clone(),
                        source_game_id: 1,
                        player_name: "Alice".into(),
                        ply: 5,
                        fen_before: "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3".into(),
                        played_uci: "d2d4".into(),
                        played_san: "d4".into(),
                        best_uci: "f1b5".into(),
                        best_san: "Bb5+".into(),
                        best_pv_uci: "f1b5".into(),
                        eval_before_cp: 30,
                        eval_after_cp: -180,
                        win_chance_loss: 22.0,
                        severity: "blunder".into(),
                        phase: "opening".into(),
                        clock_remaining_sec: None,
                        move_time_sec: None,
                        is_sacrifice: false,
                        tactical_tags: "[]".into(),
                        concepts_json: None,
                        explanation_md: None,
                    }],
                )
            })
            .unwrap();

        let player_stats = coach_state
            .with_store(&coach_db_path, |store| {
                build_player_opening_stats(
                    &source_conn,
                    Some(store.conn()),
                    &source_key,
                    "Alice",
                    Color::White,
                    16,
                )
            })
            .unwrap();

        // Build deterministic mock Explorer responses:
        // - After 1. e4: c5 is played 42%, e5 is played 38%
        // - After 1. e4 c5: recommends Nf3 (65%) and Nc3 (20%)
        // - Along the deep Ruy Lopez branch: tiny play rates so ply 6+ becomes < 0.5% reach -> too_rare!
        let (fen_after_e4, key_after_e4, _) = apply_uci_on_fen(STANDARD_START_FEN, "e2e4").unwrap();
        let (fen_after_c5, key_after_c5, _) = apply_uci_on_fen(&fen_after_e4, "c7c5").unwrap();
        let (fen_after_e5, _, _) = apply_uci_on_fen(&fen_after_e4, "e7e5").unwrap();
        let (fen_after_nf3, key_after_nf3, _) = apply_uci_on_fen(&fen_after_e5, "g1f3").unwrap();
        let (fen_after_nc6, _, _) = apply_uci_on_fen(&fen_after_nf3, "b8c6").unwrap();
        let (fen_after_bb5, key_after_bb5, _) = apply_uci_on_fen(&fen_after_nc6, "f1b5").unwrap();
        let (fen_after_a6, _, _) = apply_uci_on_fen(&fen_after_bb5, "a7a6").unwrap();
        let (fen_after_ba4, key_after_ba4, _) = apply_uci_on_fen(&fen_after_a6, "b5a4").unwrap();
        let (fen_after_nf6, _, _) = apply_uci_on_fen(&fen_after_ba4, "g8f6").unwrap();
        let (fen_after_oo, key_after_oo, _) = apply_uci_on_fen(&fen_after_nf6, "e1g1").unwrap();

        let mut mock_map = HashMap::new();
        mock_map.insert(
            key_after_e4,
            ExplorerPositionStats {
                fen: fen_after_e4,
                total_games: 100_000,
                opening_eco: Some("B00".into()),
                opening_name: Some("King's Pawn Game".into()),
                moves: vec![
                    ExplorerMoveOption {
                        uci: "c7c5".into(),
                        san: "c5".into(),
                        total_games: 42_000,
                        play_rate_pct: 42.0,
                        white_win_pct: 47.0,
                        draw_pct: 6.0,
                        black_win_pct: 47.0,
                    },
                    ExplorerMoveOption {
                        uci: "e7e5".into(),
                        san: "e5".into(),
                        total_games: 38_000,
                        play_rate_pct: 38.0,
                        white_win_pct: 50.0,
                        draw_pct: 6.0,
                        black_win_pct: 44.0,
                    },
                ],
            },
        );
        mock_map.insert(
            key_after_c5,
            ExplorerPositionStats {
                fen: fen_after_c5,
                total_games: 42_000,
                opening_eco: Some("B20".into()),
                opening_name: Some("Sicilian Defense".into()),
                moves: vec![
                    ExplorerMoveOption {
                        uci: "g1f3".into(),
                        san: "Nf3".into(),
                        total_games: 27_300,
                        play_rate_pct: 65.0,
                        white_win_pct: 51.0,
                        draw_pct: 6.0,
                        black_win_pct: 43.0,
                    },
                    ExplorerMoveOption {
                        uci: "b1c3".into(),
                        san: "Nc3".into(),
                        total_games: 8_400,
                        play_rate_pct: 20.0,
                        white_win_pct: 49.0,
                        draw_pct: 6.0,
                        black_win_pct: 45.0,
                    },
                ],
            },
        );
        mock_map.insert(
            key_after_nf3,
            ExplorerPositionStats {
                fen: fen_after_nf3,
                total_games: 30_000,
                opening_eco: Some("C40".into()),
                opening_name: Some("King's Knight Opening".into()),
                moves: vec![ExplorerMoveOption {
                    uci: "b8c6".into(),
                    san: "Nc6".into(),
                    total_games: 15_000,
                    play_rate_pct: 50.0,
                    white_win_pct: 50.0,
                    draw_pct: 6.0,
                    black_win_pct: 44.0,
                }],
            },
        );
        mock_map.insert(
            key_after_bb5,
            ExplorerPositionStats {
                fen: fen_after_bb5,
                total_games: 10_000,
                opening_eco: Some("C60".into()),
                opening_name: Some("Ruy Lopez".into()),
                moves: vec![ExplorerMoveOption {
                    uci: "a7a6".into(),
                    san: "a6".into(),
                    total_games: 1_000,
                    play_rate_pct: 10.0,
                    white_win_pct: 52.0,
                    draw_pct: 6.0,
                    black_win_pct: 42.0,
                }],
            },
        );
        mock_map.insert(
            key_after_ba4,
            ExplorerPositionStats {
                fen: fen_after_ba4,
                total_games: 1_000,
                opening_eco: Some("C70".into()),
                opening_name: Some("Ruy Lopez: Morphy Defense".into()),
                moves: vec![ExplorerMoveOption {
                    uci: "g8f6".into(),
                    san: "Nf6".into(),
                    total_games: 50,
                    play_rate_pct: 5.0,
                    white_win_pct: 52.0,
                    draw_pct: 6.0,
                    black_win_pct: 42.0,
                }],
            },
        );
        mock_map.insert(
            key_after_oo,
            ExplorerPositionStats {
                fen: fen_after_oo,
                total_games: 50,
                opening_eco: Some("C78".into()),
                opening_name: Some("Ruy Lopez: Morphy Defense".into()),
                moves: vec![ExplorerMoveOption {
                    uci: "f8e7".into(),
                    san: "Be7".into(),
                    total_games: 10,
                    play_rate_pct: 20.0,
                    white_win_pct: 52.0,
                    draw_pct: 6.0,
                    black_win_pct: 42.0,
                }],
            },
        );

        let mock_client = MockExplorerClient::new(mock_map);
        let req = RepertoireAuditRequest {
            source_db: source_db_path.clone(),
            player_name: "Alice".into(),
            player_color: "white".into(),
            repertoire_path: Some(dir.path().join("ruy.pgn")),
            ratings: vec![1400, 1600],
            speeds: vec!["blitz".into()],
            max_ply: Some(16),
            min_personal_games: Some(3),
            min_reach_pct: Some(0.5),
            max_recommended_ply: Some(16),
            max_explorer_requests: Some(25),
            use_explorer: Some(true),
        };

        // Pass 1: hits MockExplorerClient and populates `explorer_cache`.
        let report1 = audit_repertoire_with_client(
            &req,
            &coach_state,
            &coach_db_path,
            player_stats.clone(),
            Some(("Ruy Lopez".into(), rep_tree.clone())),
            &mock_client,
            0,
        )
        .await
        .expect("audit 1 succeeds");

        assert!(report1.summary.explorer_requests_used > 0);
        assert_eq!(report1.summary.explorer_cache_hits, 0);
        assert!(!report1.summary.explorer_offline_fallback);
        assert_eq!(report1.summary.player_games_scanned, 6);
        // 2 out of 6 games stayed in Ruy Lopez repertoire -> ~33.3%
        assert!((report1.summary.covered_games_pct - 33.333).abs() < 0.2);

        // Uncovered opponent move 1... c5 must be flagged with high priority and recommended moves.
        let c5_gap = report1
            .gaps
            .iter()
            .find(|g| g.gap_kind == "uncovered_opponent_move" && g.trigger_move_uci == "c7c5")
            .expect("1... c5 uncovered gap detected");
        assert!(c5_gap.priority_score > 100.0);
        assert_eq!(c5_gap.player_games, 4);
        assert_eq!(c5_gap.recommended_moves.len(), 2);
        assert_eq!(c5_gap.recommended_moves[0].san, "Nf3");

        // Underperforming Sicilian line (1 win / 3 losses = 25% < 45%) must be flagged.
        assert!(
            report1
                .gaps
                .iter()
                .any(|g| g.gap_kind == "underperforming_line" && g.player_score_pct <= 26.0),
            "expected underperforming_line gap, got {:?}",
            report1.gaps
        );

        // Deep rare Ruy Lopez continuation (ply >= 6, player_games == 0, reach < 0.5%) must be pruned!
        let rare_prune = report1
            .pruning_candidates
            .iter()
            .find(|p| p.reason == "too_rare")
            .expect("expected too_rare pruning candidate");
        assert_eq!(rare_prune.player_games, 0);
        assert!(rare_prune.depth_ply >= 6);
        assert!(rare_prune.subtree_nodes_saved >= 4);
        assert!(rare_prune.estimated_reach_pct.unwrap() < 0.5);

        let calls_after_pass1 = mock_client.call_count();
        assert!(calls_after_pass1 > 0);

        // Pass 2: 100% served from DuckDB `explorer_cache` -> 0 new network calls!
        let report2 = audit_repertoire_with_client(
            &req,
            &coach_state,
            &coach_db_path,
            player_stats,
            Some(("Ruy Lopez".into(), rep_tree)),
            &mock_client,
            0,
        )
        .await
        .expect("audit 2 succeeds");

        assert_eq!(report2.summary.explorer_requests_used, 0);
        assert!(report2.summary.explorer_cache_hits >= 5);
        assert_eq!(mock_client.call_count(), calls_after_pass1);
    }

    #[tokio::test]
    async fn generates_grounded_offline_and_cached_llm_repertoire_sheets() {
        let dir = tempfile::tempdir().unwrap();
        let coach_db_path = dir.path().join("coach.duckdb");
        let coach_state = CoachState::default();

        // Position after 1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3
        let fen = "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 1 5";
        let sheet_req = RepertoireSheetRequest {
            fen: fen.to_string(),
            player_color: "white".to_string(),
            line_san: "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3".to_string(),
            opening_eco: Some("B54".to_string()),
            opening_name: Some("Sicilian Defense: Open".to_string()),
            common_opponent_replies: vec!["a6".to_string(), "Nc6".to_string(), "g6".to_string()],
            player_name: None,
            force_regenerate: false,
        };

        // 1. Offline mode: non-empty 4-section sheet passing grounding with 0 violations.
        coach_state
            .with_store(&coach_db_path, |store| {
                store.save_llm_config(&CoachLlmConfigInput {
                    provider: "offline".into(),
                    base_url: String::new(),
                    model: String::new(),
                    api_key: None,
                    language: "fr".into(),
                    timeout_sec: 30,
                })
            })
            .unwrap();

        let unused_mock = SequenceMockTransport::new(vec![]);
        let offline_res = generate_repertoire_sheet_with_transport(
            &coach_state,
            &coach_db_path,
            &unused_mock,
            &sheet_req,
        )
        .await
        .expect("offline sheet succeeds");

        assert!(!offline_res.sheet_md.trim().is_empty());
        assert!(offline_res.sheet_md.contains("1. Objectif de la position"));
        assert!(offline_res.sheet_md.contains("2. Pièces clés"));
        assert!(offline_res.sheet_md.contains("3. Cases et colonnes"));
        assert!(offline_res.sheet_md.contains("4. Points de vigilance"));
        assert!(
            offline_res.grounding_warnings.is_empty(),
            "offline sheet should have 0 grounding warnings, got {:?}",
            offline_res.grounding_warnings
        );
        assert_eq!(offline_res.provider_used, "offline");
        assert!(!offline_res.used_fallback);
        assert_eq!(unused_mock.call_count(), 0);

        // 2. Mock LLM mode: 1st call generates & caches; 2nd call hits cache without calling mock.
        coach_state
            .with_store(&coach_db_path, |store| {
                store.save_llm_config(&CoachLlmConfigInput {
                    provider: "ollama".into(),
                    base_url: "http://127.0.0.1:11434".into(),
                    model: "qwen2.5:7b".into(),
                    api_key: None,
                    language: "en".into(),
                    timeout_sec: 30,
                })
            })
            .unwrap();

        let grounded_llm_sheet = "#### 1. Objective of the position\nDevelop remaining minor pieces on c1 and f1 and bring the king on e1 to safety.\n\n#### 2. Key pieces to activate / trade\nActivate the bishops on c1 and f1 while keeping strong central influence.\n\n#### 3. Typical squares and files\nKeep control of central squares and monitor opponent pawns.\n\n#### 4. Vigilance points & frequent traps\nPrepare against common replies such as `a6`, `Nc6`, and `g6` after `Nc3`.".to_string();
        let mock_llm = SequenceMockTransport::new(vec![
            Ok(grounded_llm_sheet.clone()),
            Ok(format!("{grounded_llm_sheet}\n\n(Refreshed)")),
        ]);

        let call1 = generate_repertoire_sheet_with_transport(
            &coach_state,
            &coach_db_path,
            &mock_llm,
            &sheet_req,
        )
        .await
        .expect("llm sheet call 1 succeeds");

        assert!(!call1.from_cache);
        assert!(!call1.used_fallback);
        assert!(call1.grounding_warnings.is_empty());
        assert_eq!(call1.provider_used, "ollama");
        assert_eq!(mock_llm.call_count(), 1);

        // 2nd call: served directly from DuckDB `repertoire_sheets` cache!
        let call2 = generate_repertoire_sheet_with_transport(
            &coach_state,
            &coach_db_path,
            &mock_llm,
            &sheet_req,
        )
        .await
        .expect("llm sheet call 2 hits cache");

        assert!(call2.from_cache);
        assert_eq!(call2.sheet_md, call1.sheet_md);
        assert_eq!(mock_llm.call_count(), 1);

        // 3rd call with force_regenerate = true calls mock again.
        let mut regen_req = sheet_req;
        regen_req.force_regenerate = true;
        let call3 = generate_repertoire_sheet_with_transport(
            &coach_state,
            &coach_db_path,
            &mock_llm,
            &regen_req,
        )
        .await
        .expect("llm sheet call 3 regenerates");
        assert!(!call3.from_cache);
        assert_eq!(mock_llm.call_count(), 2);
        assert!(call3.sheet_md.contains("(Refreshed)"));

        // Verify store CRUD persisted the refreshed sheet cleanly.
        let stored = CoachStore::open_or_init(&coach_db_path)
            .unwrap()
            .get_repertoire_sheet(&call3.sheet_key)
            .unwrap()
            .expect("sheet persisted in DuckDB");
        assert_eq!(stored.sheet_md, call3.sheet_md);
    }
}
