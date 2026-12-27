use std::{
    collections::BTreeSet,
    future::Future,
    io,
    pin::Pin,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use specta::Type;

use crate::error::Error;

use super::concepts::{
    ConceptDelta, ConceptExtractInput, MoveComparisonConcepts, PositionFacts, SocraticHint,
    TacticalMotif,
};

// ---------------------------------------------------------------------------
// Shared defaults & constants
// ---------------------------------------------------------------------------

pub const DEFAULT_LLM_PROVIDER: &str = "ollama";
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_LLM_MODEL: &str = "qwen2.5:7b";
pub const DEFAULT_LLM_LANGUAGE: &str = "fr";
pub const DEFAULT_LLM_TIMEOUT_SEC: u32 = 45;
pub const COACH_LLM_API_KEY_ENV: &str = "COACH_LLM_API_KEY";

const MIN_LLM_TIMEOUT_SEC: u32 = 5;
const MAX_LLM_TIMEOUT_SEC: u32 = 180;
const MAX_OPENAI_MODELS_RETURNED: usize = 50;
const DEFAULT_OPENAI_MODEL: &str = "gpt-4o-mini";

// ---------------------------------------------------------------------------
// Public specta-friendly config & explanation structs (no BigInt fields)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize, Type)]
pub struct CoachLlmConfigInput {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    #[specta(optional)]
    pub api_key: Option<String>,
    pub language: String,
    pub timeout_sec: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachLlmConfigView {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub language: String,
    pub timeout_sec: u32,
    pub has_api_key: bool,
    pub api_key_masked: Option<String>,
}

/// Internal runtime configuration containing the resolved raw API key.
/// Intentionally NOT `specta::Type` so raw credentials can never cross the IPC boundary.
#[derive(Debug, Clone)]
pub struct LlmRuntimeConfig {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub language: String,
    pub timeout_sec: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachLlmConnectionStatus {
    pub ok: bool,
    pub provider: String,
    pub latency_ms: u32,
    pub available_models: Vec<String>,
    pub model_available: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ConceptArrow {
    pub from: String,
    pub to: String,
    pub color: String,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct CoachExplainMomentRequest {
    pub moment_id: String,
    pub mode: String,
    #[serde(default)]
    #[specta(optional)]
    pub hint_level: Option<u32>,
    #[serde(default)]
    pub force_regenerate: bool,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct CoachExplainPositionRequest {
    pub concepts_input: ConceptExtractInput,
    pub mode: String,
    #[serde(default)]
    #[specta(optional)]
    pub hint_level: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachExplanationResult {
    pub mode: String,
    pub hint_level: Option<u32>,
    pub explanation_md: String,
    pub provider_used: String,
    pub model_used: String,
    pub from_cache: bool,
    pub used_fallback: bool,
    pub repaired: bool,
    pub grounding_warnings: Vec<String>,
    pub highlight_squares: Vec<String>,
    pub arrows: Vec<ConceptArrow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoachExplainMode {
    Explain,
    SocraticHint(u32),
    ComparePlans,
}

impl CoachExplainMode {
    pub fn parse(mode: &str, hint_level: Option<u32>) -> Result<Self, Error> {
        match mode.trim().to_ascii_lowercase().as_str() {
            "explain" => Ok(Self::Explain),
            "compare_plans" => Ok(Self::ComparePlans),
            "socratic_hint" => {
                let level = hint_level.unwrap_or(1);
                if (1..=3).contains(&level) {
                    Ok(Self::SocraticHint(level))
                } else {
                    Err(invalid_input(format!(
                        "Invalid hint_level {level} for socratic_hint mode (expected 1, 2, or 3)"
                    )))
                }
            }
            other => Err(invalid_input(format!(
                "Invalid coach explain mode '{other}' (expected 'explain', 'socratic_hint', or 'compare_plans')"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Explain => "explain",
            Self::SocraticHint(_) => "socratic_hint",
            Self::ComparePlans => "compare_plans",
        }
    }

    pub fn hint_level(&self) -> Option<u32> {
        match self {
            Self::SocraticHint(level) => Some(*level),
            Self::Explain | Self::ComparePlans => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroundingReport {
    pub blocking_violations: Vec<String>,
    pub warnings: Vec<String>,
}

impl GroundingReport {
    pub fn has_blocking_violations(&self) -> bool {
        !self.blocking_violations.is_empty()
    }

    #[cfg(test)]
    pub fn is_clean(&self) -> bool {
        self.blocking_violations.is_empty() && self.warnings.is_empty()
    }

    pub fn all_issues(&self) -> Vec<String> {
        let mut out = self.blocking_violations.clone();
        out.extend(self.warnings.iter().cloned());
        out
    }
}

// ---------------------------------------------------------------------------
// Config helpers: masking & strict normalization / validation
// ---------------------------------------------------------------------------

fn invalid_input(msg: impl Into<String>) -> Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into()).into()
}

/// Masks an API key so the raw secret is never surfaced to the frontend.
/// Example: `"sk-12345678904f9a"` -> `"sk-...4f9a"`; short keys (< 8 chars) -> `"***"`.
pub fn mask_api_key(key: &str) -> String {
    let chars: Vec<char> = key.trim().chars().collect();
    if chars.len() < 8 {
        return "***".to_string();
    }
    let prefix: String = chars[..3].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}...{suffix}")
}

/// Validates and normalizes `CoachLlmConfigInput`.
/// Returns `(provider, base_url, model, language, timeout_sec)`.
pub fn normalize_and_validate_config(
    input: &CoachLlmConfigInput,
) -> Result<(String, String, String, String, u32), Error> {
    let provider = input.provider.trim().to_ascii_lowercase();
    if !matches!(
        provider.as_str(),
        "offline" | "ollama" | "openai_compatible"
    ) {
        return Err(invalid_input(format!(
            "Invalid LLM provider '{}' (expected 'offline', 'ollama', or 'openai_compatible')",
            input.provider.trim()
        )));
    }

    let raw_url = input.base_url.trim().trim_end_matches('/');
    let base_url = match provider.as_str() {
        "offline" => raw_url.to_string(),
        "ollama" => {
            let url = if raw_url.is_empty() {
                DEFAULT_OLLAMA_BASE_URL
            } else {
                raw_url
            };
            validate_http_url(url)?;
            url.to_string()
        }
        "openai_compatible" => {
            let url = if raw_url.is_empty() {
                DEFAULT_OPENAI_BASE_URL
            } else {
                raw_url
            };
            validate_http_url(url)?;
            url.to_string()
        }
        _ => unreachable!(),
    };

    let raw_model = input.model.trim();
    let model = if raw_model.is_empty() {
        match provider.as_str() {
            "offline" => "deterministic".to_string(),
            "ollama" => DEFAULT_LLM_MODEL.to_string(),
            "openai_compatible" => DEFAULT_OPENAI_MODEL.to_string(),
            _ => unreachable!(),
        }
    } else {
        raw_model.to_string()
    };

    let raw_lang = input.language.trim().to_ascii_lowercase();
    let language = if raw_lang.is_empty() {
        DEFAULT_LLM_LANGUAGE.to_string()
    } else if matches!(raw_lang.as_str(), "fr" | "en") {
        raw_lang
    } else {
        return Err(invalid_input(format!(
            "Invalid LLM language '{}' (expected 'fr' or 'en')",
            input.language.trim()
        )));
    };

    let timeout_sec = if input.timeout_sec == 0 {
        DEFAULT_LLM_TIMEOUT_SEC
    } else {
        input
            .timeout_sec
            .clamp(MIN_LLM_TIMEOUT_SEC, MAX_LLM_TIMEOUT_SEC)
    };

    Ok((provider, base_url, model, language, timeout_sec))
}

fn validate_http_url(url: &str) -> Result<(), Error> {
    if url.chars().any(char::is_whitespace) {
        return Err(invalid_input(format!(
            "Invalid base_url '{url}': URL must not contain whitespace"
        )));
    }
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| {
            invalid_input(format!(
                "Invalid base_url '{url}': must start with http:// or https://"
            ))
        })?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err(invalid_input(format!(
            "Invalid base_url '{url}': missing host"
        )));
    }
    Ok(())
}

fn normalize_language(lang: &str) -> &'static str {
    if lang.trim().eq_ignore_ascii_case("en") {
        "en"
    } else {
        "fr"
    }
}

fn is_french(lang: &str) -> bool {
    normalize_language(lang) == "fr"
}

fn normalize_openai_base_url(base_url: &str) -> String {
    let mut base = base_url.trim().trim_end_matches('/').to_string();
    for suffix in ["/chat/completions", "/models"] {
        if let Some(stripped) = base.strip_suffix(suffix) {
            base = stripped.trim_end_matches('/').to_string();
        }
    }
    while base.ends_with("/v1/v1") {
        base.truncate(base.len() - 3);
    }
    if let Some(after_scheme) = base
        .strip_prefix("https://")
        .or_else(|| base.strip_prefix("http://"))
    {
        if !after_scheme.contains('/') {
            base.push_str("/v1");
        }
    }
    base
}

fn openai_endpoint(base_url: &str, path: &str) -> String {
    let base = normalize_openai_base_url(base_url);
    format!("{base}/{}", path.trim_start_matches('/'))
}

// ---------------------------------------------------------------------------
// Visual metadata helpers (highlight squares & arrows)
// ---------------------------------------------------------------------------

fn parse_uci_endpoints(uci: Option<&str>) -> Option<(String, String)> {
    let raw = uci?.trim();
    let bytes = raw.as_bytes();
    if bytes.len() < 4 || !is_square_bytes(&bytes[0..2]) || !is_square_bytes(&bytes[2..4]) {
        return None;
    }
    let from = raw[0..2].to_ascii_lowercase();
    let to = raw[2..4].to_ascii_lowercase();
    if from == to {
        return None;
    }
    Some((from, to))
}

fn dedup_vec(items: Vec<String>, max_len: usize) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for item in items {
        if !item.is_empty() && seen.insert(item.clone()) {
            out.push(item);
            if out.len() >= max_len {
                break;
            }
        }
    }
    out
}

fn find_socratic_hint(concepts: &MoveComparisonConcepts, level: u32) -> Option<&SocraticHint> {
    concepts.socratic_hints.iter().find(|h| h.level == level)
}

fn top_delta_squares(concepts: &MoveComparisonConcepts, max_len: usize) -> Vec<String> {
    let mut sqs = Vec::new();
    for delta in &concepts.deltas {
        sqs.extend(delta.squares.iter().cloned());
    }
    if sqs.is_empty() {
        if let Some(h2) = find_socratic_hint(concepts, 2) {
            sqs.extend(h2.highlight_squares.iter().cloned());
        } else if let Some(h3) = find_socratic_hint(concepts, 3) {
            sqs.extend(h3.highlight_squares.iter().cloned());
        }
    }
    if sqs.is_empty() {
        for v in &concepts.before.vulnerabilities {
            if v.piece != "pawn" {
                sqs.push(v.square.clone());
            }
        }
    }
    dedup_vec(sqs, max_len)
}

fn build_move_arrows(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
) -> Vec<ConceptArrow> {
    let mut arrows = Vec::new();
    let best_ep = parse_uci_endpoints(input.best_uci.as_deref());
    let played_ep = parse_uci_endpoints(input.played_uci.as_deref());

    if let Some((ref bf, ref bt)) = best_ep {
        arrows.push(ConceptArrow {
            from: bf.clone(),
            to: bt.clone(),
            color: "green".to_string(),
        });
    }
    if let Some((pf, pt)) = played_ep {
        let same_as_best = best_ep
            .as_ref()
            .is_some_and(|(bf, bt)| bf == &pf && bt == &pt);
        if !same_as_best {
            arrows.push(ConceptArrow {
                from: pf,
                to: pt,
                color: "red".to_string(),
            });
        }
    }

    if arrows.is_empty() {
        if let Some(h3) = find_socratic_hint(concepts, 3) {
            for arrow in &h3.arrows {
                arrows.push(ConceptArrow {
                    from: arrow.from.clone(),
                    to: arrow.to.clone(),
                    color: arrow.color.clone(),
                });
            }
        }
    }

    arrows
}

/// Computes `highlight_squares` and `arrows` for a given mode, strictly enforcing anti-spoiler
/// visual rules (`arrows` are ALWAYS empty for `socratic_hint` levels 1 and 2; `highlight_squares`
/// are ALWAYS empty for level 1).
pub fn extract_visual_metadata(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    mode: CoachExplainMode,
) -> (Vec<String>, Vec<ConceptArrow>) {
    match mode {
        CoachExplainMode::SocraticHint(1) => (Vec::new(), Vec::new()),
        CoachExplainMode::SocraticHint(2) => {
            let mut squares = find_socratic_hint(concepts, 2)
                .map(|h| h.highlight_squares.clone())
                .unwrap_or_default();
            if squares.is_empty() {
                squares = top_delta_squares(concepts, 3);
                if let Some((bf, bt)) = parse_uci_endpoints(input.best_uci.as_deref()) {
                    if squares.contains(&bf) && squares.contains(&bt) {
                        squares.retain(|s| s != &bt);
                    }
                }
            }
            (dedup_vec(squares, 4), Vec::new())
        }
        CoachExplainMode::SocraticHint(3) => {
            let squares = find_socratic_hint(concepts, 3)
                .map(|h| h.highlight_squares.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| top_delta_squares(concepts, 4));
            let arrows = build_move_arrows(concepts, input);
            (dedup_vec(squares, 4), arrows)
        }
        CoachExplainMode::Explain | CoachExplainMode::ComparePlans => {
            let squares = top_delta_squares(concepts, 6);
            let arrows = build_move_arrows(concepts, input);
            (squares, arrows)
        }
        CoachExplainMode::SocraticHint(_) => (Vec::new(), Vec::new()),
    }
}

// ---------------------------------------------------------------------------
// Pure Rust SAN & Square Scanner + Grounding / Anti-Spoiler Validator
// ---------------------------------------------------------------------------

fn is_file(b: u8) -> bool {
    matches!(b, b'a'..=b'h')
}

fn is_rank(b: u8) -> bool {
    matches!(b, b'1'..=b'8')
}

fn is_piece_letter(b: u8) -> bool {
    matches!(b, b'K' | b'Q' | b'R' | b'B' | b'N')
}

fn is_promo_piece(b: u8) -> bool {
    matches!(b, b'Q' | b'R' | b'B' | b'N')
}

fn is_square_bytes(b: &[u8]) -> bool {
    b.len() == 2 && is_file(b[0]) && is_rank(b[1])
}

fn strip_san_annotations(s: &str) -> &str {
    s.trim_end_matches(|c| matches!(c, '!' | '?' | '+' | '#'))
}

fn normalize_san(s: &str) -> String {
    let core = strip_san_annotations(s.trim());
    match core {
        "0-0" => "O-O".to_string(),
        "0-0-0" => "O-O-O".to_string(),
        other => other.to_string(),
    }
}

fn is_castling_core(core: &str) -> bool {
    matches!(core, "O-O" | "O-O-O" | "0-0" | "0-0-0")
}

/// Parses an explicit SAN move token (excluding bare 2-char squares like `e4` without `+`/`#`).
/// Returns the cleaned token (stripping trailing `!`/`?` while keeping `+`/`#`) if valid SAN.
fn parse_explicit_san(raw: &str) -> Option<&str> {
    let cleaned = raw.trim_end_matches(|c| matches!(c, '!' | '?'));
    if cleaned.is_empty() || !cleaned.is_ascii() {
        return None;
    }

    let core = cleaned.trim_end_matches(|c| matches!(c, '+' | '#'));
    let has_check_suffix = core.len() < cleaned.len();
    if core.is_empty() {
        return None;
    }

    // 1. Castling: O-O, O-O-O, 0-0, 0-0-0 (+ optional +/#)
    if is_castling_core(core) {
        return Some(cleaned);
    }

    let bytes = core.as_bytes();

    // 2. Piece move: [KQRBN]([a-h]|[1-8]|[a-h][1-8])?x?[a-h][1-8]
    if bytes.len() >= 3 && is_piece_letter(bytes[0]) {
        let dest = &bytes[bytes.len() - 2..];
        if is_square_bytes(dest) {
            let mid = &bytes[1..bytes.len() - 2];
            let disambig = mid.strip_suffix(b"x").unwrap_or(mid);
            let valid_disambig = match disambig.len() {
                0 => true,
                1 => is_file(disambig[0]) || is_rank(disambig[0]),
                2 => is_square_bytes(disambig),
                _ => false,
            };
            if valid_disambig {
                return Some(cleaned);
            }
        }
    }

    // 3. Pawn capture: [a-h]x[a-h][1-8](=?[QRBN])?
    if bytes.len() >= 4
        && is_file(bytes[0])
        && bytes[1] == b'x'
        && is_square_bytes(&bytes[2..4])
    {
        let rest = &bytes[4..];
        let valid_rest = if rest.is_empty() {
            true
        } else if rest.len() == 2 && rest[0] == b'=' && is_promo_piece(rest[1]) {
            true
        } else {
            rest.len() == 1
                && (bytes[3] == b'1' || bytes[3] == b'8')
                && is_promo_piece(rest[0])
        };
        if valid_rest {
            return Some(cleaned);
        }
    }

    // 4. Pawn promotion without capture: [a-h][1-8]=[QRBN] or [a-h][18][QRBN]
    if bytes.len() >= 3 && is_square_bytes(&bytes[0..2]) {
        let rest = &bytes[2..];
        if rest.len() == 2 && rest[0] == b'=' && is_promo_piece(rest[1]) {
            return Some(cleaned);
        }
        if rest.len() == 1
            && (bytes[1] == b'1' || bytes[1] == b'8')
            && is_promo_piece(rest[0])
        {
            return Some(cleaned);
        }
    }

    // 5. Pawn push with explicit check/checkmate suffix: [a-h][1-8][+#]
    if has_check_suffix && is_square_bytes(bytes) {
        return Some(cleaned);
    }

    None
}

fn parse_standalone_uci(raw: &str) -> Option<&str> {
    let cleaned = raw.trim_end_matches(|c| matches!(c, '!' | '?' | '+' | '#'));
    if !cleaned.is_ascii() {
        return None;
    }
    let b = cleaned.as_bytes();
    let valid_len = b.len() == 4
        || (b.len() == 5 && matches!(b[4], b'q' | b'r' | b'b' | b'n'));
    if valid_len && is_square_bytes(&b[0..2]) && is_square_bytes(&b[2..4]) && b[0..2] != b[2..4] {
        Some(cleaned)
    } else {
        None
    }
}

fn parse_standalone_square(raw: &str) -> Option<&str> {
    let cleaned = raw.trim_end_matches(|c| matches!(c, '!' | '?'));
    if cleaned.is_ascii() && is_square_bytes(cleaned.as_bytes()) {
        Some(cleaned)
    } else {
        None
    }
}

/// Tokenizes arbitrary UTF-8 Markdown prose at word/punctuation boundaries while keeping
/// castling tokens (`O-O`, `O-O-O`, `0-0`, `0-0-0`) intact and splitting ordinary hyphenated
/// tokens (like `d4-d3` or `case-f6`) cleanly.
fn tokenize_chess_candidates(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let is_token_char =
        |c: char| c.is_alphanumeric() || matches!(c, '-' | '+' | '#' | '=' | '!' | '?');

    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_token_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            push_candidate_segment(&text[s..idx], &mut out);
        }
    }
    if let Some(s) = start {
        push_candidate_segment(&text[s..], &mut out);
    }
    out
}

fn push_candidate_segment<'a>(segment: &'a str, out: &mut Vec<&'a str>) {
    let trimmed = segment.trim_matches('-');
    if trimmed.is_empty() {
        return;
    }
    if is_castling_core(strip_san_annotations(trimmed)) {
        out.push(trimmed);
        return;
    }
    if trimmed.contains('-') {
        for part in trimmed.split('-') {
            if !part.is_empty() {
                out.push(part);
            }
        }
    } else {
        out.push(trimmed);
    }
}

fn collect_position_squares(facts: &PositionFacts, allowed: &mut BTreeSet<String>) {
    for v in &facts.vulnerabilities {
        insert_if_square(&v.square, allowed);
        for sq in &v.attackers {
            insert_if_square(sq, allowed);
        }
        for sq in &v.defenders {
            insert_if_square(sq, allowed);
        }
    }

    for motif in &facts.tactical_motifs {
        match motif {
            TacticalMotif::AbsolutePin {
                pinner_square,
                pinned_square,
                target_square,
                ..
            }
            | TacticalMotif::RelativePin {
                pinner_square,
                pinned_square,
                target_square,
                ..
            } => {
                insert_if_square(pinner_square, allowed);
                insert_if_square(pinned_square, allowed);
                insert_if_square(target_square, allowed);
            }
            TacticalMotif::Fork {
                attacker_square,
                target_squares,
                ..
            } => {
                insert_if_square(attacker_square, allowed);
                for sq in target_squares {
                    insert_if_square(sq, allowed);
                }
            }
            TacticalMotif::OverloadedDefender {
                defender_square,
                defended_squares,
                ..
            } => {
                insert_if_square(defender_square, allowed);
                for sq in defended_squares {
                    insert_if_square(sq, allowed);
                }
            }
        }
    }

    insert_if_square(&facts.king_safety.white.king_square, allowed);
    insert_if_square(&facts.king_safety.black.king_square, allowed);

    for ps in [&facts.pawn_structure.white, &facts.pawn_structure.black] {
        for sq in ps
            .isolated_pawns
            .iter()
            .chain(ps.doubled_pawns.iter())
            .chain(ps.passed_pawns.iter())
        {
            insert_if_square(sq, allowed);
        }
    }

    for act in [&facts.activity.white, &facts.activity.black] {
        for sq in act
            .undeveloped_minors
            .iter()
            .chain(act.rooks_on_open_files.iter())
            .chain(act.rooks_on_semi_open_files.iter())
            .chain(act.rooks_on_seventh.iter())
        {
            insert_if_square(sq, allowed);
        }
    }
}

fn insert_if_square(s: &str, allowed: &mut BTreeSet<String>) {
    let trimmed = s.trim();
    if trimmed.is_ascii() && is_square_bytes(trimmed.as_bytes()) {
        allowed.insert(trimmed.to_string());
    }
}

fn insert_uci_squares(uci: Option<&str>, allowed: &mut BTreeSet<String>) {
    if let Some((from, to)) = parse_uci_endpoints(uci) {
        allowed.insert(from);
        allowed.insert(to);
    }
}

fn extract_san_squares(san: &str, allowed: &mut BTreeSet<String>) {
    let core = strip_san_annotations(san.trim());
    let bytes = core.as_bytes();
    for win in bytes.windows(2) {
        if is_square_bytes(win) {
            if let Ok(sq) = std::str::from_utf8(win) {
                allowed.insert(sq.to_string());
            }
        }
    }
}

fn build_allowlists(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut san_allow = BTreeSet::new();
    let mut sq_allow = BTreeSet::new();

    if let Some(ref ps) = concepts.played_san {
        san_allow.insert(normalize_san(ps));
        extract_san_squares(ps, &mut sq_allow);
    }
    if let Some(ref bs) = concepts.best_san {
        san_allow.insert(normalize_san(bs));
        extract_san_squares(bs, &mut sq_allow);
    }
    if let Some(ref pv) = concepts.pv_outcome {
        for mv in &pv.pv_san {
            san_allow.insert(normalize_san(mv));
            extract_san_squares(mv, &mut sq_allow);
        }
    }
    if let Some(ref refut) = concepts.refutation_outcome {
        for mv in &refut.pv_san {
            san_allow.insert(normalize_san(mv));
            extract_san_squares(mv, &mut sq_allow);
        }
    }
    if let Some(ref threat) = concepts.threat_outcome {
        for mv in &threat.pv_san {
            san_allow.insert(normalize_san(mv));
            extract_san_squares(mv, &mut sq_allow);
        }
    }

    insert_uci_squares(input.played_uci.as_deref(), &mut sq_allow);
    insert_uci_squares(input.best_uci.as_deref(), &mut sq_allow);
    for uci in &input.best_pv_uci {
        insert_uci_squares(Some(uci.as_str()), &mut sq_allow);
    }
    for uci in &input.refutation_pv_uci {
        insert_uci_squares(Some(uci.as_str()), &mut sq_allow);
    }
    for uci in &input.null_move_threat_uci {
        insert_uci_squares(Some(uci.as_str()), &mut sq_allow);
    }

    for delta in &concepts.deltas {
        for sq in &delta.squares {
            insert_if_square(sq, &mut sq_allow);
        }
    }

    for hint in &concepts.socratic_hints {
        for sq in &hint.highlight_squares {
            insert_if_square(sq, &mut sq_allow);
        }
        for arrow in &hint.arrows {
            insert_if_square(&arrow.from, &mut sq_allow);
            insert_if_square(&arrow.to, &mut sq_allow);
        }
    }

    collect_position_squares(&concepts.before, &mut sq_allow);
    if let Some(ref ap) = concepts.after_played {
        collect_position_squares(ap, &mut sq_allow);
    }
    if let Some(ref ab) = concepts.after_best {
        collect_position_squares(ab, &mut sq_allow);
    }

    (san_allow, sq_allow)
}

fn push_unique(list: &mut Vec<String>, item: String) {
    if !list.contains(&item) {
        list.push(item);
    }
}

/// Validates an explanation against the symbolic concept dossier and Socratic anti-spoiler rules
/// using pure Rust lexical scanning (zero `regex` dependency).
pub fn verify_grounding(
    text: &str,
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    mode: CoachExplainMode,
) -> GroundingReport {
    let (san_allow, sq_allow) = build_allowlists(concepts, input);
    let best_san_norm = concepts.best_san.as_deref().map(normalize_san);
    let best_uci_norm = input
        .best_uci
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let first_pv_norm = concepts
        .pv_outcome
        .as_ref()
        .and_then(|pv| pv.pv_san.first())
        .map(|s| normalize_san(s));

    let mut report = GroundingReport::default();

    for token in tokenize_chess_candidates(text) {
        if let Some(san) = parse_explicit_san(token) {
            let norm = normalize_san(san);

            if !san_allow.contains(&norm) {
                push_unique(
                    &mut report.blocking_violations,
                    format!("ungrounded_move:{san}"),
                );
            }

            let is_best = best_san_norm.as_deref() == Some(norm.as_str())
                || first_pv_norm.as_deref() == Some(norm.as_str());

            match mode {
                CoachExplainMode::SocraticHint(1) => {
                    // Level 1 forbids `best_san`, PV moves, and any explicit coordinate inside a move.
                    let contains_square = norm
                        .as_bytes()
                        .windows(2)
                        .any(is_square_bytes);
                    if is_best || contains_square {
                        push_unique(
                            &mut report.blocking_violations,
                            "spoiler_level_1".to_string(),
                        );
                    }
                }
                CoachExplainMode::SocraticHint(2) => {
                    if is_best {
                        push_unique(
                            &mut report.blocking_violations,
                            "spoiler_level_2".to_string(),
                        );
                    }
                }
                _ => {}
            }
            continue;
        }

        if let Some(uci) = parse_standalone_uci(token) {
            let uci_lower = uci.to_ascii_lowercase();
            let from_sq = &uci_lower[0..2];
            let to_sq = &uci_lower[2..4];

            if !sq_allow.contains(from_sq) {
                push_unique(&mut report.warnings, format!("ungrounded_square:{from_sq}"));
            }
            if !sq_allow.contains(to_sq) {
                push_unique(&mut report.warnings, format!("ungrounded_square:{to_sq}"));
            }

            match mode {
                CoachExplainMode::SocraticHint(1) => {
                    push_unique(
                        &mut report.blocking_violations,
                        "spoiler_level_1".to_string(),
                    );
                }
                CoachExplainMode::SocraticHint(2) => {
                    if best_uci_norm.as_deref() == Some(uci_lower.as_str()) {
                        push_unique(
                            &mut report.blocking_violations,
                            "spoiler_level_2".to_string(),
                        );
                    }
                }
                _ => {}
            }
            continue;
        }

        if let Some(sq) = parse_standalone_square(token) {
            match mode {
                CoachExplainMode::SocraticHint(1) => {
                    push_unique(
                        &mut report.blocking_violations,
                        "spoiler_level_1".to_string(),
                    );
                }
                CoachExplainMode::SocraticHint(2) => {
                    let is_best_pawn_push = best_san_norm.as_deref() == Some(sq)
                        || first_pv_norm.as_deref() == Some(sq);
                    if is_best_pawn_push {
                        push_unique(
                            &mut report.blocking_violations,
                            "spoiler_level_2".to_string(),
                        );
                    }
                    if !sq_allow.contains(sq) {
                        push_unique(&mut report.warnings, format!("ungrounded_square:{sq}"));
                    }
                }
                _ => {
                    if !sq_allow.contains(sq) {
                        push_unique(&mut report.warnings, format!("ungrounded_square:{sq}"));
                    }
                }
            }
        }
    }

    report
}

// ---------------------------------------------------------------------------
// Deterministic Offline Explanation Generator (FR / EN)
// ---------------------------------------------------------------------------

fn format_cp(cp: i32) -> String {
    let pawns = cp as f64 / 100.0;
    if cp > 0 {
        format!("+{pawns:.2}")
    } else {
        format!("{pawns:.2}")
    }
}

fn primary_theme(concepts: &MoveComparisonConcepts) -> &str {
    concepts
        .socratic_hints
        .first()
        .map(|h| h.theme.as_str())
        .unwrap_or("positional_plan")
}

fn render_delta_line(delta: &ConceptDelta, best_san: Option<&str>, fr: bool) -> String {
    let sqs = delta.squares.join(", ");
    let best_label = best_san.unwrap_or(if fr { "le meilleur coup" } else { "the best move" });

    match delta.code.as_str() {
        "new_vulnerable_piece" => {
            if fr {
                format!("Le coup joué laisse une pièce vulnérable sur {sqs}.")
            } else {
                format!("The played move leaves a vulnerable piece around {sqs}.")
            }
        }
        "threat_neutralized_by_best" => {
            if fr {
                format!("{best_label} neutralise la menace autour de {sqs}.")
            } else {
                format!("{best_label} neutralizes the threat around {sqs}.")
            }
        }
        "best_creates_target" => {
            if fr {
                format!("{best_label} crée une cible adverse sur {sqs}.")
            } else {
                format!("{best_label} creates an opponent target around {sqs}.")
            }
        }
        "allows_absolute_pin" => {
            if fr {
                format!("Le coup joué autorise un clouage absolu ({sqs}).")
            } else {
                format!("The played move allows an absolute pin ({sqs}).")
            }
        }
        "allows_relative_pin" => {
            if fr {
                format!("Le coup joué autorise un clouage relatif ({sqs}).")
            } else {
                format!("The played move allows a relative pin ({sqs}).")
            }
        }
        "allows_fork" => {
            if fr {
                format!("Le coup joué permet une fourchette adverse ({sqs}).")
            } else {
                format!("The played move allows an opponent fork ({sqs}).")
            }
        }
        "creates_overloaded_defender" => {
            if fr {
                format!("Le coup joué surcharge un défenseur ({sqs}).")
            } else {
                format!("The played move creates an overloaded defender ({sqs}).")
            }
        }
        "best_creates_absolute_pin" => {
            if fr {
                format!("{best_label} exploite un clouage absolu ({sqs}).")
            } else {
                format!("{best_label} creates an absolute pin ({sqs}).")
            }
        }
        "best_creates_relative_pin" => {
            if fr {
                format!("{best_label} crée un clouage relatif ({sqs}).")
            } else {
                format!("{best_label} creates a relative pin ({sqs}).")
            }
        }
        "best_creates_fork" => {
            if fr {
                format!("{best_label} crée une fourchette tactique ({sqs}).")
            } else {
                format!("{best_label} creates a tactical fork ({sqs}).")
            }
        }
        "best_overloads_defender" => {
            if fr {
                format!("{best_label} surcharge un défenseur adverse ({sqs}).")
            } else {
                format!("{best_label} overloads an opponent defender ({sqs}).")
            }
        }
        "played_allows_mate" => {
            if fr {
                format!("Le coup joué expose le roi sur {sqs} à un mat forcé.")
            } else {
                format!("The played move exposes the king on {sqs} to a forced checkmate.")
            }
        }
        "king_shield_weakened" => {
            if fr {
                format!("Le coup joué affaiblit le bouclier de pions devant le roi ({sqs}).")
            } else {
                format!("The played move weakens the pawn shield around the king ({sqs}).")
            }
        }
        "king_file_opened" => {
            if fr {
                format!("Le coup joué ouvre une colonne dangereuse près du roi ({sqs}).")
            } else {
                format!("The played move opens a dangerous file near the king ({sqs}).")
            }
        }
        "king_ring_pressure_increased" => {
            if fr {
                format!("Le coup joué augmente la pression adverse autour du roi ({sqs}).")
            } else {
                format!("The played move increases attacking pressure around the king ({sqs}).")
            }
        }
        "best_castles_king" => {
            if fr {
                format!("{best_label} met le roi à l'abri sur {sqs}.")
            } else {
                format!("{best_label} castles the king to safety on {sqs}.")
            }
        }
        "best_reduces_king_pressure" => {
            if fr {
                format!("{best_label} réduit la pression autour du roi sur {sqs}.")
            } else {
                format!("{best_label} reduces attacking pressure around the king on {sqs}.")
            }
        }
        "best_attacks_enemy_king" => {
            if fr {
                format!("{best_label} accentue l'attaque contre le roi adverse ({sqs}).")
            } else {
                format!("{best_label} increases pressure on the enemy king ({sqs}).")
            }
        }
        "structure_weakened_isolated" => {
            if fr {
                format!("Le coup joué crée un pion isolé sur {sqs}.")
            } else {
                format!("The played move creates an isolated pawn on {sqs}.")
            }
        }
        "structure_weakened_doubled" => {
            if fr {
                format!("Le coup joué crée des pions doublés sur {sqs}.")
            } else {
                format!("The played move creates doubled pawns on {sqs}.")
            }
        }
        "best_creates_passed_pawn" => {
            if fr {
                format!("{best_label} crée un pion passé sur {sqs}.")
            } else {
                format!("{best_label} creates a passed pawn on {sqs}.")
            }
        }
        "best_develops_minor" => {
            if fr {
                format!("{best_label} améliore le développement ({sqs}).")
            } else {
                format!("{best_label} develops a minor piece ({sqs}).")
            }
        }
        "best_rook_to_seventh" => {
            if fr {
                format!("{best_label} active une tour sur la 7e rangée ({sqs}).")
            } else {
                format!("{best_label} places a rook on the 7th rank ({sqs}).")
            }
        }
        "best_rook_open_file" => {
            if fr {
                format!("{best_label} place une tour sur une colonne ouverte ({sqs}).")
            } else {
                format!("{best_label} activates a rook on an open file ({sqs}).")
            }
        }
        "best_forces_checkmate" => {
            if fr {
                format!("{best_label} force le mat.")
            } else {
                format!("{best_label} forces checkmate.")
            }
        }
        "best_wins_material" => {
            if fr {
                format!("{best_label} permet un gain matériel autour de {sqs}.")
            } else {
                format!("{best_label} wins concrete material around {sqs}.")
            }
        }
        _ => {
            if sqs.is_empty() {
                if fr {
                    "Différence clé entre le coup joué et la meilleure continuation.".to_string()
                } else {
                    "Key concrete difference between the played move and the best continuation."
                        .to_string()
                }
            } else if fr {
                format!("Point critique autour de {sqs}.")
            } else {
                format!("Critical factor around {sqs}.")
            }
        }
    }
}

fn takeaway_rule_for_theme(theme: &str, fr: bool) -> &'static str {
    match (theme, fr) {
        ("checkmate_threat", true) => {
            "Avant tout coup, vérifiez en priorité la sécurité des rois et les réseaux de mat."
        }
        ("checkmate_threat", false) => {
            "Always check king safety and forcing mating nets before committing to a move."
        }
        ("piece_safety", true) => {
            "Contrôlez les pièces non défendues et les surcharges avant de valider votre coup."
        }
        ("piece_safety", false) => {
            "Audit undefended pieces and loose defenders before finalizing your move."
        }
        ("prophylaxis", true) => {
            "Identifiez toujours la menace concrète de l'adversaire avant de lancer votre propre plan."
        }
        ("prophylaxis", false) => {
            "Always identify your opponent's concrete threat before pushing your own plan."
        }
        ("tactics", true) => {
            "Examinez systématiquement les coups forcés (échecs, prises, menaces) et les motifs tactiques."
        }
        ("tactics", false) => {
            "Scan forcing moves (checks, captures, threats) and tactical motifs on every turn."
        }
        ("king_safety", true) => {
            "Protégez la structure devant votre roi et évitez d'ouvrir des lignes vers lui sans compensation."
        }
        ("king_safety", false) => {
            "Preserve your king's pawn shelter and avoid opening lines toward your king without compensation."
        }
        ("pawn_structure", true) => {
            "Chaque mouvement de pion est permanent : évaluez les faiblesses et pions passés à long terme."
        }
        ("pawn_structure", false) => {
            "Pawn moves are permanent: evaluate long-term weaknesses and passed-pawn potential."
        }
        ("endgame_technique", true) => {
            "En finale, privilégiez l'activité du roi, la coordination des pièces et les pions passés."
        }
        ("endgame_technique", false) => {
            "In endgames, prioritize king activity, piece coordination, and passed pawns."
        }
        ("development", true) => {
            "Dans l'ouverture, développez vos pièces harmonieusement, contrôlez le centre et mettez le roi à l'abri."
        }
        ("development", false) => {
            "In the opening, develop harmoniously, contest the center, and get your king to safety."
        }
        (_, true) => {
            "Comparez vos coups candidats selon l'activité des pièces, la sécurité du roi et les ressources adverses."
        }
        (_, false) => {
            "Compare candidate moves by piece activity, king safety, and opponent counterplay."
        }
    }
}

fn socratic_level1_text(theme: &str, phase: &str, fr: bool) -> String {
    let lead = match (theme, fr) {
        ("checkmate_threat", true) => {
            "Regardez d'abord la sécurité des rois : existe-t-il une menace directe ou un réseau de mat à anticiper ou exploiter ?"
        }
        ("checkmate_threat", false) => {
            "Start by evaluating king safety: is there a direct mating net to prevent or exploit?"
        }
        ("piece_safety", true) => {
            "Vérifiez la sécurité de toutes vos pièces avant de jouer : une pièce risque-t-elle de rester sans défense ou sous-protégée ?"
        }
        ("piece_safety", false) => {
            "Audit every piece's defense before committing: could a piece be left hanging or under-defended?"
        }
        ("prophylaxis", true) => {
            "Avant d'exécuter votre propre idée, quelle est la menace immédiate de votre adversaire et comment la neutraliser proprement ?"
        }
        ("prophylaxis", false) => {
            "Before pursuing your own plan, what is your opponent's immediate threat and how can you neutralize it cleanly?"
        }
        ("tactics", true) => {
            "Cherchez les motifs tactiques concrets dans la position : pièces non protégées, clouages, fourchettes ou défenseurs surchargés."
        }
        ("tactics", false) => {
            "Scan the position for concrete tactical motifs: undefended pieces, pins, forks, or overloaded defenders."
        }
        ("king_safety", true) => {
            "Évaluez l'impact de votre coup sur l'abri du roi, les colonnes ouvertes et la pression autour du roi."
        }
        ("king_safety", false) => {
            "Assess how your candidate move affects king shelter, open lines, and attacking pressure near the king."
        }
        ("pawn_structure", true) => {
            "Réfléchissez aux conséquences durables sur la structure de pions : évitez les faiblesses inutiles ou cherchez à créer un atout structurel."
        }
        ("pawn_structure", false) => {
            "Consider the lasting pawn-structure consequences: avoid creating weak pawns or look for a structural asset."
        }
        ("endgame_technique", true) => {
            "Dans cette finale, comment maximiser l'activité de vos pièces et la qualité de votre structure de pions ?"
        }
        ("endgame_technique", false) => {
            "In this endgame, how can you maximize piece activity, king participation, and pawn structure?"
        }
        ("development", true) => {
            "Pensez aux principes d'ouverture : quelles pièces restent passives et comment coordonner votre développement en gardant le roi en sécurité ?"
        }
        ("development", false) => {
            "Focus on opening priorities: which pieces still need development and how can you improve coordination safely?"
        }
        (_, true) => {
            "Comparez vos coups candidats en observant la coordination des pièces, les faiblesses et le contre-jeu adverse."
        }
        (_, false) => {
            "Compare your candidate moves by looking at piece coordination, weaknesses, and opponent counterplay."
        }
    };

    let phase_note = match (phase, fr) {
        ("opening", true) => "Phase : ouverture.",
        ("middlegame", true) => "Phase : milieu de jeu.",
        ("endgame", true) => "Phase : finale.",
        ("opening", false) => "Phase: opening.",
        ("middlegame", false) => "Phase: middlegame.",
        ("endgame", false) => "Phase: endgame.",
        (_, true) => "Prenez le temps d'évaluer la position globale.",
        (_, false) => "Take a moment to assess the whole position.",
    };

    if fr {
        format!("**Indice 1 (Orientation)**\n\n{lead}\n\n_{phase_note}_")
    } else {
        format!("**Hint 1 (Orientation)**\n\n{lead}\n\n_{phase_note}_")
    }
}

fn socratic_level2_text(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    fr: bool,
) -> String {
    let best_san_norm = concepts.best_san.as_deref().map(normalize_san);
    let first_pv_norm = concepts
        .pv_outcome
        .as_ref()
        .and_then(|pv| pv.pv_san.first())
        .map(|s| normalize_san(s));

    let (raw_squares, _) =
        extract_visual_metadata(concepts, input, CoachExplainMode::SocraticHint(2));

    // Never emit a square token if it happens to equal a pawn-push `best_san`.
    let safe_squares: Vec<String> = raw_squares
        .into_iter()
        .filter(|sq| {
            best_san_norm.as_deref() != Some(sq.as_str())
                && first_pv_norm.as_deref() != Some(sq.as_str())
        })
        .collect();

    let has_blunder_delta = concepts
        .deltas
        .iter()
        .any(|d| d.polarity == "blunder_consequence");
    let theme = primary_theme(concepts);

    if safe_squares.is_empty() {
        let base = takeaway_rule_for_theme(theme, fr);
        return if fr {
            format!(
                "**Indice 2 (Zone critique)**\n\nConcentrez-vous sur la pièce ou la faiblesse principale de la position avant de calculer votre coup.\n\n{base}"
            )
        } else {
            format!(
                "**Hint 2 (Focus Area)**\n\nFocus on the key piece or vulnerability in the position before choosing your move.\n\n{base}"
            )
        };
    }

    let sq_list = safe_squares.join(", ");
    let focus_question = match (has_blunder_delta, theme, fr) {
        (true, _, true) => format!(
            "Regardez attentivement la zone autour de **{sq_list}** : quel problème concret apparaît si vous négligez ce secteur ?"
        ),
        (true, _, false) => format!(
            "Look closely around **{sq_list}**: what concrete problem arises if you neglect this area?"
        ),
        (false, "tactics" | "checkmate_threat", true) => format!(
            "Observez les pièces et cibles autour de **{sq_list}** : quelle ressource tactique précise s'y cache ?"
        ),
        (false, "tactics" | "checkmate_threat", false) => format!(
            "Inspect the pieces and targets around **{sq_list}**: what concrete tactical resource is available here?"
        ),
        (false, _, true) => format!(
            "Concentrez votre attention sur **{sq_list}** : comment améliorer votre position ou neutraliser la menace dans ce secteur ?"
        ),
        (false, _, false) => format!(
            "Focus your attention on **{sq_list}**: how can you improve your position or neutralize the threat in this sector?"
        ),
    };

    if fr {
        format!("**Indice 2 (Zone clé)**\n\n{focus_question}")
    } else {
        format!("**Hint 2 (Key Area)**\n\n{focus_question}")
    }
}

fn socratic_level3_text(concepts: &MoveComparisonConcepts, fr: bool) -> String {
    let best_san = concepts.best_san.as_deref();
    let played_san = concepts.played_san.as_deref();
    let mut lines = Vec::new();

    if fr {
        lines.push("**Indice 3 (Plan et solution)**".to_string());
        match (best_san, played_san) {
            (Some(b), Some(p)) if normalize_san(b) != normalize_san(p) => {
                lines.push(format!("Le coup recommandé est **{b}** plutôt que **{p}**."));
            }
            (Some(b), _) => {
                lines.push(format!("Le coup recommandé est **{b}**."));
            }
            (None, Some(p)) => {
                lines.push(format!("Évaluez attentivement les conséquences de **{p}**."));
            }
            (None, None) => {
                lines.push("Concentrez-vous sur la coordination des pièces et les menaces actives.".to_string());
            }
        }
    } else {
        lines.push("**Hint 3 (Plan & Solution)**".to_string());
        match (best_san, played_san) {
            (Some(b), Some(p)) if normalize_san(b) != normalize_san(p) => {
                lines.push(format!("The recommended move is **{b}** instead of **{p}**."));
            }
            (Some(b), _) => {
                lines.push(format!("The recommended move is **{b}**."));
            }
            (None, Some(p)) => {
                lines.push(format!("Evaluate the concrete consequences of **{p}** carefully."));
            }
            (None, None) => {
                lines.push("Focus on active piece coordination and addressing concrete threats.".to_string());
            }
        }
    }

    for delta in concepts.deltas.iter().take(2) {
        lines.push(format!("- {}", render_delta_line(delta, best_san, fr)));
    }

    if let Some(ref pv) = concepts.pv_outcome {
        if !pv.pv_san.is_empty() {
            let pv_str = pv.pv_san.join(" ");
            if pv.ends_in_checkmate {
                if fr {
                    lines.push(format!("- Suite principale vers le mat : `{pv_str}`."));
                } else {
                    lines.push(format!("- Main mating line: `{pv_str}`."));
                }
            } else if pv.material_delta_for_mover >= 2 {
                if fr {
                    lines.push(format!(
                        "- Suite principale (`{pv_str}`) : gain matériel net de +{} points.",
                        pv.material_delta_for_mover
                    ));
                } else {
                    lines.push(format!(
                        "- Main line (`{pv_str}`): nets +{} points of material.",
                        pv.material_delta_for_mover
                    ));
                }
            } else if fr {
                lines.push(format!("- Suite principale : `{pv_str}`."));
            } else {
                lines.push(format!("- Main continuation: `{pv_str}`."));
            }
        }
    }

    if let Some(ref refut) = concepts.refutation_outcome {
        if !refut.pv_san.is_empty() {
            let refut_str = refut.pv_san.join(" ");
            if refut.ends_in_checkmate {
                lines.push(if fr {
                    format!("- Réfutation adverse forçant le mat : `{refut_str}`.")
                } else {
                    format!("- Opponent refutation forcing checkmate: `{refut_str}`.")
                });
            } else if refut.material_delta_for_mover >= 2 {
                lines.push(if fr {
                    format!(
                        "- Réfutation adverse (`{refut_str}`) : perte matérielle de {} points.",
                        refut.material_delta_for_mover
                    )
                } else {
                    format!(
                        "- Opponent refutation (`{refut_str}`): loses {} points of material.",
                        refut.material_delta_for_mover
                    )
                });
            } else {
                lines.push(if fr {
                    format!("- Réfutation adverse : `{refut_str}`.")
                } else {
                    format!("- Opponent refutation: `{refut_str}`.")
                });
            }
        }
    }

    if let Some(ref threat) = concepts.threat_outcome {
        if !threat.pv_san.is_empty() {
            let threat_str = threat.pv_san.join(" ");
            if threat.ends_in_checkmate {
                lines.push(if fr {
                    format!("- Menace adverse directe (mat) : `{threat_str}`.")
                } else {
                    format!("- Direct opponent threat (checkmate): `{threat_str}`.")
                });
            } else if threat.material_delta_for_mover >= 2 {
                lines.push(if fr {
                    format!(
                        "- Menace adverse directe (`{threat_str}`) : gain adverse potentiel de +{} points.",
                        threat.material_delta_for_mover
                    )
                } else {
                    format!(
                        "- Direct opponent threat (`{threat_str}`): threatens +{} points of material.",
                        threat.material_delta_for_mover
                    )
                });
            } else {
                lines.push(if fr {
                    format!("- Menace adverse à anticiper : `{threat_str}`.")
                } else {
                    format!("- Opponent threat to anticipate: `{threat_str}`.")
                });
            }
        }
    }

    lines.push(takeaway_rule_for_theme(primary_theme(concepts), fr).to_string());
    lines.join("\n\n")
}

fn render_explain_offline(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    fr: bool,
) -> String {
    let best_san = concepts.best_san.as_deref();
    let played_san = concepts.played_san.as_deref();
    let same_move = matches!((played_san, best_san), (Some(p), Some(b)) if normalize_san(p) == normalize_san(b));

    let blunder_deltas: Vec<&ConceptDelta> = concepts
        .deltas
        .iter()
        .filter(|d| d.polarity == "blunder_consequence")
        .take(3)
        .collect();
    let best_deltas: Vec<&ConceptDelta> = concepts
        .deltas
        .iter()
        .filter(|d| d.polarity != "blunder_consequence")
        .take(3)
        .collect();

    let eval_note = match (input.eval_before_cp, input.eval_after_cp) {
        (Some(eb), Some(ea)) => {
            if fr {
                format!(
                    " (évaluation : {} -> {})",
                    format_cp(eb),
                    format_cp(ea)
                )
            } else {
                format!(" (eval: {} -> {})", format_cp(eb), format_cp(ea))
            }
        }
        _ => String::new(),
    };

    let mut sections = Vec::new();

    // Section 1: What is wrong with the played move
    let mut s1 = Vec::new();
    s1.push(if fr {
        "### 1. Problème du coup joué".to_string()
    } else {
        "### 1. What went wrong with the played move".to_string()
    });

    if same_move {
        if let Some(p) = played_san {
            s1.push(if fr {
                format!("Le coup **{p}** correspond déjà au meilleur coup de la position{eval_note}.")
            } else {
                format!("**{p}** already matches the best move in this position{eval_note}.")
            });
        }
    } else if let Some(p) = played_san {
        s1.push(if fr {
            format!("Le coup **{p}** cède un avantage important{eval_note}.")
        } else {
            format!("**{p}** gives away significant ground{eval_note}.")
        });
    } else {
        s1.push(if fr {
            "Analyse des points sensibles de la position actuelle.".to_string()
        } else {
            "Summary of the key vulnerabilities in the current position.".to_string()
        });
    }

    if blunder_deltas.is_empty() {
        let mover_vulns: Vec<String> = concepts
            .before
            .vulnerabilities
            .iter()
            .filter(|v| v.color == concepts.side_to_move && v.piece != "pawn")
            .take(2)
            .map(|v| v.square.clone())
            .collect();
        if !mover_vulns.is_empty() {
            let sqs = mover_vulns.join(", ");
            s1.push(if fr {
                format!("- Pièce(s) sous pression autour de {sqs}.")
            } else {
                format!("- Piece(s) under pressure around {sqs}.")
            });
        } else if !same_move {
            s1.push(if fr {
                "- Ce coup laisse passer une continuation plus active et précise.".to_string()
            } else {
                "- This move misses a more active and accurate continuation.".to_string()
            });
        }
    } else {
        for delta in blunder_deltas {
            s1.push(format!("- {}", render_delta_line(delta, best_san, fr)));
        }
    }

    if !same_move {
        if let Some(ref refut) = concepts.refutation_outcome {
            if !refut.pv_san.is_empty() {
                let refut_str = refut.pv_san.join(" ");
                if refut.ends_in_checkmate {
                    s1.push(if fr {
                        format!("- Réfutation concrète forçant le mat : `{refut_str}`.")
                    } else {
                        format!("- Concrete refutation forcing checkmate: `{refut_str}`.")
                    });
                } else if refut.material_delta_for_mover >= 2 {
                    s1.push(if fr {
                        format!(
                            "- Réfutation concrète : `{refut_str}` (l'adversaire gagne +{} points de matériel).",
                            refut.material_delta_for_mover
                        )
                    } else {
                        format!(
                            "- Concrete refutation: `{refut_str}` (opponent wins +{} points of material).",
                            refut.material_delta_for_mover
                        )
                    });
                } else {
                    s1.push(if fr {
                        format!("- Réfutation principale de l'adversaire : `{refut_str}`.")
                    } else {
                        format!("- Opponent's main refutation: `{refut_str}`.")
                    });
                }
            }
        }
    }

    if let Some(ref threat) = concepts.threat_outcome {
        if !threat.pv_san.is_empty() {
            let threat_str = threat.pv_san.join(" ");
            if threat.ends_in_checkmate {
                s1.push(if fr {
                    format!("- Menace adverse directe (mat) : `{threat_str}`.")
                } else {
                    format!("- Direct opponent threat (checkmate): `{threat_str}`.")
                });
            } else if threat.material_delta_for_mover >= 2 {
                s1.push(if fr {
                    format!(
                        "- Menace adverse directe : `{threat_str}` (+{} points de matériel pour l'adversaire).",
                        threat.material_delta_for_mover
                    )
                } else {
                    format!(
                        "- Direct opponent threat: `{threat_str}` (+{} points of material for the opponent).",
                        threat.material_delta_for_mover
                    )
                });
            } else {
                s1.push(if fr {
                    format!("- Menace adverse à anticiper : `{threat_str}`.")
                } else {
                    format!("- Opponent threat to anticipate: `{threat_str}`.")
                });
            }
        }
    }
    sections.push(s1.join("\n"));

    // Section 2: Why the best move works
    let mut s2 = Vec::new();
    s2.push(if fr {
        "### 2. Pourquoi le meilleur coup fonctionne".to_string()
    } else {
        "### 2. Why the best move works".to_string()
    });

    if let Some(b) = best_san {
        s2.push(if fr {
            format!("**{b}** répond directement aux exigences de la position.")
        } else {
            format!("**{b}** directly addresses the demands of the position.")
        });
    }

    for delta in &best_deltas {
        s2.push(format!("- {}", render_delta_line(delta, best_san, fr)));
    }

    if let Some(ref pv) = concepts.pv_outcome {
        if !pv.pv_san.is_empty() {
            let pv_str = pv.pv_san.join(" ");
            if pv.ends_in_checkmate {
                s2.push(if fr {
                    format!("- Suite gagnante forçant le mat : `{pv_str}`.")
                } else {
                    format!("- Winning line forcing checkmate: `{pv_str}`.")
                });
            } else if pv.material_delta_for_mover >= 2 {
                s2.push(if fr {
                    format!(
                        "- La variante `{pv_str}` gagne +{} points de matériel.",
                        pv.material_delta_for_mover
                    )
                } else {
                    format!(
                        "- The line `{pv_str}` wins +{} points of material.",
                        pv.material_delta_for_mover
                    )
                });
            } else {
                s2.push(if fr {
                    format!("- Continuation principale : `{pv_str}`.")
                } else {
                    format!("- Principal continuation: `{pv_str}`.")
                });
            }
        }
    } else if best_deltas.is_empty() {
        s2.push(if fr {
            "- Il maintient une meilleure coordination des pièces et limite le contre-jeu adverse."
                .to_string()
        } else {
            "- It preserves better piece coordination and restricts opponent counterplay.".to_string()
        });
    }
    sections.push(s2.join("\n"));

    // Section 3: Takeaway rule
    let rule = takeaway_rule_for_theme(primary_theme(concepts), fr);
    let s3 = if fr {
        format!("### 3. Règle à retenir\n{rule}")
    } else {
        format!("### 3. Takeaway rule\n{rule}")
    };
    sections.push(s3);

    sections.join("\n\n")
}

fn render_compare_plans_offline(concepts: &MoveComparisonConcepts, fr: bool) -> String {
    let best_san = concepts.best_san.as_deref();
    let played_san = concepts.played_san.as_deref();
    let is_white = concepts.side_to_move == "white";

    let mut sections = Vec::new();

    if fr {
        let header = match (played_san, best_san) {
            (Some(p), Some(b)) => format!("### Comparaison des plans : {p} vs {b}"),
            (None, Some(b)) => format!("### Plan stratégique autour de {b}"),
            (Some(p), None) => format!("### Plan stratégique après {p}"),
            (None, None) => "### Comparaison stratégique de la position".to_string(),
        };
        sections.push(header);
    } else {
        let header = match (played_san, best_san) {
            (Some(p), Some(b)) => format!("### Plan comparison: {p} vs {b}"),
            (None, Some(b)) => format!("### Strategic plan around {b}"),
            (Some(p), None) => format!("### Strategic plan after {p}"),
            (None, None) => "### Strategic position comparison".to_string(),
        };
        sections.push(header);
    }

    // King safety
    let ks_before = if is_white {
        &concepts.before.king_safety.white
    } else {
        &concepts.before.king_safety.black
    };
    let ks_played = concepts.after_played.as_ref().map(|ap| {
        if is_white {
            &ap.king_safety.white
        } else {
            &ap.king_safety.black
        }
    });
    let ks_best = concepts.after_best.as_ref().map(|ab| {
        if is_white {
            &ab.king_safety.white
        } else {
            &ab.king_safety.black
        }
    });

    let ks_line = match (ks_played, ks_best) {
        (Some(kp), Some(kb)) => {
            if fr {
                format!(
                    "- **Sécurité du roi** : après le coup joué (roi en {}, bouclier {}, attaquants {}), alors que la meilleure suite garde le roi en {} (bouclier {}, attaquants {}).",
                    kp.king_square,
                    kp.pawn_shield_count,
                    kp.ring_attackers_count,
                    kb.king_square,
                    kb.pawn_shield_count,
                    kb.ring_attackers_count
                )
            } else {
                format!(
                    "- **King safety**: after the played move (king on {}, shield {}, ring attackers {}), whereas the best line keeps the king on {} (shield {}, ring attackers {}).",
                    kp.king_square,
                    kp.pawn_shield_count,
                    kp.ring_attackers_count,
                    kb.king_square,
                    kb.pawn_shield_count,
                    kb.ring_attackers_count
                )
            }
        }
        _ => {
            if fr {
                format!(
                    "- **Sécurité du roi** : roi sur {} avec {} pion(s) de bouclier et {} attaquant(s) proche(s).",
                    ks_before.king_square,
                    ks_before.pawn_shield_count,
                    ks_before.ring_attackers_count
                )
            } else {
                format!(
                    "- **King safety**: king on {} with {} shield pawn(s) and {} nearby attacker(s).",
                    ks_before.king_square,
                    ks_before.pawn_shield_count,
                    ks_before.ring_attackers_count
                )
            }
        }
    };
    sections.push(ks_line);

    // Pawn structure
    let ps_ref = concepts
        .after_best
        .as_ref()
        .or(concepts.after_played.as_ref())
        .unwrap_or(&concepts.before);
    let ps = if is_white {
        &ps_ref.pawn_structure.white
    } else {
        &ps_ref.pawn_structure.black
    };
    let mut ps_parts = Vec::new();
    if !ps.passed_pawns.is_empty() {
        ps_parts.push(if fr {
            format!("pions passés : {}", ps.passed_pawns.join(", "))
        } else {
            format!("passed pawns: {}", ps.passed_pawns.join(", "))
        });
    }
    if !ps.isolated_pawns.is_empty() {
        ps_parts.push(if fr {
            format!("pions isolés : {}", ps.isolated_pawns.join(", "))
        } else {
            format!("isolated pawns: {}", ps.isolated_pawns.join(", "))
        });
    }
    if !ps.doubled_pawns.is_empty() {
        ps_parts.push(if fr {
            format!("pions doublés : {}", ps.doubled_pawns.join(", "))
        } else {
            format!("doubled pawns: {}", ps.doubled_pawns.join(", "))
        });
    }
    let ps_summary = if ps_parts.is_empty() {
        if fr {
            "structure saine sans faiblesse majeure".to_string()
        } else {
            "sound structure without major pawn weaknesses".to_string()
        }
    } else {
        ps_parts.join(" ; ")
    };
    sections.push(if fr {
        format!("- **Structure de pions** : {ps_summary}.")
    } else {
        format!("- **Pawn structure**: {ps_summary}.")
    });

    // Activity
    let act_before = if is_white {
        &concepts.before.activity.white
    } else {
        &concepts.before.activity.black
    };
    let act_best = concepts.after_best.as_ref().map(|ab| {
        if is_white {
            &ab.activity.white
        } else {
            &ab.activity.black
        }
    });
    let act_line = if let Some(ab) = act_best {
        if fr {
            format!(
                "- **Activité** : pièces mineures non développées ({} -> {}), contrôle du centre ({} -> {}).",
                act_before.undeveloped_minors.len(),
                ab.undeveloped_minors.len(),
                act_before.center_control_count,
                ab.center_control_count
            )
        } else {
            format!(
                "- **Activity**: undeveloped minors ({} -> {}), center control ({} -> {}).",
                act_before.undeveloped_minors.len(),
                ab.undeveloped_minors.len(),
                act_before.center_control_count,
                ab.center_control_count
            )
        }
    } else if fr {
        format!(
            "- **Activité** : {} pièce(s) mineure(s) encore sur case initiale, contrôle du centre : {}.",
            act_before.undeveloped_minors.len(),
            act_before.center_control_count
        )
    } else {
        format!(
            "- **Activity**: {} undeveloped minor piece(s), center control: {}.",
            act_before.undeveloped_minors.len(),
            act_before.center_control_count
        )
    };
    sections.push(act_line);

    // Key deltas
    for delta in concepts.deltas.iter().take(3) {
        sections.push(format!("- {}", render_delta_line(delta, best_san, fr)));
    }

    if let Some(ref pv) = concepts.pv_outcome {
        if !pv.pv_san.is_empty() {
            let pv_str = pv.pv_san.join(" ");
            sections.push(if fr {
                format!("- **Suite de référence** : `{pv_str}`.")
            } else {
                format!("- **Reference line**: `{pv_str}`.")
            });
        }
    }

    if let Some(ref refut) = concepts.refutation_outcome {
        if !refut.pv_san.is_empty() {
            let refut_str = refut.pv_san.join(" ");
            sections.push(if fr {
                format!("- **Réfutation après le coup joué** : `{refut_str}`.")
            } else {
                format!("- **Refutation after played move**: `{refut_str}`.")
            });
        }
    }

    if let Some(ref threat) = concepts.threat_outcome {
        if !threat.pv_san.is_empty() {
            let threat_str = threat.pv_san.join(" ");
            sections.push(if fr {
                format!("- **Menace adverse directe** : `{threat_str}`.")
            } else {
                format!("- **Direct opponent threat**: `{threat_str}`.")
            });
        }
    }

    sections.join("\n")
}

/// Deterministic offline explanation generator strictly derived from `MoveComparisonConcepts`.
/// Guaranteed to pass `verify_grounding` with zero blocking violations across all 5 modes.
pub fn render_offline_explanation(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    mode: CoachExplainMode,
    language: &str,
) -> String {
    let fr = is_french(language);
    match mode {
        CoachExplainMode::Explain => render_explain_offline(concepts, input, fr),
        CoachExplainMode::ComparePlans => render_compare_plans_offline(concepts, fr),
        CoachExplainMode::SocraticHint(1) => {
            socratic_level1_text(primary_theme(concepts), &concepts.phase, fr)
        }
        CoachExplainMode::SocraticHint(2) => socratic_level2_text(concepts, input, fr),
        CoachExplainMode::SocraticHint(3) => socratic_level3_text(concepts, fr),
        CoachExplainMode::SocraticHint(_) => {
            socratic_level1_text(primary_theme(concepts), &concepts.phase, fr)
        }
    }
}

// ---------------------------------------------------------------------------
// Compact Factual Prompt Builder & Repair Prompt
// ---------------------------------------------------------------------------

fn format_dossier_full(concepts: &MoveComparisonConcepts, input: &ConceptExtractInput) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "side_to_move={} | phase={}",
        concepts.side_to_move, concepts.phase
    ));

    if let Some(ref ps) = concepts.played_san {
        lines.push(format!("played_san={ps}"));
    }
    if let Some(ref bs) = concepts.best_san {
        lines.push(format!("best_san={bs}"));
    }
    if let Some(ref pv) = concepts.pv_outcome {
        lines.push(format!(
            "pv_san={} | material_delta={} | checkmate={}",
            pv.pv_san.join(" "),
            pv.material_delta_for_mover,
            pv.ends_in_checkmate
        ));
    }
    if let Some(ref refut) = concepts.refutation_outcome {
        if !refut.pv_san.is_empty() {
            lines.push(format!(
                "refutation_pv_san={} | opponent_material_delta={} | opponent_checkmate={}",
                refut.pv_san.join(" "),
                refut.material_delta_for_mover,
                refut.ends_in_checkmate
            ));
        }
    }
    if let Some(ref threat) = concepts.threat_outcome {
        if !threat.pv_san.is_empty() {
            lines.push(format!(
                "opponent_threat_pv_san={} | opponent_material_delta={} | opponent_checkmate={}",
                threat.pv_san.join(" "),
                threat.material_delta_for_mover,
                threat.ends_in_checkmate
            ));
        }
    }

    if input.eval_before_cp.is_some() || input.eval_after_cp.is_some() {
        lines.push(format!(
            "eval_before_cp={:?} | eval_after_cp={:?} | win_chance_loss={:?}",
            input.eval_before_cp, input.eval_after_cp, input.win_chance_loss
        ));
    }
    if !input.tactical_tags.is_empty() {
        lines.push(format!("tags={}", input.tactical_tags.join(", ")));
    }

    if !concepts.deltas.is_empty() {
        lines.push("deltas:".to_string());
        for d in concepts.deltas.iter().take(6) {
            lines.push(format!(
                "  - [{}|{}|squares={}] {}",
                d.category,
                d.polarity,
                d.squares.join(","),
                d.fact
            ));
        }
    }

    if !concepts.before.vulnerabilities.is_empty() {
        lines.push("before_vulnerabilities:".to_string());
        for v in concepts.before.vulnerabilities.iter().take(5) {
            lines.push(format!(
                "  - {} {} on {} ({}; attackers={})",
                v.color,
                v.piece,
                v.square,
                v.status,
                v.attackers.join(",")
            ));
        }
    }

    if !concepts.before.tactical_motifs.is_empty() {
        lines.push("before_motifs:".to_string());
        for m in concepts.before.tactical_motifs.iter().take(4) {
            lines.push(format!("  - {m:?}"));
        }
    }

    let is_white = concepts.side_to_move == "white";
    let ks = if is_white {
        &concepts.before.king_safety.white
    } else {
        &concepts.before.king_safety.black
    };
    let ps = if is_white {
        &concepts.before.pawn_structure.white
    } else {
        &concepts.before.pawn_structure.black
    };
    let act = if is_white {
        &concepts.before.activity.white
    } else {
        &concepts.before.activity.black
    };
    lines.push(format!(
        "mover_king_safety: sq={} shield={} open_files={:?} ring_attackers={}",
        ks.king_square, ks.pawn_shield_count, ks.open_files_near_king, ks.ring_attackers_count
    ));
    lines.push(format!(
        "mover_pawns: isolated={:?} doubled={:?} passed={:?}",
        ps.isolated_pawns, ps.doubled_pawns, ps.passed_pawns
    ));
    lines.push(format!(
        "mover_activity: undeveloped={:?} rooks_open={:?} rooks_7th={:?} center_control={}",
        act.undeveloped_minors,
        act.rooks_on_open_files,
        act.rooks_on_seventh,
        act.center_control_count
    ));

    if let Some(h3) = find_socratic_hint(concepts, 3) {
        lines.push(format!("hint_summary: {}", h3.prompt_seed));
    }

    lines.join("\n")
}

fn format_dossier_level1(concepts: &MoveComparisonConcepts, input: &ConceptExtractInput) -> String {
    let theme = primary_theme(concepts);
    let seed = find_socratic_hint(concepts, 1)
        .map(|h| h.prompt_seed.as_str())
        .unwrap_or("Focus on core chess principles.");
    let categories: BTreeSet<&str> = concepts.deltas.iter().map(|d| d.category.as_str()).collect();
    let cats_str: Vec<&str> = categories.into_iter().collect();

    format!(
        "side_to_move={} | phase={}\ntheme={}\ndelta_categories={}\ntags={}\nprompt_seed={}\n(STRICT: do NOT mention any square or chess move notation.)",
        concepts.side_to_move,
        concepts.phase,
        theme,
        cats_str.join(", "),
        input.tactical_tags.join(", "),
        seed
    )
}

fn format_dossier_level2(concepts: &MoveComparisonConcepts, input: &ConceptExtractInput) -> String {
    let theme = primary_theme(concepts);
    let best_san_norm = concepts.best_san.as_deref().map(normalize_san);
    let (raw_sq, _) =
        extract_visual_metadata(concepts, input, CoachExplainMode::SocraticHint(2));
    let safe_sq: Vec<String> = raw_sq
        .into_iter()
        .filter(|sq| best_san_norm.as_deref() != Some(sq.as_str()))
        .collect();

    let delta_codes: Vec<String> = concepts
        .deltas
        .iter()
        .take(4)
        .map(|d| format!("{} ({})", d.code, d.polarity))
        .collect();

    format!(
        "side_to_move={} | phase={}\ntheme={}\nhighlight_squares={}\ndelta_signals={}\n(STRICT: guide attention to highlight_squares ONLY; NEVER reveal the best move or any PV move.)",
        concepts.side_to_move,
        concepts.phase,
        theme,
        safe_sq.join(", "),
        delta_codes.join(", ")
    )
}

/// Builds the compact factual `[system, user]` chat messages for the configured mode and language.
pub fn build_prompt_messages(
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    mode: CoachExplainMode,
    language: &str,
) -> Vec<ChatMessage> {
    let lang_label = if is_french(language) {
        "French (français)"
    } else {
        "English"
    };

    let mode_instructions = match mode {
        CoachExplainMode::Explain => {
            "Mode: EXPLAIN. Produce concise Markdown (~150 words max) with 3 short sections:\n\
             1. What is wrong with the played move (cite refutation_pv_san or opponent_threat_pv_san when provided in the dossier).\n\
             2. Why the best move works (using only moves/PV/facts in the dossier).\n\
             3. One actionable takeaway rule."
        }
        CoachExplainMode::ComparePlans => {
            "Mode: COMPARE_PLANS. Produce concise Markdown (~150 words max) comparing the strategic \
             plans using ONLY the dossier's deltas, king safety, pawn structure, and piece activity."
        }
        CoachExplainMode::SocraticHint(1) => {
            "Mode: SOCRATIC_HINT LEVEL 1. Produce 1-2 concise sentences (~60 words max) giving a \
             purely thematic orientation question.\n\
             ANTI-SPOILER RULE (CRITICAL): You MUST NOT write ANY chess square (a1-h8) and MUST NOT \
             write ANY chess move (SAN or UCI)."
        }
        CoachExplainMode::SocraticHint(2) => {
            "Mode: SOCRATIC_HINT LEVEL 2. Produce 1-2 concise sentences (~70 words max) directing \
             the student to examine the highlight_squares in the dossier.\n\
             ANTI-SPOILER RULE (CRITICAL): You MUST NOT write the best move, any PV move, or any UCI move."
        }
        CoachExplainMode::SocraticHint(3) => {
            "Mode: SOCRATIC_HINT LEVEL 3. Produce concise Markdown (~120 words max) revealing the best \
             move from the dossier, explaining why it works, and giving a concise lesson."
        }
        CoachExplainMode::SocraticHint(_) => {
            "Mode: SOCRATIC_HINT LEVEL 1. Give a thematic question without squares or moves."
        }
    };

    let system_prompt = format!(
        "You are an expert, disciplined chess coach. Reply strictly in {lang_label}.\n\
         GROUNDING RULES (CRITICAL):\n\
         - Rely EXCLUSIVELY on the factual dossier provided by the user.\n\
         - NEVER invent chess moves, variations, captures, or squares not explicitly present in the dossier.\n\
         - Be concise, pedagogical, and direct (~150 words max).\n\
         {mode_instructions}"
    );

    let user_dossier = match mode {
        CoachExplainMode::SocraticHint(1) => format_dossier_level1(concepts, input),
        CoachExplainMode::SocraticHint(2) => format_dossier_level2(concepts, input),
        CoachExplainMode::Explain
        | CoachExplainMode::ComparePlans
        | CoachExplainMode::SocraticHint(_) => format_dossier_full(concepts, input),
    };

    vec![
        ChatMessage {
            role: "system".to_string(),
            content: system_prompt,
        },
        ChatMessage {
            role: "user".to_string(),
            content: user_dossier,
        },
    ]
}

fn build_repair_prompt(
    report: &GroundingReport,
    mode: CoachExplainMode,
    language: &str,
) -> String {
    let lang_label = if is_french(language) {
        "French"
    } else {
        "English"
    };
    let violations = report.blocking_violations.join(", ");
    let extra = match mode {
        CoachExplainMode::SocraticHint(1) => {
            "Remove ALL squares (a1-h8) and ALL move notations. Keep only a thematic question."
        }
        CoachExplainMode::SocraticHint(2) => {
            "Remove the best move and any PV/UCI move. Mention only the highlight_squares from the dossier."
        }
        _ => "Remove every ungrounded move and cite ONLY moves explicitly listed in the dossier.",
    };

    format!(
        "Your previous response failed grounding/anti-spoiler verification with violations: [{violations}].\n\
         Rewrite your entire answer cleanly in {lang_label} following all constraints.\n\
         {extra}"
    )
}

// ---------------------------------------------------------------------------
// Decoupled Async Transport Trait & HTTP Implementation (Ollama / OpenAI)
// ---------------------------------------------------------------------------

pub trait LlmTransport: Send + Sync {
    fn chat<'a>(
        &'a self,
        config: &'a LlmRuntimeConfig,
        messages: &'a [ChatMessage],
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct HttpLlmTransport;

fn build_http_client(timeout_sec: u32) -> Result<reqwest::Client, String> {
    let effective = if timeout_sec == 0 {
        DEFAULT_LLM_TIMEOUT_SEC
    } else {
        timeout_sec.clamp(MIN_LLM_TIMEOUT_SEC, MAX_LLM_TIMEOUT_SEC)
    };
    reqwest::Client::builder()
        .timeout(Duration::from_secs(effective as u64))
        .build()
        .map_err(|err| format!("Failed to construct HTTP client: {err}"))
}

fn truncate_snippet(body: &str, max_chars: usize) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(max_chars).collect();
        s.push_str("...");
        s
    }
}

#[derive(Deserialize)]
struct OllamaChatResponse {
    message: Option<OllamaChatMessage>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OllamaChatMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiChatResponse {
    choices: Option<Vec<OpenAiChoice>>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: Option<OpenAiMessage>,
}

#[derive(Deserialize)]
struct OpenAiMessage {
    content: Option<serde_json::Value>,
}

fn extract_openai_content(val: Option<serde_json::Value>) -> Option<String> {
    match val? {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        serde_json::Value::Array(parts) => {
            let mut joined = String::new();
            for part in parts {
                if let Some(txt) = part.get("text").and_then(serde_json::Value::as_str) {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(txt);
                }
            }
            let trimmed = joined.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        _ => None,
    }
}

impl HttpLlmTransport {
    async fn chat_ollama(
        config: &LlmRuntimeConfig,
        messages: &[ChatMessage],
    ) -> Result<String, String> {
        let client = build_http_client(config.timeout_sec)?;
        let base = config.base_url.trim().trim_end_matches('/');
        let url = format!("{base}/api/chat");

        let payload = serde_json::json!({
            "model": config.model,
            "messages": messages,
            "stream": false,
            "options": {
                "temperature": 0.2
            }
        });

        let resp = client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|err| format!("Ollama request failed: {err}"))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "Ollama HTTP {}: {}",
                status.as_u16(),
                truncate_snippet(&body, 240)
            ));
        }

        let parsed: OllamaChatResponse = resp
            .json()
            .await
            .map_err(|err| format!("Invalid Ollama JSON response: {err}"))?;

        if let Some(err_msg) = parsed.error {
            if !err_msg.trim().is_empty() {
                return Err(format!("Ollama error: {}", truncate_snippet(&err_msg, 240)));
            }
        }

        parsed
            .message
            .and_then(|m| m.content)
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .ok_or_else(|| "Ollama response contained empty message content".to_string())
    }

    async fn chat_openai_compatible(
        config: &LlmRuntimeConfig,
        messages: &[ChatMessage],
    ) -> Result<String, String> {
        let client = build_http_client(config.timeout_sec)?;
        let url = openai_endpoint(&config.base_url, "chat/completions");

        let payload = serde_json::json!({
            "model": config.model,
            "messages": messages,
            "temperature": 0.2
        });

        let mut req = client.post(&url).json(&payload);
        if let Some(key) = config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|err| format!("OpenAI-compatible request failed: {err}"))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(format!(
                "OpenAI-compatible HTTP {}: {}",
                status.as_u16(),
                truncate_snippet(&body, 240)
            ));
        }

        let parsed: OpenAiChatResponse = resp
            .json()
            .await
            .map_err(|err| format!("Invalid OpenAI-compatible JSON response: {err}"))?;

        parsed
            .choices
            .and_then(|mut c| {
                if c.is_empty() {
                    None
                } else {
                    Some(c.remove(0))
                }
            })
            .and_then(|choice| extract_openai_content(choice.message.and_then(|m| m.content)))
            .ok_or_else(|| "OpenAI-compatible response contained empty message content".to_string())
    }
}

impl LlmTransport for HttpLlmTransport {
    fn chat<'a>(
        &'a self,
        config: &'a LlmRuntimeConfig,
        messages: &'a [ChatMessage],
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
        Box::pin(async move {
            match config.provider.trim().to_ascii_lowercase().as_str() {
                "ollama" => Self::chat_ollama(config, messages).await,
                "openai_compatible" => Self::chat_openai_compatible(config, messages).await,
                "offline" => Err("Offline provider does not perform HTTP chat requests".to_string()),
                other => Err(format!("Unsupported LLM provider '{other}'")),
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Connection Testing (`test_connection`)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Deserialize)]
struct OllamaTagModel {
    name: String,
}

#[derive(Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Deserialize)]
struct OpenAiModelEntry {
    id: String,
}

fn ollama_model_matches(available: &[String], target: &str) -> bool {
    let target = target.trim();
    if target.is_empty() {
        return false;
    }
    let with_latest = if target.contains(':') {
        None
    } else {
        Some(format!("{target}:latest"))
    };
    available
        .iter()
        .any(|m| m == target || with_latest.as_deref() == Some(m.as_str()))
}

pub async fn test_connection(config: &LlmRuntimeConfig) -> CoachLlmConnectionStatus {
    let provider = config.provider.trim().to_ascii_lowercase();
    let fr = is_french(&config.language);

    if provider == "offline" {
        return CoachLlmConnectionStatus {
            ok: true,
            provider,
            latency_ms: 0,
            available_models: vec!["deterministic".to_string()],
            model_available: true,
            message: if fr {
                "Mode hors-ligne actif (explications déterministes locales).".to_string()
            } else {
                "Offline mode active (local deterministic explanations).".to_string()
            },
        };
    }

    let client = match build_http_client(config.timeout_sec) {
        Ok(c) => c,
        Err(err) => {
            return CoachLlmConnectionStatus {
                ok: false,
                provider,
                latency_ms: 0,
                available_models: Vec::new(),
                model_available: false,
                message: err,
            };
        }
    };

    let started = Instant::now();

    match provider.as_str() {
        "ollama" => {
            let base = config.base_url.trim().trim_end_matches('/');
            let url = format!("{base}/api/tags");
            match client.get(&url).send().await {
                Ok(resp) => {
                    let latency_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
                    let status = resp.status();
                    if !status.is_success() {
                        let body = resp.text().await.unwrap_or_default();
                        return CoachLlmConnectionStatus {
                            ok: false,
                            provider,
                            latency_ms,
                            available_models: Vec::new(),
                            model_available: false,
                            message: format!(
                                "Ollama HTTP {}: {}",
                                status.as_u16(),
                                truncate_snippet(&body, 200)
                            ),
                        };
                    }
                    match resp.json::<OllamaTagsResponse>().await {
                        Ok(parsed) => {
                            let available_models: Vec<String> =
                                parsed.models.into_iter().map(|m| m.name).collect();
                            let model_available =
                                ollama_model_matches(&available_models, &config.model);
                            let message = if model_available {
                                if fr {
                                    format!(
                                        "Connexion Ollama réussie : modèle '{}' disponible.",
                                        config.model
                                    )
                                } else {
                                    format!(
                                        "Connected to Ollama: model '{}' is available.",
                                        config.model
                                    )
                                }
                            } else if fr {
                                format!(
                                    "Connexion Ollama réussie, mais le modèle '{}' est introuvable ({} modèle(s) détecté(s)).",
                                    config.model,
                                    available_models.len()
                                )
                            } else {
                                format!(
                                    "Connected to Ollama, but model '{}' was not found ({} model(s) listed).",
                                    config.model,
                                    available_models.len()
                                )
                            };
                            CoachLlmConnectionStatus {
                                ok: true,
                                provider,
                                latency_ms,
                                available_models,
                                model_available,
                                message,
                            }
                        }
                        Err(err) => CoachLlmConnectionStatus {
                            ok: false,
                            provider,
                            latency_ms,
                            available_models: Vec::new(),
                            model_available: false,
                            message: format!("Invalid Ollama /api/tags response: {err}"),
                        },
                    }
                }
                Err(err) => {
                    let latency_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
                    CoachLlmConnectionStatus {
                        ok: false,
                        provider,
                        latency_ms,
                        available_models: Vec::new(),
                        model_available: false,
                        message: format!("Unable to reach Ollama at {url}: {err}"),
                    }
                }
            }
        }
        "openai_compatible" => {
            let url = openai_endpoint(&config.base_url, "models");
            let mut req = client.get(&url);
            if let Some(key) = config
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
            {
                req = req.bearer_auth(key);
            }
            match req.send().await {
                Ok(resp) => {
                    let latency_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
                    let status = resp.status();
                    if !status.is_success() {
                        let body = resp.text().await.unwrap_or_default();
                        return CoachLlmConnectionStatus {
                            ok: false,
                            provider,
                            latency_ms,
                            available_models: Vec::new(),
                            model_available: false,
                            message: format!(
                                "OpenAI-compatible HTTP {}: {}",
                                status.as_u16(),
                                truncate_snippet(&body, 200)
                            ),
                        };
                    }
                    match resp.json::<OpenAiModelsResponse>().await {
                        Ok(parsed) => {
                            let all_ids: Vec<String> =
                                parsed.data.into_iter().map(|m| m.id).collect();
                            let target = config.model.trim();
                            let model_available = all_ids.iter().any(|id| id == target);
                            let mut available_models: Vec<String> = all_ids
                                .into_iter()
                                .take(MAX_OPENAI_MODELS_RETURNED)
                                .collect();
                            if model_available && !available_models.iter().any(|id| id == target) {
                                if available_models.len() >= MAX_OPENAI_MODELS_RETURNED {
                                    available_models.pop();
                                }
                                available_models.push(target.to_string());
                            }
                            let message = if model_available {
                                if fr {
                                    format!(
                                        "Connexion API réussie : modèle '{}' disponible.",
                                        config.model
                                    )
                                } else {
                                    format!(
                                        "API connection succeeded: model '{}' is available.",
                                        config.model
                                    )
                                }
                            } else if fr {
                                format!(
                                    "Connexion API réussie, mais le modèle '{}' n'apparaît pas dans la liste.",
                                    config.model
                                )
                            } else {
                                format!(
                                    "API connection succeeded, but model '{}' was not found in the returned list.",
                                    config.model
                                )
                            };
                            CoachLlmConnectionStatus {
                                ok: true,
                                provider,
                                latency_ms,
                                available_models,
                                model_available,
                                message,
                            }
                        }
                        Err(err) => CoachLlmConnectionStatus {
                            ok: false,
                            provider,
                            latency_ms,
                            available_models: Vec::new(),
                            model_available: false,
                            message: format!("Invalid /models JSON response: {err}"),
                        },
                    }
                }
                Err(err) => {
                    let latency_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
                    CoachLlmConnectionStatus {
                        ok: false,
                        provider,
                        latency_ms,
                        available_models: Vec::new(),
                        model_available: false,
                        message: format!("Unable to reach API endpoint {url}: {err}"),
                    }
                }
            }
        }
        other => CoachLlmConnectionStatus {
            ok: false,
            provider: other.to_string(),
            latency_ms: 0,
            available_models: Vec::new(),
            model_available: false,
            message: format!("Unsupported LLM provider '{other}'"),
        },
    }
}

// ---------------------------------------------------------------------------
// Orchestrator: Offline fast-path, LLM call, Grounding check, Max 1 repair, Fallback
// ---------------------------------------------------------------------------

/// Generates a grounded coach explanation for the given concepts, mode, and hint level.
///
/// - When `config.provider == "offline"`, returns the deterministic offline explanation directly
///   (`used_fallback = false`, `provider_used = "offline"`, `model_used = "deterministic"`).
/// - Otherwise calls `transport.chat`, validates with `verify_grounding`, performs at most ONE
///   repair retry if blocking violations occur, and falls back deterministically with
///   `used_fallback = true` if the transport fails or blocking violations persist.
pub async fn generate_explanation<T: LlmTransport>(
    transport: &T,
    config: &LlmRuntimeConfig,
    concepts: &MoveComparisonConcepts,
    input: &ConceptExtractInput,
    mode_str: &str,
    hint_level: Option<u32>,
) -> Result<CoachExplanationResult, Error> {
    let mode = CoachExplainMode::parse(mode_str, hint_level)?;
    let language = normalize_language(&config.language);
    let (highlight_squares, arrows) = extract_visual_metadata(concepts, input, mode);

    if config.provider.trim().eq_ignore_ascii_case("offline") {
        let explanation_md = render_offline_explanation(concepts, input, mode, language);
        let report = verify_grounding(&explanation_md, concepts, input, mode);
        return Ok(CoachExplanationResult {
            mode: mode.as_str().to_string(),
            hint_level: mode.hint_level(),
            explanation_md,
            provider_used: "offline".to_string(),
            model_used: "deterministic".to_string(),
            from_cache: false,
            used_fallback: false,
            repaired: false,
            grounding_warnings: report.all_issues(),
            highlight_squares,
            arrows,
        });
    }

    let mut messages = build_prompt_messages(concepts, input, mode, language);

    // Attempt 1
    let first_reply = match transport.chat(config, &messages).await {
        Ok(reply) => reply.trim().to_string(),
        Err(err) => {
            let fallback_md = render_offline_explanation(concepts, input, mode, language);
            return Ok(CoachExplanationResult {
                mode: mode.as_str().to_string(),
                hint_level: mode.hint_level(),
                explanation_md: fallback_md,
                provider_used: "offline".to_string(),
                model_used: "deterministic".to_string(),
                from_cache: false,
                used_fallback: true,
                repaired: false,
                grounding_warnings: vec![format!("transport_error:{err}")],
                highlight_squares,
                arrows,
            });
        }
    };

    let mut first_report = verify_grounding(&first_reply, concepts, input, mode);
    if first_reply.is_empty() {
        push_unique(
            &mut first_report.blocking_violations,
            "empty_response".to_string(),
        );
    }

    if !first_report.has_blocking_violations() {
        return Ok(CoachExplanationResult {
            mode: mode.as_str().to_string(),
            hint_level: mode.hint_level(),
            explanation_md: first_reply,
            provider_used: config.provider.clone(),
            model_used: config.model.clone(),
            from_cache: false,
            used_fallback: false,
            repaired: false,
            grounding_warnings: first_report.warnings,
            highlight_squares,
            arrows,
        });
    }

    // Attempt 2: Max 1 repair call passing the exact blocking violations back to the LLM.
    messages.push(ChatMessage {
        role: "assistant".to_string(),
        content: first_reply,
    });
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: build_repair_prompt(&first_report, mode, language),
    });

    match transport.chat(config, &messages).await {
        Ok(second_raw) => {
            let second_reply = second_raw.trim().to_string();
            let mut second_report = verify_grounding(&second_reply, concepts, input, mode);
            if second_reply.is_empty() {
                push_unique(
                    &mut second_report.blocking_violations,
                    "empty_response".to_string(),
                );
            }

            if !second_report.has_blocking_violations() {
                Ok(CoachExplanationResult {
                    mode: mode.as_str().to_string(),
                    hint_level: mode.hint_level(),
                    explanation_md: second_reply,
                    provider_used: config.provider.clone(),
                    model_used: config.model.clone(),
                    from_cache: false,
                    used_fallback: false,
                    repaired: true,
                    grounding_warnings: second_report.warnings,
                    highlight_squares,
                    arrows,
                })
            } else {
                let fallback_md = render_offline_explanation(concepts, input, mode, language);
                Ok(CoachExplanationResult {
                    mode: mode.as_str().to_string(),
                    hint_level: mode.hint_level(),
                    explanation_md: fallback_md,
                    provider_used: "offline".to_string(),
                    model_used: "deterministic".to_string(),
                    from_cache: false,
                    used_fallback: true,
                    repaired: false,
                    grounding_warnings: second_report.all_issues(),
                    highlight_squares,
                    arrows,
                })
            }
        }
        Err(repair_err) => {
            let mut warnings = first_report.all_issues();
            push_unique(&mut warnings, format!("repair_transport_error:{repair_err}"));
            let fallback_md = render_offline_explanation(concepts, input, mode, language);
            Ok(CoachExplanationResult {
                mode: mode.as_str().to_string(),
                hint_level: mode.hint_level(),
                explanation_md: fallback_md,
                provider_used: "offline".to_string(),
                model_used: "deterministic".to_string(),
                from_cache: false,
                used_fallback: true,
                repaired: false,
                grounding_warnings: warnings,
                highlight_squares,
                arrows,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (100% offline, zero real network calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        },
    };

    use super::*;
    use crate::coach::concepts::extract_move_comparison;

    fn sample_tactical_input() -> ConceptExtractInput {
        // White Qd2 can capture undefended Black Nb4 (best_uci = d2b4 -> Qxb4),
        // while played_uci = f3e5 -> Ne5 hangs the knight on e5 (attacked by Re8 and Qf6).
        ConceptExtractInput {
            fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".to_string(),
            played_uci: Some("f3e5".to_string()),
            best_uci: Some("d2b4".to_string()),
            best_pv_uci: vec!["d2b4".to_string(), "h7h6".to_string()],
            eval_before_cp: Some(320),
            eval_after_cp: Some(-290),
            win_chance_loss: Some(52.0),
            tactical_tags: vec!["hanging_piece".to_string(), "missed_tactic".to_string()],
            ..ConceptExtractInput::default()
        }
    }

    fn sample_ollama_config(language: &str) -> LlmRuntimeConfig {
        LlmRuntimeConfig {
            provider: "ollama".to_string(),
            base_url: DEFAULT_OLLAMA_BASE_URL.to_string(),
            model: DEFAULT_LLM_MODEL.to_string(),
            api_key: None,
            language: language.to_string(),
            timeout_sec: DEFAULT_LLM_TIMEOUT_SEC,
        }
    }

    fn sample_offline_config(language: &str) -> LlmRuntimeConfig {
        LlmRuntimeConfig {
            provider: "offline".to_string(),
            base_url: String::new(),
            model: "deterministic".to_string(),
            api_key: None,
            language: language.to_string(),
            timeout_sec: DEFAULT_LLM_TIMEOUT_SEC,
        }
    }

    struct MockLlmTransport {
        responses: Mutex<VecDeque<Result<String, String>>>,
        calls: AtomicUsize,
        captured_messages: Mutex<Vec<Vec<ChatMessage>>>,
    }

    impl MockLlmTransport {
        fn new(responses: Vec<Result<String, String>>) -> Self {
            Self {
                responses: Mutex::new(responses.into()),
                calls: AtomicUsize::new(0),
                captured_messages: Mutex::new(Vec::new()),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl LlmTransport for MockLlmTransport {
        fn chat<'a>(
            &'a self,
            _config: &'a LlmRuntimeConfig,
            messages: &'a [ChatMessage],
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.captured_messages
                .lock()
                .unwrap()
                .push(messages.to_vec());
            let next = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err("no mock response queued".to_string()));
            Box::pin(async move { next })
        }
    }

    // -----------------------------------------------------------------------
    // 1. Config helpers & URL normalization
    // -----------------------------------------------------------------------

    #[test]
    fn mask_api_key_and_config_validation_work_strictly() {
        assert_eq!(mask_api_key("sk-12345678904f9a"), "sk-...4f9a");
        assert_eq!(mask_api_key("short"), "***");
        assert_eq!(mask_api_key(""), "***");

        let valid = normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "OPENAI_COMPATIBLE".to_string(),
            base_url: "https://api.openai.com/v1///".to_string(),
            model: "gpt-4o-mini".to_string(),
            api_key: None,
            language: "".to_string(),
            timeout_sec: 0,
        })
        .expect("valid config");
        assert_eq!(valid.0, "openai_compatible");
        assert_eq!(valid.1, "https://api.openai.com/v1");
        assert_eq!(valid.2, "gpt-4o-mini");
        assert_eq!(valid.3, "fr");
        assert_eq!(valid.4, DEFAULT_LLM_TIMEOUT_SEC);

        // Timeout clamping [5, 180]
        let clamped_low = normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "ollama".to_string(),
            base_url: "".to_string(),
            model: "".to_string(),
            api_key: None,
            language: "en".to_string(),
            timeout_sec: 1,
        })
        .expect("clamped low");
        assert_eq!(clamped_low.1, DEFAULT_OLLAMA_BASE_URL);
        assert_eq!(clamped_low.2, DEFAULT_LLM_MODEL);
        assert_eq!(clamped_low.4, 5);

        let clamped_high = normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "ollama".to_string(),
            base_url: "http://127.0.0.1:11434/".to_string(),
            model: "qwen2.5:7b".to_string(),
            api_key: None,
            language: "fr".to_string(),
            timeout_sec: 999,
        })
        .expect("clamped high");
        assert_eq!(clamped_high.4, 180);

        // Invalid provider / URL / language rejected
        assert!(normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "anthropic".to_string(),
            base_url: "https://api.example.com".to_string(),
            model: "x".to_string(),
            api_key: None,
            language: "fr".to_string(),
            timeout_sec: 30,
        })
        .is_err());

        assert!(normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "ollama".to_string(),
            base_url: "ftp://localhost:11434".to_string(),
            model: "qwen2.5:7b".to_string(),
            api_key: None,
            language: "fr".to_string(),
            timeout_sec: 30,
        })
        .is_err());

        assert!(normalize_and_validate_config(&CoachLlmConfigInput {
            provider: "offline".to_string(),
            base_url: "".to_string(),
            model: "".to_string(),
            api_key: None,
            language: "de".to_string(),
            timeout_sec: 30,
        })
        .is_err());

        // OpenAI endpoint avoids trailing slash & /v1/v1 duplication
        assert_eq!(
            openai_endpoint("https://api.openai.com/v1/", "chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            openai_endpoint("https://api.openai.com/v1/v1", "chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            openai_endpoint("https://api.openai.com", "models"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            openai_endpoint("https://openrouter.ai/api/v1/", "models"),
            "https://openrouter.ai/api/v1/models"
        );
    }

    // -----------------------------------------------------------------------
    // 2. Grounding & anti-spoiler validator tests
    // -----------------------------------------------------------------------

    #[test]
    fn verify_grounding_accepts_clean_explanation_and_flags_hallucinated_moves() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");

        let clean_text = "### 1. Problème\nLe coup **Ne5** laisse le cavalier sans défense sur e5 \
                          (attaqué par e8 et f6).\n\
                          ### 2. Meilleur coup\n**Qxb4** capture le cavalier non défendu sur b4 \
                          (suite : Qxb4 h6).\n\
                          ### 3. Principe\nVérifiez toujours les pièces non défendues.";
        let clean_report = verify_grounding(clean_text, &concepts, &input, CoachExplainMode::Explain);
        assert!(
            clean_report.is_clean(),
            "expected clean grounding report, got {:?}",
            clean_report
        );

        let hallucinated_text = "Après Ne5, les Blancs ratent la combinaison gagnante **Qh7#** \
                                 ainsi que le coup sur la case a2.";
        let bad_report =
            verify_grounding(hallucinated_text, &concepts, &input, CoachExplainMode::Explain);
        assert!(
            bad_report
                .blocking_violations
                .contains(&"ungrounded_move:Qh7#".to_string()),
            "expected ungrounded_move:Qh7#, got {:?}",
            bad_report
        );
        assert!(
            bad_report
                .warnings
                .contains(&"ungrounded_square:a2".to_string()),
            "expected ungrounded_square:a2 warning, got {:?}",
            bad_report
        );
    }

    #[test]
    fn verify_grounding_enforces_socratic_anti_spoiler_levels_1_and_2() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");

        // Level 1: square mention (f6 / e5) triggers spoiler_level_1
        let l1_square = "Regarde attentivement les pièces autour de f6 et e5.";
        let r1_sq =
            verify_grounding(l1_square, &concepts, &input, CoachExplainMode::SocraticHint(1));
        assert!(
            r1_sq
                .blocking_violations
                .contains(&"spoiler_level_1".to_string()),
            "expected spoiler_level_1 for square mention, got {:?}",
            r1_sq
        );

        // Level 1: best_san mention triggers spoiler_level_1
        let l1_best = "Tu devrais jouer Qxb4 immédiatement.";
        let r1_best =
            verify_grounding(l1_best, &concepts, &input, CoachExplainMode::SocraticHint(1));
        assert!(
            r1_best
                .blocking_violations
                .contains(&"spoiler_level_1".to_string()),
            "expected spoiler_level_1 for best_san mention, got {:?}",
            r1_best
        );

        // Level 1: purely thematic prose passes cleanly
        let l1_clean = "Vérifie la sécurité de toutes tes pièces et repère si une cible est sans défense.";
        let r1_clean =
            verify_grounding(l1_clean, &concepts, &input, CoachExplainMode::SocraticHint(1));
        assert!(
            r1_clean.is_clean(),
            "expected clean level 1 report, got {:?}",
            r1_clean
        );

        // Level 2: mentioning a square from highlight_squares is ALLOWED
        let h2 = find_socratic_hint(&concepts, 2).expect("level 2 hint");
        let focus_sq = h2.highlight_squares.first().expect("highlight square");
        let l2_clean = format!(
            "Regarde la case {focus_sq} : que se passe-t-il pour la sécurité des pièces dans cette zone ?"
        );
        let r2_clean =
            verify_grounding(&l2_clean, &concepts, &input, CoachExplainMode::SocraticHint(2));
        assert!(
            r2_clean.is_clean(),
            "expected level 2 focus square {focus_sq} to pass cleanly, got {:?}",
            r2_clean
        );

        // Level 2: mentioning best_san (with or without +/#) triggers spoiler_level_2
        let l2_spoiler = format!("Autour de {focus_sq}, tu peux simplement jouer Qxb4+.");
        let r2_spoiler = verify_grounding(
            &l2_spoiler,
            &concepts,
            &input,
            CoachExplainMode::SocraticHint(2),
        );
        assert!(
            r2_spoiler
                .blocking_violations
                .contains(&"spoiler_level_2".to_string()),
            "expected spoiler_level_2 for best_san, got {:?}",
            r2_spoiler
        );
    }

    // -----------------------------------------------------------------------
    // 3. MockLlmTransport repair + fallback orchestration tests
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn generate_explanation_repairs_hallucinated_move_in_single_retry() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");
        let config = sample_ollama_config("fr");

        let mock = MockLlmTransport::new(vec![
            Ok("Après Ne5, tu rates **Qh7#** qui mate immédiatement.".to_string()),
            Ok(
                "### 1. Problème\n**Ne5** abandonne le cavalier sur e5.\n\
                 ### 2. Solution\n**Qxb4** gagne le cavalier sans défense sur b4 (Qxb4 h6).\n\
                 ### 3. Principe\nRepère les pièces non défendues."
                    .to_string(),
            ),
        ]);

        let result = generate_explanation(&mock, &config, &concepts, &input, "explain", None)
            .await
            .expect("repaired explanation");

        assert_eq!(mock.call_count(), 2, "expected initial + 1 repair call");
        assert!(result.repaired, "expected repaired == true");
        assert!(!result.used_fallback, "expected used_fallback == false");
        assert!(
            result.grounding_warnings.is_empty(),
            "expected clean warnings after repair, got {:?}",
            result.grounding_warnings
        );
        assert_eq!(result.provider_used, "ollama");
        assert_eq!(result.model_used, DEFAULT_LLM_MODEL);
        assert!(result.explanation_md.contains("Qxb4"));

        // Verify repair prompt passed the exact violation back to the LLM.
        let captured = mock.captured_messages.lock().unwrap();
        assert_eq!(captured.len(), 2);
        let repair_user_msg = captured[1].last().expect("repair prompt");
        assert!(repair_user_msg.content.contains("ungrounded_move:Qh7#"));
    }

    #[tokio::test]
    async fn generate_explanation_falls_back_when_spoiler_persists_after_repair() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");
        let config = sample_ollama_config("fr");

        // Both attempts keep spoiling level 1 with best_san and squares.
        let mock = MockLlmTransport::new(vec![
            Ok("Regarde la case b4 et joue Qxb4.".to_string()),
            Ok("Regarde encore e5 et joue Qxb4 !".to_string()),
        ]);

        let result =
            generate_explanation(&mock, &config, &concepts, &input, "socratic_hint", Some(1))
                .await
                .expect("fallback explanation");

        assert_eq!(mock.call_count(), 2, "expected max 1 repair retry (2 total)");
        assert!(result.used_fallback, "expected used_fallback == true");
        assert!(!result.repaired, "expected repaired == false on fallback");
        assert!(
            result
                .grounding_warnings
                .contains(&"spoiler_level_1".to_string()),
            "expected spoiler_level_1 recorded in warnings, got {:?}",
            result.grounding_warnings
        );
        assert!(result.arrows.is_empty(), "level 1 must have no arrows");
        assert!(
            result.highlight_squares.is_empty(),
            "level 1 must have no highlight_squares"
        );

        // Final fallback text MUST pass anti-spoiler check with 0 violations!
        let final_check = verify_grounding(
            &result.explanation_md,
            &concepts,
            &input,
            CoachExplainMode::SocraticHint(1),
        );
        assert!(
            final_check.is_clean(),
            "fallback level 1 text must have 0 spoilers, got {:?} for:\n{}",
            final_check,
            result.explanation_md
        );
    }

    #[tokio::test]
    async fn generate_explanation_falls_back_cleanly_on_transport_error() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");
        let config = sample_ollama_config("en");

        let mock = MockLlmTransport::new(vec![Err("connection refused".to_string())]);

        let result = generate_explanation(&mock, &config, &concepts, &input, "explain", None)
            .await
            .expect("clean fallback on network error");

        assert_eq!(mock.call_count(), 1);
        assert!(result.used_fallback);
        assert!(!result.repaired);
        assert_eq!(result.provider_used, "offline");
        assert_eq!(result.model_used, "deterministic");
        assert!(!result.explanation_md.is_empty());
        assert!(result
            .grounding_warnings
            .iter()
            .any(|w| w.contains("connection refused")));

        let check = verify_grounding(
            &result.explanation_md,
            &concepts,
            &input,
            CoachExplainMode::Explain,
        );
        assert!(check.is_clean(), "fallback must be clean: {:?}", check);
    }

    // -----------------------------------------------------------------------
    // 4. Offline mode tests across all 5 mode/level combinations (FR & EN)
    // -----------------------------------------------------------------------

    #[tokio::test]
    async fn offline_mode_passes_grounding_and_arrow_rules_for_all_five_modes() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");
        let mock = MockLlmTransport::new(vec![]); // Must NEVER be called in offline mode!

        let cases = [
            ("explain", None, CoachExplainMode::Explain, false),
            ("compare_plans", None, CoachExplainMode::ComparePlans, false),
            ("socratic_hint", Some(1), CoachExplainMode::SocraticHint(1), true),
            ("socratic_hint", Some(2), CoachExplainMode::SocraticHint(2), true),
            ("socratic_hint", Some(3), CoachExplainMode::SocraticHint(3), false),
        ];

        for lang in ["fr", "en"] {
            let cfg = sample_offline_config(lang);
            for (mode_str, level, parsed_mode, expect_empty_arrows) in cases {
                let res =
                    generate_explanation(&mock, &cfg, &concepts, &input, mode_str, level)
                        .await
                        .expect("offline explanation succeeds");

                assert!(!res.explanation_md.trim().is_empty());
                assert_eq!(res.provider_used, "offline");
                assert_eq!(res.model_used, "deterministic");
                assert!(!res.used_fallback);
                assert!(!res.from_cache);
                assert!(!res.repaired);
                assert!(
                    res.grounding_warnings.is_empty(),
                    "offline ({lang}, {mode_str}, {level:?}) had warnings {:?}:\n{}",
                    res.grounding_warnings,
                    res.explanation_md
                );

                let report = verify_grounding(&res.explanation_md, &concepts, &input, parsed_mode);
                assert!(
                    report.is_clean(),
                    "offline ({lang}, {mode_str}, {level:?}) failed verify_grounding: {:?}\n{}",
                    report,
                    res.explanation_md
                );

                if expect_empty_arrows {
                    assert!(
                        res.arrows.is_empty(),
                        "expected empty arrows for ({mode_str}, {level:?}), got {:?}",
                        res.arrows
                    );
                } else {
                    assert!(
                        res.arrows.contains(&ConceptArrow {
                            from: "d2".to_string(),
                            to: "b4".to_string(),
                            color: "green".to_string(),
                        }),
                        "expected green best arrow for ({mode_str}, {level:?}), got {:?}",
                        res.arrows
                    );
                    assert!(
                        res.arrows.contains(&ConceptArrow {
                            from: "f3".to_string(),
                            to: "e5".to_string(),
                            color: "red".to_string(),
                        }),
                        "expected red played arrow for ({mode_str}, {level:?}), got {:?}",
                        res.arrows
                    );
                }
            }
        }

        assert_eq!(mock.call_count(), 0, "offline mode must never invoke transport");

        // Invalid mode / hint_level rejected cleanly
        let cfg = sample_offline_config("fr");
        assert!(
            generate_explanation(&mock, &cfg, &concepts, &input, "unknown_mode", None)
                .await
                .is_err()
        );
        assert!(
            generate_explanation(&mock, &cfg, &concepts, &input, "socratic_hint", Some(0))
                .await
                .is_err()
        );
        assert!(
            generate_explanation(&mock, &cfg, &concepts, &input, "socratic_hint", Some(4))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn offline_test_connection_returns_ok_immediately() {
        let cfg = sample_offline_config("fr");
        let status = test_connection(&cfg).await;
        assert!(status.ok);
        assert_eq!(status.provider, "offline");
        assert_eq!(status.latency_ms, 0);
        assert!(status.model_available);
        assert!(!status.available_models.is_empty());
    }

    #[test]
    fn scanner_handles_castling_promotions_captures_and_avoids_prose_false_positives() {
        let input = sample_tactical_input();
        let concepts = extract_move_comparison(&input).expect("concepts");

        // Ordinary French & English prose (apostrophes, accents, ECO codes, ranks, evals)
        // must produce zero false positives even at SocraticHint(1).
        let prose = "C'est une position d'ouverture B20 : l'attaque sur la 7e rangée vaut +1.50 \
                     (vs -0.40). Vérifiez l'activité des pièces, les colonnes ouvertes et la \
                     sécurité du roi sans précipitation.";
        let prose_report =
            verify_grounding(prose, &concepts, &input, CoachExplainMode::SocraticHint(1));
        assert!(
            prose_report.is_clean(),
            "expected zero false positives on ordinary prose, got {:?}",
            prose_report
        );

        // Hallucinated castling, pawn capture, disambiguated rook move, and promotion are caught.
        let hallucinated = "Essayez O-O, puis exd5, Rfe1 et enfin e8=Q#.";
        let bad = verify_grounding(hallucinated, &concepts, &input, CoachExplainMode::Explain);
        for expected in [
            "ungrounded_move:O-O",
            "ungrounded_move:exd5",
            "ungrounded_move:Rfe1",
            "ungrounded_move:e8=Q#",
        ] {
            assert!(
                bad.blocking_violations.contains(&expected.to_string()),
                "expected {expected} in {:?}",
                bad.blocking_violations
            );
        }
    }

    #[tokio::test]
    async fn offline_mode_handles_free_position_and_pawn_push_best_move_cleanly() {
        let mock = MockLlmTransport::new(vec![]);
        let cfg = sample_offline_config("fr");

        // Free position without played_uci / best_uci
        let free_input = ConceptExtractInput {
            fen_before: "3qk3/8/2n5/1B1b4/8/8/8/3R2K1 w - - 0 1".to_string(),
            ..ConceptExtractInput::default()
        };
        let free_concepts = extract_move_comparison(&free_input).expect("free concepts");
        for (mode_str, level, mode) in [
            ("explain", None, CoachExplainMode::Explain),
            ("compare_plans", None, CoachExplainMode::ComparePlans),
            ("socratic_hint", Some(1), CoachExplainMode::SocraticHint(1)),
            ("socratic_hint", Some(2), CoachExplainMode::SocraticHint(2)),
            ("socratic_hint", Some(3), CoachExplainMode::SocraticHint(3)),
        ] {
            let res = generate_explanation(&mock, &cfg, &free_concepts, &free_input, mode_str, level)
                .await
                .expect("free offline explanation");
            assert!(!res.explanation_md.is_empty());
            let check = verify_grounding(&res.explanation_md, &free_concepts, &free_input, mode);
            assert!(check.is_clean(), "free position ({mode_str}, {level:?}) failed: {:?}", check);
        }

        // Position where best_san is a bare pawn push ("d3") -> level 2 must not spoil "d3"
        let pawn_input = ConceptExtractInput {
            fen_before: "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
                .to_string(),
            played_uci: Some("f3g5".to_string()),
            best_uci: Some("d2d3".to_string()),
            best_pv_uci: vec!["d2d3".to_string(), "g8f6".to_string()],
            eval_before_cp: Some(30),
            eval_after_cp: Some(-320),
            win_chance_loss: Some(30.0),
            tactical_tags: vec!["hanging_piece".to_string()],
            ..ConceptExtractInput::default()
        };
        let pawn_concepts = extract_move_comparison(&pawn_input).expect("pawn concepts");
        assert_eq!(pawn_concepts.best_san.as_deref(), Some("d3"));

        let l2 = generate_explanation(
            &mock,
            &cfg,
            &pawn_concepts,
            &pawn_input,
            "socratic_hint",
            Some(2),
        )
        .await
        .expect("pawn push level 2");
        let check_l2 = verify_grounding(
            &l2.explanation_md,
            &pawn_concepts,
            &pawn_input,
            CoachExplainMode::SocraticHint(2),
        );
        assert!(check_l2.is_clean(), "level 2 spoiled pawn push: {:?}", check_l2);

        // Explicit mention of "d3" at level 2 MUST trigger spoiler_level_2
        let spoiler_check = verify_grounding(
            "Pousse ton pion en d3 maintenant.",
            &pawn_concepts,
            &pawn_input,
            CoachExplainMode::SocraticHint(2),
        );
        assert!(spoiler_check
            .blocking_violations
            .contains(&"spoiler_level_2".to_string()));
    }

    #[test]
    fn refutation_and_null_move_threat_enrich_dossier_offline_and_grounding_allowlists() {
        let input = ConceptExtractInput {
            fen_before: "3r2k1/5pp1/5q1p/8/1n6/5N2/3Q1PPP/4R1K1 w - - 0 1".to_string(),
            played_uci: Some("f3h4".to_string()),
            best_uci: Some("d2b4".to_string()),
            best_pv_uci: vec!["d2b4".to_string(), "f6d6".to_string()],
            refutation_pv_uci: vec![
                "d8d2".to_string(),
                "e1e8".to_string(),
                "g8h7".to_string(),
            ],
            null_move_threat_uci: vec!["d8d2".to_string(), "f3d2".to_string()],
            eval_before_cp: Some(320),
            eval_after_cp: Some(-850),
            win_chance_loss: Some(68.0),
            tactical_tags: vec!["hanging_piece".to_string()],
        };
        let concepts = extract_move_comparison(&input).expect("concepts");
        assert!(concepts.refutation_outcome.is_some());
        assert!(concepts.threat_outcome.is_some());

        // 1. Prompt dossier for Explain includes concrete refutation & opponent threat lines.
        let prompt_msgs =
            build_prompt_messages(&concepts, &input, CoachExplainMode::Explain, "fr");
        let dossier = &prompt_msgs[1].content;
        assert!(
            dossier.contains("refutation_pv_san=Rxd2 Re8+ Kh7 | opponent_material_delta=9 | opponent_checkmate=false"),
            "dossier missing refutation_pv_san:\n{dossier}"
        );
        assert!(
            dossier.contains("opponent_threat_pv_san=Rxd2 Nxd2 | opponent_material_delta=4 | opponent_checkmate=false"),
            "dossier missing opponent_threat_pv_san:\n{dossier}"
        );

        // 2. Grounded prose citing refutation moves (Rxd2, Re8+, Kh7), threat moves (Nxd2),
        //    and their UCI squares (e1, e8, g8, h7, d8, d2) passes verify_grounding cleanly.
        let grounded_reply = "### 1. Problème\nAprès **Nh4**, la menace adverse **Rxd2** (qui aurait \
                              forcé **Nxd2** avant votre coup) devient décisive : la réfutation \
                              **Rxd2 Re8+ Kh7** gagne la dame (depuis d8 vers d2, puis e1 vers e8 \
                              et g8 vers h7).\n\
                              ### 2. Meilleur coup\n**Qxb4** (suivi de **Qd6**) sauve la dame.\n\
                              ### 3. Principe\nVérifiez les pièces attaquées.";
        let clean_report =
            verify_grounding(grounded_reply, &concepts, &input, CoachExplainMode::Explain);
        assert!(
            clean_report.is_clean(),
            "expected refutation/threat moves to pass grounding cleanly, got {:?}",
            clean_report
        );

        // 3. An ungrounded move MUST still fail grounding with a blocking violation.
        let bad_reply = "Après Nh4, les Noirs jouent Rxd2, ou bien **Qa1#** immédiatement.";
        let bad_report = verify_grounding(bad_reply, &concepts, &input, CoachExplainMode::Explain);
        assert!(
            bad_report
                .blocking_violations
                .contains(&"ungrounded_move:Qa1#".to_string()),
            "expected ungrounded_move:Qa1#, got {:?}",
            bad_report
        );

        // 4. Offline explanations mention refutation/threat and pass verify_grounding across all 5 modes.
        for lang in ["fr", "en"] {
            for mode in [
                CoachExplainMode::Explain,
                CoachExplainMode::ComparePlans,
                CoachExplainMode::SocraticHint(1),
                CoachExplainMode::SocraticHint(2),
                CoachExplainMode::SocraticHint(3),
            ] {
                let offline = render_offline_explanation(&concepts, &input, mode, lang);
                let check = verify_grounding(&offline, &concepts, &input, mode);
                assert!(
                    check.is_clean(),
                    "offline ({lang}, {mode:?}) failed grounding: {:?}\n{offline}",
                    check
                );
                if matches!(
                    mode,
                    CoachExplainMode::Explain
                        | CoachExplainMode::ComparePlans
                        | CoachExplainMode::SocraticHint(3)
                ) {
                    assert!(
                        offline.contains("Rxd2 Re8+ Kh7"),
                        "offline ({lang}, {mode:?}) missing refutation line:\n{offline}"
                    );
                    assert!(
                        offline.contains("Rxd2 Nxd2"),
                        "offline ({lang}, {mode:?}) missing threat line:\n{offline}"
                    );
                }
            }
        }
    }
}
