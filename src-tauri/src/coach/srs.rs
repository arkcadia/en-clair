use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use chrono::{DateTime, Duration, Utc};
use duckdb::{params_from_iter, types::Value, AccessMode, Config, Connection};
use serde::{Deserialize, Serialize};
use shakmaty::{fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, FromSetup, Position};
use specta::Type;

use crate::error::Error;

// ---------------------------------------------------------------------------
// FSRS-4.5 constants & core domain types
// ---------------------------------------------------------------------------

pub const DEFAULT_DESIRED_RETENTION: f64 = 0.9;

/// Standard FSRS-4.5 default 17-parameter weight vector.
const FSRS_W: [f64; 17] = [
    0.4872, 1.4003, 3.7145, 13.8206, 5.1618, 1.2298, 0.8975, 0.031, 1.6474, 0.1367, 1.0461,
    2.1072, 0.0793, 0.3246, 1.587, 0.2272, 2.8755,
];

const MIN_DIFFICULTY: f64 = 1.0;
const MAX_DIFFICULTY: f64 = 10.0;
const MIN_STABILITY: f64 = 0.1;
const MAX_STABILITY: f64 = 36_500.0;
const MAX_INTERVAL_DAYS: f64 = 36_500.0;
const MIN_RETENTION: f64 = 0.5;
const MAX_RETENTION: f64 = 0.99;

/// Short re-queue delay for `Again` reviews (10 minutes in days).
const AGAIN_STEP_DAYS: f64 = 10.0 / 1440.0;
/// Lower bound for `Hard` intervals (6 hours in days), strictly above `AGAIN_STEP_DAYS`
/// and strictly below the 1-day floor for `Good`.
const MIN_HARD_DAYS: f64 = 0.25;

const DEFAULT_SIMILAR_PUZZLES_LIMIT: u32 = 10;
const MAX_SIMILAR_PUZZLES_LIMIT: u32 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrsState {
    New,
    Learning,
    Review,
    Relearning,
}

impl SrsState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Learning => "learning",
            Self::Review => "review",
            Self::Relearning => "relearning",
        }
    }

    pub fn parse(s: &str) -> Result<Self, Error> {
        match s.trim().to_ascii_lowercase().as_str() {
            "new" => Ok(Self::New),
            "learning" => Ok(Self::Learning),
            "review" => Ok(Self::Review),
            "relearning" => Ok(Self::Relearning),
            other => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Invalid SRS card state: {other}"),
            )
            .into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrsRating {
    Again = 1,
    Hard = 2,
    Good = 3,
    Easy = 4,
}

impl SrsRating {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Again => "again",
            Self::Hard => "hard",
            Self::Good => "good",
            Self::Easy => "easy",
        }
    }

    pub fn parse(s: &str) -> Result<Self, Error> {
        match s.trim().to_ascii_lowercase().as_str() {
            "again" => Ok(Self::Again),
            "hard" => Ok(Self::Hard),
            "good" => Ok(Self::Good),
            "easy" => Ok(Self::Easy),
            other => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Invalid SRS rating: {other}"),
            )
            .into()),
        }
    }

    fn grade_f64(self) -> f64 {
        (self as u8) as f64
    }
}

#[derive(Debug, Clone)]
pub struct SrsCardState {
    pub state: SrsState,
    pub stability: f64,
    pub difficulty: f64,
    pub reps: i32,
    pub lapses: i32,
    pub last_review: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
pub struct SrsScheduleOutput {
    pub state: SrsState,
    pub stability: f64,
    pub difficulty: f64,
    pub reps: i32,
    pub lapses: i32,
    pub interval_days: f64,
    pub next_due_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsIntervalPreview {
    pub again_hours: f64,
    pub hard_hours: f64,
    pub good_hours: f64,
    pub easy_hours: f64,
}

// ---------------------------------------------------------------------------
// Shared Deck, Drill & Review Request/Response Structs (specta-safe: no BigInt)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SrsCheckMoveRequest {
    pub moment_id: String,
    pub candidate_uci: String,
    #[serde(default)]
    pub wrong_attempts: u32,
    #[serde(default)]
    pub hint_level_used: u32,
    #[serde(default)]
    #[specta(optional)]
    pub solve_time_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsMoveCheckResult {
    pub status: String,
    pub candidate_san: Option<String>,
    pub expected_best_san: Option<String>,
    pub opponent_reply_uci: Option<String>,
    pub next_player_uci: Option<String>,
    pub suggested_rating: String,
    pub feedback: String,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SrsSyncRequest {
    pub player_name: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_db: Option<String>,
    #[serde(default)]
    pub severities: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub min_win_chance_loss: Option<f64>,
    #[serde(default)]
    #[specta(optional)]
    pub tag_filter: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub phase_filter: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub max_new_cards: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsSyncResult {
    pub added_cards: u32,
    pub already_enrolled: u32,
    pub total_deck_size: u32,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SrsQueueRequest {
    pub player_name: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_db: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub tag_filter: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub phase_filter: Option<String>,
    pub limit: u32,
    #[serde(default)]
    pub include_new: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsDeckStats {
    pub total_cards: u32,
    pub due_now: u32,
    pub new_cards: u32,
    pub learning_cards: u32,
    pub review_cards: u32,
    pub reviewed_today: u32,
    pub retention_rate_30d: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsQueueCard {
    pub moment_id: String,
    pub state: String,
    pub due_at: Option<String>,
    pub stability: f64,
    pub difficulty: f64,
    pub reps: i32,
    pub lapses: i32,
    pub last_review: Option<String>,
    pub source_db: String,
    pub source_game_id: i32,
    pub player_name: String,
    pub player_color: String,
    pub opponent_name: Option<String>,
    pub played_at: Option<String>,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub time_control: Option<String>,
    pub result: String,
    pub ply: i32,
    pub fen_before: String,
    pub played_uci: String,
    pub played_san: String,
    pub best_uci: String,
    pub best_san: String,
    pub best_pv_uci: String,
    pub eval_before_cp: i32,
    pub eval_after_cp: i32,
    pub win_chance_loss: f64,
    pub severity: String,
    pub phase: String,
    pub tactical_tags: Vec<String>,
    pub context_move_san: Option<String>,
    pub intervals: SrsIntervalPreview,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsQueueResponse {
    pub stats: SrsDeckStats,
    pub cards: Vec<SrsQueueCard>,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SrsReviewRequest {
    pub moment_id: String,
    pub rating: String,
    #[serde(default)]
    pub wrong_attempts: u32,
    #[serde(default)]
    pub hint_level_used: u32,
    #[serde(default)]
    #[specta(optional)]
    pub solve_time_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SrsReviewResult {
    pub moment_id: String,
    pub state: String,
    pub due_at: String,
    pub stability: f64,
    pub difficulty: f64,
    pub reps: i32,
    pub lapses: i32,
    pub interval_days: f64,
    pub stats: SrsDeckStats,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct SimilarPuzzlesRequest {
    pub puzzle_db_path: PathBuf,
    pub tags: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub target_rating: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub rating_tolerance: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub limit: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SimilarPuzzleItem {
    pub id: i32,
    pub fen: String,
    pub moves: String,
    pub rating: i32,
    pub popularity: i32,
    pub matched_themes: Vec<String>,
}

// ---------------------------------------------------------------------------
// FSRS-4.5 pure scheduling implementation
// ---------------------------------------------------------------------------

fn sanitize_retention(desired_retention: f64) -> f64 {
    if desired_retention.is_finite() {
        desired_retention.clamp(MIN_RETENTION, MAX_RETENTION)
    } else {
        DEFAULT_DESIRED_RETENTION
    }
}

fn sanitize_stability(stability: f64) -> f64 {
    if stability.is_finite() {
        stability.clamp(MIN_STABILITY, MAX_STABILITY)
    } else {
        MIN_STABILITY
    }
}

fn sanitize_difficulty(difficulty: f64) -> f64 {
    if difficulty.is_finite() {
        difficulty.clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
    } else {
        FSRS_W[4].clamp(MIN_DIFFICULTY, MAX_DIFFICULTY)
    }
}

fn initial_stability(rating: SrsRating) -> f64 {
    let idx = (rating as usize).saturating_sub(1).min(3);
    sanitize_stability(FSRS_W[idx])
}

fn initial_difficulty(rating: SrsRating) -> f64 {
    let g = rating.grade_f64();
    let d0 = FSRS_W[4] - (g - 3.0) * FSRS_W[5];
    sanitize_difficulty(d0)
}

fn next_difficulty(current_d: f64, rating: SrsRating) -> f64 {
    let g = rating.grade_f64();
    let d_prime = (current_d - FSRS_W[6] * (g - 3.0)).clamp(MIN_DIFFICULTY, MAX_DIFFICULTY);
    let d0_good = initial_difficulty(SrsRating::Good);
    let mean_reverted = FSRS_W[7] * d0_good + (1.0 - FSRS_W[7]) * d_prime;
    sanitize_difficulty(mean_reverted)
}

fn compute_elapsed_days(card: &SrsCardState, now_utc: DateTime<Utc>) -> f64 {
    if card.state == SrsState::New {
        return 0.0;
    }
    let Some(last_review) = card.last_review else {
        return 0.0;
    };
    let delta = now_utc - last_review;
    let whole_secs = delta.num_seconds();
    if whole_secs < 0 {
        return 0.0;
    }
    let subsec_nanos = (delta - Duration::seconds(whole_secs))
        .num_nanoseconds()
        .unwrap_or(0)
        .max(0);
    let total_secs = (whole_secs as f64) + (subsec_nanos as f64 * 1e-9);
    if total_secs.is_finite() && total_secs > 0.0 {
        total_secs / 86_400.0
    } else {
        0.0
    }
}

/// FSRS-4.5 power-law forgetting curve: `R = (1 + t / (9 * S))^(-1)`.
fn compute_retrievability(elapsed_days: f64, stability: f64) -> f64 {
    let t = if elapsed_days.is_finite() && elapsed_days > 0.0 {
        elapsed_days
    } else {
        0.0
    };
    let s = stability.max(MIN_STABILITY);
    let r = (1.0 + t / (9.0 * s)).powf(-1.0);
    if r.is_finite() {
        r.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Inverse of FSRS-4.5 retention curve: `t = 9 * S * (1 / R - 1)`.
fn raw_interval_days(stability: f64, desired_retention: f64) -> f64 {
    let s = sanitize_stability(stability);
    let r = sanitize_retention(desired_retention);
    let raw = 9.0 * s * (1.0 / r - 1.0);
    if raw.is_finite() {
        raw.clamp(0.0, MAX_INTERVAL_DAYS)
    } else {
        MAX_INTERVAL_DAYS
    }
}

fn recall_stability(s_prev: f64, new_d: f64, retrievability: f64, rating: SrsRating) -> f64 {
    let hard_penalty = if rating == SrsRating::Hard {
        FSRS_W[15]
    } else {
        1.0
    };
    let easy_bonus = if rating == SrsRating::Easy {
        FSRS_W[16]
    } else {
        1.0
    };
    let growth = FSRS_W[8].exp()
        * (11.0 - new_d)
        * s_prev.powf(-FSRS_W[9])
        * ((FSRS_W[10] * (1.0 - retrievability)).exp() - 1.0)
        * hard_penalty
        * easy_bonus;
    let factor = if growth.is_finite() {
        growth.max(0.0)
    } else {
        MAX_STABILITY
    };
    sanitize_stability(s_prev * (1.0 + factor))
}

fn forget_stability(s_prev: f64, new_d: f64, retrievability: f64) -> f64 {
    let s_f = FSRS_W[11]
        * new_d.powf(-FSRS_W[12])
        * ((s_prev + 1.0).powf(FSRS_W[13]) - 1.0)
        * (FSRS_W[14] * (1.0 - retrievability)).exp();
    let clamped_upper = s_prev.clamp(MIN_STABILITY, MAX_STABILITY);
    if s_f.is_finite() {
        s_f.clamp(MIN_STABILITY, clamped_upper)
    } else {
        MIN_STABILITY
    }
}

/// Computes strictly monotonic `(again, hard, good, easy)` intervals in days
/// satisfying `0 < again < hard <= good < easy <= MAX_INTERVAL_DAYS`.
fn compute_monotonic_intervals(
    s_hard: f64,
    s_good: f64,
    s_easy: f64,
    desired_retention: f64,
) -> (f64, f64, f64, f64) {
    let again_days = AGAIN_STEP_DAYS;
    let good_days = raw_interval_days(s_good, desired_retention).clamp(1.0, MAX_INTERVAL_DAYS - 1.0);
    let hard_days = raw_interval_days(s_hard, desired_retention).clamp(MIN_HARD_DAYS, good_days);
    let easy_days = raw_interval_days(s_easy, desired_retention)
        .max(good_days + 1.0)
        .min(MAX_INTERVAL_DAYS);

    (again_days, hard_days, good_days, easy_days)
}

pub fn schedule_fsrs(
    card: &SrsCardState,
    rating: SrsRating,
    now_utc: DateTime<Utc>,
    desired_retention: f64,
) -> SrsScheduleOutput {
    let retention = sanitize_retention(desired_retention);
    let new_reps = card.reps.max(0).saturating_add(1);
    let base_lapses = card.lapses.max(0);

    let (new_state, new_stability, new_difficulty, new_lapses, interval_days) =
        if card.state == SrsState::New {
            let s_hard = initial_stability(SrsRating::Hard);
            let s_good = initial_stability(SrsRating::Good);
            let s_easy = initial_stability(SrsRating::Easy);
            let (again_ivl, hard_ivl, good_ivl, easy_ivl) =
                compute_monotonic_intervals(s_hard, s_good, s_easy, retention);

            let s0 = initial_stability(rating);
            let d0 = initial_difficulty(rating);
            match rating {
                SrsRating::Again => (SrsState::Learning, s0, d0, base_lapses, again_ivl),
                SrsRating::Hard => (SrsState::Learning, s0, d0, base_lapses, hard_ivl),
                SrsRating::Good => (SrsState::Review, s0, d0, base_lapses, good_ivl),
                SrsRating::Easy => (SrsState::Review, s0, d0, base_lapses, easy_ivl),
            }
        } else {
            let s_prev = sanitize_stability(card.stability);
            let d_prev = sanitize_difficulty(card.difficulty);
            let elapsed_days = compute_elapsed_days(card, now_utc);
            let retrievability = compute_retrievability(elapsed_days, s_prev);

            let d_again = next_difficulty(d_prev, SrsRating::Again);
            let d_hard = next_difficulty(d_prev, SrsRating::Hard);
            let d_good = next_difficulty(d_prev, SrsRating::Good);
            let d_easy = next_difficulty(d_prev, SrsRating::Easy);

            let s_again = forget_stability(s_prev, d_again, retrievability);
            let s_hard = recall_stability(s_prev, d_hard, retrievability, SrsRating::Hard);
            let s_good = recall_stability(s_prev, d_good, retrievability, SrsRating::Good);
            let s_easy = recall_stability(s_prev, d_easy, retrievability, SrsRating::Easy);

            let (again_ivl, hard_ivl, good_ivl, easy_ivl) =
                compute_monotonic_intervals(s_hard, s_good, s_easy, retention);

            match rating {
                SrsRating::Again => {
                    let (state, lapses) = if card.state == SrsState::Review {
                        (SrsState::Relearning, base_lapses.saturating_add(1))
                    } else {
                        (SrsState::Learning, base_lapses)
                    };
                    (state, s_again, d_again, lapses, again_ivl)
                }
                SrsRating::Hard => (SrsState::Review, s_hard, d_hard, base_lapses, hard_ivl),
                SrsRating::Good => (SrsState::Review, s_good, d_good, base_lapses, good_ivl),
                SrsRating::Easy => (SrsState::Review, s_easy, d_easy, base_lapses, easy_ivl),
            }
        };

    let delay_secs = (interval_days * 86_400.0).round() as i64;
    let next_due_at = now_utc + Duration::seconds(delay_secs.max(1));

    SrsScheduleOutput {
        state: new_state,
        stability: new_stability,
        difficulty: new_difficulty,
        reps: new_reps,
        lapses: new_lapses,
        interval_days,
        next_due_at,
    }
}

pub fn preview_intervals(card: &SrsCardState, now_utc: DateTime<Utc>) -> SrsIntervalPreview {
    let again = schedule_fsrs(card, SrsRating::Again, now_utc, DEFAULT_DESIRED_RETENTION);
    let hard = schedule_fsrs(card, SrsRating::Hard, now_utc, DEFAULT_DESIRED_RETENTION);
    let good = schedule_fsrs(card, SrsRating::Good, now_utc, DEFAULT_DESIRED_RETENTION);
    let easy = schedule_fsrs(card, SrsRating::Easy, now_utc, DEFAULT_DESIRED_RETENTION);

    SrsIntervalPreview {
        again_hours: again.interval_days * 24.0,
        hard_hours: hard.interval_days * 24.0,
        good_hours: good.interval_days * 24.0,
        easy_hours: easy.interval_days * 24.0,
    }
}

// ---------------------------------------------------------------------------
// Drill move validation (`evaluate_drill_attempt`)
// ---------------------------------------------------------------------------

fn parse_position(fen_str: &str) -> Result<Chess, Error> {
    let fen: Fen = fen_str.trim().parse()?;
    let setup = fen.as_setup().clone();
    let castling_mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)?;
    Ok(pos)
}

fn normalize_uci(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn extract_pv_followups(
    pos_before: &Chess,
    best_norm: &str,
    best_pv_uci: &str,
) -> (Option<String>, Option<String>) {
    let pv_tokens: Vec<String> = best_pv_uci
        .split_whitespace()
        .map(normalize_uci)
        .filter(|tok| !tok.is_empty())
        .collect();

    if pv_tokens.len() < 2 {
        return (None, None);
    }

    let mut sim_pos = pos_before.clone();

    let first_move = match UciMove::from_ascii(pv_tokens[0].as_bytes())
        .ok()
        .and_then(|uci| uci.to_move(&sim_pos).ok())
    {
        Some(mv) => mv,
        None => return (None, None),
    };

    let matches_best = pv_tokens[0] == best_norm
        || UciMove::from_ascii(best_norm.as_bytes())
            .ok()
            .and_then(|uci| uci.to_move(&sim_pos).ok())
            .is_some_and(|bm| bm == first_move);

    if !matches_best {
        return (None, None);
    }

    sim_pos.play_unchecked(first_move);

    let reply_move = match UciMove::from_ascii(pv_tokens[1].as_bytes())
        .ok()
        .and_then(|uci| uci.to_move(&sim_pos).ok())
    {
        Some(mv) => mv,
        None => return (None, None),
    };
    let opponent_reply_uci = Some(pv_tokens[1].clone());
    sim_pos.play_unchecked(reply_move);

    let next_player_uci = pv_tokens.get(2).and_then(|tok| {
        let uci = UciMove::from_ascii(tok.as_bytes()).ok()?;
        uci.to_move(&sim_pos).ok()?;
        Some(tok.clone())
    });

    (opponent_reply_uci, next_player_uci)
}

fn suggest_rating(
    status: &str,
    wrong_attempts: u32,
    hint_level_used: u32,
    solve_time_sec: Option<f64>,
) -> &'static str {
    if status == "repeated_blunder" || wrong_attempts >= 2 || hint_level_used >= 3 {
        SrsRating::Again.as_str()
    } else if wrong_attempts == 1 || hint_level_used == 2 {
        SrsRating::Hard.as_str()
    } else if status == "best"
        && wrong_attempts == 0
        && hint_level_used == 0
        && solve_time_sec.is_some_and(|t| t.is_finite() && (0.0..=15.0).contains(&t))
    {
        SrsRating::Easy.as_str()
    } else {
        SrsRating::Good.as_str()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_drill_attempt(
    fen_before: &str,
    original_played_uci: &str,
    best_uci: &str,
    best_pv_uci: &str,
    candidate_uci: &str,
    wrong_attempts: u32,
    hint_level_used: u32,
    solve_time_sec: Option<f64>,
) -> Result<SrsMoveCheckResult, Error> {
    let pos = parse_position(fen_before)?;

    let cand_norm = normalize_uci(candidate_uci);
    let best_norm = normalize_uci(best_uci);
    let played_norm = normalize_uci(original_played_uci);

    let cand_move = if cand_norm.is_empty() {
        None
    } else {
        UciMove::from_ascii(cand_norm.as_bytes())
            .ok()
            .and_then(|uci| uci.to_move(&pos).ok())
    };

    let Some(cand_mv) = cand_move else {
        let status = "illegal";
        let suggested = suggest_rating(status, wrong_attempts, hint_level_used, solve_time_sec);
        return Ok(SrsMoveCheckResult {
            status: status.to_string(),
            candidate_san: None,
            expected_best_san: None,
            opponent_reply_uci: None,
            next_player_uci: None,
            suggested_rating: suggested.to_string(),
            feedback: format!(
                "Move '{}' is not legal in this position.",
                candidate_uci.trim()
            ),
        });
    };

    let candidate_san_str = SanPlus::from_move(pos.clone(), cand_mv).to_string();

    let best_move = if best_norm.is_empty() {
        None
    } else {
        UciMove::from_ascii(best_norm.as_bytes())
            .ok()
            .and_then(|uci| uci.to_move(&pos).ok())
    };
    let played_move = if played_norm.is_empty() {
        None
    } else {
        UciMove::from_ascii(played_norm.as_bytes())
            .ok()
            .and_then(|uci| uci.to_move(&pos).ok())
    };

    let is_best = (!best_norm.is_empty() && cand_norm == best_norm)
        || best_move.is_some_and(|bm| bm == cand_mv);
    let is_repeated_blunder = !is_best
        && ((!played_norm.is_empty() && cand_norm == played_norm)
            || played_move.is_some_and(|pm| pm == cand_mv));

    let status = if is_best {
        "best"
    } else if is_repeated_blunder {
        "repeated_blunder"
    } else {
        "incorrect"
    };

    let (expected_best_san, opponent_reply_uci, next_player_uci) = if is_best {
        let (reply, next_player) = extract_pv_followups(&pos, &best_norm, best_pv_uci);
        (Some(candidate_san_str.clone()), reply, next_player)
    } else {
        // Anti-spoiler: never leak the solution SAN or PV continuation on non-best attempts.
        (None, None, None)
    };

    let suggested = suggest_rating(status, wrong_attempts, hint_level_used, solve_time_sec);
    let feedback = match status {
        "best" => format!("Excellent! {candidate_san_str} is the best move."),
        "repeated_blunder" => format!(
            "You played {candidate_san_str} again — that was the original blunder from your game. Look for a stronger continuation."
        ),
        _ => format!(
            "{candidate_san_str} is legal, but there is a stronger move here. Try again or use a hint."
        ),
    };

    Ok(SrsMoveCheckResult {
        status: status.to_string(),
        candidate_san: Some(candidate_san_str),
        expected_best_san,
        opponent_reply_uci,
        next_player_uci,
        suggested_rating: suggested.to_string(),
        feedback,
    })
}

// ---------------------------------------------------------------------------
// Similar Lichess Puzzles Search (`find_similar_puzzles`)
// ---------------------------------------------------------------------------

pub fn coach_tag_to_lichess_themes(tag: &str) -> &'static [&'static str] {
    match tag.trim().to_ascii_lowercase().as_str() {
        "hanging_piece" => &["hangingPiece", "capturingDefender"],
        "missed_tactic" => &["fork", "pin", "skewer", "discoveredAttack", "doubleCheck"],
        "prophylaxis_failure" => &["defensiveMove", "quietMove", "intermezzo"],
        "allowed_mate" | "missed_mate" => &["mateIn1", "mateIn2", "mateIn3", "backRankMate"],
        "bad_trade" => &["capturingDefender", "trappedPiece", "attraction"],
        "endgame_rook" => &["rookEndgame"],
        "endgame_pawn" => &["pawnEndgame"],
        "endgame_minor" => &["bishopEndgame", "knightEndgame"],
        "endgame_queen" => &["queenEndgame"],
        "endgame_heavy_or_mixed" => &["endgame"],
        _ => &[],
    }
}

fn is_legacy_sqlite_database(path: &Path) -> Result<bool, std::io::Error> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 16];
    let mut read_total = 0;
    while read_total < header.len() {
        let n = file.read(&mut header[read_total..])?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    Ok(read_total == header.len() && &header == b"SQLite format 3\0")
}

fn open_puzzle_db_readonly(path: &Path) -> Result<Connection, Error> {
    if !path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Puzzle database not found: {}", path.display()),
        )
        .into());
    }
    if is_legacy_sqlite_database(path)? {
        return Err(std::io::Error::other(
            "This puzzle database uses the old SQLite format. Download the latest DuckDB puzzle database.",
        )
        .into());
    }
    let config = Config::default().access_mode(AccessMode::ReadOnly)?;
    Ok(Connection::open_with_flags(path, config)?)
}

pub fn find_similar_puzzles(
    puzzle_db_path: &Path,
    tags: &[String],
    target_rating: Option<i32>,
    rating_tolerance: i32,
    limit: u32,
) -> Result<Vec<SimilarPuzzleItem>, Error> {
    let conn = open_puzzle_db_readonly(puzzle_db_path)?;

    let mut themes: Vec<&'static str> = Vec::new();
    for tag in tags {
        for &theme in coach_tag_to_lichess_themes(tag) {
            if !themes.contains(&theme) {
                themes.push(theme);
            }
        }
    }

    if themes.is_empty() {
        return Ok(Vec::new());
    }

    let effective_limit = if limit == 0 {
        DEFAULT_SIMILAR_PUZZLES_LIMIT
    } else {
        limit.min(MAX_SIMILAR_PUZZLES_LIMIT)
    };
    let effective_tolerance = rating_tolerance.max(0);

    let placeholders = vec!["?"; themes.len()].join(", ");
    let mut sql = format!(
        "SELECT
            p.id,
            p.fen,
            p.moves,
            p.rating,
            p.popularity,
            string_agg(DISTINCT t.name, ',') AS matched_themes
         FROM puzzles p
         JOIN puzzle_themes pt ON pt.puzzle_id = p.id
         JOIN themes t ON t.id = pt.theme_id
         WHERE t.name IN ({placeholders})"
    );

    let mut bind_values: Vec<Value> = themes.iter().map(|t| Value::Text((*t).to_string())).collect();

    if let Some(target) = target_rating {
        let min_rating = target.saturating_sub(effective_tolerance);
        let max_rating = target.saturating_add(effective_tolerance);
        sql.push_str(" AND p.rating BETWEEN ? AND ?");
        bind_values.push(Value::Int(min_rating));
        bind_values.push(Value::Int(max_rating));
    }

    sql.push_str(
        " GROUP BY p.id, p.fen, p.moves, p.rating, p.popularity
          ORDER BY p.popularity DESC, p.id ASC
          LIMIT ?",
    );
    bind_values.push(Value::BigInt(i64::from(effective_limit)));

    let mut stmt = conn.prepare(&sql).map_err(|err| {
        std::io::Error::other(format!(
            "Incompatible puzzle database schema (expected puzzles, themes, puzzle_themes): {err}"
        ))
    })?;

    let mut rows = stmt.query(params_from_iter(bind_values))?;
    let mut items = Vec::new();
    while let Some(row) = rows.next()? {
        let raw_themes: Option<String> = row.get(5)?;
        let mut matched_themes: Vec<String> = raw_themes
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        matched_themes.sort();
        matched_themes.dedup();

        items.push(SimilarPuzzleItem {
            id: row.get(0)?,
            fen: row.get(1)?,
            moves: row.get(2)?,
            rating: row.get(3)?,
            popularity: row.get(4)?,
            matched_themes,
        });
    }

    Ok(items)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn sample_time() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-01-15T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }

    fn new_card() -> SrsCardState {
        SrsCardState {
            state: SrsState::New,
            stability: 0.0,
            difficulty: 5.0,
            reps: 0,
            lapses: 0,
            last_review: None,
        }
    }

    #[test]
    fn fsrs_state_and_rating_roundtrip() {
        for state in [
            SrsState::New,
            SrsState::Learning,
            SrsState::Review,
            SrsState::Relearning,
        ] {
            assert_eq!(SrsState::parse(state.as_str()).unwrap(), state);
            assert_eq!(
                SrsState::parse(&state.as_str().to_uppercase()).unwrap(),
                state
            );
        }
        assert!(SrsState::parse("invalid").is_err());

        for rating in [
            SrsRating::Again,
            SrsRating::Hard,
            SrsRating::Good,
            SrsRating::Easy,
        ] {
            assert_eq!(SrsRating::parse(rating.as_str()).unwrap(), rating);
            assert_eq!(
                SrsRating::parse(&rating.as_str().to_uppercase()).unwrap(),
                rating
            );
        }
        assert!(SrsRating::parse("perfect").is_err());
    }

    #[test]
    fn fsrs_new_card_all_four_ratings_monotonic_and_bounded() {
        let now = sample_time();
        let card = new_card();

        let again = schedule_fsrs(&card, SrsRating::Again, now, DEFAULT_DESIRED_RETENTION);
        let hard = schedule_fsrs(&card, SrsRating::Hard, now, DEFAULT_DESIRED_RETENTION);
        let good = schedule_fsrs(&card, SrsRating::Good, now, DEFAULT_DESIRED_RETENTION);
        let easy = schedule_fsrs(&card, SrsRating::Easy, now, DEFAULT_DESIRED_RETENTION);

        assert_eq!(again.state, SrsState::Learning);
        assert_eq!(hard.state, SrsState::Learning);
        assert_eq!(good.state, SrsState::Review);
        assert_eq!(easy.state, SrsState::Review);

        for out in [&again, &hard, &good, &easy] {
            assert_eq!(out.reps, 1);
            assert_eq!(out.lapses, 0);
            assert!(out.stability.is_finite());
            assert!(out.difficulty.is_finite());
            assert!(out.interval_days.is_finite());
            assert!((MIN_STABILITY..=MAX_STABILITY).contains(&out.stability));
            assert!((MIN_DIFFICULTY..=MAX_DIFFICULTY).contains(&out.difficulty));
            assert!(out.next_due_at > now);
        }

        assert!(again.interval_days < hard.interval_days);
        assert!(hard.interval_days <= good.interval_days);
        assert!(good.interval_days >= 1.0);
        assert!(good.interval_days < easy.interval_days);
        assert!(easy.interval_days >= good.interval_days + 1.0);

        let preview = preview_intervals(&card, now);
        assert!(preview.again_hours.is_finite());
        assert!(preview.again_hours < preview.hard_hours);
        assert!(preview.hard_hours <= preview.good_hours);
        assert!(preview.good_hours < preview.easy_hours);
    }

    #[test]
    fn fsrs_review_growth_and_lapse_behavior() {
        let mut now = sample_time();
        let mut card = new_card();

        // First review: Good -> graduates to Review
        let out1 = schedule_fsrs(&card, SrsRating::Good, now, DEFAULT_DESIRED_RETENTION);
        assert_eq!(out1.state, SrsState::Review);
        assert_eq!(out1.reps, 1);
        assert_eq!(out1.lapses, 0);
        let first_interval = out1.interval_days;

        // Advance time to due date and review Good again -> stability & interval grow strongly
        card = SrsCardState {
            state: out1.state,
            stability: out1.stability,
            difficulty: out1.difficulty,
            reps: out1.reps,
            lapses: out1.lapses,
            last_review: Some(now),
        };
        now = out1.next_due_at;

        let out2 = schedule_fsrs(&card, SrsRating::Good, now, DEFAULT_DESIRED_RETENTION);
        assert_eq!(out2.state, SrsState::Review);
        assert_eq!(out2.reps, 2);
        assert_eq!(out2.lapses, 0);
        assert!(out2.stability > out1.stability);
        assert!(out2.interval_days > first_interval);

        // Advance time and review Good a third time -> keeps growing
        card = SrsCardState {
            state: out2.state,
            stability: out2.stability,
            difficulty: out2.difficulty,
            reps: out2.reps,
            lapses: out2.lapses,
            last_review: Some(now),
        };
        now = out2.next_due_at;

        let out3 = schedule_fsrs(&card, SrsRating::Good, now, DEFAULT_DESIRED_RETENTION);
        assert!(out3.stability > out2.stability);
        assert!(out3.interval_days > out2.interval_days);

        // Advance time and lapse with Again -> Relearning, lapses += 1, stability drops, short delay
        card = SrsCardState {
            state: out3.state,
            stability: out3.stability,
            difficulty: out3.difficulty,
            reps: out3.reps,
            lapses: out3.lapses,
            last_review: Some(now),
        };
        now = out3.next_due_at;

        let preview = preview_intervals(&card, now);
        assert!(preview.again_hours < preview.hard_hours);
        assert!(preview.hard_hours <= preview.good_hours);
        assert!(preview.good_hours < preview.easy_hours);

        let lapsed = schedule_fsrs(&card, SrsRating::Again, now, DEFAULT_DESIRED_RETENTION);
        assert_eq!(lapsed.state, SrsState::Relearning);
        assert_eq!(lapsed.lapses, 1);
        assert_eq!(lapsed.reps, 4);
        assert!(lapsed.stability < out3.stability);
        assert!(lapsed.stability >= MIN_STABILITY);
        assert!((lapsed.interval_days - AGAIN_STEP_DAYS).abs() < 1e-9);

        // Another Again while in Relearning does NOT increment lapses again
        let relearning_card = SrsCardState {
            state: lapsed.state,
            stability: lapsed.stability,
            difficulty: lapsed.difficulty,
            reps: lapsed.reps,
            lapses: lapsed.lapses,
            last_review: Some(now),
        };
        let lapsed_again =
            schedule_fsrs(&relearning_card, SrsRating::Again, now, DEFAULT_DESIRED_RETENTION);
        assert_eq!(lapsed_again.state, SrsState::Learning);
        assert_eq!(lapsed_again.lapses, 1);

        // Preview right at elapsed_days == 0 and on extreme/corrupted inputs stays finite & monotonic
        for extreme in [
            relearning_card,
            SrsCardState {
                state: SrsState::Review,
                stability: f64::NAN,
                difficulty: f64::INFINITY,
                reps: 5,
                lapses: 0,
                last_review: Some(now),
            },
            SrsCardState {
                state: SrsState::Review,
                stability: 1e9,
                difficulty: 1.0,
                reps: 50,
                lapses: 0,
                last_review: Some(now - Duration::days(5000)),
            },
        ] {
            let p = preview_intervals(&extreme, now);
            assert!(p.again_hours.is_finite() && p.again_hours > 0.0);
            assert!(p.hard_hours.is_finite());
            assert!(p.good_hours.is_finite());
            assert!(p.easy_hours.is_finite() && p.easy_hours <= MAX_INTERVAL_DAYS * 24.0);
            assert!(p.again_hours < p.hard_hours);
            assert!(p.hard_hours <= p.good_hours);
            assert!(p.good_hours < p.easy_hours);
        }
    }

    #[test]
    fn evaluate_drill_attempt_statuses_pv_and_rating_rules() {
        let start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let best_pv = "e2e4 e7e5 g1f3";

        // 1. Best move, fast solve, 0 wrong, 0 hints -> "best" + "easy" + PV followups
        let res_best = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "  E2E4 ",
            0,
            0,
            Some(9.5),
        )
        .unwrap();
        assert_eq!(res_best.status, "best");
        assert_eq!(res_best.candidate_san.as_deref(), Some("e4"));
        assert_eq!(res_best.expected_best_san.as_deref(), Some("e4"));
        assert_eq!(res_best.opponent_reply_uci.as_deref(), Some("e7e5"));
        assert_eq!(res_best.next_player_uci.as_deref(), Some("g1f3"));
        assert_eq!(res_best.suggested_rating, "easy");

        // 2. Best move, slow solve or 1 hint -> "good"
        let res_good = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            0,
            1,
            Some(5.0),
        )
        .unwrap();
        assert_eq!(res_good.status, "best");
        assert_eq!(res_good.suggested_rating, "good");

        let res_slow = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            0,
            0,
            Some(25.0),
        )
        .unwrap();
        assert_eq!(res_slow.suggested_rating, "good");

        // 3. Best move after 1 wrong attempt or hint level 2 -> "hard"
        let res_hard_wrong = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            1,
            0,
            Some(4.0),
        )
        .unwrap();
        assert_eq!(res_hard_wrong.suggested_rating, "hard");

        let res_hard_hint = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            0,
            2,
            Some(4.0),
        )
        .unwrap();
        assert_eq!(res_hard_hint.suggested_rating, "hard");

        // 4. Best move after >=2 wrong attempts or hint level >=3 -> "again"
        let res_again_wrong = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            2,
            0,
            Some(4.0),
        )
        .unwrap();
        assert_eq!(res_again_wrong.suggested_rating, "again");

        let res_again_hint = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e4",
            0,
            3,
            Some(4.0),
        )
        .unwrap();
        assert_eq!(res_again_hint.suggested_rating, "again");

        // 5. Repeated blunder -> "repeated_blunder", rating "again", anti-spoiler (no best SAN/PV)
        let res_blunder = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "f2f3",
            0,
            0,
            Some(3.0),
        )
        .unwrap();
        assert_eq!(res_blunder.status, "repeated_blunder");
        assert_eq!(res_blunder.candidate_san.as_deref(), Some("f3"));
        assert_eq!(res_blunder.expected_best_san, None);
        assert_eq!(res_blunder.opponent_reply_uci, None);
        assert_eq!(res_blunder.next_player_uci, None);
        assert_eq!(res_blunder.suggested_rating, "again");

        // 6. Legal incorrect move -> "incorrect", anti-spoiler, not "easy"
        let res_incorrect = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "d2d4",
            0,
            0,
            Some(3.0),
        )
        .unwrap();
        assert_eq!(res_incorrect.status, "incorrect");
        assert_eq!(res_incorrect.candidate_san.as_deref(), Some("d4"));
        assert_eq!(res_incorrect.expected_best_san, None);
        assert_eq!(res_incorrect.opponent_reply_uci, None);
        assert_eq!(res_incorrect.next_player_uci, None);
        assert_eq!(res_incorrect.suggested_rating, "good");

        // 7. Illegal move -> "illegal", candidate_san None, anti-spoiler
        let res_illegal = evaluate_drill_attempt(
            start_fen,
            "f2f3",
            "e2e4",
            best_pv,
            "e2e5",
            1,
            0,
            None,
        )
        .unwrap();
        assert_eq!(res_illegal.status, "illegal");
        assert_eq!(res_illegal.candidate_san, None);
        assert_eq!(res_illegal.expected_best_san, None);
        assert_eq!(res_illegal.suggested_rating, "hard");
    }

    #[test]
    fn evaluate_drill_attempt_promotion_normalization() {
        let promo_fen = "8/4P2k/8/8/8/8/8/4K3 w - - 0 1";
        let best_pv = "e7e8q h7g7 e8e6";

        let res_promo = evaluate_drill_attempt(
            promo_fen,
            "e1d1",
            "e7e8q",
            best_pv,
            "E7E8Q",
            0,
            0,
            Some(6.0),
        )
        .unwrap();
        assert_eq!(res_promo.status, "best");
        assert_eq!(res_promo.candidate_san.as_deref(), Some("e8=Q"));
        assert_eq!(res_promo.expected_best_san.as_deref(), Some("e8=Q"));
        assert_eq!(res_promo.opponent_reply_uci.as_deref(), Some("h7g7"));
        assert_eq!(res_promo.next_player_uci.as_deref(), Some("e8e6"));
        assert_eq!(res_promo.suggested_rating, "easy");

        // Underpromotion when queen promotion was best -> incorrect
        let res_under = evaluate_drill_attempt(
            promo_fen,
            "e1d1",
            "e7e8q",
            best_pv,
            "e7e8n",
            1,
            0,
            None,
        )
        .unwrap();
        assert_eq!(res_under.status, "incorrect");
        assert_eq!(res_under.candidate_san.as_deref(), Some("e8=N"));
        assert_eq!(res_under.expected_best_san, None);
    }

    #[test]
    fn coach_tag_mapping_matches_contract() {
        assert_eq!(
            coach_tag_to_lichess_themes("hanging_piece"),
            &["hangingPiece", "capturingDefender"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("missed_tactic"),
            &["fork", "pin", "skewer", "discoveredAttack", "doubleCheck"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("prophylaxis_failure"),
            &["defensiveMove", "quietMove", "intermezzo"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("allowed_mate"),
            &["mateIn1", "mateIn2", "mateIn3", "backRankMate"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("missed_mate"),
            &["mateIn1", "mateIn2", "mateIn3", "backRankMate"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("bad_trade"),
            &["capturingDefender", "trappedPiece", "attraction"]
        );
        assert_eq!(coach_tag_to_lichess_themes("endgame_rook"), &["rookEndgame"]);
        assert_eq!(coach_tag_to_lichess_themes("endgame_pawn"), &["pawnEndgame"]);
        assert_eq!(
            coach_tag_to_lichess_themes("endgame_minor"),
            &["bishopEndgame", "knightEndgame"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("endgame_queen"),
            &["queenEndgame"]
        );
        assert_eq!(
            coach_tag_to_lichess_themes("endgame_heavy_or_mixed"),
            &["endgame"]
        );
        assert!(coach_tag_to_lichess_themes("unmapped_tag").is_empty());
    }

    #[test]
    fn find_similar_puzzles_queries_readonly_and_filters_accurately() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("puzzles.duckdb");

        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE puzzles (
                    id INTEGER PRIMARY KEY,
                    fen VARCHAR NOT NULL,
                    moves VARCHAR NOT NULL,
                    rating INTEGER NOT NULL,
                    rating_deviation INTEGER NOT NULL,
                    popularity INTEGER NOT NULL,
                    nb_plays INTEGER NOT NULL
                );
                CREATE TABLE themes (
                    id INTEGER PRIMARY KEY,
                    name VARCHAR NOT NULL UNIQUE
                );
                CREATE TABLE puzzle_themes (
                    puzzle_id INTEGER NOT NULL,
                    theme_id INTEGER NOT NULL
                );

                INSERT INTO themes VALUES
                    (1, 'hangingPiece'),
                    (2, 'capturingDefender'),
                    (3, 'rookEndgame'),
                    (4, 'fork');

                INSERT INTO puzzles VALUES
                    (101, '8/8/8/8/8/8/R7/4K2k w - - 0 1', 'a2a8 h1h2', 1520, 75, 95, 500),
                    (102, '4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1', 'd2d5 e8e7', 1650, 80, 99, 900),
                    (103, '8/8/8/8/8/8/R7/4K2k w - - 0 1', 'a2a8 h1h2', 2200, 75, 100, 1200),
                    (104, '4k3/8/8/8/8/5N2/8/4K3 w - - 0 1', 'f3e5 e8e7', 1500, 75, 98, 700);

                INSERT INTO puzzle_themes VALUES
                    (101, 1),
                    (101, 3),
                    (102, 2),
                    (103, 3),
                    (104, 4);",
            )
            .unwrap();
        }

        // Query hanging_piece + endgame_rook near 1550 +/- 200 -> matches 102 (pop 99) and 101 (pop 95).
        // Excludes 103 (rating 2200 outside [1350, 1750]) and 104 (fork theme not matched).
        let tags = vec!["hanging_piece".to_string(), "endgame_rook".to_string()];
        let results = find_similar_puzzles(&db_path, &tags, Some(1550), 200, 10).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, 102);
        assert_eq!(results[0].popularity, 99);
        assert_eq!(results[0].matched_themes, vec!["capturingDefender"]);

        assert_eq!(results[1].id, 101);
        assert_eq!(results[1].popularity, 95);
        assert_eq!(
            results[1].matched_themes,
            vec!["hangingPiece", "rookEndgame"]
        );

        // Concurrent ReadOnly access succeeds (verifies ReadOnly mode doesn't acquire write lock).
        let second_ro = Connection::open_with_flags(
            &db_path,
            Config::default().access_mode(AccessMode::ReadOnly).unwrap(),
        )
        .unwrap();
        let results_while_ro_open =
            find_similar_puzzles(&db_path, &tags, None, 200, 0).unwrap();
        assert_eq!(results_while_ro_open.len(), 3);
        assert_eq!(results_while_ro_open[0].id, 103); // highest popularity without Elo filter
        drop(second_ro);

        // Unmapped tags return empty Vec without error.
        let empty =
            find_similar_puzzles(&db_path, &["unknown_tag".to_string()], Some(1500), 200, 10)
                .unwrap();
        assert!(empty.is_empty());

        // Missing DB returns clean NotFound error.
        let missing = dir.path().join("does_not_exist.duckdb");
        let err_missing = find_similar_puzzles(&missing, &tags, None, 200, 10).unwrap_err();
        assert!(err_missing.to_string().contains("not found"));

        // Legacy SQLite header returns clean error.
        let sqlite_path = dir.path().join("legacy.db3");
        fs::write(&sqlite_path, b"SQLite format 3\0extra bytes here").unwrap();
        let err_sqlite = find_similar_puzzles(&sqlite_path, &tags, None, 200, 10).unwrap_err();
        assert!(err_sqlite.to_string().contains("SQLite"));

        // Incompatible DuckDB schema returns clean explicit error (no panic).
        let bad_schema_path = dir.path().join("bad_schema.duckdb");
        {
            let conn = Connection::open(&bad_schema_path).unwrap();
            conn.execute_batch("CREATE TABLE unrelated (x INTEGER);")
                .unwrap();
        }
        let err_schema =
            find_similar_puzzles(&bad_schema_path, &tags, None, 200, 10).unwrap_err();
        assert!(err_schema.to_string().contains("Incompatible"));
    }
}
