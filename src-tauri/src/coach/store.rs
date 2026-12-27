use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use chrono::{DateTime, Duration, NaiveDateTime, SecondsFormat, Utc};
use duckdb::{params, params_from_iter, types::Value, AccessMode, Config, Connection, OptionalExt};

use crate::error::Error;

use super::{
    classifier::{classify_moment, MomentClassificationInput},
    concepts::{
        extract_move_comparison, ConceptExtractInput, MoveComparisonConcepts,
        CONCEPTS_SCHEMA_VERSION,
    },
    llm::{
        self, CoachLlmConfigInput, CoachLlmConfigView, LlmRuntimeConfig, COACH_LLM_API_KEY_ENV,
        DEFAULT_LLM_LANGUAGE, DEFAULT_LLM_MODEL, DEFAULT_LLM_PROVIDER, DEFAULT_LLM_TIMEOUT_SEC,
        DEFAULT_OLLAMA_BASE_URL, DEFAULT_OPENAI_BASE_URL,
    },
    review::{GameReviewReport, OpeningPersonalRecord},
    sparring::{
        list_sparring_scenarios_from_conn, SparringHistoryResponse, SparringHistoryStats,
        SparringManager, SparringScenariosRequest, SparringScenariosResponse,
        SparringSessionRecord,
    },
    srs::{
        evaluate_drill_attempt, preview_intervals, schedule_fsrs, SrsCardState,
        SrsCheckMoveRequest, SrsDeckStats, SrsIntervalPreview, SrsMoveCheckResult, SrsQueueCard,
        SrsQueueRequest, SrsQueueResponse, SrsRating, SrsReviewRequest, SrsReviewResult, SrsState,
        SrsSyncRequest, SrsSyncResult, DEFAULT_DESIRED_RETENTION,
    },
    CoachStatus,
};

static REVIEW_LOG_SEQ: AtomicU64 = AtomicU64::new(0);

fn format_duckdb_utc(dt: DateTime<Utc>) -> String {
    dt.naive_utc().format("%Y-%m-%d %H:%M:%S%.6f").to_string()
}

fn format_iso_utc(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn parse_tags_json(raw: Option<String>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<String>>(&s).unwrap_or_default()
}

const SCHEMA_SQL: &str = include_str!("schema.sql");
pub const CURRENT_SCHEMA_VERSION: &str = "1";

const META_LLM_PROVIDER: &str = "llm_provider";
const META_LLM_BASE_URL: &str = "llm_base_url";
const META_LLM_MODEL: &str = "llm_model";
const META_LLM_API_KEY: &str = "llm_api_key";
const META_LLM_LANGUAGE: &str = "llm_language";
const META_LLM_TIMEOUT_SEC: &str = "llm_timeout_sec";

#[derive(Default, Clone)]
pub struct CoachState {
    inner: Arc<Mutex<Option<CoachStore>>>,
    batch_active: Arc<AtomicBool>,
    batch_cancel: Arc<AtomicBool>,
    batch_cancel_notify: Arc<tokio::sync::Notify>,
    review_active: Arc<AtomicBool>,
    review_cancel: Arc<AtomicBool>,
    review_cancel_notify: Arc<tokio::sync::Notify>,
    sparring: SparringManager,
}

pub struct BatchRunGuard {
    active: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    cancel_notify: Arc<tokio::sync::Notify>,
}

impl BatchRunGuard {
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    pub fn cancel_notify(&self) -> Arc<tokio::sync::Notify> {
        self.cancel_notify.clone()
    }
}

impl Drop for BatchRunGuard {
    fn drop(&mut self) {
        self.cancel.store(false, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
    }
}

pub struct ReviewRunGuard {
    active: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    cancel_notify: Arc<tokio::sync::Notify>,
}

impl ReviewRunGuard {
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    pub fn cancel_notify(&self) -> Arc<tokio::sync::Notify> {
        self.cancel_notify.clone()
    }
}

impl Drop for ReviewRunGuard {
    fn drop(&mut self) {
        self.cancel.store(false, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
    }
}

impl CoachState {
    pub fn with_store<F, T>(&self, db_path: &Path, f: F) -> Result<T, Error>
    where
        F: FnOnce(&mut CoachStore) -> Result<T, Error>,
    {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| std::io::Error::other("coach store mutex poisoned"))?;

        let needs_open = match guard.as_ref() {
            Some(store) => store.db_path != db_path,
            None => true,
        };

        if needs_open {
            *guard = Some(CoachStore::open_or_init(db_path)?);
        }

        let store = guard.as_mut().expect("coach store initialized");
        f(store)
    }

    /// Acquires exclusive ownership of the batch analysis slot, preventing two concurrent
    /// batch runs from mutating `coach.duckdb` simultaneously.
    pub fn try_start_batch(&self) -> Result<BatchRunGuard, Error> {
        if self
            .batch_active
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(std::io::Error::other(
                "A coach batch analysis is already running. Cancel or wait for it to finish.",
            )
            .into());
        }

        self.batch_cancel.store(false, Ordering::SeqCst);
        Ok(BatchRunGuard {
            active: self.batch_active.clone(),
            cancel: self.batch_cancel.clone(),
            cancel_notify: self.batch_cancel_notify.clone(),
        })
    }

    /// Signals immediate cancellation for the currently active batch analysis,
    /// waking any in-flight engine wait via `Notify`.
    /// Returns `true` if a batch was active, `false` otherwise.
    pub fn cancel_batch(&self) -> bool {
        if self.batch_active.load(Ordering::SeqCst) {
            self.batch_cancel.store(true, Ordering::SeqCst);
            self.batch_cancel_notify.notify_waiters();
            true
        } else {
            false
        }
    }

    /// Returns whether a coach batch analysis is currently running.
    pub fn is_batch_running(&self) -> bool {
        self.batch_active.load(Ordering::SeqCst)
    }

    /// Acquires exclusive ownership of the game review slot, preventing two concurrent
    /// game reviews from competing for engine resources simultaneously.
    pub fn try_start_review(&self) -> Result<ReviewRunGuard, Error> {
        if self
            .review_active
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(std::io::Error::other(
                "A coach game review is already running. Cancel or wait for it to finish.",
            )
            .into());
        }

        self.review_cancel.store(false, Ordering::SeqCst);
        Ok(ReviewRunGuard {
            active: self.review_active.clone(),
            cancel: self.review_cancel.clone(),
            cancel_notify: self.review_cancel_notify.clone(),
        })
    }

    /// Signals immediate cancellation for the currently active game review,
    /// waking any in-flight engine wait via `Notify`.
    /// Returns `true` if a review was active, `false` otherwise.
    pub fn cancel_review(&self) -> bool {
        if self.review_active.load(Ordering::SeqCst) {
            self.review_cancel.store(true, Ordering::SeqCst);
            self.review_cancel_notify.notify_waiters();
            true
        } else {
            false
        }
    }

    pub fn sparring_manager(&self) -> SparringManager {
        self.sparring.clone()
    }
}

pub struct CoachStore {
    db_path: PathBuf,
    conn: Connection,
}

#[derive(Debug, Clone)]
pub struct AnalyzedGameRecord {
    pub source_db: String,
    pub source_game_id: i32,
    pub player_name: String,
    pub player_color: String,
    pub opponent_name: Option<String>,
    pub player_elo: Option<i32>,
    pub opponent_elo: Option<i32>,
    pub result: String,
    pub time_control: Option<String>,
    pub time_class: String,
    pub played_at: Option<String>,
    pub ply_count: Option<i32>,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub acpl: Option<f64>,
    pub accuracy: Option<f64>,
    pub blunders: i32,
    pub mistakes: i32,
    pub inaccuracies: i32,
    pub engine_name: Option<String>,
    pub analysis_depth: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct CriticalMomentRecord {
    pub id: String,
    pub source_db: String,
    pub source_game_id: i32,
    pub player_name: String,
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
    pub clock_remaining_sec: Option<f64>,
    pub move_time_sec: Option<f64>,
    pub is_sacrifice: bool,
    pub tactical_tags: String,
    pub concepts_json: Option<String>,
    pub explanation_md: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StoredMomentConceptContext {
    pub id: String,
    pub fen_before: String,
    pub played_uci: String,
    pub best_uci: String,
    pub best_pv_uci: String,
    pub eval_before_cp: i32,
    pub eval_after_cp: i32,
    pub win_chance_loss: f64,
    pub tactical_tags: Vec<String>,
    pub concepts_json: Option<String>,
}

impl StoredMomentConceptContext {
    pub fn to_extract_input(&self) -> ConceptExtractInput {
        let played_uci = Some(self.played_uci.trim().to_string()).filter(|s| !s.is_empty());
        let best_uci = Some(self.best_uci.trim().to_string()).filter(|s| !s.is_empty());
        let best_pv_uci = self
            .best_pv_uci
            .split_whitespace()
            .take(10)
            .map(ToString::to_string)
            .collect();

        ConceptExtractInput {
            fen_before: self.fen_before.clone(),
            played_uci,
            best_uci,
            best_pv_uci,
            eval_before_cp: Some(self.eval_before_cp),
            eval_after_cp: Some(self.eval_after_cp),
            win_chance_loss: Some(self.win_chance_loss),
            tactical_tags: self.tactical_tags.clone(),
            ..ConceptExtractInput::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedRepertoireSheet {
    pub sheet_key: String,
    pub fen: String,
    pub player_color: String,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub line_san: String,
    pub sheet_md: String,
    pub provider_used: String,
    pub model_used: String,
    #[allow(dead_code)]
    pub generated_at: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OpeningTrapSample {
    pub ply: i32,
    pub played_san: String,
    pub best_san: String,
    pub win_chance_loss: f64,
    pub tactical_tags: Vec<String>,
}

impl CoachStore {
    pub fn open_or_init(db_path: &Path) -> Result<Self, Error> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let config = Config::default().access_mode(AccessMode::ReadWrite)?;
        let conn = Connection::open_with_flags(db_path, config)?;
        // Cap DuckDB's buffer manager & worker threads so `coach.duckdb` never retains
        // gigabytes of idle system RAM (DuckDB defaults to 80% of host RAM).
        conn.execute_batch(
            "SET memory_limit = '256MB';
             SET threads = 2;
             SET preserve_insertion_order = false;",
        )?;
        conn.execute_batch(SCHEMA_SQL)?;

        Ok(Self {
            db_path: db_path.to_path_buf(),
            conn,
        })
    }

    /// Flushes DuckDB WAL and compacts in-memory row groups after heavy batch writes.
    pub fn checkpoint(&self) -> Result<(), Error> {
        self.conn.execute_batch("CHECKPOINT;")?;
        Ok(())
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn status(&self) -> Result<CoachStatus, Error> {
        let schema_version = self
            .get_meta("schema_version")?
            .unwrap_or_else(|| CURRENT_SCHEMA_VERSION.to_string());
        let analyzed_games_count: u32 =
            self.conn
                .query_row("SELECT COUNT(*) FROM analyzed_games", [], |row| row.get(0))?;
        let critical_moments_count: u32 =
            self.conn
                .query_row("SELECT COUNT(*) FROM critical_moments", [], |row| {
                    row.get(0)
                })?;

        Ok(CoachStatus {
            db_path: self.db_path.to_string_lossy().into_owned(),
            schema_version,
            analyzed_games_count,
            critical_moments_count,
            batch_running: false,
        })
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, Error> {
        let value = self
            .conn
            .query_row(
                "SELECT value FROM coach_meta WHERE key = ?",
                params![key],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten();
        Ok(value)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), Error> {
        self.conn.execute(
            "INSERT INTO coach_meta (key, value) VALUES (?, ?)
             ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn delete_meta(&self, key: &str) -> Result<(), Error> {
        self.conn
            .execute("DELETE FROM coach_meta WHERE key = ?", params![key])?;
        Ok(())
    }

    /// Returns the internal runtime LLM configuration, including the raw API key
    /// (falling back to the `COACH_LLM_API_KEY` env var for `openai_compatible`
    /// when no key is stored in `coach_meta`).
    pub fn get_llm_runtime_config(&self) -> Result<LlmRuntimeConfig, Error> {
        let provider = self
            .get_meta(META_LLM_PROVIDER)?
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_LLM_PROVIDER.to_string());

        let base_url = self
            .get_meta(META_LLM_BASE_URL)?
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty() || provider == "offline")
            .unwrap_or_else(|| match provider.as_str() {
                "openai_compatible" => DEFAULT_OPENAI_BASE_URL.to_string(),
                "offline" => String::new(),
                _ => DEFAULT_OLLAMA_BASE_URL.to_string(),
            });

        let model = self
            .get_meta(META_LLM_MODEL)?
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_LLM_MODEL.to_string());

        let language = self
            .get_meta(META_LLM_LANGUAGE)?
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_LLM_LANGUAGE.to_string());

        let timeout_sec = self
            .get_meta(META_LLM_TIMEOUT_SEC)?
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.clamp(5, 180))
            .unwrap_or(DEFAULT_LLM_TIMEOUT_SEC);

        let stored_key = self
            .get_meta(META_LLM_API_KEY)?
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let api_key = stored_key.or_else(|| {
            if provider == "openai_compatible" {
                std::env::var(COACH_LLM_API_KEY_ENV)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            }
        });

        Ok(LlmRuntimeConfig {
            provider,
            base_url,
            model,
            api_key,
            language,
            timeout_sec,
        })
    }

    /// Returns the public LLM configuration view. NEVER exposes the raw API key.
    pub fn get_llm_config(&self) -> Result<CoachLlmConfigView, Error> {
        let runtime = self.get_llm_runtime_config()?;
        let api_key_masked = runtime.api_key.as_deref().map(llm::mask_api_key);
        Ok(CoachLlmConfigView {
            provider: runtime.provider,
            base_url: runtime.base_url,
            model: runtime.model,
            language: runtime.language,
            timeout_sec: runtime.timeout_sec,
            has_api_key: api_key_masked.is_some(),
            api_key_masked,
        })
    }

    /// Validates, normalizes, and persists the LLM configuration in `coach_meta`.
    /// API key update semantics:
    /// - `None`: preserves existing stored `llm_api_key`.
    /// - `Some("")` / whitespace: deletes stored `llm_api_key`.
    /// - `Some(non_empty)`: stores trimmed key in `llm_api_key`.
    pub fn save_llm_config(&self, input: &CoachLlmConfigInput) -> Result<CoachLlmConfigView, Error> {
        let (provider, base_url, model, language, timeout_sec) =
            llm::normalize_and_validate_config(input)?;

        self.set_meta(META_LLM_PROVIDER, &provider)?;
        self.set_meta(META_LLM_BASE_URL, &base_url)?;
        self.set_meta(META_LLM_MODEL, &model)?;
        self.set_meta(META_LLM_LANGUAGE, &language)?;
        self.set_meta(META_LLM_TIMEOUT_SEC, &timeout_sec.to_string())?;

        if let Some(raw_key) = input.api_key.as_deref() {
            let trimmed = raw_key.trim();
            if trimmed.is_empty() {
                self.delete_meta(META_LLM_API_KEY)?;
            } else {
                self.set_meta(META_LLM_API_KEY, trimmed)?;
            }
        }

        self.get_llm_config()
    }

    /// Returns all `source_game_id`s already stored in `analyzed_games` for `(source_db, player_name)`.
    pub fn analyzed_game_ids(
        &self,
        source_db: &str,
        player_name: &str,
    ) -> Result<HashSet<i32>, Error> {
        let mut stmt = self.conn.prepare(
            "SELECT source_game_id FROM analyzed_games
             WHERE source_db = ? AND lower(player_name) = lower(?)",
        )?;
        let ids = stmt
            .query_map(params![source_db, player_name], |row| row.get::<_, i32>(0))?
            .collect::<Result<HashSet<_>, _>>()?;
        Ok(ids)
    }

    /// Atomically replaces any prior analysis for `(source_db, source_game_id, player_name)`
    /// and writes the new `analyzed_games` row together with all its `critical_moments`
    /// in a single DuckDB transaction.
    pub fn save_game_analysis(
        &mut self,
        game: &AnalyzedGameRecord,
        moments: &[CriticalMomentRecord],
    ) -> Result<(), Error> {
        let tx = self.conn.transaction()?;

        tx.execute(
            "DELETE FROM critical_moments
             WHERE source_db = ? AND source_game_id = ? AND lower(player_name) = lower(?)",
            params![game.source_db, game.source_game_id, game.player_name],
        )?;
        tx.execute(
            "DELETE FROM analyzed_games
             WHERE source_db = ? AND source_game_id = ? AND lower(player_name) = lower(?)",
            params![game.source_db, game.source_game_id, game.player_name],
        )?;

        tx.execute(
            "INSERT INTO analyzed_games (
                source_db, source_game_id, player_name, player_color,
                opponent_name, player_elo, opponent_elo, result,
                time_control, time_class, played_at, ply_count,
                opening_eco, opening_name, acpl, accuracy,
                blunders, mistakes, inaccuracies, engine_name, analysis_depth, analyzed_at
             ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, CAST(? AS TIMESTAMP), ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, current_timestamp
             )",
            params![
                game.source_db,
                game.source_game_id,
                game.player_name,
                game.player_color,
                game.opponent_name,
                game.player_elo,
                game.opponent_elo,
                game.result,
                game.time_control,
                game.time_class,
                game.played_at,
                game.ply_count,
                game.opening_eco,
                game.opening_name,
                game.acpl,
                game.accuracy,
                game.blunders,
                game.mistakes,
                game.inaccuracies,
                game.engine_name,
                game.analysis_depth,
            ],
        )?;

        for moment in moments {
            tx.execute(
                "INSERT INTO critical_moments (
                    id, source_db, source_game_id, player_name, ply,
                    fen_before, played_uci, played_san, best_uci, best_san, best_pv_uci,
                    eval_before_cp, eval_after_cp, win_chance_loss, severity, phase,
                    clock_remaining_sec, move_time_sec, is_sacrifice,
                    tactical_tags, concepts_json, explanation_md
                 ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                 )",
                params![
                    moment.id,
                    moment.source_db,
                    moment.source_game_id,
                    moment.player_name,
                    moment.ply,
                    moment.fen_before,
                    moment.played_uci,
                    moment.played_san,
                    moment.best_uci,
                    moment.best_san,
                    moment.best_pv_uci,
                    moment.eval_before_cp,
                    moment.eval_after_cp,
                    moment.win_chance_loss,
                    moment.severity,
                    moment.phase,
                    moment.clock_remaining_sec,
                    moment.move_time_sec,
                    moment.is_sacrifice,
                    moment.tactical_tags,
                    moment.concepts_json,
                    moment.explanation_md,
                ],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Re-runs the deterministic classifier over stored `critical_moments` (joined with
    /// `analyzed_games.time_class`) and updates `tactical_tags` atomically in a single
    /// DuckDB transaction without invoking Stockfish.
    pub fn reclassify_moments(&mut self, player_name: Option<&str>) -> Result<u32, Error> {
        let mut rows_to_update: Vec<(String, String)> = Vec::new();

        {
            let sql = if player_name.is_some() {
                "SELECT
                    cm.id, cm.fen_before, cm.played_uci, cm.best_uci, cm.best_pv_uci,
                    cm.eval_before_cp, cm.eval_after_cp, cm.win_chance_loss, cm.severity,
                    cm.phase, COALESCE(ag.time_class, 'unknown') AS time_class,
                    cm.clock_remaining_sec, cm.move_time_sec, cm.is_sacrifice
                 FROM critical_moments cm
                 LEFT JOIN analyzed_games ag
                   ON ag.source_db = cm.source_db
                  AND ag.source_game_id = cm.source_game_id
                  AND lower(ag.player_name) = lower(cm.player_name)
                 WHERE lower(cm.player_name) = lower(?)"
            } else {
                "SELECT
                    cm.id, cm.fen_before, cm.played_uci, cm.best_uci, cm.best_pv_uci,
                    cm.eval_before_cp, cm.eval_after_cp, cm.win_chance_loss, cm.severity,
                    cm.phase, COALESCE(ag.time_class, 'unknown') AS time_class,
                    cm.clock_remaining_sec, cm.move_time_sec, cm.is_sacrifice
                 FROM critical_moments cm
                 LEFT JOIN analyzed_games ag
                   ON ag.source_db = cm.source_db
                  AND ag.source_game_id = cm.source_game_id
                  AND lower(ag.player_name) = lower(cm.player_name)"
            };

            let mut stmt = self.conn.prepare(sql)?;
            let mut rows = if let Some(player) = player_name {
                stmt.query(params![player])?
            } else {
                stmt.query([])?
            };

            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let input = MomentClassificationInput {
                    fen_before: row.get(1)?,
                    played_uci: row.get(2)?,
                    best_uci: row.get(3)?,
                    best_pv_uci: row.get(4)?,
                    eval_before_cp: row.get(5)?,
                    eval_after_cp: row.get(6)?,
                    win_chance_loss: row.get(7)?,
                    severity: row.get(8)?,
                    phase: row.get(9)?,
                    time_class: row.get(10)?,
                    clock_remaining_sec: row.get(11)?,
                    move_time_sec: row.get(12)?,
                    is_sacrifice: row.get(13)?,
                };
                let tags = classify_moment(&input);
                let tags_json =
                    serde_json::to_string(&tags).unwrap_or_else(|_| "[]".to_string());
                rows_to_update.push((id, tags_json));
            }
        }

        let updated = rows_to_update.len() as u32;
        if updated == 0 {
            return Ok(0);
        }

        let tx = self.conn.transaction()?;
        for (id, tags_json) in rows_to_update {
            tx.execute(
                "UPDATE critical_moments SET tactical_tags = ? WHERE id = ?",
                params![tags_json, id],
            )?;
        }
        tx.commit()?;

        Ok(updated)
    }

    #[allow(dead_code)]
    pub fn upsert_analyzed_game(&self, game: &AnalyzedGameRecord) -> Result<(), Error> {
        self.conn.execute(
            "INSERT INTO analyzed_games (
                source_db, source_game_id, player_name, player_color,
                opponent_name, player_elo, opponent_elo, result,
                time_control, time_class, played_at, ply_count,
                opening_eco, opening_name, acpl, accuracy,
                blunders, mistakes, inaccuracies, engine_name, analysis_depth, analyzed_at
             ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, CAST(? AS TIMESTAMP), ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, current_timestamp
             )
             ON CONFLICT (source_db, source_game_id, player_name) DO UPDATE SET
                player_color = excluded.player_color,
                opponent_name = excluded.opponent_name,
                player_elo = excluded.player_elo,
                opponent_elo = excluded.opponent_elo,
                result = excluded.result,
                time_control = excluded.time_control,
                time_class = excluded.time_class,
                played_at = excluded.played_at,
                ply_count = excluded.ply_count,
                opening_eco = excluded.opening_eco,
                opening_name = excluded.opening_name,
                acpl = excluded.acpl,
                accuracy = excluded.accuracy,
                blunders = excluded.blunders,
                mistakes = excluded.mistakes,
                inaccuracies = excluded.inaccuracies,
                engine_name = excluded.engine_name,
                analysis_depth = excluded.analysis_depth,
                analyzed_at = excluded.analyzed_at",
            params![
                game.source_db,
                game.source_game_id,
                game.player_name,
                game.player_color,
                game.opponent_name,
                game.player_elo,
                game.opponent_elo,
                game.result,
                game.time_control,
                game.time_class,
                game.played_at,
                game.ply_count,
                game.opening_eco,
                game.opening_name,
                game.acpl,
                game.accuracy,
                game.blunders,
                game.mistakes,
                game.inaccuracies,
                game.engine_name,
                game.analysis_depth,
            ],
        )?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn upsert_critical_moment(&self, moment: &CriticalMomentRecord) -> Result<(), Error> {
        self.conn.execute(
            "INSERT INTO critical_moments (
                id, source_db, source_game_id, player_name, ply,
                fen_before, played_uci, played_san, best_uci, best_san, best_pv_uci,
                eval_before_cp, eval_after_cp, win_chance_loss, severity, phase,
                clock_remaining_sec, move_time_sec, is_sacrifice,
                tactical_tags, concepts_json, explanation_md
             ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?
             )
             ON CONFLICT (id) DO UPDATE SET
                fen_before = excluded.fen_before,
                played_uci = excluded.played_uci,
                played_san = excluded.played_san,
                best_uci = excluded.best_uci,
                best_san = excluded.best_san,
                best_pv_uci = excluded.best_pv_uci,
                eval_before_cp = excluded.eval_before_cp,
                eval_after_cp = excluded.eval_after_cp,
                win_chance_loss = excluded.win_chance_loss,
                severity = excluded.severity,
                phase = excluded.phase,
                clock_remaining_sec = excluded.clock_remaining_sec,
                move_time_sec = excluded.move_time_sec,
                is_sacrifice = excluded.is_sacrifice,
                tactical_tags = excluded.tactical_tags,
                concepts_json = excluded.concepts_json,
                explanation_md = excluded.explanation_md",
            params![
                moment.id,
                moment.source_db,
                moment.source_game_id,
                moment.player_name,
                moment.ply,
                moment.fen_before,
                moment.played_uci,
                moment.played_san,
                moment.best_uci,
                moment.best_san,
                moment.best_pv_uci,
                moment.eval_before_cp,
                moment.eval_after_cp,
                moment.win_chance_loss,
                moment.severity,
                moment.phase,
                moment.clock_remaining_sec,
                moment.move_time_sec,
                moment.is_sacrifice,
                moment.tactical_tags,
                moment.concepts_json,
                moment.explanation_md,
            ],
        )?;
        Ok(())
    }

    pub fn get_moment_for_concepts(
        &self,
        moment_id: &str,
    ) -> Result<Option<StoredMomentConceptContext>, Error> {
        let row = self
            .conn
            .query_row(
                "SELECT
                    id, fen_before, played_uci, best_uci, best_pv_uci,
                    eval_before_cp, eval_after_cp, win_chance_loss,
                    tactical_tags, concepts_json
                 FROM critical_moments
                 WHERE id = ?",
                params![moment_id],
                |row| {
                    let raw_tags: Option<String> = row.get(8)?;
                    let tactical_tags = raw_tags
                        .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
                        .unwrap_or_default();
                    Ok(StoredMomentConceptContext {
                        id: row.get(0)?,
                        fen_before: row.get(1)?,
                        played_uci: row.get(2)?,
                        best_uci: row.get(3)?,
                        best_pv_uci: row.get(4)?,
                        eval_before_cp: row.get(5)?,
                        eval_after_cp: row.get(6)?,
                        win_chance_loss: row.get(7)?,
                        tactical_tags,
                        concepts_json: row.get(9)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn save_moment_concepts(&self, moment_id: &str, concepts_json: &str) -> Result<(), Error> {
        self.conn.execute(
            "UPDATE critical_moments SET concepts_json = ? WHERE id = ?",
            params![concepts_json, moment_id],
        )?;
        Ok(())
    }

    /// Reads the cached Markdown explanation for `moment_id`, returning `Ok(None)`
    /// if the moment does not exist or `explanation_md` is NULL/empty.
    pub fn get_moment_explanation(&self, moment_id: &str) -> Result<Option<String>, Error> {
        let value = self
            .conn
            .query_row(
                "SELECT explanation_md FROM critical_moments WHERE id = ?",
                params![moment_id],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten()
            .filter(|s| !s.trim().is_empty());
        Ok(value)
    }

    /// Persists the Markdown explanation cache for `moment_id`.
    pub fn save_moment_explanation(
        &self,
        moment_id: &str,
        explanation_md: &str,
    ) -> Result<(), Error> {
        self.conn.execute(
            "UPDATE critical_moments SET explanation_md = ? WHERE id = ?",
            params![explanation_md, moment_id],
        )?;
        Ok(())
    }

    /// Loads cached symbolic concepts for `moment_id` when valid and matching
    /// `CONCEPTS_SCHEMA_VERSION` (unless `force_recompute` is set); otherwise computes them
    /// deterministically via `shakmaty`, persists them into `critical_moments.concepts_json`,
    /// and returns the result.
    pub fn get_or_compute_moment_concepts(
        &self,
        moment_id: &str,
        force_recompute: bool,
    ) -> Result<MoveComparisonConcepts, Error> {
        let ctx = self
            .get_moment_for_concepts(moment_id)?
            .ok_or_else(|| Error::GameNotFound(format!("critical moment {moment_id}")))?;

        if !force_recompute {
            if let Some(ref raw_json) = ctx.concepts_json {
                if let Ok(cached) = serde_json::from_str::<MoveComparisonConcepts>(raw_json) {
                    if cached.schema_version == CONCEPTS_SCHEMA_VERSION {
                        return Ok(cached);
                    }
                }
            }
        }

        let input = ctx.to_extract_input();
        let computed = extract_move_comparison(&input)?;
        let serialized = serde_json::to_string(&computed)
            .map_err(|err| std::io::Error::other(format!("failed to serialize concepts: {err}")))?;
        self.save_moment_concepts(&ctx.id, &serialized)?;
        Ok(computed)
    }

    /// Enrolls eligible `critical_moments` for a player into `srs_cards` idempotently
    /// in a single DuckDB transaction.
    pub fn sync_srs_deck(&mut self, request: &SrsSyncRequest) -> Result<SrsSyncResult, Error> {
        let severities: Vec<String> = {
            let cleaned: Vec<String> = request
                .severities
                .iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if cleaned.is_empty() {
                vec![
                    "blunder".to_string(),
                    "missed_win".to_string(),
                    "mistake".to_string(),
                ]
            } else {
                cleaned
            }
        };

        let min_loss = request.min_win_chance_loss.unwrap_or(12.0);
        let source_db = request
            .source_db
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let phase_filter = request
            .phase_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let tag_filter = request
            .tag_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut clauses = vec![
            "lower(cm.player_name) = lower(?)".to_string(),
            "cm.win_chance_loss >= ?".to_string(),
        ];
        let mut bind_values: Vec<Value> = vec![
            Value::Text(request.player_name.clone()),
            Value::Double(min_loss),
        ];

        let sev_placeholders = vec!["?"; severities.len()].join(", ");
        clauses.push(format!("lower(cm.severity) IN ({sev_placeholders})"));
        for sev in &severities {
            bind_values.push(Value::Text(sev.clone()));
        }

        if let Some(db) = source_db {
            clauses.push("cm.source_db = ?".to_string());
            bind_values.push(Value::Text(db.to_string()));
        }
        if let Some(phase) = phase_filter {
            clauses.push("lower(cm.phase) = lower(?)".to_string());
            bind_values.push(Value::Text(phase.to_string()));
        }

        let sql = format!(
            "SELECT
                cm.id,
                cm.tactical_tags,
                sc.moment_id IS NOT NULL AS is_enrolled
             FROM critical_moments cm
             LEFT JOIN srs_cards sc ON sc.moment_id = cm.id
             WHERE {}
             ORDER BY cm.win_chance_loss DESC, cm.id ASC",
            clauses.join(" AND ")
        );

        let mut already_enrolled = 0u32;
        let mut candidates: Vec<String> = Vec::new();
        {
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind_values))?;
            while let Some(row) = rows.next()? {
                let moment_id: String = row.get(0)?;
                let raw_tags: Option<String> = row.get(1)?;
                let is_enrolled: bool = row.get(2)?;

                if let Some(ref target_tag) = tag_filter {
                    let tags = parse_tags_json(raw_tags);
                    if !tags.iter().any(|t| t.eq_ignore_ascii_case(target_tag)) {
                        continue;
                    }
                }

                if is_enrolled {
                    already_enrolled += 1;
                } else {
                    candidates.push(moment_id);
                }
            }
        }

        if let Some(cap) = request.max_new_cards {
            candidates.truncate(cap as usize);
        }

        let mut added_cards = 0u32;
        if !candidates.is_empty() {
            let now_db = format_duckdb_utc(Utc::now());
            let tx = self.conn.transaction()?;
            for moment_id in &candidates {
                let inserted = tx.execute(
                    "INSERT INTO srs_cards (
                        moment_id, due_at, stability, difficulty, reps, lapses, state, last_review
                     ) VALUES (
                        ?, CAST(? AS TIMESTAMP), 0.0, 5.0, 0, 0, 'new', NULL
                     )
                     ON CONFLICT (moment_id) DO NOTHING",
                    params![moment_id, now_db],
                )?;
                added_cards += inserted as u32;
            }
            tx.commit()?;
        }

        let total_deck_size = self.count_srs_deck_size(&request.player_name, source_db)?;

        Ok(SrsSyncResult {
            added_cards,
            already_enrolled,
            total_deck_size,
        })
    }

    fn count_srs_deck_size(
        &self,
        player_name: &str,
        source_db: Option<&str>,
    ) -> Result<u32, Error> {
        let count: i64 = if let Some(db) = source_db {
            self.conn.query_row(
                "SELECT CAST(COUNT(*) AS BIGINT)
                 FROM srs_cards sc
                 JOIN critical_moments cm ON cm.id = sc.moment_id
                 WHERE lower(cm.player_name) = lower(?) AND cm.source_db = ?",
                params![player_name, db],
                |row| row.get(0),
            )?
        } else {
            self.conn.query_row(
                "SELECT CAST(COUNT(*) AS BIGINT)
                 FROM srs_cards sc
                 JOIN critical_moments cm ON cm.id = sc.moment_id
                 WHERE lower(cm.player_name) = lower(?)",
                params![player_name],
                |row| row.get(0),
            )?
        };
        Ok(count.max(0) as u32)
    }

    fn compute_review_log_stats(
        &self,
        player_name: &str,
        source_db: Option<&str>,
        now_utc: DateTime<Utc>,
    ) -> Result<(u32, Option<f64>), Error> {
        let today_utc_start = now_utc
            .date_naive()
            .and_hms_opt(0, 0, 0)
            .expect("valid UTC midnight")
            .and_utc();
        let today_str = format_duckdb_utc(today_utc_start);
        let cutoff_30d_str = format_duckdb_utc(now_utc - Duration::days(30));

        let (reviewed_today, total_30d, non_again_30d): (i64, i64, i64) = if let Some(db) =
            source_db
        {
            self.conn.query_row(
                "SELECT
                    CAST(COUNT(*) FILTER (WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)) AS BIGINT),
                    CAST(COUNT(*) FILTER (WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)) AS BIGINT),
                    CAST(COUNT(*) FILTER (
                        WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)
                          AND lower(l.rating) <> 'again'
                    ) AS BIGINT)
                 FROM srs_review_logs l
                 JOIN critical_moments cm ON cm.id = l.moment_id
                 WHERE lower(cm.player_name) = lower(?) AND cm.source_db = ?",
                params![today_str, cutoff_30d_str, cutoff_30d_str, player_name, db],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?
        } else {
            self.conn.query_row(
                "SELECT
                    CAST(COUNT(*) FILTER (WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)) AS BIGINT),
                    CAST(COUNT(*) FILTER (WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)) AS BIGINT),
                    CAST(COUNT(*) FILTER (
                        WHERE l.reviewed_at >= CAST(? AS TIMESTAMP)
                          AND lower(l.rating) <> 'again'
                    ) AS BIGINT)
                 FROM srs_review_logs l
                 JOIN critical_moments cm ON cm.id = l.moment_id
                 WHERE lower(cm.player_name) = lower(?)",
                params![today_str, cutoff_30d_str, cutoff_30d_str, player_name],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?
        };

        let retention_rate_30d = if total_30d > 0 {
            Some((non_again_30d as f64 / total_30d as f64) * 100.0)
        } else {
            None
        };

        Ok((reviewed_today.max(0) as u32, retention_rate_30d))
    }

    fn compute_deck_stats(
        &self,
        player_name: &str,
        source_db: Option<&str>,
        now_utc: DateTime<Utc>,
    ) -> Result<SrsDeckStats, Error> {
        let mut clauses = vec!["lower(cm.player_name) = lower(?)".to_string()];
        let mut bind_values: Vec<Value> = vec![Value::Text(player_name.to_string())];
        if let Some(db) = source_db {
            clauses.push("cm.source_db = ?".to_string());
            bind_values.push(Value::Text(db.to_string()));
        }

        let sql = format!(
            "SELECT sc.state, sc.due_at
             FROM srs_cards sc
             JOIN critical_moments cm ON cm.id = sc.moment_id
             WHERE {}",
            clauses.join(" AND ")
        );

        let mut total_cards = 0u32;
        let mut due_now = 0u32;
        let mut new_cards = 0u32;
        let mut learning_cards = 0u32;
        let mut review_cards = 0u32;

        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(bind_values))?;
        while let Some(row) = rows.next()? {
            let raw_state: String = row.get(0)?;
            let due_at_naive: Option<NaiveDateTime> = row.get(1)?;
            let state = SrsState::parse(&raw_state).unwrap_or(SrsState::New);
            let due_at_utc = due_at_naive.map(|dt| dt.and_utc());

            total_cards += 1;
            match state {
                SrsState::New => new_cards += 1,
                SrsState::Learning | SrsState::Relearning => learning_cards += 1,
                SrsState::Review => review_cards += 1,
            }

            let is_due = match due_at_utc {
                Some(dt) => dt <= now_utc,
                None => state == SrsState::New,
            };
            if is_due {
                due_now += 1;
            }
        }

        let (reviewed_today, retention_rate_30d) =
            self.compute_review_log_stats(player_name, source_db, now_utc)?;

        Ok(SrsDeckStats {
            total_cards,
            due_now,
            new_cards,
            learning_cards,
            review_cards,
            reviewed_today,
            retention_rate_30d,
        })
    }

    /// Loads the SRS queue and deck statistics for a player, sorted by review priority:
    /// 1. Due `relearning` / `learning` (`due_at ASC`)
    /// 2. Due `review` most overdue first (`due_at ASC`)
    /// 3. `new` cards most costly first (`win_chance_loss DESC, moment_id ASC`, when `include_new`)
    pub fn get_srs_queue(&self, request: &SrsQueueRequest) -> Result<SrsQueueResponse, Error> {
        let now_utc = Utc::now();
        let source_db = request
            .source_db
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let phase_filter = request
            .phase_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let tag_filter = request
            .tag_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let mut clauses = vec!["lower(cm.player_name) = lower(?)".to_string()];
        let mut bind_values: Vec<Value> = vec![Value::Text(request.player_name.clone())];
        if let Some(db) = source_db {
            clauses.push("cm.source_db = ?".to_string());
            bind_values.push(Value::Text(db.to_string()));
        }
        if let Some(phase) = phase_filter {
            clauses.push("lower(cm.phase) = lower(?)".to_string());
            bind_values.push(Value::Text(phase.to_string()));
        }

        let sql = format!(
            "SELECT
                sc.moment_id,
                sc.state,
                sc.due_at,
                COALESCE(sc.stability, 0.0),
                COALESCE(sc.difficulty, 5.0),
                sc.reps,
                sc.lapses,
                sc.last_review,
                cm.source_db,
                cm.source_game_id,
                cm.player_name,
                COALESCE(ag.player_color, 'white') AS player_color,
                ag.opponent_name,
                strftime(ag.played_at, '%Y-%m-%dT%H:%M:%SZ') AS played_at,
                ag.opening_eco,
                ag.opening_name,
                ag.time_control,
                COALESCE(ag.result, 'unknown') AS result,
                cm.ply,
                cm.fen_before,
                cm.played_uci,
                cm.played_san,
                cm.best_uci,
                cm.best_san,
                cm.best_pv_uci,
                cm.eval_before_cp,
                cm.eval_after_cp,
                cm.win_chance_loss,
                cm.severity,
                cm.phase,
                cm.tactical_tags
             FROM srs_cards sc
             JOIN critical_moments cm ON cm.id = sc.moment_id
             LEFT JOIN analyzed_games ag
               ON ag.source_db = cm.source_db
              AND ag.source_game_id = cm.source_game_id
              AND lower(ag.player_name) = lower(cm.player_name)
             WHERE {}",
            clauses.join(" AND ")
        );

        struct CandidateRow {
            priority_bucket: u8,
            due_at_utc: Option<DateTime<Utc>>,
            card_state: SrsCardState,
            card: SrsQueueCard,
        }

        let mut total_cards = 0u32;
        let mut due_now = 0u32;
        let mut new_cards = 0u32;
        let mut learning_cards = 0u32;
        let mut review_cards = 0u32;
        let mut candidates: Vec<CandidateRow> = Vec::new();

        {
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind_values))?;
            while let Some(row) = rows.next()? {
                let raw_tags: Option<String> = row.get(30)?;
                let tactical_tags = parse_tags_json(raw_tags);
                if let Some(ref target_tag) = tag_filter {
                    if !tactical_tags
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case(target_tag))
                    {
                        continue;
                    }
                }

                let raw_state: String = row.get(1)?;
                let state = SrsState::parse(&raw_state).unwrap_or(SrsState::New);
                let due_at_naive: Option<NaiveDateTime> = row.get(2)?;
                let due_at_utc = due_at_naive.map(|dt| dt.and_utc());
                let stability: f64 = row.get(3)?;
                let difficulty: f64 = row.get(4)?;
                let reps: i32 = row.get(5)?;
                let lapses: i32 = row.get(6)?;
                let last_review_naive: Option<NaiveDateTime> = row.get(7)?;
                let last_review_utc = last_review_naive.map(|dt| dt.and_utc());

                total_cards += 1;
                match state {
                    SrsState::New => new_cards += 1,
                    SrsState::Learning | SrsState::Relearning => learning_cards += 1,
                    SrsState::Review => review_cards += 1,
                }

                let is_due = match due_at_utc {
                    Some(dt) => dt <= now_utc,
                    None => state == SrsState::New,
                };
                if is_due {
                    due_now += 1;
                }

                let include_in_queue = match state {
                    SrsState::Learning | SrsState::Relearning | SrsState::Review => is_due,
                    SrsState::New => request.include_new,
                };
                if !include_in_queue {
                    continue;
                }

                let priority_bucket = match state {
                    SrsState::Learning | SrsState::Relearning => 0,
                    SrsState::Review => 1,
                    SrsState::New => 2,
                };

                let card_state = SrsCardState {
                    state,
                    stability,
                    difficulty,
                    reps,
                    lapses,
                    last_review: last_review_utc,
                };

                candidates.push(CandidateRow {
                    priority_bucket,
                    due_at_utc,
                    card_state,
                    card: SrsQueueCard {
                        moment_id: row.get(0)?,
                        state: state.as_str().to_string(),
                        due_at: due_at_utc.map(format_iso_utc),
                        stability,
                        difficulty,
                        reps,
                        lapses,
                        last_review: last_review_utc.map(format_iso_utc),
                        source_db: row.get(8)?,
                        source_game_id: row.get(9)?,
                        player_name: row.get(10)?,
                        player_color: row.get(11)?,
                        opponent_name: row.get(12)?,
                        played_at: row.get(13)?,
                        opening_eco: row.get(14)?,
                        opening_name: row.get(15)?,
                        time_control: row.get(16)?,
                        result: row.get(17)?,
                        ply: row.get(18)?,
                        fen_before: row.get(19)?,
                        played_uci: row.get(20)?,
                        played_san: row.get(21)?,
                        best_uci: row.get(22)?,
                        best_san: row.get(23)?,
                        best_pv_uci: row.get(24)?,
                        eval_before_cp: row.get(25)?,
                        eval_after_cp: row.get(26)?,
                        win_chance_loss: row.get(27)?,
                        severity: row.get(28)?,
                        phase: row.get(29)?,
                        tactical_tags,
                        context_move_san: None,
                        intervals: SrsIntervalPreview {
                            again_hours: 0.0,
                            hard_hours: 0.0,
                            good_hours: 0.0,
                            easy_hours: 0.0,
                        },
                    },
                });
            }
        }

        candidates.sort_by(|a, b| {
            a.priority_bucket
                .cmp(&b.priority_bucket)
                .then_with(|| match a.priority_bucket {
                    0 | 1 => {
                        let a_ts = a
                            .due_at_utc
                            .map(|dt| dt.timestamp_micros())
                            .unwrap_or(i64::MAX);
                        let b_ts = b
                            .due_at_utc
                            .map(|dt| dt.timestamp_micros())
                            .unwrap_or(i64::MAX);
                        a_ts.cmp(&b_ts)
                            .then_with(|| a.card.moment_id.cmp(&b.card.moment_id))
                    }
                    _ => b
                        .card
                        .win_chance_loss
                        .total_cmp(&a.card.win_chance_loss)
                        .then_with(|| a.card.moment_id.cmp(&b.card.moment_id)),
                })
        });

        let limit = if request.limit == 0 {
            20
        } else {
            request.limit as usize
        };
        candidates.truncate(limit);

        let cards: Vec<SrsQueueCard> = candidates
            .into_iter()
            .map(|mut c| {
                c.card.intervals = preview_intervals(&c.card_state, now_utc);
                c.card
            })
            .collect();

        let (reviewed_today, retention_rate_30d) =
            self.compute_review_log_stats(&request.player_name, source_db, now_utc)?;

        Ok(SrsQueueResponse {
            stats: SrsDeckStats {
                total_cards,
                due_now,
                new_cards,
                learning_cards,
                review_cards,
                reviewed_today,
                retention_rate_30d,
            },
            cards,
        })
    }

    /// Evaluates a user's drill move attempt against a stored `critical_moments` entry.
    pub fn check_srs_move(
        &self,
        request: &SrsCheckMoveRequest,
    ) -> Result<SrsMoveCheckResult, Error> {
        let row = self
            .conn
            .query_row(
                "SELECT fen_before, played_uci, best_uci, best_pv_uci
                 FROM critical_moments
                 WHERE id = ?",
                params![request.moment_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| {
                Error::GameNotFound(format!("critical moment {}", request.moment_id))
            })?;

        let (fen_before, played_uci, best_uci, best_pv_uci) = row;
        evaluate_drill_attempt(
            &fen_before,
            &played_uci,
            &best_uci,
            &best_pv_uci,
            &request.candidate_uci,
            request.wrong_attempts,
            request.hint_level_used,
            request.solve_time_sec,
        )
    }

    /// Applies an FSRS review for `moment_id` (auto-enrolling if not yet in `srs_cards`),
    /// updating `srs_cards` and appending a row to `srs_review_logs` atomically in a single
    /// DuckDB transaction.
    pub fn submit_srs_review(&mut self, request: &SrsReviewRequest) -> Result<SrsReviewResult, Error> {
        let rating = SrsRating::parse(&request.rating)?;

        let player_name: String = self
            .conn
            .query_row(
                "SELECT player_name FROM critical_moments WHERE id = ?",
                params![request.moment_id],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| {
                Error::GameNotFound(format!("critical moment {}", request.moment_id))
            })?;

        let card_state = self
            .conn
            .query_row(
                "SELECT
                    state,
                    COALESCE(stability, 0.0),
                    COALESCE(difficulty, 5.0),
                    reps,
                    lapses,
                    last_review
                 FROM srs_cards
                 WHERE moment_id = ?",
                params![request.moment_id],
                |row| {
                    let raw_state: String = row.get(0)?;
                    let stability: f64 = row.get(1)?;
                    let difficulty: f64 = row.get(2)?;
                    let reps: i32 = row.get(3)?;
                    let lapses: i32 = row.get(4)?;
                    let last_review_naive: Option<NaiveDateTime> = row.get(5)?;
                    Ok(SrsCardState {
                        state: SrsState::parse(&raw_state).unwrap_or(SrsState::New),
                        stability,
                        difficulty,
                        reps,
                        lapses,
                        last_review: last_review_naive.map(|dt| dt.and_utc()),
                    })
                },
            )
            .optional()?
            .unwrap_or(SrsCardState {
                state: SrsState::New,
                stability: 0.0,
                difficulty: 5.0,
                reps: 0,
                lapses: 0,
                last_review: None,
            });

        let now_utc = Utc::now();
        let scheduled = schedule_fsrs(&card_state, rating, now_utc, DEFAULT_DESIRED_RETENTION);

        let due_at_db = format_duckdb_utc(scheduled.next_due_at);
        let now_db = format_duckdb_utc(now_utc);
        let due_at_iso = format_iso_utc(scheduled.next_due_at);
        let seq = REVIEW_LOG_SEQ.fetch_add(1, Ordering::Relaxed);
        let log_id = format!(
            "{}:{}:{seq}",
            request.moment_id,
            now_utc
                .timestamp_nanos_opt()
                .unwrap_or_else(|| now_utc.timestamp_micros() * 1000)
        );

        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO srs_cards (
                moment_id, due_at, stability, difficulty, reps, lapses, state, last_review
             ) VALUES (
                ?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, CAST(? AS TIMESTAMP)
             )
             ON CONFLICT (moment_id) DO UPDATE SET
                due_at = excluded.due_at,
                stability = excluded.stability,
                difficulty = excluded.difficulty,
                reps = excluded.reps,
                lapses = excluded.lapses,
                state = excluded.state,
                last_review = excluded.last_review",
            params![
                request.moment_id,
                due_at_db,
                scheduled.stability,
                scheduled.difficulty,
                scheduled.reps,
                scheduled.lapses,
                scheduled.state.as_str(),
                now_db,
            ],
        )?;
        tx.execute(
            "INSERT INTO srs_review_logs (
                id, moment_id, rating, wrong_attempts, hint_level_used, solve_time_sec, reviewed_at
             ) VALUES (
                ?, ?, ?, ?, ?, ?, CAST(? AS TIMESTAMP)
             )",
            params![
                log_id,
                request.moment_id,
                rating.as_str(),
                request.wrong_attempts as i32,
                request.hint_level_used as i32,
                request.solve_time_sec,
                now_db,
            ],
        )?;
        tx.commit()?;

        let stats = self.compute_deck_stats(&player_name, None, now_utc)?;

        Ok(SrsReviewResult {
            moment_id: request.moment_id.clone(),
            state: scheduled.state.as_str().to_string(),
            due_at: due_at_iso,
            stability: scheduled.stability,
            difficulty: scheduled.difficulty,
            reps: scheduled.reps,
            lapses: scheduled.lapses,
            interval_days: scheduled.interval_days,
            stats,
        })
    }

    /// Resets (`"reset"`) or removes (`"remove"`) a card from `srs_cards` without ever
    /// modifying `critical_moments`.
    pub fn manage_srs_card(&self, moment_id: &str, action: &str) -> Result<bool, Error> {
        let normalized = action.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "reset" => {
                let now_db = format_duckdb_utc(Utc::now());
                let affected = self.conn.execute(
                    "UPDATE srs_cards
                     SET state = 'new',
                         due_at = CAST(? AS TIMESTAMP),
                         stability = 0.0,
                         difficulty = 5.0,
                         reps = 0,
                         lapses = 0,
                         last_review = NULL
                     WHERE moment_id = ?",
                    params![now_db, moment_id],
                )?;
                Ok(affected > 0)
            }
            "remove" => {
                let affected = self.conn.execute(
                    "DELETE FROM srs_cards WHERE moment_id = ?",
                    params![moment_id],
                )?;
                Ok(affected > 0)
            }
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Invalid SRS card action '{action}': expected 'reset' or 'remove'"),
            )
            .into()),
        }
    }

    /// Reads a cached Lichess Opening Explorer JSON response when present and within `ttl_days`.
    pub fn get_explorer_cache(
        &self,
        cache_key: &str,
        ttl_days: u32,
    ) -> Result<Option<String>, Error> {
        let row = self
            .conn
            .query_row(
                "SELECT response_json, strftime(fetched_at, '%Y-%m-%dT%H:%M:%SZ')
                 FROM explorer_cache
                 WHERE cache_key = ?",
                params![cache_key],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?)),
            )
            .optional()?;

        let Some((response_json, fetched_at_raw)) = row else {
            return Ok(None);
        };

        if ttl_days == 0 {
            return Ok(Some(response_json));
        }

        let Some(fetched_at_str) = fetched_at_raw else {
            return Ok(Some(response_json));
        };

        let Ok(fetched_at) = chrono::DateTime::parse_from_rfc3339(&fetched_at_str)
            .map(|dt| dt.with_timezone(&Utc))
        else {
            return Ok(None);
        };

        let max_age_sec = i64::from(ttl_days) * 86_400;
        let age_sec = Utc::now().signed_duration_since(fetched_at).num_seconds();
        if age_sec <= max_age_sec {
            Ok(Some(response_json))
        } else {
            Ok(None)
        }
    }

    /// Upserts a cached Lichess Opening Explorer JSON payload in `explorer_cache`.
    pub fn save_explorer_cache(
        &self,
        cache_key: &str,
        response_json: &str,
    ) -> Result<(), Error> {
        let now_db = format_duckdb_utc(Utc::now());
        self.conn.execute(
            "INSERT INTO explorer_cache (cache_key, response_json, fetched_at)
             VALUES (?, ?, CAST(? AS TIMESTAMP))
             ON CONFLICT (cache_key) DO UPDATE SET
                response_json = excluded.response_json,
                fetched_at = excluded.fetched_at",
            params![cache_key, response_json, now_db],
        )?;
        Ok(())
    }

    /// Reads a cached strategic repertoire idea sheet from `repertoire_sheets`.
    pub fn get_repertoire_sheet(
        &self,
        sheet_key: &str,
    ) -> Result<Option<CachedRepertoireSheet>, Error> {
        let row = self
            .conn
            .query_row(
                "SELECT
                    sheet_key, fen, player_color, opening_eco, opening_name,
                    line_san, sheet_md, provider_used, model_used,
                    strftime(generated_at, '%Y-%m-%dT%H:%M:%SZ')
                 FROM repertoire_sheets
                 WHERE sheet_key = ?",
                params![sheet_key],
                |row| {
                    Ok(CachedRepertoireSheet {
                        sheet_key: row.get(0)?,
                        fen: row.get(1)?,
                        player_color: row.get(2)?,
                        opening_eco: row.get(3)?,
                        opening_name: row.get(4)?,
                        line_san: row.get(5)?,
                        sheet_md: row.get(6)?,
                        provider_used: row.get(7)?,
                        model_used: row.get(8)?,
                        generated_at: row.get(9)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Upserts a strategic repertoire idea sheet in `repertoire_sheets`.
    pub fn save_repertoire_sheet(&self, sheet: &CachedRepertoireSheet) -> Result<(), Error> {
        let now_db = format_duckdb_utc(Utc::now());
        self.conn.execute(
            "INSERT INTO repertoire_sheets (
                sheet_key, fen, player_color, opening_eco, opening_name,
                line_san, sheet_md, provider_used, model_used, generated_at
             ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, CAST(? AS TIMESTAMP)
             )
             ON CONFLICT (sheet_key) DO UPDATE SET
                fen = excluded.fen,
                player_color = excluded.player_color,
                opening_eco = excluded.opening_eco,
                opening_name = excluded.opening_name,
                line_san = excluded.line_san,
                sheet_md = excluded.sheet_md,
                provider_used = excluded.provider_used,
                model_used = excluded.model_used,
                generated_at = excluded.generated_at",
            params![
                sheet.sheet_key,
                sheet.fen,
                sheet.player_color,
                sheet.opening_eco,
                sheet.opening_name,
                sheet.line_san,
                sheet.sheet_md,
                sheet.provider_used,
                sheet.model_used,
                now_db,
            ],
        )?;
        Ok(())
    }

    /// Loads up to `limit` real opening-phase mistakes made by `player_name` matching either
    /// `opening_eco` or `fen_key` (first 4 fields of `fen_before`) so repertoire idea sheets
    /// can ground their vigilance section in the player's actual games.
    pub fn load_player_opening_traps(
        &self,
        player_name: &str,
        player_color: &str,
        opening_eco: Option<&str>,
        fen_key: &str,
        limit: u32,
    ) -> Result<Vec<OpeningTrapSample>, Error> {
        let sql = "SELECT
                cm.ply, cm.played_san, cm.best_san, cm.win_chance_loss, cm.tactical_tags,
                cm.fen_before, ag.opening_eco
             FROM critical_moments cm
             LEFT JOIN analyzed_games ag
               ON ag.source_db = cm.source_db
              AND ag.source_game_id = cm.source_game_id
              AND lower(ag.player_name) = lower(cm.player_name)
             WHERE lower(cm.player_name) = lower(?)
               AND lower(COALESCE(ag.player_color, ?)) = lower(?)
               AND cm.phase = 'opening'
             ORDER BY cm.win_chance_loss DESC, cm.id ASC";

        let mut stmt = self.conn.prepare(sql)?;
        let mut rows = stmt.query(params![player_name, player_color, player_color])?;
        let mut out = Vec::new();
        let target_eco = opening_eco.map(str::trim).filter(|s| !s.is_empty());

        while let Some(row) = rows.next()? {
            let row_fen: String = row.get(5)?;
            let row_eco: Option<String> = row.get(6)?;
            let row_fen_key: String = row_fen
                .split_whitespace()
                .take(4)
                .collect::<Vec<_>>()
                .join(" ");

            let matches_fen = !fen_key.is_empty() && row_fen_key == fen_key;
            let matches_eco = match (target_eco, row_eco.as_deref()) {
                (Some(t), Some(r)) => t.eq_ignore_ascii_case(r.trim()),
                _ => false,
            };
            if !matches_fen && !matches_eco {
                continue;
            }

            let raw_tags: Option<String> = row.get(4)?;
            let tactical_tags = raw_tags
                .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
                .unwrap_or_default();

            out.push(OpeningTrapSample {
                ply: row.get(0)?,
                played_san: row.get(1)?,
                best_san: row.get(2)?,
                win_chance_loss: row.get(3)?,
                tactical_tags,
            });
            if out.len() >= limit as usize {
                break;
            }
        }

        Ok(out)
    }

    pub fn list_sparring_scenarios(
        &self,
        request: &SparringScenariosRequest,
    ) -> Result<SparringScenariosResponse, Error> {
        list_sparring_scenarios_from_conn(&self.conn, request)
    }

    pub fn save_sparring_session(&self, session: &SparringSessionRecord) -> Result<(), Error> {
        let watched_json = serde_json::to_string(&session.watched_biases)
            .unwrap_or_else(|_| "[]".to_string());
        let moves_uci_json =
            serde_json::to_string(&session.moves_uci).unwrap_or_else(|_| "[]".to_string());
        let moves_san_json =
            serde_json::to_string(&session.moves_san).unwrap_or_else(|_| "[]".to_string());

        let started_db = chrono::DateTime::parse_from_rfc3339(&session.started_at)
            .map(|dt| format_duckdb_utc(dt.with_timezone(&Utc)))
            .unwrap_or_else(|_| format_duckdb_utc(Utc::now()));
        let finished_db = chrono::DateTime::parse_from_rfc3339(&session.finished_at)
            .map(|dt| format_duckdb_utc(dt.with_timezone(&Utc)))
            .unwrap_or_else(|_| format_duckdb_utc(Utc::now()));

        self.conn.execute(
            "INSERT INTO sparring_sessions (
                id, player_name, scenario_kind, scenario_title, source_moment_id,
                start_fen, player_color, opponent_engine_name, opponent_is_maia,
                referee_engine_name, watched_biases, moves_uci, moves_san,
                ply_count, safety_net_triggers, safety_net_heeded, safety_net_ignored,
                result, termination, started_at, finished_at
             ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP)
             )
             ON CONFLICT (id) DO UPDATE SET
                moves_uci = excluded.moves_uci,
                moves_san = excluded.moves_san,
                ply_count = excluded.ply_count,
                safety_net_triggers = excluded.safety_net_triggers,
                safety_net_heeded = excluded.safety_net_heeded,
                safety_net_ignored = excluded.safety_net_ignored,
                result = excluded.result,
                termination = excluded.termination,
                finished_at = excluded.finished_at",
            params![
                session.id,
                session.player_name,
                session.scenario_kind,
                session.scenario_title,
                session.source_moment_id,
                session.start_fen,
                session.player_color,
                session.opponent_engine_name,
                session.opponent_is_maia,
                session.referee_engine_name,
                watched_json,
                moves_uci_json,
                moves_san_json,
                session.ply_count as i32,
                session.safety_net_triggers as i32,
                session.safety_net_heeded as i32,
                session.safety_net_ignored as i32,
                session.result,
                session.termination,
                started_db,
                finished_db,
            ],
        )?;
        Ok(())
    }

    pub fn list_sparring_sessions(
        &self,
        player_name: &str,
        limit: u32,
    ) -> Result<SparringHistoryResponse, Error> {
        let trimmed = player_name.trim();
        if trimmed.is_empty() {
            return Ok(SparringHistoryResponse {
                stats: SparringHistoryStats::default(),
                sessions: Vec::new(),
            });
        }

        let stats = self.conn.query_row(
            "SELECT
                CAST(COUNT(*) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN result = 'draw' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(COALESCE(safety_net_triggers, 0)), 0) AS INTEGER),
                CAST(COALESCE(SUM(COALESCE(safety_net_heeded, 0)), 0) AS INTEGER),
                CAST(COALESCE(SUM(COALESCE(safety_net_ignored, 0)), 0) AS INTEGER)
             FROM sparring_sessions
             WHERE lower(player_name) = lower(?)",
            params![trimmed],
            |row| {
                let total_sessions = row.get::<_, i32>(0)?.max(0) as u32;
                let wins = row.get::<_, i32>(1)?.max(0) as u32;
                let draws = row.get::<_, i32>(2)?.max(0) as u32;
                let losses = row.get::<_, i32>(3)?.max(0) as u32;
                let total_triggers = row.get::<_, i32>(4)?.max(0) as u32;
                let total_heeded = row.get::<_, i32>(5)?.max(0) as u32;
                let total_ignored = row.get::<_, i32>(6)?.max(0) as u32;
                let heeded_rate_pct = if total_triggers > 0 {
                    (total_heeded as f64 / total_triggers as f64) * 100.0
                } else {
                    0.0
                };
                Ok(SparringHistoryStats {
                    total_sessions,
                    wins,
                    draws,
                    losses,
                    total_triggers,
                    total_heeded,
                    total_ignored,
                    heeded_rate_pct,
                })
            },
        )?;

        let clamped_limit = limit.clamp(1, 200) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT
                id, player_name, scenario_kind, scenario_title, source_moment_id,
                start_fen, player_color, opponent_engine_name, opponent_is_maia,
                referee_engine_name, watched_biases, moves_uci, moves_san,
                ply_count, safety_net_triggers, safety_net_heeded, safety_net_ignored,
                result, termination,
                strftime(started_at, '%Y-%m-%dT%H:%M:%SZ'),
                strftime(finished_at, '%Y-%m-%dT%H:%M:%SZ')
             FROM sparring_sessions
             WHERE lower(player_name) = lower(?)
             ORDER BY started_at DESC NULLS LAST, finished_at DESC NULLS LAST
             LIMIT ?",
        )?;

        let mut rows = stmt.query(params![trimmed, clamped_limit])?;
        let mut sessions = Vec::new();

        while let Some(row) = rows.next()? {
            sessions.push(SparringSessionRecord {
                id: row.get(0)?,
                player_name: row.get::<_, Option<String>>(1)?.unwrap_or_default(),
                scenario_kind: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                scenario_title: row.get::<_, Option<String>>(3)?.unwrap_or_default(),
                source_moment_id: row.get(4)?,
                start_fen: row.get::<_, Option<String>>(5)?.unwrap_or_default(),
                player_color: row
                    .get::<_, Option<String>>(6)?
                    .unwrap_or_else(|| "white".to_string()),
                opponent_engine_name: row.get::<_, Option<String>>(7)?.unwrap_or_default(),
                opponent_is_maia: row.get::<_, Option<bool>>(8)?.unwrap_or(false),
                referee_engine_name: row.get(9)?,
                watched_biases: parse_tags_json(row.get(10)?),
                moves_uci: parse_tags_json(row.get(11)?),
                moves_san: parse_tags_json(row.get(12)?),
                ply_count: row.get::<_, Option<i32>>(13)?.unwrap_or(0).max(0) as u32,
                safety_net_triggers: row.get::<_, Option<i32>>(14)?.unwrap_or(0).max(0) as u32,
                safety_net_heeded: row.get::<_, Option<i32>>(15)?.unwrap_or(0).max(0) as u32,
                safety_net_ignored: row.get::<_, Option<i32>>(16)?.unwrap_or(0).max(0) as u32,
                result: row
                    .get::<_, Option<String>>(17)?
                    .unwrap_or_else(|| "draw".to_string()),
                termination: row
                    .get::<_, Option<String>>(18)?
                    .unwrap_or_else(|| "complete_drill".to_string()),
                started_at: row.get::<_, Option<String>>(19)?.unwrap_or_default(),
                finished_at: row.get::<_, Option<String>>(20)?.unwrap_or_default(),
            });
        }

        Ok(SparringHistoryResponse { stats, sessions })
    }

    /// Loads a cached `GameReviewReport` from `game_reviews`, setting `from_cache = true`.
    pub fn get_cached_game_review(
        &self,
        review_key: &str,
    ) -> Result<Option<GameReviewReport>, Error> {
        let key = review_key.trim();
        if key.is_empty() {
            return Ok(None);
        }

        let raw_json = self
            .conn
            .query_row(
                "SELECT review_json FROM game_reviews WHERE review_key = ?",
                params![key],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten()
            .filter(|s| !s.trim().is_empty());

        let Some(json) = raw_json else {
            return Ok(None);
        };

        match serde_json::from_str::<GameReviewReport>(&json) {
            Ok(mut report) => {
                report.from_cache = true;
                Ok(Some(report))
            }
            Err(_) => Ok(None),
        }
    }

    /// Upserts a `GameReviewReport` into `game_reviews` with `current_timestamp`.
    pub fn save_cached_game_review(
        &self,
        report: &GameReviewReport,
        white_elo: Option<i32>,
        black_elo: Option<i32>,
    ) -> Result<(), Error> {
        let mut to_store = report.clone();
        to_store.from_cache = false;
        let review_json = serde_json::to_string(&to_store).map_err(|err| {
            std::io::Error::other(format!("failed to serialize game review: {err}"))
        })?;

        self.conn.execute(
            "INSERT INTO game_reviews (
                review_key, engine_name, analysis_depth, white_elo, black_elo,
                language, tone, review_json, created_at
             ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, current_timestamp
             )
             ON CONFLICT (review_key) DO UPDATE SET
                engine_name = excluded.engine_name,
                analysis_depth = excluded.analysis_depth,
                white_elo = excluded.white_elo,
                black_elo = excluded.black_elo,
                language = excluded.language,
                tone = excluded.tone,
                review_json = excluded.review_json,
                created_at = excluded.created_at",
            params![
                report.review_key,
                report.engine_name,
                report.analysis_depth,
                white_elo,
                black_elo,
                report.language,
                report.tone,
                review_json,
            ],
        )?;
        Ok(())
    }

    /// Queries `analyzed_games` for a player's personal record in a given opening
    /// (matching by `upper(opening_eco) = upper(?)` or exact case-insensitive `opening_name`).
    #[allow(dead_code)]
    pub fn get_opening_personal_record(
        &self,
        player_name: &str,
        opening_eco: &str,
    ) -> Result<OpeningPersonalRecord, Error> {
        let player = player_name.trim();
        let target = opening_eco.trim();
        if player.is_empty() || target.is_empty() {
            return Ok(OpeningPersonalRecord {
                games: 0,
                wins: 0,
                draws: 0,
                losses: 0,
            });
        }

        let record = self.conn.query_row(
            "SELECT
                CAST(COUNT(*) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'win' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'draw' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'loss' THEN 1 ELSE 0 END), 0) AS INTEGER)
             FROM analyzed_games
             WHERE lower(player_name) = lower(?)
               AND (
                   upper(COALESCE(opening_eco, '')) = upper(?)
                   OR lower(COALESCE(opening_name, '')) = lower(?)
               )",
            params![player, target, target],
            |row| {
                Ok(OpeningPersonalRecord {
                    games: row.get::<_, i32>(0)?.max(0) as u32,
                    wins: row.get::<_, i32>(1)?.max(0) as u32,
                    draws: row.get::<_, i32>(2)?.max(0) as u32,
                    losses: row.get::<_, i32>(3)?.max(0) as u32,
                })
            },
        )?;
        Ok(record)
    }

    /// Pre-fetches aggregated personal opening records for `player_name` keyed by both
    /// uppercased `opening_eco` and lowercased `opening_name`, allowing async callers to
    /// perform O(1) in-memory lookups without touching DuckDB outside `spawn_blocking`.
    pub fn load_player_opening_records(
        &self,
        player_name: &str,
    ) -> Result<HashMap<String, OpeningPersonalRecord>, Error> {
        let mut records = HashMap::new();
        let player = player_name.trim();
        if player.is_empty() {
            return Ok(records);
        }

        let mut eco_stmt = self.conn.prepare(
            "SELECT
                upper(trim(opening_eco)),
                CAST(COUNT(*) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'win' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'draw' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'loss' THEN 1 ELSE 0 END), 0) AS INTEGER)
             FROM analyzed_games
             WHERE lower(player_name) = lower(?)
               AND opening_eco IS NOT NULL
               AND trim(opening_eco) <> ''
             GROUP BY upper(trim(opening_eco))",
        )?;
        let mut eco_rows = eco_stmt.query(params![player])?;
        while let Some(row) = eco_rows.next()? {
            let key: String = row.get(0)?;
            records.insert(
                key,
                OpeningPersonalRecord {
                    games: row.get::<_, i32>(1)?.max(0) as u32,
                    wins: row.get::<_, i32>(2)?.max(0) as u32,
                    draws: row.get::<_, i32>(3)?.max(0) as u32,
                    losses: row.get::<_, i32>(4)?.max(0) as u32,
                },
            );
        }

        let mut name_stmt = self.conn.prepare(
            "SELECT
                lower(trim(opening_name)),
                CAST(COUNT(*) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'win' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'draw' THEN 1 ELSE 0 END), 0) AS INTEGER),
                CAST(COALESCE(SUM(CASE WHEN lower(result) = 'loss' THEN 1 ELSE 0 END), 0) AS INTEGER)
             FROM analyzed_games
             WHERE lower(player_name) = lower(?)
               AND opening_name IS NOT NULL
               AND trim(opening_name) <> ''
             GROUP BY lower(trim(opening_name))",
        )?;
        let mut name_rows = name_stmt.query(params![player])?;
        while let Some(row) = name_rows.next()? {
            let key: String = row.get(0)?;
            records.insert(
                key,
                OpeningPersonalRecord {
                    games: row.get::<_, i32>(1)?.max(0) as u32,
                    wins: row.get::<_, i32>(2)?.max(0) as u32,
                    draws: row.get::<_, i32>(3)?.max(0) as u32,
                    losses: row.get::<_, i32>(4)?.max(0) as u32,
                },
            );
        }

        Ok(records)
    }

    #[allow(dead_code)]
    pub fn delete_analyzed_game(
        &self,
        source_db: &str,
        source_game_id: i32,
        player_name: &str,
    ) -> Result<(), Error> {
        self.conn.execute(
            "DELETE FROM critical_moments WHERE source_db = ? AND source_game_id = ? AND player_name = ?",
            params![source_db, source_game_id, player_name],
        )?;
        self.conn.execute(
            "DELETE FROM analyzed_games WHERE source_db = ? AND source_game_id = ? AND player_name = ?",
            params![source_db, source_game_id, player_name],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idempotent_initialization_creates_expected_tables_and_schema_version() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("nested").join("coach.duckdb");

        {
            let store = CoachStore::open_or_init(&db_path).unwrap();
            let status = store.status().unwrap();
            assert_eq!(status.schema_version, "1");
            assert_eq!(status.analyzed_games_count, 0);
            assert_eq!(status.critical_moments_count, 0);
            assert_eq!(status.db_path, db_path.to_string_lossy());
        }

        // Second initialization on the existing database must succeed without error.
        let store = CoachStore::open_or_init(&db_path).unwrap();
        assert_eq!(
            store.get_meta("schema_version").unwrap().as_deref(),
            Some("1")
        );

        let mut stmt = store
            .conn
            .prepare(
                "SELECT table_name FROM information_schema.tables
                 WHERE table_schema = 'main'
                 ORDER BY table_name",
            )
            .unwrap();
        let tables: Vec<String> = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            tables,
            vec![
                "analyzed_games",
                "coach_meta",
                "critical_moments",
                "explorer_cache",
                "game_reviews",
                "repertoire_sheets",
                "sparring_sessions",
                "srs_cards",
                "srs_review_logs",
            ]
        );

        // Verify DuckDB memory_limit and threads bounds are applied and CHECKPOINT succeeds.
        let mem_limit: String = store
            .conn
            .query_row("SELECT current_setting('memory_limit')", [], |r| r.get(0))
            .unwrap();
        let threads: i64 = store
            .conn
            .query_row("SELECT CAST(current_setting('threads') AS BIGINT)", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(
            mem_limit.contains("256") || mem_limit.contains("244"),
            "unexpected DuckDB memory_limit: {mem_limit}"
        );
        assert_eq!(threads, 2);
        store.checkpoint().unwrap();
    }

    #[test]
    fn basic_crud_persists_games_moments_and_reopens_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let state = CoachState::default();

        let status = state
            .with_store(&db_path, |store| {
                store.upsert_analyzed_game(&AnalyzedGameRecord {
                    source_db: "alice_lichess.duckdb".into(),
                    source_game_id: 7,
                    player_name: "Alice".into(),
                    player_color: "white".into(),
                    opponent_name: Some("Bob".into()),
                    player_elo: Some(1650),
                    opponent_elo: Some(1680),
                    result: "loss".into(),
                    time_control: Some("300+0".into()),
                    time_class: "blitz".into(),
                    played_at: Some("2026-12-01 18:00:00".into()),
                    ply_count: Some(42),
                    opening_eco: Some("B20".into()),
                    opening_name: Some("Sicilian Defense".into()),
                    acpl: Some(48.5),
                    accuracy: Some(74.2),
                    blunders: 2,
                    mistakes: 1,
                    inaccuracies: 3,
                    engine_name: Some("Stockfish 17".into()),
                    analysis_depth: Some(18),
                })?;
                store.upsert_critical_moment(&CriticalMomentRecord {
                    id: "alice_lichess.duckdb:7:15".into(),
                    source_db: "alice_lichess.duckdb".into(),
                    source_game_id: 7,
                    player_name: "Alice".into(),
                    ply: 15,
                    fen_before: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".into(),
                    played_uci: "d1h5".into(),
                    played_san: "Qh5".into(),
                    best_uci: "g1f3".into(),
                    best_san: "Nf3".into(),
                    best_pv_uci: "g1f3 b8c6 f1b5".into(),
                    eval_before_cp: 35,
                    eval_after_cp: -240,
                    win_chance_loss: 27.4,
                    severity: "blunder".into(),
                    phase: "opening".into(),
                    clock_remaining_sec: Some(285.5),
                    move_time_sec: Some(4.5),
                    is_sacrifice: false,
                    tactical_tags: "[]".into(),
                    concepts_json: None,
                    explanation_md: None,
                })?;
                store.status()
            })
            .unwrap();

        assert_eq!(status.analyzed_games_count, 1);
        assert_eq!(status.critical_moments_count, 1);

        // Verify ON CONFLICT DO UPDATE path updates in-place without duplicating rows.
        state
            .with_store(&db_path, |store| {
                store.upsert_analyzed_game(&AnalyzedGameRecord {
                    source_db: "alice_lichess.duckdb".into(),
                    source_game_id: 7,
                    player_name: "Alice".into(),
                    player_color: "white".into(),
                    opponent_name: Some("Bob".into()),
                    player_elo: Some(1650),
                    opponent_elo: Some(1680),
                    result: "loss".into(),
                    time_control: Some("300+0".into()),
                    time_class: "blitz".into(),
                    played_at: Some("2026-12-01 18:00:00".into()),
                    ply_count: Some(42),
                    opening_eco: Some("B20".into()),
                    opening_name: Some("Sicilian Defense".into()),
                    acpl: Some(42.0),
                    accuracy: Some(78.0),
                    blunders: 1,
                    mistakes: 2,
                    inaccuracies: 3,
                    engine_name: Some("Stockfish 17".into()),
                    analysis_depth: Some(20),
                })?;
                let updated = store.status()?;
                assert_eq!(updated.analyzed_games_count, 1);
                let depth: i32 = store.conn.query_row(
                    "SELECT analysis_depth FROM analyzed_games WHERE source_game_id = 7",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(depth, 20);
                Ok(())
            })
            .unwrap();

        state
            .with_store(&db_path, |store| {
                store.delete_analyzed_game("alice_lichess.duckdb", 7, "Alice")?;
                let after = store.status()?;
                assert_eq!(after.analyzed_games_count, 0);
                assert_eq!(after.critical_moments_count, 0);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn batch_guard_prevents_concurrent_runs_and_supports_cancellation() {
        let state = CoachState::default();
        assert!(!state.cancel_batch());

        let guard = state.try_start_batch().unwrap();
        assert!(state.try_start_batch().is_err());
        assert!(!guard.cancel_flag().load(Ordering::SeqCst));
        assert!(state.cancel_batch());
        assert!(guard.cancel_flag().load(Ordering::SeqCst));

        drop(guard);
        assert!(!state.cancel_batch());
        let guard2 = state.try_start_batch().unwrap();
        assert!(!guard2.cancel_flag().load(Ordering::SeqCst));
    }

    #[test]
    fn reclassify_moments_retroactively_updates_tags_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let mut store = CoachStore::open_or_init(&db_path).unwrap();

        let game = AnalyzedGameRecord {
            source_db: "test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            player_color: "white".into(),
            opponent_name: Some("Bob".into()),
            player_elo: Some(1500),
            opponent_elo: Some(1500),
            result: "loss".into(),
            time_control: Some("180+0".into()),
            time_class: "blitz".into(),
            played_at: Some("2026-12-20 12:00:00".into()),
            ply_count: Some(40),
            opening_eco: Some("C50".into()),
            opening_name: Some("Italian Game".into()),
            acpl: Some(60.0),
            accuracy: Some(70.0),
            blunders: 2,
            mistakes: 0,
            inaccuracies: 0,
            engine_name: Some("Stockfish".into()),
            analysis_depth: Some(16),
        };

        let moments = vec![
            CriticalMomentRecord {
                id: "test.duckdb:1:7".into(),
                source_db: "test.duckdb".into(),
                source_game_id: 1,
                player_name: "Alice".into(),
                ply: 7,
                fen_before: "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
                    .into(),
                played_uci: "f3g5".into(),
                played_san: "Ng5".into(),
                best_uci: "d2d3".into(),
                best_san: "d3".into(),
                best_pv_uci: "d2d3 g8f6".into(),
                eval_before_cp: 30,
                eval_after_cp: -320,
                win_chance_loss: 30.0,
                severity: "blunder".into(),
                phase: "opening".into(),
                clock_remaining_sec: Some(140.0),
                move_time_sec: Some(1.5),
                is_sacrifice: false,
                tactical_tags: "[]".into(),
                concepts_json: None,
                explanation_md: None,
            },
            CriticalMomentRecord {
                id: "test.duckdb:1:79".into(),
                source_db: "test.duckdb".into(),
                source_game_id: 1,
                player_name: "Alice".into(),
                ply: 79,
                fen_before: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 40".into(),
                played_uci: "d1d2".into(),
                played_san: "Rd2".into(),
                best_uci: "g1f1".into(),
                best_san: "Kf1".into(),
                best_pv_uci: "g1f1".into(),
                eval_before_cp: 0,
                eval_after_cp: -1000,
                win_chance_loss: 47.5,
                severity: "blunder".into(),
                phase: "endgame".into(),
                clock_remaining_sec: Some(12.0),
                move_time_sec: Some(0.9),
                is_sacrifice: false,
                tactical_tags: "[]".into(),
                concepts_json: None,
                explanation_md: None,
            },
        ];

        store.save_game_analysis(&game, &moments).unwrap();

        let count = store.reclassify_moments(Some("alice")).unwrap();
        assert_eq!(count, 2);

        let tags1: String = store
            .conn
            .query_row(
                "SELECT tactical_tags FROM critical_moments WHERE id = 'test.duckdb:1:7'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let parsed1: Vec<String> = serde_json::from_str(&tags1).unwrap();
        assert!(parsed1.contains(&"hanging_piece".to_string()));
        assert!(parsed1.contains(&"impulsive_move".to_string()));

        let tags2: String = store
            .conn
            .query_row(
                "SELECT tactical_tags FROM critical_moments WHERE id = 'test.duckdb:1:79'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let parsed2: Vec<String> = serde_json::from_str(&tags2).unwrap();
        assert!(parsed2.contains(&"allowed_mate".to_string()));
        assert!(parsed2.contains(&"endgame_rook".to_string()));
        assert!(parsed2.contains(&"time_trouble".to_string()));
        assert!(!parsed2.contains(&"impulsive_move".to_string()));
    }

    #[test]
    fn concepts_cache_roundtrip_and_force_recompute() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let mut store = CoachStore::open_or_init(&db_path).unwrap();

        let game = AnalyzedGameRecord {
            source_db: "test.duckdb".into(),
            source_game_id: 7,
            player_name: "Alice".into(),
            player_color: "white".into(),
            opponent_name: Some("Bob".into()),
            player_elo: Some(1650),
            opponent_elo: Some(1660),
            result: "loss".into(),
            time_control: Some("300+0".into()),
            time_class: "blitz".into(),
            played_at: Some("2026-12-22 10:00:00".into()),
            ply_count: Some(36),
            opening_eco: Some("C50".into()),
            opening_name: Some("Italian Game".into()),
            acpl: Some(55.0),
            accuracy: Some(74.0),
            blunders: 1,
            mistakes: 0,
            inaccuracies: 0,
            engine_name: Some("Stockfish".into()),
            analysis_depth: Some(14),
        };

        let moment_id = "test.duckdb:7:21";
        let moment = CriticalMomentRecord {
            id: moment_id.into(),
            source_db: "test.duckdb".into(),
            source_game_id: 7,
            player_name: "Alice".into(),
            ply: 21,
            fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".into(),
            played_uci: "f3e5".into(),
            played_san: "Ne5".into(),
            best_uci: "d2b4".into(),
            best_san: "Qxb4".into(),
            best_pv_uci: "d2b4 h7h6".into(),
            eval_before_cp: 320,
            eval_after_cp: -290,
            win_chance_loss: 52.0,
            severity: "blunder".into(),
            phase: "middlegame".into(),
            clock_remaining_sec: Some(120.0),
            move_time_sec: Some(4.0),
            is_sacrifice: false,
            tactical_tags: r#"["hanging_piece","missed_tactic"]"#.into(),
            concepts_json: None,
            explanation_md: None,
        };

        store.save_game_analysis(&game, &[moment]).unwrap();

        // Initially no concepts cached.
        let before_ctx = store.get_moment_for_concepts(moment_id).unwrap().unwrap();
        assert!(before_ctx.concepts_json.is_none());

        // Compute + cache in DuckDB.
        let computed = store
            .get_or_compute_moment_concepts(moment_id, false)
            .unwrap();
        assert_eq!(computed.schema_version, CONCEPTS_SCHEMA_VERSION);
        assert_eq!(computed.played_san.as_deref(), Some("Ne5"));
        assert_eq!(computed.best_san.as_deref(), Some("Qxb4"));
        assert_eq!(computed.socratic_hints.len(), 3);

        // Verify persisted raw JSON round-trips cleanly.
        let after_ctx = store.get_moment_for_concepts(moment_id).unwrap().unwrap();
        let raw = after_ctx.concepts_json.expect("concepts_json persisted");
        let parsed: MoveComparisonConcepts = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, computed);

        // Verify explicit save_moment_concepts + cache hit returns cached value,
        // and force_recompute overwrites with freshly computed value.
        let mut modified = computed.clone();
        modified.phase = "cached_sentinel".into();
        let modified_json = serde_json::to_string(&modified).unwrap();
        store.save_moment_concepts(moment_id, &modified_json).unwrap();

        let from_cache = store
            .get_or_compute_moment_concepts(moment_id, false)
            .unwrap();
        assert_eq!(from_cache.phase, "cached_sentinel");

        let recomputed = store
            .get_or_compute_moment_concepts(moment_id, true)
            .unwrap();
        assert_eq!(recomputed, computed);
    }

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        previous: Option<String>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let previous = std::env::var(key).ok();
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { key, previous }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match self.previous.as_deref() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn llm_config_defaults_masking_update_semantics_env_fallback_and_validation() {
        let _env_lock = ENV_LOCK.lock().unwrap();
        let _env_guard = EnvVarGuard::set(COACH_LLM_API_KEY_ENV, None);

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let store = CoachStore::open_or_init(&db_path).unwrap();

        // 1. Defaults when coach_meta has no llm_* entries.
        let defaults = store.get_llm_config().unwrap();
        assert_eq!(defaults.provider, DEFAULT_LLM_PROVIDER);
        assert_eq!(defaults.base_url, DEFAULT_OLLAMA_BASE_URL);
        assert_eq!(defaults.model, DEFAULT_LLM_MODEL);
        assert_eq!(defaults.language, DEFAULT_LLM_LANGUAGE);
        assert_eq!(defaults.timeout_sec, DEFAULT_LLM_TIMEOUT_SEC);
        assert!(!defaults.has_api_key);
        assert!(defaults.api_key_masked.is_none());

        // 2. Saving an API key masks it in CoachLlmConfigView while runtime config resolves raw key.
        let secret = "sk-test-secret-4f9a";
        let saved = store
            .save_llm_config(&CoachLlmConfigInput {
                provider: "openai_compatible".into(),
                base_url: "https://api.example.com/v1/".into(),
                model: "gpt-4o-mini".into(),
                api_key: Some(format!("  {secret}  ")),
                language: "en".into(),
                timeout_sec: 60,
            })
            .unwrap();
        assert_eq!(saved.provider, "openai_compatible");
        assert_eq!(saved.base_url, "https://api.example.com/v1");
        assert_eq!(saved.model, "gpt-4o-mini");
        assert_eq!(saved.language, "en");
        assert_eq!(saved.timeout_sec, 60);
        assert!(saved.has_api_key);
        let masked = saved.api_key_masked.as_deref().expect("masked key present");
        assert_ne!(masked, secret);
        assert!(!masked.contains("secret"));
        assert!(masked.ends_with("4f9a"));

        let runtime = store.get_llm_runtime_config().unwrap();
        assert_eq!(runtime.api_key.as_deref(), Some(secret));

        // 3. Updating config with api_key: None preserves the existing stored key.
        let updated = store
            .save_llm_config(&CoachLlmConfigInput {
                provider: "openai_compatible".into(),
                base_url: "https://api.example.com/v1".into(),
                model: "gpt-4.1-mini".into(),
                api_key: None,
                language: "fr".into(),
                timeout_sec: 30,
            })
            .unwrap();
        assert_eq!(updated.model, "gpt-4.1-mini");
        assert_eq!(updated.language, "fr");
        assert_eq!(updated.timeout_sec, 30);
        assert!(updated.has_api_key);
        assert_eq!(updated.api_key_masked.as_deref(), Some(masked));
        assert_eq!(
            store.get_llm_runtime_config().unwrap().api_key.as_deref(),
            Some(secret)
        );

        // 4. Updating config with api_key: Some("") clears the stored key.
        let cleared = store
            .save_llm_config(&CoachLlmConfigInput {
                provider: "openai_compatible".into(),
                base_url: "https://api.example.com/v1".into(),
                model: "gpt-4.1-mini".into(),
                api_key: Some("   ".into()),
                language: "fr".into(),
                timeout_sec: 30,
            })
            .unwrap();
        assert!(!cleared.has_api_key);
        assert!(cleared.api_key_masked.is_none());
        assert!(store.get_llm_runtime_config().unwrap().api_key.is_none());

        // 5. Env fallback COACH_LLM_API_KEY applies for openai_compatible when no key is stored,
        //    never leaks raw key in view, and does NOT apply to ollama.
        {
            let _fallback_guard =
                EnvVarGuard::set(COACH_LLM_API_KEY_ENV, Some("sk-env-fallback-99ab"));
            let view = store.get_llm_config().unwrap();
            assert!(view.has_api_key);
            let env_masked = view.api_key_masked.as_deref().expect("env masked key");
            assert_ne!(env_masked, "sk-env-fallback-99ab");
            assert!(env_masked.ends_with("99ab"));
            assert_eq!(
                store.get_llm_runtime_config().unwrap().api_key.as_deref(),
                Some("sk-env-fallback-99ab")
            );

            // Switch to ollama (no stored key) -> env fallback must not apply.
            let ollama_view = store
                .save_llm_config(&CoachLlmConfigInput {
                    provider: "ollama".into(),
                    base_url: DEFAULT_OLLAMA_BASE_URL.into(),
                    model: DEFAULT_LLM_MODEL.into(),
                    api_key: None,
                    language: "fr".into(),
                    timeout_sec: 45,
                })
                .unwrap();
            assert!(!ollama_view.has_api_key);
            assert!(ollama_view.api_key_masked.is_none());
        }

        // 6. Invalid provider and invalid URL are rejected cleanly without corrupting stored config.
        let bad_provider = store.save_llm_config(&CoachLlmConfigInput {
            provider: "anthropic_unknown".into(),
            base_url: "https://api.example.com".into(),
            model: "test".into(),
            api_key: None,
            language: "fr".into(),
            timeout_sec: 45,
        });
        assert!(bad_provider.is_err());

        let bad_url = store.save_llm_config(&CoachLlmConfigInput {
            provider: "ollama".into(),
            base_url: "ftp://127.0.0.1:11434".into(),
            model: DEFAULT_LLM_MODEL.into(),
            api_key: None,
            language: "fr".into(),
            timeout_sec: 45,
        });
        assert!(bad_url.is_err());

        // Stored config remains intact after rejected writes.
        let after_errors = store.get_llm_config().unwrap();
        assert_eq!(after_errors.provider, "ollama");
        assert_eq!(after_errors.base_url, DEFAULT_OLLAMA_BASE_URL);
    }

    struct CountingMockTransport {
        calls: std::sync::atomic::AtomicUsize,
        replies: Vec<String>,
    }

    impl CountingMockTransport {
        fn new(replies: Vec<String>) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                replies,
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl llm::LlmTransport for CountingMockTransport {
        fn chat<'a>(
            &'a self,
            _config: &'a LlmRuntimeConfig,
            _messages: &'a [llm::ChatMessage],
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, String>> + Send + 'a>>
        {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            let reply = self
                .replies
                .get(idx)
                .cloned()
                .unwrap_or_else(|| self.replies.last().cloned().unwrap_or_default());
            Box::pin(async move { Ok(reply) })
        }
    }

    #[tokio::test]
    async fn explanation_md_cache_lifecycle_three_calls_with_mock_transport() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let state = CoachState::default();

        let moment_id = "test.duckdb:9:21";
        state
            .with_store(&db_path, |store| {
                store.save_llm_config(&CoachLlmConfigInput {
                    provider: "ollama".into(),
                    base_url: DEFAULT_OLLAMA_BASE_URL.into(),
                    model: DEFAULT_LLM_MODEL.into(),
                    api_key: None,
                    language: "fr".into(),
                    timeout_sec: 45,
                })?;

                let game = AnalyzedGameRecord {
                    source_db: "test.duckdb".into(),
                    source_game_id: 9,
                    player_name: "Alice".into(),
                    player_color: "white".into(),
                    opponent_name: Some("Bob".into()),
                    player_elo: Some(1650),
                    opponent_elo: Some(1660),
                    result: "loss".into(),
                    time_control: Some("300+0".into()),
                    time_class: "blitz".into(),
                    played_at: Some("2026-12-22 10:00:00".into()),
                    ply_count: Some(36),
                    opening_eco: Some("C50".into()),
                    opening_name: Some("Italian Game".into()),
                    acpl: Some(55.0),
                    accuracy: Some(74.0),
                    blunders: 1,
                    mistakes: 0,
                    inaccuracies: 0,
                    engine_name: Some("Stockfish".into()),
                    analysis_depth: Some(14),
                };

                let moment = CriticalMomentRecord {
                    id: moment_id.into(),
                    source_db: "test.duckdb".into(),
                    source_game_id: 9,
                    player_name: "Alice".into(),
                    ply: 21,
                    fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".into(),
                    played_uci: "f3e5".into(),
                    played_san: "Ne5".into(),
                    best_uci: "d2b4".into(),
                    best_san: "Qxb4".into(),
                    best_pv_uci: "d2b4 h7h6".into(),
                    eval_before_cp: 320,
                    eval_after_cp: -290,
                    win_chance_loss: 52.0,
                    severity: "blunder".into(),
                    phase: "middlegame".into(),
                    clock_remaining_sec: Some(120.0),
                    move_time_sec: Some(4.0),
                    is_sacrifice: false,
                    tactical_tags: r#"["hanging_piece","missed_tactic"]"#.into(),
                    concepts_json: None,
                    explanation_md: None,
                };

                store.save_game_analysis(&game, &[moment])?;
                assert!(store.get_moment_explanation(moment_id)?.is_none());
                Ok(())
            })
            .unwrap();

        let first_md = "1. Ne5 abandonne le gain immédiat.\n2. Qxb4 capture la pièce non défendue sur b4.\n3. Vérifiez toujours les pièces en prise avant de déplacer un cavalier.".to_string();
        let regenerated_md = "1. Après Ne5, vous manquez la capture gratuite.\n2. Qxb4 prend simplement sur b4.\n3. Scannez les captures gagnantes à chaque coup.".to_string();

        let transport = CountingMockTransport::new(vec![first_md.clone(), regenerated_md.clone()]);

        // 1st call: cache miss -> invokes mock (count = 1), from_cache = false, persists in DuckDB.
        let req1 = llm::CoachExplainMomentRequest {
            moment_id: moment_id.into(),
            mode: "explain".into(),
            hint_level: None,
            force_regenerate: false,
        };
        let res1 = crate::coach::run_explain_moment_with_state(&state, &db_path, &transport, &req1)
            .await
            .unwrap();
        assert_eq!(transport.call_count(), 1);
        assert!(!res1.from_cache);
        assert!(!res1.used_fallback);
        assert!(res1.grounding_warnings.is_empty());
        assert_eq!(res1.explanation_md, first_md);
        assert!(!res1.arrows.is_empty());

        let persisted1 = state
            .with_store(&db_path, |store| store.get_moment_explanation(moment_id))
            .unwrap();
        assert_eq!(persisted1.as_deref(), Some(first_md.as_str()));

        // 2nd call: cache hit -> returns cached explanation, from_cache = true, mock count STILL 1.
        let res2 = crate::coach::run_explain_moment_with_state(&state, &db_path, &transport, &req1)
            .await
            .unwrap();
        assert_eq!(transport.call_count(), 1);
        assert!(res2.from_cache);
        assert!(!res2.used_fallback);
        assert!(!res2.repaired);
        assert!(res2.grounding_warnings.is_empty());
        assert_eq!(res2.explanation_md, first_md);
        assert_eq!(res2.arrows, res1.arrows);
        assert_eq!(res2.highlight_squares, res1.highlight_squares);

        // 3rd call: force_regenerate = true -> invokes mock again (count = 2), updates cache.
        let req3 = llm::CoachExplainMomentRequest {
            moment_id: moment_id.into(),
            mode: "explain".into(),
            hint_level: None,
            force_regenerate: true,
        };
        let res3 = crate::coach::run_explain_moment_with_state(&state, &db_path, &transport, &req3)
            .await
            .unwrap();
        assert_eq!(transport.call_count(), 2);
        assert!(!res3.from_cache);
        assert!(!res3.used_fallback);
        assert!(res3.grounding_warnings.is_empty());
        assert_eq!(res3.explanation_md, regenerated_md);

        let persisted3 = state
            .with_store(&db_path, |store| store.get_moment_explanation(moment_id))
            .unwrap();
        assert_eq!(persisted3.as_deref(), Some(regenerated_md.as_str()));

        // Verify non-explain mode does NOT return cached explain text and does NOT overwrite it.
        let hint_transport = CountingMockTransport::new(vec![
            "Regardez la sécurité des pièces adverses avant d'agir.".into(),
        ]);
        let hint_req = llm::CoachExplainMomentRequest {
            moment_id: moment_id.into(),
            mode: "socratic_hint".into(),
            hint_level: Some(1),
            force_regenerate: false,
        };
        let hint_res = crate::coach::run_explain_moment_with_state(
            &state,
            &db_path,
            &hint_transport,
            &hint_req,
        )
        .await
        .unwrap();
        assert_eq!(hint_transport.call_count(), 1);
        assert!(!hint_res.from_cache);
        assert!(hint_res.arrows.is_empty());
        let still_explain = state
            .with_store(&db_path, |store| store.get_moment_explanation(moment_id))
            .unwrap();
        assert_eq!(still_explain.as_deref(), Some(regenerated_md.as_str()));
    }

    #[tokio::test]
    async fn explanation_cache_does_not_persist_fallback_or_grounding_warning_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let state = CoachState::default();

        let moment_id = "test.duckdb:10:21";
        state
            .with_store(&db_path, |store| {
                store.save_llm_config(&CoachLlmConfigInput {
                    provider: "ollama".into(),
                    base_url: DEFAULT_OLLAMA_BASE_URL.into(),
                    model: DEFAULT_LLM_MODEL.into(),
                    api_key: None,
                    language: "fr".into(),
                    timeout_sec: 45,
                })?;

                let game = AnalyzedGameRecord {
                    source_db: "test.duckdb".into(),
                    source_game_id: 10,
                    player_name: "Alice".into(),
                    player_color: "white".into(),
                    opponent_name: Some("Bob".into()),
                    player_elo: Some(1650),
                    opponent_elo: Some(1660),
                    result: "loss".into(),
                    time_control: Some("300+0".into()),
                    time_class: "blitz".into(),
                    played_at: Some("2026-12-22 10:00:00".into()),
                    ply_count: Some(36),
                    opening_eco: Some("C50".into()),
                    opening_name: Some("Italian Game".into()),
                    acpl: Some(55.0),
                    accuracy: Some(74.0),
                    blunders: 1,
                    mistakes: 0,
                    inaccuracies: 0,
                    engine_name: Some("Stockfish".into()),
                    analysis_depth: Some(14),
                };

                let moment = CriticalMomentRecord {
                    id: moment_id.into(),
                    source_db: "test.duckdb".into(),
                    source_game_id: 10,
                    player_name: "Alice".into(),
                    ply: 21,
                    fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".into(),
                    played_uci: "f3e5".into(),
                    played_san: "Ne5".into(),
                    best_uci: "d2b4".into(),
                    best_san: "Qxb4".into(),
                    best_pv_uci: "d2b4 h7h6".into(),
                    eval_before_cp: 320,
                    eval_after_cp: -290,
                    win_chance_loss: 52.0,
                    severity: "blunder".into(),
                    phase: "middlegame".into(),
                    clock_remaining_sec: Some(120.0),
                    move_time_sec: Some(4.0),
                    is_sacrifice: false,
                    tactical_tags: r#"["hanging_piece","missed_tactic"]"#.into(),
                    concepts_json: None,
                    explanation_md: None,
                };

                store.save_game_analysis(&game, &[moment])?;
                Ok(())
            })
            .unwrap();

        let req = llm::CoachExplainMomentRequest {
            moment_id: moment_id.into(),
            mode: "explain".into(),
            hint_level: None,
            force_regenerate: false,
        };

        // 1. Hallucinated move on both attempts -> fallback -> must NOT be cached.
        let hallucinating = CountingMockTransport::new(vec![
            "Jouez Qh7# immédiatement.".into(),
            "Essayez encore Qh7#.".into(),
        ]);
        let res_fallback =
            crate::coach::run_explain_moment_with_state(&state, &db_path, &hallucinating, &req)
                .await
                .unwrap();
        assert!(res_fallback.used_fallback);
        assert!(state
            .with_store(&db_path, |store| store.get_moment_explanation(moment_id))
            .unwrap()
            .is_none());

        // 2. Non-blocking grounding warning (ungrounded square a1) -> must NOT be cached.
        let warning_transport = CountingMockTransport::new(vec![
            "Ne5 manque Qxb4 qui contrôle la case a1.".into(),
        ]);
        let res_warn = crate::coach::run_explain_moment_with_state(
            &state,
            &db_path,
            &warning_transport,
            &req,
        )
        .await
        .unwrap();
        assert!(!res_warn.used_fallback);
        assert!(!res_warn.grounding_warnings.is_empty());
        assert!(state
            .with_store(&db_path, |store| store.get_moment_explanation(moment_id))
            .unwrap()
            .is_none());
    }

    #[test]
    fn srs_full_lifecycle_sync_queue_check_review_and_manage() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let mut store = CoachStore::open_or_init(&db_path).unwrap();

        let game = AnalyzedGameRecord {
            source_db: "srs_test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            player_color: "white".into(),
            opponent_name: Some("Bob".into()),
            player_elo: Some(1650),
            opponent_elo: Some(1660),
            result: "loss".into(),
            time_control: Some("300+0".into()),
            time_class: "blitz".into(),
            played_at: Some("2026-12-22 10:00:00".into()),
            ply_count: Some(40),
            opening_eco: Some("C50".into()),
            opening_name: Some("Italian Game".into()),
            acpl: Some(55.0),
            accuracy: Some(74.0),
            blunders: 2,
            mistakes: 1,
            inaccuracies: 1,
            engine_name: Some("Stockfish".into()),
            analysis_depth: Some(16),
        };

        let m_high = CriticalMomentRecord {
            id: "srs_test.duckdb:1:21".into(),
            source_db: "srs_test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            ply: 21,
            fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".into(),
            played_uci: "f3e5".into(),
            played_san: "Ne5".into(),
            best_uci: "d2b4".into(),
            best_san: "Qxb4".into(),
            best_pv_uci: "d2b4 h7h6 d1d6".into(),
            eval_before_cp: 320,
            eval_after_cp: -290,
            win_chance_loss: 52.0,
            severity: "blunder".into(),
            phase: "middlegame".into(),
            clock_remaining_sec: Some(120.0),
            move_time_sec: Some(4.0),
            is_sacrifice: false,
            tactical_tags: r#"["hanging_piece","missed_tactic"]"#.into(),
            concepts_json: None,
            explanation_md: None,
        };

        let m_mid = CriticalMomentRecord {
            id: "srs_test.duckdb:1:33".into(),
            source_db: "srs_test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            ply: 33,
            fen_before: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 40".into(),
            played_uci: "d1d2".into(),
            played_san: "Rd2".into(),
            best_uci: "g1f1".into(),
            best_san: "Kf1".into(),
            best_pv_uci: "g1f1 g7g6".into(),
            eval_before_cp: 40,
            eval_after_cp: -250,
            win_chance_loss: 28.0,
            severity: "mistake".into(),
            phase: "endgame".into(),
            clock_remaining_sec: Some(90.0),
            move_time_sec: Some(6.0),
            is_sacrifice: false,
            tactical_tags: r#"["endgame_rook"]"#.into(),
            concepts_json: None,
            explanation_md: None,
        };

        let m_low_excluded = CriticalMomentRecord {
            id: "srs_test.duckdb:1:5".into(),
            source_db: "srs_test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            ply: 5,
            fen_before: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".into(),
            played_uci: "a7a6".into(),
            played_san: "a6".into(),
            best_uci: "e7e5".into(),
            best_san: "e5".into(),
            best_pv_uci: "e7e5 g1f3".into(),
            eval_before_cp: 20,
            eval_after_cp: -30,
            win_chance_loss: 8.5,
            severity: "inaccuracy".into(),
            phase: "opening".into(),
            clock_remaining_sec: Some(295.0),
            move_time_sec: Some(2.0),
            is_sacrifice: false,
            tactical_tags: "[]".into(),
            concepts_json: None,
            explanation_md: None,
        };

        let m_auto_enroll = CriticalMomentRecord {
            id: "srs_test.duckdb:1:39".into(),
            source_db: "srs_test.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            ply: 39,
            fen_before: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 40".into(),
            played_uci: "d1d3".into(),
            played_san: "Rd3".into(),
            best_uci: "g1f1".into(),
            best_san: "Kf1".into(),
            best_pv_uci: "g1f1".into(),
            eval_before_cp: 10,
            eval_after_cp: -100,
            win_chance_loss: 10.0,
            severity: "mistake".into(),
            phase: "endgame".into(),
            clock_remaining_sec: Some(50.0),
            move_time_sec: Some(3.0),
            is_sacrifice: false,
            tactical_tags: r#"["endgame_rook"]"#.into(),
            concepts_json: None,
            explanation_md: None,
        };

        store
            .save_game_analysis(
                &game,
                &[
                    m_high.clone(),
                    m_mid.clone(),
                    m_low_excluded.clone(),
                    m_auto_enroll.clone(),
                ],
            )
            .unwrap();

        // 1. Sync with defaults (min_win_chance_loss=12.0, severities=[blunder, missed_win, mistake]).
        let sync1 = store
            .sync_srs_deck(&SrsSyncRequest {
                player_name: "alice".into(),
                source_db: None,
                severities: vec![],
                min_win_chance_loss: None,
                tag_filter: None,
                phase_filter: None,
                max_new_cards: None,
            })
            .unwrap();
        assert_eq!(sync1.added_cards, 2);
        assert_eq!(sync1.already_enrolled, 0);
        assert_eq!(sync1.total_deck_size, 2);

        // 2. Idempotent 2nd sync adds 0 duplicates and counts both as already_enrolled.
        let sync2 = store
            .sync_srs_deck(&SrsSyncRequest {
                player_name: "Alice".into(),
                source_db: Some("srs_test.duckdb".into()),
                severities: vec![],
                min_win_chance_loss: None,
                tag_filter: None,
                phase_filter: None,
                max_new_cards: None,
            })
            .unwrap();
        assert_eq!(sync2.added_cards, 0);
        assert_eq!(sync2.already_enrolled, 2);
        assert_eq!(sync2.total_deck_size, 2);

        // 3. Queue with include_new=true returns new cards ordered by win_chance_loss DESC
        //    with accurate stats and monotonic precomputed intervals.
        let queue1 = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: None,
                phase_filter: None,
                limit: 10,
                include_new: true,
            })
            .unwrap();
        assert_eq!(queue1.stats.total_cards, 2);
        assert_eq!(queue1.stats.new_cards, 2);
        assert_eq!(queue1.stats.due_now, 2);
        assert_eq!(queue1.stats.learning_cards, 0);
        assert_eq!(queue1.stats.review_cards, 0);
        assert_eq!(queue1.stats.reviewed_today, 0);
        assert!(queue1.stats.retention_rate_30d.is_none());
        assert_eq!(queue1.cards.len(), 2);
        assert_eq!(queue1.cards[0].moment_id, m_high.id);
        assert_eq!(queue1.cards[1].moment_id, m_mid.id);
        assert!(queue1.cards[0].intervals.again_hours < queue1.cards[0].intervals.hard_hours);
        assert!(queue1.cards[0].intervals.hard_hours <= queue1.cards[0].intervals.good_hours);
        assert!(queue1.cards[0].intervals.good_hours < queue1.cards[0].intervals.easy_hours);
        assert_eq!(
            queue1.cards[0].tactical_tags,
            vec!["hanging_piece".to_string(), "missed_tactic".to_string()]
        );

        // Tag filter + include_new=false check.
        let filtered_q = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: Some("ENDGAME_ROOK".into()),
                phase_filter: Some("endgame".into()),
                limit: 10,
                include_new: true,
            })
            .unwrap();
        assert_eq!(filtered_q.stats.total_cards, 1);
        assert_eq!(filtered_q.cards.len(), 1);
        assert_eq!(filtered_q.cards[0].moment_id, m_mid.id);

        let no_new_q = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: None,
                phase_filter: None,
                limit: 10,
                include_new: false,
            })
            .unwrap();
        assert!(no_new_q.cards.is_empty());

        // 4. Drill move validation against stored critical moment.
        let check_best = store
            .check_srs_move(&SrsCheckMoveRequest {
                moment_id: m_high.id.clone(),
                candidate_uci: "d2b4".into(),
                wrong_attempts: 0,
                hint_level_used: 0,
                solve_time_sec: Some(8.5),
            })
            .unwrap();
        assert_eq!(check_best.status, "best");
        assert_eq!(check_best.expected_best_san.as_deref(), Some("Qxb4"));
        assert_eq!(check_best.opponent_reply_uci.as_deref(), Some("h7h6"));
        assert_eq!(check_best.next_player_uci.as_deref(), Some("d1d6"));
        assert_eq!(check_best.suggested_rating, "easy");

        let check_blunder = store
            .check_srs_move(&SrsCheckMoveRequest {
                moment_id: m_high.id.clone(),
                candidate_uci: "f3e5".into(),
                wrong_attempts: 0,
                hint_level_used: 0,
                solve_time_sec: Some(5.0),
            })
            .unwrap();
        assert_eq!(check_blunder.status, "repeated_blunder");
        assert!(check_blunder.expected_best_san.is_none());
        assert_eq!(check_blunder.suggested_rating, "again");

        // 5. Submit 'good' review on m_high -> exits due_now, increments reviewed_today,
        //    persists srs_review_logs row, retention_rate_30d == 100%.
        let rev_good = store
            .submit_srs_review(&SrsReviewRequest {
                moment_id: m_high.id.clone(),
                rating: "good".into(),
                wrong_attempts: 0,
                hint_level_used: 0,
                solve_time_sec: Some(19.2),
            })
            .unwrap();
        assert_eq!(rev_good.state, "review");
        assert_eq!(rev_good.reps, 1);
        assert_eq!(rev_good.lapses, 0);
        assert!(rev_good.interval_days >= 1.0);
        assert_eq!(rev_good.stats.total_cards, 2);
        assert_eq!(rev_good.stats.due_now, 1);
        assert_eq!(rev_good.stats.review_cards, 1);
        assert_eq!(rev_good.stats.new_cards, 1);
        assert_eq!(rev_good.stats.reviewed_today, 1);
        assert!((rev_good.stats.retention_rate_30d.unwrap() - 100.0).abs() < 1e-6);

        let log_count: i64 = store
            .conn
            .query_row("SELECT COUNT(*) FROM srs_review_logs", [], |row| row.get(0))
            .unwrap();
        assert_eq!(log_count, 1);

        // 6. Submit 'again' on the review card m_high -> moves to relearning, increments lapses,
        //    retention_rate_30d becomes 50%.
        let rev_again = store
            .submit_srs_review(&SrsReviewRequest {
                moment_id: m_high.id.clone(),
                rating: "again".into(),
                wrong_attempts: 2,
                hint_level_used: 1,
                solve_time_sec: Some(30.0),
            })
            .unwrap();
        assert_eq!(rev_again.state, "relearning");
        assert_eq!(rev_again.lapses, 1);
        assert_eq!(rev_again.stats.learning_cards, 1);
        assert_eq!(rev_again.stats.reviewed_today, 2);
        assert!((rev_again.stats.retention_rate_30d.unwrap() - 50.0).abs() < 1e-6);

        // 7. Auto-enrollment on submit_srs_review for a moment not yet in srs_cards.
        let rev_auto = store
            .submit_srs_review(&SrsReviewRequest {
                moment_id: m_auto_enroll.id.clone(),
                rating: "good".into(),
                wrong_attempts: 0,
                hint_level_used: 0,
                solve_time_sec: Some(12.0),
            })
            .unwrap();
        assert_eq!(rev_auto.state, "review");
        assert_eq!(rev_auto.stats.total_cards, 3);
        assert_eq!(rev_auto.stats.reviewed_today, 3);

        // 8. Priority ordering check: make m_high (relearning) overdue by 5 min and
        //    m_auto_enroll (review) overdue by 2 hours, while m_mid is still new.
        //    Expected order: m_high (relearning) -> m_auto_enroll (review) -> m_mid (new).
        let five_min_ago = format_duckdb_utc(Utc::now() - Duration::minutes(5));
        let two_hours_ago = format_duckdb_utc(Utc::now() - Duration::hours(2));
        store
            .conn
            .execute(
                "UPDATE srs_cards SET due_at = CAST(? AS TIMESTAMP) WHERE moment_id = ?",
                params![five_min_ago, m_high.id],
            )
            .unwrap();
        store
            .conn
            .execute(
                "UPDATE srs_cards SET due_at = CAST(? AS TIMESTAMP) WHERE moment_id = ?",
                params![two_hours_ago, m_auto_enroll.id],
            )
            .unwrap();

        let priority_q = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: None,
                phase_filter: None,
                limit: 10,
                include_new: true,
            })
            .unwrap();
        assert_eq!(priority_q.stats.due_now, 3);
        assert_eq!(
            priority_q
                .cards
                .iter()
                .map(|c| c.moment_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                m_high.id.as_str(),
                m_auto_enroll.id.as_str(),
                m_mid.id.as_str()
            ]
        );

        // 9. manage_srs_card("reset") resets card back to 'new' with zeroed reps/lapses.
        assert!(store.manage_srs_card(&m_high.id, "reset").unwrap());
        let after_reset = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: None,
                phase_filter: None,
                limit: 10,
                include_new: true,
            })
            .unwrap();
        let reset_card = after_reset
            .cards
            .iter()
            .find(|c| c.moment_id == m_high.id)
            .expect("reset card still in deck");
        assert_eq!(reset_card.state, "new");
        assert_eq!(reset_card.reps, 0);
        assert_eq!(reset_card.lapses, 0);
        assert_eq!(reset_card.stability, 0.0);
        assert_eq!(reset_card.difficulty, 5.0);
        assert!(reset_card.last_review.is_none());

        // 10. manage_srs_card("remove") deletes from srs_cards without touching critical_moments.
        assert!(store.manage_srs_card(&m_high.id, "remove").unwrap());
        assert!(!store.manage_srs_card(&m_high.id, "remove").unwrap());
        let moment_still_exists: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM critical_moments WHERE id = ?",
                params![m_high.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(moment_still_exists, 1);

        // Invalid action returns clean error.
        assert!(store.manage_srs_card(&m_mid.id, "archive").is_err());
    }

    #[test]
    fn srs_sync_respects_max_new_cards_and_migrates_existing_db_idempotently() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach_legacy.duckdb");

        // Simulate an existing pre-Phase-3 coach.duckdb without srs_review_logs.
        {
            let config = Config::default().access_mode(AccessMode::ReadWrite).unwrap();
            let conn = Connection::open_with_flags(&db_path, config).unwrap();
            conn.execute_batch(
                "CREATE TABLE coach_meta (key VARCHAR PRIMARY KEY, value VARCHAR);
                 INSERT INTO coach_meta VALUES ('schema_version', '1');
                 CREATE TABLE analyzed_games (
                     source_db VARCHAR NOT NULL, source_game_id INTEGER NOT NULL,
                     player_name VARCHAR NOT NULL, player_color VARCHAR NOT NULL,
                     opponent_name VARCHAR, player_elo INTEGER, opponent_elo INTEGER,
                     result VARCHAR NOT NULL, time_control VARCHAR, time_class VARCHAR NOT NULL,
                     played_at TIMESTAMP, ply_count INTEGER, opening_eco VARCHAR,
                     opening_name VARCHAR, acpl DOUBLE, accuracy DOUBLE,
                     blunders INTEGER NOT NULL DEFAULT 0, mistakes INTEGER NOT NULL DEFAULT 0,
                     inaccuracies INTEGER NOT NULL DEFAULT 0, engine_name VARCHAR,
                     analysis_depth INTEGER, analyzed_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                     PRIMARY KEY (source_db, source_game_id, player_name)
                 );
                 CREATE TABLE critical_moments (
                     id VARCHAR PRIMARY KEY, source_db VARCHAR NOT NULL,
                     source_game_id INTEGER NOT NULL, player_name VARCHAR NOT NULL,
                     ply INTEGER NOT NULL, fen_before VARCHAR NOT NULL,
                     played_uci VARCHAR NOT NULL, played_san VARCHAR NOT NULL,
                     best_uci VARCHAR NOT NULL, best_san VARCHAR NOT NULL,
                     best_pv_uci VARCHAR NOT NULL, eval_before_cp INTEGER NOT NULL,
                     eval_after_cp INTEGER NOT NULL, win_chance_loss DOUBLE NOT NULL,
                     severity VARCHAR NOT NULL, phase VARCHAR NOT NULL,
                     clock_remaining_sec DOUBLE, move_time_sec DOUBLE,
                     is_sacrifice BOOLEAN NOT NULL DEFAULT FALSE,
                     tactical_tags VARCHAR NOT NULL DEFAULT '[]',
                     concepts_json VARCHAR, explanation_md VARCHAR
                 );
                 CREATE TABLE srs_cards (
                     moment_id VARCHAR PRIMARY KEY, due_at TIMESTAMP,
                     stability DOUBLE, difficulty DOUBLE,
                     reps INTEGER NOT NULL DEFAULT 0, lapses INTEGER NOT NULL DEFAULT 0,
                     state VARCHAR NOT NULL DEFAULT 'new', last_review TIMESTAMP
                 );",
            )
            .unwrap();
        }

        // Opening via open_or_init must cleanly add srs_review_logs without error.
        let mut store = CoachStore::open_or_init(&db_path).unwrap();
        let game = AnalyzedGameRecord {
            source_db: "cap.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            player_color: "white".into(),
            opponent_name: Some("Bob".into()),
            player_elo: Some(1600),
            opponent_elo: Some(1600),
            result: "loss".into(),
            time_control: Some("300+0".into()),
            time_class: "blitz".into(),
            played_at: Some("2026-12-22 10:00:00".into()),
            ply_count: Some(30),
            opening_eco: Some("C50".into()),
            opening_name: Some("Italian Game".into()),
            acpl: Some(50.0),
            accuracy: Some(75.0),
            blunders: 3,
            mistakes: 0,
            inaccuracies: 0,
            engine_name: Some("Stockfish".into()),
            analysis_depth: Some(14),
        };
        let make_moment = |ply: i32, loss: f64| CriticalMomentRecord {
            id: format!("cap.duckdb:1:{ply}"),
            source_db: "cap.duckdb".into(),
            source_game_id: 1,
            player_name: "Alice".into(),
            ply,
            fen_before: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 40".into(),
            played_uci: "d1d2".into(),
            played_san: "Rd2".into(),
            best_uci: "g1f1".into(),
            best_san: "Kf1".into(),
            best_pv_uci: "g1f1".into(),
            eval_before_cp: 0,
            eval_after_cp: -300,
            win_chance_loss: loss,
            severity: "blunder".into(),
            phase: "endgame".into(),
            clock_remaining_sec: None,
            move_time_sec: None,
            is_sacrifice: false,
            tactical_tags: r#"["endgame_rook"]"#.into(),
            concepts_json: None,
            explanation_md: None,
        };
        store
            .save_game_analysis(
                &game,
                &[
                    make_moment(11, 20.0),
                    make_moment(13, 45.0),
                    make_moment(15, 30.0),
                ],
            )
            .unwrap();

        // Sync capped at 2 picks highest win_chance_loss moments (45.0 and 30.0).
        let cap_sync = store
            .sync_srs_deck(&SrsSyncRequest {
                player_name: "Alice".into(),
                source_db: None,
                severities: vec![],
                min_win_chance_loss: None,
                tag_filter: None,
                phase_filter: None,
                max_new_cards: Some(2),
            })
            .unwrap();
        assert_eq!(cap_sync.added_cards, 2);
        assert_eq!(cap_sync.already_enrolled, 0);
        assert_eq!(cap_sync.total_deck_size, 2);

        let q = store
            .get_srs_queue(&SrsQueueRequest {
                player_name: "Alice".into(),
                source_db: None,
                tag_filter: None,
                phase_filter: None,
                limit: 0,
                include_new: true,
            })
            .unwrap();
        assert_eq!(
            q.cards
                .iter()
                .map(|c| c.moment_id.as_str())
                .collect::<Vec<_>>(),
            vec!["cap.duckdb:1:13", "cap.duckdb:1:15"]
        );

        // Next uncapped sync adds only the 1 remaining moment.
        let rest_sync = store
            .sync_srs_deck(&SrsSyncRequest {
                player_name: "Alice".into(),
                source_db: None,
                severities: vec![],
                min_win_chance_loss: None,
                tag_filter: None,
                phase_filter: None,
                max_new_cards: None,
            })
            .unwrap();
        assert_eq!(rest_sync.added_cards, 1);
        assert_eq!(rest_sync.already_enrolled, 2);
        assert_eq!(rest_sync.total_deck_size, 3);
    }

    #[test]
    fn explorer_cache_ttl_and_repertoire_sheet_crud_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let store = CoachStore::open_or_init(&db_path).unwrap();

        let key = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -|1400,1600|blitz";
        assert!(store.get_explorer_cache(key, 30).unwrap().is_none());

        store
            .save_explorer_cache(key, r#"{"fen":"test","total_games":100,"moves":[]}"#)
            .unwrap();
        assert_eq!(
            store.get_explorer_cache(key, 30).unwrap().as_deref(),
            Some(r#"{"fen":"test","total_games":100,"moves":[]}"#)
        );

        // Expire the entry beyond TTL (45 days old) and confirm cache miss.
        let expired_ts = format_duckdb_utc(Utc::now() - Duration::days(45));
        store
            .conn
            .execute(
                "UPDATE explorer_cache SET fetched_at = CAST(? AS TIMESTAMP) WHERE cache_key = ?",
                params![expired_ts, key],
            )
            .unwrap();
        assert!(store.get_explorer_cache(key, 30).unwrap().is_none());

        // Repertoire sheet save + read + overwrite.
        let sheet_key = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -|white|fr";
        assert!(store.get_repertoire_sheet(sheet_key).unwrap().is_none());

        let sheet = CachedRepertoireSheet {
            sheet_key: sheet_key.to_string(),
            fen: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".to_string(),
            player_color: "white".to_string(),
            opening_eco: Some("B00".to_string()),
            opening_name: Some("King's Pawn".to_string()),
            line_san: "1. e4".to_string(),
            sheet_md: "#### 1. Objectif\nContrôler le centre.".to_string(),
            provider_used: "offline".to_string(),
            model_used: "deterministic".to_string(),
            generated_at: None,
        };
        store.save_repertoire_sheet(&sheet).unwrap();

        let loaded = store
            .get_repertoire_sheet(sheet_key)
            .unwrap()
            .expect("sheet exists");
        assert_eq!(loaded.sheet_md, sheet.sheet_md);
        assert_eq!(loaded.opening_eco.as_deref(), Some("B00"));
        assert!(loaded.generated_at.is_some());
    }

    #[test]
    fn game_review_cache_save_get_and_upsert_roundtrip() {
        use super::super::review::{ClassificationCounts, PhaseGrade, SideReviewSummary};

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let store = CoachStore::open_or_init(&db_path).unwrap();

        let review_key = "0123456789abcdef";
        assert!(store.get_cached_game_review(review_key).unwrap().is_none());

        let make_side = |accuracy: f64, rating: i32| SideReviewSummary {
            accuracy,
            estimated_rating: rating,
            counts: ClassificationCounts {
                book: 2,
                best: 3,
                ..ClassificationCounts::default()
            },
            phase_grades: vec![PhaseGrade {
                phase: "opening".into(),
                accuracy: Some(accuracy),
                grade: Some("A".into()),
                moves_count: 5,
            }],
        };

        let report = GameReviewReport {
            review_key: review_key.to_string(),
            start_fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".into(),
            engine_name: "Stockfish 17".into(),
            analysis_depth: 18,
            language: "fr".into(),
            tone: "classic".into(),
            from_cache: false,
            summary_line: "Partie solide.".into(),
            opening_eco: Some("C50".into()),
            opening_name: Some("Italian Game".into()),
            white: make_side(91.5, 1950),
            black: make_side(84.2, 1720),
            key_move_plies: vec![7],
            plies: Vec::new(),
        };

        store
            .save_cached_game_review(&report, Some(1620), Some(1580))
            .unwrap();

        let loaded = store
            .get_cached_game_review(review_key)
            .unwrap()
            .expect("cached review exists");
        assert!(loaded.from_cache);
        assert_eq!(loaded.review_key, review_key);
        assert_eq!(loaded.engine_name, "Stockfish 17");
        assert_eq!(loaded.analysis_depth, 18);
        assert_eq!(loaded.language, "fr");
        assert_eq!(loaded.tone, "classic");
        assert_eq!(loaded.summary_line, "Partie solide.");
        assert_eq!(loaded.white.estimated_rating, 1950);
        assert_eq!(loaded.black.estimated_rating, 1720);
        assert_eq!(loaded.key_move_plies, vec![7]);

        let (white_elo, black_elo, has_ts): (Option<i32>, Option<i32>, bool) = store
            .conn
            .query_row(
                "SELECT white_elo, black_elo, created_at IS NOT NULL FROM game_reviews WHERE review_key = ?",
                params![review_key],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(white_elo, Some(1620));
        assert_eq!(black_elo, Some(1580));
        assert!(has_ts);

        // Upsert updates in-place without duplicating rows.
        let mut updated_report = report.clone();
        updated_report.analysis_depth = 20;
        updated_report.summary_line = "Mise à jour profondeur 20.".into();
        store
            .save_cached_game_review(&updated_report, Some(1650), Some(1600))
            .unwrap();

        let row_count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM game_reviews WHERE review_key = ?",
                params![review_key],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(row_count, 1);

        let reloaded = store
            .get_cached_game_review(review_key)
            .unwrap()
            .expect("updated cached review exists");
        assert!(reloaded.from_cache);
        assert_eq!(reloaded.analysis_depth, 20);
        assert_eq!(reloaded.summary_line, "Mise à jour profondeur 20.");
    }

    #[test]
    fn opening_personal_record_aggregates_wins_draws_losses_case_insensitively() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let store = CoachStore::open_or_init(&db_path).unwrap();

        let make_game = |id: i32, player: &str, eco: &str, name: &str, result: &str| {
            AnalyzedGameRecord {
                source_db: "openings.duckdb".into(),
                source_game_id: id,
                player_name: player.into(),
                player_color: "white".into(),
                opponent_name: Some("Opponent".into()),
                player_elo: Some(1600),
                opponent_elo: Some(1600),
                result: result.into(),
                time_control: Some("300+0".into()),
                time_class: "blitz".into(),
                played_at: Some("2026-12-20 12:00:00".into()),
                ply_count: Some(40),
                opening_eco: Some(eco.into()),
                opening_name: Some(name.into()),
                acpl: Some(40.0),
                accuracy: Some(80.0),
                blunders: 0,
                mistakes: 1,
                inaccuracies: 1,
                engine_name: Some("Stockfish".into()),
                analysis_depth: Some(16),
            }
        };

        store
            .upsert_analyzed_game(&make_game(1, "Alice", "C50", "Italian Game", "win"))
            .unwrap();
        store
            .upsert_analyzed_game(&make_game(2, "alice", "c50", "Italian Game", "win"))
            .unwrap();
        store
            .upsert_analyzed_game(&make_game(3, "Alice", "C50", "Italian Game", "draw"))
            .unwrap();
        store
            .upsert_analyzed_game(&make_game(4, "Alice", "C50", "Italian Game", "loss"))
            .unwrap();
        store
            .upsert_analyzed_game(&make_game(5, "Alice", "B20", "Sicilian Defense", "win"))
            .unwrap();
        store
            .upsert_analyzed_game(&make_game(6, "Bob", "C50", "Italian Game", "loss"))
            .unwrap();

        let rec_eco = store.get_opening_personal_record("ALICE", "c50").unwrap();
        assert_eq!(
            rec_eco,
            OpeningPersonalRecord {
                games: 4,
                wins: 2,
                draws: 1,
                losses: 1,
            }
        );

        let rec_name = store
            .get_opening_personal_record("Alice", "italian game")
            .unwrap();
        assert_eq!(rec_name, rec_eco);

        let rec_missing = store.get_opening_personal_record("Alice", "E99").unwrap();
        assert_eq!(
            rec_missing,
            OpeningPersonalRecord {
                games: 0,
                wins: 0,
                draws: 0,
                losses: 0,
            }
        );

        let all_records = store.load_player_opening_records("alice").unwrap();
        assert_eq!(all_records.get("C50"), Some(&rec_eco));
        assert_eq!(all_records.get("italian game"), Some(&rec_eco));
        assert_eq!(
            all_records.get("B20"),
            Some(&OpeningPersonalRecord {
                games: 1,
                wins: 1,
                draws: 0,
                losses: 0,
            })
        );
    }

    #[test]
    fn review_guard_prevents_concurrent_runs_and_supports_cancellation() {
        let state = CoachState::default();
        assert!(!state.cancel_review());

        let guard = state.try_start_review().unwrap();
        assert!(state.try_start_review().is_err());
        assert!(!guard.cancel_flag().load(Ordering::SeqCst));

        let notify = guard.cancel_notify();
        assert!(state.cancel_review());
        assert!(guard.cancel_flag().load(Ordering::SeqCst));
        let _ = notify;

        drop(guard);
        assert!(!state.cancel_review());

        let guard2 = state.try_start_review().unwrap();
        assert!(!guard2.cancel_flag().load(Ordering::SeqCst));
    }
}
