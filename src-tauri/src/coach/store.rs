use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use duckdb::{params, AccessMode, Config, Connection, OptionalExt};

use crate::error::Error;

use super::CoachStatus;

const SCHEMA_SQL: &str = include_str!("schema.sql");
pub const CURRENT_SCHEMA_VERSION: &str = "1";

#[derive(Default, Clone)]
pub struct CoachState {
    inner: Arc<Mutex<Option<CoachStore>>>,
    batch_active: Arc<AtomicBool>,
    batch_cancel: Arc<AtomicBool>,
}

pub struct BatchRunGuard {
    active: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

impl BatchRunGuard {
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
}

impl Drop for BatchRunGuard {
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
        })
    }

    /// Signals cancellation for the currently active batch analysis.
    /// Returns `true` if a batch was active, `false` otherwise.
    pub fn cancel_batch(&self) -> bool {
        if self.batch_active.load(Ordering::SeqCst) {
            self.batch_cancel.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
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

impl CoachStore {
    pub fn open_or_init(db_path: &Path) -> Result<Self, Error> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let config = Config::default().access_mode(AccessMode::ReadWrite)?;
        let conn = Connection::open_with_flags(db_path, config)?;
        conn.execute_batch(SCHEMA_SQL)?;

        Ok(Self {
            db_path: db_path.to_path_buf(),
            conn,
        })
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

    #[allow(dead_code)]
    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), Error> {
        self.conn.execute(
            "INSERT INTO coach_meta (key, value) VALUES (?, ?)
             ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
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
                "srs_cards",
            ]
        );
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
}
