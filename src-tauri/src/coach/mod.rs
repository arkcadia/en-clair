pub mod analyzer;
pub mod metrics;
pub mod reader;
pub mod store;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::Manager;

use crate::{
    engine::{EngineOption, GoMode},
    error::Error,
    AppState,
};

pub use store::CoachState;

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachStatus {
    pub db_path: String,
    pub schema_version: String,
    pub analyzed_games_count: u32,
    pub critical_moments_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachSourceGamePreview {
    pub id: i32,
    pub white: String,
    pub black: String,
    pub white_elo: Option<i32>,
    pub black_elo: Option<i32>,
    pub result: String,
    pub time_control: Option<String>,
    pub utc_timestamp: Option<String>,
    pub player_color: String,
    pub decoded_plies: u32,
    pub has_clocks: bool,
    pub has_evals: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachSourceSummary {
    pub db_path: String,
    pub player_name: String,
    pub total_player_games: u32,
    pub preview_games: Vec<CoachSourceGamePreview>,
}

#[derive(Debug, Clone, Deserialize, Type)]
pub struct CoachBatchRequest {
    pub source_db: PathBuf,
    pub player_name: String,
    pub engine_path: PathBuf,
    pub engine_name: String,
    pub engine_options: Vec<EngineOption>,
    pub go_mode: GoMode,
    pub max_games: Option<u32>,
    pub force_reanalyze: bool,
    #[serde(default)]
    #[specta(optional)]
    pub multipv: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachBatchProgress {
    pub completed_games: u32,
    pub total_games: u32,
    pub skipped_games: u32,
    pub current_game_id: Option<i32>,
    pub current_ply: u32,
    pub total_plies: u32,
    pub moments_found: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachBatchSummary {
    pub analyzed_games: u32,
    pub skipped_games: u32,
    pub failed_games: u32,
    pub moments_recorded: u32,
    pub cancelled: bool,
    pub elapsed_ms: u64,
}

#[tauri::command]
#[specta::specta]
pub async fn coach_get_status(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachStatus, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || coach_state.with_store(&db_path, |store| store.status()))
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_preview_source_games(
    db_path: PathBuf,
    player_name: String,
    limit: u32,
    state: tauri::State<'_, AppState>,
) -> Result<CoachSourceSummary, Error> {
    reader::preview_source_games(db_path, player_name, limit, &state).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_run_batch_analysis(
    request: CoachBatchRequest,
    on_progress: tauri::ipc::Channel<CoachBatchProgress>,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachBatchSummary, Error> {
    let coach_db_path = app.path().app_data_dir()?.join("coach.duckdb");
    analyzer::run_batch_analysis(request, coach_db_path, &state, |progress| {
        let _ = on_progress.send(progress);
    })
    .await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_cancel_batch_analysis(
    state: tauri::State<'_, AppState>,
) -> Result<bool, Error> {
    Ok(state.coach.cancel_batch())
}
