pub mod analyzer;
pub mod classifier;
pub mod concepts;
pub mod diagnostics;
pub mod llm;
pub mod metrics;
pub mod reader;
pub mod repertoire;
pub mod review;
pub mod sparring;
pub mod srs;
pub mod store;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::Manager;

use crate::{
    engine::{EngineOption, GoMode},
    error::Error,
    AppState,
};

pub use concepts::{ConceptExtractInput, MoveComparisonConcepts};
pub use diagnostics::{
    CoachDiagnosticFilter, CoachDiagnosticReport, CoachMomentsFilter, CriticalMomentItem,
};
pub use llm::{
    CoachExplainMomentRequest, CoachExplainPositionRequest, CoachExplanationResult,
    CoachLlmConfigInput, CoachLlmConfigView, CoachLlmConnectionStatus,
};
#[allow(unused_imports)]
pub use llm::ConceptArrow;
pub use repertoire::{
    RepertoireAuditReport, RepertoireAuditRequest, RepertoireFileInfo, RepertoireSheetRequest,
    RepertoireSheetResult,
};
#[allow(unused_imports)]
pub use repertoire::{
    ExplorerMoveOption, ExplorerPositionStats, RepertoireAuditSummary, RepertoireGap,
    RepertoirePruningCandidate,
};
pub use review::{
    GameReviewProgress, GameReviewReport, GameReviewRequest, ReviewRetryMoveRequest,
    ReviewRetryMoveResult,
};
#[allow(unused_imports)]
pub use review::{
    BookMoveContext, BubbleToken, ClassificationCounts, GameReviewPly, OpeningPersonalRecord,
    PhaseGrade, ReviewShowAction, SideReviewSummary,
};
pub use sparring::{
    SparringFinishRequest, SparringHistoryResponse, SparringMoveRequest, SparringMoveResponse,
    SparringScenariosRequest, SparringScenariosResponse, SparringSessionSnapshot,
    SparringStartRequest,
};
#[allow(unused_imports)]
pub use sparring::{
    MaiaProfile, SafetyNetConfig, SafetyNetVerdict, SparringHistoryStats, SparringScenario,
    SparringSessionRecord,
};
pub use srs::{
    SimilarPuzzleItem, SimilarPuzzlesRequest, SrsCheckMoveRequest, SrsMoveCheckResult,
    SrsQueueRequest, SrsQueueResponse, SrsReviewRequest, SrsReviewResult, SrsSyncRequest,
    SrsSyncResult,
};
#[allow(unused_imports)]
pub use srs::{SrsDeckStats, SrsIntervalPreview, SrsQueueCard};
pub use store::CoachState;

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachStatus {
    pub db_path: String,
    pub schema_version: String,
    pub analyzed_games_count: u32,
    pub critical_moments_count: u32,
    pub batch_running: bool,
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

    tokio::task::spawn_blocking(move || {
        let mut status = coach_state.with_store(&db_path, |store| store.status())?;
        status.batch_running = coach_state.is_batch_running();
        Ok(status)
    })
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

#[tauri::command]
#[specta::specta]
pub async fn coach_get_diagnostic_report(
    filter: CoachDiagnosticFilter,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachDiagnosticReport, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            diagnostics::build_diagnostic_report(store.conn(), &filter)
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_list_critical_moments(
    filter: CoachMomentsFilter,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<Vec<CriticalMomentItem>, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            diagnostics::list_critical_moments(store.conn(), &filter)
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_reclassify_moments(
    player_name: Option<String>,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<u32, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            store.reclassify_moments(player_name.as_deref())
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_get_moment_concepts(
    moment_id: String,
    force_recompute: bool,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<MoveComparisonConcepts, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            store.get_or_compute_moment_concepts(&moment_id, force_recompute)
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_extract_position_concepts(
    input: ConceptExtractInput,
) -> Result<MoveComparisonConcepts, Error> {
    concepts::extract_move_comparison(&input)
}

#[tauri::command]
#[specta::specta]
pub async fn coach_get_llm_config(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachLlmConfigView, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.get_llm_config())
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_save_llm_config(
    config: CoachLlmConfigInput,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachLlmConfigView, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.save_llm_config(&config))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_test_llm_connection(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachLlmConnectionStatus, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    let runtime_config = tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.get_llm_runtime_config())
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))??;

    Ok(llm::test_connection(&runtime_config).await)
}

/// Orchestrates moment explanation with DuckDB caching without ever holding the
/// `CoachStore` lock (and non-`Send` DuckDB `Connection` guard) across `.await`.
pub async fn run_explain_moment_with_state<T: llm::LlmTransport>(
    coach_state: &CoachState,
    db_path: &Path,
    transport: &T,
    request: &CoachExplainMomentRequest,
) -> Result<CoachExplanationResult, Error> {
    let parsed_mode = llm::CoachExplainMode::parse(&request.mode, request.hint_level)?;
    let is_explain_mode = parsed_mode == llm::CoachExplainMode::Explain;
    let check_cache = is_explain_mode && !request.force_regenerate;

    let state_for_load = coach_state.clone();
    let db_path_for_load = db_path.to_path_buf();
    let moment_id_for_load = request.moment_id.clone();

    let (runtime_config, concepts, extract_input, cached_explanation) =
        tokio::task::spawn_blocking(move || {
            state_for_load.with_store(&db_path_for_load, |store| {
                let runtime_config = store.get_llm_runtime_config()?;
                let concepts = store.get_or_compute_moment_concepts(&moment_id_for_load, false)?;
                let ctx = store
                    .get_moment_for_concepts(&moment_id_for_load)?
                    .ok_or_else(|| {
                        Error::GameNotFound(format!("critical moment {moment_id_for_load}"))
                    })?;
                let extract_input = ctx.to_extract_input();
                let cached = if check_cache {
                    store.get_moment_explanation(&moment_id_for_load)?
                } else {
                    None
                };
                Ok((runtime_config, concepts, extract_input, cached))
            })
        })
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))??;

    if let Some(cached_md) = cached_explanation {
        let (highlight_squares, arrows) =
            llm::extract_visual_metadata(&concepts, &extract_input, llm::CoachExplainMode::Explain);
        return Ok(CoachExplanationResult {
            mode: "explain".to_string(),
            hint_level: None,
            explanation_md: cached_md,
            provider_used: "cache".to_string(),
            model_used: runtime_config.model,
            from_cache: true,
            used_fallback: false,
            repaired: false,
            grounding_warnings: Vec::new(),
            highlight_squares,
            arrows,
        });
    }

    let result = llm::generate_explanation(
        transport,
        &runtime_config,
        &concepts,
        &extract_input,
        &request.mode,
        request.hint_level,
    )
    .await?;

    if is_explain_mode && !result.used_fallback && result.grounding_warnings.is_empty() {
        let state_for_save = coach_state.clone();
        let db_path_for_save = db_path.to_path_buf();
        let moment_id_for_save = request.moment_id.clone();
        let explanation_to_save = result.explanation_md.clone();

        tokio::task::spawn_blocking(move || {
            state_for_save.with_store(&db_path_for_save, |store| {
                store.save_moment_explanation(&moment_id_for_save, &explanation_to_save)
            })
        })
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))??;
    }

    Ok(result)
}

#[tauri::command]
#[specta::specta]
pub async fn coach_explain_moment(
    request: CoachExplainMomentRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachExplanationResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let transport = llm::HttpLlmTransport;
    run_explain_moment_with_state(&state.coach, &db_path, &transport, &request).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_explain_position(
    request: CoachExplainPositionRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<CoachExplanationResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    let runtime_config = tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.get_llm_runtime_config())
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))??;

    let concepts = concepts::extract_move_comparison(&request.concepts_input)?;
    let transport = llm::HttpLlmTransport;
    llm::generate_explanation(
        &transport,
        &runtime_config,
        &concepts,
        &request.concepts_input,
        &request.mode,
        request.hint_level,
    )
    .await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_sync_srs_deck(
    request: SrsSyncRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SrsSyncResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.sync_srs_deck(&request))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_get_srs_queue(
    request: SrsQueueRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SrsQueueResponse, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.get_srs_queue(&request))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_check_srs_move(
    request: SrsCheckMoveRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SrsMoveCheckResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.check_srs_move(&request))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_submit_srs_review(
    request: SrsReviewRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SrsReviewResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.submit_srs_review(&request))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_manage_srs_card(
    moment_id: String,
    action: String,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<bool, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.manage_srs_card(&moment_id, &action))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_find_similar_puzzles(
    request: SimilarPuzzlesRequest,
) -> Result<Vec<SimilarPuzzleItem>, Error> {
    let tolerance = request.rating_tolerance.filter(|&t| t > 0).unwrap_or(200);
    let limit = request.limit.filter(|&l| l > 0).unwrap_or(10);

    tokio::task::spawn_blocking(move || {
        srs::find_similar_puzzles(
            &request.puzzle_db_path,
            &request.tags,
            request.target_rating,
            tolerance,
            limit,
        )
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_list_repertoire_files(
    documents_dir: PathBuf,
) -> Result<Vec<RepertoireFileInfo>, Error> {
    tokio::task::spawn_blocking(move || repertoire::list_repertoire_files(&documents_dir))
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_audit_repertoire(
    request: RepertoireAuditRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<RepertoireAuditReport, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    repertoire::run_audit_repertoire(request, db_path, &state).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_generate_repertoire_sheet(
    request: RepertoireSheetRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<RepertoireSheetResult, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    repertoire::generate_repertoire_sheet_with_transport(
        &state.coach,
        &db_path,
        &llm::HttpLlmTransport,
        &request,
    )
    .await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_list_sparring_scenarios(
    request: SparringScenariosRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SparringScenariosResponse, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.list_sparring_scenarios(&request))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_start_sparring_session(
    request: SparringStartRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SparringSessionSnapshot, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let manager = state.coach.sparring_manager();
    manager.start_session(request, &state.coach, &db_path).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_submit_sparring_move(
    request: SparringMoveRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SparringMoveResponse, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let manager = state.coach.sparring_manager();
    manager.submit_move(request, &state.coach, &db_path).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_takeback_sparring_move(
    session_id: String,
    state: tauri::State<'_, AppState>,
) -> Result<SparringSessionSnapshot, Error> {
    let manager = state.coach.sparring_manager();
    manager.takeback_move(&session_id).await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_finish_sparring_session(
    request: SparringFinishRequest,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SparringSessionSnapshot, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let manager = state.coach.sparring_manager();
    manager
        .finish_session(request, &state.coach, &db_path)
        .await
}

#[tauri::command]
#[specta::specta]
pub async fn coach_list_sparring_sessions(
    player_name: String,
    limit: Option<u32>,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<SparringHistoryResponse, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();
    let max_rows = limit.unwrap_or(20);

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            store.list_sparring_sessions(&player_name, max_rows)
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_run_game_review(
    request: GameReviewRequest,
    on_progress: tauri::ipc::Channel<GameReviewProgress>,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<GameReviewReport, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    let start_fen = request.start_fen.clone();
    let moves_uci = request.moves_uci.clone();
    let go_mode = request.go_mode.clone();
    let tone = review::normalize_review_tone(request.tone.as_deref()).to_string();
    let force_recompute = request.force_recompute;
    let player_name_opt = request
        .player_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    // Resolve language, check DuckDB cache, and pre-fetch personal opening records inside
    // spawn_blocking so CoachStore's mutex is never held across an .await point.
    let db_path_for_load = db_path.clone();
    let state_for_load = coach_state.clone();
    let (language, cached_report, opening_records) = tokio::task::spawn_blocking(move || {
        state_for_load.with_store(&db_path_for_load, |store| {
            let raw_lang = store
                .get_llm_config()
                .map(|cfg| cfg.language)
                .unwrap_or_else(|_| "fr".to_string());
            let language = review::normalize_review_language(&raw_lang).to_string();
            let review_key =
                review::compute_review_key(&start_fen, &moves_uci, &go_mode, &language, &tone);

            if !force_recompute {
                if let Some(cached) = store.get_cached_game_review(&review_key)? {
                    return Ok((language, Some(cached), HashMap::new()));
                }
            }

            let opening_records = match player_name_opt.as_deref() {
                Some(player) => store
                    .load_player_opening_records(player)
                    .unwrap_or_default(),
                None => HashMap::new(),
            };

            Ok((language, None, opening_records))
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))??;

    if let Some(cached) = cached_report {
        return Ok(cached);
    }

    let guard = state.coach.try_start_review()?;
    let cancel_flag = guard.cancel_flag();
    let cancel_notify = guard.cancel_notify();

    let report = review::run_game_review_with_uci(
        &request,
        &language,
        cancel_flag.as_ref(),
        cancel_notify.as_ref(),
        |progress| {
            let _ = on_progress.send(progress);
        },
        |opening_key| {
            let trimmed = opening_key.trim();
            if trimmed.is_empty() {
                return None;
            }
            opening_records
                .get(&trimmed.to_ascii_lowercase())
                .or_else(|| opening_records.get(&trimmed.to_ascii_uppercase()))
                .cloned()
                .filter(|rec| rec.games > 0)
        },
    )
    .await?;

    drop(guard);

    let report_for_save = report.clone();
    let white_elo = request.white_elo;
    let black_elo = request.black_elo;
    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| {
            store.save_cached_game_review(&report_for_save, white_elo, black_elo)
        })
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))??;

    Ok(report)
}

#[tauri::command]
#[specta::specta]
pub async fn coach_cancel_game_review(state: tauri::State<'_, AppState>) -> Result<bool, Error> {
    Ok(state.coach.cancel_review())
}

#[tauri::command]
#[specta::specta]
pub async fn coach_get_cached_game_review(
    review_key: String,
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<Option<GameReviewReport>, Error> {
    let db_path = app.path().app_data_dir()?.join("coach.duckdb");
    let coach_state = state.coach.clone();

    tokio::task::spawn_blocking(move || {
        coach_state.with_store(&db_path, |store| store.get_cached_game_review(&review_key))
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[tauri::command]
#[specta::specta]
pub async fn coach_check_review_retry_move(
    request: ReviewRetryMoveRequest,
) -> Result<ReviewRetryMoveResult, Error> {
    review::check_review_retry_move(&request)
}
