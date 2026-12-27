use std::{
    future::Future,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use log::warn;
use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, Color, EnPassantMode, FromSetup,
    Position, Role,
};
use tokio::sync::Notify;
use vampirc_uci::{
    parse_one,
    uci::{Score, ScoreValue, UciInfoAttribute},
    UciMessage,
};

use crate::{
    chess::BestMoves,
    db::get_duckdb_pool,
    engine::{BaseEngine, EngineOption, EngineReader, GoMode},
    error::Error,
    opening::get_opening_info_from_fens,
    AppState,
};

use super::{
    classifier::{classify_moment, MomentClassificationInput},
    metrics::{
        classify_severity, classify_time_control, compute_game_phases, compute_move_times,
        game_accuracy, game_acpl, move_accuracy, move_cpl, record_severity_counters,
        white_pov_score_for_player_cp, win_chance,
    },
    reader::{list_player_game_ids, read_game_by_id, CoachGameRecord},
    store::{AnalyzedGameRecord, CoachState, CriticalMomentRecord},
    CoachBatchProgress, CoachBatchRequest, CoachBatchSummary,
};

const STANDARD_START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const OPENING_LOOKUP_MAX_PLIES: usize = 36;
const PROGRESS_THROTTLE_INTERVAL: Duration = Duration::from_millis(150);
const DEFAULT_BATCH_HASH_MB: u32 = 64;
const MAX_BATCH_HASH_MB: u32 = 128;
const MAX_QSEARCH_DEPTH: u8 = 4;
const QSEARCH_INF: i32 = 100_000;

/// Result of evaluating a single chess position.
/// All `BestMoves.score` values follow `crate::chess::parse_uci_attrs` convention:
/// scores are expressed from **White's POV**.
#[derive(Debug, Clone, Default)]
pub struct EvaluatedPosition {
    pub best_lines: Vec<BestMoves>,
}

/// Caps interactive engine options (`Hash`, `Threads`) for background batch runs so
/// Stockfish does not starve CPU cores or allocate gigabytes of RAM while the UI is active.
pub fn clamp_batch_engine_options(
    engine_options: &[EngineOption],
    cpu_count: usize,
) -> Vec<EngineOption> {
    let max_threads = (cpu_count / 2).max(1) as u32;
    let default_threads = max_threads.min(4);

    let mut out = Vec::with_capacity(engine_options.len() + 2);
    let mut saw_hash = false;
    let mut saw_threads = false;

    for opt in engine_options {
        if opt.name.eq_ignore_ascii_case("UCI_Chess960")
            || opt.name.eq_ignore_ascii_case("MultiPV")
        {
            continue;
        }
        if opt.name.eq_ignore_ascii_case("Hash") {
            saw_hash = true;
            let clamped = opt
                .value
                .trim()
                .parse::<u32>()
                .unwrap_or(DEFAULT_BATCH_HASH_MB)
                .clamp(16, MAX_BATCH_HASH_MB);
            out.push(EngineOption {
                name: "Hash".to_string(),
                value: clamped.to_string(),
            });
            continue;
        }
        if opt.name.eq_ignore_ascii_case("Threads") {
            saw_threads = true;
            let clamped = opt
                .value
                .trim()
                .parse::<u32>()
                .unwrap_or(default_threads)
                .clamp(1, max_threads);
            out.push(EngineOption {
                name: "Threads".to_string(),
                value: clamped.to_string(),
            });
            continue;
        }
        out.push(opt.clone());
    }

    if !saw_hash {
        out.push(EngineOption {
            name: "Hash".to_string(),
            value: DEFAULT_BATCH_HASH_MB.to_string(),
        });
    }
    if !saw_threads {
        out.push(EngineOption {
            name: "Threads".to_string(),
            value: default_threads.to_string(),
        });
    }

    out
}

/// Engine abstraction decoupled from the UCI subprocess so the analysis pipeline
/// can be unit-tested deterministically without an external Stockfish binary.
pub trait PositionEvaluator: Send {
    fn new_game(
        &mut self,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    fn evaluate(
        &mut self,
        current_fen: &str,
        pos: &Chess,
        ply: usize,
        go_mode: &GoMode,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> impl Future<Output = Result<EvaluatedPosition, Error>> + Send;

    fn shutdown(&mut self) -> impl Future<Output = Result<(), Error>> + Send;
}

/// Lightweight raw UCI line captured during search without replaying moves or formatting SAN.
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
                pv_uci = moves.into_iter().take(12).map(|m| m.to_string()).collect();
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

/// Converts a finalized `RawUciLine` into `BestMoves` using the already-constructed `Chess`
/// position (called only ONCE per evaluated ply after `bestmove`, never per intermediate `info` line).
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

/// Persistent single-process UCI evaluator reused across an entire batch run.
/// Disables unbounded UCI log retention, caps `Hash`/`Threads`, and supports instant
/// preemptive cancellation via `tokio::select!` + `Notify`.
pub struct UciPositionEvaluator {
    base: BaseEngine,
    reader: EngineReader,
    multipv: u16,
    last_chess960: Option<bool>,
}

impl UciPositionEvaluator {
    pub async fn spawn(
        engine_path: PathBuf,
        engine_options: &[EngineOption],
        multipv: u16,
    ) -> Result<Self, Error> {
        let mut base = BaseEngine::spawn(engine_path).await?;
        base.disable_logging();
        base.init_uci().await?;

        let cpu_count = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        let safe_options = clamp_batch_engine_options(engine_options, cpu_count);

        let multipv = multipv.max(1);
        for opt in &safe_options {
            let _ = base.set_option(&opt.name, &opt.value).await;
        }
        base.set_option("MultiPV", multipv).await?;
        base.send("isready").await?;
        base.wait_for("readyok").await?;

        let reader = base.take_reader().ok_or(Error::EngineDisconnected)?;

        Ok(Self {
            base,
            reader,
            multipv,
            last_chess960: None,
        })
    }

    async fn wait_ready(&mut self, cancel: &AtomicBool, cancel_notify: &Notify) -> Result<(), Error> {
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }

        self.base.send("isready").await?;
        loop {
            tokio::select! {
                biased;
                _ = &mut notified => {
                    let _ = self.base.stop().await;
                    return Err(Error::AnalysisCancelled);
                }
                line_res = self.reader.next_line() => {
                    let Some(line) = line_res? else {
                        return Err(Error::EngineDisconnected);
                    };
                    if line.starts_with("readyok") {
                        return Ok(());
                    }
                }
            }
        }
    }
}

impl PositionEvaluator for UciPositionEvaluator {
    async fn new_game(&mut self, cancel: &AtomicBool, cancel_notify: &Notify) -> Result<(), Error> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }
        self.base.send("ucinewgame").await?;
        self.wait_ready(cancel, cancel_notify).await
    }

    async fn evaluate(
        &mut self,
        current_fen: &str,
        pos: &Chess,
        _ply: usize,
        go_mode: &GoMode,
        cancel: &AtomicBool,
        cancel_notify: &Notify,
    ) -> Result<EvaluatedPosition, Error> {
        if pos.is_game_over() {
            return Ok(terminal_evaluation(pos));
        }

        // Register Notify waiter BEFORE checking AtomicBool to prevent any lost wakeup.
        let notified = cancel_notify.notified();
        tokio::pin!(notified);
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::AnalysisCancelled);
        }

        let is_960 = current_fen
            .parse::<Fen>()
            .ok()
            .map(|f| CastlingMode::detect(f.as_setup()).is_chess960())
            .unwrap_or(false);
        if self.last_chess960 != Some(is_960) {
            self.base
                .set_option("UCI_Chess960", if is_960 { "true" } else { "false" })
                .await?;
            self.last_chess960 = Some(is_960);
        }

        let real_multipv = self
            .multipv
            .min(pos.legal_moves().len() as u16)
            .max(1);

        // Send only the current FEN (zero move-history replay overhead per ply).
        self.base.set_position(current_fen, &[]).await?;
        self.base.go(go_mode).await?;

        let mut best_raw: Vec<RawUciLine> = Vec::new();
        let mut pending: Vec<RawUciLine> = Vec::new();
        let mut last_depth = 0u32;

        loop {
            tokio::select! {
                biased;
                _ = &mut notified => {
                    let _ = self.base.stop().await;
                    return Err(Error::AnalysisCancelled);
                }
                line_res = self.reader.next_line() => {
                    let Some(line) = line_res? else {
                        return Err(Error::EngineDisconnected);
                    };
                    match parse_one(&line) {
                        UciMessage::Info(attrs) => {
                            if let Some(raw) = extract_raw_uci_line(attrs) {
                                let cur_multipv = raw.multipv;
                                let cur_depth = raw.depth;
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
                        UciMessage::BestMove { .. } => {
                            if best_raw.is_empty() && !pending.is_empty() {
                                best_raw = pending;
                            }
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        let best_lines = best_raw
            .into_iter()
            .filter_map(|raw| finalize_raw_uci_line(raw, pos))
            .collect();

        Ok(EvaluatedPosition { best_lines })
    }

    async fn shutdown(&mut self) -> Result<(), Error> {
        self.base.terminate().await;
        Ok(())
    }
}

/// Deterministic White-POV evaluation for terminal board positions (checkmate/draw),
/// ensuring mate deliveries and stalemate blunders are always scored accurately.
pub fn terminal_evaluation(pos: &Chess) -> EvaluatedPosition {
    let value = if pos.is_checkmate() {
        if pos.turn() == Color::White {
            ScoreValue::Mate(-1)
        } else {
            ScoreValue::Mate(1)
        }
    } else {
        ScoreValue::Cp(0)
    };

    EvaluatedPosition {
        best_lines: vec![BestMoves {
            score: Score {
                value,
                wdl: None,
                lower_bound: None,
                upper_bound: None,
            },
            ..BestMoves::default()
        }],
    }
}

// ---------------------------------------------------------------------------
// Fast, depth-bounded sacrifice check (computed ONLY on critical moments)
// ---------------------------------------------------------------------------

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

fn material_eval_pov(pos: &Chess) -> i32 {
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
            total += board.by_role(role).intersect(board.by_color(c)).count() as i32
                * piece_cp_value(role);
        }
        total
    };
    score_side(pos.turn()) - score_side(!pos.turn())
}

fn bounded_qsearch(pos: &Chess, mut alpha: i32, beta: i32, depth_left: u8) -> i32 {
    let stand_pat = material_eval_pov(pos);
    if depth_left == 0 || stand_pat >= beta {
        return stand_pat.min(beta);
    }
    if alpha < stand_pat {
        alpha = stand_pat;
    }

    let mut captures: Vec<_> = pos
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

fn is_sacrifice_bounded(prev_pos: &Chess, cur_pos: &Chess) -> bool {
    if cur_pos.is_game_over() {
        return false;
    }
    let prev_eval = bounded_qsearch(prev_pos, -QSEARCH_INF, QSEARCH_INF, MAX_QSEARCH_DEPTH);
    let cur_eval = -bounded_qsearch(cur_pos, -QSEARCH_INF, QSEARCH_INF, MAX_QSEARCH_DEPTH);
    prev_eval > cur_eval + 100
}

fn player_result(game_result: &str, player_color: Color) -> &'static str {
    match game_result {
        "1-0" => {
            if player_color == Color::White {
                "win"
            } else {
                "loss"
            }
        }
        "0-1" => {
            if player_color == Color::Black {
                "win"
            } else {
                "loss"
            }
        }
        "1/2-1/2" => "draw",
        _ => "unknown",
    }
}

fn parse_start_position(initial_fen: Option<&str>) -> Result<(String, Chess), Error> {
    match initial_fen.map(str::trim).filter(|f| !f.is_empty()) {
        Some(fen_str) => {
            let parsed: Fen = fen_str.parse()?;
            let setup = parsed.as_setup().clone();
            let castling_mode = CastlingMode::detect(&setup);
            let pos = Chess::from_setup(setup, castling_mode)
                .or_else(shakmaty::PositionError::ignore_too_much_material)?;
            Ok((fen_str.to_string(), pos))
        }
        None => Ok((STANDARD_START_FEN.to_string(), Chess::new())),
    }
}

/// Analyzes a single game using any `PositionEvaluator` implementation.
/// Evaluates positions in **reversed** order to maximize engine transposition-table hits,
/// supports instant preemptive cancellation via `cancel` + `cancel_notify`, and builds
/// both the summary `AnalyzedGameRecord` and the detected `CriticalMomentRecord` list.
#[allow(clippy::too_many_arguments)]
pub async fn analyze_game_with_evaluator<E: PositionEvaluator, F>(
    game: &CoachGameRecord,
    source_db_key: &str,
    player_name: &str,
    engine_name: &str,
    go_mode: &GoMode,
    evaluator: &mut E,
    cancel: &AtomicBool,
    cancel_notify: &Notify,
    mut on_ply_progress: F,
) -> Result<(AnalyzedGameRecord, Vec<CriticalMomentRecord>), Error>
where
    F: FnMut(u32, u32),
{
    let player_color = if game.white.eq_ignore_ascii_case(player_name) {
        Color::White
    } else {
        Color::Black
    };
    let (player_color_str, opponent_name, player_elo, opponent_elo) = match player_color {
        Color::White => (
            "white".to_string(),
            Some(game.black.clone()).filter(|s| !s.is_empty()),
            game.white_elo,
            game.black_elo,
        ),
        Color::Black => (
            "black".to_string(),
            Some(game.white.clone()).filter(|s| !s.is_empty()),
            game.black_elo,
            game.white_elo,
        ),
    };

    let (_initial_fen, mut chess) = parse_start_position(game.initial_fen.as_deref())?;
    let mut positions: Vec<Chess> = Vec::with_capacity(game.moves.len() + 1);
    let mut fens: Vec<String> = Vec::with_capacity(game.moves.len() + 1);

    positions.push(chess.clone());
    fens.push(Fen::from_position(&chess, EnPassantMode::Legal).to_string());

    for mv in &game.moves {
        let uci = UciMove::from_ascii(mv.uci.as_bytes())?;
        let chess_move = uci.to_move(&chess)?;
        chess.play_unchecked(chess_move);
        positions.push(chess.clone());
        fens.push(Fen::from_position(&chess, EnPassantMode::Legal).to_string());
    }

    let phases = compute_game_phases(&positions);
    let move_times = compute_move_times(&game.moves, game.time_control.as_deref());
    let time_class = classify_time_control(game.time_control.as_deref());

    // Limit opening table scan to the first 36 plies (standard opening horizon).
    let opening_slice = &fens[..fens.len().min(OPENING_LOOKUP_MAX_PLIES)];
    let (opening_eco, opening_name) = match get_opening_info_from_fens(opening_slice) {
        Some((eco, name)) => (eco, Some(name)),
        None => (None, None),
    };

    let total_positions = positions.len();
    let mut evaluations: Vec<Option<EvaluatedPosition>> = vec![None; total_positions];
    let mut max_depth: Option<i32> = None;

    if !game.moves.is_empty() {
        let mut evaluated_count = 0u32;
        // Reversed traversal preserves transposition table warmth across plies.
        for idx in (0..total_positions).rev() {
            if cancel.load(Ordering::SeqCst) {
                return Err(Error::AnalysisCancelled);
            }

            let eval = if positions[idx].is_game_over() {
                terminal_evaluation(&positions[idx])
            } else {
                evaluator
                    .evaluate(
                        &fens[idx],
                        &positions[idx],
                        idx,
                        go_mode,
                        cancel,
                        cancel_notify,
                    )
                    .await?
            };

            if let Some(first) = eval.best_lines.first() {
                if first.depth > 0 {
                    let d = first.depth as i32;
                    max_depth = Some(max_depth.map_or(d, |prev| prev.max(d)));
                }
            }

            evaluations[idx] = Some(eval);
            evaluated_count += 1;
            on_ply_progress(evaluated_count, total_positions as u32);
        }
    }

    let mut cpls: Vec<i32> = Vec::new();
    let mut accuracies: Vec<f64> = Vec::new();
    let mut blunders = 0i32;
    let mut mistakes = 0i32;
    let mut inaccuracies = 0i32;
    let mut moments: Vec<CriticalMomentRecord> = Vec::new();

    for (move_idx, mv) in game.moves.iter().enumerate() {
        // Only grade moves played by the tracked player.
        if positions[move_idx].turn() != player_color {
            continue;
        }

        let Some(before_eval) = evaluations[move_idx].as_ref() else {
            continue;
        };
        let Some(after_eval) = evaluations[move_idx + 1].as_ref() else {
            continue;
        };
        let Some(before_best) = before_eval.best_lines.first() else {
            continue;
        };
        let Some(after_best) = after_eval.best_lines.first() else {
            continue;
        };

        let eval_before_cp = white_pov_score_for_player_cp(&before_best.score.value, player_color);
        let eval_after_cp = white_pov_score_for_player_cp(&after_best.score.value, player_color);

        let wc_before = win_chance(eval_before_cp);
        let wc_after = win_chance(eval_after_cp);
        let win_chance_loss = (wc_before - wc_after).max(0.0);

        cpls.push(move_cpl(eval_before_cp, eval_after_cp));
        accuracies.push(move_accuracy(wc_before - wc_after));

        if let Some(severity) = classify_severity(eval_before_cp, eval_after_cp) {
            record_severity_counters(
                severity,
                win_chance_loss,
                &mut blunders,
                &mut mistakes,
                &mut inaccuracies,
            );

            let best_uci = before_best.uci_moves.first().cloned().unwrap_or_default();
            let best_san = before_best.san_moves.first().cloned().unwrap_or_default();
            let best_pv_uci = before_best
                .uci_moves
                .iter()
                .take(10)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ");

            // Compute sacrifice flag lazily ONLY for critical moments with bounded qsearch.
            let is_sacrifice = is_sacrifice_bounded(&positions[move_idx], &positions[move_idx + 1]);

            let tags = classify_moment(&MomentClassificationInput {
                fen_before: mv.fen_before.clone(),
                played_uci: mv.uci.clone(),
                best_uci: best_uci.clone(),
                best_pv_uci: best_pv_uci.clone(),
                eval_before_cp,
                eval_after_cp,
                win_chance_loss,
                severity: severity.to_string(),
                phase: phases[move_idx].to_string(),
                time_class: time_class.to_string(),
                clock_remaining_sec: mv.clock_sec,
                move_time_sec: move_times[move_idx],
                is_sacrifice,
            });
            let tactical_tags = serde_json::to_string(&tags).unwrap_or_else(|_| "[]".to_string());

            moments.push(CriticalMomentRecord {
                id: format!("{}:{}:{}", source_db_key, game.id, mv.ply),
                source_db: source_db_key.to_string(),
                source_game_id: game.id,
                player_name: player_name.to_string(),
                ply: mv.ply as i32,
                fen_before: mv.fen_before.clone(),
                played_uci: mv.uci.clone(),
                played_san: mv.san.clone(),
                best_uci,
                best_san,
                best_pv_uci,
                eval_before_cp,
                eval_after_cp,
                win_chance_loss,
                severity: severity.to_string(),
                phase: phases[move_idx].to_string(),
                clock_remaining_sec: mv.clock_sec,
                move_time_sec: move_times[move_idx],
                is_sacrifice,
                tactical_tags,
                concepts_json: None,
                explanation_md: None,
            });
        }
    }

    let played_at = game
        .utc_timestamp
        .as_deref()
        .map(|ts| ts.replace('T', " ").trim_end_matches('Z').to_string());

    let analyzed_game = AnalyzedGameRecord {
        source_db: source_db_key.to_string(),
        source_game_id: game.id,
        player_name: player_name.to_string(),
        player_color: player_color_str,
        opponent_name,
        player_elo,
        opponent_elo,
        result: player_result(&game.result, player_color).to_string(),
        time_control: game.time_control.clone(),
        time_class: time_class.to_string(),
        played_at,
        ply_count: game.ply_count.or(Some(game.moves.len() as i32)),
        opening_eco,
        opening_name,
        acpl: game_acpl(&cpls),
        accuracy: game_accuracy(&accuracies),
        blunders,
        mistakes,
        inaccuracies,
        engine_name: Some(engine_name.to_string()),
        analysis_depth: max_depth,
    };

    Ok((analyzed_game, moments))
}

/// Core incremental batch orchestrator, parameterized over `PositionEvaluator` and async game loader
/// so it can be exercised end-to-end in unit tests as well as production Tauri commands without
/// blocking Tokio async workers on DuckDB I/O.
#[allow(clippy::too_many_arguments)]
pub async fn run_batch_with_evaluator<E, L, LFut, P>(
    source_db_key: &str,
    player_name: &str,
    engine_name: &str,
    go_mode: &GoMode,
    max_games: Option<u32>,
    force_reanalyze: bool,
    all_game_ids: Vec<i32>,
    mut load_game: L,
    coach_state: &CoachState,
    coach_db_path: &Path,
    evaluator: &mut E,
    cancel: &AtomicBool,
    cancel_notify: &Notify,
    mut on_progress: P,
) -> Result<CoachBatchSummary, Error>
where
    E: PositionEvaluator,
    L: FnMut(i32) -> LFut,
    LFut: Future<Output = Result<Option<CoachGameRecord>, Error>>,
    P: FnMut(CoachBatchProgress),
{
    let start = Instant::now();

    let already_analyzed = if force_reanalyze {
        Default::default()
    } else {
        let state_clone = coach_state.clone();
        let db_path_buf = coach_db_path.to_path_buf();
        let src_key = source_db_key.to_string();
        let player = player_name.to_string();
        tokio::task::spawn_blocking(move || {
            state_clone.with_store(&db_path_buf, |store| {
                store.analyzed_game_ids(&src_key, &player)
            })
        })
        .await
        .map_err(|err| std::io::Error::other(err.to_string()))??
    };

    let mut skipped_games = 0u32;
    let mut pending_ids: Vec<i32> = Vec::new();
    for id in all_game_ids {
        if !force_reanalyze && already_analyzed.contains(&id) {
            skipped_games += 1;
        } else {
            pending_ids.push(id);
        }
    }

    if let Some(limit) = max_games {
        pending_ids.truncate(limit as usize);
    }

    let total_games = pending_ids.len() as u32;
    let mut analyzed_games = 0u32;
    let mut failed_games = 0u32;
    let mut moments_recorded = 0u32;
    let mut cancelled = false;
    let mut last_progress_emit = Instant::now() - PROGRESS_THROTTLE_INTERVAL;

    on_progress(CoachBatchProgress {
        completed_games: 0,
        total_games,
        skipped_games,
        current_game_id: None,
        current_ply: 0,
        total_plies: 0,
        moments_found: 0,
    });

    for game_id in pending_ids {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }

        let game = match load_game(game_id).await {
            Ok(Some(game)) => game,
            Ok(None) => {
                failed_games += 1;
                continue;
            }
            Err(err) => {
                warn!("Coach batch failed to load game {game_id}: {err}");
                failed_games += 1;
                continue;
            }
        };

        if let Err(err) = evaluator.new_game(cancel, cancel_notify).await {
            if matches!(err, Error::AnalysisCancelled) {
                cancelled = true;
                break;
            }
            warn!("Coach batch failed to reset engine before game {game_id}: {err}");
            failed_games += 1;
            if matches!(err, Error::EngineDisconnected) {
                break;
            }
            continue;
        }

        let completed_so_far = analyzed_games;
        let moments_so_far = moments_recorded;
        let analysis_res = analyze_game_with_evaluator(
            &game,
            source_db_key,
            player_name,
            engine_name,
            go_mode,
            evaluator,
            cancel,
            cancel_notify,
            |current_ply, total_plies| {
                let now = Instant::now();
                if current_ply == 1
                    || current_ply == total_plies
                    || now.duration_since(last_progress_emit) >= PROGRESS_THROTTLE_INTERVAL
                {
                    last_progress_emit = now;
                    on_progress(CoachBatchProgress {
                        completed_games: completed_so_far,
                        total_games,
                        skipped_games,
                        current_game_id: Some(game_id),
                        current_ply,
                        total_plies,
                        moments_found: moments_so_far,
                    });
                }
            },
        )
        .await;

        match analysis_res {
            Ok((game_record, moments)) => {
                let found = moments.len() as u32;
                let state_clone = coach_state.clone();
                let db_path_buf = coach_db_path.to_path_buf();
                let save_res = tokio::task::spawn_blocking(move || {
                    state_clone.with_store(&db_path_buf, |store| {
                        store.save_game_analysis(&game_record, &moments)
                    })
                })
                .await
                .map_err(|err| Error::Io(Box::new(std::io::Error::other(err.to_string()))));

                match save_res {
                    Ok(Ok(())) => {
                        analyzed_games += 1;
                        moments_recorded += found;
                        last_progress_emit = Instant::now();
                        on_progress(CoachBatchProgress {
                            completed_games: analyzed_games,
                            total_games,
                            skipped_games,
                            current_game_id: Some(game_id),
                            current_ply: game.moves.len() as u32,
                            total_plies: game.moves.len() as u32,
                            moments_found: moments_recorded,
                        });
                    }
                    Ok(Err(err)) | Err(err) => {
                        let _ = evaluator.shutdown().await;
                        return Err(err);
                    }
                }
            }
            Err(Error::AnalysisCancelled) => {
                cancelled = true;
                break;
            }
            Err(err) => {
                warn!("Coach batch failed analyzing game {game_id}: {err}");
                failed_games += 1;
                if matches!(err, Error::EngineDisconnected) {
                    break;
                }
            }
        }
    }

    // Always terminate & reap the engine subprocess immediately on completion or cancellation.
    let _ = evaluator.shutdown().await;

    // Flush DuckDB WAL & compact memory buffers if any game was written.
    if analyzed_games > 0 {
        let state_clone = coach_state.clone();
        let db_path_buf = coach_db_path.to_path_buf();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = state_clone.with_store(&db_path_buf, |store| store.checkpoint());
        })
        .await;
    }

    Ok(CoachBatchSummary {
        analyzed_games,
        skipped_games,
        failed_games,
        moments_recorded,
        cancelled,
        elapsed_ms: start.elapsed().as_millis() as u64,
    })
}

/// Production entry point invoked by the `coach_run_batch_analysis` Tauri command.
pub async fn run_batch_analysis(
    request: CoachBatchRequest,
    coach_db_path: PathBuf,
    state: &AppState,
    mut on_progress: impl FnMut(CoachBatchProgress),
) -> Result<CoachBatchSummary, Error> {
    let guard = state.coach.try_start_batch()?;
    let cancel = guard.cancel_flag();
    let cancel_notify = guard.cancel_notify();

    let source_db_key = request.source_db.to_string_lossy().into_owned();
    let db_pool = get_duckdb_pool(state, &request.source_db)?;

    let player_name_for_ids = request.player_name.clone();
    let pool_for_ids = db_pool.clone();
    let all_game_ids = tokio::task::spawn_blocking(move || {
        let conn = pool_for_ids.get()?;
        list_player_game_ids(&conn, &player_name_for_ids)
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))??;

    let multipv = request.multipv.unwrap_or(1).max(1);
    let mut evaluator =
        UciPositionEvaluator::spawn(request.engine_path.clone(), &request.engine_options, multipv)
            .await?;

    let load_game = move |game_id: i32| {
        let pool = db_pool.clone();
        async move {
            tokio::task::spawn_blocking(move || {
                let conn = pool.get()?;
                read_game_by_id(&conn, game_id)
            })
            .await
            .map_err(|err| Error::Io(Box::new(std::io::Error::other(err.to_string()))))?
        }
    };

    run_batch_with_evaluator(
        &source_db_key,
        &request.player_name,
        &request.engine_name,
        &request.go_mode,
        request.max_games,
        request.force_reanalyze,
        all_game_ids,
        load_game,
        &state.coach,
        &coach_db_path,
        &mut evaluator,
        &cancel,
        &cancel_notify,
        &mut on_progress,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::annotations::{Annotation, Annotations};
    use aix_chess_compression::{CompressionLevel, Encode, Encoder};
    use duckdb::{params, Connection};
    use shakmaty::san::San;
    use std::collections::HashMap;
    use std::sync::Arc;

    const INIT_EN_CROISSANT_DB_SQL: &str = include_str!("../db/init-database.sql");

    struct MockEvaluator {
        /// Map from ply count -> (white_pov_cp, best_uci, best_san, depth)
        by_ply: HashMap<usize, (i32, Vec<String>, Vec<String>, u32)>,
        evaluated_plies: Vec<usize>,
        new_game_calls: usize,
        shutdown_calls: usize,
        cancel_after_evals: Option<(usize, Arc<AtomicBool>, Arc<Notify>)>,
    }

    impl MockEvaluator {
        fn new(by_ply: HashMap<usize, (i32, Vec<String>, Vec<String>, u32)>) -> Self {
            Self {
                by_ply,
                evaluated_plies: Vec::new(),
                new_game_calls: 0,
                shutdown_calls: 0,
                cancel_after_evals: None,
            }
        }
    }

    impl PositionEvaluator for MockEvaluator {
        async fn new_game(
            &mut self,
            _cancel: &AtomicBool,
            _cancel_notify: &Notify,
        ) -> Result<(), Error> {
            self.new_game_calls += 1;
            Ok(())
        }

        async fn evaluate(
            &mut self,
            _current_fen: &str,
            _pos: &Chess,
            ply: usize,
            _go_mode: &GoMode,
            _cancel: &AtomicBool,
            _cancel_notify: &Notify,
        ) -> Result<EvaluatedPosition, Error> {
            self.evaluated_plies.push(ply);

            if let Some((threshold, flag, notify)) = &self.cancel_after_evals {
                if self.evaluated_plies.len() >= *threshold {
                    flag.store(true, Ordering::SeqCst);
                    notify.notify_waiters();
                }
            }

            let (cp, pv_uci, pv_san, depth) = self
                .by_ply
                .get(&ply)
                .cloned()
                .unwrap_or((0, vec!["e2e4".into()], vec!["e4".into()], 16));

            Ok(EvaluatedPosition {
                best_lines: vec![BestMoves {
                    nodes: 50_000,
                    depth,
                    score: Score {
                        value: ScoreValue::Cp(cp),
                        wdl: None,
                        lower_bound: None,
                        upper_bound: None,
                    },
                    uci_moves: pv_uci,
                    san_moves: pv_san,
                    multipv: 1,
                    nps: 1_000_000,
                }],
            })
        }

        async fn shutdown(&mut self) -> Result<(), Error> {
            self.shutdown_calls += 1;
            Ok(())
        }
    }

    /// Evaluator that stalls forever on `evaluate` until `cancel_notify` fires, verifying
    /// preemptive mid-position cancellation completes immediately without waiting for `bestmove`.
    struct StallingEvaluator {
        shutdown_calls: usize,
    }

    impl PositionEvaluator for StallingEvaluator {
        async fn new_game(
            &mut self,
            _cancel: &AtomicBool,
            _cancel_notify: &Notify,
        ) -> Result<(), Error> {
            Ok(())
        }

        async fn evaluate(
            &mut self,
            _current_fen: &str,
            _pos: &Chess,
            _ply: usize,
            _go_mode: &GoMode,
            cancel: &AtomicBool,
            cancel_notify: &Notify,
        ) -> Result<EvaluatedPosition, Error> {
            let notified = cancel_notify.notified();
            tokio::pin!(notified);
            if cancel.load(Ordering::SeqCst) {
                return Err(Error::AnalysisCancelled);
            }
            tokio::select! {
                biased;
                _ = &mut notified => Err(Error::AnalysisCancelled),
                _ = tokio::time::sleep(Duration::from_secs(30)) => Ok(EvaluatedPosition::default()),
            }
        }

        async fn shutdown(&mut self) -> Result<(), Error> {
            self.shutdown_calls += 1;
            Ok(())
        }
    }

    fn encode_annotated_game(sans: &[&str], clocks: &[&str]) -> (Vec<u8>, Option<Vec<u8>>) {
        let mut encoder = Encoder::new_with_initial_fen(CompressionLevel::Low, None).unwrap();
        let mut annotations = Annotations::default();
        let mut pos = Chess::new();

        for (i, san_str) in sans.iter().enumerate() {
            let mv = san_str.parse::<San>().unwrap().to_move(&pos).unwrap();
            encoder.encode_move(mv).unwrap();
            pos.play_unchecked(mv);
            if let Some(clk) = clocks.get(i) {
                annotations.push(i + 1, Annotation::Comment(format!("[{clk}]")));
            }
        }

        (encoder.finish().into_bytes(), annotations.encode())
    }

    #[test]
    fn clamp_batch_engine_options_bounds_hash_and_threads_safely() {
        let opts = vec![
            EngineOption {
                name: "Hash".to_string(),
                value: "4096".to_string(),
            },
            EngineOption {
                name: "Threads".to_string(),
                value: "16".to_string(),
            },
            EngineOption {
                name: "MultiPV".to_string(),
                value: "4".to_string(),
            },
            EngineOption {
                name: "SyzygyPath".to_string(),
                value: "/tb".to_string(),
            },
        ];

        let clamped = clamp_batch_engine_options(&opts, 8);
        assert!(clamped.iter().any(|o| o.name == "Hash" && o.value == "128"));
        assert!(clamped.iter().any(|o| o.name == "Threads" && o.value == "4"));
        assert!(clamped.iter().any(|o| o.name == "SyzygyPath" && o.value == "/tb"));
        assert!(!clamped.iter().any(|o| o.name == "MultiPV"));

        let defaults = clamp_batch_engine_options(&[], 12);
        assert!(defaults.iter().any(|o| o.name == "Hash" && o.value == "64"));
        assert!(defaults.iter().any(|o| o.name == "Threads" && o.value == "4"));
    }

    #[test]
    fn finalize_raw_uci_line_inverts_score_for_black_and_formats_san() {
        let fen: Fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
            .parse()
            .unwrap();
        let pos = Chess::from_setup(fen.into_setup(), CastlingMode::Standard).unwrap();

        let raw = RawUciLine {
            multipv: 1,
            depth: 14,
            nodes: 12_345,
            nps: 500_000,
            score: Score {
                value: ScoreValue::Cp(45), // +45 for side-to-move (Black) => -45 White POV
                wdl: None,
                lower_bound: None,
                upper_bound: None,
            },
            pv_uci: vec!["c7c5".into(), "g1f3".into()],
        };

        let bm = finalize_raw_uci_line(raw, &pos).unwrap();
        assert_eq!(bm.san_moves, vec!["c5", "Nf3"]);
        assert_eq!(bm.uci_moves, vec!["c7c5", "g1f3"]);
        assert_eq!(bm.score.value, ScoreValue::Cp(-45));
    }

    #[tokio::test]
    async fn preemptive_cancel_interrupts_in_flight_evaluation_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let coach_db = dir.path().join("coach.duckdb");
        let source_conn = Connection::open_in_memory().unwrap();
        source_conn.execute_batch(INIT_EN_CROISSANT_DB_SQL).unwrap();

        let (mv, ann) = encode_annotated_game(&["e4", "e5"], &[]);
        source_conn
            .execute(
                "INSERT INTO games (event, white, black, result, ply_count, utc_timestamp, movedata, annotations)
                 VALUES ('Game 1', 'Valentin', 'Opp', '1-0', 2, TIMESTAMP '2026-12-20 10:00:00', ?, ?)",
                params![mv, ann],
            )
            .unwrap();

        let coach_state = CoachState::default();
        let guard = coach_state.try_start_batch().unwrap();
        let cancel = guard.cancel_flag();
        let cancel_notify = guard.cancel_notify();

        let state_for_cancel = coach_state.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(state_for_cancel.is_batch_running());
            assert!(state_for_cancel.cancel_batch());
        });

        let mut evaluator = StallingEvaluator { shutdown_calls: 0 };
        let all_ids = list_player_game_ids(&source_conn, "Valentin").unwrap();
        let game = read_game_by_id(&source_conn, all_ids[0]).unwrap();

        let t0 = Instant::now();
        let summary = run_batch_with_evaluator(
            "preempt.duckdb",
            "Valentin",
            "MockSlow",
            &GoMode::Depth(20),
            None,
            false,
            all_ids,
            move |_id| {
                let g = game.clone();
                async move { Ok(g) }
            },
            &coach_state,
            &coach_db,
            &mut evaluator,
            &cancel,
            &cancel_notify,
            |_| {},
        )
        .await
        .unwrap();

        assert!(summary.cancelled);
        assert_eq!(evaluator.shutdown_calls, 1);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "Preemptive cancel took too long: {:?}",
            t0.elapsed()
        );
        drop(guard);
        assert!(!coach_state.is_batch_running());
    }

    #[tokio::test]
    async fn end_to_end_batch_persists_moments_skips_incrementally_and_replaces_on_force() {
        let dir = tempfile::tempdir().unwrap();
        let coach_db = dir.path().join("coach.duckdb");

        // Build a real in-memory en-croissant DuckDB with 1 game played by Valentin (White)
        let source_conn = Connection::open_in_memory().unwrap();
        source_conn.execute_batch(INIT_EN_CROISSANT_DB_SQL).unwrap();

        let sans = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"];
        let clocks = [
            "%clk 0:03:00",
            "%clk 0:03:00",
            "%clk 0:02:55",
            "%clk 0:02:56",
            "%clk 0:02:45",
            "%clk 0:02:50",
        ];
        let (movedata, ann) = encode_annotated_game(&sans, &clocks);

        source_conn
            .execute(
                "INSERT INTO games (
                    event, site, round, fen, white, black, white_rating, black_rating,
                    result, time_control, ply_count, utc_timestamp, movedata, annotations
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TIMESTAMP '2026-12-20 19:00:00', ?, ?)",
                params![
                    "Rated Blitz",
                    "https://lichess.org/game1",
                    "-",
                    Option::<String>::None,
                    "Valentin",
                    "Opponent1",
                    1700i16,
                    1710i16,
                    "0-1",
                    "180+2",
                    6u16,
                    movedata,
                    ann,
                ],
            )
            .unwrap();

        let source_key = "valentin_lichess.duckdb";
        let coach_state = CoachState::default();
        let cancel = AtomicBool::new(false);
        let cancel_notify = Notify::new();
        let go_mode = GoMode::Depth(16);

        let mut mock_scores = HashMap::new();
        mock_scores.insert(0, (20, vec!["e2e4".into()], vec!["e4".into()], 16));
        mock_scores.insert(1, (20, vec!["e7e5".into()], vec!["e5".into()], 16));
        mock_scores.insert(2, (20, vec!["g1f3".into()], vec!["Nf3".into()], 16));
        mock_scores.insert(3, (-90, vec!["b8c6".into()], vec!["Nc6".into()], 16));
        mock_scores.insert(
            4,
            (
                100,
                vec!["f1b5".into(), "a7a6".into(), "b5a4".into()],
                vec!["Bb5".into(), "a6".into(), "Ba4".into()],
                18,
            ),
        );
        mock_scores.insert(5, (-300, vec!["g8f6".into()], vec!["Nf6".into()], 16));
        mock_scores.insert(6, (-300, vec!["d2d3".into()], vec!["d3".into()], 16));

        let mut evaluator = MockEvaluator::new(mock_scores.clone());
        let all_ids = list_player_game_ids(&source_conn, "Valentin").unwrap();
        let cached_games: HashMap<i32, CoachGameRecord> = all_ids
            .iter()
            .filter_map(|&id| read_game_by_id(&source_conn, id).ok().flatten().map(|g| (id, g)))
            .collect();
        let mut progress_events = Vec::new();

        // --- Pass 1: fresh incremental analysis ---
        let summary1 = run_batch_with_evaluator(
            source_key,
            "Valentin",
            "MockFish",
            &go_mode,
            None,
            false,
            all_ids.clone(),
            |id| {
                let g = cached_games.get(&id).cloned();
                async move { Ok(g) }
            },
            &coach_state,
            &coach_db,
            &mut evaluator,
            &cancel,
            &cancel_notify,
            |p| progress_events.push(p),
        )
        .await
        .unwrap();

        assert_eq!(summary1.analyzed_games, 1);
        assert_eq!(summary1.skipped_games, 0);
        assert_eq!(summary1.failed_games, 0);
        assert_eq!(summary1.moments_recorded, 2);
        assert!(!summary1.cancelled);
        assert_eq!(evaluator.new_game_calls, 1);
        assert_eq!(evaluator.shutdown_calls, 1);
        assert_eq!(evaluator.evaluated_plies, vec![6, 5, 4, 3, 2, 1, 0]);
        assert!(!progress_events.is_empty());

        let check_conn = Connection::open(&coach_db).unwrap();
        let (time_class, blunders, mistakes, depth, opening_eco, opening_name): (
            String,
            i32,
            i32,
            i32,
            Option<String>,
            Option<String>,
        ) = check_conn
            .query_row(
                "SELECT time_class, blunders, mistakes, analysis_depth, opening_eco, opening_name
                 FROM analyzed_games WHERE source_game_id = 0",
                [],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(time_class, "blitz");
        assert_eq!(blunders, 1);
        assert_eq!(mistakes, 1);
        assert_eq!(depth, 18);
        assert_eq!(opening_eco.as_deref(), Some("C55"));
        assert!(opening_name
            .as_deref()
            .unwrap_or_default()
            .contains("Italian"));

        let (moment_id, best_uci, best_pv, eval_b, eval_a, severity, move_time, tags): (
            String,
            String,
            String,
            i32,
            i32,
            String,
            Option<f64>,
            String,
        ) = check_conn
            .query_row(
                "SELECT id, best_uci, best_pv_uci, eval_before_cp, eval_after_cp, severity, move_time_sec, tactical_tags
                 FROM critical_moments WHERE ply = 5",
                [],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                        row.get(6)?,
                        row.get(7)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(moment_id, "valentin_lichess.duckdb:0:5");
        assert_eq!(best_uci, "f1b5");
        assert_eq!(best_pv, "f1b5 a7a6 b5a4");
        assert_eq!(eval_b, 100);
        assert_eq!(eval_a, -300);
        assert_eq!(severity, "blunder");
        assert!((move_time.unwrap() - 12.0).abs() < 1e-6);
        assert_eq!(tags, "[]");
        drop(check_conn);

        // --- Pass 2: incremental run skips already analyzed game ---
        let mut evaluator2 = MockEvaluator::new(mock_scores.clone());
        let summary2 = run_batch_with_evaluator(
            source_key,
            "Valentin",
            "MockFish",
            &go_mode,
            None,
            false,
            all_ids.clone(),
            |id| {
                let g = cached_games.get(&id).cloned();
                async move { Ok(g) }
            },
            &coach_state,
            &coach_db,
            &mut evaluator2,
            &cancel,
            &cancel_notify,
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(summary2.analyzed_games, 0);
        assert_eq!(summary2.skipped_games, 1);
        assert_eq!(summary2.moments_recorded, 0);
        assert!(evaluator2.evaluated_plies.is_empty());
        assert_eq!(evaluator2.shutdown_calls, 1);

        // --- Pass 3: force_reanalyze atomically replaces old game & moments ---
        let mut revised_scores = mock_scores;
        revised_scores.insert(3, (15, vec!["b8c6".into()], vec!["Nc6".into()], 22));
        revised_scores.insert(4, (100, vec!["f1b5".into()], vec!["Bb5".into()], 22));
        let mut evaluator3 = MockEvaluator::new(revised_scores);
        let summary3 = run_batch_with_evaluator(
            source_key,
            "Valentin",
            "MockFish",
            &go_mode,
            None,
            true,
            all_ids,
            |id| {
                let g = cached_games.get(&id).cloned();
                async move { Ok(g) }
            },
            &coach_state,
            &coach_db,
            &mut evaluator3,
            &cancel,
            &cancel_notify,
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(summary3.analyzed_games, 1);
        assert_eq!(summary3.skipped_games, 0);
        assert_eq!(summary3.moments_recorded, 1);

        let status = coach_state
            .with_store(&coach_db, |store| store.status())
            .unwrap();
        assert_eq!(status.analyzed_games_count, 1);
        assert_eq!(status.critical_moments_count, 1);
    }

    #[tokio::test]
    async fn cancelling_mid_batch_preserves_already_committed_games() {
        let dir = tempfile::tempdir().unwrap();
        let coach_db = dir.path().join("coach.duckdb");
        let source_conn = Connection::open_in_memory().unwrap();
        source_conn.execute_batch(INIT_EN_CROISSANT_DB_SQL).unwrap();

        let (m1, a1) = encode_annotated_game(&["e4", "e5"], &[]);
        let (m2, a2) = encode_annotated_game(&["d4", "d5"], &[]);

        for (idx, (ts, mv, ann)) in [
            ("2026-12-20 10:00:00", m1, a1),
            ("2026-12-21 10:00:00", m2, a2),
        ]
        .into_iter()
        .enumerate()
        {
            source_conn
                .execute(
                    &format!(
                        "INSERT INTO games (event, white, black, result, ply_count, utc_timestamp, movedata, annotations)
                         VALUES ('Game {idx}', 'Valentin', 'Opp', '1-0', 2, TIMESTAMP '{ts}', ?, ?)"
                    ),
                    params![mv, ann],
                )
                .unwrap();
        }

        let coach_state = CoachState::default();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let mut evaluator = MockEvaluator::new(HashMap::new());
        evaluator.cancel_after_evals = Some((4, cancel.clone(), cancel_notify.clone()));

        let all_ids = list_player_game_ids(&source_conn, "Valentin").unwrap();
        let cached_games: HashMap<i32, CoachGameRecord> = all_ids
            .iter()
            .filter_map(|&id| read_game_by_id(&source_conn, id).ok().flatten().map(|g| (id, g)))
            .collect();

        let summary = run_batch_with_evaluator(
            "cancel_test.duckdb",
            "Valentin",
            "MockFish",
            &GoMode::Depth(10),
            None,
            false,
            all_ids,
            |id| {
                let g = cached_games.get(&id).cloned();
                async move { Ok(g) }
            },
            &coach_state,
            &coach_db,
            &mut evaluator,
            &cancel,
            &cancel_notify,
            |_| {},
        )
        .await
        .unwrap();

        assert!(summary.cancelled);
        assert_eq!(summary.analyzed_games, 1);
        assert_eq!(evaluator.shutdown_calls, 1);

        let status = coach_state
            .with_store(&coach_db, |store| store.status())
            .unwrap();
        assert_eq!(status.analyzed_games_count, 1);
    }
}
