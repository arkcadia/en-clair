use shakmaty::{fen::Fen, Bitboard, CastlingMode, Chess, Color, FromSetup, Position};
use vampirc_uci::uci::ScoreValue;

use super::reader::CoachHalfMove;

/// Centipawn ceiling matching `CP_CEILING` in `src/utils/score.ts`.
pub const CP_CEILING: i32 = 1000;

/// Converts a raw UCI score (reported from `side_to_move_when_evaluated`'s perspective)
/// into centipawns from `player_color`'s perspective, mapping forced mates to `±1000`
/// and clamping the result into `[-1000, 1000]` (matching `normalizeScore` in `src/utils/score.ts`).
pub fn score_for_player_cp(
    score: &ScoreValue,
    side_to_move_when_evaluated: Color,
    player_color: Color,
) -> i32 {
    let raw_cp = match *score {
        ScoreValue::Cp(cp) => cp,
        ScoreValue::Mate(mate_in) => {
            if mate_in > 0 {
                CP_CEILING
            } else {
                // `mate_in < 0` means side-to-move is getting mated;
                // `mate_in == 0` means side-to-move is already checkmated.
                -CP_CEILING
            }
        }
    };

    let player_cp = if side_to_move_when_evaluated == player_color {
        raw_cp
    } else {
        raw_cp.saturating_neg()
    };

    player_cp.clamp(-CP_CEILING, CP_CEILING)
}

/// Converts a White-POV score (such as `BestMoves.score.value` produced by
/// `crate::chess::parse_uci_attrs`) into `player_color`'s perspective in `[-1000, 1000]`.
pub fn white_pov_score_for_player_cp(score: &ScoreValue, player_color: Color) -> i32 {
    score_for_player_cp(score, Color::White, player_color)
}

/// Lichess win-chance sigmoid formula matching `getWinChance` in `src/utils/score.ts`.
pub fn win_chance(cp: i32) -> f64 {
    50.0 + 50.0 * (2.0 / (1.0 + (-0.00368208 * cp as f64).exp()) - 1.0)
}

/// Single-move accuracy formula matching `getAccuracy` in `src/utils/score.ts`.
pub fn move_accuracy(win_chance_loss: f64) -> f64 {
    (103.1668 * (-0.04354 * win_chance_loss).exp() - 3.1669 + 1.0).clamp(0.0, 100.0)
}

/// Game-level accuracy aggregation using harmonic mean (clamping each term at `>= 1.0`
/// to guard against division by zero, matching `harmonicMean` in `src/utils/misc.ts`).
pub fn game_accuracy(move_accuracies: &[f64]) -> Option<f64> {
    if move_accuracies.is_empty() {
        return None;
    }
    let denom: f64 = move_accuracies.iter().map(|&a| 1.0 / a.max(1.0)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    Some(move_accuracies.len() as f64 / denom)
}

/// Centipawn loss for a single move (both scores already in player's POV).
pub fn move_cpl(eval_before_cp: i32, eval_after_cp: i32) -> i32 {
    (eval_before_cp - eval_after_cp).max(0)
}

/// Arithmetic mean centipawn loss across a player's evaluated moves.
pub fn game_acpl(move_cpls: &[i32]) -> Option<f64> {
    if move_cpls.is_empty() {
        return None;
    }
    let sum: f64 = move_cpls.iter().map(|&c| c as f64).sum();
    Some(sum / move_cpls.len() as f64)
}

/// Classifies the severity of a player's move from before/after evaluations (both in player's POV).
///
/// Priority rule:
/// 1. `'missed_win'` when the player had a clearly winning position (`win_chance(before) >= 85.0`)
///    and dropped to a non-winning position (`win_chance(after) <= 60.0`).
///    Note: every `'missed_win'` has `win_chance_loss >= 25.0 > 20.0`, so callers should also count
///    it toward `analyzed_games.blunders` for consistent aggregate totals.
/// 2. `'blunder'` when `win_chance_loss > 20.0`.
/// 3. `'mistake'` when `win_chance_loss > 10.0`.
/// 4. `'inaccuracy'` when `win_chance_loss > 5.0`.
/// 5. `None` otherwise.
pub fn classify_severity(eval_before_cp: i32, eval_after_cp: i32) -> Option<&'static str> {
    let wc_before = win_chance(eval_before_cp);
    let wc_after = win_chance(eval_after_cp);
    let loss = (wc_before - wc_after).max(0.0);

    if wc_before >= 85.0 && wc_after <= 60.0 {
        return Some("missed_win");
    }
    if loss > 20.0 {
        Some("blunder")
    } else if loss > 10.0 {
        Some("mistake")
    } else if loss > 5.0 {
        Some("inaccuracy")
    } else {
        None
    }
}

/// Increments `(blunders, mistakes, inaccuracies)` consistently with `classify_severity`,
/// ensuring a `'missed_win'` with `win_chance_loss > 20.0` is also counted in `blunders`.
pub fn record_severity_counters(
    severity: &str,
    win_chance_loss: f64,
    blunders: &mut i32,
    mistakes: &mut i32,
    inaccuracies: &mut i32,
) {
    match severity {
        "blunder" => *blunders += 1,
        "mistake" => *mistakes += 1,
        "inaccuracy" => *inaccuracies += 1,
        "missed_win" => {
            if win_chance_loss > 20.0 {
                *blunders += 1;
            } else if win_chance_loss > 10.0 {
                *mistakes += 1;
            } else if win_chance_loss > 5.0 {
                *inaccuracies += 1;
            }
        }
        _ => {}
    }
}

// --- Game phase detection (aligned with `src/utils/phase.ts` / Lichess Divider.scala) ---

fn majors_and_minors(pos: &Chess) -> u32 {
    let board = pos.board();
    (board.occupied() & !board.kings() & !board.pawns()).count() as u32
}

fn backrank_sparse(pos: &Chess) -> bool {
    let board = pos.board();
    let first_rank = Bitboard(0x0000_0000_0000_00ff);
    let last_rank = Bitboard(0xff00_0000_0000_0000);

    let white_backrank = (first_rank & board.white()).count();
    let black_backrank = (last_rank & board.black()).count();

    white_backrank < 4 || black_backrank < 4
}

fn mixedness_score(y: u32, white: u32, black: u32) -> u32 {
    match (white, black) {
        (0, 0) => 0,
        (1, 0) => 1 + (8 - y),
        (2, 0) => {
            if y > 2 {
                2 + (y - 2)
            } else {
                0
            }
        }
        (3, 0) | (4, 0) => {
            if y > 1 {
                3 + (y - 1)
            } else {
                0
            }
        }
        (0, 1) => 1 + y,
        (1, 1) => 5 + y.abs_diff(4),
        (2, 1) => 4 + (y - 1),
        (3, 1) => 5 + (y - 1),
        (0, 2) => {
            if y < 6 {
                2 + (6 - y)
            } else {
                0
            }
        }
        (1, 2) => 4 + (7 - y),
        (2, 2) => 7,
        (0, 3) => {
            if y < 7 {
                3 + (7 - y)
            } else {
                0
            }
        }
        (1, 3) => 5 + (7 - y),
        (0, 4) => {
            if y < 7 {
                3 + (7 - y)
            } else {
                0
            }
        }
        _ => 0,
    }
}

fn mixedness(pos: &Chess) -> u32 {
    let board = pos.board();
    let white_bb = board.white();
    let black_bb = board.black();
    let mut total = 0u32;

    for y in 0..=6u32 {
        for x in 0..=6u32 {
            let shift = x + 8 * y;
            let region = Bitboard(0x0303u64 << shift);
            let white_pieces = (white_bb & region).count() as u32;
            let black_pieces = (black_bb & region).count() as u32;
            total += mixedness_score(y + 1, white_pieces, black_pieces);
        }
    }

    total
}

fn is_middlegame_trigger(pos: &Chess) -> bool {
    majors_and_minors(pos) <= 10 || backrank_sparse(pos) || mixedness(pos) > 150
}

fn is_endgame_trigger(pos: &Chess) -> bool {
    majors_and_minors(pos) <= 6
}

/// Classifies a single position (`fen`, `ply`) into `'opening'`, `'middlegame'`, or `'endgame'`,
/// aligned with `src/utils/phase.ts`.
#[allow(dead_code)]
pub fn detect_phase(fen: &str, ply: u32) -> &'static str {
    let Ok(parsed_fen) = Fen::from_ascii(fen.as_bytes()) else {
        return if ply <= 20 { "opening" } else { "middlegame" };
    };
    let setup = parsed_fen.as_setup().clone();
    let castling_mode = CastlingMode::detect(&setup);
    let Ok(pos) = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
    else {
        return if ply <= 20 { "opening" } else { "middlegame" };
    };

    if is_endgame_trigger(&pos) {
        "endgame"
    } else if is_middlegame_trigger(&pos) {
        "middlegame"
    } else {
        "opening"
    }
}

/// Computes monotonic game phases across a sequence of board positions, faithfully mirroring
/// `getGamePhases` in `src/utils/phase.ts`.
pub fn compute_game_phases(positions: &[Chess]) -> Vec<&'static str> {
    let mut in_middlegame = false;
    let mut in_endgame = false;
    let mut phases = Vec::with_capacity(positions.len());

    for pos in positions {
        if !in_middlegame && is_middlegame_trigger(pos) {
            in_middlegame = true;
        }
        if in_middlegame && !in_endgame && is_endgame_trigger(pos) {
            in_endgame = true;
        }
        let phase = if in_endgame {
            "endgame"
        } else if in_middlegame {
            "middlegame"
        } else {
            "opening"
        };
        phases.push(phase);
    }

    phases
}

// --- Time control classification & move time calculation ---

/// Parses standard PGN time controls like `"180+2"` or `"600"` into `(base_sec, inc_sec)`.
pub fn parse_time_control_base_inc(tc: Option<&str>) -> Option<(u64, u64)> {
    let raw = tc?.trim();
    if raw.is_empty() || raw == "-" || raw == "?" {
        return None;
    }

    if let Some((base_str, inc_str)) = raw.split_once('+') {
        let base: u64 = base_str.trim().parse().ok()?;
        let inc: u64 = inc_str.trim().parse().ok()?;
        return Some((base, inc));
    }

    let base: u64 = raw.parse().ok()?;
    Some((base, 0))
}

/// Classifies a PGN `TimeControl` header using the standard estimated duration `base + 40 * inc`.
pub fn classify_time_control(tc: Option<&str>) -> &'static str {
    let Some(raw) = tc.map(str::trim).filter(|s| !s.is_empty()) else {
        return "unknown";
    };

    let lower = raw.to_ascii_lowercase();
    if lower.contains("correspondence") || lower.contains("daily") || lower.contains("day") {
        return "correspondence";
    }

    // Chess.com daily/correspondence format: e.g. "1/86400" or "1/259200" (moves/seconds)
    if let Some((moves_str, secs_str)) = raw.split_once('/') {
        if let (Ok(moves), Ok(secs)) = (
            moves_str.trim().parse::<u64>(),
            secs_str.trim().parse::<u64>(),
        ) {
            if moves > 0 && secs / moves >= 86_400 {
                return "correspondence";
            }
        }
    }

    let Some((base, inc)) = parse_time_control_base_inc(Some(raw)) else {
        return "unknown";
    };

    let estimated = base.saturating_add(40u64.saturating_mul(inc));
    if estimated < 180 {
        "bullet"
    } else if estimated < 480 {
        "blitz"
    } else if estimated < 1500 {
        "rapid"
    } else {
        "classical"
    }
}

fn mover_color_from_fen(fen: &str) -> Color {
    match fen.split_whitespace().nth(1) {
        Some("b") => Color::Black,
        _ => Color::White,
    }
}

/// Computes thinking time in seconds for each half-move in `moves`.
///
/// Priority:
/// 1. Uses `emt_sec` (`[%emt ...]`) directly when present (clamped to `>= 0.0`).
/// 2. Otherwise computes `(prev_player_clock - curr_player_clock + increment_sec).max(0.0)`
///    using the previous `[%clk]` of the **same player**.
/// 3. Returns `None` for a player's first move (or when clock data is missing) if no `[%emt]` is set.
pub fn compute_move_times(
    moves: &[CoachHalfMove],
    time_control: Option<&str>,
) -> Vec<Option<f64>> {
    let increment_sec = parse_time_control_base_inc(time_control)
        .map(|(_, inc)| inc as f64)
        .unwrap_or(0.0);

    let mut prev_white_clock: Option<f64> = None;
    let mut prev_black_clock: Option<f64> = None;
    let mut result = Vec::with_capacity(moves.len());

    for mv in moves {
        let mover = mover_color_from_fen(&mv.fen_before);
        let prev_clock = match mover {
            Color::White => prev_white_clock,
            Color::Black => prev_black_clock,
        };

        let move_time = if let Some(emt) = mv.emt_sec {
            Some(emt.max(0.0))
        } else if let (Some(prev), Some(curr)) = (prev_clock, mv.clock_sec) {
            Some((prev - curr + increment_sec).max(0.0))
        } else {
            None
        };

        if let Some(curr) = mv.clock_sec {
            match mover {
                Color::White => prev_white_clock = Some(curr),
                Color::Black => prev_black_clock = Some(curr),
            }
        }

        result.push(move_time);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_move(
        ply: u32,
        side: Color,
        clock_sec: Option<f64>,
        emt_sec: Option<f64>,
    ) -> CoachHalfMove {
        let turn = if side == Color::White { "w" } else { "b" };
        CoachHalfMove {
            ply,
            uci: "e2e4".into(),
            san: "e4".into(),
            fen_before: format!("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR {turn} KQkq - 0 1"),
            clock_sec,
            emt_sec,
            eval_cp: None,
        }
    }

    #[test]
    fn sign_conventions_white_and_black_blunders_and_mates() {
        // --- 1. White plays a blunder: +100 -> -300 (White POV) ---
        // Before move: White to move, raw UCI = +100 (White POV = +100)
        // After move: Black to move, raw UCI = +300 (White POV = -300)
        let w_before = score_for_player_cp(&ScoreValue::Cp(100), Color::White, Color::White);
        let w_after = score_for_player_cp(&ScoreValue::Cp(300), Color::Black, Color::White);
        assert_eq!(w_before, 100);
        assert_eq!(w_after, -300);
        // White-POV helper must agree identically
        assert_eq!(
            white_pov_score_for_player_cp(&ScoreValue::Cp(100), Color::White),
            100
        );
        assert_eq!(
            white_pov_score_for_player_cp(&ScoreValue::Cp(-300), Color::White),
            -300
        );
        let w_loss = (win_chance(w_before) - win_chance(w_after)).max(0.0);
        assert!(w_loss > 20.0, "expected win_chance_loss > 20, got {w_loss}");
        assert_eq!(classify_severity(w_before, w_after), Some("blunder"));
        assert_eq!(move_cpl(w_before, w_after), 400);

        // --- 2. Black plays a blunder: -100 -> +300 (White POV) ---
        // Before move: Black to move, raw UCI = +100 (White POV = -100)
        // After move: White to move, raw UCI = +300 (White POV = +300)
        let b_before = score_for_player_cp(&ScoreValue::Cp(100), Color::Black, Color::Black);
        let b_after = score_for_player_cp(&ScoreValue::Cp(300), Color::White, Color::Black);
        assert_eq!(b_before, 100);
        assert_eq!(b_after, -300);
        // White-POV helper must agree identically
        assert_eq!(
            white_pov_score_for_player_cp(&ScoreValue::Cp(-100), Color::Black),
            100
        );
        assert_eq!(
            white_pov_score_for_player_cp(&ScoreValue::Cp(300), Color::Black),
            -300
        );
        let b_loss = (win_chance(b_before) - win_chance(b_after)).max(0.0);
        assert!(b_loss > 20.0, "expected win_chance_loss > 20, got {b_loss}");
        assert_eq!(classify_severity(b_before, b_after), Some("blunder"));
        assert_eq!(move_cpl(b_before, b_after), 400);

        // --- 3. Missed mate for both sides ---
        // White has M2 (raw UCI Mate(+2) on White's turn), plays a move leaving equal (0 cp)
        let w_mate_before = score_for_player_cp(&ScoreValue::Mate(2), Color::White, Color::White);
        let w_mate_after = score_for_player_cp(&ScoreValue::Cp(0), Color::Black, Color::White);
        assert_eq!(w_mate_before, 1000);
        assert_eq!(w_mate_after, 0);
        assert_eq!(
            classify_severity(w_mate_before, w_mate_after),
            Some("missed_win")
        );

        // Black has M2 (raw UCI Mate(+2) on Black's turn; White POV Mate(-2)), drops to equal
        let b_mate_before = score_for_player_cp(&ScoreValue::Mate(2), Color::Black, Color::Black);
        let b_mate_after = score_for_player_cp(&ScoreValue::Cp(0), Color::White, Color::Black);
        assert_eq!(b_mate_before, 1000);
        assert_eq!(
            white_pov_score_for_player_cp(&ScoreValue::Mate(-2), Color::Black),
            1000
        );
        assert_eq!(
            classify_severity(b_mate_before, b_mate_after),
            Some("missed_win")
        );

        // --- 4. Allowed mate for both sides ---
        // White allows Black M1 (after White's move, Black to move has raw UCI Mate(+1))
        let w_allow_before = score_for_player_cp(&ScoreValue::Cp(0), Color::White, Color::White);
        let w_allow_after = score_for_player_cp(&ScoreValue::Mate(1), Color::Black, Color::White);
        assert_eq!(w_allow_after, -1000);
        assert_eq!(
            classify_severity(w_allow_before, w_allow_after),
            Some("blunder")
        );

        // Black allows White M1 (after Black's move, White to move has raw UCI Mate(+1))
        let b_allow_before = score_for_player_cp(&ScoreValue::Cp(0), Color::Black, Color::Black);
        let b_allow_after = score_for_player_cp(&ScoreValue::Mate(1), Color::White, Color::Black);
        assert_eq!(b_allow_after, -1000);
        assert_eq!(
            classify_severity(b_allow_before, b_allow_after),
            Some("blunder")
        );

        // --- 5. Severity counter consistency for missed_win ---
        let (mut blunders, mut mistakes, mut inaccuracies) = (0, 0, 0);
        let missed_loss = win_chance(w_mate_before) - win_chance(w_mate_after);
        record_severity_counters(
            "missed_win",
            missed_loss,
            &mut blunders,
            &mut mistakes,
            &mut inaccuracies,
        );
        assert_eq!((blunders, mistakes, inaccuracies), (1, 0, 0));

        // --- 6. Accuracy & ACPL helpers ---
        assert!((move_accuracy(0.0) - 100.0).abs() < 1e-6);
        assert_eq!(game_accuracy(&[]), None);
        assert!(game_accuracy(&[0.0, 100.0]).unwrap().is_finite());
        assert_eq!(game_acpl(&[]), None);
        assert!((game_acpl(&[0, 100, 200]).unwrap() - 100.0).abs() < 1e-6);
    }

    #[test]
    fn computes_move_times_with_increment_clamping_and_emt_priority() {
        let moves = vec![
            // Ply 1 (W): first move, no emt -> None; clock 180.0
            dummy_move(1, Color::White, Some(180.0), None),
            // Ply 2 (B): first move, has emt -> 1.5s; clock 180.5
            dummy_move(2, Color::Black, Some(180.5), Some(1.5)),
            // Ply 3 (W): 180.0 - 175.0 + 2.0 = 7.0s
            dummy_move(3, Color::White, Some(175.0), None),
            // Ply 4 (B): 180.5 - 178.0 + 2.0 = 4.5s
            dummy_move(4, Color::Black, Some(178.0), None),
            // Ply 5 (W): clock jumped up (e.g. +15s added) -> clamped to 0.0s, never negative
            dummy_move(5, Color::White, Some(190.0), None),
            // Ply 6 (B): both clk and emt present -> emt takes priority (11.2s)
            dummy_move(6, Color::Black, Some(170.0), Some(11.2)),
        ];

        let times = compute_move_times(&moves, Some("180+2"));
        assert_eq!(times.len(), 6);
        assert_eq!(times[0], None);
        assert!((times[1].unwrap() - 1.5).abs() < 1e-6);
        assert!((times[2].unwrap() - 7.0).abs() < 1e-6);
        assert!((times[3].unwrap() - 4.5).abs() < 1e-6);
        assert!((times[4].unwrap() - 0.0).abs() < 1e-6);
        assert!((times[5].unwrap() - 11.2).abs() < 1e-6);
    }

    #[test]
    fn classifies_time_controls_and_game_phases() {
        assert_eq!(classify_time_control(Some("60+1")), "bullet");
        assert_eq!(classify_time_control(Some("180+0")), "blitz");
        assert_eq!(classify_time_control(Some("180+2")), "blitz");
        assert_eq!(classify_time_control(Some("600+5")), "rapid");
        assert_eq!(classify_time_control(Some("1800+0")), "classical");
        assert_eq!(classify_time_control(Some("1/86400")), "correspondence");
        assert_eq!(classify_time_control(Some("-")), "unknown");
        assert_eq!(classify_time_control(None), "unknown");

        // Opening position (after 1. e4 e5 2. Nf3 Nc6)
        let opening_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
        assert_eq!(detect_phase(opening_fen, 4), "opening");

        // Developed middlegame (rooks connected -> backrank sparse, > 6 majors/minors)
        let middlegame_fen = "r4rk1/pp1qbppp/2n1pn2/3p4/3P4/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12";
        assert_eq!(detect_phase(middlegame_fen, 23), "middlegame");

        // Material-reduced middlegame (10 majors/minors <= 10, > 6)
        let traded_middlegame_fen = "r2q1rk1/pp3ppp/2n1pn2/3p4/3P4/2N1PN2/PPQ2PPP/R3K2R w KQ - 0 14";
        assert_eq!(detect_phase(traded_middlegame_fen, 27), "middlegame");

        // Rook endgame (only 2 rooks -> majorsAndMinors = 2 <= 6)
        let rook_endgame_fen = "8/5pk1/6p1/3R4/8/6P1/5PK1/3r4 w - - 0 40";
        assert_eq!(detect_phase(rook_endgame_fen, 79), "endgame");
    }
}
