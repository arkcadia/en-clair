use shakmaty::{
    fen::Fen, uci::UciMove, Board, CastlingMode, Chess, Color, FromSetup, Move, Position, Role,
    Square,
};

#[derive(Debug, Clone)]
pub struct MomentClassificationInput {
    pub fen_before: String,
    pub played_uci: String,
    pub best_uci: String,
    pub best_pv_uci: String,
    pub eval_before_cp: i32,
    pub eval_after_cp: i32,
    pub win_chance_loss: f64,
    pub severity: String,
    pub phase: String,
    pub time_class: String,
    pub clock_remaining_sec: Option<f64>,
    pub move_time_sec: Option<f64>,
    #[allow(dead_code)]
    pub is_sacrifice: bool,
}

fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

fn is_major_or_minor(role: Role) -> bool {
    matches!(
        role,
        Role::Knight | Role::Bishop | Role::Rook | Role::Queen
    )
}

fn material_balance(pos: &Chess, side: Color) -> i32 {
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

fn parse_position(fen_str: &str) -> Option<(Chess, CastlingMode)> {
    let fen: Fen = fen_str.trim().parse().ok()?;
    let setup = fen.as_setup().clone();
    let castling_mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
        .ok()?;
    Some((pos, castling_mode))
}

fn parse_move(pos: &Chess, uci_str: &str) -> Option<Move> {
    let trimmed = uci_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let uci = UciMove::from_ascii(trimmed.as_bytes()).ok()?;
    uci.to_move(pos).ok()
}

/// Returns `true` if `sq` holds a major/minor piece belonging to `owner` that is attacked by
/// `!owner` and either completely undefended or attacked by an opponent piece of strictly
/// lower value.
fn is_piece_vulnerable(board: &Board, sq: Square, owner: Color) -> bool {
    if board.color_at(sq) != Some(owner) {
        return false;
    }
    let Some(role) = board.role_at(sq) else {
        return false;
    };
    if !is_major_or_minor(role) {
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

    let target_val = piece_value(role);
    attackers
        .into_iter()
        .any(|att_sq| board.role_at(att_sq).is_some_and(|r| piece_value(r) < target_val))
}

fn detect_hanging_piece(
    pos_before: &Chess,
    pos_after: &Chess,
    played_move: &Move,
    player: Color,
    win_chance_loss: f64,
) -> bool {
    if win_chance_loss <= 10.0 {
        return false;
    }

    let board_before = pos_before.board();
    let board_after = pos_after.board();
    let moved_to = played_move.to();

    for sq in board_after.by_color(player) {
        if !is_piece_vulnerable(board_after, sq, player) {
            continue;
        }
        // Newly hung: either the piece was just moved to a vulnerable square, or a stationary
        // piece became vulnerable as a consequence of the played move (e.g. defender moved away).
        if sq == moved_to || !is_piece_vulnerable(board_before, sq, player) {
            return true;
        }
    }

    false
}

fn detect_missed_tactic(
    pos_before: &Chess,
    best_move: Option<&Move>,
    input: &MomentClassificationInput,
    player: Color,
) -> bool {
    if input.best_uci.trim().is_empty()
        || input.played_uci.trim() == input.best_uci.trim()
        || input.win_chance_loss <= 10.0
    {
        return false;
    }

    // Missed forced mate always qualifies as a missed tactic.
    if input.eval_before_cp >= 950 && input.eval_after_cp < 900 {
        return true;
    }

    let start_mat = material_balance(pos_before, player);

    // 1. Simulate best_pv_uci up to 6 plies and measure conservative net material gain.
    let pv_tokens: Vec<&str> = input.best_pv_uci.split_whitespace().take(6).collect();
    let mut sim_pos = pos_before.clone();
    let mut plies_played = 0usize;
    let mut last_to: Option<Square> = None;
    let mut last_mover_val: i32 = 0;

    for token in &pv_tokens {
        let Some(mv) = parse_move(&sim_pos, token) else {
            break;
        };
        last_to = Some(mv.to());
        last_mover_val = piece_value(mv.role());
        sim_pos.play_unchecked(mv);
        plies_played += 1;
    }

    if plies_played > 0 {
        if sim_pos.is_checkmate() && sim_pos.turn() != player {
            return true;
        }

        let mut net_gain = material_balance(&sim_pos, player) - start_mat;
        // Conservative check when PV ends right after player's own move: if the landing square
        // can be recaptured by the opponent, discount the moving piece so simple equal trades
        // do not trigger false positives.
        if sim_pos.turn() != player {
            if let Some(sq) = last_to {
                let opp_recaptures = sim_pos
                    .board()
                    .attacks_to(sq, !player, sim_pos.board().occupied());
                if !opp_recaptures.is_empty() {
                    net_gain -= last_mover_val;
                }
            }
        }
        if net_gain >= 2 {
            return true;
        }
    }

    // 2. Direct single-move check / capture fallback when PV is short.
    if let Some(bm) = best_move {
        let mut after_best = pos_before.clone();
        after_best.play_unchecked(*bm);
        if after_best.is_checkmate() {
            return true;
        }
        if let Some(captured_role) = bm.capture() {
            let captured_val = piece_value(captured_role);
            let attacker_val = piece_value(bm.role());
            let opp_recaptures = after_best
                .board()
                .attacks_to(bm.to(), !player, after_best.board().occupied());
            let safe_gain = if opp_recaptures.is_empty() {
                captured_val
            } else {
                captured_val - attacker_val
            };
            if safe_gain >= 2 {
                return true;
            }
        }
        // Check that simultaneously creates a vulnerable opponent major/minor piece (fork).
        if after_best.is_check() {
            let board = after_best.board();
            let newly_attacked_undefended = board.by_color(!player).into_iter().any(|sq| {
                board.role_at(sq).is_some_and(is_major_or_minor)
                    && is_piece_vulnerable(board, sq, !player)
                    && !is_piece_vulnerable(pos_before.board(), sq, !player)
            });
            if newly_attacked_undefended {
                return true;
            }
        }
    }

    false
}

fn detect_prophylaxis_failure(
    pos_before: &Chess,
    pos_after: &Chess,
    best_move: Option<&Move>,
    played_move: &Move,
    input: &MomentClassificationInput,
    player: Color,
) -> bool {
    if input.win_chance_loss <= 10.0 {
        return false;
    }
    let Some(bm) = best_move else {
        return false;
    };
    // Prophylaxis failure applies when the best move is quiet (not an immediate capture).
    if bm.is_capture() {
        return false;
    }

    let mut pos_best = pos_before.clone();
    pos_best.play_unchecked(*bm);

    // 1. Direct threat against an existing major/minor piece of `player` in `fen_before`
    //    that `best_move` neutralizes while `played_move` leaves it vulnerable.
    let board_before = pos_before.board();
    let board_best = pos_best.board();
    let board_after = pos_after.board();

    for sq in board_before.by_color(player) {
        if !is_piece_vulnerable(board_before, sq, player) {
            continue;
        }
        // Check that played_move left the threatened piece on `sq` still vulnerable.
        let left_vulnerable =
            played_move.from() != Some(sq) && is_piece_vulnerable(board_after, sq, player);
        if !left_vulnerable {
            continue;
        }
        // Check that best_move neutralized the threat (moved it safely or defended/blocked).
        let neutralized_by_best = if bm.from() == Some(sq) {
            !is_piece_vulnerable(board_best, bm.to(), player)
        } else {
            !is_piece_vulnerable(board_best, sq, player)
        };
        if neutralized_by_best {
            return true;
        }
    }

    // 2. Immediate king danger / mate threat neutralized by a quiet prophylactic move (e.g. luft).
    if input.eval_before_cp > -200 && input.eval_after_cp <= -950 {
        return true;
    }

    false
}

fn detect_endgame_subtype(pos_before: &Chess) -> &'static str {
    let board = pos_before.board();
    let has_queens = !board.queens().is_empty();
    let has_rooks = !board.rooks().is_empty();
    let has_minors = !(board.bishops() | board.knights()).is_empty();

    if !has_queens && !has_rooks && !has_minors {
        "endgame_pawn"
    } else if has_rooks && !has_queens && !has_minors {
        "endgame_rook"
    } else if has_minors && !has_queens && !has_rooks {
        "endgame_minor"
    } else if has_queens {
        "endgame_queen"
    } else {
        "endgame_heavy_or_mixed"
    }
}

fn is_time_trouble(time_class: &str, clock_remaining_sec: Option<f64>) -> bool {
    let Some(clock) = clock_remaining_sec else {
        return false;
    };
    let threshold = match time_class {
        "correspondence" => return false,
        "bullet" => 15.0,
        "blitz" => 30.0,
        "rapid" => 60.0,
        "classical" => 180.0,
        _ => 30.0,
    };
    clock < threshold
}

fn is_major_severity(severity: &str) -> bool {
    matches!(severity, "blunder" | "mistake" | "missed_win")
}

fn is_impulsive_move(
    time_class: &str,
    move_time_sec: Option<f64>,
    in_time_trouble: bool,
    severity: &str,
) -> bool {
    if in_time_trouble || !is_major_severity(severity) {
        return false;
    }
    let Some(mt) = move_time_sec else {
        return false;
    };
    let threshold = match time_class {
        "correspondence" => return false,
        "bullet" => 1.0,
        "blitz" => 3.0,
        "rapid" => 6.0,
        "classical" => 12.0,
        _ => 3.0,
    };
    mt < threshold
}

fn is_overthinking_error(time_class: &str, move_time_sec: Option<f64>, severity: &str) -> bool {
    if !is_major_severity(severity) {
        return false;
    }
    let Some(mt) = move_time_sec else {
        return false;
    };
    let threshold = match time_class {
        "bullet" => 12.0,
        "blitz" => 35.0,
        "rapid" => 90.0,
        "classical" => 240.0,
        _ => return false,
    };
    mt > threshold
}

/// Deterministic symbolic & behavioral tagger for a critical moment.
/// Returns sorted, deduplicated `snake_case` tags.
pub fn classify_moment(input: &MomentClassificationInput) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();

    // Score-based mate tags
    if input.eval_before_cp > -900 && input.eval_after_cp <= -950 {
        tags.push("allowed_mate".to_string());
    }
    if input.eval_before_cp >= 950 && input.eval_after_cp < 900 {
        tags.push("missed_mate".to_string());
    }

    // Board-level chess detectors via shakmaty
    if let Some((pos_before, _)) = parse_position(&input.fen_before) {
        let player = pos_before.turn();
        let best_move = parse_move(&pos_before, &input.best_uci);
        let played_move = parse_move(&pos_before, &input.played_uci);

        if let Some(pm) = played_move {
            let mut pos_after = pos_before.clone();
            pos_after.play_unchecked(pm);

            let is_hanging =
                detect_hanging_piece(&pos_before, &pos_after, &pm, player, input.win_chance_loss);
            if is_hanging {
                tags.push("hanging_piece".to_string());
            }

            if detect_prophylaxis_failure(
                &pos_before,
                &pos_after,
                best_move.as_ref(),
                &pm,
                input,
                player,
            ) {
                tags.push("prophylaxis_failure".to_string());
            }

            let captured_piece = pm.capture().is_some_and(|r| r != Role::Pawn);
            if captured_piece && input.win_chance_loss > 10.0 && !is_hanging {
                tags.push("bad_trade".to_string());
            }
        }

        if detect_missed_tactic(&pos_before, best_move.as_ref(), input, player) {
            tags.push("missed_tactic".to_string());
        }

        if input.phase == "endgame" {
            tags.push(detect_endgame_subtype(&pos_before).to_string());
        }
    }

    // Behavioral & time management tags
    let time_trouble = is_time_trouble(&input.time_class, input.clock_remaining_sec);
    if time_trouble {
        tags.push("time_trouble".to_string());
    }
    if is_impulsive_move(
        &input.time_class,
        input.move_time_sec,
        time_trouble,
        &input.severity,
    ) {
        tags.push("impulsive_move".to_string());
    }
    if is_overthinking_error(&input.time_class, input.move_time_sec, &input.severity) {
        tags.push("overthinking_error".to_string());
    }

    tags.sort();
    tags.dedup();
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> MomentClassificationInput {
        MomentClassificationInput {
            fen_before: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".into(),
            played_uci: String::new(),
            best_uci: String::new(),
            best_pv_uci: String::new(),
            eval_before_cp: 0,
            eval_after_cp: -350,
            win_chance_loss: 32.0,
            severity: "blunder".into(),
            phase: "middlegame".into(),
            time_class: "blitz".into(),
            clock_remaining_sec: Some(120.0),
            move_time_sec: Some(10.0),
            is_sacrifice: false,
        }
    }

    #[test]
    fn detects_hanging_piece_when_moving_knight_to_undefended_attacked_square() {
        // After 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6: White blunders 4. Ng5? -> wait: g5 is covered by Q on d8!
        // Even cleaner: White plays 4. Nxe5?? where e5 is defended by Nc6 and Nf3->e5 is undefended.
        // Or White puts Queen on h5? No, put Knight on d5 where c6/f6/pawn attacks it:
        // FEN after 1. e4 e5 2. Nf3 Nc6 3. Bc4 d6: White plays 4. Ng5? (undefended, attacked by Qd8!)
        let mut input = base_input();
        input.fen_before =
            "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4".into();
        input.played_uci = "f3g5".into(); // Ng5?? hangs the knight to Qxg5 (undefended)
        input.best_uci = "d2d3".into();
        input.best_pv_uci = "d2d3 g8f6".into();
        input.eval_before_cp = 30;
        input.eval_after_cp = -320;
        input.win_chance_loss = 30.0;

        let tags = classify_moment(&input);
        assert!(
            tags.contains(&"hanging_piece".to_string()),
            "expected hanging_piece, got {tags:?}"
        );
    }

    #[test]
    fn detects_missed_tactic_royal_knight_fork_in_best_pv() {
        // White knight on d5 can play Nxc7+ forking King on e8 and Rook on a8!
        // FEN: r3k2r/ppp2ppp/8/3N4/8/8/PPP2PPP/R3K2R w KQkq - 0 15
        let mut input = base_input();
        input.fen_before = "r3k2r/ppp2ppp/8/3N4/8/8/PPP2PPP/R3K2R w KQkq - 0 15".into();
        input.played_uci = "e1g1".into(); // Castles instead of the fork
        input.best_uci = "d5c7".into();
        input.best_pv_uci = "d5c7 e8d7 c7a8".into(); // Wins rook (+5) + pawn (+1) = +6 net!
        input.eval_before_cp = 500;
        input.eval_after_cp = 20;
        input.win_chance_loss = 35.0;
        input.severity = "missed_win".into();

        let tags = classify_moment(&input);
        assert!(
            tags.contains(&"missed_tactic".to_string()),
            "expected missed_tactic, got {tags:?}"
        );
        assert!(!tags.contains(&"hanging_piece".to_string()));
    }

    #[test]
    fn detects_prophylaxis_failure_when_ignoring_threatened_rook() {
        // White's undefended Rook on e4 is already attacked by Black's Bishop on b7 (b7-c6-d5-e4).
        // Best move is quiet Re1 (saves the rook); White ignores the threat and plays a3.
        let mut input = base_input();
        input.fen_before = "6k1/1b3ppp/8/8/4R3/8/PPPP1PPP/6K1 w - - 0 20".into();
        input.played_uci = "a2a3".into(); // Leaves Re4 hanging to Bxe4
        input.best_uci = "e4e1".into(); // Quiet defensive move saving the rook
        input.best_pv_uci = "e4e1 g8f8".into();
        input.eval_before_cp = 250;
        input.eval_after_cp = -300;
        input.win_chance_loss = 45.0;

        let tags = classify_moment(&input);
        assert!(
            tags.contains(&"prophylaxis_failure".to_string()),
            "expected prophylaxis_failure, got {tags:?}"
        );
        // The rook was ALREADY vulnerable before a2a3, so hanging_piece must NOT falsely fire.
        assert!(
            !tags.contains(&"hanging_piece".to_string()),
            "unexpected hanging_piece on pre-existing threat: {tags:?}"
        );

        // Also test quiet defending move: Black Rook on e8 attacks undefended White Knight on e4,
        // quiet d2d3 defends e4, while a2a3 leaves e4 hanging.
        let mut block = base_input();
        block.fen_before = "4r1k1/5ppp/8/8/4N3/8/PPPP1PPP/4K3 w - - 0 20".into();
        block.played_uci = "a2a3".into();
        block.best_uci = "d2d3".into();
        block.best_pv_uci = "d2d3 g8f8".into();
        block.eval_before_cp = 0;
        block.eval_after_cp = -320;
        block.win_chance_loss = 28.0;
        let block_tags = classify_moment(&block);
        assert!(
            block_tags.contains(&"prophylaxis_failure".to_string()),
            "expected prophylaxis_failure on defending move d3, got {block_tags:?}"
        );
    }

    #[test]
    fn detects_mate_tags_endgame_subtypes_and_time_vs_impulsive_exclusivity() {
        // 1. Allowed mate + endgame_rook + time_trouble (NOT impulsive_move even if move_time = 0.8s!)
        let mut rook_endgame = base_input();
        rook_endgame.fen_before = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 40".into();
        rook_endgame.played_uci = "d1d2".into();
        rook_endgame.best_uci = "g1f1".into();
        rook_endgame.eval_before_cp = 0;
        rook_endgame.eval_after_cp = -1000;
        rook_endgame.win_chance_loss = 47.5;
        rook_endgame.phase = "endgame".into();
        rook_endgame.time_class = "blitz".into();
        rook_endgame.clock_remaining_sec = Some(12.0); // < 30s -> time_trouble
        rook_endgame.move_time_sec = Some(0.8); // fast, but MUST NOT be impulsive_move in time_trouble

        let tags1 = classify_moment(&rook_endgame);
        assert!(tags1.contains(&"allowed_mate".to_string()));
        assert!(tags1.contains(&"endgame_rook".to_string()));
        assert!(tags1.contains(&"time_trouble".to_string()));
        assert!(
            !tags1.contains(&"impulsive_move".to_string()),
            "fast move in time_trouble must NOT be tagged impulsive_move: {tags1:?}"
        );

        // 2. Missed mate + endgame_pawn + impulsive_move (plenty of time on clock)
        let mut pawn_endgame = base_input();
        pawn_endgame.fen_before = "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 50".into();
        pawn_endgame.played_uci = "g2f1".into();
        pawn_endgame.best_uci = "g2f3".into();
        pawn_endgame.eval_before_cp = 1000;
        pawn_endgame.eval_after_cp = 50;
        pawn_endgame.win_chance_loss = 43.0;
        pawn_endgame.severity = "missed_win".into();
        pawn_endgame.phase = "endgame".into();
        pawn_endgame.time_class = "blitz".into();
        pawn_endgame.clock_remaining_sec = Some(140.0); // not in time trouble
        pawn_endgame.move_time_sec = Some(1.5); // < 3.0s in blitz -> impulsive_move

        let tags2 = classify_moment(&pawn_endgame);
        assert!(tags2.contains(&"missed_mate".to_string()));
        assert!(tags2.contains(&"missed_tactic".to_string()));
        assert!(tags2.contains(&"endgame_pawn".to_string()));
        assert!(tags2.contains(&"impulsive_move".to_string()));
        assert!(!tags2.contains(&"time_trouble".to_string()));

        // 3. Overthinking error in rapid (> 90s)
        let mut overthink = base_input();
        overthink.time_class = "rapid".into();
        overthink.clock_remaining_sec = Some(300.0);
        overthink.move_time_sec = Some(115.0);
        overthink.severity = "mistake".into();
        let tags3 = classify_moment(&overthink);
        assert!(tags3.contains(&"overthinking_error".to_string()));

        // 4. Correspondence never triggers time_trouble or impulsive_move
        let mut corr = base_input();
        corr.time_class = "correspondence".into();
        corr.clock_remaining_sec = Some(5.0);
        corr.move_time_sec = Some(0.5);
        let tags4 = classify_moment(&corr);
        assert!(!tags4.contains(&"time_trouble".to_string()));
        assert!(!tags4.contains(&"impulsive_move".to_string()));
    }
}
