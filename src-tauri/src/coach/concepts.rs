use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use shakmaty::{
    attacks, fen::Fen, san::SanPlus, uci::UciMove, Bitboard, Board, CastlingMode, CastlingSide,
    Chess, Color, File, FromSetup, Move, Position, Rank, Role, Square,
};
use specta::Type;

use crate::error::Error;

use super::metrics::detect_phase;

/// Schema version embedded in `MoveComparisonConcepts` for cache invalidation in `coach.duckdb`.
pub const CONCEPTS_SCHEMA_VERSION: u32 = 1;

const MAX_PV_PLIES: usize = 10;

// ---------------------------------------------------------------------------
// Public specta-friendly types (zero u64/i64/usize fields to avoid BigInt)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SideMaterial {
    pub pawns: u32,
    pub knights: u32,
    pub bishops: u32,
    pub rooks: u32,
    pub queens: u32,
    pub total: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct MaterialFacts {
    pub white: SideMaterial,
    pub black: SideMaterial,
    pub balance_white: i32,
    pub white_bishop_pair: bool,
    pub black_bishop_pair: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PieceVulnerability {
    pub color: String,
    pub piece: String,
    pub square: String,
    pub status: String,
    pub attackers: Vec<String>,
    pub defenders: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TacticalMotif {
    AbsolutePin {
        color: String,
        pinner_square: String,
        pinner_piece: String,
        pinned_square: String,
        pinned_piece: String,
        target_square: String,
    },
    RelativePin {
        color: String,
        pinner_square: String,
        pinner_piece: String,
        pinned_square: String,
        pinned_piece: String,
        target_square: String,
        target_piece: String,
    },
    Fork {
        color: String,
        attacker_square: String,
        attacker_piece: String,
        target_squares: Vec<String>,
    },
    OverloadedDefender {
        color: String,
        defender_square: String,
        defender_piece: String,
        defended_squares: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct KingSafetyFacts {
    pub king_square: String,
    pub in_check: bool,
    pub can_castle_kingside: bool,
    pub can_castle_queenside: bool,
    pub pawn_shield_count: u32,
    pub open_files_near_king: Vec<String>,
    pub ring_attackers_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SideKingSafety {
    pub white: KingSafetyFacts,
    pub black: KingSafetyFacts,
}

impl SideKingSafety {
    pub fn for_color(&self, color: Color) -> &KingSafetyFacts {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PawnStructureFacts {
    pub isolated_pawns: Vec<String>,
    pub doubled_pawns: Vec<String>,
    pub passed_pawns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SidePawnStructure {
    pub white: PawnStructureFacts,
    pub black: PawnStructureFacts,
}

impl SidePawnStructure {
    pub fn for_color(&self, color: Color) -> &PawnStructureFacts {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ActivityFacts {
    pub undeveloped_minors: Vec<String>,
    pub rooks_on_open_files: Vec<String>,
    pub rooks_on_semi_open_files: Vec<String>,
    pub rooks_on_seventh: Vec<String>,
    pub center_control_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SideActivity {
    pub white: ActivityFacts,
    pub black: ActivityFacts,
}

impl SideActivity {
    pub fn for_color(&self, color: Color) -> &ActivityFacts {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PositionFacts {
    pub fen: String,
    pub material: MaterialFacts,
    pub vulnerabilities: Vec<PieceVulnerability>,
    pub tactical_motifs: Vec<TacticalMotif>,
    pub king_safety: SideKingSafety,
    pub pawn_structure: SidePawnStructure,
    pub activity: SideActivity,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, Type)]
pub struct ConceptExtractInput {
    pub fen_before: String,
    #[serde(default)]
    #[specta(optional)]
    pub played_uci: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub best_uci: Option<String>,
    #[serde(default)]
    pub best_pv_uci: Vec<String>,
    #[serde(default)]
    pub refutation_pv_uci: Vec<String>,
    #[serde(default)]
    pub null_move_threat_uci: Vec<String>,
    #[serde(default)]
    #[specta(optional)]
    pub eval_before_cp: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub eval_after_cp: Option<i32>,
    #[serde(default)]
    #[specta(optional)]
    pub win_chance_loss: Option<f64>,
    #[serde(default)]
    pub tactical_tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PvOutcomeFacts {
    pub pv_san: Vec<String>,
    pub material_delta_for_mover: i32,
    pub ends_in_checkmate: bool,
    pub captures: Vec<String>,
    pub checks_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ConceptDelta {
    pub code: String,
    pub category: String,
    pub polarity: String,
    pub squares: Vec<String>,
    pub fact: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct HintArrow {
    pub from: String,
    pub to: String,
    pub color: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SocraticHint {
    pub level: u32,
    pub theme: String,
    pub prompt_seed: String,
    pub highlight_squares: Vec<String>,
    pub arrows: Vec<HintArrow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct MoveComparisonConcepts {
    pub schema_version: u32,
    pub side_to_move: String,
    pub phase: String,
    pub played_san: Option<String>,
    pub best_san: Option<String>,
    pub before: PositionFacts,
    pub after_played: Option<PositionFacts>,
    pub after_best: Option<PositionFacts>,
    pub pv_outcome: Option<PvOutcomeFacts>,
    #[serde(default)]
    pub refutation_outcome: Option<PvOutcomeFacts>,
    #[serde(default)]
    pub threat_outcome: Option<PvOutcomeFacts>,
    pub deltas: Vec<ConceptDelta>,
    pub socratic_hints: Vec<SocraticHint>,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::Pawn => "pawn",
        Role::Knight => "knight",
        Role::Bishop => "bishop",
        Role::Rook => "rook",
        Role::Queen => "queen",
        Role::King => "king",
    }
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

fn file_letter(file: File) -> &'static str {
    match file {
        File::A => "a",
        File::B => "b",
        File::C => "c",
        File::D => "d",
        File::E => "e",
        File::F => "f",
        File::G => "g",
        File::H => "h",
    }
}

fn sq_name(sq: Square) -> String {
    sq.to_string()
}

fn bitboard_to_sorted_squares(bb: Bitboard) -> Vec<String> {
    let mut out: Vec<String> = bb.into_iter().map(sq_name).collect();
    out.sort();
    out
}

fn parse_position(fen_str: &str) -> Result<(Chess, CastlingMode), Error> {
    let fen: Fen = fen_str.trim().parse()?;
    let setup = fen.as_setup().clone();
    let castling_mode = CastlingMode::detect(&setup);
    let pos = Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)?;
    Ok((pos, castling_mode))
}

fn parse_optional_move(pos: &Chess, uci_opt: Option<&str>) -> Option<Move> {
    let raw = uci_opt?.trim();
    if raw.is_empty() {
        return None;
    }
    let uci = UciMove::from_ascii(raw.as_bytes()).ok()?;
    uci.to_move(pos).ok()
}

fn uci_endpoints(mv: &Move) -> Option<(String, String)> {
    let from = mv.from()?;
    let to = mv.to();
    Some((sq_name(from), sq_name(to)))
}

fn material_for_color(mat: &MaterialFacts, color: Color) -> i32 {
    match color {
        Color::White => mat.balance_white,
        Color::Black => -mat.balance_white,
    }
}

// ---------------------------------------------------------------------------
// Step 1: Pure deterministic position facts extractor
// ---------------------------------------------------------------------------

fn extract_material(board: &Board) -> MaterialFacts {
    let side_mat = |color: Color| {
        let mine = board.by_color(color);
        let pawns = (board.pawns() & mine).count() as u32;
        let knights = (board.knights() & mine).count() as u32;
        let bishops = (board.bishops() & mine).count() as u32;
        let rooks = (board.rooks() & mine).count() as u32;
        let queens = (board.queens() & mine).count() as u32;
        let total = pawns + knights * 3 + bishops * 3 + rooks * 5 + queens * 9;
        SideMaterial {
            pawns,
            knights,
            bishops,
            rooks,
            queens,
            total,
        }
    };

    let white = side_mat(Color::White);
    let black = side_mat(Color::Black);
    let balance_white = white.total as i32 - black.total as i32;
    let white_bishop_pair = white.bishops >= 2;
    let black_bishop_pair = black.bishops >= 2;

    MaterialFacts {
        white,
        black,
        balance_white,
        white_bishop_pair,
        black_bishop_pair,
    }
}

fn extract_vulnerabilities(board: &Board) -> Vec<PieceVulnerability> {
    let occupied = board.occupied();
    let mut vulns = Vec::new();

    for color in [Color::White, Color::Black] {
        for sq in board.by_color(color) {
            let Some(role) = board.role_at(sq) else {
                continue;
            };
            if role == Role::King {
                continue;
            }

            let att_bb = board.attacks_to(sq, !color, occupied);
            if att_bb.is_empty() {
                continue;
            }
            let def_bb = board.attacks_to(sq, color, occupied);

            let target_val = piece_value(role);
            let attacked_by_lesser = att_bb
                .into_iter()
                .any(|a_sq| board.role_at(a_sq).is_some_and(|r| piece_value(r) < target_val));

            let status = if def_bb.is_empty() {
                "undefended"
            } else if attacked_by_lesser {
                "under_attack_by_lesser"
            } else if att_bb.count() > def_bb.count() {
                "outnumbered"
            } else {
                continue;
            };

            vulns.push(PieceVulnerability {
                color: color_name(color).to_string(),
                piece: role_name(role).to_string(),
                square: sq_name(sq),
                status: status.to_string(),
                attackers: bitboard_to_sorted_squares(att_bb),
                defenders: bitboard_to_sorted_squares(def_bb),
            });
        }
    }

    vulns.sort_by(|a, b| a.color.cmp(&b.color).then_with(|| a.square.cmp(&b.square)));
    vulns
}

fn scan_ray_first_two(board: &Board, start: Square, df: i8, dr: i8) -> (Option<Square>, Option<Square>) {
    let mut f = start.file() as i8 + df;
    let mut r = start.rank() as i8 + dr;
    let mut first = None;

    while (0..8).contains(&f) && (0..8).contains(&r) {
        let sq = Square::from_coords(File::new(f as u32), Rank::new(r as u32));
        if board.piece_at(sq).is_some() {
            if first.is_none() {
                first = Some(sq);
            } else {
                return (first, Some(sq));
            }
        }
        f += df;
        r += dr;
    }

    (first, None)
}

fn extract_pins(board: &Board) -> Vec<TacticalMotif> {
    const ORTHO_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const DIAG_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

    let occupied = board.occupied();
    let mut motifs = Vec::new();

    for attacker in [Color::White, Color::Black] {
        let defender = !attacker;
        let sliders = board.by_color(attacker) & (board.bishops() | board.rooks() | board.queens());

        for pinner_sq in sliders {
            let Some(pinner_role) = board.role_at(pinner_sq) else {
                continue;
            };
            let dirs: Vec<(i8, i8)> = match pinner_role {
                Role::Rook => ORTHO_DIRS.to_vec(),
                Role::Bishop => DIAG_DIRS.to_vec(),
                Role::Queen => ORTHO_DIRS.iter().chain(DIAG_DIRS.iter()).copied().collect(),
                _ => continue,
            };

            for (df, dr) in dirs {
                let (Some(first_sq), Some(second_sq)) = scan_ray_first_two(board, pinner_sq, df, dr)
                else {
                    continue;
                };
                if board.color_at(first_sq) != Some(defender)
                    || board.color_at(second_sq) != Some(defender)
                {
                    continue;
                }
                let (Some(first_role), Some(second_role)) =
                    (board.role_at(first_sq), board.role_at(second_sq))
                else {
                    continue;
                };
                if first_role == Role::King {
                    continue;
                }

                if second_role == Role::King {
                    motifs.push(TacticalMotif::AbsolutePin {
                        color: color_name(attacker).to_string(),
                        pinner_square: sq_name(pinner_sq),
                        pinner_piece: role_name(pinner_role).to_string(),
                        pinned_square: sq_name(first_sq),
                        pinned_piece: role_name(first_role).to_string(),
                        target_square: sq_name(second_sq),
                    });
                } else if matches!(second_role, Role::Queen | Role::Rook)
                    && piece_value(second_role) > piece_value(first_role)
                {
                    // Genuine relative pin: pinner is strictly cheaper than the back target,
                    // OR the back target is undefended (so capturing it wins material).
                    let target_undefended = board.attacks_to(second_sq, defender, occupied).is_empty();
                    if piece_value(pinner_role) < piece_value(second_role) || target_undefended {
                        motifs.push(TacticalMotif::RelativePin {
                            color: color_name(attacker).to_string(),
                            pinner_square: sq_name(pinner_sq),
                            pinner_piece: role_name(pinner_role).to_string(),
                            pinned_square: sq_name(first_sq),
                            pinned_piece: role_name(first_role).to_string(),
                            target_square: sq_name(second_sq),
                            target_piece: role_name(second_role).to_string(),
                        });
                    }
                }
            }
        }
    }

    motifs
}

fn extract_forks(board: &Board) -> Vec<TacticalMotif> {
    let occupied = board.occupied();
    let mut motifs = Vec::new();

    for attacker in [Color::White, Color::Black] {
        let defender = !attacker;
        let enemy_pieces = board.by_color(defender);

        for att_sq in board.by_color(attacker) {
            let Some(att_role) = board.role_at(att_sq) else {
                continue;
            };
            let att_val = piece_value(att_role);
            let attacked_enemies = board.attacks_from(att_sq) & enemy_pieces;
            if attacked_enemies.count() < 2 {
                continue;
            }

            let mut targets: Vec<Square> = Vec::new();
            let mut attacks_king = false;
            let mut non_pawn_valuable_targets = 0usize;

            for t_sq in attacked_enemies {
                let Some(t_role) = board.role_at(t_sq) else {
                    continue;
                };
                if t_role == Role::King {
                    attacks_king = true;
                    targets.push(t_sq);
                    continue;
                }
                if t_role == Role::Pawn {
                    continue;
                }

                let t_val = piece_value(t_role);
                let undefended = board.attacks_to(t_sq, defender, occupied).is_empty();
                let higher_value = att_role != Role::King && t_val > att_val;

                if undefended || higher_value {
                    non_pawn_valuable_targets += 1;
                    targets.push(t_sq);
                }
            }

            let is_fork = (attacks_king && non_pawn_valuable_targets >= 1)
                || (!attacks_king && non_pawn_valuable_targets >= 2);

            if is_fork {
                let mut target_squares: Vec<String> = targets.into_iter().map(sq_name).collect();
                target_squares.sort();
                motifs.push(TacticalMotif::Fork {
                    color: color_name(attacker).to_string(),
                    attacker_square: sq_name(att_sq),
                    attacker_piece: role_name(att_role).to_string(),
                    target_squares,
                });
            }
        }
    }

    motifs
}

fn extract_overloaded_defenders(board: &Board) -> Vec<TacticalMotif> {
    let occupied = board.occupied();
    let mut motifs = Vec::new();

    for color in [Color::White, Color::Black] {
        let mut sole_defenses: BTreeMap<Square, Vec<String>> = BTreeMap::new();

        for sq in board.by_color(color) {
            let Some(role) = board.role_at(sq) else {
                continue;
            };
            if role == Role::King {
                continue;
            }

            // Must be actively attacked by the opponent.
            if board.attacks_to(sq, !color, occupied).is_empty() {
                continue;
            }

            let defenders = board.attacks_to(sq, color, occupied);
            if defenders.count() == 1 {
                if let Some(def_sq) = defenders.first() {
                    sole_defenses.entry(def_sq).or_default().push(sq_name(sq));
                }
            }
        }

        for (def_sq, mut defended_squares) in sole_defenses {
            if defended_squares.len() >= 2 {
                if let Some(def_role) = board.role_at(def_sq) {
                    defended_squares.sort();
                    motifs.push(TacticalMotif::OverloadedDefender {
                        color: color_name(color).to_string(),
                        defender_square: sq_name(def_sq),
                        defender_piece: role_name(def_role).to_string(),
                        defended_squares,
                    });
                }
            }
        }
    }

    motifs
}

fn extract_tactical_motifs(board: &Board) -> Vec<TacticalMotif> {
    let mut motifs = Vec::new();
    motifs.extend(extract_pins(board));
    motifs.extend(extract_forks(board));
    motifs.extend(extract_overloaded_defenders(board));
    motifs
}

fn extract_king_safety_for_side(pos: &Chess, side: Color) -> KingSafetyFacts {
    let board = pos.board();
    let occupied = board.occupied();
    let allied_pawns = board.pawns() & board.by_color(side);
    let can_castle_kingside = pos.castles().has(side, CastlingSide::KingSide);
    let can_castle_queenside = pos.castles().has(side, CastlingSide::QueenSide);

    let Some(king_sq) = board.king_of(side) else {
        return KingSafetyFacts {
            king_square: String::new(),
            in_check: false,
            can_castle_kingside,
            can_castle_queenside,
            pawn_shield_count: 0,
            open_files_near_king: Vec::new(),
            ring_attackers_count: 0,
        };
    };

    let in_check = !board.attacks_to(king_sq, !side, occupied).is_empty();

    let kf = king_sq.file() as i8;
    let kr = king_sq.rank() as i8;
    let file_min = (kf - 1).max(0);
    let file_max = (kf + 1).min(7);

    // Pawn shield: allied pawns on the 3 files around the king, 1 or 2 ranks in front of it.
    let forward_dir: i8 = if side == Color::White { 1 } else { -1 };
    let mut pawn_shield_count = 0u32;
    for f in file_min..=file_max {
        for step in [1i8, 2i8] {
            let r = kr + forward_dir * step;
            if (0..8).contains(&r) {
                let sq = Square::from_coords(File::new(f as u32), Rank::new(r as u32));
                if allied_pawns.contains(sq) {
                    pawn_shield_count += 1;
                }
            }
        }
    }

    // Open files near king: files within ±1 of king with zero allied pawns.
    let mut open_files_near_king = Vec::new();
    for f in file_min..=file_max {
        let file = File::new(f as u32);
        let file_bb = Bitboard::from_file(file);
        if (file_bb & allied_pawns).is_empty() {
            open_files_near_king.push(file_letter(file).to_string());
        }
    }

    // Ring attackers: distinct opponent pieces attacking any square in the 3x3 ring around king.
    let ring = attacks::king_attacks(king_sq) | Bitboard::from_square(king_sq);
    let mut ring_attackers_count = 0u32;
    for opp_sq in board.by_color(!side) {
        if !(board.attacks_from(opp_sq) & ring).is_empty() {
            ring_attackers_count += 1;
        }
    }

    KingSafetyFacts {
        king_square: sq_name(king_sq),
        in_check,
        can_castle_kingside,
        can_castle_queenside,
        pawn_shield_count,
        open_files_near_king,
        ring_attackers_count,
    }
}

fn extract_pawn_structure_for_side(board: &Board, side: Color) -> PawnStructureFacts {
    let allied_pawns = board.pawns() & board.by_color(side);
    let enemy_pawns = board.pawns() & board.by_color(!side);

    let mut isolated_pawns = Vec::new();
    let mut doubled_pawns = Vec::new();
    let mut passed_pawns = Vec::new();

    for sq in allied_pawns {
        let f = sq.file() as i8;
        let r = sq.rank() as i8;
        let own_file_bb = Bitboard::from_file(sq.file());

        // Doubled: >= 2 allied pawns on the same file.
        if (own_file_bb & allied_pawns).count() >= 2 {
            doubled_pawns.push(sq_name(sq));
        }

        // Isolated: zero allied pawns on adjacent files.
        let mut adj_files = Bitboard::EMPTY;
        if f > 0 {
            adj_files |= Bitboard::from_file(File::new((f - 1) as u32));
        }
        if f < 7 {
            adj_files |= Bitboard::from_file(File::new((f + 1) as u32));
        }
        if (adj_files & allied_pawns).is_empty() {
            isolated_pawns.push(sq_name(sq));
        }

        // Passed: no enemy pawns ahead on same or adjacent files.
        let span_files = adj_files | own_file_bb;
        let mut front_ranks = Bitboard::EMPTY;
        match side {
            Color::White => {
                for ahead_r in (r + 1)..8 {
                    front_ranks |= Bitboard::from_rank(Rank::new(ahead_r as u32));
                }
            }
            Color::Black => {
                for ahead_r in 0..r {
                    front_ranks |= Bitboard::from_rank(Rank::new(ahead_r as u32));
                }
            }
        }
        if (span_files & front_ranks & enemy_pawns).is_empty() {
            passed_pawns.push(sq_name(sq));
        }
    }

    isolated_pawns.sort();
    doubled_pawns.sort();
    passed_pawns.sort();

    PawnStructureFacts {
        isolated_pawns,
        doubled_pawns,
        passed_pawns,
    }
}

fn extract_activity_for_side(board: &Board, side: Color) -> ActivityFacts {
    let occupied = board.occupied();
    let allied_pawns = board.pawns() & board.by_color(side);
    let enemy_pawns = board.pawns() & board.by_color(!side);
    let all_pawns = board.pawns();

    // Undeveloped minors still on their starting back-rank squares.
    let starting_minors: [(Square, Role); 4] = match side {
        Color::White => [
            (Square::B1, Role::Knight),
            (Square::C1, Role::Bishop),
            (Square::F1, Role::Bishop),
            (Square::G1, Role::Knight),
        ],
        Color::Black => [
            (Square::B8, Role::Knight),
            (Square::C8, Role::Bishop),
            (Square::F8, Role::Bishop),
            (Square::G8, Role::Knight),
        ],
    };
    let mut undeveloped_minors = Vec::new();
    for (sq, expected_role) in starting_minors {
        if board.color_at(sq) == Some(side) && board.role_at(sq) == Some(expected_role) {
            undeveloped_minors.push(sq_name(sq));
        }
    }
    undeveloped_minors.sort();

    // Rook file activity & 7th rank.
    let mut rooks_on_open_files = Vec::new();
    let mut rooks_on_semi_open_files = Vec::new();
    let mut rooks_on_seventh = Vec::new();
    let seventh_rank = if side == Color::White {
        Rank::Seventh
    } else {
        Rank::Second
    };

    for sq in board.rooks() & board.by_color(side) {
        let file_bb = Bitboard::from_file(sq.file());
        if (file_bb & all_pawns).is_empty() {
            rooks_on_open_files.push(sq_name(sq));
        } else if (file_bb & allied_pawns).is_empty() && !(file_bb & enemy_pawns).is_empty() {
            rooks_on_semi_open_files.push(sq_name(sq));
        }

        if sq.rank() == seventh_rank {
            rooks_on_seventh.push(sq_name(sq));
        }
    }
    rooks_on_open_files.sort();
    rooks_on_semi_open_files.sort();
    rooks_on_seventh.sort();

    // Center control: total attacks from `side` onto d4, d5, e4, e5.
    let center_squares = [Square::D4, Square::D5, Square::E4, Square::E5];
    let center_control_count: u32 = center_squares
        .iter()
        .map(|&sq| board.attacks_to(sq, side, occupied).count() as u32)
        .sum();

    ActivityFacts {
        undeveloped_minors,
        rooks_on_open_files,
        rooks_on_semi_open_files,
        rooks_on_seventh,
        center_control_count,
    }
}

/// Extracts complete deterministic chess facts from a parsed `shakmaty::Chess` position.
pub fn extract_position_facts_from_chess(pos: &Chess, castling_mode: CastlingMode) -> PositionFacts {
    let board = pos.board();
    let fen = Fen::from_position(pos, shakmaty::EnPassantMode::Legal).to_string();
    let _ = castling_mode;

    PositionFacts {
        fen,
        material: extract_material(board),
        vulnerabilities: extract_vulnerabilities(board),
        tactical_motifs: extract_tactical_motifs(board),
        king_safety: SideKingSafety {
            white: extract_king_safety_for_side(pos, Color::White),
            black: extract_king_safety_for_side(pos, Color::Black),
        },
        pawn_structure: SidePawnStructure {
            white: extract_pawn_structure_for_side(board, Color::White),
            black: extract_pawn_structure_for_side(board, Color::Black),
        },
        activity: SideActivity {
            white: extract_activity_for_side(board, Color::White),
            black: extract_activity_for_side(board, Color::Black),
        },
    }
}

/// Extracts complete deterministic chess facts from a FEN string.
#[allow(dead_code)]
pub fn extract_position_facts(fen_str: &str) -> Result<PositionFacts, Error> {
    let (pos, mode) = parse_position(fen_str)?;
    Ok(extract_position_facts_from_chess(&pos, mode))
}

// ---------------------------------------------------------------------------
// Step 2: Move comparison, PV simulation, factual deltas & Socratic hints
// ---------------------------------------------------------------------------

fn simulate_pv(
    pos_before: &Chess,
    best_pv_uci: &[String],
    fallback_best_uci: Option<&str>,
) -> Option<PvOutcomeFacts> {
    let mut uci_list: Vec<&str> = best_pv_uci
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .take(MAX_PV_PLIES)
        .collect();

    if uci_list.is_empty() {
        if let Some(best) = fallback_best_uci.map(str::trim).filter(|s| !s.is_empty()) {
            uci_list.push(best);
        }
    }
    if uci_list.is_empty() {
        return None;
    }

    let mover = pos_before.turn();
    let start_mat = material_for_color(&extract_material(pos_before.board()), mover);

    let mut sim_pos = pos_before.clone();
    let mut pv_san = Vec::with_capacity(uci_list.len());
    let mut captures = Vec::new();
    let mut checks_count = 0u32;

    for token in uci_list {
        let Ok(uci) = UciMove::from_ascii(token.as_bytes()) else {
            break;
        };
        let Ok(mv) = uci.to_move(&sim_pos) else {
            break;
        };
        let is_capture = mv.is_capture();
        let san = SanPlus::from_move(sim_pos.clone(), mv).to_string();
        sim_pos.play_unchecked(mv);

        if is_capture {
            captures.push(san.clone());
        }
        if sim_pos.is_check() {
            checks_count += 1;
        }
        pv_san.push(san);
    }

    if pv_san.is_empty() {
        return None;
    }

    let end_mat = material_for_color(&extract_material(sim_pos.board()), mover);
    let ends_in_checkmate = sim_pos.is_checkmate() && sim_pos.turn() != mover;

    Some(PvOutcomeFacts {
        pv_san,
        material_delta_for_mover: end_mat - start_mat,
        ends_in_checkmate,
        captures,
        checks_count,
    })
}

fn vuln_severity_rank(status: &str) -> u8 {
    match status {
        "undefended" => 3,
        "under_attack_by_lesser" => 2,
        "outnumbered" => 1,
        _ => 0,
    }
}

fn motif_key(m: &TacticalMotif) -> String {
    match m {
        TacticalMotif::AbsolutePin {
            color,
            pinner_square,
            pinned_square,
            target_square,
            ..
        } => format!("apin:{color}:{pinner_square}:{pinned_square}:{target_square}"),
        TacticalMotif::RelativePin {
            color,
            pinner_square,
            pinned_square,
            target_square,
            ..
        } => format!("rpin:{color}:{pinner_square}:{pinned_square}:{target_square}"),
        TacticalMotif::Fork {
            color,
            attacker_square,
            target_squares,
            ..
        } => format!("fork:{color}:{attacker_square}:{}", target_squares.join(",")),
        TacticalMotif::OverloadedDefender {
            color,
            defender_square,
            defended_squares,
            ..
        } => format!(
            "overload:{color}:{defender_square}:{}",
            defended_squares.join(",")
        ),
    }
}

fn motif_squares(m: &TacticalMotif) -> Vec<String> {
    match m {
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
        } => vec![
            pinned_square.clone(),
            pinner_square.clone(),
            target_square.clone(),
        ],
        TacticalMotif::Fork {
            attacker_square,
            target_squares,
            ..
        } => {
            let mut sqs = vec![attacker_square.clone()];
            sqs.extend(target_squares.iter().cloned());
            sqs
        }
        TacticalMotif::OverloadedDefender {
            defender_square,
            defended_squares,
            ..
        } => {
            let mut sqs = vec![defender_square.clone()];
            sqs.extend(defended_squares.iter().cloned());
            sqs
        }
    }
}

fn describe_motif(m: &TacticalMotif) -> String {
    match m {
        TacticalMotif::AbsolutePin {
            pinner_piece,
            pinner_square,
            pinned_piece,
            pinned_square,
            target_square,
            ..
        } => format!(
            "{pinner_piece} on {pinner_square} pins {pinned_piece} on {pinned_square} to king on {target_square}"
        ),
        TacticalMotif::RelativePin {
            pinner_piece,
            pinner_square,
            pinned_piece,
            pinned_square,
            target_piece,
            target_square,
            ..
        } => format!(
            "{pinner_piece} on {pinner_square} pins {pinned_piece} on {pinned_square} to {target_piece} on {target_square}"
        ),
        TacticalMotif::Fork {
            attacker_piece,
            attacker_square,
            target_squares,
            ..
        } => format!(
            "{attacker_piece} on {attacker_square} forks {}",
            target_squares.join(" and ")
        ),
        TacticalMotif::OverloadedDefender {
            defender_piece,
            defender_square,
            defended_squares,
            ..
        } => format!(
            "{defender_piece} on {defender_square} is overloaded defending {}",
            defended_squares.join(" and ")
        ),
    }
}

fn describe_vuln_status(v: &PieceVulnerability) -> String {
    let att_list = v.attackers.join(", ");
    match v.status.as_str() {
        "undefended" => format!(
            "{} on {} undefended (attacked by {att_list})",
            v.piece, v.square
        ),
        "under_attack_by_lesser" => format!(
            "{} on {} attacked by lesser piece ({att_list})",
            v.piece, v.square
        ),
        "outnumbered" => format!(
            "{} on {} outnumbered ({} attackers vs {} defenders)",
            v.piece,
            v.square,
            v.attackers.len(),
            v.defenders.len()
        ),
        _ => format!("{} on {} vulnerable", v.piece, v.square),
    }
}

fn dedup_squares(sqs: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for s in sqs {
        if !s.is_empty() && seen.insert(s.clone()) {
            out.push(s);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compute_deltas(
    mover: Color,
    before: &PositionFacts,
    after_played: Option<&PositionFacts>,
    after_best: Option<&PositionFacts>,
    played_move: Option<&Move>,
    best_move: Option<&Move>,
    best_san: Option<&str>,
    pv_outcome: Option<&PvOutcomeFacts>,
    input: &ConceptExtractInput,
) -> Vec<ConceptDelta> {
    let mut deltas = Vec::new();
    let mover_str = color_name(mover);
    let opp_str = color_name(!mover);
    let played_equals_best = played_move.is_some() && played_move == best_move;

    let before_mover_vulns: BTreeMap<&str, &PieceVulnerability> = before
        .vulnerabilities
        .iter()
        .filter(|v| v.color == mover_str)
        .map(|v| (v.square.as_str(), v))
        .collect();
    let before_opp_vulns: BTreeMap<&str, &PieceVulnerability> = before
        .vulnerabilities
        .iter()
        .filter(|v| v.color == opp_str)
        .map(|v| (v.square.as_str(), v))
        .collect();

    // 1a. Newly vulnerable mover pieces created by played_uci.
    if let (Some(ap), Some(pm)) = (after_played, played_move) {
        let moved_to = sq_name(pm.to());
        for v in ap.vulnerabilities.iter().filter(|v| v.color == mover_str) {
            // Skip mere pawn vulnerabilities unless it's undefended and nothing more severe exists;
            // actually keep non-pawn pieces + undefended pawns that were just moved/exposed.
            let prev = before_mover_vulns.get(v.square.as_str());
            let newly_exposed = match prev {
                None => true,
                Some(prev_v) => {
                    v.square == moved_to
                        || vuln_severity_rank(&v.status) > vuln_severity_rank(&prev_v.status)
                }
            };
            if newly_exposed && (v.piece != "pawn" || v.status == "undefended") {
                let mut sqs = vec![v.square.clone()];
                sqs.extend(v.attackers.iter().cloned());
                deltas.push(ConceptDelta {
                    code: "new_vulnerable_piece".to_string(),
                    category: "tactics".to_string(),
                    polarity: "blunder_consequence".to_string(),
                    squares: dedup_squares(sqs),
                    fact: format!("Played move leaves {}", describe_vuln_status(v)),
                });
            }
        }
    }

    // 1b. Existing mover vulnerability neutralized by best_uci (prophylaxis / defense).
    if let (Some(ab), Some(bm)) = (after_best, best_move) {
        if !played_equals_best {
            let best_mover_vulns: BTreeMap<&str, &PieceVulnerability> = ab
                .vulnerabilities
                .iter()
                .filter(|v| v.color == mover_str)
                .map(|v| (v.square.as_str(), v))
                .collect();
            let played_mover_vulns: BTreeSet<&str> = after_played
                .map(|ap| {
                    ap.vulnerabilities
                        .iter()
                        .filter(|v| v.color == mover_str)
                        .map(|v| v.square.as_str())
                        .collect()
                })
                .unwrap_or_default();

            let best_from = bm.from().map(sq_name);
            let best_to = sq_name(bm.to());

            for (&sq, bv) in &before_mover_vulns {
                if bv.piece == "pawn" {
                    continue;
                }
                let still_vuln_after_played = after_played.is_none()
                    || (played_move.and_then(|m| m.from()).map(sq_name).as_deref() != Some(sq)
                        && played_mover_vulns.contains(sq));
                if !still_vuln_after_played {
                    continue;
                }
                let fixed_by_best = if best_from.as_deref() == Some(sq) {
                    !best_mover_vulns.contains_key(best_to.as_str())
                } else {
                    !best_mover_vulns.contains_key(sq)
                };
                if fixed_by_best {
                    let move_label = best_san.unwrap_or("the best move");
                    deltas.push(ConceptDelta {
                        code: "threat_neutralized_by_best".to_string(),
                        category: "tactics".to_string(),
                        polarity: "best_move_benefit".to_string(),
                        squares: dedup_squares(vec![sq.to_string(), best_to.clone()]),
                        fact: format!(
                            "Best move {move_label} neutralizes the threat against {} on {sq}",
                            bv.piece
                        ),
                    });
                }
            }
        }
    }

    // 1c. New opponent non-pawn target created by best_uci.
    if let Some(ab) = after_best {
        if !played_equals_best {
            let played_opp_vulns: BTreeSet<&str> = after_played
                .map(|ap| {
                    ap.vulnerabilities
                        .iter()
                        .filter(|v| v.color == opp_str)
                        .map(|v| v.square.as_str())
                        .collect()
                })
                .unwrap_or_default();

            for v in ab
                .vulnerabilities
                .iter()
                .filter(|v| v.color == opp_str && v.piece != "pawn")
            {
                if !before_opp_vulns.contains_key(v.square.as_str())
                    && !played_opp_vulns.contains(v.square.as_str())
                {
                    let mut sqs = vec![v.square.clone()];
                    sqs.extend(v.attackers.iter().cloned());
                    deltas.push(ConceptDelta {
                        code: "best_creates_target".to_string(),
                        category: "tactics".to_string(),
                        polarity: "missed_opportunity".to_string(),
                        squares: dedup_squares(sqs),
                        fact: format!(
                            "Best move {} creates a target: opponent {}",
                            best_san.unwrap_or("line"),
                            describe_vuln_status(v)
                        ),
                    });
                }
            }
        }
    }

    // 2. Tactical motifs (pins, forks, overloaded defenders).
    let before_motif_keys: BTreeSet<String> = before.tactical_motifs.iter().map(motif_key).collect();

    if let Some(ap) = after_played {
        for m in &ap.tactical_motifs {
            let key = motif_key(m);
            if before_motif_keys.contains(&key) {
                continue;
            }
            let hurts_mover = match m {
                TacticalMotif::AbsolutePin { color, .. }
                | TacticalMotif::RelativePin { color, .. }
                | TacticalMotif::Fork { color, .. } => color == opp_str,
                TacticalMotif::OverloadedDefender { color, .. } => color == mover_str,
            };
            if hurts_mover {
                let code = match m {
                    TacticalMotif::AbsolutePin { .. } => "allows_absolute_pin",
                    TacticalMotif::RelativePin { .. } => "allows_relative_pin",
                    TacticalMotif::Fork { .. } => "allows_fork",
                    TacticalMotif::OverloadedDefender { .. } => "creates_overloaded_defender",
                };
                deltas.push(ConceptDelta {
                    code: code.to_string(),
                    category: "tactics".to_string(),
                    polarity: "blunder_consequence".to_string(),
                    squares: dedup_squares(motif_squares(m)),
                    fact: format!("Played move allows tactical motif: {}", describe_motif(m)),
                });
            }
        }
    }

    if let Some(ab) = after_best {
        if !played_equals_best {
            let played_motif_keys: BTreeSet<String> = after_played
                .map(|ap| ap.tactical_motifs.iter().map(motif_key).collect())
                .unwrap_or_default();

            for m in &ab.tactical_motifs {
                let key = motif_key(m);
                if before_motif_keys.contains(&key) || played_motif_keys.contains(&key) {
                    continue;
                }
                let helps_mover = match m {
                    TacticalMotif::AbsolutePin { color, .. }
                    | TacticalMotif::RelativePin { color, .. }
                    | TacticalMotif::Fork { color, .. } => color == mover_str,
                    TacticalMotif::OverloadedDefender { color, .. } => color == opp_str,
                };
                if helps_mover {
                    let code = match m {
                        TacticalMotif::AbsolutePin { .. } => "best_creates_absolute_pin",
                        TacticalMotif::RelativePin { .. } => "best_creates_relative_pin",
                        TacticalMotif::Fork { .. } => "best_creates_fork",
                        TacticalMotif::OverloadedDefender { .. } => "best_overloads_defender",
                    };
                    deltas.push(ConceptDelta {
                        code: code.to_string(),
                        category: "tactics".to_string(),
                        polarity: "missed_opportunity".to_string(),
                        squares: dedup_squares(motif_squares(m)),
                        fact: format!(
                            "Best move {} creates motif: {}",
                            best_san.unwrap_or("line"),
                            describe_motif(m)
                        ),
                    });
                }
            }
        }
    }

    // 3. King safety deltas.
    let ks_before = before.king_safety.for_color(mover);
    let opp_ks_before = before.king_safety.for_color(!mover);

    if let (Some(eb), Some(ea)) = (input.eval_before_cp, input.eval_after_cp) {
        if eb > -900 && ea <= -950 {
            deltas.push(ConceptDelta {
                code: "played_allows_mate".to_string(),
                category: "king_safety".to_string(),
                polarity: "blunder_consequence".to_string(),
                squares: dedup_squares(vec![ks_before.king_square.clone()]),
                fact: format!(
                    "Played move exposes king on {} to a forced checkmate",
                    ks_before.king_square
                ),
            });
        }
    }

    if let Some(ap) = after_played {
        let ks_played = ap.king_safety.for_color(mover);
        let ks_best = after_best.map(|ab| ab.king_safety.for_color(mover));

        if ks_played.pawn_shield_count < ks_before.pawn_shield_count
            && ks_best.is_none_or(|kb| ks_played.pawn_shield_count < kb.pawn_shield_count)
        {
            let mut sqs = vec![ks_played.king_square.clone()];
            if let Some(pm) = played_move {
                if let Some(from) = pm.from() {
                    sqs.push(sq_name(from));
                }
                sqs.push(sq_name(pm.to()));
            }
            deltas.push(ConceptDelta {
                code: "king_shield_weakened".to_string(),
                category: "king_safety".to_string(),
                polarity: "blunder_consequence".to_string(),
                squares: dedup_squares(sqs),
                fact: format!(
                    "Played move weakens pawn shield around king on {} ({} -> {} shield pawns)",
                    ks_played.king_square, ks_before.pawn_shield_count, ks_played.pawn_shield_count
                ),
            });
        }

        let before_open: BTreeSet<&str> = ks_before
            .open_files_near_king
            .iter()
            .map(String::as_str)
            .collect();
        let best_open: BTreeSet<&str> = ks_best
            .map(|kb| kb.open_files_near_king.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let newly_opened: Vec<&str> = ks_played
            .open_files_near_king
            .iter()
            .map(String::as_str)
            .filter(|f| !before_open.contains(f) && !best_open.contains(f))
            .collect();
        if !newly_opened.is_empty() {
            deltas.push(ConceptDelta {
                code: "king_file_opened".to_string(),
                category: "king_safety".to_string(),
                polarity: "blunder_consequence".to_string(),
                squares: dedup_squares(vec![ks_played.king_square.clone()]),
                fact: format!(
                    "Played move opens file(s) {} near king on {}",
                    newly_opened.join(", "),
                    ks_played.king_square
                ),
            });
        }

        if ks_played.ring_attackers_count > ks_before.ring_attackers_count
            && ks_best.is_none_or(|kb| ks_played.ring_attackers_count > kb.ring_attackers_count)
        {
            deltas.push(ConceptDelta {
                code: "king_ring_pressure_increased".to_string(),
                category: "king_safety".to_string(),
                polarity: "blunder_consequence".to_string(),
                squares: dedup_squares(vec![ks_played.king_square.clone()]),
                fact: format!(
                    "Played move increases attackers on king ring around {} ({} -> {})",
                    ks_played.king_square,
                    ks_before.ring_attackers_count,
                    ks_played.ring_attackers_count
                ),
            });
        }
    }

    if let (Some(ab), Some(bm)) = (after_best, best_move) {
        if !played_equals_best {
            let ks_best = ab.king_safety.for_color(mover);
            let opp_ks_best = ab.king_safety.for_color(!mover);
            let opp_ks_played_ring = after_played
                .map(|ap| ap.king_safety.for_color(!mover).ring_attackers_count)
                .unwrap_or(opp_ks_before.ring_attackers_count);

            if bm.is_castle() && played_move.is_none_or(|pm| !pm.is_castle()) {
                deltas.push(ConceptDelta {
                    code: "best_castles_king".to_string(),
                    category: "king_safety".to_string(),
                    polarity: "best_move_benefit".to_string(),
                    squares: dedup_squares(vec![ks_best.king_square.clone()]),
                    fact: format!(
                        "Best move {} castles the king to safety on {}",
                        best_san.unwrap_or("castling"),
                        ks_best.king_square
                    ),
                });
            } else if ks_best.ring_attackers_count < ks_before.ring_attackers_count {
                deltas.push(ConceptDelta {
                    code: "best_reduces_king_pressure".to_string(),
                    category: "king_safety".to_string(),
                    polarity: "best_move_benefit".to_string(),
                    squares: dedup_squares(vec![ks_best.king_square.clone()]),
                    fact: format!(
                        "Best move {} reduces attackers on king ring around {} ({} -> {})",
                        best_san.unwrap_or("line"),
                        ks_best.king_square,
                        ks_before.ring_attackers_count,
                        ks_best.ring_attackers_count
                    ),
                });
            }

            if opp_ks_best.ring_attackers_count > opp_ks_before.ring_attackers_count
                && opp_ks_best.ring_attackers_count > opp_ks_played_ring
            {
                deltas.push(ConceptDelta {
                    code: "best_attacks_enemy_king".to_string(),
                    category: "king_safety".to_string(),
                    polarity: "missed_opportunity".to_string(),
                    squares: dedup_squares(vec![
                        opp_ks_best.king_square.clone(),
                        sq_name(bm.to()),
                    ]),
                    fact: format!(
                        "Best move {} increases attacking pressure on opponent king ring around {} ({} -> {})",
                        best_san.unwrap_or("line"),
                        opp_ks_best.king_square,
                        opp_ks_before.ring_attackers_count,
                        opp_ks_best.ring_attackers_count
                    ),
                });
            }
        }
    }

    // 4. Pawn structure deltas.
    let ps_before = before.pawn_structure.for_color(mover);
    if let Some(ap) = after_played {
        let ps_played = ap.pawn_structure.for_color(mover);
        let ps_best = after_best.map(|ab| ab.pawn_structure.for_color(mover));

        if ps_played.isolated_pawns.len() > ps_before.isolated_pawns.len()
            && ps_best.is_none_or(|pb| ps_played.isolated_pawns.len() > pb.isolated_pawns.len())
        {
            let before_set: BTreeSet<&str> =
                ps_before.isolated_pawns.iter().map(String::as_str).collect();
            let new_iso: Vec<String> = ps_played
                .isolated_pawns
                .iter()
                .filter(|s| !before_set.contains(s.as_str()))
                .cloned()
                .collect();
            if !new_iso.is_empty() {
                deltas.push(ConceptDelta {
                    code: "structure_weakened_isolated".to_string(),
                    category: "structure".to_string(),
                    polarity: "blunder_consequence".to_string(),
                    squares: new_iso.clone(),
                    fact: format!("Played move creates isolated pawn(s) on {}", new_iso.join(", ")),
                });
            }
        }

        if ps_played.doubled_pawns.len() > ps_before.doubled_pawns.len()
            && ps_best.is_none_or(|pb| ps_played.doubled_pawns.len() > pb.doubled_pawns.len())
        {
            let before_set: BTreeSet<&str> =
                ps_before.doubled_pawns.iter().map(String::as_str).collect();
            let new_dbl: Vec<String> = ps_played
                .doubled_pawns
                .iter()
                .filter(|s| !before_set.contains(s.as_str()))
                .cloned()
                .collect();
            if !new_dbl.is_empty() {
                deltas.push(ConceptDelta {
                    code: "structure_weakened_doubled".to_string(),
                    category: "structure".to_string(),
                    polarity: "blunder_consequence".to_string(),
                    squares: new_dbl.clone(),
                    fact: format!("Played move creates doubled pawns on {}", new_dbl.join(", ")),
                });
            }
        }
    }

    if let Some(ab) = after_best {
        if !played_equals_best {
            let ps_best = ab.pawn_structure.for_color(mover);
            let before_passed: BTreeSet<&str> =
                ps_before.passed_pawns.iter().map(String::as_str).collect();
            let played_passed: BTreeSet<&str> = after_played
                .map(|ap| {
                    ap.pawn_structure
                        .for_color(mover)
                        .passed_pawns
                        .iter()
                        .map(String::as_str)
                        .collect()
                })
                .unwrap_or_default();
            let new_passed: Vec<String> = ps_best
                .passed_pawns
                .iter()
                .filter(|s| {
                    !before_passed.contains(s.as_str()) && !played_passed.contains(s.as_str())
                })
                .cloned()
                .collect();
            if !new_passed.is_empty() {
                deltas.push(ConceptDelta {
                    code: "best_creates_passed_pawn".to_string(),
                    category: "structure".to_string(),
                    polarity: "missed_opportunity".to_string(),
                    squares: new_passed.clone(),
                    fact: format!(
                        "Best move {} creates passed pawn(s) on {}",
                        best_san.unwrap_or("line"),
                        new_passed.join(", ")
                    ),
                });
            }
        }
    }

    // 5. Development & piece activity deltas.
    let act_before = before.activity.for_color(mover);
    if let (Some(ab), Some(bm)) = (after_best, best_move) {
        if !played_equals_best {
            let act_best = ab.activity.for_color(mover);
            let act_played = after_played.map(|ap| ap.activity.for_color(mover));

            if act_best.undeveloped_minors.len() < act_before.undeveloped_minors.len()
                && act_played.is_none_or(|ap| {
                    ap.undeveloped_minors.len() >= act_before.undeveloped_minors.len()
                })
            {
                let mut sqs = Vec::new();
                if let Some(from) = bm.from() {
                    sqs.push(sq_name(from));
                }
                sqs.push(sq_name(bm.to()));
                deltas.push(ConceptDelta {
                    code: "best_develops_minor".to_string(),
                    category: "activity".to_string(),
                    polarity: "best_move_benefit".to_string(),
                    squares: dedup_squares(sqs),
                    fact: format!(
                        "Best move {} develops a minor piece ({} -> {} undeveloped minors)",
                        best_san.unwrap_or("line"),
                        act_before.undeveloped_minors.len(),
                        act_best.undeveloped_minors.len()
                    ),
                });
            }

            // New rook on 7th rank or open/semi-open file.
            let new_seventh: Vec<String> = act_best
                .rooks_on_seventh
                .iter()
                .filter(|sq| {
                    !act_before.rooks_on_seventh.contains(sq)
                        && act_played.is_none_or(|ap| !ap.rooks_on_seventh.contains(sq))
                })
                .cloned()
                .collect();
            if !new_seventh.is_empty() {
                deltas.push(ConceptDelta {
                    code: "best_rook_to_seventh".to_string(),
                    category: "activity".to_string(),
                    polarity: "best_move_benefit".to_string(),
                    squares: new_seventh.clone(),
                    fact: format!(
                        "Best move {} places a rook on the 7th rank ({})",
                        best_san.unwrap_or("line"),
                        new_seventh.join(", ")
                    ),
                });
            } else {
                let new_open_rook: Vec<String> = act_best
                    .rooks_on_open_files
                    .iter()
                    .filter(|sq| {
                        !act_before.rooks_on_open_files.contains(sq)
                            && act_played.is_none_or(|ap| !ap.rooks_on_open_files.contains(sq))
                    })
                    .cloned()
                    .collect();
                if !new_open_rook.is_empty() {
                    deltas.push(ConceptDelta {
                        code: "best_rook_open_file".to_string(),
                        category: "activity".to_string(),
                        polarity: "best_move_benefit".to_string(),
                        squares: new_open_rook.clone(),
                        fact: format!(
                            "Best move {} activates a rook on an open file ({})",
                            best_san.unwrap_or("line"),
                            new_open_rook.join(", ")
                        ),
                    });
                }
            }
        }
    }

    // 6. Material gain or forced checkmate in PV outcome.
    if let Some(pv) = pv_outcome {
        if !played_equals_best {
            let mut key_squares = Vec::new();
            if let Some(bm) = best_move {
                key_squares.push(sq_name(bm.to()));
            }
            if pv.ends_in_checkmate {
                deltas.push(ConceptDelta {
                    code: "best_forces_checkmate".to_string(),
                    category: "material".to_string(),
                    polarity: "missed_opportunity".to_string(),
                    squares: dedup_squares(key_squares),
                    fact: format!("Best line forces checkmate via {}", pv.pv_san.join(" ")),
                });
            } else if pv.material_delta_for_mover >= 2 {
                let via = best_san
                    .or_else(|| pv.pv_san.first().map(String::as_str))
                    .unwrap_or("best line");
                deltas.push(ConceptDelta {
                    code: "best_wins_material".to_string(),
                    category: "material".to_string(),
                    polarity: "missed_opportunity".to_string(),
                    squares: dedup_squares(key_squares),
                    fact: format!(
                        "Best line wins +{} material via {via}",
                        pv.material_delta_for_mover
                    ),
                });
            }
        }
    }

    deltas
}

fn delta_priority(d: &ConceptDelta) -> u32 {
    match d.code.as_str() {
        "played_allows_mate" => 100,
        "best_forces_checkmate" => 95,
        "new_vulnerable_piece" => 90,
        "allows_fork" | "allows_absolute_pin" | "creates_overloaded_defender" => 85,
        "best_creates_fork" | "best_creates_absolute_pin" | "best_overloads_defender" => 82,
        "best_wins_material" => 80,
        "threat_neutralized_by_best" => 78,
        "allows_relative_pin" | "best_creates_relative_pin" => 72,
        "king_shield_weakened" | "king_file_opened" | "king_ring_pressure_increased" => 70,
        "best_creates_target" | "best_attacks_enemy_king" => 65,
        "best_castles_king" | "best_reduces_king_pressure" => 60,
        "best_creates_passed_pawn" | "structure_weakened_isolated" | "structure_weakened_doubled" => 55,
        "best_rook_to_seventh" | "best_rook_open_file" | "best_develops_minor" => 50,
        _ => 30,
    }
}

fn pick_primary_theme(deltas: &[ConceptDelta], tags: &[String], phase: &str) -> &'static str {
    if let Some(top) = deltas.iter().max_by_key(|d| delta_priority(d)) {
        return match top.code.as_str() {
            "played_allows_mate" | "best_forces_checkmate" => "checkmate_threat",
            "new_vulnerable_piece" => "piece_safety",
            "threat_neutralized_by_best" => "prophylaxis",
            "allows_fork"
            | "allows_absolute_pin"
            | "allows_relative_pin"
            | "creates_overloaded_defender"
            | "best_creates_fork"
            | "best_creates_absolute_pin"
            | "best_creates_relative_pin"
            | "best_overloads_defender"
            | "best_creates_target"
            | "best_wins_material" => "tactics",
            "king_shield_weakened"
            | "king_file_opened"
            | "king_ring_pressure_increased"
            | "best_castles_king"
            | "best_reduces_king_pressure"
            | "best_attacks_enemy_king" => "king_safety",
            "structure_weakened_isolated"
            | "structure_weakened_doubled"
            | "best_creates_passed_pawn" => "pawn_structure",
            _ => "piece_activity",
        };
    }

    for tag in tags {
        match tag.as_str() {
            "hanging_piece" => return "piece_safety",
            "allowed_mate" | "missed_mate" => return "checkmate_threat",
            "missed_tactic" | "bad_trade" => return "tactics",
            "prophylaxis_failure" => return "prophylaxis",
            t if t.starts_with("endgame_") => return "endgame_technique",
            _ => {}
        }
    }

    if phase == "endgame" {
        "endgame_technique"
    } else if phase == "opening" {
        "development"
    } else {
        "positional_plan"
    }
}

fn level1_seed_for_theme(theme: &str) -> &'static str {
    match theme {
        "checkmate_threat" => {
            "Examine king safety and direct mating nets before choosing a move."
        }
        "piece_safety" => {
            "Audit the safety and defense of every piece before committing to your move."
        }
        "prophylaxis" => {
            "Pause to identify your opponent's most concrete threat before advancing your own plan."
        }
        "tactics" => {
            "Scan for forcing tactical motifs such as undefended targets, pins, forks, or overloaded defenders."
        }
        "king_safety" => {
            "Assess how your move affects king shelter, open lines, and attacking pressure near the king."
        }
        "pawn_structure" => {
            "Evaluate the long-term pawn structure consequences (weak pawns or passed-pawn potential)."
        }
        "endgame_technique" => {
            "In the endgame, prioritize king activity, pawn structure, and accurate calculation of piece placement."
        }
        "development" => {
            "Focus on harmonious development, central influence, and getting the king safe."
        }
        _ => "Compare candidate moves by piece activity, coordination, and opponent counterplay.",
    }
}

fn choose_level2_focus_squares(
    mover: Color,
    before: &PositionFacts,
    deltas: &[ConceptDelta],
    best_move: Option<&Move>,
) -> Vec<String> {
    let best_endpoints = best_move.and_then(uci_endpoints);
    let mut ranked: Vec<&ConceptDelta> = deltas.iter().collect();
    ranked.sort_by(|a, b| delta_priority(b).cmp(&delta_priority(a)));

    for d in ranked {
        if d.squares.is_empty() {
            continue;
        }
        // Anti-spoiler rule: never highlight the exact pair (best_from, best_to) together.
        let mut candidate = d.squares.clone();
        if let Some((ref bf, ref bt)) = best_endpoints {
            if candidate.contains(bf) && candidate.contains(bt) {
                candidate.retain(|s| s != bt);
            }
        }
        if !candidate.is_empty() {
            candidate.truncate(3);
            return candidate;
        }
    }

    // Fallback: inspect vulnerable pieces or motifs already present in `before`.
    let mover_str = color_name(mover);
    let before_targets: Vec<String> = before
        .vulnerabilities
        .iter()
        .filter(|v| v.piece != "pawn")
        .map(|v| v.square.clone())
        .take(2)
        .collect();
    if !before_targets.is_empty() {
        return dedup_squares(before_targets);
    }

    if let Some(first_motif) = before.tactical_motifs.first() {
        let sqs = motif_squares(first_motif);
        if !sqs.is_empty() {
            return sqs.into_iter().take(2).collect();
        }
    }

    // Final non-spoiler fallback when best_move is known: highlight ONLY the origin square of
    // the piece that should act (never revealing the destination).
    if let Some((bf, _)) = best_endpoints {
        return vec![bf];
    }

    // Free position fallback: highlight mover's king if king safety has open files or pressure.
    let ks = before.king_safety.for_color(mover);
    if !ks.king_square.is_empty() && (ks.ring_attackers_count > 0 || !ks.open_files_near_king.is_empty()) {
        return vec![ks.king_square.clone()];
    }
    let _ = mover_str;
    Vec::new()
}

fn build_socratic_hints(
    mover: Color,
    phase: &str,
    before: &PositionFacts,
    deltas: &[ConceptDelta],
    played_move: Option<&Move>,
    best_move: Option<&Move>,
    played_san: Option<&str>,
    best_san: Option<&str>,
    pv_outcome: Option<&PvOutcomeFacts>,
    tags: &[String],
) -> Vec<SocraticHint> {
    let theme = pick_primary_theme(deltas, tags, phase);
    let mut hints = Vec::new();

    // Level 1: Strictly thematic orientation — zero squares, zero arrows.
    hints.push(SocraticHint {
        level: 1,
        theme: theme.to_string(),
        prompt_seed: level1_seed_for_theme(theme).to_string(),
        highlight_squares: Vec::new(),
        arrows: Vec::new(),
    });

    let focus_squares = choose_level2_focus_squares(mover, before, deltas, best_move);

    // If best_move is NOT known (free position observation mode), return 1–2 observation hints.
    let Some(bm) = best_move else {
        if !focus_squares.is_empty() {
            hints.push(SocraticHint {
                level: 2,
                theme: theme.to_string(),
                prompt_seed: format!(
                    "Focus your attention on the key zone/piece(s) at {}.",
                    focus_squares.join(", ")
                ),
                highlight_squares: focus_squares,
                arrows: Vec::new(),
            });
        }
        return hints;
    };

    // Level 2: Visual focus WITHOUT spoiling the full best move arrow.
    let top_delta = deltas.iter().max_by_key(|d| delta_priority(d));
    let level2_seed = match top_delta {
        Some(d) if d.polarity == "blunder_consequence" => format!(
            "Look closely at the highlighted area ({}) and check what goes wrong after your candidate move.",
            focus_squares.join(", ")
        ),
        Some(_) => format!(
            "Inspect the piece or target around {} — there is a concrete way to improve your position here.",
            focus_squares.join(", ")
        ),
        None => format!(
            "Focus on the piece at {} and look for its most active or precise move.",
            focus_squares.join(", ")
        ),
    };
    hints.push(SocraticHint {
        level: 2,
        theme: theme.to_string(),
        prompt_seed: level2_seed,
        highlight_squares: focus_squares.clone(),
        arrows: Vec::new(),
    });

    // Level 3: Full plan & move revelation with best_uci green arrow (+ red played_uci arrow).
    let mut arrows = Vec::new();
    if let Some((from, to)) = uci_endpoints(bm) {
        arrows.push(HintArrow {
            from,
            to,
            color: "green".to_string(),
        });
    }
    if let Some(pm) = played_move {
        if pm != bm {
            if let Some((from, to)) = uci_endpoints(pm) {
                arrows.push(HintArrow {
                    from,
                    to,
                    color: "red".to_string(),
                });
            }
        }
    }

    let best_label = best_san.unwrap_or("the best move");
    let mut summary_parts = Vec::new();
    if let Some(ps) = played_san {
        if best_san != Some(ps) {
            summary_parts.push(format!("Prefer {best_label} over {ps}."));
        } else {
            summary_parts.push(format!("Best move is {best_label}."));
        }
    } else {
        summary_parts.push(format!("Best move is {best_label}."));
    }

    if let Some(pv) = pv_outcome {
        if pv.ends_in_checkmate {
            summary_parts.push(format!("Line forces checkmate: {}.", pv.pv_san.join(" ")));
        } else if pv.material_delta_for_mover >= 2 {
            summary_parts.push(format!(
                "Principal variation ({}) gains +{} material.",
                pv.pv_san.join(" "),
                pv.material_delta_for_mover
            ));
        } else if !pv.pv_san.is_empty() {
            summary_parts.push(format!("Key continuation: {}.", pv.pv_san.join(" ")));
        }
    }

    let mut ranked_facts: Vec<&ConceptDelta> = deltas.iter().collect();
    ranked_facts.sort_by(|a, b| delta_priority(b).cmp(&delta_priority(a)));
    for d in ranked_facts.into_iter().take(2) {
        summary_parts.push(format!("{}.", d.fact));
    }

    hints.push(SocraticHint {
        level: 3,
        theme: theme.to_string(),
        prompt_seed: summary_parts.join(" "),
        highlight_squares: focus_squares,
        arrows,
    });

    hints
}

fn build_null_move_position(pos_before: &Chess, castling_mode: CastlingMode) -> Option<Chess> {
    if pos_before.is_check() {
        return None;
    }
    let mut setup = pos_before.to_setup(shakmaty::EnPassantMode::Legal);
    setup.turn = !setup.turn;
    setup.ep_square = None;
    Chess::from_setup(setup, castling_mode)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
        .ok()
}

/// Core symbolic concept extractor comparing `fen_before`, optional `played_uci`, optional
/// `best_uci`, `best_pv_uci`, optional `refutation_pv_uci`, and optional `null_move_threat_uci`
/// using 100% deterministic `shakmaty` analysis.
pub fn extract_move_comparison(
    input: &ConceptExtractInput,
) -> Result<MoveComparisonConcepts, Error> {
    let (pos_before, castling_mode) = parse_position(&input.fen_before)?;
    let mover = pos_before.turn();
    let approx_ply = (pos_before.fullmoves().get().saturating_sub(1) * 2)
        + if mover == Color::Black { 2 } else { 1 };
    let phase = detect_phase(&input.fen_before, approx_ply).to_string();

    let before = extract_position_facts_from_chess(&pos_before, castling_mode);

    let played_move = parse_optional_move(&pos_before, input.played_uci.as_deref());
    let best_move = parse_optional_move(&pos_before, input.best_uci.as_deref());

    let played_san = played_move.map(|mv| SanPlus::from_move(pos_before.clone(), mv).to_string());
    let best_san = best_move.map(|mv| SanPlus::from_move(pos_before.clone(), mv).to_string());

    let after_played_pos = played_move.map(|mv| {
        let mut next = pos_before.clone();
        next.play_unchecked(mv);
        next
    });
    let after_played = after_played_pos
        .as_ref()
        .map(|next| extract_position_facts_from_chess(next, castling_mode));

    let after_best = best_move.map(|mv| {
        let mut next = pos_before.clone();
        next.play_unchecked(mv);
        extract_position_facts_from_chess(&next, castling_mode)
    });

    let pv_outcome = simulate_pv(&pos_before, &input.best_pv_uci, input.best_uci.as_deref());

    let refutation_outcome = if input.refutation_pv_uci.is_empty() {
        None
    } else {
        after_played_pos
            .as_ref()
            .and_then(|next_pos| simulate_pv(next_pos, &input.refutation_pv_uci, None))
    };

    let threat_outcome = if input.null_move_threat_uci.is_empty() || pos_before.is_check() {
        None
    } else {
        build_null_move_position(&pos_before, castling_mode)
            .and_then(|null_pos| simulate_pv(&null_pos, &input.null_move_threat_uci, None))
    };

    let deltas = compute_deltas(
        mover,
        &before,
        after_played.as_ref(),
        after_best.as_ref(),
        played_move.as_ref(),
        best_move.as_ref(),
        best_san.as_deref(),
        pv_outcome.as_ref(),
        input,
    );

    let socratic_hints = build_socratic_hints(
        mover,
        &phase,
        &before,
        &deltas,
        played_move.as_ref(),
        best_move.as_ref(),
        played_san.as_deref(),
        best_san.as_deref(),
        pv_outcome.as_ref(),
        &input.tactical_tags,
    );

    Ok(MoveComparisonConcepts {
        schema_version: CONCEPTS_SCHEMA_VERSION,
        side_to_move: color_name(mover).to_string(),
        phase,
        played_san,
        best_san,
        before,
        after_played,
        after_best,
        pv_outcome,
        refutation_outcome,
        threat_outcome,
        deltas,
        socratic_hints,
    })
}

// ---------------------------------------------------------------------------
// Unit tests on real verified FEN positions
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_absolute_pin_and_relative_pin_on_real_fen() {
        // White Bb5 pins Black Nc6 to Ke8 (absolute pin).
        // White Rd1 pins Black Bd5 to Qd8 (relative pin).
        let fen = "3qk3/8/2n5/1B1b4/8/8/8/3R2K1 w - - 0 1";
        let facts = extract_position_facts(fen).expect("valid FEN");

        assert!(
            facts.tactical_motifs.iter().any(|m| matches!(
                m,
                TacticalMotif::AbsolutePin {
                    color,
                    pinner_square,
                    pinned_square,
                    target_square,
                    ..
                } if color == "white"
                    && pinner_square == "b5"
                    && pinned_square == "c6"
                    && target_square == "e8"
            )),
            "expected absolute pin Bb5->Nc6->Ke8, got {:?}",
            facts.tactical_motifs
        );

        assert!(
            facts.tactical_motifs.iter().any(|m| matches!(
                m,
                TacticalMotif::RelativePin {
                    color,
                    pinner_square,
                    pinned_square,
                    target_square,
                    target_piece,
                    ..
                } if color == "white"
                    && pinner_square == "d1"
                    && pinned_square == "d5"
                    && target_square == "d8"
                    && target_piece == "queen"
            )),
            "expected relative pin Rd1->Bd5->Qd8, got {:?}",
            facts.tactical_motifs
        );
    }

    #[test]
    fn detects_royal_knight_fork_and_overloaded_defender() {
        // 1. Royal fork: White Nc7 forks Black Ke8 and Ra8.
        let fork_fen = "r3k3/2N5/8/8/8/8/8/6K1 b - - 0 1";
        let fork_facts = extract_position_facts(fork_fen).expect("valid fork FEN");

        assert!(fork_facts.king_safety.black.in_check);
        assert!(
            fork_facts.tactical_motifs.iter().any(|m| matches!(
                m,
                TacticalMotif::Fork {
                    color,
                    attacker_square,
                    attacker_piece,
                    target_squares,
                } if color == "white"
                    && attacker_square == "c7"
                    && attacker_piece == "knight"
                    && target_squares == &vec!["a8".to_string(), "e8".to_string()]
            )),
            "expected royal fork Nc7 -> [a8, e8], got {:?}",
            fork_facts.tactical_motifs
        );

        // 2. Overloaded defender: White Qd2 is the sole defender of attacked Nc3 and Be3.
        let overload_fen = "2r1r1k1/8/8/8/8/2N1B3/3Q4/6K1 w - - 0 1";
        let overload_facts = extract_position_facts(overload_fen).expect("valid overload FEN");

        assert!(
            overload_facts.tactical_motifs.iter().any(|m| matches!(
                m,
                TacticalMotif::OverloadedDefender {
                    color,
                    defender_square,
                    defender_piece,
                    defended_squares,
                } if color == "white"
                    && defender_square == "d2"
                    && defender_piece == "queen"
                    && defended_squares == &vec!["c3".to_string(), "e3".to_string()]
            )),
            "expected overloaded defender Qd2 -> [c3, e3], got {:?}",
            overload_facts.tactical_motifs
        );
    }

    #[test]
    fn extracts_pawn_structure_king_safety_and_activity_accurately() {
        // White: Kg1, shield g2+h2 (open file f), isolated a4, doubled c2+c4, passed e5,
        // undeveloped Nb1, Rf1 on open file, Rb7 on semi-open b-file & 7th rank.
        // Black: Rf8 attacking White's king ring (f2/f1), Bc8 undeveloped, pawns b6,c6,g7,h7.
        let fen = "2b2rk1/1R4pp/1pp5/4P3/P1P5/8/2PP2PP/1N3RK1 w - - 0 1";
        let facts = extract_position_facts(fen).expect("valid structure FEN");

        // Pawn structure
        assert_eq!(facts.pawn_structure.white.isolated_pawns, vec!["a4"]);
        assert_eq!(facts.pawn_structure.white.doubled_pawns, vec!["c2", "c4"]);
        assert_eq!(facts.pawn_structure.white.passed_pawns, vec!["e5"]);

        // King safety
        let wks = &facts.king_safety.white;
        assert_eq!(wks.king_square, "g1");
        assert!(!wks.in_check);
        assert!(!wks.can_castle_kingside);
        assert!(!wks.can_castle_queenside);
        assert_eq!(wks.pawn_shield_count, 2);
        assert_eq!(wks.open_files_near_king, vec!["f"]);
        assert!(
            wks.ring_attackers_count >= 1,
            "expected Rf8 to attack g1 king ring, got {}",
            wks.ring_attackers_count
        );

        // Activity
        let wact = &facts.activity.white;
        assert_eq!(wact.undeveloped_minors, vec!["b1"]);
        assert_eq!(wact.rooks_on_open_files, vec!["f1"]);
        assert_eq!(wact.rooks_on_semi_open_files, vec!["b7"]);
        assert_eq!(wact.rooks_on_seventh, vec!["b7"]);
        assert_eq!(facts.activity.black.undeveloped_minors, vec!["c8"]);

        // Material check: White = 7P + 1N + 2R = 7+3+10 = 20; Black = 4P + 1B + 1R = 4+3+5 = 12
        assert_eq!(facts.material.white.total, 20);
        assert_eq!(facts.material.black.total, 12);
        assert_eq!(facts.material.balance_white, 8);
        assert!(!facts.material.white_bishop_pair);
        assert!(!facts.material.black_bishop_pair);
    }

    #[test]
    fn compares_blunder_vs_best_move_and_enforces_socratic_anti_spoiler_rules() {
        // White Qd2 can win the undefended Black Nb4 (best_uci = d2b4, +3 material),
        // while played_uci = f3e5 hangs the knight on e5 (attacked by Re8 and Qf6).
        let input = ConceptExtractInput {
            fen_before: "4r1k1/5ppp/5q2/8/1n6/5N2/3Q1PPP/3R2K1 w - - 0 1".to_string(),
            played_uci: Some("f3e5".to_string()),
            best_uci: Some("d2b4".to_string()),
            best_pv_uci: vec!["d2b4".to_string(), "h7h6".to_string()],
            eval_before_cp: Some(320),
            eval_after_cp: Some(-290),
            win_chance_loss: Some(52.0),
            tactical_tags: vec!["hanging_piece".to_string(), "missed_tactic".to_string()],
            ..ConceptExtractInput::default()
        };

        let result = extract_move_comparison(&input).expect("move comparison succeeds");
        assert_eq!(result.schema_version, CONCEPTS_SCHEMA_VERSION);
        assert_eq!(result.side_to_move, "white");
        assert_eq!(result.played_san.as_deref(), Some("Ne5"));
        assert_eq!(result.best_san.as_deref(), Some("Qxb4"));
        assert!(result.after_played.is_some());
        assert!(result.after_best.is_some());

        // PV outcome should capture +3 material gain and Qxb4 capture.
        let pv = result.pv_outcome.as_ref().expect("pv outcome");
        assert_eq!(pv.material_delta_for_mover, 3);
        assert!(!pv.ends_in_checkmate);
        assert_eq!(pv.captures, vec!["Qxb4"]);

        // Deltas must capture both the newly hung knight on e5 and the missed material gain.
        assert!(
            result.deltas.iter().any(|d| {
                d.code == "new_vulnerable_piece"
                    && d.polarity == "blunder_consequence"
                    && d.squares.contains(&"e5".to_string())
            }),
            "expected new_vulnerable_piece delta on e5, got {:?}",
            result.deltas
        );
        assert!(
            result.deltas.iter().any(|d| {
                d.code == "best_wins_material"
                    && d.polarity == "missed_opportunity"
                    && d.squares.contains(&"b4".to_string())
            }),
            "expected best_wins_material delta on b4, got {:?}",
            result.deltas
        );

        // Exactly 3 Socratic hints with strict anti-spoiler progression.
        assert_eq!(result.socratic_hints.len(), 3);

        let h1 = &result.socratic_hints[0];
        assert_eq!(h1.level, 1);
        assert!(h1.highlight_squares.is_empty(), "Level 1 must not reveal squares");
        assert!(h1.arrows.is_empty(), "Level 1 must not reveal arrows");
        assert!(!h1.prompt_seed.contains("b4") && !h1.prompt_seed.contains("Qxb4"));

        let h2 = &result.socratic_hints[1];
        assert_eq!(h2.level, 2);
        assert!(!h2.highlight_squares.is_empty(), "Level 2 must highlight focus squares");
        assert!(h2.arrows.is_empty(), "Level 2 must not reveal best move arrow");

        let h3 = &result.socratic_hints[2];
        assert_eq!(h3.level, 3);
        assert!(
            h3.arrows.contains(&HintArrow {
                from: "d2".to_string(),
                to: "b4".to_string(),
                color: "green".to_string(),
            }),
            "Level 3 must provide green best_uci arrow, got {:?}",
            h3.arrows
        );
        assert!(
            h3.arrows.contains(&HintArrow {
                from: "f3".to_string(),
                to: "e5".to_string(),
                color: "red".to_string(),
            }),
            "Level 3 should also show red played_uci arrow, got {:?}",
            h3.arrows
        );
    }

    #[test]
    fn detects_all_vulnerability_statuses_king_shield_drop_and_defense_delta() {
        // h4 Black knight: undefended (attacked by Rd4)
        // d4 White rook: under_attack_by_lesser (attacked by e5 pawn, defended by Qd2)
        // c3 White knight: outnumbered (attacked by Rc8 + Ba5, defended only by Qd2)
        // played_uci = g2g4 weakens White's king shield (3 -> 2) and ignores the d4 threat;
        // best_uci = d4d3 saves the rook while keeping the shield intact.
        let input = ConceptExtractInput {
            fen_before: "2r3k1/5ppp/8/b3p3/3R3n/2N5/3Q1PPP/3R2K1 w - - 0 1".to_string(),
            played_uci: Some("g2g4".to_string()),
            best_uci: Some("d4d3".to_string()),
            best_pv_uci: vec!["d4d3".to_string()],
            eval_before_cp: Some(150),
            eval_after_cp: Some(-350),
            win_chance_loss: Some(45.0),
            tactical_tags: vec!["prophylaxis_failure".to_string()],
            ..ConceptExtractInput::default()
        };

        let result = extract_move_comparison(&input).expect("comparison succeeds");

        assert!(result.before.vulnerabilities.iter().any(|v| {
            v.color == "black" && v.square == "h4" && v.status == "undefended"
        }));
        assert!(result.before.vulnerabilities.iter().any(|v| {
            v.color == "white" && v.square == "d4" && v.status == "under_attack_by_lesser"
        }));
        assert!(result.before.vulnerabilities.iter().any(|v| {
            v.color == "white" && v.square == "c3" && v.status == "outnumbered"
        }));

        assert!(
            result
                .deltas
                .iter()
                .any(|d| d.code == "king_shield_weakened" && d.polarity == "blunder_consequence"),
            "expected king_shield_weakened delta, got {:?}",
            result.deltas
        );
        assert!(
            result.deltas.iter().any(|d| {
                d.code == "threat_neutralized_by_best"
                    && d.polarity == "best_move_benefit"
                    && d.squares.contains(&"d4".to_string())
            }),
            "expected threat_neutralized_by_best delta for d4, got {:?}",
            result.deltas
        );
    }

    #[test]
    fn supports_free_position_analysis_without_played_or_best_move() {
        let input = ConceptExtractInput {
            fen_before: "3qk3/8/2n5/1B1b4/8/8/8/3R2K1 w - - 0 1".to_string(),
            ..ConceptExtractInput::default()
        };
        let result = extract_move_comparison(&input).expect("free position analysis succeeds");
        assert!(result.after_played.is_none());
        assert!(result.after_best.is_none());
        assert!(result.pv_outcome.is_none());
        assert!(result.refutation_outcome.is_none());
        assert!(result.threat_outcome.is_none());
        assert!((1..=2).contains(&result.socratic_hints.len()));
        assert!(result.socratic_hints[0].highlight_squares.is_empty());
        assert!(result.socratic_hints.iter().all(|h| h.arrows.is_empty()));
    }

    #[test]
    fn simulates_refutation_pv_and_null_move_threat_cleanly() {
        // White Qd2 is attacked by Black Rd8 (defended by Nf3), while Black Nb4 is undefended.
        // Played Nh4 abandons d2; refutation Rxd2 Re8+ Kh7 wins a full queen (+9 for Black).
        // Null-move threat from fen_before (Black to move) is Rxd2 Nxd2 (+4 for Black).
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

        let result = extract_move_comparison(&input).expect("comparison succeeds");
        assert_eq!(result.played_san.as_deref(), Some("Nh4"));
        assert_eq!(result.best_san.as_deref(), Some("Qxb4"));

        let refut = result
            .refutation_outcome
            .as_ref()
            .expect("refutation_outcome populated");
        assert_eq!(refut.pv_san, vec!["Rxd2", "Re8+", "Kh7"]);
        assert_eq!(refut.material_delta_for_mover, 9);
        assert!(!refut.ends_in_checkmate);
        assert_eq!(refut.captures, vec!["Rxd2"]);
        assert_eq!(refut.checks_count, 1);

        let threat = result
            .threat_outcome
            .as_ref()
            .expect("threat_outcome populated");
        assert_eq!(threat.pv_san, vec!["Rxd2", "Nxd2"]);
        assert_eq!(threat.material_delta_for_mover, 4);
        assert!(!threat.ends_in_checkmate);
        assert_eq!(threat.captures, vec!["Rxd2", "Nxd2"]);
        assert_eq!(threat.checks_count, 0);
    }

    #[test]
    fn null_move_threat_clears_ep_square_handles_mate_and_skips_when_in_check_or_illegal() {
        // 1. Position with legal en-passant target `e6` and Black back-rank mate threat Ra1#.
        let ep_mate_input = ConceptExtractInput {
            fen_before: "r5k1/5ppp/8/3Pp3/8/8/5PPP/6K1 w - e6 0 1".to_string(),
            null_move_threat_uci: vec!["a8a1".to_string()],
            ..ConceptExtractInput::default()
        };
        let ep_res = extract_move_comparison(&ep_mate_input).expect("ep threat comparison");
        let threat = ep_res.threat_outcome.as_ref().expect("mate threat");
        assert_eq!(threat.pv_san, vec!["Ra1#"]);
        assert!(threat.ends_in_checkmate);
        assert_eq!(threat.checks_count, 1);

        // 2. Position where side to move is in check -> threat_outcome must be None.
        let in_check_input = ConceptExtractInput {
            fen_before: "6k1/5ppp/8/8/8/8/4RPPP/3r2K1 w - - 0 1".to_string(),
            played_uci: Some("e2e1".to_string()),
            refutation_pv_uci: vec!["e8a1".to_string()], // illegal move from after_played
            null_move_threat_uci: vec!["d1g1".to_string()],
            ..ConceptExtractInput::default()
        };
        let check_res = extract_move_comparison(&in_check_input).expect("in-check comparison");
        assert!(check_res.threat_outcome.is_none());
        assert!(check_res.refutation_outcome.is_none());

        // 3. Backward compatibility: legacy cached JSON missing new fields deserializes cleanly.
        let mut json_val = serde_json::to_value(&ep_res).expect("serialize");
        let obj = json_val.as_object_mut().expect("json object");
        obj.remove("refutation_outcome");
        obj.remove("threat_outcome");
        let legacy: MoveComparisonConcepts =
            serde_json::from_value(json_val).expect("legacy JSON deserializes");
        assert!(legacy.refutation_outcome.is_none());
        assert!(legacy.threat_outcome.is_none());
    }
}
