use std::{
    ops::ControlFlow,
    path::{Path, PathBuf},
};

use duckdb::{params, Connection};
use lazy_regex::regex;
use pgn_reader::{RawComment, Reader, SanPlus as PgnSanPlus, Skip, Visitor};
use serde::{Deserialize, Serialize};
use shakmaty::{
    fen::Fen, san::SanPlus, uci::UciMove, CastlingMode, Chess, EnPassantMode, FromSetup, Position,
};
use specta::Type;

use crate::{
    db::{annotations, get_duckdb_pool},
    error::Error,
    AppState,
};

use super::{CoachSourceGamePreview, CoachSourceSummary};

/// Centipawn sentinel used to represent forced checkmate in `[%eval #N]` tags.
pub const MATE_EVAL_CP: i32 = 10_000;

#[derive(Debug, Clone, Serialize, Deserialize, Type, PartialEq)]
pub struct CoachHalfMove {
    pub ply: u32,
    pub uci: String,
    pub san: String,
    pub fen_before: String,
    pub clock_sec: Option<f64>,
    pub emt_sec: Option<f64>,
    pub eval_cp: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type, PartialEq)]
pub struct CoachGameRecord {
    pub id: i32,
    pub white: String,
    pub black: String,
    pub white_elo: Option<i32>,
    pub black_elo: Option<i32>,
    pub result: String,
    pub time_control: Option<String>,
    pub utc_timestamp: Option<String>,
    pub initial_fen: Option<String>,
    pub ply_count: Option<i32>,
    pub moves: Vec<CoachHalfMove>,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ParsedCommentTags {
    pub clock_sec: Option<f64>,
    pub emt_sec: Option<f64>,
    pub eval_cp: Option<i32>,
}

pub fn parse_comment_tags(comment: &str) -> ParsedCommentTags {
    let clk_re = regex!(r"\[%clk\s+([^\]]+)\]");
    let emt_re = regex!(r"\[%emt\s+([^\]]+)\]");
    let eval_re = regex!(r"\[%eval\s+([^\]]+)\]");

    let clock_sec = clk_re
        .captures_iter(comment)
        .filter_map(|cap| cap.get(1).and_then(|m| parse_clock_seconds(m.as_str())))
        .next();

    let emt_sec = emt_re
        .captures_iter(comment)
        .filter_map(|cap| cap.get(1).and_then(|m| parse_clock_seconds(m.as_str())))
        .next();

    let eval_cp = eval_re
        .captures_iter(comment)
        .filter_map(|cap| cap.get(1).and_then(|m| parse_eval_cp(m.as_str())))
        .next();

    ParsedCommentTags {
        clock_sec,
        emt_sec,
        eval_cp,
    }
}

fn parse_clock_seconds(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let parts: Vec<&str> = trimmed.split(':').collect();
    let total = match parts.as_slice() {
        [h, m, s] => {
            let hours: f64 = h.trim().parse().ok()?;
            let mins: f64 = m.trim().parse().ok()?;
            let secs: f64 = s.trim().parse().ok()?;
            if hours < 0.0 || mins < 0.0 || secs < 0.0 {
                return None;
            }
            hours * 3600.0 + mins * 60.0 + secs
        }
        [m, s] => {
            let mins: f64 = m.trim().parse().ok()?;
            let secs: f64 = s.trim().parse().ok()?;
            if mins < 0.0 || secs < 0.0 {
                return None;
            }
            mins * 60.0 + secs
        }
        [s] => {
            let secs: f64 = s.trim().parse().ok()?;
            if secs < 0.0 {
                return None;
            }
            secs
        }
        _ => return None,
    };

    total.is_finite().then_some(total)
}

fn parse_eval_cp(raw: &str) -> Option<i32> {
    let score_token = raw.split(',').next()?.trim();
    if score_token.is_empty() {
        return None;
    }

    if let Some(mate_raw) = score_token.strip_prefix('#') {
        let mate_in: i32 = mate_raw.trim().parse().ok()?;
        return match mate_in.cmp(&0) {
            std::cmp::Ordering::Greater => Some(MATE_EVAL_CP),
            std::cmp::Ordering::Less => Some(-MATE_EVAL_CP),
            std::cmp::Ordering::Equal => None,
        };
    }

    if let Some(mate_raw) = score_token.strip_prefix("-#") {
        let mate_in: i32 = mate_raw.trim().parse().ok()?;
        return (mate_in != 0).then_some(-MATE_EVAL_CP);
    }

    if let Some(mate_raw) = score_token.strip_prefix("+#") {
        let mate_in: i32 = mate_raw.trim().parse().ok()?;
        return (mate_in != 0).then_some(MATE_EVAL_CP);
    }

    let pawns: f64 = score_token.parse().ok()?;
    if !pawns.is_finite() {
        return None;
    }
    Some((pawns * 100.0).round() as i32)
}

fn chess_and_castling_from_fen(fen: Option<&str>) -> Result<(Chess, CastlingMode), Error> {
    match fen.map(str::trim).filter(|f| !f.is_empty()) {
        Some(fen_str) => {
            let parsed = Fen::from_ascii(fen_str.as_bytes())?;
            let setup = parsed.as_setup().clone();
            let castling_mode = CastlingMode::detect(&setup);
            let pos = Chess::from_setup(setup, castling_mode)
                .or_else(shakmaty::PositionError::ignore_too_much_material)?;
            Ok((pos, castling_mode))
        }
        None => Ok((Chess::new(), CastlingMode::Standard)),
    }
}

struct MainlineState {
    pos: Chess,
    castling_mode: CastlingMode,
    ply: u32,
    moves: Vec<CoachHalfMove>,
    pending_comment: String,
}

struct MainlineVisitor {
    initial_fen: Option<String>,
}

impl MainlineVisitor {
    fn new(initial_fen: Option<&str>) -> Self {
        Self {
            initial_fen: initial_fen.map(str::to_owned),
        }
    }
}

impl Visitor for MainlineVisitor {
    type Tags = ();
    type Movetext = MainlineState;
    type Output = Result<Vec<CoachHalfMove>, Error>;

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, _tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        match chess_and_castling_from_fen(self.initial_fen.as_deref()) {
            Ok((pos, castling_mode)) => ControlFlow::Continue(MainlineState {
                pos,
                castling_mode,
                ply: 0,
                moves: Vec::new(),
                pending_comment: String::new(),
            }),
            Err(err) => ControlFlow::Break(Err(err)),
        }
    }

    fn san(
        &mut self,
        movetext: &mut Self::Movetext,
        san_plus: PgnSanPlus,
    ) -> ControlFlow<Self::Output> {
        let fen_before = Fen::from_position(&movetext.pos, EnPassantMode::Legal).to_string();
        let chess_move = match san_plus.san.to_move(&movetext.pos) {
            Ok(mv) => mv,
            Err(err) => return ControlFlow::Break(Err(err.into())),
        };
        let san = SanPlus::from_move(movetext.pos.clone(), chess_move).to_string();
        let uci = UciMove::from_move(chess_move, movetext.castling_mode).to_string();
        movetext.pos.play_unchecked(chess_move);
        movetext.ply += 1;
        movetext.moves.push(CoachHalfMove {
            ply: movetext.ply,
            uci,
            san,
            fen_before,
            clock_sec: None,
            emt_sec: None,
            eval_cp: None,
        });
        ControlFlow::Continue(())
    }

    fn begin_variation(
        &mut self,
        _movetext: &mut Self::Movetext,
    ) -> ControlFlow<Self::Output, Skip> {
        // Ignore all side variations (and nested sub-variations) for mainline analysis.
        ControlFlow::Continue(Skip(true))
    }

    fn partial_comment(
        &mut self,
        movetext: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        movetext
            .pending_comment
            .push_str(&String::from_utf8_lossy(comment.as_bytes()));
        ControlFlow::Continue(())
    }

    fn comment(
        &mut self,
        movetext: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        let mut text = std::mem::take(&mut movetext.pending_comment);
        text.push_str(&String::from_utf8_lossy(comment.as_bytes()));

        if let Some(last_move) = movetext.moves.last_mut() {
            let tags = parse_comment_tags(&text);
            if last_move.clock_sec.is_none() {
                last_move.clock_sec = tags.clock_sec;
            }
            if last_move.emt_sec.is_none() {
                last_move.emt_sec = tags.emt_sec;
            }
            if last_move.eval_cp.is_none() {
                last_move.eval_cp = tags.eval_cp;
            }
        }

        ControlFlow::Continue(())
    }

    fn end_game(&mut self, movetext: Self::Movetext) -> Self::Output {
        Ok(movetext.moves)
    }
}

/// Parses mainline-only moves and PGN comment tags from a movetext string.
pub fn extract_mainline_from_movetext(
    movetext: &str,
    initial_fen: Option<&str>,
) -> Result<Vec<CoachHalfMove>, Error> {
    if movetext.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut visitor = MainlineVisitor::new(initial_fen);
    match Reader::new(movetext.as_bytes()).read_game(&mut visitor)? {
        Some(result) => result,
        None => Ok(Vec::new()),
    }
}

/// Decodes a game's `movedata` (`aix-chess-compression`) and `annotations` (Zstd JSON)
/// using `en-croissant`'s existing helpers, returning only mainline half-moves.
pub fn extract_mainline_moves(
    movedata: &[u8],
    annotations_blob: Option<&[u8]>,
    initial_fen: Option<&str>,
) -> Result<Vec<CoachHalfMove>, Error> {
    if movedata.is_empty() {
        return Ok(Vec::new());
    }

    let bare_moves = annotations::decode_movetext(movedata, initial_fen)
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))?;
    let restored = annotations::restore_movetext(&bare_moves, annotations_blob)
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))?;

    extract_mainline_from_movetext(&restored, initial_fen)
}

pub fn count_player_games(conn: &Connection, player_name: &str) -> Result<u32, Error> {
    let count: u32 = conn.query_row(
        "SELECT COUNT(*) FROM games WHERE lower(white) = lower(?) OR lower(black) = lower(?)",
        params![player_name, player_name],
        |row| row.get(0),
    )?;
    Ok(count)
}

const GAME_RECORD_SELECT: &str = "SELECT
            id,
            white,
            black,
            white_rating,
            black_rating,
            result,
            time_control,
            strftime(utc_timestamp, '%Y-%m-%dT%H:%M:%SZ') AS utc_timestamp,
            fen,
            ply_count,
            movedata,
            annotations
         FROM games";

fn parse_game_record_row(row: &duckdb::Row<'_>) -> Result<CoachGameRecord, Error> {
    let id: i32 = row.get("id")?;
    let white: String = row.get::<_, Option<String>>("white")?.unwrap_or_default();
    let black: String = row.get::<_, Option<String>>("black")?.unwrap_or_default();
    let white_elo: Option<i32> = row.get("white_rating")?;
    let black_elo: Option<i32> = row.get("black_rating")?;
    let result: String = row
        .get::<_, Option<String>>("result")?
        .unwrap_or_else(|| "*".to_string());
    let time_control: Option<String> = row.get("time_control")?;
    let utc_timestamp: Option<String> = row.get("utc_timestamp")?;
    let initial_fen: Option<String> = row.get("fen")?;
    let ply_count: Option<i32> = row.get("ply_count")?;
    let movedata: Vec<u8> = row.get::<_, Option<Vec<u8>>>("movedata")?.unwrap_or_default();
    let annotations_blob: Option<Vec<u8>> = row.get("annotations")?;

    let moves = extract_mainline_moves(
        &movedata,
        annotations_blob.as_deref(),
        initial_fen.as_deref(),
    )?;

    Ok(CoachGameRecord {
        id,
        white,
        black,
        white_elo,
        black_elo,
        result,
        time_control,
        utc_timestamp,
        initial_fen,
        ply_count,
        moves,
    })
}

pub fn list_player_game_ids(conn: &Connection, player_name: &str) -> Result<Vec<i32>, Error> {
    let mut stmt = conn.prepare(
        "SELECT id FROM games
         WHERE lower(white) = lower(?) OR lower(black) = lower(?)
         ORDER BY utc_timestamp DESC NULLS LAST, id DESC",
    )?;
    let ids = stmt
        .query_map(params![player_name, player_name], |row| row.get::<_, i32>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ids)
}

pub fn read_game_by_id(conn: &Connection, game_id: i32) -> Result<Option<CoachGameRecord>, Error> {
    let sql = format!("{GAME_RECORD_SELECT} WHERE id = ?");
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params![game_id])?;
    match rows.next()? {
        Some(row) => Ok(Some(parse_game_record_row(row)?)),
        None => Ok(None),
    }
}

pub fn read_recent_player_games(
    conn: &Connection,
    player_name: &str,
    limit: u32,
) -> Result<Vec<CoachGameRecord>, Error> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let sql = format!(
        "{GAME_RECORD_SELECT}
         WHERE lower(white) = lower(?) OR lower(black) = lower(?)
         ORDER BY utc_timestamp DESC NULLS LAST, id DESC
         LIMIT ?"
    );
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params![player_name, player_name, limit as i64])?;
    let mut games = Vec::new();

    while let Some(row) = rows.next()? {
        games.push(parse_game_record_row(row)?);
    }

    Ok(games)
}

pub fn preview_source_games_from_conn(
    conn: &Connection,
    db_path: &Path,
    player_name: &str,
    limit: u32,
) -> Result<CoachSourceSummary, Error> {
    let total_player_games = count_player_games(conn, player_name)?;
    let records = read_recent_player_games(conn, player_name, limit)?;

    let preview_games = records
        .into_iter()
        .map(|game| {
            let player_color = if game.white.eq_ignore_ascii_case(player_name) {
                "white"
            } else {
                "black"
            }
            .to_string();
            let has_clocks = game.moves.iter().any(|m| m.clock_sec.is_some());
            let has_evals = game.moves.iter().any(|m| m.eval_cp.is_some());
            let decoded_plies = game.moves.len() as u32;

            CoachSourceGamePreview {
                id: game.id,
                white: game.white,
                black: game.black,
                white_elo: game.white_elo,
                black_elo: game.black_elo,
                result: game.result,
                time_control: game.time_control,
                utc_timestamp: game.utc_timestamp,
                player_color,
                decoded_plies,
                has_clocks,
                has_evals,
            }
        })
        .collect();

    Ok(CoachSourceSummary {
        db_path: db_path.to_string_lossy().into_owned(),
        player_name: player_name.to_string(),
        total_player_games,
        preview_games,
    })
}

pub async fn preview_source_games(
    db_path: PathBuf,
    player_name: String,
    limit: u32,
    state: &AppState,
) -> Result<CoachSourceSummary, Error> {
    let db_pool = get_duckdb_pool(state, &db_path)?;
    tokio::task::spawn_blocking(move || {
        let conn = db_pool.get()?;
        preview_source_games_from_conn(&conn, &db_path, &player_name, limit)
    })
    .await
    .map_err(|err| std::io::Error::other(err.to_string()))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::annotations::{Annotation, Annotations};
    use aix_chess_compression::{CompressionLevel, Encode, Encoder};
    use shakmaty::san::San;

    const INIT_EN_CROISSANT_DB_SQL: &str = include_str!("../db/init-database.sql");

    #[test]
    fn parses_pgn_comment_tags_with_clocks_emt_evals_and_free_text() {
        let mixed = "Great practical choice! [%clk 0:04:58.2] [%emt 0:00:12] [%eval 0.45] [%cal Ge2e4] [ignore me]";
        let parsed = parse_comment_tags(mixed);
        assert!((parsed.clock_sec.unwrap() - 298.2).abs() < 1e-6);
        assert!((parsed.emt_sec.unwrap() - 12.0).abs() < 1e-6);
        assert_eq!(parsed.eval_cp, Some(45));

        let mate_black = "Forced mate incoming {[%eval #-3]} and text [%clk 1:02:03.500]";
        let parsed_mate = parse_comment_tags(mate_black);
        assert_eq!(parsed_mate.eval_cp, Some(-MATE_EVAL_CP));
        assert!((parsed_mate.clock_sec.unwrap() - 3723.5).abs() < 1e-6);
        assert_eq!(parsed_mate.emt_sec, None);

        let eval_with_depth = "[%eval +1.75,22] [%emt 0:00:00.875]";
        let parsed_depth = parse_comment_tags(eval_with_depth);
        assert_eq!(parsed_depth.eval_cp, Some(175));
        assert!((parsed_depth.emt_sec.unwrap() - 0.875).abs() < 1e-6);

        let mate_white = "[%eval #2,18]";
        assert_eq!(parse_comment_tags(mate_white).eval_cp, Some(MATE_EVAL_CP));

        let free_only = "Just a human comment without structured tags.";
        assert_eq!(parse_comment_tags(free_only), ParsedCommentTags::default());
    }

    #[test]
    fn extracts_mainline_only_and_ignores_nested_variations() {
        let movetext = r#"
            {Root intro comment [%clk 9:99:99]}
            1. e4 {[%clk 0:04:59.0] [%eval 0.25]}
            (1. d4 {[%clk 0:01:00.0] [%eval -0.10]} d5 (1... Nf6 {Nested [%eval 0.00]} 2. c4) 2. c4)
            (1. c4 {Sibling variation})
            1... e5 {[%clk 0:04:57.5] [%emt 0:00:02.5] [%eval 0.30]}
            2. Nf3 {Developing move} {[%clk 0:04:55.0]}
            (2. Bc4 {Bishop's Opening} Nc6)
            2... Nc6 {[%eval #-3]} *
        "#;

        let moves = extract_mainline_from_movetext(movetext, None).unwrap();
        assert_eq!(moves.len(), 4);

        let sans: Vec<&str> = moves.iter().map(|m| m.san.as_str()).collect();
        let ucis: Vec<&str> = moves.iter().map(|m| m.uci.as_str()).collect();
        assert_eq!(sans, vec!["e4", "e5", "Nf3", "Nc6"]);
        assert_eq!(ucis, vec!["e2e4", "e7e5", "g1f3", "b8c6"]);
        assert_eq!(
            moves[0].fen_before,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
        assert_eq!(
            moves[1].fen_before,
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        );

        assert!((moves[0].clock_sec.unwrap() - 299.0).abs() < 1e-6);
        assert_eq!(moves[0].eval_cp, Some(25));

        assert!((moves[1].clock_sec.unwrap() - 297.5).abs() < 1e-6);
        assert!((moves[1].emt_sec.unwrap() - 2.5).abs() < 1e-6);
        assert_eq!(moves[1].eval_cp, Some(30));

        assert!((moves[2].clock_sec.unwrap() - 295.0).abs() < 1e-6);
        assert_eq!(moves[3].eval_cp, Some(-MATE_EVAL_CP));
    }

    fn encode_test_game_with_variation_and_annotations() -> (Vec<u8>, Option<Vec<u8>>) {
        // Encode: 1. e4 {[%clk 0:04:58.2] [%eval 0.45]} (1. d4 {[%clk 0:00:01.0]}) 1... e5 {[%clk 0:04:56.0] [%emt 0:00:04]} 2. Nf3
        let mut encoder = Encoder::new_with_initial_fen(CompressionLevel::Low, None).unwrap();
        let mut annotations = Annotations::default();
        let mut pos = Chess::new();

        // Event 1: 1. e4
        let prev = pos.clone();
        let e4 = "e4".parse::<San>().unwrap().to_move(&pos).unwrap();
        encoder.encode_move(e4).unwrap();
        pos.play_unchecked(e4);
        annotations.push(
            1,
            Annotation::Comment("Strong center [%clk 0:04:58.2] [%eval 0.45]".into()),
        );

        // Event 2: Start variation (1. d4)
        encoder.encode_start_variation();
        // Event 3: 1. d4 inside variation
        let d4 = "d4".parse::<San>().unwrap().to_move(&prev).unwrap();
        encoder.encode_move(d4).unwrap();
        annotations.push(3, Annotation::Comment("[%clk 0:00:01.0] [%eval -5.00]".into()));
        // Event 4: End variation
        encoder.encode_end_variation();

        // Event 5: 1... e5
        let e5 = "e5".parse::<San>().unwrap().to_move(&pos).unwrap();
        encoder.encode_move(e5).unwrap();
        pos.play_unchecked(e5);
        annotations.push(
            5,
            Annotation::Comment("[%clk 0:04:56.0] [%emt 0:00:04]".into()),
        );

        // Event 6: 2. Nf3
        let nf3 = "Nf3".parse::<San>().unwrap().to_move(&pos).unwrap();
        encoder.encode_move(nf3).unwrap();

        (encoder.finish().into_bytes(), annotations.encode())
    }

    fn encode_plain_game(sans: &[&str], initial_fen: Option<&str>) -> Vec<u8> {
        let mut encoder =
            Encoder::new_with_initial_fen(CompressionLevel::Low, initial_fen).unwrap();
        let (mut pos, _) = chess_and_castling_from_fen(initial_fen).unwrap();
        for san_str in sans {
            let mv = san_str.parse::<San>().unwrap().to_move(&pos).unwrap();
            encoder.encode_move(mv).unwrap();
            pos.play_unchecked(mv);
        }
        encoder.finish().into_bytes()
    }

    #[test]
    fn reads_and_previews_games_from_en_croissant_duckdb_schema() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(INIT_EN_CROISSANT_DB_SQL).unwrap();

        let (movedata_1, annotations_1) = encode_test_game_with_variation_and_annotations();
        let movedata_2 = encode_plain_game(&["d4", "d5", "c4", "e6"], None);
        let movedata_other = encode_plain_game(&["c4", "e5"], None);

        // Older game (player as Black, no clocks)
        conn.execute(
            "INSERT INTO games (
                event, site, round, fen, white, black, white_rating, black_rating,
                result, time_control, ply_count, utc_timestamp, movedata, annotations
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TIMESTAMP '2026-11-01 10:00:00', ?, ?)",
            params![
                "Rated Rapid",
                "https://lichess.org/old",
                "-",
                Option::<String>::None,
                "OpponentA",
                "Valentin",
                1720i16,
                1700i16,
                "0-1",
                "600+0",
                4u16,
                movedata_2,
                Option::<Vec<u8>>::None,
            ],
        )
        .unwrap();

        // Newer game (player as White, with variation + Zstd annotations containing clocks & evals)
        conn.execute(
            "INSERT INTO games (
                event, site, round, fen, white, black, white_rating, black_rating,
                result, time_control, ply_count, utc_timestamp, movedata, annotations
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TIMESTAMP '2026-12-20 18:30:00', ?, ?)",
            params![
                "Rated Blitz",
                "https://lichess.org/new",
                "-",
                Option::<String>::None,
                "valentin",
                "OpponentB",
                1750i16,
                1760i16,
                "1-0",
                "300+0",
                3u16,
                movedata_1,
                annotations_1,
            ],
        )
        .unwrap();

        // Unrelated game (must not be counted)
        conn.execute(
            "INSERT INTO games (
                event, white, black, result, ply_count, utc_timestamp, movedata
             ) VALUES ('Other', 'Alice', 'Bob', '1/2-1/2', 2, TIMESTAMP '2026-12-25 12:00:00', ?)",
            params![movedata_other],
        )
        .unwrap();

        let summary =
            preview_source_games_from_conn(&conn, Path::new("/tmp/test.duckdb"), "Valentin", 10)
                .unwrap();
        assert_eq!(summary.total_player_games, 2);
        assert_eq!(summary.preview_games.len(), 2);

        // Most recent game comes first (with clocks & evals, mainline-only = 3 plies)
        let first = &summary.preview_games[0];
        assert_eq!(first.player_color, "white");
        assert_eq!(first.decoded_plies, 3);
        assert!(first.has_clocks);
        assert!(first.has_evals);
        assert_eq!(first.utc_timestamp.as_deref(), Some("2026-12-20T18:30:00Z"));

        // Older game comes second (without clocks)
        let second = &summary.preview_games[1];
        assert_eq!(second.player_color, "black");
        assert_eq!(second.decoded_plies, 4);
        assert!(!second.has_clocks);
        assert!(!second.has_evals);

        // Verify detailed half-moves of the annotated game
        let detailed = read_recent_player_games(&conn, "Valentin", 1).unwrap();
        assert_eq!(detailed.len(), 1);
        let moves = &detailed[0].moves;
        assert_eq!(moves.len(), 3);
        assert_eq!(moves[0].san, "e4");
        assert!((moves[0].clock_sec.unwrap() - 298.2).abs() < 1e-6);
        assert_eq!(moves[0].eval_cp, Some(45));
        assert_eq!(moves[1].san, "e5");
        assert!((moves[1].clock_sec.unwrap() - 296.0).abs() < 1e-6);
        assert!((moves[1].emt_sec.unwrap() - 4.0).abs() < 1e-6);
        assert_eq!(moves[2].san, "Nf3");
    }

    #[test]
    fn handles_custom_starting_fen_and_empty_games() {
        let custom_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let movedata = encode_plain_game(&["c5", "Nf3"], Some(custom_fen));
        let moves = extract_mainline_moves(&movedata, None, Some(custom_fen)).unwrap();
        assert_eq!(moves.len(), 2);
        assert_eq!(moves[0].ply, 1);
        assert_eq!(moves[0].san, "c5");
        assert_eq!(moves[0].uci, "c7c5");
        assert_eq!(moves[0].fen_before, custom_fen);
        assert_eq!(moves[1].san, "Nf3");

        // Empty movedata returns an empty move list cleanly.
        assert!(extract_mainline_moves(&[], None, None).unwrap().is_empty());
    }
}
