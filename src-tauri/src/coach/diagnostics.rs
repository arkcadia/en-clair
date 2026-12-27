use std::collections::{HashMap, HashSet};

use duckdb::{params_from_iter, types::Value, Connection};
use serde::{Deserialize, Serialize};
use specta::Type;

use crate::error::Error;

const INTER_GAME_TILT_WINDOW_SEC: i64 = 30 * 60;
const INTRA_GAME_CASCADE_MAX_PLIES: i32 = 6;

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct CoachDiagnosticFilter {
    pub player_name: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_db: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub time_class: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub player_color: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub last_n_games: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize, Type)]
pub struct CoachMomentsFilter {
    pub player_name: String,
    #[serde(default)]
    #[specta(optional)]
    pub source_db: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub tag: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub phase: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub severity: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub opening_eco: Option<String>,
    #[serde(default)]
    #[specta(optional)]
    pub moment_ids: Option<Vec<String>>,
    #[serde(default)]
    #[specta(optional)]
    pub sort_by: Option<String>,
    pub limit: u32,
    pub offset: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CriticalMomentItem {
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
    pub tactical_tags: Vec<String>,
    pub concepts_json: Option<String>,
    pub explanation_md: Option<String>,
    pub opponent_name: Option<String>,
    pub player_color: String,
    pub played_at: Option<String>,
    pub opening_eco: Option<String>,
    pub opening_name: Option<String>,
    pub time_control: Option<String>,
    pub result: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct OverviewStats {
    pub games_analyzed: u32,
    pub wins: u32,
    pub losses: u32,
    pub draws: u32,
    pub avg_accuracy: f64,
    pub avg_acpl: f64,
    pub blunders_per_game: f64,
    pub mistakes_per_game: f64,
    pub inaccuracies_per_game: f64,
    pub total_critical_moments: u32,
    pub clock_coverage_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct PhaseStat {
    pub phase: String,
    pub moments_count: u32,
    pub blunders: u32,
    pub mistakes: u32,
    pub inaccuracies: u32,
    pub missed_wins: u32,
    pub avg_win_chance_loss: f64,
    pub total_win_chance_loss: f64,
    pub share_of_total_loss_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct MoveBandStat {
    pub band: String,
    pub moments_count: u32,
    pub blunders: u32,
    pub avg_win_chance_loss: f64,
    pub total_win_chance_loss: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct TagPatternStat {
    pub tag: String,
    pub count: u32,
    pub pct_of_moments: f64,
    pub avg_win_chance_loss: f64,
    pub total_win_chance_loss: f64,
    pub sample_moment_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct TiltStats {
    pub cascade_error_count: u32,
    pub cascade_rate_pct: f64,
    pub eligible_error_count: u32,
    pub after_loss_games: u32,
    pub after_loss_avg_accuracy: f64,
    pub after_loss_blunders_per_game: f64,
    pub after_loss_win_rate_pct: f64,
    pub baseline_games: u32,
    pub baseline_avg_accuracy: f64,
    pub baseline_blunders_per_game: f64,
    pub baseline_win_rate_pct: f64,
    pub accuracy_delta_after_loss: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct TimeManagementStats {
    pub moments_with_clock: u32,
    pub time_trouble_moments: u32,
    pub time_trouble_share_pct: f64,
    pub time_trouble_avg_loss: f64,
    pub impulsive_moments: u32,
    pub impulsive_share_pct: f64,
    pub impulsive_avg_loss: f64,
    pub overthinking_moments: u32,
    pub avg_move_time_on_errors_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct OpeningLeakStat {
    pub player_color: String,
    pub opening_eco: String,
    pub opening_name: String,
    pub games_count: u32,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub win_rate_pct: f64,
    pub avg_accuracy: f64,
    pub opening_phase_errors: u32,
    pub opening_total_loss: f64,
    pub sample_moment_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct EndgameStat {
    pub endgame_type: String,
    pub moments_count: u32,
    pub blunders: u32,
    pub avg_win_chance_loss: f64,
    pub total_win_chance_loss: f64,
    pub sample_moment_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct TrainingPriority {
    pub code: String,
    pub category: String,
    pub title: String,
    pub evidence: String,
    pub impact_score: f64,
    pub sample_moment_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CoachDiagnosticReport {
    pub overview: OverviewStats,
    pub phase_breakdown: Vec<PhaseStat>,
    pub move_bands: Vec<MoveBandStat>,
    pub tag_patterns: Vec<TagPatternStat>,
    pub tilt: TiltStats,
    pub time_management: TimeManagementStats,
    pub opening_leaks: Vec<OpeningLeakStat>,
    pub endgame_breakdown: Vec<EndgameStat>,
    pub priorities: Vec<TrainingPriority>,
}

// --- Internal row structs ---

#[derive(Debug, Clone)]
struct GameRow {
    source_db: String,
    source_game_id: i32,
    player_name: String,
    player_color: String,
    result: String,
    played_at_epoch_sec: Option<i64>,
    opening_eco: Option<String>,
    opening_name: Option<String>,
    acpl: Option<f64>,
    accuracy: Option<f64>,
    blunders: i32,
    mistakes: i32,
    inaccuracies: i32,
}

#[derive(Debug, Clone)]
struct MomentRow {
    id: String,
    source_db: String,
    source_game_id: i32,
    player_name: String,
    ply: i32,
    win_chance_loss: f64,
    severity: String,
    phase: String,
    clock_remaining_sec: Option<f64>,
    move_time_sec: Option<f64>,
    tactical_tags: Vec<String>,
}

fn parse_tags_json(raw: Option<String>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<String>>(&s).unwrap_or_default()
}

fn is_major_severity(severity: &str) -> bool {
    matches!(severity, "blunder" | "mistake" | "missed_win")
}

fn is_blunder_equivalent(severity: &str, win_chance_loss: f64) -> bool {
    severity == "blunder" || (severity == "missed_win" && win_chance_loss > 20.0)
}

fn move_band_for_ply(ply: i32) -> &'static str {
    let full_move = (ply.max(1) + 1) / 2;
    match full_move {
        1..=10 => "1-10",
        11..=20 => "11-20",
        21..=30 => "21-30",
        31..=40 => "31-40",
        _ => "41+",
    }
}

fn top_sample_ids(items: &[(f64, String)], max: usize) -> Vec<String> {
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(max.min(sorted.len()));
    for (_, id) in sorted {
        if seen.insert(id.clone()) {
            out.push(id);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

fn load_filtered_games(
    conn: &Connection,
    filter: &CoachDiagnosticFilter,
) -> Result<Vec<GameRow>, Error> {
    let mut clauses = vec!["lower(player_name) = lower(?)".to_string()];
    let mut bind_values: Vec<Value> = vec![Value::Text(filter.player_name.clone())];

    if let Some(source_db) = filter
        .source_db
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("source_db = ?".to_string());
        bind_values.push(Value::Text(source_db.to_string()));
    }
    if let Some(time_class) = filter
        .time_class
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("lower(time_class) = lower(?)".to_string());
        bind_values.push(Value::Text(time_class.to_string()));
    }
    if let Some(player_color) = filter
        .player_color
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("lower(player_color) = lower(?)".to_string());
        bind_values.push(Value::Text(player_color.to_string()));
    }

    let limit_sql = match filter.last_n_games {
        Some(n) => {
            bind_values.push(Value::BigInt(n as i64));
            " LIMIT ?"
        }
        None => "",
    };

    let sql = format!(
        "SELECT
            source_db, source_game_id, player_name, player_color, result,
            CAST(epoch(played_at) AS BIGINT) AS played_at_epoch_sec,
            opening_eco, opening_name, acpl, accuracy,
            blunders, mistakes, inaccuracies
         FROM analyzed_games
         WHERE {}
         ORDER BY played_at DESC NULLS LAST, source_game_id DESC{}",
        clauses.join(" AND "),
        limit_sql
    );

    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params_from_iter(bind_values))?;
    let mut games = Vec::new();
    while let Some(row) = rows.next()? {
        games.push(GameRow {
            source_db: row.get(0)?,
            source_game_id: row.get(1)?,
            player_name: row.get(2)?,
            player_color: row.get(3)?,
            result: row.get(4)?,
            played_at_epoch_sec: row.get(5)?,
            opening_eco: row.get(6)?,
            opening_name: row.get(7)?,
            acpl: row.get(8)?,
            accuracy: row.get(9)?,
            blunders: row.get(10)?,
            mistakes: row.get(11)?,
            inaccuracies: row.get(12)?,
        });
    }
    Ok(games)
}

fn load_moments_for_games(
    conn: &Connection,
    filter: &CoachDiagnosticFilter,
    selected_games: &[GameRow],
) -> Result<Vec<MomentRow>, Error> {
    if selected_games.is_empty() {
        return Ok(Vec::new());
    }

    let game_key_set: HashSet<(String, i32, String)> = selected_games
        .iter()
        .map(|g| {
            (
                g.source_db.clone(),
                g.source_game_id,
                g.player_name.to_ascii_lowercase(),
            )
        })
        .collect();

    let mut clauses = vec!["lower(player_name) = lower(?)".to_string()];
    let mut bind_values: Vec<Value> = vec![Value::Text(filter.player_name.clone())];

    if let Some(source_db) = filter
        .source_db
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("source_db = ?".to_string());
        bind_values.push(Value::Text(source_db.to_string()));
    }

    // Push game ID filtering down into SQL whenever the selected window is reasonably sized
    // so DuckDB avoids scanning & materializing the player's entire historical moments table.
    let mut unique_game_ids: Vec<i32> = selected_games
        .iter()
        .map(|g| g.source_game_id)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    unique_game_ids.sort_unstable();
    if !unique_game_ids.is_empty() && unique_game_ids.len() <= 500 {
        let placeholders = vec!["?"; unique_game_ids.len()].join(", ");
        clauses.push(format!("source_game_id IN ({placeholders})"));
        for gid in unique_game_ids {
            bind_values.push(Value::Int(gid));
        }
    }

    let sql = format!(
        "SELECT
            id, source_db, source_game_id, player_name, ply,
            win_chance_loss, severity, phase,
            clock_remaining_sec, move_time_sec, tactical_tags
         FROM critical_moments
         WHERE {}",
        clauses.join(" AND ")
    );

    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params_from_iter(bind_values))?;
    let mut moments = Vec::new();
    while let Some(row) = rows.next()? {
        let source_db: String = row.get(1)?;
        let source_game_id: i32 = row.get(2)?;
        let player_name: String = row.get(3)?;
        if !game_key_set.contains(&(
            source_db.clone(),
            source_game_id,
            player_name.to_ascii_lowercase(),
        )) {
            continue;
        }
        let raw_tags: Option<String> = row.get(10)?;
        moments.push(MomentRow {
            id: row.get(0)?,
            source_db,
            source_game_id,
            player_name,
            ply: row.get(4)?,
            win_chance_loss: row.get(5)?,
            severity: row.get(6)?,
            phase: row.get(7)?,
            clock_remaining_sec: row.get(8)?,
            move_time_sec: row.get(9)?,
            tactical_tags: parse_tags_json(raw_tags),
        });
    }
    Ok(moments)
}

fn compute_overview(games: &[GameRow], moments: &[MomentRow]) -> OverviewStats {
    let games_analyzed = games.len() as u32;
    let mut wins = 0u32;
    let mut losses = 0u32;
    let mut draws = 0u32;
    let mut acc_sum = 0.0f64;
    let mut acc_cnt = 0u32;
    let mut acpl_sum = 0.0f64;
    let mut acpl_cnt = 0u32;
    let mut total_blunders = 0i64;
    let mut total_mistakes = 0i64;
    let mut total_inaccuracies = 0i64;

    for g in games {
        match g.result.as_str() {
            "win" => wins += 1,
            "loss" => losses += 1,
            "draw" => draws += 1,
            _ => {}
        }
        if let Some(a) = g.accuracy {
            acc_sum += a;
            acc_cnt += 1;
        }
        if let Some(c) = g.acpl {
            acpl_sum += c;
            acpl_cnt += 1;
        }
        total_blunders += i64::from(g.blunders);
        total_mistakes += i64::from(g.mistakes);
        total_inaccuracies += i64::from(g.inaccuracies);
    }

    let total_critical_moments = moments.len() as u32;
    let moments_with_clock = moments
        .iter()
        .filter(|m| m.clock_remaining_sec.is_some())
        .count() as u32;

    let denom_games = games_analyzed as f64;
    OverviewStats {
        games_analyzed,
        wins,
        losses,
        draws,
        avg_accuracy: if acc_cnt > 0 {
            acc_sum / acc_cnt as f64
        } else {
            0.0
        },
        avg_acpl: if acpl_cnt > 0 {
            acpl_sum / acpl_cnt as f64
        } else {
            0.0
        },
        blunders_per_game: if games_analyzed > 0 {
            total_blunders as f64 / denom_games
        } else {
            0.0
        },
        mistakes_per_game: if games_analyzed > 0 {
            total_mistakes as f64 / denom_games
        } else {
            0.0
        },
        inaccuracies_per_game: if games_analyzed > 0 {
            total_inaccuracies as f64 / denom_games
        } else {
            0.0
        },
        total_critical_moments,
        clock_coverage_pct: if total_critical_moments > 0 {
            (moments_with_clock as f64 / total_critical_moments as f64) * 100.0
        } else {
            0.0
        },
    }
}

fn compute_phase_breakdown(moments: &[MomentRow]) -> Vec<PhaseStat> {
    let grand_total_loss: f64 = moments.iter().map(|m| m.win_chance_loss).sum();

    ["opening", "middlegame", "endgame"]
        .into_iter()
        .map(|phase| {
            let mut moments_count = 0u32;
            let mut blunders = 0u32;
            let mut mistakes = 0u32;
            let mut inaccuracies = 0u32;
            let mut missed_wins = 0u32;
            let mut total_loss = 0.0f64;

            for m in moments.iter().filter(|m| m.phase == phase) {
                moments_count += 1;
                total_loss += m.win_chance_loss;
                match m.severity.as_str() {
                    "blunder" => blunders += 1,
                    "mistake" => mistakes += 1,
                    "inaccuracy" => inaccuracies += 1,
                    "missed_win" => missed_wins += 1,
                    _ => {}
                }
            }

            PhaseStat {
                phase: phase.to_string(),
                moments_count,
                blunders,
                mistakes,
                inaccuracies,
                missed_wins,
                avg_win_chance_loss: if moments_count > 0 {
                    total_loss / moments_count as f64
                } else {
                    0.0
                },
                total_win_chance_loss: total_loss,
                share_of_total_loss_pct: if grand_total_loss > 0.0 {
                    (total_loss / grand_total_loss) * 100.0
                } else {
                    0.0
                },
            }
        })
        .collect()
}

fn compute_move_bands(moments: &[MomentRow]) -> Vec<MoveBandStat> {
    ["1-10", "11-20", "21-30", "31-40", "41+"]
        .into_iter()
        .map(|band| {
            let mut moments_count = 0u32;
            let mut blunders = 0u32;
            let mut total_loss = 0.0f64;

            for m in moments.iter().filter(|m| move_band_for_ply(m.ply) == band) {
                moments_count += 1;
                total_loss += m.win_chance_loss;
                if is_blunder_equivalent(&m.severity, m.win_chance_loss) {
                    blunders += 1;
                }
            }

            MoveBandStat {
                band: band.to_string(),
                moments_count,
                blunders,
                avg_win_chance_loss: if moments_count > 0 {
                    total_loss / moments_count as f64
                } else {
                    0.0
                },
                total_win_chance_loss: total_loss,
            }
        })
        .collect()
}

fn compute_tag_patterns(moments: &[MomentRow]) -> Vec<TagPatternStat> {
    let total_moments = moments.len() as f64;
    let mut grouped: HashMap<String, (u32, f64, Vec<(f64, String)>)> = HashMap::new();

    for m in moments {
        for tag in &m.tactical_tags {
            let entry = grouped.entry(tag.clone()).or_default();
            entry.0 += 1;
            entry.1 += m.win_chance_loss;
            entry.2.push((m.win_chance_loss, m.id.clone()));
        }
    }

    let mut patterns: Vec<TagPatternStat> = grouped
        .into_iter()
        .map(|(tag, (count, total_loss, samples))| TagPatternStat {
            tag,
            count,
            pct_of_moments: if total_moments > 0.0 {
                (count as f64 / total_moments) * 100.0
            } else {
                0.0
            },
            avg_win_chance_loss: if count > 0 {
                total_loss / count as f64
            } else {
                0.0
            },
            total_win_chance_loss: total_loss,
            sample_moment_ids: top_sample_ids(&samples, 5),
        })
        .collect();

    patterns.sort_by(|a, b| {
        b.total_win_chance_loss
            .total_cmp(&a.total_win_chance_loss)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.tag.cmp(&b.tag))
    });

    patterns
}

struct TiltComputation {
    stats: TiltStats,
    cascade_total_loss: f64,
    cascade_sample_ids: Vec<String>,
}

fn compute_tilt(games: &[GameRow], moments: &[MomentRow]) -> TiltComputation {
    // --- 1. Intra-game cascade errors ---
    let mut by_game: HashMap<(String, i32, String), Vec<&MomentRow>> = HashMap::new();
    for m in moments {
        by_game
            .entry((
                m.source_db.clone(),
                m.source_game_id,
                m.player_name.to_ascii_lowercase(),
            ))
            .or_default()
            .push(m);
    }

    let mut eligible_error_count = 0u32;
    let mut cascade_error_count = 0u32;
    let mut cascade_total_loss = 0.0f64;
    let mut cascade_samples: Vec<(f64, String)> = Vec::new();

    for game_moments in by_game.values_mut() {
        game_moments.sort_by_key(|m| m.ply);
        for (i, curr) in game_moments.iter().enumerate() {
            if !is_major_severity(&curr.severity) {
                continue;
            }
            eligible_error_count += 1;

            if let Some(follow_up) = game_moments[i + 1..].iter().find(|next| {
                next.ply > curr.ply && (next.ply - curr.ply) <= INTRA_GAME_CASCADE_MAX_PLIES
            }) {
                cascade_error_count += 1;
                cascade_total_loss += follow_up.win_chance_loss;
                cascade_samples.push((follow_up.win_chance_loss, follow_up.id.clone()));
            }
        }
    }

    let cascade_rate_pct = if eligible_error_count > 0 {
        (cascade_error_count as f64 / eligible_error_count as f64) * 100.0
    } else {
        0.0
    };

    // --- 2. Inter-game tilt (playing within 30 min after a loss) ---
    let mut dated_games: Vec<&GameRow> = games
        .iter()
        .filter(|g| g.played_at_epoch_sec.is_some())
        .collect();
    dated_games.sort_by_key(|g| (g.played_at_epoch_sec.unwrap_or(0), g.source_game_id));

    let mut after_loss: Vec<&GameRow> = Vec::new();
    let mut baseline: Vec<&GameRow> = Vec::new();

    for (idx, curr) in dated_games.iter().enumerate() {
        let is_after_loss = if idx > 0 {
            let prev = dated_games[idx - 1];
            let delta = curr.played_at_epoch_sec.unwrap_or(0)
                - prev.played_at_epoch_sec.unwrap_or(0);
            prev.result == "loss" && (0..=INTER_GAME_TILT_WINDOW_SEC).contains(&delta)
        } else {
            false
        };

        if is_after_loss {
            after_loss.push(curr);
        } else {
            baseline.push(curr);
        }
    }

    let summarize = |slice: &[&GameRow]| -> (u32, f64, f64, f64) {
        let count = slice.len() as u32;
        if count == 0 {
            return (0, 0.0, 0.0, 0.0);
        }
        let mut acc_sum = 0.0;
        let mut acc_cnt = 0u32;
        let mut blunders_sum = 0i64;
        let mut wins = 0u32;
        for g in slice {
            if let Some(a) = g.accuracy {
                acc_sum += a;
                acc_cnt += 1;
            }
            blunders_sum += i64::from(g.blunders);
            if g.result == "win" {
                wins += 1;
            }
        }
        let avg_acc = if acc_cnt > 0 {
            acc_sum / acc_cnt as f64
        } else {
            0.0
        };
        let blunders_pg = blunders_sum as f64 / count as f64;
        let win_rate = (wins as f64 / count as f64) * 100.0;
        (count, avg_acc, blunders_pg, win_rate)
    };

    let (
        after_loss_games,
        after_loss_avg_accuracy,
        after_loss_blunders_per_game,
        after_loss_win_rate_pct,
    ) = summarize(&after_loss);
    let (
        baseline_games,
        baseline_avg_accuracy,
        baseline_blunders_per_game,
        baseline_win_rate_pct,
    ) = summarize(&baseline);

    let accuracy_delta_after_loss = if after_loss_games >= 3 && baseline_games >= 3 {
        Some(after_loss_avg_accuracy - baseline_avg_accuracy)
    } else {
        None
    };

    TiltComputation {
        stats: TiltStats {
            cascade_error_count,
            cascade_rate_pct,
            eligible_error_count,
            after_loss_games,
            after_loss_avg_accuracy,
            after_loss_blunders_per_game,
            after_loss_win_rate_pct,
            baseline_games,
            baseline_avg_accuracy,
            baseline_blunders_per_game,
            baseline_win_rate_pct,
            accuracy_delta_after_loss,
        },
        cascade_total_loss,
        cascade_sample_ids: top_sample_ids(&cascade_samples, 5),
    }
}

fn compute_time_management(moments: &[MomentRow]) -> TimeManagementStats {
    let mut moments_with_clock = 0u32;
    let mut moments_with_move_time = 0u32;
    let mut move_time_sum = 0.0f64;

    let mut time_trouble_moments = 0u32;
    let mut time_trouble_loss_sum = 0.0f64;
    let mut impulsive_moments = 0u32;
    let mut impulsive_loss_sum = 0.0f64;
    let mut overthinking_moments = 0u32;

    for m in moments {
        if m.clock_remaining_sec.is_some() {
            moments_with_clock += 1;
        }
        if let Some(mt) = m.move_time_sec {
            moments_with_move_time += 1;
            move_time_sum += mt;
        }
        if m.tactical_tags.iter().any(|t| t == "time_trouble") {
            time_trouble_moments += 1;
            time_trouble_loss_sum += m.win_chance_loss;
        }
        if m.tactical_tags.iter().any(|t| t == "impulsive_move") {
            impulsive_moments += 1;
            impulsive_loss_sum += m.win_chance_loss;
        }
        if m.tactical_tags.iter().any(|t| t == "overthinking_error") {
            overthinking_moments += 1;
        }
    }

    TimeManagementStats {
        moments_with_clock,
        time_trouble_moments,
        time_trouble_share_pct: if moments_with_clock > 0 {
            (time_trouble_moments as f64 / moments_with_clock as f64) * 100.0
        } else {
            0.0
        },
        time_trouble_avg_loss: if time_trouble_moments > 0 {
            time_trouble_loss_sum / time_trouble_moments as f64
        } else {
            0.0
        },
        impulsive_moments,
        impulsive_share_pct: if moments_with_move_time > 0 {
            (impulsive_moments as f64 / moments_with_move_time as f64) * 100.0
        } else {
            0.0
        },
        impulsive_avg_loss: if impulsive_moments > 0 {
            impulsive_loss_sum / impulsive_moments as f64
        } else {
            0.0
        },
        overthinking_moments,
        avg_move_time_on_errors_sec: if moments_with_move_time > 0 {
            Some(move_time_sum / moments_with_move_time as f64)
        } else {
            None
        },
    }
}

fn compute_opening_leaks(games: &[GameRow], moments: &[MomentRow]) -> Vec<OpeningLeakStat> {
    let min_games: u32 = if games.len() >= 10 { 2 } else { 1 };

    let mut opening_by_game: HashMap<(String, i32, String), (String, String, String)> =
        HashMap::new();

    #[derive(Default)]
    struct OpeningAgg {
        games_count: u32,
        wins: u32,
        draws: u32,
        losses: u32,
        acc_sum: f64,
        acc_cnt: u32,
        opening_phase_errors: u32,
        opening_total_loss: f64,
        samples: Vec<(f64, String)>,
    }

    let mut grouped: HashMap<(String, String, String), OpeningAgg> = HashMap::new();

    for g in games {
        let Some(eco) = g
            .opening_eco
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let Some(name) = g
            .opening_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let key = (g.player_color.clone(), eco.to_string(), name.to_string());
        opening_by_game.insert(
            (
                g.source_db.clone(),
                g.source_game_id,
                g.player_name.to_ascii_lowercase(),
            ),
            key.clone(),
        );

        let agg = grouped.entry(key).or_default();
        agg.games_count += 1;
        match g.result.as_str() {
            "win" => agg.wins += 1,
            "draw" => agg.draws += 1,
            "loss" => agg.losses += 1,
            _ => {}
        }
        if let Some(a) = g.accuracy {
            agg.acc_sum += a;
            agg.acc_cnt += 1;
        }
    }

    for m in moments.iter().filter(|m| m.phase == "opening") {
        let gkey = (
            m.source_db.clone(),
            m.source_game_id,
            m.player_name.to_ascii_lowercase(),
        );
        if let Some(okey) = opening_by_game.get(&gkey) {
            if let Some(agg) = grouped.get_mut(okey) {
                agg.opening_phase_errors += 1;
                agg.opening_total_loss += m.win_chance_loss;
                agg.samples.push((m.win_chance_loss, m.id.clone()));
            }
        }
    }

    let mut leaks: Vec<OpeningLeakStat> = grouped
        .into_iter()
        .filter(|(_, agg)| agg.games_count >= min_games)
        .map(
            |((player_color, opening_eco, opening_name), agg)| OpeningLeakStat {
                player_color,
                opening_eco,
                opening_name,
                games_count: agg.games_count,
                wins: agg.wins,
                draws: agg.draws,
                losses: agg.losses,
                win_rate_pct: (agg.wins as f64 / agg.games_count as f64) * 100.0,
                avg_accuracy: if agg.acc_cnt > 0 {
                    agg.acc_sum / agg.acc_cnt as f64
                } else {
                    0.0
                },
                opening_phase_errors: agg.opening_phase_errors,
                opening_total_loss: agg.opening_total_loss,
                sample_moment_ids: top_sample_ids(&agg.samples, 5),
            },
        )
        .collect();

    leaks.sort_by(|a, b| {
        b.opening_total_loss
            .total_cmp(&a.opening_total_loss)
            .then_with(|| b.opening_phase_errors.cmp(&a.opening_phase_errors))
            .then_with(|| b.games_count.cmp(&a.games_count))
            .then_with(|| a.opening_eco.cmp(&b.opening_eco))
    });
    leaks.truncate(10);
    leaks
}

fn compute_endgame_breakdown(moments: &[MomentRow]) -> Vec<EndgameStat> {
    #[derive(Default)]
    struct EndgameAgg {
        moments_count: u32,
        blunders: u32,
        total_loss: f64,
        samples: Vec<(f64, String)>,
    }

    let mut grouped: HashMap<String, EndgameAgg> = HashMap::new();

    for m in moments {
        for tag in m.tactical_tags.iter().filter(|t| t.starts_with("endgame_")) {
            let agg = grouped.entry(tag.clone()).or_default();
            agg.moments_count += 1;
            agg.total_loss += m.win_chance_loss;
            if is_blunder_equivalent(&m.severity, m.win_chance_loss) {
                agg.blunders += 1;
            }
            agg.samples.push((m.win_chance_loss, m.id.clone()));
        }
    }

    let mut stats: Vec<EndgameStat> = grouped
        .into_iter()
        .map(|(endgame_type, agg)| EndgameStat {
            endgame_type,
            moments_count: agg.moments_count,
            blunders: agg.blunders,
            avg_win_chance_loss: if agg.moments_count > 0 {
                agg.total_loss / agg.moments_count as f64
            } else {
                0.0
            },
            total_win_chance_loss: agg.total_loss,
            sample_moment_ids: top_sample_ids(&agg.samples, 5),
        })
        .collect();

    stats.sort_by(|a, b| {
        b.total_win_chance_loss
            .total_cmp(&a.total_win_chance_loss)
            .then_with(|| b.moments_count.cmp(&a.moments_count))
            .then_with(|| a.endgame_type.cmp(&b.endgame_type))
    });
    stats
}

fn tag_priority_meta(tag: &str) -> Option<(&'static str, &'static str)> {
    match tag {
        "hanging_piece" => Some(("tactics", "Éliminer les pièces laissées en prise")),
        "missed_tactic" => Some(("tactics", "Convertir les motifs tactiques manqués")),
        "prophylaxis_failure" => Some(("tactics", "Renforcer la prophylaxie face aux menaces")),
        "allowed_mate" => Some(("tactics", "Sécuriser le roi contre les réseaux de mat")),
        "missed_mate" => Some(("tactics", "Calculer les schémas de mat forcé")),
        "bad_trade" => Some(("tactics", "Mieux évaluer les échanges de pièces")),
        "time_trouble" => Some(("time", "Réduire les erreurs en zeitnot")),
        "impulsive_move" => Some(("time", "Freiner les coups impulsifs hors zeitnot")),
        "overthinking_error" => Some(("time", "Mieux borner la réflexion sur les positions complexes")),
        _ => None,
    }
}

fn endgame_title(endgame_type: &str) -> &'static str {
    match endgame_type {
        "endgame_rook" => "Travailler la technique en finales de tours",
        "endgame_pawn" => "Consolider le calcul en finales de pions",
        "endgame_minor" => "Perfectionner les finales de pièces mineures",
        "endgame_queen" => "Mieux gérer les finales de dames",
        _ => "Renforcer la technique en finales complexes",
    }
}

fn compute_priorities(
    tag_patterns: &[TagPatternStat],
    tilt: &TiltComputation,
    opening_leaks: &[OpeningLeakStat],
    endgame_breakdown: &[EndgameStat],
    phase_breakdown: &[PhaseStat],
) -> Vec<TrainingPriority> {
    let mut candidates: Vec<TrainingPriority> = Vec::new();

    // 1. Tactical / Prophylaxis / Time tags
    for tp in tag_patterns {
        if let Some((category, title)) = tag_priority_meta(&tp.tag) {
            candidates.push(TrainingPriority {
                code: tp.tag.clone(),
                category: category.to_string(),
                title: title.to_string(),
                evidence: format!(
                    "{} erreurs ({:.1}% des moments critiques), perte moyenne {:.1}% WC, impact cumulé {:.1}",
                    tp.count, tp.pct_of_moments, tp.avg_win_chance_loss, tp.total_win_chance_loss
                ),
                impact_score: tp.total_win_chance_loss,
                sample_moment_ids: tp.sample_moment_ids.clone(),
            });
        }
    }

    // 2. Inter-game tilt
    if let Some(delta) = tilt.stats.accuracy_delta_after_loss {
        if delta <= -3.0 {
            let impact = (-delta) * (tilt.stats.after_loss_games as f64) * 2.5;
            candidates.push(TrainingPriority {
                code: "tilt_inter_game".to_string(),
                category: "psychology".to_string(),
                title: "Faire une pause après une défaite (tilt inter-parties)".to_string(),
                evidence: format!(
                    "Précision {:.1}% après défaite ({:.1} pts vs {:.1}% baseline) sur {} parties lancées < 30 min après une défaite",
                    tilt.stats.after_loss_avg_accuracy,
                    delta,
                    tilt.stats.baseline_avg_accuracy,
                    tilt.stats.after_loss_games
                ),
                impact_score: impact,
                sample_moment_ids: Vec::new(),
            });
        }
    }

    // 3. Intra-game cascade tilt
    if tilt.stats.eligible_error_count >= 3 && tilt.stats.cascade_rate_pct >= 25.0 {
        candidates.push(TrainingPriority {
            code: "tilt_intra_game".to_string(),
            category: "psychology".to_string(),
            title: "Briser les erreurs en cascade après une gaffe".to_string(),
            evidence: format!(
                "{}/{} erreurs majeures ({:.1}%) suivies d'une autre erreur dans les 3 coups suivants",
                tilt.stats.cascade_error_count,
                tilt.stats.eligible_error_count,
                tilt.stats.cascade_rate_pct
            ),
            impact_score: tilt.cascade_total_loss,
            sample_moment_ids: tilt.cascade_sample_ids.clone(),
        });
    }

    // 4. Top opening leak
    if let Some(top_leak) = opening_leaks.first() {
        if top_leak.opening_total_loss > 0.0 {
            candidates.push(TrainingPriority {
                code: "opening_leak".to_string(),
                category: "opening".to_string(),
                title: format!(
                    "Colmater l'ouverture {} — {} ({})",
                    top_leak.opening_eco, top_leak.opening_name, top_leak.player_color
                ),
                evidence: format!(
                    "{} parties ({:.1}% victoires, {:.1}% précision), {} erreurs d'ouverture (perte cumulée {:.1})",
                    top_leak.games_count,
                    top_leak.win_rate_pct,
                    top_leak.avg_accuracy,
                    top_leak.opening_phase_errors,
                    top_leak.opening_total_loss
                ),
                impact_score: top_leak.opening_total_loss,
                sample_moment_ids: top_leak.sample_moment_ids.clone(),
            });
        }
    }

    // 5. Top endgame subtype
    if let Some(top_endgame) = endgame_breakdown.first() {
        if top_endgame.total_win_chance_loss > 0.0 {
            candidates.push(TrainingPriority {
                code: top_endgame.endgame_type.clone(),
                category: "endgame".to_string(),
                title: endgame_title(&top_endgame.endgame_type).to_string(),
                evidence: format!(
                    "{} moments critiques ({} gaffes), perte moyenne {:.1}% WC, impact cumulé {:.1}",
                    top_endgame.moments_count,
                    top_endgame.blunders,
                    top_endgame.avg_win_chance_loss,
                    top_endgame.total_win_chance_loss
                ),
                impact_score: top_endgame.total_win_chance_loss,
                sample_moment_ids: top_endgame.sample_moment_ids.clone(),
            });
        }
    }

    // 6. Phase fallback if fewer than 3 specific priorities triggered
    if candidates.len() < 3 {
        let mut phases: Vec<&PhaseStat> = phase_breakdown
            .iter()
            .filter(|p| p.total_win_chance_loss > 0.0)
            .collect();
        phases.sort_by(|a, b| b.total_win_chance_loss.total_cmp(&a.total_win_chance_loss));

        for p in phases {
            let (category, title) = match p.phase.as_str() {
                "opening" => ("opening", "Stabiliser la phase d'ouverture"),
                "endgame" => ("endgame", "Renforcer la précision en finale"),
                _ => ("tactics", "Réduire les pertes en milieu de jeu"),
            };
            candidates.push(TrainingPriority {
                code: format!("phase_{}", p.phase),
                category: category.to_string(),
                title: title.to_string(),
                evidence: format!(
                    "{} erreurs en {} ({:.1}% de la perte totale, moyenne {:.1}% WC)",
                    p.moments_count, p.phase, p.share_of_total_loss_pct, p.avg_win_chance_loss
                ),
                impact_score: p.total_win_chance_loss * 0.5,
                sample_moment_ids: Vec::new(),
            });
        }
    }

    candidates.sort_by(|a, b| {
        b.impact_score
            .total_cmp(&a.impact_score)
            .then_with(|| a.code.cmp(&b.code))
    });

    let mut seen_codes = HashSet::new();
    let mut top = Vec::with_capacity(3);
    for c in candidates {
        if seen_codes.insert(c.code.clone()) {
            top.push(c);
            if top.len() >= 3 {
                break;
            }
        }
    }
    top
}

/// Computes the complete structured diagnostic report from `coach.duckdb`.
pub fn build_diagnostic_report(
    conn: &Connection,
    filter: &CoachDiagnosticFilter,
) -> Result<CoachDiagnosticReport, Error> {
    let games = load_filtered_games(conn, filter)?;
    let moments = load_moments_for_games(conn, filter, &games)?;

    let overview = compute_overview(&games, &moments);
    let phase_breakdown = compute_phase_breakdown(&moments);
    let move_bands = compute_move_bands(&moments);
    let tag_patterns = compute_tag_patterns(&moments);
    let tilt_comp = compute_tilt(&games, &moments);
    let time_management = compute_time_management(&moments);
    let opening_leaks = compute_opening_leaks(&games, &moments);
    let endgame_breakdown = compute_endgame_breakdown(&moments);
    let priorities = compute_priorities(
        &tag_patterns,
        &tilt_comp,
        &opening_leaks,
        &endgame_breakdown,
        &phase_breakdown,
    );

    Ok(CoachDiagnosticReport {
        overview,
        phase_breakdown,
        move_bands,
        tag_patterns,
        tilt: tilt_comp.stats,
        time_management,
        opening_leaks,
        endgame_breakdown,
        priorities,
    })
}

/// Lists critical moments joined with `analyzed_games` metadata, supporting filtering by
/// `tag`, `phase`, `severity`, `opening_eco`, `source_db`, and exact `moment_ids`.
pub fn list_critical_moments(
    conn: &Connection,
    filter: &CoachMomentsFilter,
) -> Result<Vec<CriticalMomentItem>, Error> {
    if filter.limit == 0 {
        return Ok(Vec::new());
    }

    let mut clauses = vec!["lower(cm.player_name) = lower(?)".to_string()];
    let mut bind_values: Vec<Value> = vec![Value::Text(filter.player_name.clone())];

    if let Some(source_db) = filter
        .source_db
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("cm.source_db = ?".to_string());
        bind_values.push(Value::Text(source_db.to_string()));
    }
    if let Some(phase) = filter
        .phase
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("lower(cm.phase) = lower(?)".to_string());
        bind_values.push(Value::Text(phase.to_string()));
    }
    if let Some(severity) = filter
        .severity
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("lower(cm.severity) = lower(?)".to_string());
        bind_values.push(Value::Text(severity.to_string()));
    }
    if let Some(opening_eco) = filter
        .opening_eco
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        clauses.push("lower(ag.opening_eco) = lower(?)".to_string());
        bind_values.push(Value::Text(opening_eco.to_string()));
    }

    if let Some(ids) = filter.moment_ids.as_ref() {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; ids.len()].join(", ");
        clauses.push(format!("cm.id IN ({placeholders})"));
        for id in ids {
            bind_values.push(Value::Text(id.clone()));
        }
    }

    let order_sql = match filter.sort_by.as_deref() {
        Some("recent") => "ORDER BY ag.played_at DESC NULLS LAST, cm.source_game_id DESC, cm.ply ASC",
        _ => "ORDER BY cm.win_chance_loss DESC, cm.id ASC",
    };

    let sql = format!(
        "SELECT
            cm.id, cm.source_db, cm.source_game_id, cm.player_name, cm.ply,
            cm.fen_before, cm.played_uci, cm.played_san, cm.best_uci, cm.best_san, cm.best_pv_uci,
            cm.eval_before_cp, cm.eval_after_cp, cm.win_chance_loss, cm.severity, cm.phase,
            cm.clock_remaining_sec, cm.move_time_sec, cm.is_sacrifice,
            cm.tactical_tags, cm.concepts_json, cm.explanation_md,
            ag.opponent_name, COALESCE(ag.player_color, 'white') AS player_color,
            strftime(ag.played_at, '%Y-%m-%dT%H:%M:%SZ') AS played_at,
            ag.opening_eco, ag.opening_name, ag.time_control,
            COALESCE(ag.result, 'unknown') AS result
         FROM critical_moments cm
         LEFT JOIN analyzed_games ag
           ON ag.source_db = cm.source_db
          AND ag.source_game_id = cm.source_game_id
          AND lower(ag.player_name) = lower(cm.player_name)
         WHERE {}
         {}",
        clauses.join(" AND "),
        order_sql
    );

    let tag_filter = filter
        .tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt.query(params_from_iter(bind_values))?;
    let mut matched = Vec::new();

    while let Some(row) = rows.next()? {
        let raw_tags: Option<String> = row.get(19)?;
        let tactical_tags = parse_tags_json(raw_tags);
        if let Some(ref target_tag) = tag_filter {
            if !tactical_tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case(target_tag))
            {
                continue;
            }
        }

        matched.push(CriticalMomentItem {
            id: row.get(0)?,
            source_db: row.get(1)?,
            source_game_id: row.get(2)?,
            player_name: row.get(3)?,
            ply: row.get(4)?,
            fen_before: row.get(5)?,
            played_uci: row.get(6)?,
            played_san: row.get(7)?,
            best_uci: row.get(8)?,
            best_san: row.get(9)?,
            best_pv_uci: row.get(10)?,
            eval_before_cp: row.get(11)?,
            eval_after_cp: row.get(12)?,
            win_chance_loss: row.get(13)?,
            severity: row.get(14)?,
            phase: row.get(15)?,
            clock_remaining_sec: row.get(16)?,
            move_time_sec: row.get(17)?,
            is_sacrifice: row.get(18)?,
            tactical_tags,
            concepts_json: row.get(20)?,
            explanation_md: row.get(21)?,
            opponent_name: row.get(22)?,
            player_color: row.get(23)?,
            played_at: row.get(24)?,
            opening_eco: row.get(25)?,
            opening_name: row.get(26)?,
            time_control: row.get(27)?,
            result: row.get(28)?,
        });
    }

    let start = filter.offset as usize;
    if start >= matched.len() {
        return Ok(Vec::new());
    }
    let end = (start + filter.limit as usize).min(matched.len());
    Ok(matched[start..end].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coach::store::{AnalyzedGameRecord, CoachStore, CriticalMomentRecord};

    fn make_game(
        id: i32,
        color: &str,
        result: &str,
        played_at: &str,
        eco: &str,
        opening: &str,
        accuracy: f64,
        acpl: f64,
        blunders: i32,
        mistakes: i32,
        inaccuracies: i32,
    ) -> AnalyzedGameRecord {
        AnalyzedGameRecord {
            source_db: "valentin_lichess.duckdb".into(),
            source_game_id: id,
            player_name: "Valentin".into(),
            player_color: color.into(),
            opponent_name: Some(format!("Opp{id}")),
            player_elo: Some(1700),
            opponent_elo: Some(1710),
            result: result.into(),
            time_control: Some("180+2".into()),
            time_class: "blitz".into(),
            played_at: Some(played_at.into()),
            ply_count: Some(70),
            opening_eco: Some(eco.into()),
            opening_name: Some(opening.into()),
            acpl: Some(acpl),
            accuracy: Some(accuracy),
            blunders,
            mistakes,
            inaccuracies,
            engine_name: Some("Stockfish".into()),
            analysis_depth: Some(16),
        }
    }

    fn make_moment(
        game_id: i32,
        ply: i32,
        loss: f64,
        severity: &str,
        phase: &str,
        clock: Option<f64>,
        move_time: Option<f64>,
        tags: &[&str],
    ) -> CriticalMomentRecord {
        CriticalMomentRecord {
            id: format!("valentin_lichess.duckdb:{game_id}:{ply}"),
            source_db: "valentin_lichess.duckdb".into(),
            source_game_id: game_id,
            player_name: "Valentin".into(),
            ply,
            fen_before: "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".into(),
            played_uci: "e7e5".into(),
            played_san: "e5".into(),
            best_uci: "c7c5".into(),
            best_san: "c5".into(),
            best_pv_uci: "c7c5 g1f3".into(),
            eval_before_cp: 50,
            eval_after_cp: -250,
            win_chance_loss: loss,
            severity: severity.into(),
            phase: phase.into(),
            clock_remaining_sec: clock,
            move_time_sec: move_time,
            is_sacrifice: false,
            tactical_tags: serde_json::to_string(tags).unwrap(),
            concepts_json: None,
            explanation_md: None,
        }
    }

    #[test]
    fn builds_full_diagnostic_report_with_inter_and_intra_tilt_and_filters_moments() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coach.duckdb");
        let mut store = CoachStore::open_or_init(&db_path).unwrap();

        // 3 baseline games (well spaced by hours, high accuracy ~88%)
        // Game 1: Win, 10:00 (baseline #1)
        store
            .save_game_analysis(
                &make_game(1, "white", "win", "2026-12-20 10:00:00", "C50", "Italian Game", 90.0, 18.0, 0, 1, 1),
                &[
                    make_moment(1, 12, 8.0, "inaccuracy", "opening", Some(150.0), Some(8.0), &[]),
                    make_moment(1, 30, 14.0, "mistake", "middlegame", Some(90.0), Some(40.0), &["overthinking_error"]),
                ],
            )
            .unwrap();

        // Game 2: Win, 12:00 (baseline #2)
        store
            .save_game_analysis(
                &make_game(2, "black", "win", "2026-12-20 12:00:00", "B20", "Sicilian Defense", 88.0, 22.0, 0, 0, 1),
                &[make_moment(2, 62, 7.0, "inaccuracy", "endgame", Some(45.0), Some(10.0), &["endgame_rook"])],
            )
            .unwrap();

        // Game 3: Loss, 15:00 (baseline #3 — initiates the rapid loss streak!)
        store
            .save_game_analysis(
                &make_game(3, "white", "loss", "2026-12-20 15:00:00", "C50", "Italian Game", 86.0, 30.0, 1, 1, 0),
                &[
                    // Intra-game cascade #1: ply 21 blunder followed by ply 25 mistake (delta = 4 <= 6)
                    make_moment(3, 21, 32.0, "blunder", "middlegame", Some(120.0), Some(2.0), &["hanging_piece", "impulsive_move"]),
                    make_moment(3, 25, 16.0, "mistake", "middlegame", Some(110.0), Some(2.2), &["impulsive_move"]),
                ],
            )
            .unwrap();

        // 3 consecutive after-loss games (each 10 min after previous loss, low accuracy ~68%)
        // Game 4: Loss, 15:10 (after_loss #1)
        store
            .save_game_analysis(
                &make_game(4, "white", "loss", "2026-12-20 15:10:00", "C50", "Italian Game", 70.0, 65.0, 2, 1, 0),
                &[
                    make_moment(4, 15, 28.0, "blunder", "opening", Some(140.0), Some(1.8), &["hanging_piece", "impulsive_move"]),
                    // Cascade #2: ply 15 -> ply 19 (delta = 4 <= 6)
                    make_moment(4, 19, 25.0, "blunder", "opening", Some(135.0), Some(1.5), &["hanging_piece", "impulsive_move"]),
                    make_moment(4, 65, 14.0, "mistake", "endgame", Some(18.0), Some(1.2), &["endgame_rook", "time_trouble"]),
                ],
            )
            .unwrap();

        // Game 5: Loss, 15:20 (after_loss #2)
        store
            .save_game_analysis(
                &make_game(5, "black", "loss", "2026-12-20 15:20:00", "B20", "Sicilian Defense", 68.0, 72.0, 2, 0, 0),
                &[
                    make_moment(5, 34, 35.0, "blunder", "middlegame", Some(20.0), Some(2.0), &["hanging_piece", "time_trouble"]),
                    // Cascade #3: ply 34 -> ply 38 (delta = 4 <= 6)
                    make_moment(5, 38, 30.0, "blunder", "endgame", Some(10.0), Some(1.0), &["endgame_rook", "time_trouble"]),
                ],
            )
            .unwrap();

        // Game 6: Draw, 15:30 (after_loss #3 — follows game 5 loss within 10 min)
        store
            .save_game_analysis(
                &make_game(6, "white", "draw", "2026-12-20 15:30:00", "C50", "Italian Game", 66.0, 58.0, 1, 0, 0),
                &[make_moment(6, 84, 42.0, "missed_win", "endgame", None, None, &["endgame_pawn", "missed_tactic"])],
            )
            .unwrap();

        let report = build_diagnostic_report(
            store.conn(),
            &CoachDiagnosticFilter {
                player_name: "Valentin".into(),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Overview
        assert_eq!(report.overview.games_analyzed, 6);
        assert_eq!(report.overview.wins, 2);
        assert_eq!(report.overview.losses, 3);
        assert_eq!(report.overview.draws, 1);
        assert_eq!(report.overview.total_critical_moments, 11);
        assert!((report.overview.clock_coverage_pct - (10.0 / 11.0 * 100.0)).abs() < 1e-6);

        // 2. Phase breakdown
        assert_eq!(report.phase_breakdown.len(), 3);
        let opening = report.phase_breakdown.iter().find(|p| p.phase == "opening").unwrap();
        let middle = report.phase_breakdown.iter().find(|p| p.phase == "middlegame").unwrap();
        let endgame = report.phase_breakdown.iter().find(|p| p.phase == "endgame").unwrap();
        assert_eq!(opening.moments_count, 3);
        assert_eq!(middle.moments_count, 4);
        assert_eq!(endgame.moments_count, 4);
        assert_eq!(endgame.missed_wins, 1);

        // 3. Move bands (ply 84 -> full move 42 -> "41+")
        assert_eq!(report.move_bands.len(), 5);
        let band_41 = report.move_bands.iter().find(|b| b.band == "41+").unwrap();
        assert_eq!(band_41.moments_count, 1);
        assert_eq!(band_41.blunders, 1); // missed_win with loss 42 > 20 counts as blunder

        // 4. Tilt: inter-game & intra-game
        assert_eq!(report.tilt.baseline_games, 3);
        assert_eq!(report.tilt.after_loss_games, 3);
        assert!((report.tilt.baseline_avg_accuracy - 88.0).abs() < 1e-6);
        assert!((report.tilt.after_loss_avg_accuracy - 68.0).abs() < 1e-6);
        let delta = report.tilt.accuracy_delta_after_loss.unwrap();
        assert!((delta - (-20.0)).abs() < 1e-6);
        assert_eq!(report.tilt.cascade_error_count, 3);
        assert!(report.tilt.cascade_rate_pct > 30.0);

        // 5. Time management
        assert_eq!(report.time_management.moments_with_clock, 10);
        assert_eq!(report.time_management.time_trouble_moments, 3);
        assert_eq!(report.time_management.impulsive_moments, 4);
        assert_eq!(report.time_management.overthinking_moments, 1);
        assert!(report.time_management.avg_move_time_on_errors_sec.is_some());

        // 6. Opening leaks (Italian Game C50 white has 3 opening errors totaling 61.0)
        assert!(!report.opening_leaks.is_empty());
        assert_eq!(report.opening_leaks[0].opening_eco, "C50");
        assert_eq!(report.opening_leaks[0].opening_phase_errors, 3);
        assert!((report.opening_leaks[0].opening_total_loss - 61.0).abs() < 1e-6);

        // 7. Endgame breakdown
        let rook_eg = report
            .endgame_breakdown
            .iter()
            .find(|e| e.endgame_type == "endgame_rook")
            .unwrap();
        assert_eq!(rook_eg.moments_count, 3);
        assert_eq!(rook_eg.blunders, 1);

        // 8. Top 3 priorities sorted by impact_score DESC
        assert_eq!(report.priorities.len(), 3);
        assert!(report.priorities[0].impact_score >= report.priorities[1].impact_score);
        assert!(report.priorities[1].impact_score >= report.priorities[2].impact_score);
        assert!(
            report.priorities.iter().any(|p| p.code == "tilt_inter_game"),
            "expected tilt_inter_game in top priorities: {:?}",
            report.priorities
        );

        // 9. list_critical_moments filtering by tag and moment_ids
        let hanging_items = list_critical_moments(
            store.conn(),
            &CoachMomentsFilter {
                player_name: "valentin".into(),
                tag: Some("hanging_piece".into()),
                limit: 10,
                offset: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hanging_items.len(), 4);
        assert!(hanging_items[0].win_chance_loss >= hanging_items[1].win_chance_loss);
        assert_eq!(hanging_items[0].opening_eco.as_deref(), Some("B20"));

        let specific_ids = vec![
            "valentin_lichess.duckdb:6:84".to_string(),
            "valentin_lichess.duckdb:1:12".to_string(),
        ];
        let by_id = list_critical_moments(
            store.conn(),
            &CoachMomentsFilter {
                player_name: "Valentin".into(),
                moment_ids: Some(specific_ids),
                limit: 10,
                offset: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(by_id.len(), 2);
        assert_eq!(by_id[0].id, "valentin_lichess.duckdb:6:84");
        assert_eq!(by_id[1].id, "valentin_lichess.duckdb:1:12");
    }
}
