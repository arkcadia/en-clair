CREATE TABLE IF NOT EXISTS coach_meta (
    key VARCHAR PRIMARY KEY,
    value VARCHAR
);

INSERT INTO coach_meta (key, value)
VALUES ('schema_version', '1')
ON CONFLICT (key) DO NOTHING;

CREATE TABLE IF NOT EXISTS analyzed_games (
    source_db VARCHAR NOT NULL,
    source_game_id INTEGER NOT NULL,
    player_name VARCHAR NOT NULL,
    player_color VARCHAR NOT NULL,
    opponent_name VARCHAR,
    player_elo INTEGER,
    opponent_elo INTEGER,
    result VARCHAR NOT NULL,
    time_control VARCHAR,
    time_class VARCHAR NOT NULL,
    played_at TIMESTAMP,
    ply_count INTEGER,
    opening_eco VARCHAR,
    opening_name VARCHAR,
    acpl DOUBLE,
    accuracy DOUBLE,
    blunders INTEGER NOT NULL DEFAULT 0,
    mistakes INTEGER NOT NULL DEFAULT 0,
    inaccuracies INTEGER NOT NULL DEFAULT 0,
    engine_name VARCHAR,
    analysis_depth INTEGER,
    analyzed_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (source_db, source_game_id, player_name)
);

CREATE TABLE IF NOT EXISTS critical_moments (
    id VARCHAR PRIMARY KEY,
    source_db VARCHAR NOT NULL,
    source_game_id INTEGER NOT NULL,
    player_name VARCHAR NOT NULL,
    ply INTEGER NOT NULL,
    fen_before VARCHAR NOT NULL,
    played_uci VARCHAR NOT NULL,
    played_san VARCHAR NOT NULL,
    best_uci VARCHAR NOT NULL,
    best_san VARCHAR NOT NULL,
    best_pv_uci VARCHAR NOT NULL,
    eval_before_cp INTEGER NOT NULL,
    eval_after_cp INTEGER NOT NULL,
    win_chance_loss DOUBLE NOT NULL,
    severity VARCHAR NOT NULL,
    phase VARCHAR NOT NULL,
    clock_remaining_sec DOUBLE,
    move_time_sec DOUBLE,
    is_sacrifice BOOLEAN NOT NULL DEFAULT FALSE,
    tactical_tags VARCHAR NOT NULL DEFAULT '[]',
    concepts_json VARCHAR,
    explanation_md VARCHAR
);

CREATE TABLE IF NOT EXISTS srs_cards (
    moment_id VARCHAR PRIMARY KEY,
    due_at TIMESTAMP,
    stability DOUBLE,
    difficulty DOUBLE,
    reps INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    state VARCHAR NOT NULL DEFAULT 'new',
    last_review TIMESTAMP
);
