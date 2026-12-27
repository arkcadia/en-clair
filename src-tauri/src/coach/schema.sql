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

CREATE TABLE IF NOT EXISTS srs_review_logs (
    id VARCHAR PRIMARY KEY,
    moment_id VARCHAR NOT NULL,
    rating VARCHAR NOT NULL,
    wrong_attempts INTEGER NOT NULL DEFAULT 0,
    hint_level_used INTEGER NOT NULL DEFAULT 0,
    solve_time_sec DOUBLE,
    reviewed_at TIMESTAMP NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS explorer_cache (
    cache_key VARCHAR PRIMARY KEY,
    response_json VARCHAR NOT NULL,
    fetched_at TIMESTAMP NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS repertoire_sheets (
    sheet_key VARCHAR PRIMARY KEY,
    fen VARCHAR NOT NULL,
    player_color VARCHAR NOT NULL,
    opening_eco VARCHAR,
    opening_name VARCHAR,
    line_san VARCHAR NOT NULL,
    sheet_md VARCHAR NOT NULL,
    provider_used VARCHAR NOT NULL,
    model_used VARCHAR NOT NULL,
    generated_at TIMESTAMP NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS sparring_sessions (
    id VARCHAR PRIMARY KEY,
    player_name VARCHAR,
    scenario_kind VARCHAR,
    scenario_title VARCHAR,
    source_moment_id VARCHAR,
    start_fen VARCHAR,
    player_color VARCHAR,
    opponent_engine_name VARCHAR,
    opponent_is_maia BOOLEAN,
    referee_engine_name VARCHAR,
    watched_biases VARCHAR,
    moves_uci VARCHAR,
    moves_san VARCHAR,
    ply_count INTEGER,
    safety_net_triggers INTEGER,
    safety_net_heeded INTEGER,
    safety_net_ignored INTEGER,
    result VARCHAR,
    termination VARCHAR,
    started_at TIMESTAMP,
    finished_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS game_reviews (
    review_key VARCHAR PRIMARY KEY,
    engine_name VARCHAR,
    analysis_depth INTEGER,
    white_elo INTEGER,
    black_elo INTEGER,
    language VARCHAR,
    tone VARCHAR,
    review_json VARCHAR,
    created_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_analyzed_games_player_db
    ON analyzed_games (player_name, source_db);

CREATE INDEX IF NOT EXISTS idx_critical_moments_player_game
    ON critical_moments (player_name, source_db, source_game_id);
