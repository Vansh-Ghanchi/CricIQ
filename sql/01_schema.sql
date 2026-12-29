-- 1. Dimension Tables
CREATE TABLE IF NOT EXISTS dim_team (
    team_id SERIAL PRIMARY KEY,
    team_name VARCHAR(100) UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_venue (
    venue_id SERIAL PRIMARY KEY,
    venue_name VARCHAR(150) UNIQUE NOT NULL,
    city VARCHAR(100)
);

CREATE TABLE IF NOT EXISTS dim_player (
    player_id SERIAL PRIMARY KEY,
    player_name VARCHAR(100) UNIQUE NOT NULL
);

-- 2. Fact Match Table
CREATE TABLE IF NOT EXISTS fact_match (
    match_id INT PRIMARY KEY,
    match_date DATE NOT NULL,
    season VARCHAR(20) NOT NULL,
    venue_id INT REFERENCES dim_venue(venue_id),
    team1_id INT REFERENCES dim_team(team_id),
    team2_id INT REFERENCES dim_team(team_id),
    toss_winner_id INT REFERENCES dim_team(team_id),
    toss_decision VARCHAR(20),
    winner_id INT REFERENCES dim_team(team_id),
    result_type VARCHAR(30),
    result_margin NUMERIC,
    player_of_match_id INT REFERENCES dim_player(player_id),
    stage VARCHAR(40),
    method VARCHAR(20)
);

-- 3. Fact Delivery Table (295,732 total rows incl. 175 Super Over deliveries; 295,557 regulation deliveries)
CREATE TABLE IF NOT EXISTS fact_delivery (
    delivery_id BIGSERIAL PRIMARY KEY,
    match_id INT REFERENCES fact_match(match_id),
    innings INT NOT NULL,
    batting_team_id INT REFERENCES dim_team(team_id),
    over_num INT NOT NULL,
    ball_num INT NOT NULL,
    batter_id INT REFERENCES dim_player(player_id),
    bowler_id INT REFERENCES dim_player(player_id),
    non_striker_id INT REFERENCES dim_player(player_id),
    runs_batter INT DEFAULT 0,
    runs_extras INT DEFAULT 0,
    runs_total INT DEFAULT 0,
    is_wicket INT DEFAULT 0,
    player_out_id INT REFERENCES dim_player(player_id),
    wicket_kind VARCHAR(50),
    extras_type VARCHAR(30)
);

-- 4. Fact Global T20 Form Table (T20I / BBL / SA20 / ILT20 player-match aggregates)
CREATE TABLE IF NOT EXISTS fact_global_t20_form (
    id SERIAL PRIMARY KEY,
    match_id VARCHAR(50) NOT NULL,
    match_date DATE NOT NULL,
    league VARCHAR(30),
    player_name VARCHAR(100) NOT NULL,
    runs_scored INT DEFAULT 0,
    balls_faced INT DEFAULT 0,
    wickets_taken INT DEFAULT 0,
    runs_conceded INT DEFAULT 0,
    balls_bowled INT DEFAULT 0
);

-- 5. Prediction Audit Log Table (tracks live/manual predictions vs actual outcomes)
CREATE TABLE IF NOT EXISTS fact_prediction_log (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    match_date DATE,
    stage VARCHAR(30) NOT NULL,
    team1 VARCHAR(100),
    team2 VARCHAR(100),
    venue_name VARCHAR(150),
    model_name VARCHAR(80),
    model_version VARCHAR(20) DEFAULT 'v2',
    predicted_prob NUMERIC(6,4),
    predicted_score NUMERIC(6,1),
    context_note VARCHAR(250),
    actual_outcome VARCHAR(60),
    is_correct BOOLEAN
);

-- 6. IPL 2027 Auction Squads & Coaching Staff Tables
CREATE TABLE IF NOT EXISTS dim_squad_2027 (
    id SERIAL PRIMARY KEY,
    team_name VARCHAR(100) NOT NULL,
    player_name VARCHAR(100) NOT NULL,
    db_player_name VARCHAR(100),
    role VARCHAR(30),
    is_overseas BOOLEAN DEFAULT FALSE,
    acquisition_type VARCHAR(30),
    price_cr NUMERIC(6,2),
    is_captain BOOLEAN DEFAULT FALSE,
    is_available BOOLEAN DEFAULT TRUE,
    note VARCHAR(120),
    UNIQUE (team_name, player_name)
);

CREATE TABLE IF NOT EXISTS dim_franchise_staff_2027 (
    team_name VARCHAR(100) PRIMARY KEY,
    captain VARCHAR(100),
    vc_note VARCHAR(150),
    head_coach VARCHAR(100),
    batting_coach VARCHAR(150),
    bowling_coach VARCHAR(150),
    fielding_coach VARCHAR(100),
    mentor VARCHAR(120),
    purse_remaining_cr NUMERIC(6,2),
    squad_size INT,
    overseas_count INT
);

CREATE TABLE IF NOT EXISTS dim_venue_meta (
    canonical_venue VARCHAR(150) PRIMARY KEY,
    home_team VARCHAR(100),
    city VARCHAR(100),
    straight_m VARCHAR(30),
    square_m VARCHAR(30),
    altitude_m INT,
    soil_type VARCHAR(60),
    pitch_nature VARCHAR(80),
    notes VARCHAR(250)
);

CREATE TABLE IF NOT EXISTS dim_player_meta (
    player_name VARCHAR(100) PRIMARY KEY REFERENCES dim_player(player_name) ON UPDATE CASCADE ON DELETE CASCADE,
    bowling_type VARCHAR(10) NOT NULL CHECK (bowling_type IN ('Pace', 'Spin')),
    bowling_style VARCHAR(50)
);

-- 7. Manual B-Tree Indexes (Fast Joins & Aggregations)
CREATE INDEX IF NOT EXISTS idx_delivery_match ON fact_delivery(match_id);
CREATE INDEX IF NOT EXISTS idx_delivery_batter ON fact_delivery(batter_id);
CREATE INDEX IF NOT EXISTS idx_delivery_bowler ON fact_delivery(bowler_id);
CREATE INDEX IF NOT EXISTS idx_match_season ON fact_match(season);
CREATE INDEX IF NOT EXISTS idx_global_t20_date ON fact_global_t20_form(match_date);
CREATE INDEX IF NOT EXISTS idx_global_t20_player ON fact_global_t20_form(player_name);
CREATE INDEX IF NOT EXISTS idx_pred_log_stage ON fact_prediction_log(stage);
