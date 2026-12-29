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
    player_of_match_id INT REFERENCES dim_player(player_id)
);

-- 3. Fact Delivery Table (295,732 rows)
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
    wicket_kind VARCHAR(50)
);

-- 4. Manual B-Tree Indexes (Fast Joins & Aggregations)
CREATE INDEX IF NOT EXISTS idx_delivery_match ON fact_delivery(match_id);
CREATE INDEX IF NOT EXISTS idx_delivery_batter ON fact_delivery(batter_id);
CREATE INDEX IF NOT EXISTS idx_delivery_bowler ON fact_delivery(bowler_id);
CREATE INDEX IF NOT EXISTS idx_match_season ON fact_match(season);