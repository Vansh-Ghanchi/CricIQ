-- ============================================================================
-- CricIQ Power BI Integration Layer (Idempotent)
--   * Extends fact_prediction_log with rich live ML context columns
--   * Creates BI snapshot tables for 2027 simulation, match replay WP curves,
--     model metrics, and calibration curves
--   * Exposes clean vw_bi_* views optimized for Power BI DirectQuery / Import
-- ============================================================================

-- 1. Enrich fact_prediction_log for complete ML auditability in Power BI
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS opp_prob NUMERIC(6,4);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS target_score INT;
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS current_score INT;
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS wickets_fallen INT;
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS overs_bowled NUMERIC(4,1);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS crr NUMERIC(5,2);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS rrr NUMERIC(5,2);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS xi_net_diff NUMERIC(6,3);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS dew_risk VARCHAR(20);
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS top_drivers_json JSONB;
ALTER TABLE fact_prediction_log ADD COLUMN IF NOT EXISTS auto_logged BOOLEAN DEFAULT TRUE;

-- 2. IPL 2027 Monte Carlo Simulation Snapshots
CREATE TABLE IF NOT EXISTS fact_ipl_2027_simulation (
    id SERIAL PRIMARY KEY,
    sim_run_id INT NOT NULL,
    run_at TIMESTAMPTZ DEFAULT NOW(),
    n_sims INT NOT NULL,
    what_if_out TEXT DEFAULT '',
    team_name VARCHAR(100) NOT NULL,
    captain VARCHAR(100),
    head_coach VARCHAR(100),
    elo NUMERIC(6,1),
    xi_bat NUMERIC(6,3),
    xi_bowl NUMERIC(6,3),
    xi_net NUMERIC(6,3),
    proj_wins NUMERIC(5,2),
    playoff_pct NUMERIC(5,1),
    final_pct NUMERIC(5,1),
    title_pct NUMERIC(5,1)
);
CREATE INDEX IF NOT EXISTS idx_sim2027_run_id ON fact_ipl_2027_simulation(sim_run_id DESC);

-- 3. Post-Match Ball-by-Ball Win Probability Curve Archive
CREATE TABLE IF NOT EXISTS fact_match_replay_wp (
    match_id INT NOT NULL REFERENCES fact_match(match_id) ON DELETE CASCADE,
    ball_seq INT NOT NULL,
    innings INT NOT NULL,
    over_num INT NOT NULL,
    ball_num INT NOT NULL,
    over_ball VARCHAR(20) NOT NULL,
    batting_team VARCHAR(100),
    batter VARCHAR(100),
    bowler VARCHAR(100),
    runs_total INT,
    is_wicket INT,
    current_score INT,
    wickets_fallen INT,
    chaser_wp_pct NUMERIC(5,1),
    delta_wp_pct NUMERIC(5,1),
    saved_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (match_id, ball_seq)
);
CREATE INDEX IF NOT EXISTS idx_replay_wp_saved ON fact_match_replay_wp(saved_at DESC);

-- 4. ML Validation Metrics & Calibration Tables (synced from JSON artifacts)
CREATE TABLE IF NOT EXISTS fact_model_metrics_bi (
    model_key VARCHAR(40) PRIMARY KEY,
    algorithm VARCHAR(80),
    features TEXT,
    group_accuracy NUMERIC(6,4),
    group_roc_auc NUMERIC(6,4),
    group_mae NUMERIC(6,2),
    group_r2 NUMERIC(6,4),
    cv_time_accuracy NUMERIC(6,4),
    cv_time_roc_auc NUMERIC(6,4),
    cv_time_logloss NUMERIC(6,4),
    cv_time_brier NUMERIC(6,4),
    cv_time_mae NUMERIC(6,2),
    cv_time_r2 NUMERIC(6,4),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fact_calibration_bi (
    model_key VARCHAR(40) NOT NULL,
    bin_idx INT NOT NULL,
    predicted_pct NUMERIC(5,1) NOT NULL,
    actual_pct NUMERIC(5,1) NOT NULL,
    n_samples INT NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (model_key, bin_idx)
);

-- ============================================================================
-- 5. Power BI DirectQuery Views (vw_bi_*)
-- ============================================================================

-- 5a. Matches Fact View (canonical venue + stadium metadata)
CREATE OR REPLACE VIEW vw_bi_matches AS
SELECT
    m.match_id,
    m.match_date,
    m.season::INT AS season_year,
    m.stage,
    COALESCE(m.method, 'Standard') AS match_method,
    COALESCE(v.canonical_venue, v.venue_name) AS venue_name,
    vm.city,
    vm.home_team,
    vm.soil_type,
    vm.pitch_nature,
    t1.team_name AS team1,
    t2.team_name AS team2,
    tw.team_name AS toss_winner,
    m.toss_decision,
    w.team_name AS winner,
    m.result_type,
    m.result_margin,
    pom.player_name AS player_of_match,
    CASE
        WHEN m.result_type IN ('runs', 'wickets') AND (
            (tw.team_name = w.team_name AND LOWER(m.toss_decision) = 'field') OR
            (tw.team_name <> w.team_name AND LOWER(m.toss_decision) = 'bat')
        ) THEN 1
        WHEN m.result_type IN ('runs', 'wickets') THEN 0
        ELSE NULL
    END AS chaser_won_reg
FROM fact_match m
JOIN dim_venue v ON m.venue_id = v.venue_id
LEFT JOIN dim_venue_meta vm ON COALESCE(v.canonical_venue, v.venue_name) = vm.canonical_venue
JOIN dim_team t1 ON m.team1_id = t1.team_id
JOIN dim_team t2 ON m.team2_id = t2.team_id
LEFT JOIN dim_team tw ON m.toss_winner_id = tw.team_id
LEFT JOIN dim_team w ON m.winner_id = w.team_id
LEFT JOIN dim_player pom ON m.player_of_match_id = pom.player_id;

-- 5b. Venue Analytics View
CREATE OR REPLACE VIEW vw_bi_venue_analytics AS
WITH match_res AS (
    SELECT
        venue_name,
        COUNT(*) AS total_matches,
        COUNT(*) FILTER (WHERE chaser_won_reg = 0) AS bat_first_won,
        COUNT(*) FILTER (WHERE chaser_won_reg = 1) AS chasing_won,
        COUNT(*) FILTER (WHERE result_type = 'tie') AS ties_super_over,
        COUNT(*) FILTER (WHERE result_type = 'no result') AS no_result
    FROM vw_bi_matches
    GROUP BY venue_name
),
inn_avgs AS (
    SELECT
        venue_name,
        ROUND(AVG(runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 1) AS avg_inn1_score,
        ROUND(AVG(runs) FILTER (WHERE innings = 2 AND legal_balls >= 114), 1) AS avg_inn2_score,
        ROUND(AVG(pp_runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 1) AS avg_inn1_pp,
        ROUND(AVG(mid_runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 1) AS avg_inn1_mid,
        ROUND(AVG(death_runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 1) AS avg_inn1_death,
        COALESCE(SUM(runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 0) AS inn1_runs_sum,
        COUNT(*) FILTER (WHERE innings = 1 AND legal_balls >= 114) AS inn1_count,
        COALESCE(SUM(runs) FILTER (WHERE innings = 2 AND legal_balls >= 114), 0) AS inn2_runs_sum,
        COUNT(*) FILTER (WHERE innings = 2 AND legal_balls >= 114) AS inn2_count
    FROM mv_innings_summary
    GROUP BY venue_name
),
ps AS (
    SELECT
        COALESCE(v.canonical_venue, v.venue_name) AS venue_name,
        COALESCE(SUM(d.is_wicket) FILTER (
            WHERE pm.bowling_type = 'Pace'
              AND (d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out') OR d.wicket_kind IS NULL)
        ), 0) AS pace_wkts,
        COALESCE(SUM(d.is_wicket) FILTER (
            WHERE pm.bowling_type = 'Spin'
              AND (d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out') OR d.wicket_kind IS NULL)
        ), 0) AS spin_wkts
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    JOIN dim_venue v ON m.venue_id = v.venue_id
    JOIN dim_player p ON d.bowler_id = p.player_id
    JOIN dim_player_meta pm ON p.player_name = pm.player_name
    WHERE d.innings IN (1, 2)
    GROUP BY COALESCE(v.canonical_venue, v.venue_name)
)
SELECT
    mr.venue_name,
    vm.city,
    vm.home_team,
    vm.straight_m,
    vm.square_m,
    vm.altitude_m,
    vm.soil_type,
    vm.pitch_nature,
    mr.total_matches,
    mr.bat_first_won,
    mr.chasing_won,
    mr.ties_super_over,
    mr.no_result,
    ROUND(mr.chasing_won::NUMERIC * 100.0 / NULLIF(mr.bat_first_won + mr.chasing_won, 0), 1) AS chase_win_pct,
    ia.avg_inn1_score,
    ia.avg_inn2_score,
    ia.avg_inn1_pp,
    ia.avg_inn1_mid,
    ia.avg_inn1_death,
    COALESCE(ps.pace_wkts, 0) AS pace_wkts,
    COALESCE(ps.spin_wkts, 0) AS spin_wkts,
    ROUND(COALESCE(ps.spin_wkts, 0)::NUMERIC * 100.0 / NULLIF(COALESCE(ps.pace_wkts, 0) + COALESCE(ps.spin_wkts, 0), 0), 1) AS spin_wkt_share_pct,
    COALESCE(ia.inn1_runs_sum, 0) AS inn1_runs_sum,
    COALESCE(ia.inn1_count, 0) AS inn1_count,
    COALESCE(ia.inn2_runs_sum, 0) AS inn2_runs_sum,
    COALESCE(ia.inn2_count, 0) AS inn2_count
FROM match_res mr
LEFT JOIN dim_venue_meta vm ON mr.venue_name = vm.canonical_venue
LEFT JOIN inn_avgs ia ON mr.venue_name = ia.venue_name
LEFT JOIN ps ON mr.venue_name = ps.venue_name;

-- 5c. Team Performance Summary View
CREATE OR REPLACE VIEW vw_bi_team_performance AS
WITH team_matches AS (
    SELECT team1 AS team_name, winner, stage, venue_name, result_type FROM vw_bi_matches
    UNION ALL
    SELECT team2 AS team_name, winner, stage, venue_name, result_type FROM vw_bi_matches
),
home_v AS (
    SELECT home_team, canonical_venue FROM dim_venue_meta WHERE home_team IS NOT NULL
)
SELECT
    tm.team_name,
    COUNT(*) AS total_matches,
    COUNT(*) FILTER (WHERE tm.winner = tm.team_name) AS wins,
    COUNT(*) FILTER (WHERE tm.winner IS NOT NULL AND tm.winner <> tm.team_name) AS losses,
    ROUND(COUNT(*) FILTER (WHERE tm.winner = tm.team_name)::NUMERIC * 100.0 / NULLIF(COUNT(*) FILTER (WHERE tm.winner IS NOT NULL), 0), 1) AS win_pct,
    COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM home_v h WHERE h.home_team = tm.team_name AND h.canonical_venue = tm.venue_name)) AS home_matches,
    ROUND(COUNT(*) FILTER (WHERE tm.winner = tm.team_name AND EXISTS (SELECT 1 FROM home_v h WHERE h.home_team = tm.team_name AND h.canonical_venue = tm.venue_name))::NUMERIC * 100.0 /
          NULLIF(COUNT(*) FILTER (WHERE tm.winner IS NOT NULL AND EXISTS (SELECT 1 FROM home_v h WHERE h.home_team = tm.team_name AND h.canonical_venue = tm.venue_name)), 0), 1) AS home_win_pct,
    COUNT(*) FILTER (WHERE tm.stage <> 'League') AS playoff_matches,
    ROUND(COUNT(*) FILTER (WHERE tm.winner = tm.team_name AND tm.stage <> 'League')::NUMERIC * 100.0 /
          NULLIF(COUNT(*) FILTER (WHERE tm.winner IS NOT NULL AND tm.stage <> 'League'), 0), 1) AS playoff_win_pct
FROM team_matches tm
GROUP BY tm.team_name;

-- 5d. Player Phase Stats View (enriched with Pace/Spin metadata)
CREATE OR REPLACE VIEW vw_bi_player_phase_stats AS
SELECT
    ps.role_type,
    ps.player_name,
    ps.phase,
    pm.bowling_type,
    pm.bowling_style,
    ps.runs,
    ps.balls,
    ps.wickets,
    ps.dots,
    ps.fours,
    ps.sixes,
    CASE WHEN ps.role_type = 'batting' AND ps.balls > 0 THEN ROUND(ps.runs::NUMERIC * 100.0 / ps.balls, 1) ELSE NULL END AS strike_rate,
    CASE WHEN ps.role_type = 'bowling' AND ps.balls > 0 THEN ROUND(ps.runs::NUMERIC * 6.0 / ps.balls, 2) ELSE NULL END AS economy,
    CASE WHEN ps.balls > 0 THEN ROUND(ps.dots::NUMERIC * 100.0 / ps.balls, 1) ELSE NULL END AS dot_pct,
    CASE ps.phase
        WHEN 'Powerplay (1-6)' THEN 1
        WHEN 'Middle (7-15)' THEN 2
        WHEN 'Death (16-20)' THEN 3
        ELSE 99
    END AS phase_order
FROM mv_player_phase_stats ps
LEFT JOIN dim_player_meta pm ON ps.player_name = pm.player_name;

-- 5e. Live ML Prediction Audit View (auto-synced from Streamlit)
CREATE OR REPLACE VIEW vw_bi_prediction_audit AS
SELECT
    id,
    created_at,
    match_date,
    stage,
    team1,
    team2,
    venue_name,
    model_name,
    model_version,
    ROUND(predicted_prob * 100, 1) AS team1_prob_pct,
    ROUND(COALESCE(opp_prob, 1 - predicted_prob) * 100, 1) AS team2_prob_pct,
    CASE
        WHEN predicted_prob IS NOT NULL AND predicted_prob >= 0.5 THEN team1
        WHEN predicted_prob IS NOT NULL THEN team2
        ELSE NULL
    END AS predicted_winner,
    predicted_score,
    target_score,
    current_score,
    wickets_fallen,
    overs_bowled,
    crr,
    rrr,
    xi_net_diff,
    dew_risk,
    context_note,
    actual_outcome,
    is_correct,
    CASE
        WHEN predicted_prob IS NOT NULL AND actual_outcome IS NOT NULL THEN
            ROUND(POWER(predicted_prob - CASE WHEN actual_outcome = team1 THEN 1.0 ELSE 0.0 END, 2), 4)
        ELSE NULL
    END AS brier_error,
    CASE
        WHEN predicted_score IS NOT NULL AND actual_outcome ~ '^[0-9]+(\.[0-9]+)?$' THEN
            ROUND(ABS(actual_outcome::NUMERIC - predicted_score), 1)
        ELSE NULL
    END AS score_abs_error,
    auto_logged
FROM fact_prediction_log;

-- 5f. Latest IPL 2027 Monte Carlo Projection View
CREATE OR REPLACE VIEW vw_bi_latest_2027_projection AS
SELECT
    sim_run_id, run_at, n_sims, what_if_out,
    team_name, captain, head_coach, elo,
    xi_bat, xi_bowl, xi_net,
    proj_wins, playoff_pct, final_pct, title_pct
FROM fact_ipl_2027_simulation
WHERE sim_run_id = (SELECT MAX(sim_run_id) FROM fact_ipl_2027_simulation);

-- 5g. IPL 2027 Squads & Coaching Staff View
CREATE OR REPLACE VIEW vw_bi_squads_2027 AS
SELECT
    sq.team_name,
    sq.player_name,
    sq.db_player_name,
    sq.role,
    sq.is_overseas,
    sq.acquisition_type,
    sq.price_cr,
    sq.is_captain,
    sq.is_available,
    sq.note,
    pm.bowling_type,
    pm.bowling_style,
    st.captain AS team_captain,
    st.head_coach,
    st.mentor,
    st.purse_remaining_cr
FROM dim_squad_2027 sq
JOIN dim_franchise_staff_2027 st ON sq.team_name = st.team_name
LEFT JOIN dim_player_meta pm ON sq.db_player_name = pm.player_name;

-- 5h. Global Recent T20 Form View
CREATE OR REPLACE VIEW vw_bi_global_t20_180d AS
SELECT player_name, matches, runs, balls, sr, wickets, runs_conceded, balls_bowled, last_played
FROM mv_global_t20_180d;

-- 5i. Match Replay Win Probability Curve View (joined with match metadata)
CREATE OR REPLACE VIEW vw_bi_match_replay_wp AS
SELECT
    wp.match_id,
    m.match_date,
    m.season_year,
    m.stage,
    m.venue_name,
    m.team1,
    m.team2,
    m.winner,
    wp.ball_seq,
    wp.innings,
    wp.over_num,
    wp.ball_num,
    wp.over_ball,
    wp.batting_team,
    wp.batter,
    wp.bowler,
    wp.runs_total,
    wp.is_wicket,
    wp.current_score,
    wp.wickets_fallen,
    wp.chaser_wp_pct,
    wp.delta_wp_pct,
    wp.saved_at
FROM fact_match_replay_wp wp
JOIN vw_bi_matches m ON wp.match_id = m.match_id;

-- 5j. Venue Era Shift Materialized View & DirectQuery View (Pre-Impact Sub 2008-2022 vs Impact-Sub Era 2023-2026)
-- Materialized to avoid scanning 295K+ fact_delivery rows on every Power BI DirectQuery filter (~550ms -> ~4ms).
-- Includes inn1_runs_sum & inn1_count so Power BI computes TRUE match-weighted era averages (no Simpson's Paradox).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relname = 'mv_venue_era_split' AND c.relkind = 'm'
    ) AND NOT EXISTS (
        SELECT 1 FROM pg_attribute a
        JOIN pg_class c ON a.attrelid = c.oid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relname = 'mv_venue_era_split' AND a.attname = 'inn1_runs_sum'
    ) THEN
        DROP VIEW IF EXISTS vw_bi_venue_era_split;
        DROP MATERIALIZED VIEW mv_venue_era_split;
    END IF;
END $$;

CREATE MATERIALIZED VIEW IF NOT EXISTS mv_venue_era_split AS
WITH inn_stats AS (
    SELECT
        m.match_id,
        COALESCE(v.canonical_venue, v.venue_name) AS venue_name,
        CAST(LEFT(m.season, 4) AS INT) AS season_yr,
        d.innings,
        SUM(d.runs_total) AS runs,
        COUNT(*) FILTER (WHERE d.runs_batter IN (4, 6)) AS boundaries,
        COUNT(*) FILTER (
            WHERE d.runs_total = 0
              AND (d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%'))
        ) AS dots,
        COUNT(*) FILTER (
            WHERE d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
        ) AS legal_balls,
        MAX(d.batting_team_id) AS batting_team_id,
        MAX(m.winner_id) AS winner_id,
        MAX(m.result_type) AS result_type
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    JOIN dim_venue v ON m.venue_id = v.venue_id
    WHERE d.innings IN (1, 2)
    GROUP BY m.match_id, COALESCE(v.canonical_venue, v.venue_name), CAST(LEFT(m.season, 4) AS INT), d.innings
)
SELECT
    venue_name,
    CASE WHEN season_yr >= 2023 THEN 'Impact-Sub Era (2023-26)' ELSE 'Pre-Impact Sub (2008-22)' END AS era,
    COUNT(DISTINCT match_id) AS matches,
    ROUND(AVG(runs) FILTER (WHERE innings = 1 AND legal_balls >= 114)::NUMERIC, 1) AS avg_inn1,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE innings = 2 AND result_type IN ('runs', 'wickets') AND batting_team_id = winner_id)
        / NULLIF(COUNT(*) FILTER (WHERE innings = 2 AND result_type IN ('runs', 'wickets')), 0),
        1
    ) AS chase_win_pct,
    ROUND(100.0 * SUM(boundaries) / NULLIF(SUM(legal_balls), 0), 1) AS boundary_pct,
    ROUND(100.0 * SUM(dots) / NULLIF(SUM(legal_balls), 0), 1) AS dot_pct,
    COALESCE(SUM(runs) FILTER (WHERE innings = 1 AND legal_balls >= 114), 0) AS inn1_runs_sum,
    COUNT(*) FILTER (WHERE innings = 1 AND legal_balls >= 114) AS inn1_count
FROM inn_stats
GROUP BY venue_name, CASE WHEN season_yr >= 2023 THEN 'Impact-Sub Era (2023-26)' ELSE 'Pre-Impact Sub (2008-22)' END;

CREATE UNIQUE INDEX IF NOT EXISTS ux_mv_venue_era_split
    ON mv_venue_era_split(venue_name, era);

CREATE OR REPLACE VIEW vw_bi_venue_era_split AS
SELECT venue_name, era, matches, avg_inn1, chase_win_pct, boundary_pct, dot_pct, inn1_runs_sum, inn1_count
FROM mv_venue_era_split;

-- 5k. IPL 2027 Squad Depth & Role Balance View
CREATE OR REPLACE VIEW vw_bi_squad_depth_2027 AS
SELECT
    sq.team_name,
    COUNT(*) AS squad_size,
    COUNT(*) FILTER (WHERE sq.is_overseas) AS overseas_count,
    COUNT(*) FILTER (WHERE sq.role = 'Batter') AS batters,
    COUNT(*) FILTER (WHERE sq.role = 'WK-Batter') AS wicketkeepers,
    COUNT(*) FILTER (WHERE sq.role = 'All-Rounder') AS all_rounders,
    COUNT(*) FILTER (WHERE sq.role = 'Bowler') AS bowlers,
    COUNT(*) FILTER (WHERE sq.db_player_name IS NOT NULL) AS mapped_db_players,
    COUNT(*) FILTER (WHERE LOWER(COALESCE(sq.acquisition_type, '')) LIKE '%retain%') AS retained_count,
    COUNT(*) FILTER (WHERE LOWER(COALESCE(sq.acquisition_type, '')) NOT LIKE '%retain%') AS auction_or_trade_count,
    st.captain,
    st.head_coach,
    st.purse_remaining_cr
FROM dim_squad_2027 sq
JOIN dim_franchise_staff_2027 st ON sq.team_name = st.team_name
GROUP BY sq.team_name, st.captain, st.head_coach, st.purse_remaining_cr;

-- 5l. Scouting Value Tables & DirectQuery Views (xRuns/RAE & RSB, synced by src/bi_sync.py)
CREATE TABLE IF NOT EXISTS fact_batting_scouting_bi (
    player_name VARCHAR(100) PRIMARY KEY,
    era_label VARCHAR(30) NOT NULL,
    role_archetype VARCHAR(40),
    runs INT,
    balls INT,
    strike_rate NUMERIC(6,1),
    xruns NUMERIC(7,1),
    rae NUMERIC(7,1),
    rae_per_100b NUMERIC(6,1),
    avg_entry_over NUMERIC(4,1),
    pp_pct NUMERIC(5,1),
    mid_pct NUMERIC(5,1),
    death_pct NUMERIC(5,1),
    boundary_pct NUMERIC(5,1),
    dot_pct NUMERIC(5,1),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fact_bowling_scouting_bi (
    player_name VARCHAR(100) PRIMARY KEY,
    era_label VARCHAR(30) NOT NULL,
    bowling_type VARCHAR(20),
    role_archetype VARCHAR(40),
    overs VARCHAR(10),
    wickets INT,
    economy NUMERIC(5,2),
    xeconomy NUMERIC(5,2),
    rsb NUMERIC(7,1),
    rsb_per_over NUMERIC(5,2),
    bowl_sr NUMERIC(5,1),
    dot_pct NUMERIC(5,1),
    pp_pct NUMERIC(5,1),
    mid_pct NUMERIC(5,1),
    death_pct NUMERIC(5,1),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE OR REPLACE VIEW vw_bi_batting_scouting AS
SELECT * FROM fact_batting_scouting_bi ORDER BY rae DESC;

CREATE OR REPLACE VIEW vw_bi_bowling_scouting AS
SELECT * FROM fact_bowling_scouting_bi ORDER BY rsb DESC;
