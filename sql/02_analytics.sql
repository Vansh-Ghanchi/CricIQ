-- Official T20/IPL rules applied across all queries:
--   * Regulation innings only (innings IN (1, 2); excludes Super Overs)
--   * Batter balls faced exclude wides
--   * Bowler legal balls exclude wides and no-balls
--   * Bowler runs conceded exclude byes and leg-byes

-- 1. All-Time Top 10 Run Scorers (with official Strike Rate)
SELECT
    p.player_name,
    COUNT(*) FILTER (
        WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%'
    ) AS balls_faced,
    SUM(d.runs_batter) AS total_runs,
    ROUND(
        SUM(d.runs_batter)::NUMERIC * 100.0 /
        NULLIF(COUNT(*) FILTER (
            WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%'
        ), 0),
        2
    ) AS strike_rate
FROM fact_delivery d
JOIN dim_player p ON d.batter_id = p.player_id
WHERE d.innings IN (1, 2)
GROUP BY p.player_name
HAVING COUNT(*) FILTER (
    WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%'
) >= 500
ORDER BY total_runs DESC
LIMIT 10;

-- 2. All-Time Top 10 Wicket Takers (with official Economy Rate)
SELECT
    p.player_name,
    SUM(d.is_wicket) FILTER (
        WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field')
           OR d.wicket_kind IS NULL
    ) AS total_wickets,
    ROUND(
        SUM(
            d.runs_total - CASE
                WHEN d.extras_type IN ('byes', 'legbyes') THEN d.runs_extras
                WHEN d.extras_type IN ('byes+noballs', 'legbyes+noballs') THEN GREATEST(d.runs_extras - 1, 0)
                ELSE 0
            END
        )::NUMERIC /
        NULLIF(COUNT(*) FILTER (
            WHERE d.extras_type IS NULL
               OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
        ) / 6.0, 0),
        2
    ) AS economy_rate
FROM fact_delivery d
JOIN dim_player p ON d.bowler_id = p.player_id
WHERE d.innings IN (1, 2)
GROUP BY p.player_name
HAVING COUNT(*) FILTER (
    WHERE d.extras_type IS NULL
       OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
) >= 600
ORDER BY total_wickets DESC
LIMIT 10;

-- 3. Head-to-Head Matchup: Virat Kohli vs Jasprit Bumrah
SELECT
    bat.player_name AS batter,
    bowl.player_name AS bowler,
    COUNT(*) FILTER (
        WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%'
    ) AS balls,
    SUM(d.runs_batter) AS runs,
    SUM(d.is_wicket) FILTER (
        WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field')
           OR d.wicket_kind IS NULL
    ) AS dismissals,
    ROUND(
        SUM(d.runs_batter)::NUMERIC * 100.0 /
        NULLIF(COUNT(*) FILTER (
            WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%'
        ), 0),
        2
    ) AS strike_rate
FROM fact_delivery d
JOIN dim_player bat ON d.batter_id = bat.player_id
JOIN dim_player bowl ON d.bowler_id = bowl.player_id
WHERE d.innings IN (1, 2)
  AND bat.player_name = 'V Kohli'
  AND bowl.player_name = 'JJ Bumrah'
GROUP BY bat.player_name, bowl.player_name;

-- 4. Phase-Wise Scoring Trend (Powerplay vs Middle vs Death Overs)
SELECT
    CASE
        WHEN over_num BETWEEN 0 AND 5 THEN 'Powerplay (1-6)'
        WHEN over_num BETWEEN 6 AND 14 THEN 'Middle (7-15)'
        ELSE 'Death (16-20)'
    END AS match_phase,
    COUNT(*) FILTER (
        WHERE extras_type IS NULL
           OR (extras_type NOT LIKE '%wides%' AND extras_type NOT LIKE '%noballs%')
    ) AS legal_balls,
    SUM(runs_total) AS total_runs,
    ROUND(
        SUM(runs_total)::NUMERIC * 6.0 /
        NULLIF(COUNT(*) FILTER (
            WHERE extras_type IS NULL
               OR (extras_type NOT LIKE '%wides%' AND extras_type NOT LIKE '%noballs%')
        ), 0),
        2
    ) AS run_rate,
    SUM(is_wicket) AS total_wickets
FROM fact_delivery
WHERE innings IN (1, 2)
GROUP BY match_phase
ORDER BY run_rate ASC;

-- 5. Canonical Venue-Wise Average 1st Innings Score (full innings, >= 15 matches)
WITH first_innings AS (
    SELECT
        CASE v.venue_name
            WHEN 'Feroz Shah Kotla' THEN 'Arun Jaitley Stadium'
            WHEN 'Sardar Patel Stadium' THEN 'Narendra Modi Stadium'
            WHEN 'Punjab Cricket Association Stadium' THEN 'IS Bindra Stadium, Mohali'
            WHEN 'Punjab Cricket Association IS Bindra Stadium' THEN 'IS Bindra Stadium, Mohali'
            WHEN 'Subrata Roy Sahara Stadium' THEN 'Maharashtra Cricket Association Stadium'
            WHEN 'Zayed Cricket Stadium' THEN 'Sheikh Zayed Stadium'
            ELSE v.venue_name
        END AS canonical_venue,
        d.match_id,
        SUM(d.runs_total) AS innings_score,
        SUM(d.is_wicket) AS wickets_lost,
        COUNT(*) FILTER (
            WHERE d.extras_type IS NULL
               OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
        ) AS legal_balls
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    JOIN dim_venue v ON m.venue_id = v.venue_id
    WHERE d.innings = 1
    GROUP BY canonical_venue, d.match_id
    HAVING COUNT(*) FILTER (
        WHERE d.extras_type IS NULL
           OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
    ) >= 114 OR SUM(d.is_wicket) = 10
)
SELECT
    canonical_venue AS venue_name,
    COUNT(match_id) AS matches_played,
    ROUND(AVG(innings_score), 1) AS avg_1st_inn_score
FROM first_innings
GROUP BY canonical_venue
HAVING COUNT(match_id) >= 15
ORDER BY avg_1st_inn_score DESC
LIMIT 10;
