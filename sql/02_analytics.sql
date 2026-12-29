-- 1. All-Time Top 10 Run Scorers (Strike Rate ke saath)
SELECT 
    p.player_name,
    COUNT(d.delivery_id) AS balls_faced,
    SUM(d.runs_batter) AS total_runs,
    ROUND((SUM(d.runs_batter)::NUMERIC / NULLIF(COUNT(d.delivery_id), 0)) * 100, 2) AS strike_rate
FROM fact_delivery d
JOIN dim_player p ON d.batter_id = p.player_id
GROUP BY p.player_name
HAVING COUNT(d.delivery_id) >= 500
ORDER BY total_runs DESC
LIMIT 10;

-- 2. All-Time Top 10 Wicket Takers (Economy Rate ke saath)
SELECT 
    p.player_name,
    SUM(d.is_wicket) AS total_wickets,
    ROUND((SUM(d.runs_total)::NUMERIC / NULLIF(COUNT(d.delivery_id) / 6.0, 0)), 2) AS economy_rate
FROM fact_delivery d
JOIN dim_player p ON d.bowler_id = p.player_id
WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field') 
   OR d.wicket_kind IS NULL
GROUP BY p.player_name
HAVING COUNT(d.delivery_id) >= 600
ORDER BY total_wickets DESC
LIMIT 10;

-- 3. Head-to-Head Matchup: Virat Kohli vs Jasprit Bumrah
SELECT 
    bat.player_name AS batter,
    bowl.player_name AS bowler,
    COUNT(d.delivery_id) AS balls,
    SUM(d.runs_batter) AS runs,
    SUM(d.is_wicket) AS dismissals,
    ROUND((SUM(d.runs_batter)::NUMERIC / NULLIF(COUNT(d.delivery_id), 0)) * 100, 2) AS strike_rate
FROM fact_delivery d
JOIN dim_player bat ON d.batter_id = bat.player_id
JOIN dim_player bowl ON d.bowler_id = bowl.player_id
WHERE bat.player_name = 'V Kohli' AND bowl.player_name = 'JJ Bumrah'
GROUP BY bat.player_name, bowl.player_name;

-- 4. Phase-Wise Scoring Trend (Powerplay vs Middle vs Death Overs)
SELECT 
    CASE 
        WHEN over_num BETWEEN 0 AND 5 THEN 'Powerplay (1-6)'
        WHEN over_num BETWEEN 6 AND 14 THEN 'Middle (7-15)'
        ELSE 'Death (16-20)'
    END AS match_phase,
    COUNT(delivery_id) AS balls,
    SUM(runs_total) AS total_runs,
    ROUND(AVG(runs_total) * 6, 2) AS run_rate,
    SUM(is_wicket) AS total_wickets
FROM fact_delivery
GROUP BY match_phase
ORDER BY run_rate ASC;

-- 5. Venue-Wise Average 1st Innings Score (Top 10 High-Scoring Grounds)
WITH first_innings AS (
    SELECT 
        m.venue_id,
        d.match_id,
        SUM(d.runs_total) AS innings_score
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    WHERE d.innings = 1
    GROUP BY m.venue_id, d.match_id
)
SELECT 
    v.venue_name,
    COUNT(fi.match_id) AS matches_played,
    ROUND(AVG(fi.innings_score), 1) AS avg_1st_inn_score
FROM first_innings fi
JOIN dim_venue v ON fi.venue_id = v.venue_id
GROUP BY v.venue_name
HAVING COUNT(fi.match_id) >= 15
ORDER BY avg_1st_inn_score DESC
LIMIT 10;