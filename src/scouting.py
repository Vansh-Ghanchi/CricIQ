"""BCCI / IPL-franchise-standard scouting analytics: Expected Runs (xRuns/RAE), Expected Economy (RSB), Roles, WPA & Opposition Dossier."""
import numpy as np
import pandas as pd
from sqlalchemy import text

_NON_BOWLER_WKTS = ("run out", "retired hurt", "obstructing the field", "retired out")


def compute_match_wpa(wp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact Win Probability Added (WPA) per batter & bowler from a chase replay DataFrame.

    Sign convention (standard cricket analytics):
      - Batter WPA = +sum(delta_wp_pct)  (positive helps chasing team win)
      - Bowler WPA = -sum(delta_wp_pct)  (positive helps defending team win)
    """
    if wp_df is None or len(wp_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    df = wp_df.copy()
    bat = (
        df.groupby("batter", as_index=False)
        .agg(
            Balls=("ball_seq", "count"),
            Runs=("runs_total", "sum"),
            WPA=("delta_wp_pct", "sum"),
        )
        .sort_values("WPA", ascending=False)
        .reset_index(drop=True)
    )
    bat["WPA"] = bat["WPA"].round(1)
    bat["WPA / Ball"] = (bat["WPA"] / bat["Balls"].replace(0, np.nan)).round(2)

    bowl = (
        df.groupby("bowler", as_index=False)
        .agg(
            Balls=("ball_seq", "count"),
            Runs=("runs_total", "sum"),
            Wkts=("is_wicket", "sum"),
            _raw_wpa=("delta_wp_pct", "sum"),
        )
    )
    bowl["WPA"] = (-bowl["_raw_wpa"]).round(1)
    bowl["WPA / Ball"] = (bowl["WPA"] / bowl["Balls"].replace(0, np.nan)).round(2)
    bowl = bowl.drop(columns=["_raw_wpa"]).sort_values("WPA", ascending=False).reset_index(drop=True)
    return bat, bowl


def _classify_batter_role(row) -> str:
    pp = float(row["PP %"])
    death = float(row["Death %"])
    mid = float(row["Mid %"])
    sr = float(row["SR"])
    dot = float(row["Dot %"])
    rae_100 = float(row["RAE / 100b"])
    if death >= 30.0 and sr >= 138.0:
        return "Death Finisher"
    if pp >= 45.0 and sr >= 128.0:
        return "Powerplay Aggressor"
    if rae_100 >= 12.0 and sr >= 155.0:
        return "Middle Enforcer"
    if mid >= 45.0 and dot <= 35.0:
        return "Middle Anchor"
    if rae_100 >= 8.0 and sr >= 135.0:
        return "Impact Enforcer"
    return "All-Phase Batter"


def _classify_bowler_role(row) -> str:
    pp = float(row["PP %"])
    death = float(row["Death %"])
    mid = float(row["Mid %"])
    econ = float(row["Econ"])
    rsb_ov = float(row["RSB / Ov"])
    if death >= 33.0:
        return "Death Specialist"
    if pp >= 42.0:
        return "New-Ball Strike"
    if mid >= 45.0 and econ <= 7.8:
        return "Middle Choke"
    if rsb_ov >= 0.30:
        return "All-Phase Enforcer"
    return "Balanced Bowler"


def compute_xruns_and_scouting(
    engine,
    min_year: int = 2020,
    min_balls: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute context-adjusted Expected Runs (xRuns/RAE), Expected Economy (RSB) & scouting roles.

    Baselines are empirical league averages conditioned on:
      (era_bucket: 2008-22 vs 2023-26, phase: PP/Mid/Death, wickets_bucket: 0-1/2-3/4-5/6+).
    All official T20 rules are enforced (wides excluded from batter balls; wides/no-balls excluded
    from legal balls bowled; byes/leg-byes excluded from bowler runs conceded).
    """
    sql = text("""
        WITH base AS (
            SELECT
                d.match_id,
                d.innings,
                d.over_num,
                d.ball_num,
                CAST(LEFT(m.season, 4) AS INT) AS season_yr,
                CASE WHEN CAST(LEFT(m.season, 4) AS INT) >= 2023 THEN '2023-26' ELSE '2008-22' END AS era,
                CASE
                    WHEN d.over_num <= 5 THEN 'PP'
                    WHEN d.over_num <= 14 THEN 'Mid'
                    ELSE 'Death'
                END AS phase,
                SUM(d.is_wicket) OVER (
                    PARTITION BY d.match_id, d.innings
                    ORDER BY d.over_num, d.ball_num
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS wkts_before,
                bat.player_name AS batter,
                bowl.player_name AS bowler,
                d.runs_batter,
                d.runs_total,
                d.runs_extras,
                d.extras_type,
                d.is_wicket,
                d.wicket_kind,
                COALESCE(d.extras_type, '') NOT LIKE '%wides%' AS is_bat_ball,
                (COALESCE(d.extras_type, '') NOT LIKE '%wides%' AND COALESCE(d.extras_type, '') NOT LIKE '%noballs%') AS is_legal_ball,
                (d.runs_total - CASE
                    WHEN d.extras_type IN ('byes', 'legbyes') THEN d.runs_extras
                    WHEN d.extras_type IN ('byes+noballs', 'legbyes+noballs') THEN GREATEST(d.runs_extras - 1, 0)
                    ELSE 0
                END) AS bowl_runs
            FROM fact_delivery d
            JOIN fact_match m ON d.match_id = m.match_id
            JOIN dim_player bat ON d.batter_id = bat.player_id
            JOIN dim_player bowl ON d.bowler_id = bowl.player_id
            WHERE d.innings IN (1, 2)
        ),
        bucketed AS (
            SELECT *,
                CASE
                    WHEN COALESCE(wkts_before, 0) <= 1 THEN '0-1'
                    WHEN COALESCE(wkts_before, 0) <= 3 THEN '2-3'
                    WHEN COALESCE(wkts_before, 0) <= 5 THEN '4-5'
                    ELSE '6+'
                END AS wkt_bucket
            FROM base
        ),
        bat_ctx AS (
            SELECT era, phase, wkt_bucket,
                   AVG(runs_batter::NUMERIC) AS exp_bat_rpb
            FROM bucketed
            WHERE is_bat_ball
            GROUP BY era, phase, wkt_bucket
        ),
        bowl_ctx AS (
            SELECT era, phase, wkt_bucket,
                   SUM(bowl_runs)::NUMERIC / NULLIF(COUNT(*) FILTER (WHERE is_legal_ball), 0) AS exp_bowl_rpb
            FROM bucketed
            GROUP BY era, phase, wkt_bucket
        ),
        bat_entry AS (
            SELECT match_id, innings, batter, MIN(over_num) AS entry_over
            FROM bucketed
            WHERE season_yr >= :min_year
            GROUP BY match_id, innings, batter
        ),
        bat_agg AS (
            SELECT
                b.batter AS player_name,
                SUM(b.runs_batter) AS runs,
                COUNT(*) FILTER (WHERE b.is_bat_ball) AS balls,
                SUM(CASE WHEN b.is_bat_ball THEN bc.exp_bat_rpb ELSE 0 END) AS xruns,
                COUNT(*) FILTER (WHERE b.is_bat_ball AND b.phase = 'PP') AS pp_b,
                COUNT(*) FILTER (WHERE b.is_bat_ball AND b.phase = 'Mid') AS mid_b,
                COUNT(*) FILTER (WHERE b.is_bat_ball AND b.phase = 'Death') AS death_b,
                COUNT(*) FILTER (WHERE b.is_bat_ball AND b.runs_batter IN (4, 6)) AS boundaries,
                COUNT(*) FILTER (WHERE b.is_bat_ball AND b.runs_batter = 0) AS dots
            FROM bucketed b
            JOIN bat_ctx bc ON b.era = bc.era AND b.phase = bc.phase AND b.wkt_bucket = bc.wkt_bucket
            WHERE b.season_yr >= :min_year
            GROUP BY b.batter
            HAVING COUNT(*) FILTER (WHERE b.is_bat_ball) >= :min_balls
        ),
        bat_entry_avg AS (
            SELECT batter AS player_name, ROUND(AVG(entry_over)::NUMERIC, 1) AS avg_entry_over
            FROM bat_entry
            GROUP BY batter
        ),
        bowl_agg AS (
            SELECT
                b.bowler AS player_name,
                SUM(b.bowl_runs) AS runs_conceded,
                COUNT(*) FILTER (WHERE b.is_legal_ball) AS legal_balls,
                SUM(CASE WHEN b.is_legal_ball THEN bwc.exp_bowl_rpb ELSE 0 END) AS xruns_allowed,
                COALESCE(SUM(b.is_wicket) FILTER (
                    WHERE b.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                       OR b.wicket_kind IS NULL
                ), 0) AS wkts,
                COUNT(*) FILTER (WHERE b.is_legal_ball AND b.phase = 'PP') AS pp_b,
                COUNT(*) FILTER (WHERE b.is_legal_ball AND b.phase = 'Mid') AS mid_b,
                COUNT(*) FILTER (WHERE b.is_legal_ball AND b.phase = 'Death') AS death_b,
                COUNT(*) FILTER (WHERE b.is_legal_ball AND b.runs_total = 0) AS dots
            FROM bucketed b
            JOIN bowl_ctx bwc ON b.era = bwc.era AND b.phase = bwc.phase AND b.wkt_bucket = bwc.wkt_bucket
            WHERE b.season_yr >= :min_year
            GROUP BY b.bowler
            HAVING COUNT(*) FILTER (WHERE b.is_legal_ball) >= :min_balls
        )
        SELECT 'bat' AS kind, ba.player_name, ba.runs, ba.balls, ba.xruns,
               0 AS wkts, ba.pp_b, ba.mid_b, ba.death_b, ba.boundaries, ba.dots,
               COALESCE(be.avg_entry_over, 0) AS avg_entry_over,
               NULL::VARCHAR AS bowling_type
        FROM bat_agg ba
        LEFT JOIN bat_entry_avg be ON ba.player_name = be.player_name
        UNION ALL
        SELECT 'bowl' AS kind, bw.player_name, bw.runs_conceded AS runs, bw.legal_balls AS balls, bw.xruns_allowed AS xruns,
               bw.wkts, bw.pp_b, bw.mid_b, bw.death_b, 0 AS boundaries, bw.dots,
               0 AS avg_entry_over,
               pm.bowling_type
        FROM bowl_agg bw
        LEFT JOIN dim_player_meta pm ON bw.player_name = pm.player_name
    """)
    raw = pd.read_sql(sql, engine, params={"min_year": int(min_year), "min_balls": int(min_balls)})

    bat_raw = raw[raw["kind"] == "bat"].copy()
    if len(bat_raw) > 0:
        bat_raw["SR"] = (bat_raw["runs"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["xRuns"] = bat_raw["xruns"].astype(float).round(1)
        bat_raw["RAE"] = (bat_raw["runs"] - bat_raw["xruns"].astype(float)).round(1)
        bat_raw["RAE / 100b"] = (bat_raw["RAE"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["PP %"] = (bat_raw["pp_b"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["Mid %"] = (bat_raw["mid_b"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["Death %"] = (bat_raw["death_b"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["Boundary %"] = (bat_raw["boundaries"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["Dot %"] = (bat_raw["dots"] * 100.0 / bat_raw["balls"]).round(1)
        bat_raw["Avg Entry Ov"] = bat_raw["avg_entry_over"].astype(float).round(1)
        bat_raw["Role Archetype"] = bat_raw.apply(_classify_batter_role, axis=1)
        bat_df = bat_raw[[
            "player_name", "Role Archetype", "runs", "balls", "SR",
            "xRuns", "RAE", "RAE / 100b", "Avg Entry Ov",
            "PP %", "Mid %", "Death %", "Boundary %", "Dot %",
        ]].rename(columns={"player_name": "Batter", "runs": "Runs", "balls": "Balls"})
        bat_df = bat_df.sort_values("RAE", ascending=False).reset_index(drop=True)
    else:
        bat_df = pd.DataFrame()

    bowl_raw = raw[raw["kind"] == "bowl"].copy()
    if len(bowl_raw) > 0:
        bowl_raw["Overs"] = (bowl_raw["balls"] // 6).astype(str) + "." + (bowl_raw["balls"] % 6).astype(str)
        bowl_raw["Econ"] = (bowl_raw["runs"] * 6.0 / bowl_raw["balls"]).round(2)
        bowl_raw["xEcon"] = (bowl_raw["xruns"].astype(float) * 6.0 / bowl_raw["balls"]).round(2)
        bowl_raw["RSB"] = (bowl_raw["xruns"].astype(float) - bowl_raw["runs"]).round(1)
        bowl_raw["RSB / Ov"] = (bowl_raw["RSB"] * 6.0 / bowl_raw["balls"]).round(2)
        bowl_raw["Bowl SR"] = (bowl_raw["balls"] / bowl_raw["wkts"].replace(0, np.nan)).round(1)
        bowl_raw["Dot %"] = (bowl_raw["dots"] * 100.0 / bowl_raw["balls"]).round(1)
        bowl_raw["PP %"] = (bowl_raw["pp_b"] * 100.0 / bowl_raw["balls"]).round(1)
        bowl_raw["Mid %"] = (bowl_raw["mid_b"] * 100.0 / bowl_raw["balls"]).round(1)
        bowl_raw["Death %"] = (bowl_raw["death_b"] * 100.0 / bowl_raw["balls"]).round(1)
        bowl_raw["Type"] = bowl_raw["bowling_type"].fillna("Unmapped")
        bowl_raw["Role Archetype"] = bowl_raw.apply(_classify_bowler_role, axis=1)
        bowl_df = bowl_raw[[
            "player_name", "Type", "Role Archetype", "Overs", "wkts",
            "Econ", "xEcon", "RSB", "RSB / Ov", "Bowl SR", "Dot %",
            "PP %", "Mid %", "Death %",
        ]].rename(columns={"player_name": "Bowler", "wkts": "Wkts"})
        bowl_df = bowl_df.sort_values("RSB", ascending=False).reset_index(drop=True)
    else:
        bowl_df = pd.DataFrame()

    return bat_df, bowl_df


def build_opposition_dossier_markdown(
    team_name: str,
    staff_row: dict | None,
    best_xi: list[dict],
    bat_scouting: pd.DataFrame,
    bowl_scouting: pd.DataFrame,
    squad_db_keys: list[str],
    home_away: dict | None = None,
    playoff_split: dict | None = None,
    dismissal_mix: dict | None = None,
) -> str:
    """Generate a coach-ready Markdown Opposition Scouting Dossier."""
    lines = [
        f"# Opposition Scouting Dossier — {team_name}",
        "*Generated by CricIQ v2 (Official T20 Legal-Ball Rules • Context-Adjusted xRuns & RSB)*",
        "",
    ]
    if staff_row:
        lines += [
            "## Leadership & Coaching Staff (IPL 2027)",
            f"- **Captain:** {staff_row.get('captain', 'N/A')}",
            f"- **Vice-Captain:** {staff_row.get('vc_note', 'Not formally announced')}",
            f"- **Head Coach:** {staff_row.get('head_coach', 'N/A')}",
            f"- **Mentor / Advisor:** {staff_row.get('mentor', 'N/A')}",
            f"- **Squad / Overseas / Purse Left:** {staff_row.get('squad_size', '?')} / {staff_row.get('overseas_count', '?')} OS / ₹{staff_row.get('purse_remaining_cr', 'N/A')} Cr",
            "",
        ]
    if home_away or playoff_split or dismissal_mix:
        lines.append("## Team Tactical Profile")
        if home_away and home_away.get("home_pct") is not None:
            lines.append(f"- **Home vs Away Win %:** {home_away['home_pct']}% ({home_away['home_n']}) vs {home_away['away_pct']}% ({home_away['away_n']})")
        if playoff_split and playoff_split.get("playoff_pct") is not None:
            lines.append(f"- **Playoffs Win %:** {playoff_split['playoff_pct']}% ({playoff_split['playoff_n']} matches)")
        if dismissal_mix:
            lines.append(f"- **Fielding Threat:** {dismissal_mix.get('run_out', 0)} run outs ({dismissal_mix.get('run_outs_per_10', 0)} / 10 inn), {dismissal_mix.get('stumped', 0)} stumpings")
        lines.append("")

    if best_xi:
        xi_str = ", ".join(
            f"{p['player_name']}{' (C)' if p.get('is_captain') else ''}{' [OS]' if p.get('is_overseas') else ''}"
            for p in best_xi
        )
        lines += ["## Projected Best Available XI (Max 4 OS)", xi_str, ""]

    key_set = set(squad_db_keys)
    t_bat = bat_scouting[bat_scouting["Batter"].isin(key_set)].head(6) if len(bat_scouting) > 0 else pd.DataFrame()
    t_bowl = bowl_scouting[bowl_scouting["Bowler"].isin(key_set)].head(6) if len(bowl_scouting) > 0 else pd.DataFrame()

    lines.append("## Top Danger Batters (by Runs Above Expected — RAE)")
    if len(t_bat) > 0:
        lines.append("| Batter | Role | Runs | SR | RAE | RAE/100b | Entry Ov |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for _, r in t_bat.iterrows():
            lines.append(f"| {r['Batter']} | {r['Role Archetype']} | {int(r['Runs'])} | {r['SR']} | {r['RAE']:+.1f} | {r['RAE / 100b']:+.1f} | {r['Avg Entry Ov']} |")
    else:
        lines.append("_Insufficient historical deliveries for selected era/ball threshold._")
    lines.append("")

    lines.append("## Top Bowling Threats (by Runs Saved vs Expected — RSB)")
    if len(t_bowl) > 0:
        lines.append("| Bowler | Type | Role | Wkts | Econ | xEcon | RSB | RSB/Ov |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for _, r in t_bowl.iterrows():
            lines.append(f"| {r['Bowler']} | {r['Type']} | {r['Role Archetype']} | {int(r['Wkts'])} | {r['Econ']} | {r['xEcon']} | {r['RSB']:+.1f} | {r['RSB / Ov']:+.2f} |")
    else:
        lines.append("_Insufficient historical deliveries for selected era/ball threshold._")

    return "\n".join(lines) + "\n"
