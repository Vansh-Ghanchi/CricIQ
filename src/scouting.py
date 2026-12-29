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
    if "runs_batter" in df.columns:
        bat_runs_col = "runs_batter"
    else:
        bat_runs_col = "runs_total"

    if "extras_type" in df.columns:
        et = df["extras_type"].fillna("")
        df["_is_bat_ball"] = (~et.str.contains("wides")).astype(int)
        df["_is_legal"] = (~(et.str.contains("wides") | et.str.contains("noballs"))).astype(int)
        ext_vals = df["runs_extras"].fillna(0) if "runs_extras" in df.columns else 0
        deduct = np.where(
            et.isin(["byes", "legbyes"]),
            ext_vals,
            np.where(et.isin(["byes+noballs", "legbyes+noballs"]), np.maximum(ext_vals - 1, 0), 0),
        )
        df["_bowl_runs"] = df["runs_total"] - deduct
    else:
        df["_is_bat_ball"] = 1
        df["_is_legal"] = 1
        df["_bowl_runs"] = df["runs_total"]

    if "wicket_kind" in df.columns:
        df["_bowler_wkt"] = ((df["is_wicket"] == 1) & (~df["wicket_kind"].isin(_NON_BOWLER_WKTS))).astype(int)
    else:
        df["_bowler_wkt"] = df["is_wicket"]

    bat = (
        df.groupby("batter", as_index=False)
        .agg(
            Balls=("_is_bat_ball", "sum"),
            Runs=(bat_runs_col, "sum"),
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
            Balls=("_is_legal", "sum"),
            Runs=("_bowl_runs", "sum"),
            Wkts=("_bowler_wkt", "sum"),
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


def get_batter_phase_bowling_type_matrix(
    engine,
    batter_name: str,
    min_year: int | None = None,
    max_year: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Phase (PP / Middle / Death) x Bowling Type (Pace / Spin) matchup matrix for a batter.

    Returns (matrix_df, meta_dict) where meta_dict reports actual season range, matches & balls covered.
    """
    where_yr = ""
    params: dict = {"pname": batter_name}
    if min_year is not None:
        where_yr += " AND CAST(LEFT(m.season, 4) AS INT) >= :min_yr"
        params["min_yr"] = int(min_year)
    if max_year is not None:
        where_yr += " AND CAST(LEFT(m.season, 4) AS INT) <= :max_yr"
        params["max_yr"] = int(max_year)

    df = pd.read_sql(text(f"""
        SELECT
            CASE
                WHEN d.over_num <= 5 THEN 'Powerplay (1-6)'
                WHEN d.over_num <= 14 THEN 'Middle (7-15)'
                ELSE 'Death (16-20)'
            END AS phase,
            pm.bowling_type AS bowling_type,
            SUM(d.runs_batter) AS runs,
            COUNT(*) FILTER (WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%') AS balls,
            COALESCE(SUM(d.is_wicket) FILTER (
                WHERE d.player_out_id = bat.player_id
                  AND (d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                       OR d.wicket_kind IS NULL)
            ), 0) AS outs,
            COUNT(*) FILTER (
                WHERE d.runs_batter = 0 AND (d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%')
            ) AS dots,
            COUNT(*) FILTER (WHERE d.runs_batter IN (4, 6)) AS boundaries
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        JOIN dim_player_meta pm ON bowl.player_name = pm.player_name
        WHERE d.innings IN (1, 2) AND bat.player_name = :pname {where_yr}
        GROUP BY 1, 2
    """), engine, params=params)

    meta_row = pd.read_sql(text(f"""
        SELECT
            MIN(CAST(LEFT(m.season, 4) AS INT)) AS first_yr,
            MAX(CAST(LEFT(m.season, 4) AS INT)) AS last_yr,
            COUNT(DISTINCT d.match_id) AS matches,
            COUNT(*) FILTER (WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%') AS total_balls
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        JOIN dim_player_meta pm ON bowl.player_name = pm.player_name
        WHERE d.innings IN (1, 2) AND bat.player_name = :pname {where_yr}
    """), engine, params=params).iloc[0]

    meta = {
        "first_yr": int(meta_row["first_yr"]) if pd.notna(meta_row["first_yr"]) else None,
        "last_yr": int(meta_row["last_yr"]) if pd.notna(meta_row["last_yr"]) else None,
        "matches": int(meta_row["matches"] or 0),
        "total_balls": int(meta_row["total_balls"] or 0),
    }

    if len(df) == 0:
        return df, meta
    phase_order = {"Powerplay (1-6)": 0, "Middle (7-15)": 1, "Death (16-20)": 2}
    df["_ord"] = df["phase"].map(phase_order)
    df["Avg"] = (df["runs"] / df["outs"].replace(0, np.nan)).round(1)
    df["SR"] = (df["runs"] * 100.0 / df["balls"].replace(0, np.nan)).round(1)
    df["Dot %"] = (df["dots"] * 100.0 / df["balls"].replace(0, np.nan)).round(1)
    df["Boundary %"] = (df["boundaries"] * 100.0 / df["balls"].replace(0, np.nan)).round(1)
    df["Label"] = df.apply(
        lambda r: f"SR {r['SR']} ({int(r['outs'])}w)" if pd.notna(r["SR"]) else "—",
        axis=1,
    )
    df["TextColor"] = df["SR"].map(lambda s: "#FFFFFF" if (pd.notna(s) and (s < 110 or s > 172)) else "#0F172A")
    df = df.sort_values(["_ord", "bowling_type"]).drop(columns=["_ord"]).rename(columns={
        "phase": "Phase",
        "bowling_type": "Bowling Type",
        "runs": "Runs",
        "balls": "Balls",
        "outs": "Outs",
        "dots": "Dots",
        "boundaries": "Boundaries",
    }).reset_index(drop=True)
    return df, meta


def compute_season_wpa(
    engine,
    all_matches: pd.DataFrame,
    season_year: int,
    chase_model,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Vectorized full-season Win Probability Added (WPA) across every 2nd-innings chase.

    Returns (batter_wpa_df, bowler_wpa_df, n_matches_evaluated).
    Sign convention:
      - Chasing Batter WPA = +sum(delta_wp_pct)
      - Defending Bowler WPA = -sum(delta_wp_pct)  (positive helps defending team win)
    """
    from src.config import canonical_venue

    s_matches = all_matches[all_matches["season"].astype(str).str[:4] == str(int(season_year))].copy()
    if len(s_matches) == 0:
        return pd.DataFrame(), pd.DataFrame(), 0

    m_ids = [int(x) for x in s_matches["match_id"].tolist()]
    deliv = pd.read_sql(text("""
        SELECT
            d.match_id, d.innings, d.over_num, d.ball_num,
            bt.team_name AS batting_team,
            bat.player_name AS batter,
            bowl.player_name AS bowler,
            d.runs_batter, d.runs_extras, d.runs_total, d.is_wicket, d.wicket_kind, d.extras_type
        FROM fact_delivery d
        JOIN dim_team bt ON d.batting_team_id = bt.team_id
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        WHERE d.match_id = ANY(:mids) AND d.innings IN (1, 2)
        ORDER BY d.match_id, d.innings, d.over_num, d.ball_num
    """), engine, params={"mids": m_ids})
    if len(deliv) == 0:
        return pd.DataFrame(), pd.DataFrame(), 0

    et = deliv["extras_type"].fillna("")
    deliv["is_legal"] = (~(et.str.contains("wides") | et.str.contains("noballs"))).astype(int)
    deduct = np.where(
        et.isin(["byes", "legbyes"]),
        deliv["runs_extras"],
        np.where(et.isin(["byes+noballs", "legbyes+noballs"]), np.maximum(deliv["runs_extras"] - 1, 0), 0),
    )
    deliv["bowl_runs"] = deliv["runs_total"] - deduct
    deliv["bowler_wkt"] = ((deliv["is_wicket"] == 1) & (~deliv["wicket_kind"].isin(_NON_BOWLER_WKTS))).astype(int)

    # First-innings scores (target = inn1 + 1) & team maps
    inn1_scores = deliv[deliv["innings"] == 1].groupby("match_id")["runs_total"].sum().to_dict()
    inn1_team = deliv[deliv["innings"] == 1].groupby("match_id")["batting_team"].first().to_dict()
    m_meta = s_matches.set_index("match_id").to_dict("index")

    # Pre-season rolling context per match (strictly past-only!)
    decided = all_matches[all_matches["winner"].notna()].copy()
    decided["match_date"] = pd.to_datetime(decided["match_date"])
    decided["venue_name"] = decided["venue_name"].apply(canonical_venue)

    chase_all = deliv[deliv["innings"] == 2].copy()
    if len(chase_all) == 0:
        return pd.DataFrame(), pd.DataFrame(), 0

    # Keep only matches where both innings exist and are non-D/L
    valid_mids = [
        mid for mid in chase_all["match_id"].unique().tolist()
        if mid in inn1_scores and mid in m_meta and pd.isna(m_meta[mid].get("method"))
    ]
    chase_all = chase_all[chase_all["match_id"].isin(valid_mids)].copy()
    if len(chase_all) == 0:
        return pd.DataFrame(), pd.DataFrame(), 0

    chunks = []
    for mid, grp in chase_all.groupby("match_id", sort=False):
        c = grp.copy().reset_index(drop=True)
        meta = m_meta[mid]
        target = int(inn1_scores[mid]) + 1
        chaser = str(c["batting_team"].iloc[0])
        defender = str(inn1_team.get(mid, ""))
        vname = canonical_venue(str(meta["venue_name"]))
        mdate = pd.to_datetime(meta["match_date"])

        past = decided[(decided["match_date"] < mdate) | ((decided["match_date"] == mdate) & (decided["match_id"] < mid))]
        p_t = past[(past["team1"] == chaser) | (past["team2"] == chaser)].tail(5)
        last5 = float((p_t["winner"] == chaser).mean()) if len(p_t) > 0 else 0.5
        p_h = past[((past["team1"] == chaser) & (past["team2"] == defender)) | ((past["team1"] == defender) & (past["team2"] == chaser))]
        h2h = float((p_h["winner"] == chaser).mean()) if len(p_h) > 0 else 0.5
        p_v = past[(past["venue_name"] == vname) & (past["result_type"].isin(["runs", "wickets"]))]
        if len(p_v) > 0:
            dec_s = p_v["toss_decision"].astype(str).str.lower()
            v_chase = float((((p_v["toss_winner"] == p_v["winner"]) & (dec_s == "field")) | ((p_v["toss_winner"] != p_v["winner"]) & (dec_s == "bat"))).mean())
        else:
            v_chase = 0.5

        c["target"] = target
        c["venue_name"] = vname
        c["current_score"] = c["runs_total"].cumsum()
        c["wickets_fallen"] = c["is_wicket"].cumsum()
        c["balls_bowled"] = c["is_legal"].cumsum()
        c["balls_left"] = (120 - c["balls_bowled"]).clip(lower=0)
        c["runs_left"] = (target - c["current_score"]).clip(lower=0)
        c["wickets_left"] = (10 - c["wickets_fallen"]).clip(lower=0)
        c["crr"] = np.where(c["balls_bowled"] > 0, (c["current_score"] * 6.0) / c["balls_bowled"], 0.0)
        c["rrr"] = np.where(c["balls_left"] > 0, (c["runs_left"] * 6.0) / c["balls_left"], 0.0)
        c["phase"] = np.where(c["over_num"] <= 5, 0, np.where(c["over_num"] <= 14, 1, 2))
        c["last_12_runs"] = c["runs_total"].rolling(12, min_periods=1).sum()
        c["last_12_wkts"] = c["is_wicket"].rolling(12, min_periods=1).sum()
        wkt_stint = c["is_wicket"].shift(1, fill_value=0).cumsum()
        c["partnership_runs"] = np.where(c["is_wicket"] == 1, 0, c.groupby(wkt_stint)["runs_total"].cumsum())
        c["team_last_5_win_pct"] = last5
        c["h2h_win_pct"] = h2h
        c["venue_chase_win_pct"] = v_chase
        c["toss_won_by_chaser"] = 1 if meta.get("toss_winner") == chaser else 0
        chunks.append(c)

    big = pd.concat(chunks, ignore_index=True)
    active = (big["balls_bowled"] > 0) & (big["balls_left"] > 0) & (big["runs_left"] > 0) & (big["wickets_left"] > 0)
    probs = np.zeros(len(big))
    if active.any():
        feat_cols = [
            "batting_team", "venue_name", "runs_left", "balls_left", "wickets_left", "target",
            "crr", "rrr", "team_last_5_win_pct", "h2h_win_pct", "venue_chase_win_pct",
            "toss_won_by_chaser", "phase", "last_12_runs", "last_12_wkts", "partnership_runs",
        ]
        probs[active.values] = chase_model.predict_proba(big.loc[active, feat_cols])[:, 1]
    probs[(big["runs_left"] == 0).values] = 1.0
    probs[(big["balls_left"] == 0).values & (big["runs_left"] > 0).values] = 0.0
    probs[(big["wickets_left"] == 0).values & (big["runs_left"] > 0).values] = 0.0

    big["wp_pct"] = probs * 100.0
    # Compute delta strictly within each match_id
    big["prev_wp"] = big.groupby("match_id")["wp_pct"].shift(1)
    big["prev_wp"] = big["prev_wp"].fillna(big["wp_pct"])
    big["delta_wp_pct"] = big["wp_pct"] - big["prev_wp"]

    bat_wpa = (
        big.groupby("batter", as_index=False)
        .agg(
            Matches=("match_id", "nunique"),
            Balls=("ball_num", "count"),
            Runs=("runs_batter", "sum"),
            WPA=("delta_wp_pct", "sum"),
        )
        .sort_values("WPA", ascending=False)
        .reset_index(drop=True)
    )
    bat_wpa["WPA"] = bat_wpa["WPA"].round(1)
    bat_wpa["WPA / Match"] = (bat_wpa["WPA"] / bat_wpa["Matches"].replace(0, np.nan)).round(1)

    bowl_wpa = (
        big.groupby("bowler", as_index=False)
        .agg(
            Matches=("match_id", "nunique"),
            Balls=("is_legal", "sum"),
            Runs=("bowl_runs", "sum"),
            Wkts=("bowler_wkt", "sum"),
            _raw_wpa=("delta_wp_pct", "sum"),
        )
    )
    bowl_wpa["WPA"] = (-bowl_wpa["_raw_wpa"]).round(1)
    bowl_wpa["WPA / Match"] = (bowl_wpa["WPA"] / bowl_wpa["Matches"].replace(0, np.nan)).round(1)
    bowl_wpa = bowl_wpa.drop(columns=["_raw_wpa"]).sort_values("WPA", ascending=False).reset_index(drop=True)
    return bat_wpa, bowl_wpa, len(valid_mids)
