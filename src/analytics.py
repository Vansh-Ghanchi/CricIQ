"""Reusable Phase 1 match-lifecycle analytics powered by PostgreSQL (criciq_db)."""
import numpy as np
import pandas as pd
from sqlalchemy import text
from src.config import canonical_venue, infer_chasing_winner

_NON_BOWLER_WKTS = ("run out", "retired hurt", "obstructing the field", "retired out")
_PHASE_ORDER = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]


def _phase_label(over_num: int) -> str:
    if over_num <= 5:
        return "Powerplay (1-6)"
    if over_num <= 14:
        return "Middle (7-15)"
    return "Death (16-20)"


def _legal_ball_mask(extras_series: pd.Series) -> pd.Series:
    s = extras_series.fillna("")
    return ~(s.str.contains("wides") | s.str.contains("noballs"))


def _batter_ball_mask(extras_series: pd.Series) -> pd.Series:
    s = extras_series.fillna("")
    return ~s.str.contains("wides")


def format_official_over_balls(
    over_nums: pd.Series,
    extras_types: pd.Series,
) -> list[str]:
    """Format official ICC/BCCI ball-by-ball notation (0.1–0.6, ..., 19.1–19.6; wides/no-balls annotated).

    Assumes rows are already sorted chronologically by (over_num, ball_num).
    Legal balls count 1..6 within each over (never shifting to 19.7 on a wide/no-ball).
    Extras carry unique labels like '19.4 (wd)' or '19.4 (nb2)' so chart x-axes remain strictly unique.
    """
    labels: list[str] = []
    legal_in_over: dict[int, int] = {}
    extra_seq: dict[tuple[int, int], int] = {}

    for ov_raw, et_raw in zip(over_nums, extras_types):
        ov = int(ov_raw)
        et = "" if pd.isna(et_raw) else str(et_raw).lower()
        is_wide = "wides" in et
        is_nb = "noballs" in et

        cur_legal = legal_in_over.get(ov, 0)
        if not is_wide and not is_nb:
            cur_legal += 1
            legal_in_over[ov] = cur_legal
            labels.append(f"{ov}.{cur_legal}")
        else:
            attempt = cur_legal + 1
            key = (ov, attempt)
            cnt = extra_seq.get(key, 0) + 1
            extra_seq[key] = cnt
            tag = "nb" if is_nb else "wd"
            suffix = tag if cnt == 1 else f"{tag}{cnt}"
            labels.append(f"{ov}.{attempt} ({suffix})")
    return labels


def _bowler_runs_conceded(df: pd.DataFrame) -> pd.Series:
    ext_type = df["extras_type"].fillna("")
    deduct = np.where(
        ext_type.isin(["byes", "legbyes"]),
        df["runs_extras"],
        np.where(
            ext_type.isin(["byes+noballs", "legbyes+noballs"]),
            np.maximum(df["runs_extras"] - 1, 0),
            0,
        ),
    )
    return df["runs_total"] - deduct


def load_innings_summary(engine) -> pd.DataFrame:
    """One row per (match_id, innings) served instantly from mv_innings_summary."""
    df = pd.read_sql(text("""
        SELECT
            match_id, match_date, season, stage, method,
            venue_name, team1, team2, toss_winner, toss_decision,
            winner, result_type, result_margin, innings, batting_team,
            runs, wickets, legal_balls,
            pp_runs, pp_wkts, mid_runs, mid_wkts, death_runs, death_wkts
        FROM mv_innings_summary
        ORDER BY match_date ASC, match_id ASC, innings ASC
    """), engine)
    return df


def compute_venue_deep_dive(inn_summary: pd.DataFrame, venue_name: str) -> dict:
    """Highest chase, lowest defended total, target-range chase success, and phase scoring averages."""
    v1 = inn_summary[(inn_summary["venue_name"] == venue_name) & (inn_summary["innings"] == 1)].copy()
    v2 = inn_summary[(inn_summary["venue_name"] == venue_name) & (inn_summary["innings"] == 2)].copy()
    merged = v1.merge(
        v2[["match_id", "batting_team", "runs", "wickets", "legal_balls"]],
        on="match_id",
        suffixes=("_1", "_2"),
    )
    reg = merged[merged["result_type"].isin(["runs", "wickets"]) & merged["method"].isna()].copy()
    reg["target"] = reg["runs_1"] + 1
    reg["chase_won"] = reg["winner"] == reg["batting_team_2"]

    # Highest successful chase
    chases = reg[reg["chase_won"]]
    highest_chase = None
    if len(chases) > 0:
        row = chases.sort_values(["target", "match_date"], ascending=[False, False]).iloc[0]
        highest_chase = {
            "target": int(row["target"]),
            "score": int(row["runs_2"]),
            "wkts": int(row["wickets_2"]),
            "team": row["batting_team_2"],
            "opp": row["batting_team_1"],
            "season": row["season"],
        }

    # Lowest defended total (full 1st innings only: >= 114 legal balls or all out)
    defended = reg[(~reg["chase_won"]) & ((reg["legal_balls_1"] >= 114) | (reg["wickets_1"] == 10))]
    lowest_defended = None
    if len(defended) > 0:
        row = defended.sort_values(["runs_1", "match_date"], ascending=[True, False]).iloc[0]
        lowest_defended = {
            "total": int(row["runs_1"]),
            "team": row["batting_team_1"],
            "opp": row["batting_team_2"],
            "season": row["season"],
        }

    # Target-range chase success table (full 1st innings, non-D/L regulation)
    full_reg = reg[(reg["legal_balls_1"] >= 114) | (reg["wickets_1"] == 10)].copy()
    bins = [0, 159, 179, 199, 999]
    labels = ["< 160", "160–179", "180–199", "200+"]
    full_reg["bucket"] = pd.cut(full_reg["target"], bins=bins, labels=labels)
    target_table = (
        full_reg.groupby("bucket", observed=False)
        .agg(matches=("match_id", "count"), chase_wins=("chase_won", "sum"))
        .reset_index()
    )
    target_table["chase_win_pct"] = np.where(
        target_table["matches"] > 0,
        (target_table["chase_wins"] * 100.0 / target_table["matches"]).round(1),
        np.nan,
    )
    target_table = target_table.rename(columns={
        "bucket": "Target Range",
        "matches": "Matches",
        "chase_wins": "Chase Wins",
        "chase_win_pct": "Chase Win %",
    })

    # Average phase scoring profile (1st innings, full innings only)
    full_v1 = v1[((v1["legal_balls"] >= 114) | (v1["wickets"] == 10)) & v1["method"].isna()]
    phase_rows = []
    if len(full_v1) > 0:
        phase_rows = [
            {
                "Phase": "Powerplay (1-6)",
                "Avg Runs": round(float(full_v1["pp_runs"].fillna(0).mean()), 1),
                "Avg Wkts": round(float(full_v1["pp_wkts"].fillna(0).mean()), 2),
                "Avg RR": round(float(full_v1["pp_runs"].fillna(0).mean()) / 6.0, 2),
            },
            {
                "Phase": "Middle (7-15)",
                "Avg Runs": round(float(full_v1["mid_runs"].fillna(0).mean()), 1),
                "Avg Wkts": round(float(full_v1["mid_wkts"].fillna(0).mean()), 2),
                "Avg RR": round(float(full_v1["mid_runs"].fillna(0).mean()) / 9.0, 2),
            },
            {
                "Phase": "Death (16-20)",
                "Avg Runs": round(float(full_v1["death_runs"].fillna(0).mean()), 1),
                "Avg Wkts": round(float(full_v1["death_wkts"].fillna(0).mean()), 2),
                "Avg RR": round(float(full_v1["death_runs"].fillna(0).mean()) / 5.0, 2),
            },
        ]
    return {
        "highest_chase": highest_chase,
        "lowest_defended": lowest_defended,
        "target_table": target_table,
        "phase_df": pd.DataFrame(phase_rows),
    }


def compute_h2h_deep_dive(inn_summary: pd.DataFrame, team1: str, team2: str, venue_name: str) -> dict:
    """Overall H2H, last 5 H2H, venue-specific H2H, highest/lowest totals, and playoff meetings."""
    h2h_inn = inn_summary[
        ((inn_summary["team1"] == team1) & (inn_summary["team2"] == team2)) |
        ((inn_summary["team1"] == team2) & (inn_summary["team2"] == team1))
    ].copy()
    matches = h2h_inn[h2h_inn["innings"] == 1].sort_values(["match_date", "match_id"], ascending=[False, False])
    decided = matches[matches["winner"].notna()]

    t1_wins = int((decided["winner"] == team1).sum())
    t2_wins = int((decided["winner"] == team2).sum())
    l5 = decided.head(5)
    t1_l5 = int((l5["winner"] == team1).sum())
    t2_l5 = int((l5["winner"] == team2).sum())

    v_dec = decided[decided["venue_name"] == venue_name]
    v_t1 = int((v_dec["winner"] == team1).sum())
    v_t2 = int((v_dec["winner"] == team2).sum())
    playoffs = int((matches["stage"] != "League").sum())

    high_total = None
    low_total = None
    full_inn = h2h_inn[((h2h_inn["legal_balls"] >= 114) | (h2h_inn["wickets"] == 10)) & h2h_inn["method"].isna()]
    if len(full_inn) > 0:
        hi = full_inn.sort_values("runs", ascending=False).iloc[0]
        lo = full_inn.sort_values("runs", ascending=True).iloc[0]
        high_total = f"{int(hi['runs'])}/{int(hi['wickets'])} ({hi['batting_team']}, {hi['season']})"
        low_total = f"{int(lo['runs'])}/{int(lo['wickets'])} ({lo['batting_team']}, {lo['season']})"

    return {
        "total": len(matches),
        "t1_wins": t1_wins,
        "t2_wins": t2_wins,
        "l5_n": len(l5),
        "t1_l5": t1_l5,
        "t2_l5": t2_l5,
        "venue_n": len(v_dec),
        "venue_t1": v_t1,
        "venue_t2": v_t2,
        "playoffs": playoffs,
        "high_total": high_total,
        "low_total": low_total,
    }


def compute_target_difficulty(inn_summary: pd.DataFrame, venue_name: str, target: int) -> dict:
    """Innings break difficulty analysis: percentile vs venue 1st-inn totals & chase % for target ± 10."""
    i1 = inn_summary[(inn_summary["innings"] == 1) & inn_summary["method"].isna()].copy()
    i2 = inn_summary[(inn_summary["innings"] == 2) & inn_summary["method"].isna()].copy()
    all_reg = i1.merge(
        i2[["match_id", "batting_team", "runs"]],
        on="match_id",
        suffixes=("_1", "_2"),
    )
    all_reg = all_reg[all_reg["result_type"].isin(["runs", "wickets"])].copy()
    all_reg["target"] = all_reg["runs_1"] + 1
    all_reg["chase_won"] = all_reg["winner"] == all_reg["batting_team_2"]

    v_full = i1[(i1["venue_name"] == venue_name) & ((i1["legal_balls"] >= 114) | (i1["wickets"] == 10))]
    if len(v_full) >= 5:
        pct_rank = float((v_full["runs"] < (target - 1)).mean() * 100.0)
        scope_avg = float(v_full["runs"].mean())
        pct_scope = venue_name
    else:
        g_full = i1[(i1["legal_balls"] >= 114) | (i1["wickets"] == 10)]
        pct_rank = float((g_full["runs"] < (target - 1)).mean() * 100.0)
        scope_avg = float(g_full["runs"].mean())
        pct_scope = "All IPL Venues"

    v_band = all_reg[(all_reg["venue_name"] == venue_name) & (all_reg["target"].between(target - 10, target + 10))]
    if len(v_band) >= 5:
        band_n = len(v_band)
        band_wins = int(v_band["chase_won"].sum())
        band_scope = venue_name
    else:
        g_band = all_reg[all_reg["target"].between(target - 10, target + 10)]
        band_n = len(g_band)
        band_wins = int(g_band["chase_won"].sum())
        band_scope = "All IPL Venues"

    band_pct = (band_wins * 100.0 / band_n) if band_n > 0 else 50.0
    if band_pct >= 60:
        label = "Chase-Friendly"
    elif band_pct >= 42:
        label = "Competitive"
    elif band_pct >= 25:
        label = "Tough Chase"
    else:
        label = "Very Difficult"

    return {
        "percentile": round(pct_rank, 1),
        "pct_scope": pct_scope,
        "scope_avg": round(scope_avg, 1),
        "band_n": band_n,
        "band_wins": band_wins,
        "band_pct": round(band_pct, 1),
        "band_scope": band_scope,
        "difficulty_label": label,
    }


def get_player_phase_profile(engine, player_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (batting_phase_df, bowling_phase_df) instantly from mv_player_phase_stats."""
    bat = pd.read_sql(text("""
        SELECT phase, runs, balls, dots, fours, sixes
        FROM mv_player_phase_stats
        WHERE role_type = 'batting' AND player_name = :pname
    """), engine, params={"pname": player_name})
    if len(bat) > 0:
        bat["sr"] = (bat["runs"] * 100.0 / bat["balls"].replace(0, np.nan)).round(1)
        bat["dot_pct"] = (bat["dots"] * 100.0 / bat["balls"].replace(0, np.nan)).round(1)
        bat["bnd_pct"] = ((bat["fours"] + bat["sixes"]) * 100.0 / bat["balls"].replace(0, np.nan)).round(1)
        bat["order"] = bat["phase"].map({p: i for i, p in enumerate(_PHASE_ORDER)})
        bat = bat.sort_values("order").drop(columns=["order", "dots"])
        bat = bat.rename(columns={
            "phase": "Phase", "runs": "Runs", "balls": "Balls",
            "fours": "4s", "sixes": "6s", "sr": "SR",
            "dot_pct": "Dot %", "bnd_pct": "Boundary %",
        })

    bowl = pd.read_sql(text("""
        SELECT phase, balls AS legal_balls, runs AS runs_conceded, wickets, dots
        FROM mv_player_phase_stats
        WHERE role_type = 'bowling' AND player_name = :pname
    """), engine, params={"pname": player_name})
    if len(bowl) > 0:
        bowl["wickets"] = bowl["wickets"].fillna(0).astype(int)
        bowl["overs"] = (bowl["legal_balls"] // 6).astype(str) + "." + (bowl["legal_balls"] % 6).astype(str)
        bowl["econ"] = (bowl["runs_conceded"] * 6.0 / bowl["legal_balls"].replace(0, np.nan)).round(2)
        bowl["dot_pct"] = (bowl["dots"] * 100.0 / bowl["legal_balls"].replace(0, np.nan)).round(1)
        bowl["order"] = bowl["phase"].map({p: i for i, p in enumerate(_PHASE_ORDER)})
        bowl = bowl.sort_values("order").drop(columns=["order", "legal_balls", "dots"])
        bowl = bowl[["phase", "overs", "runs_conceded", "wickets", "econ", "dot_pct"]].rename(columns={
            "phase": "Phase", "overs": "Overs", "runs_conceded": "Runs",
            "wickets": "Wkts", "econ": "Econ", "dot_pct": "Dot %",
        })
    return bat, bowl


def get_matchup(engine, batter_name: str, bowler_name: str) -> dict | None:
    """Head-to-head stats for a specific batter vs bowler across regulation IPL deliveries."""
    df = pd.read_sql(text("""
        SELECT
            SUM(d.runs_batter) AS runs,
            COUNT(*) FILTER (WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%') AS balls,
            SUM(d.is_wicket) FILTER (
                WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                   OR d.wicket_kind IS NULL
            ) AS dismissals,
            COUNT(*) FILTER (WHERE d.runs_batter = 0 AND (d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%')) AS dots,
            COUNT(*) FILTER (WHERE d.runs_batter = 4) AS fours,
            COUNT(*) FILTER (WHERE d.runs_batter = 6) AS sixes
        FROM fact_delivery d
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        WHERE d.innings IN (1, 2)
          AND bat.player_name = :batter
          AND bowl.player_name = :bowler
    """), engine, params={"batter": batter_name, "bowler": bowler_name})
    if len(df) == 0 or pd.isna(df["balls"].iloc[0]) or int(df["balls"].iloc[0]) == 0:
        return None
    r = df.iloc[0]
    balls = int(r["balls"])
    runs = int(r["runs"])
    return {
        "runs": runs,
        "balls": balls,
        "dismissals": int(r["dismissals"] or 0),
        "sr": round(runs * 100.0 / balls, 1),
        "dot_pct": round(int(r["dots"] or 0) * 100.0 / balls, 1),
        "fours": int(r["fours"] or 0),
        "sixes": int(r["sixes"] or 0),
    }


def get_match_catalog(engine) -> pd.DataFrame:
    """List all matches with metadata for Post-Match Replay selector."""
    df = pd.read_sql(text("""
        SELECT
            m.match_id, m.match_date, m.season, m.stage, m.method,
            v.venue_name,
            t1.team_name AS team1, t2.team_name AS team2,
            w.team_name AS winner, m.result_type, m.result_margin,
            pom.player_name AS player_of_match
        FROM fact_match m
        JOIN dim_venue v ON m.venue_id = v.venue_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        LEFT JOIN dim_team w ON m.winner_id = w.team_id
        LEFT JOIN dim_player pom ON m.player_of_match_id = pom.player_id
        ORDER BY m.match_date DESC, m.match_id DESC
    """), engine)
    df["venue_name"] = df["venue_name"].apply(canonical_venue)
    return df


def _compute_past_context_for_match(all_matches: pd.DataFrame, match_id: int, chaser: str, defender: str, venue_name: str):
    """Strict past-only form, H2H, and venue chase bias strictly prior to match_id."""
    target_row = all_matches[all_matches["match_id"] == match_id].iloc[0]
    prior = all_matches[
        (all_matches["match_date"] < target_row["match_date"]) |
        ((all_matches["match_date"] == target_row["match_date"]) & (all_matches["match_id"] < match_id))
    ]
    prior_dec = prior[prior["winner"].notna()]
    ch_recent = prior_dec[(prior_dec["team1"] == chaser) | (prior_dec["team2"] == chaser)].tail(5)
    last5 = float((ch_recent["winner"] == chaser).mean()) if len(ch_recent) > 0 else 0.5

    h2h = prior_dec[
        ((prior_dec["team1"] == chaser) & (prior_dec["team2"] == defender)) |
        ((prior_dec["team1"] == defender) & (prior_dec["team2"] == chaser))
    ]
    h2h_pct = float((h2h["winner"] == chaser).mean()) if len(h2h) > 0 else 0.5

    v_reg = prior[(prior["venue_name"] == venue_name) & prior["result_type"].isin(["runs", "wickets"]) & prior["winner"].notna()]
    if len(v_reg) > 0:
        v_chase = float(v_reg.apply(
            lambda r: infer_chasing_winner(r["toss_winner"], r["toss_decision"], r["winner"]),
            axis=1,
        ).mean())
    else:
        v_chase = 0.5
    return last5, h2h_pct, v_chase


def get_match_replay(engine, all_matches: pd.DataFrame, match_id: int, chase_model) -> dict:
    """Full post-match breakdown + ball-by-ball 2nd innings win-probability curve & turning points."""
    deliv = pd.read_sql(text("""
        SELECT
            d.innings, d.over_num, d.ball_num,
            tb.team_name AS batting_team,
            bat.player_name AS batter,
            ns.player_name AS non_striker,
            bowl.player_name AS bowler,
            d.runs_batter, d.runs_extras, d.runs_total,
            d.is_wicket, d.wicket_kind, d.extras_type
        FROM fact_delivery d
        JOIN dim_team tb ON d.batting_team_id = tb.team_id
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player ns ON d.non_striker_id = ns.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        WHERE d.match_id = :mid AND d.innings IN (1, 2)
        ORDER BY d.innings ASC, d.over_num ASC, d.ball_num ASC
    """), engine, params={"mid": int(match_id)})

    if len(deliv) == 0:
        return {}

    deliv["is_legal"] = _legal_ball_mask(deliv["extras_type"]).astype(int)
    deliv["is_bat_ball"] = _batter_ball_mask(deliv["extras_type"]).astype(int)
    deliv["bowler_runs"] = _bowler_runs_conceded(deliv)
    deliv["phase"] = deliv["over_num"].apply(_phase_label)

    # 1. Phase-by-phase breakdown
    phase_rows = []
    for inn in sorted(deliv["innings"].unique()):
        sub = deliv[deliv["innings"] == inn]
        team = sub["batting_team"].iloc[0]
        for ph in _PHASE_ORDER:
            p = sub[sub["phase"] == ph]
            if len(p) == 0:
                continue
            lb = int(p["is_legal"].sum())
            runs = int(p["runs_total"].sum())
            wkts = int(p["is_wicket"].sum())
            dots = int(((p["runs_total"] == 0) & (p["is_legal"] == 1)).sum())
            bnds = int(p["runs_batter"].isin([4, 6]).sum())
            phase_rows.append({
                "Innings": f"Inn {inn} ({team})",
                "Phase": ph,
                "Runs": runs,
                "Wkts": wkts,
                "RR": round(runs * 6.0 / lb, 2) if lb > 0 else 0.0,
                "Dot %": round(dots * 100.0 / lb, 1) if lb > 0 else 0.0,
                "Boundaries": bnds,
                "Extras": int(p["runs_extras"].sum()),
            })

    # 2. Partnerships
    partnerships = []
    for inn in sorted(deliv["innings"].unique()):
        sub = deliv[deliv["innings"] == inn]
        team = sub["batting_team"].iloc[0]
        pair_key = sub.apply(lambda r: tuple(sorted([r["batter"], r["non_striker"]])), axis=1)
        stint = (pair_key != pair_key.shift(1)).cumsum()
        for _, g in sub.groupby(stint):
            p1, p2 = sorted([g["batter"].iloc[0], g["non_striker"].iloc[0]])
            partnerships.append({
                "Innings": f"Inn {inn} ({team})",
                "Pair": f"{p1} & {p2}",
                "Runs": int(g["runs_total"].sum()),
                "Balls": int(g["is_legal"].sum()),
            })
    partnerships_df = pd.DataFrame(partnerships).sort_values("Runs", ascending=False).head(6).reset_index(drop=True)

    # 3. Top batters & bowlers
    bat_df = (
        deliv.groupby(["batting_team", "batter"], as_index=False)
        .agg(runs=("runs_batter", "sum"), balls=("is_bat_ball", "sum"), fours=("runs_batter", lambda s: int((s == 4).sum())), sixes=("runs_batter", lambda s: int((s == 6).sum())))
        .sort_values(["runs", "balls"], ascending=[False, True])
    )
    bat_df["SR"] = np.where(bat_df["balls"] > 0, (bat_df["runs"] * 100.0 / bat_df["balls"]).round(1), 0.0)
    top_batters = bat_df.head(5).rename(columns={"batting_team": "Team", "batter": "Batter", "runs": "Runs", "balls": "Balls", "fours": "4s", "sixes": "6s"})

    bowl_df = deliv.copy()
    bowl_df["bowler_wkt"] = ((bowl_df["is_wicket"] == 1) & (~bowl_df["wicket_kind"].isin(_NON_BOWLER_WKTS))).astype(int)
    bowl_grp = (
        bowl_df.groupby("bowler", as_index=False)
        .agg(legal_balls=("is_legal", "sum"), runs=("bowler_runs", "sum"), wkts=("bowler_wkt", "sum"))
        .sort_values(["wkts", "runs"], ascending=[False, True])
    )
    bowl_grp["Overs"] = (bowl_grp["legal_balls"] // 6).astype(str) + "." + (bowl_grp["legal_balls"] % 6).astype(str)
    bowl_grp["Econ"] = np.where(bowl_grp["legal_balls"] > 0, (bowl_grp["runs"] * 6.0 / bowl_grp["legal_balls"]).round(2), 0.0)
    top_bowlers = bowl_grp.head(5)[["bowler", "Overs", "runs", "wkts", "Econ"]].rename(columns={"bowler": "Bowler", "runs": "Runs", "wkts": "Wkts"})

    # 4. Innings scores
    scores = deliv.groupby("innings").agg(
        team=("batting_team", "first"),
        runs=("runs_total", "sum"),
        wkts=("is_wicket", "sum"),
        legal_balls=("is_legal", "sum"),
    )

    # 5. Ball-by-ball 2nd innings win probability curve + turning points
    wp_df = pd.DataFrame()
    turning_points = pd.DataFrame()
    best_over = None
    if 1 in scores.index and 2 in scores.index:
        m_row = all_matches[all_matches["match_id"] == match_id].iloc[0]
        target = int(scores.loc[1, "runs"]) + 1
        chaser = str(scores.loc[2, "team"])
        defender = str(scores.loc[1, "team"])
        venue_name = m_row["venue_name"]
        last5, h2h_pct, v_chase = _compute_past_context_for_match(all_matches, match_id, chaser, defender, venue_name)
        toss_chaser = 1 if m_row["toss_winner"] == chaser else 0

        c = deliv[deliv["innings"] == 2].copy().reset_index(drop=True)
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
        c["partnership_runs"] = np.where(
            c["is_wicket"] == 1,
            0,
            c.groupby(wkt_stint)["runs_total"].cumsum(),
        )

        active = (c["balls_bowled"] > 0) & (c["balls_left"] > 0) & (c["runs_left"] > 0) & (c["wickets_left"] > 0)
        probs = np.zeros(len(c))
        if active.any():
            feat_df = pd.DataFrame({
                "batting_team": chaser,
                "venue_name": venue_name,
                "runs_left": c.loc[active, "runs_left"].values,
                "balls_left": c.loc[active, "balls_left"].values,
                "wickets_left": c.loc[active, "wickets_left"].values,
                "target": target,
                "crr": c.loc[active, "crr"].values,
                "rrr": c.loc[active, "rrr"].values,
                "team_last_5_win_pct": last5,
                "h2h_win_pct": h2h_pct,
                "venue_chase_win_pct": v_chase,
                "toss_won_by_chaser": toss_chaser,
                "phase": c.loc[active, "phase"].values,
                "last_12_runs": c.loc[active, "last_12_runs"].values,
                "last_12_wkts": c.loc[active, "last_12_wkts"].values,
                "partnership_runs": c.loc[active, "partnership_runs"].values,
            })
            probs[active.values] = chase_model.predict_proba(feat_df)[:, 1]
        probs[(c["runs_left"] == 0).values] = 1.0
        probs[(c["balls_left"] == 0).values & (c["runs_left"] > 0).values] = 0.0
        probs[(c["wickets_left"] == 0).values & (c["runs_left"] > 0).values] = 0.0

        c["chaser_wp_pct"] = (probs * 100.0).round(1)
        prev_wp = np.concatenate([[probs[0] if len(probs) else 0.5], probs[:-1]])
        c["delta_wp_pct"] = ((probs - prev_wp) * 100.0).round(1)
        c["over_ball"] = format_official_over_balls(c["over_num"], c["extras_type"])
        c["ball_seq"] = np.arange(1, len(c) + 1)

        wp_df = c[[
            "ball_seq", "innings", "over_num", "ball_num", "over_ball",
            "batting_team", "batter", "bowler", "runs_batter", "runs_extras",
            "runs_total", "extras_type", "is_wicket", "wicket_kind",
            "chaser_wp_pct", "delta_wp_pct", "current_score", "wickets_fallen",
        ]].copy()

        ball_log_df = pd.DataFrame({
            "Seq": c["ball_seq"],
            "Over.Ball": c["over_ball"],
            "Batter": c["batter"],
            "Bowler": c["bowler"],
            "Runs": c["runs_total"],
            "Extra": c["extras_type"].fillna(""),
            "Event": np.where(
                c["is_wicket"] == 1,
                "WICKET (" + c["wicket_kind"].fillna("") + ")",
                np.where(c["runs_total"] == 0, "Dot", c["runs_total"].astype(str) + " run(s)"),
            ),
            "Score": c["current_score"].astype(str) + "/" + c["wickets_fallen"].astype(str),
            "Win %": c["chaser_wp_pct"].astype(str) + "%",
            "Δ Win %": c["delta_wp_pct"].map(lambda x: f"{x:+.1f}%"),
        })

        tp = c.reindex(c["delta_wp_pct"].abs().sort_values(ascending=False).index).head(3)
        turning_points = pd.DataFrame({
            "Over.Ball": tp["over_ball"],
            "Batter vs Bowler": tp["batter"] + " vs " + tp["bowler"],
            "Event": np.where(tp["is_wicket"] == 1, "WICKET (" + tp["wicket_kind"].fillna("") + ")", tp["runs_total"].astype(str) + " runs"),
            "Score": tp["current_score"].astype(str) + "/" + tp["wickets_fallen"].astype(str),
            "Chaser Win %": tp["chaser_wp_pct"].astype(str) + "%",
            "Δ Win %": tp["delta_wp_pct"].map(lambda x: f"{x:+.1f}%"),
        }).reset_index(drop=True)

        over_agg = c.groupby("over_num").agg(
            runs=("runs_total", "sum"),
            wkts=("is_wicket", "sum"),
            net_swing=("delta_wp_pct", "sum"),
        ).reset_index()
        if len(over_agg) > 0:
            bo = over_agg.reindex(over_agg["net_swing"].abs().sort_values(ascending=False).index).iloc[0]
            best_over = {
                "over": int(bo["over_num"]) + 1,
                "runs": int(bo["runs"]),
                "wkts": int(bo["wkts"]),
                "swing": round(float(bo["net_swing"]), 1),
            }

    # Match dismissal-type breakdown (caught, bowled, lbw, run out, stumped, etc.)
    w_rows = deliv[deliv["is_wicket"] == 1]
    if len(w_rows) > 0:
        dismissal_df = (
            w_rows["wicket_kind"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )
        dismissal_df.columns = ["Dismissal", "Wkts"]
        dismissal_df["Dismissal"] = dismissal_df["Dismissal"].str.title()
    else:
        dismissal_df = pd.DataFrame(columns=["Dismissal", "Wkts"])

    return {
        "scores": scores,
        "phase_df": pd.DataFrame(phase_rows),
        "partnerships_df": partnerships_df,
        "top_batters": top_batters,
        "top_bowlers": top_bowlers,
        "wp_df": wp_df,
        "ball_log_df": ball_log_df if "ball_log_df" in locals() else pd.DataFrame(),
        "turning_points": turning_points,
        "best_over": best_over,
        "dismissal_df": dismissal_df,
    }


def get_team_toss_history(all_matches: pd.DataFrame, team_name: str, venue_name: str | None = None) -> dict:
    """Team-level toss win %, bowl-first preference, and venue-specific toss preference."""
    tm = all_matches[(all_matches["team1"] == team_name) | (all_matches["team2"] == team_name)]
    won = tm[tm["toss_winner"] == team_name]
    toss_win_pct = round(len(won) * 100.0 / len(tm), 1) if len(tm) > 0 else 50.0
    field_pct = round((won["toss_decision"].str.lower() == "field").mean() * 100.0, 1) if len(won) > 0 else 50.0

    v_won_n = 0
    v_field_pct = None
    if venue_name:
        vw = won[won["venue_name"] == venue_name]
        v_won_n = len(vw)
        if v_won_n > 0:
            v_field_pct = round((vw["toss_decision"].str.lower() == "field").mean() * 100.0, 1)

    return {
        "matches": len(tm),
        "toss_wins": len(won),
        "toss_win_pct": toss_win_pct,
        "field_pct": field_pct,
        "venue_toss_wins": v_won_n,
        "venue_field_pct": v_field_pct,
    }


def get_team_rest_days(all_matches: pd.DataFrame, team_name: str, ref_date=None) -> dict:
    """Compute last match date and rest days gap since previous game (fatigue indicator)."""
    tm = all_matches[(all_matches["team1"] == team_name) | (all_matches["team2"] == team_name)].sort_values("match_date")
    if len(tm) == 0:
        return {"last_date": None, "rest_days": None}
    last_dt = pd.to_datetime(tm["match_date"].iloc[-1]).date()
    ref = pd.to_datetime(ref_date).date() if ref_date is not None else last_dt
    return {"last_date": str(last_dt), "rest_days": int((ref - last_dt).days)}


def get_team_extras_summary(engine, team_name: str) -> dict:
    """Average extras conceded per bowling innings (discipline indicator)."""
    df = pd.read_sql(text("""
        WITH bowl_inn AS (
            SELECT d.match_id,
                   SUM(d.runs_extras) AS extras,
                   COUNT(*) FILTER (WHERE d.extras_type LIKE '%wides%') AS wides,
                   COUNT(*) FILTER (WHERE d.extras_type LIKE '%noballs%') AS noballs
            FROM fact_delivery d
            JOIN fact_match m ON d.match_id = m.match_id
            JOIN dim_team t1 ON m.team1_id = t1.team_id
            JOIN dim_team t2 ON m.team2_id = t2.team_id
            WHERE d.innings IN (1, 2)
              AND (CASE WHEN d.batting_team_id = m.team1_id THEN t2.team_name ELSE t1.team_name END) = :tname
            GROUP BY d.match_id
        )
        SELECT COUNT(*) AS inns,
               ROUND(AVG(extras), 2) AS avg_extras,
               ROUND(AVG(wides), 2) AS avg_wides,
               ROUND(AVG(noballs), 2) AS avg_noballs
        FROM bowl_inn
    """), engine, params={"tname": team_name})
    if len(df) == 0 or int(df["inns"].iloc[0] or 0) == 0:
        return {"inns": 0, "avg_extras": 0.0, "avg_wides": 0.0, "avg_noballs": 0.0}
    r = df.iloc[0]
    return {
        "inns": int(r["inns"]),
        "avg_extras": float(r["avg_extras"]),
        "avg_wides": float(r["avg_wides"]),
        "avg_noballs": float(r["avg_noballs"]),
    }


def load_venue_meta_map(engine) -> dict[str, dict]:
    """Load verified physical & pitch specs keyed by canonical venue name."""
    df = pd.read_sql(text("SELECT * FROM dim_venue_meta"), engine)
    return df.set_index("canonical_venue").to_dict("index")


def get_team_home_away_split(inn_summary: pd.DataFrame, venue_meta_map: dict, team_name: str) -> dict:
    """Compute Home vs Away win % using dim_venue_meta.home_team mappings."""
    m = inn_summary[(inn_summary["innings"] == 1) & inn_summary["winner"].notna()].copy()
    tm = m[(m["team1"] == team_name) | (m["team2"] == team_name)].copy()
    home_venues = {v for v, info in venue_meta_map.items() if info.get("home_team") == team_name}
    home = tm[tm["venue_name"].isin(home_venues)]
    away = tm[~tm["venue_name"].isin(home_venues)]
    return {
        "home_n": len(home),
        "home_wins": int((home["winner"] == team_name).sum()),
        "home_pct": round(float((home["winner"] == team_name).mean() * 100.0), 1) if len(home) > 0 else None,
        "away_n": len(away),
        "away_wins": int((away["winner"] == team_name).sum()),
        "away_pct": round(float((away["winner"] == team_name).mean() * 100.0), 1) if len(away) > 0 else None,
    }


def get_team_playoff_vs_league(inn_summary: pd.DataFrame, team_name: str) -> dict:
    """Compare team win % in League vs Playoff/Knockout matches."""
    m = inn_summary[(inn_summary["innings"] == 1) & inn_summary["winner"].notna()].copy()
    tm = m[(m["team1"] == team_name) | (m["team2"] == team_name)].copy()
    lg = tm[tm["stage"] == "League"]
    po = tm[tm["stage"] != "League"]
    return {
        "league_n": len(lg),
        "league_pct": round(float((lg["winner"] == team_name).mean() * 100.0), 1) if len(lg) > 0 else None,
        "playoff_n": len(po),
        "playoff_wins": int((po["winner"] == team_name).sum()),
        "playoff_pct": round(float((po["winner"] == team_name).mean() * 100.0), 1) if len(po) > 0 else None,
    }


def get_player_playoff_vs_league(engine, player_name: str) -> pd.DataFrame:
    """Clutch pressure batting split: League vs Playoffs/Knockouts."""
    df = pd.read_sql(text("""
        SELECT
            CASE WHEN m.stage = 'League' THEN 'League' ELSE 'Playoffs / Knockouts' END AS stage_group,
            COUNT(DISTINCT d.match_id) AS matches,
            SUM(d.runs_batter) AS runs,
            COUNT(*) FILTER (WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%') AS balls,
            COUNT(*) FILTER (WHERE d.runs_batter = 4) AS fours,
            COUNT(*) FILTER (WHERE d.runs_batter = 6) AS sixes
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_player p ON d.batter_id = p.player_id
        WHERE d.innings IN (1, 2) AND p.player_name = :pname
        GROUP BY stage_group
    """), engine, params={"pname": player_name})
    if len(df) > 0:
        df["SR"] = (df["runs"] * 100.0 / df["balls"].replace(0, np.nan)).round(1)
        df = df.rename(columns={
            "stage_group": "Stage", "matches": "Matches",
            "runs": "Runs", "balls": "Balls", "fours": "4s", "sixes": "6s",
        })
    return df


def get_venue_extras_profile(engine, canonical_venue_name: str) -> dict:
    """Average extras conceded per match (wides, no-balls, byes, leg-byes) at a canonical venue."""
    df = pd.read_sql(text("""
        WITH match_ext AS (
            SELECT d.match_id,
                   SUM(d.runs_extras) AS total_ext,
                   COUNT(*) FILTER (WHERE d.extras_type LIKE '%wides%') AS wides,
                   COUNT(*) FILTER (WHERE d.extras_type LIKE '%noballs%') AS noballs,
                   SUM(d.runs_extras) FILTER (WHERE d.extras_type = 'byes') AS byes,
                   SUM(d.runs_extras) FILTER (WHERE d.extras_type = 'legbyes') AS legbyes
            FROM fact_delivery d
            JOIN fact_match m ON d.match_id = m.match_id
            JOIN dim_venue v ON m.venue_id = v.venue_id
            WHERE d.innings IN (1, 2)
              AND COALESCE(v.canonical_venue, v.venue_name) = :vname
            GROUP BY d.match_id
        )
        SELECT COUNT(*) AS matches,
               ROUND(AVG(total_ext), 1) AS avg_total,
               ROUND(AVG(wides), 1) AS avg_wides,
               ROUND(AVG(noballs), 1) AS avg_noballs,
               ROUND(AVG(COALESCE(byes, 0)), 1) AS avg_byes,
               ROUND(AVG(COALESCE(legbyes, 0)), 1) AS avg_legbyes
        FROM match_ext
    """), engine, params={"vname": canonical_venue_name})
    if len(df) == 0 or int(df["matches"].iloc[0] or 0) == 0:
        return {"matches": 0, "avg_total": 0.0, "avg_wides": 0.0, "avg_noballs": 0.0, "avg_byes": 0.0, "avg_legbyes": 0.0}
    r = df.iloc[0]
    return {
        "matches": int(r["matches"]),
        "avg_total": float(r["avg_total"]),
        "avg_wides": float(r["avg_wides"]),
        "avg_noballs": float(r["avg_noballs"]),
        "avg_byes": float(r["avg_byes"]),
        "avg_legbyes": float(r["avg_legbyes"]),
    }


def load_player_meta_map(engine) -> dict[str, dict]:
    """Load verified Pace/Spin bowling metadata keyed by dim_player.player_name."""
    df = pd.read_sql(text("SELECT player_name, bowling_type, bowling_style FROM dim_player_meta"), engine)
    return df.set_index("player_name").to_dict("index")


def get_venue_pace_spin_split(engine, canonical_venue_name: str) -> pd.DataFrame:
    """Pace vs Spin wickets, legal balls, economy, SR & wicket share at a canonical venue."""
    df = pd.read_sql(text("""
        SELECT
            pm.bowling_type AS "Type",
            COUNT(*) FILTER (
                WHERE d.extras_type IS NULL
                   OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
            ) AS legal_balls,
            SUM(
                d.runs_total - CASE
                    WHEN d.extras_type IN ('byes', 'legbyes') THEN d.runs_extras
                    WHEN d.extras_type IN ('byes+noballs', 'legbyes+noballs') THEN GREATEST(d.runs_extras - 1, 0)
                    ELSE 0
                END
            ) AS runs,
            COALESCE(SUM(d.is_wicket) FILTER (
                WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                   OR d.wicket_kind IS NULL
            ), 0) AS wkts,
            COUNT(*) FILTER (
                WHERE d.runs_total = 0
                  AND (d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%'))
            ) AS dots
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_venue v ON m.venue_id = v.venue_id
        JOIN dim_player p ON d.bowler_id = p.player_id
        JOIN dim_player_meta pm ON p.player_name = pm.player_name
        WHERE d.innings IN (1, 2)
          AND COALESCE(v.canonical_venue, v.venue_name) = :vname
        GROUP BY pm.bowling_type
        ORDER BY pm.bowling_type
    """), engine, params={"vname": canonical_venue_name})
    if len(df) > 0:
        tot_w = float(df["wkts"].sum())
        df["Overs"] = (df["legal_balls"] // 6).astype(str) + "." + (df["legal_balls"] % 6).astype(str)
        df["Econ"] = (df["runs"] * 6.0 / df["legal_balls"].replace(0, np.nan)).round(2)
        df["Bowl SR"] = (df["legal_balls"] / df["wkts"].replace(0, np.nan)).round(1)
        df["Dot %"] = (df["dots"] * 100.0 / df["legal_balls"].replace(0, np.nan)).round(1)
        df["Wkt Share %"] = (df["wkts"] * 100.0 / tot_w).round(1) if tot_w > 0 else 0.0
        df = df[["Type", "Overs", "wkts", "Wkt Share %", "Econ", "Bowl SR", "Dot %"]].rename(columns={"wkts": "Wkts"})
    return df


def get_batter_pace_spin_split(engine, player_name: str) -> pd.DataFrame:
    """Batter performance vs Pace vs Spin across all & Middle-Overs (7-15) regulation deliveries."""
    df = pd.read_sql(text("""
        SELECT
            pm.bowling_type AS "vs Bowling",
            SUM(d.runs_batter) AS "Runs",
            COUNT(*) FILTER (WHERE d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%') AS "Balls",
            COALESCE(SUM(d.is_wicket) FILTER (
                WHERE d.player_out_id = bat.player_id
                  AND (d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                       OR d.wicket_kind IS NULL)
            ), 0) AS "Outs",
            COUNT(*) FILTER (
                WHERE d.runs_batter = 0 AND (d.extras_type IS NULL OR d.extras_type NOT LIKE '%wides%')
            ) AS dots,
            COUNT(*) FILTER (WHERE d.runs_batter = 4) AS "4s",
            COUNT(*) FILTER (WHERE d.runs_batter = 6) AS "6s"
        FROM fact_delivery d
        JOIN dim_player bat ON d.batter_id = bat.player_id
        JOIN dim_player bowl ON d.bowler_id = bowl.player_id
        JOIN dim_player_meta pm ON bowl.player_name = pm.player_name
        WHERE d.innings IN (1, 2) AND bat.player_name = :pname
        GROUP BY pm.bowling_type
        ORDER BY pm.bowling_type
    """), engine, params={"pname": player_name})
    if len(df) > 0:
        df["Avg"] = (df["Runs"] / df["Outs"].replace(0, np.nan)).round(1)
        df["SR"] = (df["Runs"] * 100.0 / df["Balls"].replace(0, np.nan)).round(1)
        df["Dot %"] = (df["dots"] * 100.0 / df["Balls"].replace(0, np.nan)).round(1)
        df = df[["vs Bowling", "Runs", "Balls", "Outs", "Avg", "SR", "Dot %", "4s", "6s"]]
    return df


def get_venue_era_and_over1_split(engine, canonical_venue_name: str) -> dict:
    """Compare Pre-Impact Sub (2008-2022) vs Impact-Sub Era (2023-2026) + 1st-Over profile at a venue."""
    era_sql = text("""
        WITH inn_stats AS (
            SELECT
                m.match_id,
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
              AND COALESCE(v.canonical_venue, v.venue_name) = :vname
            GROUP BY m.match_id, CAST(LEFT(m.season, 4) AS INT), d.innings
        )
        SELECT
            CASE WHEN season_yr >= 2023 THEN 'Impact-Sub Era (2023–26)' ELSE 'Pre-Impact Sub (2008–22)' END AS era,
            COUNT(DISTINCT match_id) AS matches,
            ROUND(AVG(runs) FILTER (WHERE innings = 1 AND legal_balls >= 114)::numeric, 1) AS avg_inn1,
            ROUND(
                100.0 * COUNT(*) FILTER (WHERE innings = 2 AND result_type IN ('runs', 'wickets') AND batting_team_id = winner_id)
                / NULLIF(COUNT(*) FILTER (WHERE innings = 2 AND result_type IN ('runs', 'wickets')), 0),
                1
            ) AS chase_win_pct,
            ROUND(100.0 * SUM(boundaries) / NULLIF(SUM(legal_balls), 0), 1) AS boundary_pct,
            ROUND(100.0 * SUM(dots) / NULLIF(SUM(legal_balls), 0), 1) AS dot_pct
        FROM inn_stats
        GROUP BY 1
        ORDER BY 1 DESC
    """)
    era_df = pd.read_sql(era_sql, engine, params={"vname": canonical_venue_name})
    if len(era_df) > 0:
        era_df = era_df.rename(columns={
            "era": "Era",
            "matches": "Matches",
            "avg_inn1": "Avg 1st Inn",
            "chase_win_pct": "Chase Win %",
            "boundary_pct": "Boundary %",
            "dot_pct": "Dot %",
        })

    over1_sql = text("""
        SELECT
            COUNT(DISTINCT (d.match_id, d.innings)) AS inn_count,
            ROUND(SUM(d.runs_total)::numeric / NULLIF(COUNT(DISTINCT (d.match_id, d.innings)), 0), 2) AS avg_runs,
            ROUND(SUM(d.is_wicket)::numeric / NULLIF(COUNT(DISTINCT (d.match_id, d.innings)), 0), 2) AS avg_wkts,
            ROUND(
                100.0 * COUNT(*) FILTER (WHERE d.runs_batter IN (4, 6))
                / NULLIF(COUNT(*) FILTER (WHERE d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')), 0),
                1
            ) AS boundary_pct,
            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE d.runs_total = 0
                      AND (d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%'))
                )
                / NULLIF(COUNT(*) FILTER (WHERE d.extras_type IS NULL OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')), 0),
                1
            ) AS dot_pct
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_venue v ON m.venue_id = v.venue_id
        WHERE d.innings IN (1, 2)
          AND d.over_num = 0
          AND COALESCE(v.canonical_venue, v.venue_name) = :vname
    """)
    o1_row = pd.read_sql(over1_sql, engine, params={"vname": canonical_venue_name}).iloc[0]
    over1 = None
    if int(o1_row["inn_count"] or 0) > 0:
        over1 = {
            "inn_count": int(o1_row["inn_count"]),
            "avg_runs": float(o1_row["avg_runs"] or 0.0),
            "avg_wkts": float(o1_row["avg_wkts"] or 0.0),
            "boundary_pct": float(o1_row["boundary_pct"] or 0.0),
            "dot_pct": float(o1_row["dot_pct"] or 0.0),
        }
    return {"era_df": era_df, "over1": over1}


def get_batter_dismissal_profile(engine, player_name: str) -> pd.DataFrame:
    """Breakdown of how a batter is dismissed across all IPL regulation deliveries."""
    df = pd.read_sql(text("""
        SELECT
            COALESCE(d.wicket_kind, 'unknown') AS kind,
            COUNT(*) AS cnt
        FROM fact_delivery d
        JOIN dim_player p ON d.player_out_id = p.player_id
        WHERE d.innings IN (1, 2)
          AND d.is_wicket = 1
          AND p.player_name = :pname
        GROUP BY COALESCE(d.wicket_kind, 'unknown')
        ORDER BY cnt DESC
    """), engine, params={"pname": player_name})
    if len(df) > 0:
        tot = float(df["cnt"].sum())
        df["Dismissal"] = df["kind"].str.title()
        df["Share %"] = (df["cnt"] * 100.0 / tot).round(1) if tot > 0 else 0.0
        df = df[["Dismissal", "cnt", "Share %"]].rename(columns={"cnt": "Count"})
    return df


def get_team_dismissal_mix(engine, team_name: str) -> dict:
    """Fielding/bowling dismissal profile (caught, bowled, lbw, run out, stumped) forced by a team."""
    df = pd.read_sql(text("""
        SELECT
            COUNT(DISTINCT (d.match_id, d.innings)) AS bowl_inns,
            COUNT(*) FILTER (WHERE d.is_wicket = 1) AS total_wkts,
            COUNT(*) FILTER (WHERE d.is_wicket = 1 AND d.wicket_kind IN ('caught', 'caught and bowled')) AS caught,
            COUNT(*) FILTER (WHERE d.is_wicket = 1 AND d.wicket_kind = 'bowled') AS bowled,
            COUNT(*) FILTER (WHERE d.is_wicket = 1 AND d.wicket_kind = 'lbw') AS lbw,
            COUNT(*) FILTER (WHERE d.is_wicket = 1 AND d.wicket_kind = 'run out') AS run_out,
            COUNT(*) FILTER (WHERE d.is_wicket = 1 AND d.wicket_kind = 'stumped') AS stumped
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        JOIN dim_team bt ON d.batting_team_id = bt.team_id
        WHERE d.innings IN (1, 2)
          AND (t1.team_name = :tname OR t2.team_name = :tname)
          AND bt.team_name != :tname
    """), engine, params={"tname": team_name}).iloc[0]
    inns = int(df["bowl_inns"] or 0)
    return {
        "bowl_inns": inns,
        "total_wkts": int(df["total_wkts"] or 0),
        "caught": int(df["caught"] or 0),
        "bowled": int(df["bowled"] or 0),
        "lbw": int(df["lbw"] or 0),
        "run_out": int(df["run_out"] or 0),
        "stumped": int(df["stumped"] or 0),
        "run_outs_per_10": round(float(df["run_out"] or 0) * 10.0 / inns, 2) if inns > 0 else 0.0,
    }


def get_team_historical_rosters(engine) -> dict:
    """Return strictly team-scoped historical IPL player rosters from fact_delivery (ordered recent-first)."""
    bat_df = pd.read_sql(text("""
        SELECT bt.team_name, p.player_name, MAX(m.match_date) AS last_date, SUM(d.runs_batter) AS runs
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_team bt ON d.batting_team_id = bt.team_id
        JOIN dim_player p ON d.batter_id = p.player_id
        WHERE d.innings IN (1, 2)
        GROUP BY bt.team_name, p.player_name
        ORDER BY bt.team_name, MAX(m.match_date) DESC, SUM(d.runs_batter) DESC
    """), engine)

    bowl_df = pd.read_sql(text("""
        SELECT
            CASE WHEN d.batting_team_id = m.team1_id THEN t2.team_name ELSE t1.team_name END AS team_name,
            p.player_name,
            MAX(m.match_date) AS last_date,
            COALESCE(SUM(d.is_wicket) FILTER (
                WHERE d.wicket_kind NOT IN ('run out', 'retired hurt', 'obstructing the field', 'retired out')
                   OR d.wicket_kind IS NULL
            ), 0) AS wkts
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        JOIN dim_player p ON d.bowler_id = p.player_id
        WHERE d.innings IN (1, 2)
        GROUP BY 1, p.player_name
        ORDER BY 1, MAX(m.match_date) DESC, wkts DESC
    """), engine)

    batters_by_team: dict[str, list[str]] = {}
    for t, g in bat_df.groupby("team_name"):
        batters_by_team[t] = g["player_name"].tolist()

    bowlers_by_team: dict[str, list[str]] = {}
    for t, g in bowl_df.groupby("team_name"):
        bowlers_by_team[t] = g["player_name"].tolist()

    all_teams = set(batters_by_team) | set(bowlers_by_team)
    players_by_team: dict[str, list[str]] = {}
    for t in all_teams:
        seen = set()
        merged = []
        for p in batters_by_team.get(t, []) + bowlers_by_team.get(t, []):
            if p not in seen:
                seen.add(p)
                merged.append(p)
        players_by_team[t] = merged

    return {
        "batters_by_team": batters_by_team,
        "bowlers_by_team": bowlers_by_team,
        "players_by_team": players_by_team,
    }
