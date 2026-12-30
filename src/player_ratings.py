"""Era-adjusted, strictly pre-match Bayesian player impact ratings & Playing XI aggregation.

Key guarantees:
  * Both batting & bowling impact are zero-centered against a rolling 60-match era baseline
    (runs per ball AND outs per ball) so modern & early eras are directly comparable.
  * Pre-match XI features for match `m` use each team's PREVIOUS match appearances (`team_last_xi`),
    eliminating outcome-dependent selection bias (winning chasing teams batting fewer players).
"""
import numpy as np
import pandas as pd
from sqlalchemy import text
from src.config import canonical_venue

_DECAY = 0.90          # Per-player match decay so recent seasons dominate
_PRIOR_BALLS = 120.0   # Bayesian shrinkage toward 0 (league average)
_WKT_RUN_VALUE = 6.0   # Symmetric run value per dismissal for batting & bowling
_GLOBAL_WEIGHT = 0.25  # Gentle blend for recent 180-day global T20 form


def _load_match_player_tables(engine):
    matches = pd.read_sql(text("""
        SELECT m.match_id, m.match_date, m.season, v.venue_name,
               t1.team_name AS team1, t2.team_name AS team2,
               tw.team_name AS toss_winner, m.toss_decision,
               w.team_name AS winner, m.result_type
        FROM fact_match m
        JOIN dim_venue v ON m.venue_id = v.venue_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        LEFT JOIN dim_team tw ON m.toss_winner_id = tw.team_id
        LEFT JOIN dim_team w ON m.winner_id = w.team_id
        ORDER BY m.match_date ASC, m.match_id ASC
    """), engine)
    matches["venue_name"] = matches["venue_name"].apply(canonical_venue)

    deliv = pd.read_sql(text("""
        SELECT d.match_id,
               d.batting_team_id,
               d.batter_id,
               d.non_striker_id,
               d.bowler_id,
               d.player_out_id,
               d.runs_batter,
               d.runs_extras,
               d.runs_total,
               d.is_wicket,
               d.wicket_kind,
               d.extras_type
        FROM fact_delivery d
        WHERE d.innings IN (1, 2)
    """), engine)

    team_map = pd.read_sql(text("SELECT team_id, team_name FROM dim_team"), engine).set_index("team_id")["team_name"].to_dict()
    player_map = pd.read_sql(text("SELECT player_id, player_name FROM dim_player"), engine).set_index("player_id")["player_name"].to_dict()

    deliv["bat_team"] = deliv["batting_team_id"].map(team_map)
    deliv["batter"] = deliv["batter_id"].map(player_map)
    deliv["non_striker"] = deliv["non_striker_id"].map(player_map)
    deliv["bowler"] = deliv["bowler_id"].map(player_map)
    deliv["player_out"] = deliv["player_out_id"].map(player_map)

    deliv = deliv.merge(matches[["match_id", "team1", "team2"]], on="match_id", how="left")
    deliv["bowl_team"] = np.where(deliv["bat_team"] == deliv["team1"], deliv["team2"], deliv["team1"])

    ext = deliv["extras_type"].fillna("")
    deliv["is_bat_ball"] = (~ext.str.contains("wides")).astype(np.int8)
    deliv["is_legal"] = (~(ext.str.contains("wides") | ext.str.contains("noballs"))).astype(np.int8)
    deduct = np.where(
        ext.isin(["byes", "legbyes"]),
        deliv["runs_extras"],
        np.where(ext.isin(["byes+noballs", "legbyes+noballs"]), np.maximum(deliv["runs_extras"] - 1, 0), 0),
    )
    deliv["bowl_runs"] = deliv["runs_total"] - deduct
    deliv["bowl_wkt"] = (
        (deliv["is_wicket"] == 1)
        & (~deliv["wicket_kind"].isin(["run out", "retired hurt", "obstructing the field", "retired out"]))
    ).astype(np.int8)

    bat_pm = deliv.groupby(["match_id", "bat_team", "batter"], as_index=False).agg(
        runs=("runs_batter", "sum"),
        balls=("is_bat_ball", "sum"),
    ).rename(columns={"bat_team": "team", "batter": "player"})

    # Exact dismissals per batter per match (is_wicket already excludes retired hurt)
    outs_pm = (
        deliv[(deliv["is_wicket"] == 1) & deliv["player_out"].notna()]
        .groupby(["match_id", "bat_team", "player_out"], as_index=False)
        .size()
        .rename(columns={"bat_team": "team", "player_out": "player", "size": "outs"})
    )
    bat_pm = bat_pm.merge(outs_pm, on=["match_id", "team", "player"], how="left")
    bat_pm["outs"] = bat_pm["outs"].fillna(0).astype(float)

    ns_pm = deliv[["match_id", "bat_team", "non_striker"]].drop_duplicates().rename(
        columns={"bat_team": "team", "non_striker": "player"}
    )

    bowl_pm = deliv.groupby(["match_id", "bowl_team", "bowler"], as_index=False).agg(
        balls=("is_legal", "sum"),
        runs_conceded=("bowl_runs", "sum"),
        wkts=("bowl_wkt", "sum"),
    ).rename(columns={"bowl_team": "team", "bowler": "player"})

    match_era_df = deliv.groupby("match_id", as_index=False).agg(
        m_runs=("runs_total", "sum"),
        m_balls=("is_legal", "sum"),
        m_outs=("is_wicket", "sum"),
    )

    global_recent = pd.read_sql(text("""
        WITH max_dt AS (SELECT MAX(match_date) AS dt FROM fact_global_t20_form)
        SELECT player_name AS player,
               SUM(runs_scored) AS g_bat_runs,
               SUM(balls_faced) AS g_bat_balls,
               SUM(runs_conceded) AS g_bowl_runs,
               SUM(balls_bowled) AS g_bowl_balls,
               SUM(wickets_taken) AS g_wkts
        FROM fact_global_t20_form, max_dt
        WHERE match_date >= max_dt.dt - INTERVAL '180 days'
        GROUP BY player_name
    """), engine)
    return matches, bat_pm, ns_pm, bowl_pm, match_era_df, global_recent


def _bat_rating(state: dict | None) -> float:
    if not state or state["balls"] <= 0:
        return 0.0
    shrink = state["balls"] / (state["balls"] + _PRIOR_BALLS)
    return float((state["impact"] / state["balls"]) * 20.0 * shrink)


def _bowl_rating(state: dict | None) -> float:
    if not state or state["balls"] <= 0:
        return 0.0
    shrink = state["balls"] / (state["balls"] + _PRIOR_BALLS)
    return float((state["impact"] / state["balls"]) * 24.0 * shrink)


def summarize_xi(players: list[str], bat_ratings: dict, bowl_ratings: dict) -> dict:
    """Aggregate batting depth (top 7 batters) and bowling depth (top 5 bowlers) for a Playing XI."""
    if not players:
        return {"xi_bat": 0.0, "xi_bowl": 0.0, "xi_net": 0.0}
    bat_vals = sorted([bat_ratings.get(p, 0.0) for p in players], reverse=True)
    bowl_vals = sorted([bowl_ratings.get(p, 0.0) for p in players], reverse=True)
    top7 = float(np.mean(bat_vals[:7])) if bat_vals else 0.0
    top5 = float(np.mean(bowl_vals[:5])) if bowl_vals else 0.0
    return {"xi_bat": round(top7, 3), "xi_bowl": round(top5, 3), "xi_net": round(top7 + top5, 3)}


def _build_ratings_history(engine):
    matches, bat_pm, ns_pm, bowl_pm, match_era_df, global_recent = _load_match_player_tables(engine)
    m_era_map = match_era_df.set_index("match_id")[["m_runs", "m_balls", "m_outs"]].to_dict("index")

    bat_by_m = {mid: g for mid, g in bat_pm.groupby("match_id")}
    ns_by_m = {mid: g for mid, g in ns_pm.groupby("match_id")}
    bowl_by_m = {mid: g for mid, g in bowl_pm.groupby("match_id")}

    recent_runs: list[float] = []
    recent_balls: list[float] = []
    recent_outs: list[float] = []

    bat_state: dict[str, dict] = {}
    bowl_state: dict[str, dict] = {}
    last_played_year: dict[str, int] = {}
    team_last_xi: dict[str, list[str]] = {}
    xi_records = []

    for row in matches.itertuples(index=False):
        mid = row.match_id
        t1, t2 = row.team1, row.team2
        m_year = int(str(row.season)[:4])

        # STRICTLY PRE-MATCH XI: use each team's PREVIOUS match XI (zero outcome-dependent bias!)
        t1_pre_xi = team_last_xi.get(t1, [])
        t2_pre_xi = team_last_xi.get(t2, [])
        snap_players = set(t1_pre_xi + t2_pre_xi)
        bat_r_snap = {p: _bat_rating(bat_state.get(p)) for p in snap_players}
        bowl_r_snap = {p: _bowl_rating(bowl_state.get(p)) for p in snap_players}

        s1 = summarize_xi(t1_pre_xi, bat_r_snap, bowl_r_snap)
        s2 = summarize_xi(t2_pre_xi, bat_r_snap, bowl_r_snap)

        xi_records.append({
            "match_id": mid,
            "t1_xi_bat": s1["xi_bat"],
            "t2_xi_bat": s2["xi_bat"],
            "t1_xi_bowl": s1["xi_bowl"],
            "t2_xi_bowl": s2["xi_bowl"],
            "xi_bat_diff": round(s1["xi_bat"] - s2["xi_bat"], 3),
            "xi_bowl_diff": round(s1["xi_bowl"] - s2["xi_bowl"], 3),
            "xi_net_diff": round(s1["xi_net"] - s2["xi_net"], 3),
        })

        # Compute rolling era baseline (runs/ball & outs/ball) strictly prior to updating match mid
        tot_b = sum(recent_balls)
        era_rpb = (sum(recent_runs) / tot_b) if tot_b > 0 else (160.0 / 120.0)
        era_opb = (sum(recent_outs) / tot_b) if tot_b > 0 else (6.0 / 120.0)

        # Collect actual match appearances AFTER recording pre-match features
        team_players: dict[str, set[str]] = {t1: set(), t2: set()}
        bm = bat_by_m.get(mid)
        nm = ns_by_m.get(mid)
        bwm = bowl_by_m.get(mid)
        if bm is not None:
            for r in bm.itertuples(index=False):
                team_players.setdefault(r.team, set()).add(r.player)
                st = bat_state.setdefault(r.player, {"impact": 0.0, "balls": 0.0})
                # Zero-sum dismissal-adjusted batting impact
                imp = (float(r.runs) - era_rpb * float(r.balls)) - _WKT_RUN_VALUE * (float(r.outs) - era_opb * float(r.balls))
                st["impact"] = st["impact"] * _DECAY + imp
                st["balls"] = st["balls"] * _DECAY + float(r.balls)
                last_played_year[r.player] = m_year
        if nm is not None:
            for r in nm.itertuples(index=False):
                team_players.setdefault(r.team, set()).add(r.player)
        if bwm is not None:
            for r in bwm.itertuples(index=False):
                team_players.setdefault(r.team, set()).add(r.player)
                st = bowl_state.setdefault(r.player, {"impact": 0.0, "balls": 0.0})
                imp = (era_rpb * float(r.balls) - float(r.runs_conceded)) + _WKT_RUN_VALUE * (float(r.wkts) - era_opb * float(r.balls))
                st["impact"] = st["impact"] * _DECAY + imp
                st["balls"] = st["balls"] * _DECAY + float(r.balls)
                last_played_year[r.player] = m_year

        # Carry forward missing players from previous XI if a dominant win meant fewer than 11 appeared
        for team in (t1, t2):
            seen = sorted(team_players.get(team, set()))
            if seen:
                prev = team_last_xi.get(team, [])
                merged = seen + [p for p in prev if p not in seen]
                team_last_xi[team] = merged[:11]

        mr = m_era_map.get(mid)
        if mr and mr["m_balls"] > 0:
            recent_runs.append(float(mr["m_runs"]))
            recent_balls.append(float(mr["m_balls"]))
            recent_outs.append(float(mr["m_outs"]))
            if len(recent_runs) > 60:
                recent_runs.pop(0)
                recent_balls.pop(0)
                recent_outs.pop(0)

    tot_b = sum(recent_balls)
    latest_era_rpb = (sum(recent_runs) / tot_b) if tot_b > 0 else (180.0 / 120.0)
    latest_year = int(str(matches["season"].max())[:4])

    final_bat = {}
    for p, st in bat_state.items():
        gap = max(0, latest_year - last_played_year.get(p, latest_year))
        final_bat[p] = round(_bat_rating(st) * (0.8 ** max(0, gap - 1)), 3)

    final_bowl = {}
    for p, st in bowl_state.items():
        gap = max(0, latest_year - last_played_year.get(p, latest_year))
        final_bowl[p] = round(_bowl_rating(st) * (0.8 ** max(0, gap - 1)), 3)

    # Gentle live blend with recent 180-day global T20 form (bowling includes wickets; batting is runs-rate)
    latest_era_opb = (sum(recent_outs) / tot_b) if tot_b > 0 else (6.0 / 120.0)
    for r in global_recent.itertuples(index=False):
        if r.g_bat_balls and r.g_bat_balls >= 20:
            g_imp = float(r.g_bat_runs) - latest_era_rpb * float(r.g_bat_balls)
            g_bat = _bat_rating({"impact": g_imp, "balls": float(r.g_bat_balls)})
            final_bat[r.player] = round((1.0 - _GLOBAL_WEIGHT) * final_bat.get(r.player, 0.0) + _GLOBAL_WEIGHT * g_bat, 3)
        if r.g_bowl_balls and r.g_bowl_balls >= 24:
            g_imp = (latest_era_rpb * float(r.g_bowl_balls) - float(r.g_bowl_runs)) + _WKT_RUN_VALUE * (float(r.g_wkts) - latest_era_opb * float(r.g_bowl_balls))
            g_bowl = _bowl_rating({"impact": g_imp, "balls": float(r.g_bowl_balls)})
            final_bowl[r.player] = round((1.0 - _GLOBAL_WEIGHT) * final_bowl.get(r.player, 0.0) + _GLOBAL_WEIGHT * g_bowl, 3)

    return pd.DataFrame(xi_records), final_bat, final_bowl, team_last_xi, round(latest_era_rpb * 6.0, 2)


def build_prematch_xi_features(engine) -> pd.DataFrame:
    """Return strictly pre-match per-match Playing XI strength features for training."""
    xi_df, _, _, _, _ = _build_ratings_history(engine)
    return xi_df


def get_current_player_ratings_and_xis(engine):
    """Return (bat_ratings, bowl_ratings, team_last_xi, era_rpo) for live Streamlit XI selector."""
    _, final_bat, final_bowl, team_last_xi, era_rpo = _build_ratings_history(engine)
    return final_bat, final_bowl, team_last_xi, era_rpo
