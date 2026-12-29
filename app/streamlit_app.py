import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from src.weather_api import get_live_weather

st.set_page_config(page_title="CricIQ v2 — Full-Lifecycle IPL Platform", page_icon="🏏", layout="wide")

# Exact canonical mapping matching dim_venue in criciq_db
VENUE_ALIAS_MAP = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium": "IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium": "IS Bindra Stadium, Mohali",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
}


def canonical_venue(name: str) -> str:
    if not isinstance(name, str):
        return name
    clean = name.strip()
    return VENUE_ALIAS_MAP.get(clean, clean)


@st.cache_resource
def load_models():
    chase_model = joblib.load("src/win_predictor_v2.pkl")
    prematch_model = joblib.load("src/prematch_predictor.pkl")
    innings1_model = joblib.load("src/innings1_predictor.pkl")
    return chase_model, prematch_model, innings1_model


@st.cache_data
def load_db_data():
    engine = create_engine("postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db")

    teams = pd.read_sql(text("SELECT team_name FROM dim_team ORDER BY team_name"), engine)["team_name"].tolist()

    # Load ALL matches including No Result (winner_id IS NULL)
    all_matches = pd.read_sql(text("""
        SELECT m.match_id, m.match_date, v.venue_name,
               t1.team_name AS team1, t2.team_name AS team2,
               tw.team_name AS toss_winner, m.toss_decision,
               w.team_name AS winner
        FROM fact_match m
        JOIN dim_venue v ON m.venue_id = v.venue_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        LEFT JOIN dim_team tw ON m.toss_winner_id = tw.team_id
        LEFT JOIN dim_team w ON m.winner_id = w.team_id
        ORDER BY m.match_date ASC, m.match_id ASC
    """), engine)

    # Apply canonical venue mapping so renamed stadiums merge cleanly
    all_matches["raw_venue_name"] = all_matches["venue_name"]
    all_matches["venue_name"] = all_matches["venue_name"].apply(canonical_venue)
    venues = sorted(all_matches["venue_name"].dropna().unique().tolist())

    # Decided matches only (used for Elo, Form, H2H)
    decided_matches = all_matches[all_matches["winner"].notna()].copy()

    # Pull raw innings totals, then aggregate by canonical venue_name in Pandas
    raw_inn = pd.read_sql(text("""
        SELECT d.match_id, v.venue_name, d.innings,
               SUM(d.runs_total) AS runs,
               SUM(d.is_wicket) AS wickets
        FROM fact_delivery d
        JOIN fact_match m ON d.match_id = m.match_id
        JOIN dim_venue v ON m.venue_id = v.venue_id
        WHERE d.innings IN (1, 2)
        GROUP BY d.match_id, v.venue_name, d.innings
    """), engine)
    raw_inn["venue_name"] = raw_inn["venue_name"].apply(canonical_venue)

    inn1 = raw_inn[raw_inn["innings"] == 1].groupby("venue_name").agg(
        avg_inn1_score=("runs", "mean"),
        inn1_runs=("runs", "sum"),
        inn1_wkts=("wickets", "sum"),
    )
    inn2 = raw_inn[raw_inn["innings"] == 2].groupby("venue_name").agg(
        avg_inn2_score=("runs", "mean"),
        inn2_runs=("runs", "sum"),
        inn2_wkts=("wickets", "sum"),
    )
    venue_stats = inn1.join(inn2, how="outer").reset_index()
    venue_stats["avg_inn1_score"] = venue_stats["avg_inn1_score"].round(1)
    venue_stats["avg_inn2_score"] = venue_stats["avg_inn2_score"].round(1)
    venue_stats["inn1_runs_per_wkt"] = (venue_stats["inn1_runs"] / venue_stats["inn1_wkts"].replace(0, np.nan)).round(1)
    venue_stats["inn2_runs_per_wkt"] = (venue_stats["inn2_runs"] / venue_stats["inn2_wkts"].replace(0, np.nan)).round(1)

    # Team 1st & 2nd Innings Avg Scores & Bowling Averages
    team_stats = pd.read_sql(text("""
        WITH team_inn AS (
            SELECT d.match_id, t.team_name, d.innings,
                   SUM(d.runs_total) AS runs,
                   SUM(d.is_wicket) AS wickets
            FROM fact_delivery d
            JOIN dim_team t ON d.batting_team_id = t.team_id
            WHERE d.innings IN (1, 2)
            GROUP BY d.match_id, t.team_name, d.innings
        )
        SELECT team_name,
               ROUND(AVG(runs) FILTER (WHERE innings = 1), 1) AS avg_inn1_score,
               ROUND(AVG(runs) FILTER (WHERE innings = 2), 1) AS avg_inn2_score,
               ROUND(SUM(runs) FILTER (WHERE innings = 1)::NUMERIC / NULLIF(SUM(wickets) FILTER (WHERE innings = 1), 0), 1) AS inn1_rpw,
               ROUND(SUM(runs) FILTER (WHERE innings = 2)::NUMERIC / NULLIF(SUM(wickets) FILTER (WHERE innings = 2), 0), 1) AS inn2_rpw
        FROM team_inn
        GROUP BY team_name
    """), engine)

    # Exact legal balls faced & Strike Rate (excludes only wides per official T20/IPL rules)
    players = pd.read_sql(text("""
        SELECT p.player_name,
               COUNT(*) FILTER (
                   WHERE d.extras_type IS NULL
                      OR d.extras_type NOT LIKE '%wides%'
               ) AS balls,
               SUM(d.runs_batter) AS runs,
               ROUND(
                   SUM(d.runs_batter)::NUMERIC * 100.0 /
                   NULLIF(COUNT(*) FILTER (
                       WHERE d.extras_type IS NULL
                          OR d.extras_type NOT LIKE '%wides%'
                   ), 0),
                   1
               ) AS sr
        FROM fact_delivery d
        JOIN dim_player p ON d.batter_id = p.player_id
        WHERE d.innings = 2
        GROUP BY p.player_name
        HAVING COUNT(*) FILTER (
                   WHERE d.extras_type IS NULL
                      OR d.extras_type NOT LIKE '%wides%'
               ) >= 100
        ORDER BY runs DESC
    """), engine)

    # Global Recent T20 Form (Last 180 days from latest date in DB)
    global_form = pd.read_sql(text("""
        WITH max_dt AS (SELECT MAX(match_date) AS dt FROM fact_global_t20_form)
        SELECT player_name,
               COUNT(*) AS matches,
               SUM(runs_scored) AS runs,
               SUM(balls_faced) AS balls,
               ROUND((SUM(runs_scored)::NUMERIC / NULLIF(SUM(balls_faced), 0)) * 100, 1) AS sr,
               SUM(wickets_taken) AS wickets,
               MAX(match_date) AS last_played
        FROM fact_global_t20_form, max_dt
        WHERE match_date >= max_dt.dt - INTERVAL '180 days'
        GROUP BY player_name
    """), engine)

    # Compute current Elo ratings from chronological decided matches
    team_elo = {}
    K = 24.0
    for _, row in decided_matches.iterrows():
        t1, t2, w = row["team1"], row["team2"], row["winner"]
        r1 = team_elo.get(t1, 1500.0)
        r2 = team_elo.get(t2, 1500.0)
        expected_t1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        actual_t1 = 1.0 if w == t1 else 0.0
        team_elo[t1] = r1 + K * (actual_t1 - expected_t1)
        team_elo[t2] = r2 + K * ((1.0 - actual_t1) - (1.0 - expected_t1))

    matches_desc = decided_matches.sort_values(["match_date", "match_id"], ascending=False).reset_index(drop=True)
    return teams, venues, all_matches, matches_desc, venue_stats, team_stats, players, global_form, team_elo


chase_model, prematch_model, innings1_model = load_models()
teams, venues, all_matches_df, matches_df, venue_stats_df, team_stats_df, players_df, global_df, team_elo = load_db_data()

st.title("🏏 CricIQ v2: Complete IPL Match Intelligence Platform")
st.caption("Pre-Match & Toss Strategy → Merged Canonical Stadium Analytics → 1st Innings Par Score → 2nd Innings Live Chase")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Pre-Match, Toss & Venue Intelligence",
    "2️⃣ 1st Innings Par Score (16.11 MAE)",
    "3️⃣ 2nd Innings Live Chase (0.8523 AUC)"
])

# ==========================================================
# TAB 1: PRE-MATCH, TOSS DECISION & VENUE/TEAM INTELLIGENCE
# ==========================================================
with tab1:
    c_t1, c_t2, c_v = st.columns([1, 1, 1.3])
    with c_t1:
        team1 = st.selectbox("Team 1", teams, index=0, key="pm_t1")
    with c_t2:
        team2 = st.selectbox("Team 2", [t for t in teams if t != team1], index=0, key="pm_t2")
    with c_v:
        pm_venue = st.selectbox("Match Venue / Stadium", venues, key="pm_venue")

    # Live Weather & Dew Risk
    weather = get_live_weather(pm_venue)
    if weather:
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Temp", f"{weather['temp']}°C")
        w2.metric("Humidity", f"{weather['humidity']}%")
        w3.metric("Rain Prob", f"{weather['rain_prob']}%")
        w4.metric("Dew Risk", weather["dew_risk"])
    else:
        st.caption("Live weather currently unavailable for this stadium (using historical venue metrics).")

    # Exact Venue Match Result Breakdown (merged across historical renames)
    v_all = all_matches_df[all_matches_df["venue_name"] == pm_venue]
    v_total = len(v_all)
    v_no_result = int(v_all["winner"].isna().sum())
    v_decided = v_all[v_all["winner"].notna()]

    bat_first_won = int(v_decided.apply(
        lambda r: (
            (r["toss_winner"] == r["winner"] and str(r["toss_decision"]).lower() == "bat") or
            (r["toss_winner"] != r["winner"] and str(r["toss_decision"]).lower() == "field")
        ),
        axis=1
    ).sum()) if len(v_decided) > 0 else 0
    chase_won = len(v_decided) - bat_first_won
    pm_v_chase = (chase_won / len(v_decided)) if len(v_decided) > 0 else 0.52

    st.markdown(f"#### 🏟️ {pm_venue} — Match Result Breakdown")
    r_v1, r_v2, r_v3, r_v4, r_v5 = st.columns(5)
    r_v1.metric("Total Matches", f"{v_total}")
    r_v2.metric("Batting 1st Won", f"{bat_first_won}")
    r_v3.metric("Chasing Won", f"{chase_won}")
    r_v4.metric("No Result", f"{v_no_result}")
    r_v5.metric("Chase Win %", f"{pm_v_chase*100:.1f}%")

    # Venue Scoring & Bowling Averages
    vs_row = venue_stats_df[venue_stats_df["venue_name"] == pm_venue]
    avg1 = float(vs_row["avg_inn1_score"].iloc[0]) if len(vs_row) > 0 and pd.notna(vs_row["avg_inn1_score"].iloc[0]) else 165.0
    avg2 = float(vs_row["avg_inn2_score"].iloc[0]) if len(vs_row) > 0 and pd.notna(vs_row["avg_inn2_score"].iloc[0]) else 155.0
    rpw1 = float(vs_row["inn1_runs_per_wkt"].iloc[0]) if len(vs_row) > 0 and pd.notna(vs_row["inn1_runs_per_wkt"].iloc[0]) else 28.0
    rpw2 = float(vs_row["inn2_runs_per_wkt"].iloc[0]) if len(vs_row) > 0 and pd.notna(vs_row["inn2_runs_per_wkt"].iloc[0]) else 26.0

    s_v1, s_v2, s_v3, s_v4 = st.columns(4)
    s_v1.metric("Avg 1st Innings Score", f"{avg1:.1f}")
    s_v2.metric("Avg 2nd Innings Score", f"{avg2:.1f}")
    s_v3.metric("1st Inn Runs/Wkt", f"{rpw1:.1f}")
    s_v4.metric("2nd Inn Runs/Wkt", f"{rpw2:.1f}")

    # Condition-Based Toss Decision Engine (Bat vs Bowl First)
    dew_high = weather is not None and weather.get("dew_risk") == "High"
    if pm_v_chase >= 0.54 or dew_high:
        rec_call = "BOWL FIRST (Chase)"
        rec_reason = f"Chasing teams win {pm_v_chase*100:.1f}% of decided matches" + (" and **High Dew Risk** is active live." if dew_high else " at this venue.")
        st.success(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")
    elif pm_v_chase <= 0.46:
        rec_call = "BAT FIRST (Defend)"
        rec_reason = f"Teams defending win {(1 - pm_v_chase)*100:.1f}% of decided matches here with Avg 1st Innings {avg1:.1f}."
        st.info(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")
    else:
        rec_call = "BALANCED (Slight Edge to Bowling First)"
        rec_reason = f"Venue is nearly even ({pm_v_chase*100:.1f}% chase wins across {len(v_decided)} decided matches)."
        st.warning(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")

    # Team Comparison Table
    r1 = team_elo.get(team1, 1500.0)
    r2 = team_elo.get(team2, 1500.0)
    t1_hist = matches_df[(matches_df["team1"] == team1) | (matches_df["team2"] == team1)]
    t2_hist = matches_df[(matches_df["team1"] == team2) | (matches_df["team2"] == team2)]
    t1_l5 = (t1_hist.head(5)["winner"] == team1).mean() if len(t1_hist) > 0 else 0.5
    t2_l5 = (t2_hist.head(5)["winner"] == team2).mean() if len(t2_hist) > 0 else 0.5
    t1_l10 = (t1_hist.head(10)["winner"] == team1).mean() if len(t1_hist) > 0 else 0.5
    t2_l10 = (t2_hist.head(10)["winner"] == team2).mean() if len(t2_hist) > 0 else 0.5

    ts1 = team_stats_df[team_stats_df["team_name"] == team1]
    ts2 = team_stats_df[team_stats_df["team_name"] == team2]

    pm_h2h = matches_df[
        ((matches_df["team1"] == team1) & (matches_df["team2"] == team2)) |
        ((matches_df["team1"] == team2) & (matches_df["team2"] == team1))
    ]
    h2h_t1 = (pm_h2h["winner"] == team1).mean() if len(pm_h2h) > 0 else 0.5

    comp_df = pd.DataFrame({
        "Metric": ["Elo Rating", "Last 5 Win %", "Last 10 Win %", "Avg 1st Inn Score", "Avg 2nd Inn Score", "1st Inn Runs/Wkt", "2nd Inn Runs/Wkt"],
        team1: [
            f"{r1:.0f}", f"{t1_l5*100:.0f}%", f"{t1_l10*100:.0f}%",
            f"{ts1['avg_inn1_score'].iloc[0]}" if len(ts1) else "-",
            f"{ts1['avg_inn2_score'].iloc[0]}" if len(ts1) else "-",
            f"{ts1['inn1_rpw'].iloc[0]}" if len(ts1) else "-",
            f"{ts1['inn2_rpw'].iloc[0]}" if len(ts1) else "-",
        ],
        team2: [
            f"{r2:.0f}", f"{t2_l5*100:.0f}%", f"{t2_l10*100:.0f}%",
            f"{ts2['avg_inn1_score'].iloc[0]}" if len(ts2) else "-",
            f"{ts2['avg_inn2_score'].iloc[0]}" if len(ts2) else "-",
            f"{ts2['inn1_rpw'].iloc[0]}" if len(ts2) else "-",
            f"{ts2['inn2_rpw'].iloc[0]}" if len(ts2) else "-",
        ],
    })
    st.markdown(f"#### ⚔️ Team Comparison (H2H: **{team1} {h2h_t1*100:.0f}%** across {len(pm_h2h)} matches)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.divider()
    tc1, tc2 = st.columns(2)
    with tc1:
        toss_winner = st.radio("Toss Winner", [team1, team2], horizontal=True)
    with tc2:
        toss_decision = st.radio("Toss Decision", ["field", "bat"], horizontal=True)

    if st.button("Predict Pre-Match Winner", type="primary", use_container_width=True):
        pm_df = pd.DataFrame({
            "team1": [team1], "team2": [team2], "venue_name": [pm_venue],
            "t1_elo": [r1], "t2_elo": [r2], "elo_diff": [r1 - r2],
            "t1_last5_win_pct": [t1_l5], "t2_last5_win_pct": [t2_l5],
            "t1_last10_win_pct": [t1_l10], "t2_last10_win_pct": [t2_l10],
            "form_diff_10": [t1_l10 - t2_l10], "h2h_t1_win_pct": [h2h_t1],
            "venue_chase_win_pct": [pm_v_chase],
            "toss_won_by_t1": [1 if toss_winner == team1 else 0],
            "toss_decision_field": [1 if toss_decision == "field" else 0],
        })
        t1_prob = float(prematch_model.predict_proba(pm_df)[0][1])
        st.subheader(f"{team1}: {t1_prob*100:.1f}%")
        st.progress(t1_prob)
        st.subheader(f"{team2}: {(1 - t1_prob)*100:.1f}%")
        st.progress(1 - t1_prob)
        st.caption("Model: HistGradientBoostingClassifier (Elo + Rolling Form + H2H + Venue) • ROC-AUC: 0.5401")

# ==========================================================
# TAB 2: 1ST INNINGS PAR SCORE PREDICTOR (0–19 OVERS, 0–5 BALLS)
# ==========================================================
with tab2:
    st.subheader("1st Innings Projected Final Score")
    ic_t, ic_v = st.columns(2)
    with ic_t:
        i1_team = st.selectbox("Batting Team (1st Innings)", teams, index=0, key="i1_bat")
    with ic_v:
        i1_venue = st.selectbox("Venue / Stadium", venues, key="i1_venue")

    vs1_row = venue_stats_df[venue_stats_df["venue_name"] == i1_venue]
    v_par = float(vs1_row["avg_inn1_score"].iloc[0]) if len(vs1_row) > 0 and pd.notna(vs1_row["avg_inn1_score"].iloc[0]) else 165.0

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        i1_score = st.number_input("Current Score", min_value=0, max_value=300, value=0, key="i1_score")
    with ic2:
        i1_ov = st.number_input("Completed Overs (0–19)", min_value=0, max_value=19, value=0, step=1, key="i1_ov")
    with ic3:
        i1_ball = st.number_input("Balls in Over (0–5)", min_value=0, max_value=5, value=0, step=1, key="i1_ball")
    with ic4:
        i1_wickets = st.number_input("Wickets Fallen", min_value=0, max_value=9, value=0, key="i1_wkts")

    if st.button("Project Final Score", type="primary", use_container_width=True):
        b_bowled = i1_ov * 6 + i1_ball
        b_left = 120 - b_bowled
        w_left = 10 - i1_wickets
        curr_rr = (i1_score * 6) / b_bowled if b_bowled > 0 else 0.0

        i1_df = pd.DataFrame({
            "batting_team": [i1_team],
            "venue_name": [i1_venue],
            "current_score": [i1_score],
            "balls_left": [b_left],
            "wickets_left": [w_left],
            "crr": [curr_rr],
        })

        proj = float(innings1_model.predict(i1_df)[0])
        proj_score = max(int(round(proj)), i1_score)
        diff_par = proj_score - v_par

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Projected Final Score", f"{proj_score}")
        r2.metric("Expected Range (±16)", f"{max(i1_score, proj_score - 16)} – {proj_score + 16}")
        r3.metric("Venue Avg 1st Inn", f"{v_par:.1f}", delta=f"{diff_par:+.1f} vs Par")
        r4.metric("Current Run Rate", f"{curr_rr:.2f}")

        if b_bowled < 18:
            st.caption("Note: Under 3 overs bowled, projection blends heavily with historical team/venue baseline.")

# ==========================================================
# TAB 3: 2ND INNINGS LIVE CHASE PREDICTOR (0–19 OVERS, 0–5 BALLS)
# ==========================================================
with tab3:
    col1, col2, col3_v = st.columns([1, 1, 1.3])
    with col1:
        batting_team = st.selectbox("Batting Team (Chasing)", teams, index=0, key="chase_bat")
    with col2:
        bowling_team = st.selectbox("Bowling Team (Defending)", [t for t in teams if t != batting_team], index=0, key="chase_bowl")
    with col3_v:
        venue = st.selectbox("Venue / Stadium", venues, key="chase_venue")

    weather_c = get_live_weather(venue)
    recent_bat = matches_df[(matches_df["team1"] == batting_team) | (matches_df["team2"] == batting_team)].head(5)
    team_last_5 = (recent_bat["winner"] == batting_team).mean() if len(recent_bat) > 0 else 0.5
    h2h = matches_df[
        ((matches_df["team1"] == batting_team) & (matches_df["team2"] == bowling_team)) |
        ((matches_df["team1"] == bowling_team) & (matches_df["team2"] == batting_team))
    ]
    h2h_pct = (h2h["winner"] == batting_team).mean() if len(h2h) > 0 else 0.5

    vc_all = all_matches_df[all_matches_df["venue_name"] == venue]
    vc_dec = vc_all[vc_all["winner"].notna()]
    vc_bat1 = int(vc_dec.apply(
        lambda r: (
            (r["toss_winner"] == r["winner"] and str(r["toss_decision"]).lower() == "bat") or
            (r["toss_winner"] != r["winner"] and str(r["toss_decision"]).lower() == "field")
        ),
        axis=1
    ).sum()) if len(vc_dec) > 0 else 0
    venue_chase_pct = ((len(vc_dec) - vc_bat1) / len(vc_dec)) if len(vc_dec) > 0 else 0.52

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{batting_team} Last 5", f"{team_last_5*100:.0f}%")
    c2.metric("H2H Win %", f"{h2h_pct*100:.0f}% ({len(h2h)})")
    c3.metric("Venue Chase Bias", f"{venue_chase_pct*100:.1f}%")
    c4.metric("Live Dew Risk", weather_c["dew_risk"] if weather_c else "N/A")

    toss_won = st.checkbox("Chasing team won the toss?", value=True, key="chase_toss")
    striker = st.selectbox("Key Batter on Strike (IPL Chase + Global Recent Form)", players_df["player_name"].tolist())
    striker_row = players_df[players_df["player_name"] == striker].iloc[0]

    st.info(
        f"🎯 **{striker} IPL Chase Record:** **{int(striker_row['runs']):,} runs** | "
        f"SR: **{striker_row['sr']}** ({int(striker_row['balls']):,} legal balls)"
    )

    g_match = global_df[global_df["player_name"] == striker]
    if len(g_match) > 0:
        gr = g_match.iloc[0]
        g_sr = gr["sr"] if pd.notna(gr["sr"]) else 0.0
        st.success(
            f"🌍 **Global Recent T20 Form (Last 180 Days):** "
            f"**{int(gr['runs'])} runs** in **{int(gr['matches'])} matches** | "
            f"SR: **{g_sr}** | Last Played: `{gr['last_played']}`"
        )

    c_tgt, c_sc, c_ov, c_bl, c_wk = st.columns(5)
    with c_tgt:
        target = st.number_input("Target Score", min_value=1, max_value=350, value=185)
    with c_sc:
        score = st.number_input("Current Score", min_value=0, max_value=int(target), value=0)
    with c_ov:
        ov_comp = st.number_input("Overs (0–19)", min_value=0, max_value=19, value=0, step=1, key="ch_ov")
    with c_bl:
        bl_in_ov = st.number_input("Balls (0–5)", min_value=0, max_value=5, value=0, step=1, key="ch_bl")
    with c_wk:
        wickets = st.number_input("Wickets", min_value=0, max_value=9, value=0)

    if st.button("Predict Live Chase Probability", type="primary", use_container_width=True):
        balls_bowled = ov_comp * 6 + bl_in_ov
        runs_left = max(target - score, 0)
        balls_left = 120 - balls_bowled
        wickets_left = 10 - wickets
        crr = (score * 6) / balls_bowled if balls_bowled > 0 else 0.0
        rrr = (runs_left * 6) / balls_left

        input_df = pd.DataFrame({
            "batting_team": [batting_team], "venue_name": [venue],
            "runs_left": [runs_left], "balls_left": [balls_left],
            "wickets_left": [wickets_left], "target": [target],
            "crr": [crr], "rrr": [rrr],
            "team_last_5_win_pct": [team_last_5], "h2h_win_pct": [h2h_pct],
            "venue_chase_win_pct": [venue_chase_pct],
            "toss_won_by_chaser": [1 if toss_won else 0],
        })

        win_prob = float(chase_model.predict_proba(input_df)[0][1])
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Runs Needed", f"{runs_left} in {balls_left} balls")
        m2.metric("Current Run Rate", f"{crr:.2f}")
        m3.metric("Required Run Rate", f"{rrr:.2f}")

        st.subheader(f"{batting_team}: {win_prob*100:.1f}%")
        st.progress(win_prob)
        st.subheader(f"{bowling_team}: {(1 - win_prob)*100:.1f}%")
        st.progress(1 - win_prob)