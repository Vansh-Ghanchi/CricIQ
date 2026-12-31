import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import text
from src.analytics import (
    compute_h2h_deep_dive,
    compute_target_difficulty,
    compute_venue_deep_dive,
    get_batter_dismissal_profile,
    get_batter_pace_spin_split,
    get_match_catalog,
    get_match_replay,
    get_matchup,
    get_player_phase_profile,
    get_player_playoff_vs_league,
    get_team_dismissal_mix,
    get_team_extras_summary,
    get_team_historical_rosters,
    get_team_home_away_split,
    get_team_playoff_vs_league,
    get_team_rest_days,
    get_team_toss_history,
    get_venue_era_and_over1_split,
    get_venue_extras_profile,
    get_venue_pace_spin_split,
    load_innings_summary,
    load_player_meta_map,
    load_venue_meta_map,
)
from src.bi_sync import (
    auto_log_prediction,
    ensure_bi_layer,
    save_2027_simulation,
    save_match_replay_wp,
    sync_model_artifacts,
)
from src.config import (
    MODELS_DIR,
    canonical_venue,
    get_engine,
    infer_chasing_winner,
    load_model_metrics,
)
from src.dls import (
    build_empirical_t20_resource_table,
    compute_dls_par_score,
    compute_rain_revised_target,
)
from src.explainability import explain_linear_prediction, get_global_coefficients
from src.live_score_api import fetch_current_ipl_matches, get_api_key
from src.player_ratings import get_current_player_ratings_and_xis, summarize_xi
from src.prediction_log import (
    compute_log_summary,
    load_prediction_log,
    resolve_prediction,
)
from src.scouting import (
    build_opposition_dossier_markdown,
    compute_match_wpa,
    compute_season_wpa,
    compute_xruns_and_scouting,
    get_batter_phase_bowling_type_matrix,
)
from src.season_2027 import (
    get_2027_squad_depth_matrix,
    get_2027_team_strength_table,
    load_2027_data,
    pick_best_available_xi,
    simulate_ipl_2027_season,
)
from src.weather_api import get_live_weather

st.set_page_config(
    page_title="CricIQ v2 — Full-Lifecycle IPL Platform",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    [data-testid="stMetric"] {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 14px;
    }
    [data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 700; color: #F8FAFC; }
    [data-testid="stMetricLabel"] { color: #94A3B8; font-weight: 500; }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        padding-top: 0.5rem;
        padding-bottom: 0.5rem;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        border-bottom-color: #10B981 !important;
        color: #10B981 !important;
    }
    .criciq-hero {
        background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-left: 4px solid #10B981;
        border-radius: 10px;
        padding: 14px 20px;
        margin-bottom: 12px;
    }
    .criciq-hero h1 { margin: 0; font-size: 1.75rem; color: #F8FAFC; letter-spacing: -0.02em; }
    .criciq-hero p { margin: 4px 0 0 0; font-size: 0.88rem; color: #94A3B8; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_db_engine():
    return get_engine()


@st.cache_resource
def init_bi_layer():
    eng = get_db_engine()
    try:
        ensure_bi_layer(eng)
        sync_model_artifacts(eng)
        return True
    except Exception:
        return False


@st.cache_resource
def load_models():
    chase_model = joblib.load(MODELS_DIR / "win_predictor_v2.pkl")
    prematch_model = joblib.load(MODELS_DIR / "prematch_predictor.pkl")
    innings1_model = joblib.load(MODELS_DIR / "innings1_predictor.pkl")
    return chase_model, prematch_model, innings1_model


@st.cache_data(ttl=600)
def fetch_weather(venue_name: str):
    return get_live_weather(venue_name)


@st.cache_data
def load_db_data():
    engine = get_db_engine()

    teams = pd.read_sql(text("SELECT team_name FROM dim_team ORDER BY team_name"), engine)["team_name"].tolist()
    all_players = pd.read_sql(text("SELECT player_name FROM dim_player ORDER BY player_name"), engine)["player_name"].tolist()

    # Load ALL matches including Ties, No Results, Stage, and D/L Method
    all_matches = pd.read_sql(text("""
        SELECT m.match_id, m.match_date, m.season, m.stage, m.method, v.venue_name,
               t1.team_name AS team1, t2.team_name AS team2,
               tw.team_name AS toss_winner, m.toss_decision,
               w.team_name AS winner, m.result_type, m.result_margin
        FROM fact_match m
        JOIN dim_venue v ON m.venue_id = v.venue_id
        JOIN dim_team t1 ON m.team1_id = t1.team_id
        JOIN dim_team t2 ON m.team2_id = t2.team_id
        LEFT JOIN dim_team tw ON m.toss_winner_id = tw.team_id
        LEFT JOIN dim_team w ON m.winner_id = w.team_id
        ORDER BY m.match_date ASC, m.match_id ASC
    """), engine)
    all_matches["raw_venue_name"] = all_matches["venue_name"]
    all_matches["venue_name"] = all_matches["venue_name"].apply(canonical_venue)
    venues = sorted(all_matches["venue_name"].dropna().unique().tolist())

    decided_matches = all_matches[all_matches["winner"].notna()].copy()

    # Reusable innings summary with phase totals for Venue / H2H / Innings Break analytics
    inn_summary = load_innings_summary(engine)
    match_catalog = get_match_catalog(engine)

    # Venue scoring & runs/wkt averages
    raw_inn = inn_summary[["match_id", "venue_name", "innings", "runs", "wickets"]]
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

    # Team 1st & 2nd Innings Avg Scores & Batting Runs per Wicket Lost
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

    # Exact legal balls faced & Strike Rate (excludes wides per official T20/IPL rules)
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

    # Active bowlers list (sorted by balls bowled for quick matchup selection)
    bowlers = pd.read_sql(text("""
        SELECT p.player_name, COUNT(*) AS balls
        FROM fact_delivery d
        JOIN dim_player p ON d.bowler_id = p.player_id
        WHERE d.innings IN (1, 2)
        GROUP BY p.player_name
        HAVING COUNT(*) >= 120
        ORDER BY balls DESC
    """), engine)["player_name"].tolist()

    # Global Recent T20 Form (served instantly from mv_global_t20_180d)
    global_form = pd.read_sql(text("""
        SELECT player_name, matches, runs, balls, sr, wickets, last_played
        FROM mv_global_t20_180d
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
    return (
        teams, venues, all_players, bowlers, all_matches, matches_desc,
        inn_summary, match_catalog, venue_stats, team_stats, players, global_form, team_elo,
    )


@st.cache_data
def load_calibration_data() -> dict:
    path = MODELS_DIR / "calibration_data.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data
def load_player_ratings():
    return get_current_player_ratings_and_xis(get_db_engine())


@st.cache_data
def load_ipl_2027():
    return load_2027_data(get_db_engine())


@st.cache_data
def load_venue_meta():
    return load_venue_meta_map(get_db_engine())


@st.cache_data
def load_player_meta():
    return load_player_meta_map(get_db_engine())


@st.cache_data
def load_dls_resources():
    return build_empirical_t20_resource_table(get_db_engine(), min_year=2018)


@st.cache_data
def load_scouting_lab(min_year: int, min_balls: int):
    return compute_xruns_and_scouting(get_db_engine(), min_year=min_year, min_balls=min_balls)


@st.cache_data
def load_season_wpa_cached(season_year: int):
    return compute_season_wpa(get_db_engine(), all_matches_df, season_year, chase_model)


@st.cache_data
def load_team_rosters():
    return get_team_historical_rosters(get_db_engine())


def venue_chase_breakdown(all_matches: pd.DataFrame, venue_name: str):
    v_all = all_matches[all_matches["venue_name"] == venue_name]
    v_total = len(v_all)
    v_ties = int((v_all["result_type"] == "tie").sum())
    v_no_result = int((v_all["result_type"] == "no result").sum())
    v_reg = v_all[v_all["result_type"].isin(["runs", "wickets"]) & v_all["winner"].notna()]
    if len(v_reg) == 0:
        return v_total, 0, 0, v_ties, v_no_result, 0, 0.5
    chase_won = int(v_reg.apply(
        lambda r: infer_chasing_winner(r["toss_winner"], r["toss_decision"], r["winner"]),
        axis=1,
    ).sum())
    bat_first_won = len(v_reg) - chase_won
    chase_pct = chase_won / len(v_reg)
    return v_total, bat_first_won, chase_won, v_ties, v_no_result, len(v_reg), chase_pct


def render_weather_strip(weather: dict | None):
    if not weather:
        st.caption("Live weather currently unavailable for this stadium (using historical venue metrics).")
        return
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Temp", f"{weather['temp']}°C" if weather.get("temp") is not None else "N/A")
    w2.metric("Humidity", f"{weather['humidity']}%" if weather.get("humidity") is not None else "N/A")
    w3.metric("Rain Prob", f"{weather['rain_prob']}%" if weather.get("rain_prob") is not None else "N/A")
    dew_gap = weather.get("temp_dew_gap")
    w4.metric("Dew Risk", f"{weather.get('dew_risk', 'N/A')} (gap {dew_gap}°C)" if dew_gap is not None else weather.get("dew_risk", "N/A"))

    w5, w6, w7, w8 = st.columns(4)
    w5.metric("Wind", f"{weather['wind_speed']} km/h {weather.get('wind_dir', 'N/A')}" if weather.get("wind_speed") is not None else "N/A")
    w6.metric("Cloud Cover", f"{weather['cloud_cover']}%" if weather.get("cloud_cover") is not None else "N/A")
    w7.metric("Pressure", f"{weather['pressure']:.0f} hPa" if weather.get("pressure") is not None else "N/A")
    w8.metric("UV Index", f"{weather['uv_index']}" if weather.get("uv_index") is not None else "N/A")


engine = get_db_engine()
init_bi_layer()
chase_model, prematch_model, innings1_model = load_models()
metrics = load_model_metrics()
(
    teams, venues, all_players, bowlers, all_matches_df, matches_df,
    inn_summary_df, match_catalog_df, venue_stats_df, team_stats_df,
    players_df, global_df, team_elo,
) = load_db_data()
bat_ratings, bowl_ratings, team_last_xi, era_rpo = load_player_ratings()
squads_2027_df, staff_2027_df = load_ipl_2027()
venue_meta_map = load_venue_meta()
player_meta_map = load_player_meta()
hist_rosters = load_team_rosters()
active_2027_teams = staff_2027_df["team_name"].tolist() if len(staff_2027_df) > 0 else []


def _get_team_scoped_players(tname: str, role_kind: str = "all", use_2027: bool = True) -> tuple[list[str], dict[str, str]]:
    """Return strictly team-scoped (display_names, display_to_db_map) for batters, bowlers, or full roster."""
    if use_2027 and tname in active_2027_teams:
        sq = squads_2027_df[(squads_2027_df["team_name"] == tname) & (squads_2027_df["is_available"])].copy()
        if role_kind == "batter":
            role_rank = {"Batter": 0, "WK-Batter": 0, "All-Rounder": 1, "Bowler": 2}
            sq["_rank"] = sq["role"].map(lambda r: role_rank.get(str(r), 2))
            sq["_score"] = sq["db_player_name"].map(lambda k: bat_ratings.get(k, -2.0) if pd.notna(k) else -2.5)
            sq = sq.sort_values(["_rank", "_score", "player_name"], ascending=[True, False, True])
        elif role_kind == "bowler":
            bowl_sq = sq[sq["role"].isin(["Bowler", "All-Rounder"])].copy()
            if len(bowl_sq) > 0:
                sq = bowl_sq
            role_rank = {"Bowler": 0, "All-Rounder": 1, "Batter": 2, "WK-Batter": 2}
            sq["_rank"] = sq["role"].map(lambda r: role_rank.get(str(r), 2))
            sq["_score"] = sq["db_player_name"].map(lambda k: bowl_ratings.get(k, -2.0) if pd.notna(k) else -2.5)
            sq = sq.sort_values(["_rank", "_score", "player_name"], ascending=[True, False, True])
        names = sq["player_name"].tolist()
        name_to_db = {
            r["player_name"]: (r["db_player_name"] if pd.notna(r["db_player_name"]) else r["player_name"])
            for _, r in sq.iterrows()
        }
        return names, name_to_db

    # Historical / retired teams: strictly players who played for tname in fact_delivery
    if role_kind == "batter":
        base = hist_rosters["batters_by_team"].get(tname, [])
    elif role_kind == "bowler":
        base = hist_rosters["bowlers_by_team"].get(tname, [])
    else:
        base = hist_rosters["players_by_team"].get(tname, [])
    # Pin most recent XI players present in base to the top
    last_xi = [p for p in team_last_xi.get(tname, []) if p in base]
    ordered = last_xi + [p for p in base if p not in last_xi]
    return ordered, {p: p for p in ordered}

pm_meta = metrics.get("prematch", {})
i1_meta = metrics.get("innings1", {})
ch_meta = metrics.get("chase_v2", {})
i1_mae = float(i1_meta.get("cv_time_mae", i1_meta.get("mae", 16.0)))
i1_band = max(1, int(round(i1_mae)))
pm_algo = pm_meta.get("algorithm", "Model")
pm_auc_lbl = f"{pm_meta['cv_time_roc_auc']:.4f}" if "cv_time_roc_auc" in pm_meta else (f"{pm_meta['roc_auc']:.4f}" if "roc_auc" in pm_meta else "N/A")
pm_ll_lbl = f"{pm_meta['cv_time_logloss']:.4f}" if "cv_time_logloss" in pm_meta else "N/A"
i1_mae_lbl = f"{i1_mae:.2f} CV MAE" if "cv_time_mae" in i1_meta else (f"{i1_mae:.2f} MAE" if "mae" in i1_meta else "Par Score")
ch_auc_lbl = f"{ch_meta['cv_time_roc_auc']:.4f} CV AUC" if "cv_time_roc_auc" in ch_meta else (f"{ch_meta['roc_auc']:.4f} AUC" if "roc_auc" in ch_meta else "Live Chase")

st.markdown("""
<div class="criciq-hero">
  <h1>🏏 CricIQ v2: Complete IPL Match Intelligence Platform</h1>
  <p>1,243 Matches (2008–2026) &bull; 295,732 Deliveries &bull; Official ICC/BCCI Rules &bull; PostgreSQL 19 &bull; Live Power BI DirectQuery (13 Views) &bull; IPL 2027 Auction Hub</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "1️⃣ Pre-Match & Toss",
    "2️⃣ 1st Innings",
    "3️⃣ Innings Break",
    "4️⃣ Live Chase",
    "5️⃣ Match Replay",
    "6️⃣ Audit & Explain",
    "7️⃣ IPL 2027 Hub",
    "8️⃣ Scouting Lab",
])

# ==========================================================
# TAB 1: PRE-MATCH, TOSS DECISION, WEATHER & DEEP-DIVE STATS
# ==========================================================
with tab1:
    c_t1, c_t2, c_v = st.columns([1, 1, 1.3])
    with c_t1:
        pm_t1_def = teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0
        team1 = st.selectbox("Team 1", teams, index=pm_t1_def, key="pm_t1")
    with c_t2:
        t2_opts = [t for t in teams if t != team1]
        pm_t2_def = t2_opts.index("Mumbai Indians") if "Mumbai Indians" in t2_opts else 0
        team2 = st.selectbox("Team 2", t2_opts, index=pm_t2_def, key="pm_t2")
    with c_v:
        pm_v_def = venues.index("Wankhede Stadium") if "Wankhede Stadium" in venues else 0
        pm_venue = st.selectbox("Match Venue / Stadium", venues, index=pm_v_def, key="pm_venue")

    # Expanded Live Weather & Dew Risk
    weather = fetch_weather(pm_venue)
    render_weather_strip(weather)

    # Exact Venue Match Result Breakdown (merged across historical renames)
    v_total, bat_first_won, chase_won, v_ties, v_no_result, n_decided, pm_v_chase = venue_chase_breakdown(all_matches_df, pm_venue)

    st.markdown(f"#### 🏟️ {pm_venue} — Match Result Breakdown (2008–2026)")
    r_v1, r_v2, r_v3, r_v4, r_v5, r_v6 = st.columns(6)
    r_v1.metric("Total Matches", f"{v_total}")
    r_v2.metric("Batting 1st Won", f"{bat_first_won}")
    r_v3.metric("Chasing Won", f"{chase_won}")
    r_v4.metric("Ties (SO)", f"{v_ties}")
    r_v5.metric("No Result", f"{v_no_result}")
    r_v6.metric("Chase Win %", f"{pm_v_chase*100:.1f}%")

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

    # Verified Stadium & Pitch Profile Card
    vmeta = venue_meta_map.get(pm_venue)
    if vmeta:
        with st.expander(f"📐 Stadium & Pitch Profile — {pm_venue} ({vmeta.get('city', '')})", expanded=True):
            vp1, vp2, vp3, vp4, vp5 = st.columns(5)
            vp1.metric("Home Team", vmeta.get("home_team") or "Neutral")
            vp2.metric("Straight Boundary", vmeta.get("straight_m") or "—")
            vp3.metric("Square Boundary", vmeta.get("square_m") or "—")
            vp4.metric("Altitude", f"{vmeta['altitude_m']} m" if pd.notna(vmeta.get("altitude_m")) else "—")
            vp5.metric("Soil", vmeta.get("soil_type") or "—")
            st.caption(f"**Pitch Nature:** {vmeta.get('pitch_nature', '')} — {vmeta.get('notes', '')}")

    # Venue Deep-Dive (Records, Target-Range Chase Table, Phase Profile)
    v_deep = compute_venue_deep_dive(inn_summary_df, pm_venue)
    hc = v_deep["highest_chase"]
    ld = v_deep["lowest_defended"]
    rec_c1, rec_c2 = st.columns(2)
    with rec_c1:
        if hc:
            st.caption(f"📈 **Highest Successful Chase:** {hc['target']} ({hc['team']} vs {hc['opp']}, {hc['season']} — {hc['score']}/{hc['wkts']})")
    with rec_c2:
        if ld:
            st.caption(f"🛡️ **Lowest Defended Total (Full Inn):** {ld['total']} ({ld['team']} vs {ld['opp']}, {ld['season']})")

    vd1, vd2 = st.columns(2)
    with vd1:
        st.markdown("**Chase Success by Target Range (Non-D/L Full Inn)**")
        st.dataframe(v_deep["target_table"], width="stretch", hide_index=True)
    with vd2:
        st.markdown("**Avg 1st Innings Phase Scoring**")
        if len(v_deep["phase_df"]) > 0:
            st.dataframe(v_deep["phase_df"], width="stretch", hide_index=True)

    ps_venue = get_venue_pace_spin_split(engine, pm_venue)
    era_o1 = get_venue_era_and_over1_split(engine, pm_venue)
    if len(ps_venue) > 0:
        st.markdown("**Pace vs. Spin Wicket Distribution (2008–2026, Verified Bowlers — 70.7% Coverage)**")
        st.dataframe(ps_venue, width="stretch", hide_index=True)

    if len(era_o1["era_df"]) > 0 or era_o1["over1"]:
        ev1, ev2 = st.columns([1.4, 1])
        with ev1:
            if len(era_o1["era_df"]) > 0:
                st.markdown("**Era Shift: Pre-Impact Sub (2008–22) vs. Impact-Sub Era (2023–26)**")
                st.dataframe(era_o1["era_df"], width="stretch", hide_index=True)
        with ev2:
            if era_o1["over1"]:
                o1 = era_o1["over1"]
                st.markdown("**1st-Over Profile (Opening Over)**")
                om1, om2 = st.columns(2)
                om1.metric("Avg Runs (Ov 1)", f"{o1['avg_runs']:.2f}")
                om2.metric("Avg Wkts (Ov 1)", f"{o1['avg_wkts']:.2f}")
                om3, om4 = st.columns(2)
                om3.metric("Boundary %", f"{o1['boundary_pct']:.1f}%")
                om4.metric("Dot %", f"{o1['dot_pct']:.1f}%")
                st.caption(f"Across {o1['inn_count']} innings at {pm_venue}")

    # Condition-Based Toss Decision Engine (Bat vs Bowl First)
    dew_high = weather is not None and weather.get("dew_risk") == "High"
    if pm_v_chase >= 0.54 or dew_high:
        rec_call = "BOWL FIRST (Chase)"
        rec_reason = f"Chasing teams win {pm_v_chase*100:.1f}% of regulation decided matches" + (
            " and **High Dew Risk** is active live." if dew_high else " at this venue."
        )
        st.success(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")
    elif pm_v_chase <= 0.46:
        rec_call = "BAT FIRST (Defend)"
        rec_reason = f"Teams defending win {(1 - pm_v_chase)*100:.1f}% of regulation decided matches here with Avg 1st Innings {avg1:.1f}."
        st.info(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")
    else:
        rec_call = "BALANCED (Slight Edge to Bowling First)"
        rec_reason = f"Venue is nearly even ({pm_v_chase*100:.1f}% chase wins across {n_decided} regulation decided matches)."
        st.warning(f"🧭 **Toss Strategy Recommendation:** **{rec_call}** — {rec_reason}")

    # H2H Deep-Dive + Team Comparison Matrix
    h2h_dd = compute_h2h_deep_dive(inn_summary_df, team1, team2, pm_venue)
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
    h2h_t1 = (h2h_dd["t1_wins"] / (h2h_dd["t1_wins"] + h2h_dd["t2_wins"])) if (h2h_dd["t1_wins"] + h2h_dd["t2_wins"]) > 0 else 0.5

    st.markdown(f"#### ⚔️ Head-to-Head & Team Comparison (All-Time 2008–2026)")
    hm1, hm2, hm3, hm4 = st.columns(4)
    hm1.metric("Overall H2H", f"{h2h_dd['t1_wins']}–{h2h_dd['t2_wins']}", delta=f"{h2h_dd['total']} total")
    hm2.metric(f"Last {h2h_dd['l5_n']} H2H", f"{h2h_dd['t1_l5']}–{h2h_dd['t2_l5']}")
    hm3.metric("At This Venue", f"{h2h_dd['venue_t1']}–{h2h_dd['venue_t2']}", delta=f"{h2h_dd['venue_n']} decided")
    hm4.metric("Playoff Meetings", f"{h2h_dd['playoffs']}")
    if h2h_dd["high_total"] and h2h_dd["low_total"]:
        st.caption(f"Highest H2H total: **{h2h_dd['high_total']}** | Lowest full-innings H2H total: **{h2h_dd['low_total']}**")

    comp_df = pd.DataFrame({
        "Metric": [
            "Elo Rating", "Last 5 Win %", "Last 10 Win %",
            "Avg 1st Inn Score", "Avg 2nd Inn Score",
            "1st Inn Batting R/Wkt", "2nd Inn Batting R/Wkt",
        ],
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
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Toss Tendency, Home/Away, Playoffs, Extras Discipline & Rest Days (DB-backed)
    th1 = get_team_toss_history(all_matches_df, team1, pm_venue)
    th2 = get_team_toss_history(all_matches_df, team2, pm_venue)
    ha1 = get_team_home_away_split(inn_summary_df, venue_meta_map, team1)
    ha2 = get_team_home_away_split(inn_summary_df, venue_meta_map, team2)
    po1 = get_team_playoff_vs_league(inn_summary_df, team1)
    po2 = get_team_playoff_vs_league(inn_summary_df, team2)
    ex1_s = get_team_extras_summary(engine, team1)
    ex2_s = get_team_extras_summary(engine, team2)
    dm1 = get_team_dismissal_mix(engine, team1)
    dm2 = get_team_dismissal_mix(engine, team2)
    rd1 = get_team_rest_days(all_matches_df, team1)
    rd2 = get_team_rest_days(all_matches_df, team2)
    with st.expander("📋 Home/Away, Playoffs, Toss Tendencies, Extras, Fielding & Rest Gap"):
        t_df = pd.DataFrame([
            {
                "Team": team1,
                "Home Win %": f"{ha1['home_pct']}% ({ha1['home_n']})" if ha1["home_pct"] is not None else "—",
                "Away Win %": f"{ha1['away_pct']}% ({ha1['away_n']})" if ha1["away_pct"] is not None else "—",
                "Playoffs Win %": f"{po1['playoff_pct']}% ({po1['playoff_n']})" if po1["playoff_pct"] is not None else "—",
                "Toss Bowl %": f"{th1['field_pct']}%",
                "Venue Bowl %": f"{th1['venue_field_pct']}%" if th1["venue_field_pct"] is not None else "—",
                "Avg Extras/Inn": ex1_s["avg_extras"],
                "Run Outs / 10 Inn": dm1["run_outs_per_10"],
                "Stumpings": dm1["stumped"],
                "Last Match": rd1["last_date"] or "—",
            },
            {
                "Team": team2,
                "Home Win %": f"{ha2['home_pct']}% ({ha2['home_n']})" if ha2["home_pct"] is not None else "—",
                "Away Win %": f"{ha2['away_pct']}% ({ha2['away_n']})" if ha2["away_pct"] is not None else "—",
                "Playoffs Win %": f"{po2['playoff_pct']}% ({po2['playoff_n']})" if po2["playoff_pct"] is not None else "—",
                "Toss Bowl %": f"{th2['field_pct']}%",
                "Venue Bowl %": f"{th2['venue_field_pct']}%" if th2["venue_field_pct"] is not None else "—",
                "Avg Extras/Inn": ex2_s["avg_extras"],
                "Run Outs / 10 Inn": dm2["run_outs_per_10"],
                "Stumpings": dm2["stumped"],
                "Last Match": rd2["last_date"] or "—",
            },
        ])
        st.dataframe(t_df, width="stretch", hide_index=True)

    st.divider()
    use_2027 = st.checkbox(
        "Use Verified IPL 2027 Auction Squads (Dec 2026) & Best Available XI",
        value=True,
        key="use_2027_sq",
    )
    st.markdown(f"#### 👥 Playing XI Strength (Era-Adjusted vs {era_rpo} RPO)")
    xi_c1, xi_c2 = st.columns(2)

    def _xi_controls(col, tname: str, key_tag: str):
        with col:
            if use_2027 and tname in active_2027_teams:
                st_row = staff_2027_df[staff_2027_df["team_name"] == tname].iloc[0]
                st.caption(f"👑 **{st_row['captain']} (C)** | Coach: **{st_row['head_coach']}** | Mentor: **{st_row['mentor']}**")
                sq = squads_2027_df[(squads_2027_df["team_name"] == tname) & (squads_2027_df["is_available"])]
                opts = sq["player_name"].tolist()
                best_xi = pick_best_available_xi(squads_2027_df, tname, bat_ratings, bowl_ratings)
                def_names = [p["player_name"] for p in best_xi if p["player_name"] in opts]
                sel = st.multiselect(f"{tname} Playing XI (2027 Squad)", opts, default=def_names, key=f"{key_tag}_27_{tname}")
                name_to_db = sq.set_index("player_name")["db_player_name"].to_dict()
                db_keys = [name_to_db.get(p) or p for p in sel]
                return db_keys
            hist_opts, _ = _get_team_scoped_players(tname, role_kind="all", use_2027=False)
            def_xi = [p for p in team_last_xi.get(tname, []) if p in hist_opts]
            return st.multiselect(f"{tname} Playing XI (Team Roster)", hist_opts, default=def_xi, key=f"{key_tag}_hist_{tname}")

    sel_xi1 = _xi_controls(xi_c1, team1, "xi1")
    sel_xi2 = _xi_controls(xi_c2, team2, "xi2")
    if len(sel_xi1) != 11:
        st.warning(f"⚠️ {team1} Playing XI currently has **{len(sel_xi1)}** players (standard T20 XI is 11).")
    if len(sel_xi2) != 11:
        st.warning(f"⚠️ {team2} Playing XI currently has **{len(sel_xi2)}** players (standard T20 XI is 11).")

    xi1_sum = summarize_xi(sel_xi1, bat_ratings, bowl_ratings)
    xi2_sum = summarize_xi(sel_xi2, bat_ratings, bowl_ratings)
    xm1, xm2, xm3, xm4 = st.columns(4)
    xm1.metric(f"{team1} Bat (Top 7)", f"{xi1_sum['xi_bat']:+.2f}")
    xm2.metric(f"{team1} Bowl (Top 5)", f"{xi1_sum['xi_bowl']:+.2f}")
    xm3.metric(f"{team2} Bat (Top 7)", f"{xi2_sum['xi_bat']:+.2f}")
    xm4.metric(f"{team2} Bowl (Top 5)", f"{xi2_sum['xi_bowl']:+.2f}")

    tc1, tc2 = st.columns(2)
    with tc1:
        toss_winner = st.radio("Toss Winner", [team1, team2], horizontal=True)
    with tc2:
        toss_decision = st.radio("Toss Decision", ["field", "bat"], horizontal=True)

    if st.button("Predict Pre-Match Winner", type="primary", width="stretch"):
        t1_chases_val = 1 if (
            (toss_winner == team1 and toss_decision == "field")
            or (toss_winner == team2 and toss_decision == "bat")
        ) else 0
        t1_v_chase_edge = (pm_v_chase - 0.5) * (1.0 if t1_chases_val == 1 else -1.0)
        pm_df = pd.DataFrame({
            "elo_diff": [r1 - r2],
            "form_diff_5": [t1_l5 - t2_l5],
            "form_diff_10": [t1_l10 - t2_l10],
            "h2h_diff": [h2h_t1 - 0.5],
            "xi_bat_diff": [xi1_sum["xi_bat"] - xi2_sum["xi_bat"]],
            "xi_bowl_diff": [xi1_sum["xi_bowl"] - xi2_sum["xi_bowl"]],
            "t1_venue_chase_edge": [t1_v_chase_edge],
            "toss_won_by_t1": [1.0 if toss_winner == team1 else -1.0],
            "t1_chases": [float(t1_chases_val)],
        })
        pm_prob = float(prematch_model.predict_proba(pm_df)[0][1])
        pm_drivers = explain_linear_prediction(prematch_model, pm_df, top_n=8)
        pm_xi_diff = float(xi1_sum["xi_net"] - xi2_sum["xi_net"])
        pm_dew = weather.get("dew_risk") if weather else None
        pm_note = f"Toss: {toss_winner} ({toss_decision}) | XI Net Diff: {pm_xi_diff:+.2f}"
        pm_id = None
        try:
            pm_id = auto_log_prediction(
                engine, stage="prematch", team1=team1, team2=team2,
                venue_name=pm_venue, model_name=pm_algo,
                predicted_prob=pm_prob, context_note=pm_note,
                xi_net_diff=pm_xi_diff, dew_risk=pm_dew, drivers_df=pm_drivers,
            )
        except Exception:
            st.warning("Forecast computed, but database logging was temporarily unavailable.")
        st.session_state["last_pm"] = {
            "id": pm_id, "team1": team1, "team2": team2, "venue": pm_venue,
            "prob": pm_prob, "drivers": pm_drivers, "note": pm_note,
        }

    if "last_pm" in st.session_state:
        lp = st.session_state["last_pm"]
        st.subheader(f"{lp['team1']}: {lp['prob']*100:.1f}%")
        st.progress(lp["prob"])
        st.subheader(f"{lp['team2']}: {(1 - lp['prob'])*100:.1f}%")
        st.progress(1 - lp["prob"])
        if lp["id"] is not None:
            st.success(f"✅ Auto-saved to PostgreSQL & Power BI (`vw_bi_prediction_audit` #{lp['id']})")
        st.caption(
            f"Model: {pm_algo} (Elo + Form + H2H + Canonical Venue + Playing XI Ratings) • "
            f"4-Yr Time-Split CV AUC: {pm_auc_lbl} | LogLoss: {pm_ll_lbl}"
        )
        if len(lp["drivers"]) > 0:
            with st.expander("🧠 Why this prediction? (Exact Log-Odds Drivers)"):
                st.dataframe(lp["drivers"], width="stretch", hide_index=True)

# ==========================================================
# TAB 2: 1ST INNINGS PAR SCORE & PLAYER PHASE EXPLORER
# ==========================================================
with tab2:
    st.subheader(f"1st Innings Projected Final Score ({i1_mae_lbl})")
    ic_t, ic_v = st.columns(2)
    with ic_t:
        i1_t_def = teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0
        i1_team = st.selectbox("Batting Team (1st Innings)", teams, index=i1_t_def, key="i1_bat")
    with ic_v:
        i1_v_def = venues.index("Wankhede Stadium") if "Wankhede Stadium" in venues else 0
        i1_venue = st.selectbox("Venue / Stadium", venues, index=i1_v_def, key="i1_venue")

    vs1_row = venue_stats_df[venue_stats_df["venue_name"] == i1_venue]
    v_par = float(vs1_row["avg_inn1_score"].iloc[0]) if len(vs1_row) > 0 and pd.notna(vs1_row["avg_inn1_score"].iloc[0]) else 165.0

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        i1_score = st.number_input("Current Score", min_value=0, max_value=300, value=95, key="i1_score")
    with ic2:
        i1_ov = st.number_input("Completed Overs (0–19)", min_value=0, max_value=19, value=10, step=1, key="i1_ov")
    with ic3:
        i1_ball = st.number_input("Balls in Over (0–5)", min_value=0, max_value=5, value=0, step=1, key="i1_ball")
    with ic4:
        i1_wickets = st.number_input("Wickets Fallen", min_value=0, max_value=9, value=2, key="i1_wkts")

    im1, im2, im3 = st.columns(3)
    with im1:
        i1_l12_runs = st.number_input("Runs (Last 2 Ov)", min_value=0, max_value=72, value=min(int(i1_score), 18), key="i1_l12r")
    with im2:
        i1_l12_wkts = st.number_input("Wickets (Last 2 Ov)", min_value=0, max_value=int(i1_wickets), value=0, key="i1_l12w")
    with im3:
        i1_part = st.number_input("Current Partnership Runs", min_value=0, max_value=int(i1_score), value=min(int(i1_score), 32), key="i1_part")

    if st.button("Project Final Score", type="primary", width="stretch"):
        b_bowled = i1_ov * 6 + i1_ball
        b_left = 120 - b_bowled
        w_left = 10 - i1_wickets
        curr_rr = (i1_score * 6) / b_bowled if b_bowled > 0 else 0.0
        i1_phase = 0 if i1_ov <= 5 else (1 if i1_ov <= 14 else 2)

        i1_df = pd.DataFrame({
            "batting_team": [i1_team],
            "venue_name": [i1_venue],
            "current_score": [i1_score],
            "balls_left": [b_left],
            "wickets_left": [w_left],
            "crr": [curr_rr],
            "phase": [i1_phase],
            "last_12_runs": [i1_l12_runs],
            "last_12_wkts": [i1_l12_wkts],
            "partnership_runs": [i1_part],
        })

        raw_proj = float(innings1_model.predict(i1_df)[0])
        if b_bowled < 18:
            alpha = b_bowled / 18.0
            proj = (1.0 - alpha) * v_par + alpha * raw_proj
        else:
            proj = raw_proj
        proj_score = max(int(round(proj)), i1_score)
        diff_par = proj_score - v_par

        i1_note = f"{i1_score}/{i1_wickets} @ {i1_ov}.{i1_ball} ov | L2O: {i1_l12_runs}/{i1_l12_wkts}"
        i1_id = None
        try:
            i1_id = auto_log_prediction(
                engine, stage="innings1", team1=i1_team, team2="",
                venue_name=i1_venue, model_name=i1_meta.get("algorithm", "HistGradientBoostingRegressor"),
                predicted_score=proj_score, context_note=i1_note,
                current_score=int(i1_score), wickets_fallen=int(i1_wickets),
                overs_bowled=float(f"{i1_ov}.{i1_ball}"), crr=float(curr_rr),
            )
        except Exception:
            st.warning("Par score computed, but database logging was temporarily unavailable.")
        st.session_state["last_i1"] = {
            "id": i1_id, "team": i1_team, "venue": i1_venue, "score": proj_score,
            "v_par": v_par, "curr_rr": curr_rr, "b_bowled": b_bowled,
            "note": i1_note,
        }

    if "last_i1" in st.session_state:
        li = st.session_state["last_i1"]
        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Projected Final Score", f"{li['score']}")
        r2.metric(f"Expected Range (±{i1_band})", f"{max(0, li['score'] - i1_band)} – {li['score'] + i1_band}")
        r3.metric("Venue Avg 1st Inn", f"{li['v_par']:.1f}", delta=f"{li['score'] - li['v_par']:+.1f} vs Par")
        r4.metric("Current Run Rate", f"{li['curr_rr']:.2f}")
        if li["id"] is not None:
            st.success(f"✅ Auto-saved to PostgreSQL & Power BI (`vw_bi_prediction_audit` #{li['id']})")
        if li["b_bowled"] < 18:
            st.caption(
                f"Under 3 overs bowled: projection blends {(1 - li['b_bowled']/18.0)*100:.0f}% venue par "
                f"with {li['b_bowled']/18.0*100:.0f}% ML model output."
            )

    vext = get_venue_extras_profile(engine, i1_venue)
    if vext["matches"] > 0:
        st.caption(
            f"📏 **Avg Match Extras at {i1_venue}** ({vext['matches']} matches): "
            f"**{vext['avg_total']}** total/match | Wides: **{vext['avg_wides']}** | "
            f"No-Balls: **{vext['avg_noballs']}** | Byes: **{vext['avg_byes']}** | Leg-Byes: **{vext['avg_legbyes']}**"
        )

    st.divider()
    st.markdown("#### 📊 Player Phase & Clutch Profile (All-Time IPL 2008–2026)")
    i1_filter_team = st.checkbox(f"Filter to {i1_team} players only", value=True, key="i1_filter_team")
    if i1_filter_team:
        i1_p_opts, i1_p_map = _get_team_scoped_players(i1_team, role_kind="all", use_2027=True)
        prof_disp = st.selectbox(f"Select {i1_team} Player", i1_p_opts, index=0, key=f"phase_player_{i1_team}")
        prof_player = i1_p_map.get(prof_disp, prof_disp)
    else:
        default_idx = all_players.index("V Kohli") if "V Kohli" in all_players else 0
        prof_player = st.selectbox("Select Player (All IPL)", all_players, index=default_idx, key="phase_player_all")
    bat_ph, bowl_ph = get_player_phase_profile(engine, prof_player)
    pp_c1, pp_c2 = st.columns(2)
    with pp_c1:
        st.markdown("**Batting by Phase**")
        if len(bat_ph) > 0:
            st.dataframe(bat_ph, width="stretch", hide_index=True)
        else:
            st.caption("No IPL batting deliveries recorded.")
    with pp_c2:
        st.markdown("**Bowling by Phase**")
        if len(bowl_ph) > 0:
            st.dataframe(bowl_ph, width="stretch", hide_index=True)
        else:
            st.caption("No IPL bowling deliveries recorded.")

    clutch_df = get_player_playoff_vs_league(engine, prof_player)
    bat_ps_df = get_batter_pace_spin_split(engine, prof_player)
    dism_df = get_batter_dismissal_profile(engine, prof_player)
    cp1, cp2, cp3 = st.columns([1.2, 1.2, 0.8])
    with cp1:
        if len(clutch_df) > 0:
            st.markdown("**Clutch Record: League vs. Playoffs / Knockouts**")
            st.dataframe(clutch_df, width="stretch", hide_index=True)
    with cp2:
        if len(bat_ps_df) > 0:
            st.markdown("**Batting vs. Pace & Spin**")
            st.dataframe(bat_ps_df, width="stretch", hide_index=True)
    with cp3:
        if len(dism_df) > 0:
            st.markdown("**Dismissal Profile**")
            st.dataframe(dism_df, width="stretch", hide_index=True)

# ==========================================================
# TAB 3: INNINGS BREAK (TARGET ANALYSIS & STRATEGY)
# ==========================================================
with tab3:
    st.subheader("Innings Break — Target Analysis & Chase Strategy")
    ib1, ib2, ib3 = st.columns([1, 1, 1.3])
    with ib1:
        ib_d_def = teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0
        ib_def = st.selectbox("Team Batting 1st (Defending)", teams, index=ib_d_def, key="ib_def")
    with ib2:
        ib_ch_opts = [t for t in teams if t != ib_def]
        ib_c_def = ib_ch_opts.index("Mumbai Indians") if "Mumbai Indians" in ib_ch_opts else 0
        ib_ch = st.selectbox("Team Batting 2nd (Chasing)", ib_ch_opts, index=ib_c_def, key="ib_ch")
    with ib3:
        ib_v_def = venues.index("Wankhede Stadium") if "Wankhede Stadium" in venues else 0
        ib_venue = st.selectbox("Venue / Stadium", venues, index=ib_v_def, key="ib_venue")

    ib_s1, ib_s2, ib_s3 = st.columns([1, 1, 1.2])
    with ib_s1:
        ib_inn1_score = st.number_input("1st Innings Final Score", min_value=20, max_value=350, value=185, key="ib_sc")
    with ib_s2:
        ib_toss = st.checkbox("Chasing team won the toss?", value=True, key="ib_toss")
    with ib_s3:
        st.write("")
        ib_target = int(ib_inn1_score) + 1
        st.metric("Target to Chase", f"{ib_target}")

    diff = compute_target_difficulty(inn_summary_df, ib_venue, ib_target)
    ib_rrr = ib_target / 20.0
    delta_par = ib_inn1_score - diff["scope_avg"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Required Run Rate", f"{ib_rrr:.2f}")
    m2.metric("vs. Par Score", f"{delta_par:+.1f}", delta=f"Avg {diff['scope_avg']:.1f}")
    m3.metric("Target Percentile", f"{diff['percentile']:.0f}th", delta=diff["pct_scope"])
    m4.metric("Difficulty Rating", diff["difficulty_label"])

    st.info(
        f"📈 **Historical Chase Record for Targets {ib_target - 10}–{ib_target + 10}** ({diff['band_scope']}): "
        f"**{diff['band_wins']} / {diff['band_n']} chased ({diff['band_pct']:.1f}%)**"
    )

    ib_weather = fetch_weather(ib_venue)
    if ib_weather:
        ib_wind_str = (
            f"Wind **{ib_weather.get('wind_speed')} km/h {ib_weather.get('wind_dir', 'N/A')}**"
            if ib_weather.get("wind_speed") is not None
            else "Wind **N/A**"
        )
        st.caption(
            f"Live conditions at {ib_venue}: **{ib_weather.get('temp', 'N/A')}°C** | "
            f"Humidity **{ib_weather.get('humidity', 'N/A')}%** | "
            f"Dew Risk **{ib_weather.get('dew_risk', 'N/A')}** | {ib_wind_str} | "
            f"Rain **{ib_weather.get('rain_prob', 'N/A')}%**"
        )

    # Opening chase win probability at 0.0 overs (after 1 ball equiv / start state)
    ib_recent = matches_df[(matches_df["team1"] == ib_ch) | (matches_df["team2"] == ib_ch)].head(5)
    ib_l5 = float((ib_recent["winner"] == ib_ch).mean()) if len(ib_recent) > 0 else 0.5
    ib_h2h_df = matches_df[
        ((matches_df["team1"] == ib_ch) & (matches_df["team2"] == ib_def)) |
        ((matches_df["team1"] == ib_def) & (matches_df["team2"] == ib_ch))
    ]
    ib_h2h = float((ib_h2h_df["winner"] == ib_ch).mean()) if len(ib_h2h_df) > 0 else 0.5
    _, _, _, _, _, _, ib_v_chase = venue_chase_breakdown(all_matches_df, ib_venue)

    ib_feat = pd.DataFrame({
        "batting_team": [ib_ch], "venue_name": [ib_venue],
        "runs_left": [ib_target], "balls_left": [120],
        "wickets_left": [10], "target": [ib_target],
        "crr": [0.0], "rrr": [ib_rrr],
        "team_last_5_win_pct": [ib_l5], "h2h_win_pct": [ib_h2h],
        "venue_chase_win_pct": [ib_v_chase],
        "toss_won_by_chaser": [1 if ib_toss else 0],
        "phase": [0], "last_12_runs": [0], "last_12_wkts": [0], "partnership_runs": [0],
    })
    open_wp = float(chase_model.predict_proba(ib_feat)[0][1])

    st.markdown("#### 🔮 Opening 2nd-Innings Win Probability")
    st.caption("*Scored against the 2008–2026 calibrated baseline; modern 2023–26 Impact-Sub chases win more often from trailing positions (see Tab 6 Calibration Curve).*")
    st.subheader(f"{ib_ch} (Chasing): {open_wp*100:.1f}%")
    st.progress(open_wp)
    st.subheader(f"{ib_def} (Defending): {(1 - open_wp)*100:.1f}%")
    st.progress(1 - open_wp)
    if st.button("📝 Save Innings-Break Forecast to PostgreSQL / Power BI", type="primary", width="stretch", key="log_ib_btn"):
        try:
            rid = auto_log_prediction(
                engine, stage="innings_break", team1=ib_ch, team2=ib_def,
                venue_name=ib_venue, model_name=ch_meta.get("algorithm", "LogisticRegression"),
                predicted_prob=open_wp,
                context_note=f"Target {ib_target} | RRR {ib_rrr:.2f} | {diff['difficulty_label']}",
                target_score=int(ib_target), current_score=0, wickets_fallen=0,
                overs_bowled=0.0, crr=0.0, rrr=float(ib_rrr),
                dew_risk=ib_weather.get("dew_risk") if ib_weather else None,
            )
            st.success(f"✅ Saved to PostgreSQL & Power BI (`vw_bi_prediction_audit` #{rid})")
        except Exception:
            st.warning("Could not save to PostgreSQL right now — please retry in a moment.")

    # Phase target blueprint for the chasing team
    pp_goal = int(round(ib_target * 0.28))
    mid_goal = int(round(ib_target * 0.44))
    death_goal = ib_target - pp_goal - mid_goal
    st.markdown("**Illustrative Phase Target Blueprint (28% / 44% / 28%)**")
    st.dataframe(pd.DataFrame([
        {"Phase": "Powerplay (1-6)", "Target Runs": pp_goal, "Req RR": round(pp_goal / 6.0, 2)},
        {"Phase": "Middle (7-15)", "Target Runs": mid_goal, "Req RR": round(mid_goal / 9.0, 2)},
        {"Phase": "Death (16-20)", "Target Runs": death_goal, "Req RR": round(death_goal / 5.0, 2)},
    ]), width="stretch", hide_index=True)

    st.divider()
    dls_res_df, dls_meta = load_dls_resources()
    st.markdown("#### 🌧️ Rain-Curtailed Target Calculator (Empirical IPL T20 Resource Curve)")
    rev_ov = st.slider("Revised 2nd-Innings Overs (if rain interrupts)", min_value=5, max_value=20, value=15, key="ib_rev_ov")
    rev_calc = compute_rain_revised_target(dls_res_df, int(ib_inn1_score), int(rev_ov))
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Remaining Resource %", f"{rev_calc['resource_pct']:.1f}%")
    rc2.metric(f"Revised Target ({rev_ov} ov)", f"{rev_calc['revised_target']}")
    rc3.metric("Revised Req RR", f"{rev_calc['revised_rrr']:.2f}")
    st.caption(
        f"Derived empirically from IPL 1st-innings scoring ({dls_meta['min_year']}–2026, avg full 1st inn "
        f"{dls_meta['avg_inn1_score']}) — *illustrative data-driven curve, not proprietary ICC DLS tables.*"
    )
    with st.expander("View Empirical Resource % Table (Overs Left × Wickets Lost)"):
        st.dataframe(dls_res_df.loc[[20, 18, 16, 15, 14, 12, 10, 8, 6, 5, 4, 2, 1, 0]], width="stretch")

# ==========================================================
# TAB 4: 2ND INNINGS LIVE CHASE PREDICTOR & MATCHUP CARD
# ==========================================================
with tab4:
    st.subheader(f"2nd Innings Live Chase Predictor ({ch_auc_lbl})")
    with st.expander("📡 Live Match Feed (Optional CricAPI)", expanded=False):
        if not get_api_key():
            st.caption("No `CRICAPI_KEY` set in `.env` — manual mode is active. Add a free key from cricapi.com to see live T20/IPL matches here.")
        else:
            live_matches = fetch_current_ipl_matches()
            if live_matches:
                for lm in live_matches[:5]:
                    st.write(f"**{lm['name']}** — {lm['status']} (*{lm['venue']}*)")
            else:
                st.caption("No active T20/IPL matches returned right now.")

    col1, col2, col3_v = st.columns([1, 1, 1.3])
    with col1:
        ch_b_def = teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0
        batting_team = st.selectbox("Batting Team (Chasing)", teams, index=ch_b_def, key="chase_bat")
    with col2:
        ch_bw_opts = [t for t in teams if t != batting_team]
        ch_bw_def = ch_bw_opts.index("Mumbai Indians") if "Mumbai Indians" in ch_bw_opts else 0
        bowling_team = st.selectbox("Bowling Team (Defending)", ch_bw_opts, index=ch_bw_def, key="chase_bowl")
    with col3_v:
        ch_v_def = venues.index("Wankhede Stadium") if "Wankhede Stadium" in venues else 0
        venue = st.selectbox("Venue / Stadium", venues, index=ch_v_def, key="chase_venue")

    weather_c = fetch_weather(venue)
    recent_bat = matches_df[(matches_df["team1"] == batting_team) | (matches_df["team2"] == batting_team)].head(5)
    team_last_5 = (recent_bat["winner"] == batting_team).mean() if len(recent_bat) > 0 else 0.5
    h2h = matches_df[
        ((matches_df["team1"] == batting_team) & (matches_df["team2"] == bowling_team)) |
        ((matches_df["team1"] == bowling_team) & (matches_df["team2"] == batting_team))
    ]
    h2h_pct = (h2h["winner"] == batting_team).mean() if len(h2h) > 0 else 0.5
    _, _, _, _, _, _, venue_chase_pct = venue_chase_breakdown(all_matches_df, venue)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{batting_team} Last 5", f"{team_last_5*100:.0f}%")
    c2.metric("H2H Win %", f"{h2h_pct*100:.0f}% ({len(h2h)})")
    c3.metric("Venue Chase Bias", f"{venue_chase_pct*100:.1f}%")
    c4.metric("Live Dew Risk", weather_c.get("dew_risk", "N/A") if weather_c else "N/A")

    toss_won = st.checkbox("Chasing team won the toss?", value=True, key="chase_toss")
    ch_use_2027 = st.checkbox(
        "Use Verified IPL 2027 Auction Squads for Batter / Bowler dropdowns",
        value=True,
        key="chase_use_2027",
    )
    bat_opts, bat_map = _get_team_scoped_players(batting_team, role_kind="batter", use_2027=ch_use_2027)
    bowl_opts, bowl_map = _get_team_scoped_players(bowling_team, role_kind="bowler", use_2027=ch_use_2027)

    mk1, mk2 = st.columns(2)
    with mk1:
        striker_disp = st.selectbox(
            f"Key Batter on Strike ({batting_team})",
            bat_opts,
            index=0,
            key=f"chase_striker_{batting_team}_{int(ch_use_2027)}",
        )
        striker = bat_map.get(striker_disp, striker_disp)
    with mk2:
        bowler_disp = st.selectbox(
            f"Bowler Operating ({bowling_team})",
            bowl_opts,
            index=0,
            key=f"chase_bowler_{bowling_team}_{int(ch_use_2027)}",
        )
        active_bowler = bowl_map.get(bowler_disp, bowler_disp)

    striker_hits = players_df[players_df["player_name"] == striker]
    if len(striker_hits) > 0:
        striker_row = striker_hits.iloc[0]
        st.info(
            f"🎯 **{striker_disp} ({batting_team}) IPL Chase Record (2008–2026):** **{int(striker_row['runs']):,} runs** | "
            f"SR: **{striker_row['sr']}** ({int(striker_row['balls']):,} legal balls)"
        )
    else:
        st.info(f"ℹ️ **{striker_disp} ({batting_team}):** No prior IPL chase deliveries recorded yet (uncapped / newcomer).")

    st_bat_ph, _ = get_player_phase_profile(engine, striker)
    death_row = st_bat_ph[st_bat_ph["Phase"] == "Death (16-20)"] if len(st_bat_ph) > 0 else pd.DataFrame()
    if len(death_row) > 0:
        dr = death_row.iloc[0]
        st.caption(
            f"🔥 **Death-Overs Finisher Profile (Overs 16–20, 2008–2026):** **{int(dr['Runs'])} runs** off **{int(dr['Balls'])} balls** | "
            f"SR: **{dr['SR']}** | 4s/6s: **{int(dr['4s'])}/{int(dr['6s'])}** | Dot %: **{dr['Dot %']}%**"
        )

    mu = get_matchup(engine, striker, active_bowler)
    bmeta = player_meta_map.get(active_bowler)
    b_tag = f" • {bmeta['bowling_type']} ({bmeta['bowling_style']})" if bmeta else ""
    if mu:
        st.warning(
            f"🥊 **Matchup ({striker_disp} vs {bowler_disp}{b_tag}, 2008–2026):** **{mu['runs']} runs** off **{mu['balls']} balls** | "
            f"Dismissals: **{mu['dismissals']}** | SR: **{mu['sr']}** | Dot %: **{mu['dot_pct']}%** | "
            f"4s/6s: **{mu['fours']}/{mu['sixes']}**"
        )
    else:
        st.caption(f"No prior IPL delivery matchup between {striker_disp} and {bowler_disp}{b_tag}.")
    if bmeta:
        s_ps = get_batter_pace_spin_split(engine, striker)
        match_t = s_ps[s_ps["vs Bowling"] == bmeta["bowling_type"]] if len(s_ps) > 0 else pd.DataFrame()
        if len(match_t) > 0:
            sr_t = match_t.iloc[0]
            st.caption(
                f"🎯 **{striker_disp} vs. all {bmeta['bowling_type']}:** **{int(sr_t['Runs'])} runs** / **{int(sr_t['Balls'])} balls** | "
                f"Avg: **{sr_t['Avg']}** | SR: **{sr_t['SR']}** | Dot %: **{sr_t['Dot %']}%**"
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

    cm1, cm2, cm3 = st.columns(3)
    with cm1:
        ch_l12_runs = st.number_input("Runs (Last 2 Ov)", min_value=0, max_value=72, value=min(int(score), 16), key="ch_l12r")
    with cm2:
        ch_l12_wkts = st.number_input("Wickets (Last 2 Ov)", min_value=0, max_value=int(wickets), value=0, key="ch_l12w")
    with cm3:
        ch_part = st.number_input("Current Partnership Runs", min_value=0, max_value=int(score), value=min(int(score), 20), key="ch_part")

    dls_ch_df, _ = load_dls_resources()
    dls_live = compute_dls_par_score(
        dls_ch_df,
        team1_score=max(int(target) - 1, 0),
        overs_completed=int(ov_comp),
        balls_in_over=int(bl_in_ov),
        wickets_lost=int(wickets),
        current_score=int(score),
    )
    dp1, dp2, dp3 = st.columns(3)
    dp1.metric("Empirical DLS Par Score", f"{dls_live['par_score']}")
    dp2.metric("Ahead / Behind Par", f"{dls_live['ahead_behind']:+d} runs")
    dp3.metric("Resources Remaining", f"{dls_live['resource_remaining_pct']:.1f}%")

    if st.button("Predict Live Chase Probability", type="primary", width="stretch"):
        balls_bowled = ov_comp * 6 + bl_in_ov
        runs_left = max(target - score, 0)
        balls_left = 120 - balls_bowled
        wickets_left = 10 - wickets
        crr = (score * 6) / balls_bowled if balls_bowled > 0 else 0.0
        rrr = (runs_left * 6) / balls_left
        ch_phase = 0 if ov_comp <= 5 else (1 if ov_comp <= 14 else 2)

        if runs_left == 0:
            win_prob = 1.0
            drivers = pd.DataFrame()
        else:
            input_df = pd.DataFrame({
                "batting_team": [batting_team], "venue_name": [venue],
                "runs_left": [runs_left], "balls_left": [balls_left],
                "wickets_left": [wickets_left], "target": [target],
                "crr": [crr], "rrr": [rrr],
                "team_last_5_win_pct": [team_last_5], "h2h_win_pct": [h2h_pct],
                "venue_chase_win_pct": [venue_chase_pct],
                "toss_won_by_chaser": [1 if toss_won else 0],
                "phase": [ch_phase], "last_12_runs": [ch_l12_runs],
                "last_12_wkts": [ch_l12_wkts], "partnership_runs": [ch_part],
            })
            win_prob = float(chase_model.predict_proba(input_df)[0][1])
            drivers = explain_linear_prediction(chase_model, input_df, top_n=8)

        ch_note = f"Target {target} | {score}/{wickets} @ {ov_comp}.{bl_in_ov} ov | L2O: {ch_l12_runs}/{ch_l12_wkts}"
        ch_id = None
        try:
            ch_id = auto_log_prediction(
                engine, stage="chase_live", team1=batting_team, team2=bowling_team,
                venue_name=venue, model_name=ch_meta.get("algorithm", "LogisticRegression"),
                predicted_prob=win_prob, context_note=ch_note,
                target_score=int(target), current_score=int(score),
                wickets_fallen=int(wickets), overs_bowled=float(f"{ov_comp}.{bl_in_ov}"),
                crr=float(crr), rrr=float(rrr),
                dew_risk=weather_c.get("dew_risk") if weather_c else None,
                drivers_df=drivers,
            )
        except Exception:
            st.warning("Win probability computed, but database logging was temporarily unavailable.")
        st.session_state["last_ch"] = {
            "id": ch_id, "batting": batting_team, "bowling": bowling_team, "venue": venue,
            "prob": win_prob, "runs_left": runs_left, "balls_left": balls_left,
            "crr": crr, "rrr": rrr, "drivers": drivers, "note": ch_note,
        }

    if "last_ch" in st.session_state:
        lc = st.session_state["last_ch"]
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Runs Needed", f"{lc['runs_left']} in {lc['balls_left']} balls")
        m2.metric("Current Run Rate", f"{lc['crr']:.2f}")
        m3.metric("Required Run Rate", f"{lc['rrr']:.2f}")
        if lc["runs_left"] == 0:
            st.success(f"🏆 **{lc['batting']}** have reached the target!")
        st.subheader(f"{lc['batting']}: {lc['prob']*100:.1f}%")
        st.progress(lc["prob"])
        st.subheader(f"{lc['bowling']}: {(1 - lc['prob'])*100:.1f}%")
        st.progress(1 - lc["prob"])
        if lc["id"] is not None:
            st.success(f"✅ Auto-saved to PostgreSQL & Power BI (`vw_bi_prediction_audit` #{lc['id']})")
        if len(lc["drivers"]) > 0:
            with st.expander("🧠 Why this chase probability? (Exact Log-Odds Drivers)"):
                st.dataframe(lc["drivers"], width="stretch", hide_index=True)

# ==========================================================
# TAB 5: POST-MATCH REPLAY, WIN PROB CURVE & TURNING POINTS
# ==========================================================
with tab5:
    st.subheader("Post-Match Replay & Win Probability Turning Points (2008–2026)")
    seasons = sorted(match_catalog_df["season"].astype(str).unique().tolist(), reverse=True)
    pm_col1, pm_col2 = st.columns([0.8, 2.2])
    with pm_col1:
        sel_season = st.selectbox("Season", seasons, index=0, key="rep_season")
    s_matches = match_catalog_df[match_catalog_df["season"].astype(str) == sel_season].copy()

    def _fmt_match(row) -> str:
        dl = " [D/L]" if pd.notna(row["method"]) else ""
        stage = f" • {row['stage']}" if row["stage"] and row["stage"] != "League" else ""
        return f"{row['match_date']} | {row['team1']} vs {row['team2']}{stage}{dl} (#{row['match_id']})"

    s_matches["label"] = s_matches.apply(_fmt_match, axis=1)
    with pm_col2:
        sel_label = st.selectbox("Select Match", s_matches["label"].tolist(), key="rep_match")

    m_sel = s_matches[s_matches["label"] == sel_label].iloc[0]
    replay = get_match_replay(engine, all_matches_df, int(m_sel["match_id"]), chase_model)

    if not replay:
        st.warning("No ball-by-ball deliveries found for this match.")
    else:
        scores = replay["scores"]
        s1_txt = f"{scores.loc[1, 'team']}: {int(scores.loc[1, 'runs'])}/{int(scores.loc[1, 'wkts'])}" if 1 in scores.index else "N/A"
        s2_txt = f"{scores.loc[2, 'team']}: {int(scores.loc[2, 'runs'])}/{int(scores.loc[2, 'wkts'])}" if 2 in scores.index else "N/A"
        if m_sel["result_type"] == "tie":
            res_txt = f"{m_sel['winner']} won Super Over (Tie)"
        elif m_sel["result_type"] == "no result":
            res_txt = "No Result"
        else:
            dl_tag = " (D/L)" if pd.notna(m_sel["method"]) else ""
            res_txt = f"{m_sel['winner']} won by {int(m_sel['result_margin'])} {m_sel['result_type']}{dl_tag}"

        k1, k2, k3 = st.columns(3)
        k1.metric("1st Innings", s1_txt)
        k2.metric("2nd Innings", s2_txt)
        k3.metric("Player of the Match", m_sel["player_of_match"] or "N/A")
        st.success(f"🏆 **Result:** {res_txt} — *{m_sel['venue_name']} ({m_sel['stage']})*")

        if replay["best_over"]:
            bo = replay["best_over"]
            st.caption(
                f"⚡ **Most Impactful Chase Over:** Over **{bo['over']}** "
                f"({bo['runs']} runs, {bo['wkts']} wkts, net win-prob swing **{bo['swing']:+.1f}%**)"
            )

        if len(replay["wp_df"]) > 0:
            sel_mid = int(m_sel["match_id"])
            if st.session_state.get("last_saved_replay_mid") != sel_mid:
                try:
                    n_saved = save_match_replay_wp(engine, sel_mid, replay["wp_df"])
                    st.session_state["last_saved_replay_mid"] = sel_mid
                    st.session_state["last_saved_replay_cnt"] = n_saved
                except Exception:
                    pass
            chaser_name = scores.loc[2, "team"]
            st.markdown(f"#### 📈 2nd Innings Win Probability Curve ({chaser_name} Chasing)")
            wp_full = replay["wp_df"].sort_values(["over_num", "ball_num", "ball_seq"]).copy()
            min_ov_disp = int(wp_full["over_num"].min()) + 1
            max_ov_disp = int(wp_full["over_num"].max()) + 1
            if max_ov_disp > min_ov_disp:
                ov_range = st.slider(
                    "Zoom Over Range (ball-by-ball labels shown for every delivery)",
                    min_value=min_ov_disp,
                    max_value=max_ov_disp,
                    value=(min_ov_disp, max_ov_disp),
                    key=f"rep_ov_zoom_{sel_mid}",
                )
            else:
                ov_range = (min_ov_disp, max_ov_disp)
            wp_plot = wp_full[
                (wp_full["over_num"] + 1 >= ov_range[0]) & (wp_full["over_num"] + 1 <= ov_range[1])
            ].copy()
            ordered_overs = wp_plot["over_ball"].tolist()
            n_balls_shown = len(ordered_overs)
            lbl_angle = -90 if n_balls_shown > 30 else 0
            lbl_size = 8 if n_balls_shown > 80 else 10

            shared_tooltip = [
                alt.Tooltip("over_ball:N", title="Over.Ball"),
                alt.Tooltip("batter:N", title="Batter"),
                alt.Tooltip("bowler:N", title="Bowler"),
                alt.Tooltip("runs_total:Q", title="Runs"),
                alt.Tooltip("current_score:Q", title="Score"),
                alt.Tooltip("wickets_fallen:Q", title="Wkts"),
                alt.Tooltip("chaser_wp_pct:Q", title=f"{chaser_name} Win %"),
                alt.Tooltip("delta_wp_pct:Q", title="Δ Win %"),
            ]
            base_enc = dict(
                x=alt.X(
                    "over_ball:O",
                    sort=ordered_overs,
                    title="Over.Ball (Every Delivery, Chronological)",
                    axis=alt.Axis(
                        values=ordered_overs,
                        labelAngle=lbl_angle,
                        labelFontSize=lbl_size,
                        labelOverlap=False,
                    ),
                ),
                y=alt.Y(
                    "chaser_wp_pct:Q",
                    title=f"{chaser_name} Win %",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                tooltip=shared_tooltip,
            )
            wp_line = (
                alt.Chart(wp_plot)
                .mark_line(
                    color="#38BDF8",
                    strokeWidth=2.5,
                    point=alt.OverlayMarkDef(color="#38BDF8", size=24),
                )
                .encode(**base_enc)
            )
            wp_wickets = (
                alt.Chart(wp_plot[wp_plot["is_wicket"] == 1])
                .mark_point(color="#EF4444", filled=True, size=90, opacity=0.95)
                .encode(**base_enc)
            )
            wp_chart = (wp_line + wp_wickets).properties(height=320).interactive()
            st.altair_chart(wp_chart, width="stretch")
            st.caption(
                f"🔴 Red dots = Wickets • Showing **{n_balls_shown}** ball-by-ball deliveries (Overs {ov_range[0]}–{ov_range[1]}). "
                f"Synced to PostgreSQL & Power BI (`vw_bi_match_replay_wp`, "
                f"{st.session_state.get('last_saved_replay_cnt', len(wp_full))} deliveries)."
            )

        if len(replay["turning_points"]) > 0:
            st.markdown("#### 🔥 Top 3 Turning Points (Biggest Win-Probability Swings)")
            st.dataframe(replay["turning_points"], width="stretch", hide_index=True)

        if len(replay.get("wp_df", [])) > 0:
            bat_wpa, bowl_wpa = compute_match_wpa(replay["wp_df"])
            if len(bat_wpa) > 0 or len(bowl_wpa) > 0:
                st.markdown("#### ⚡ Win Probability Added (WPA — Chase Impact)")
                st.caption("Positive WPA always means good impact for that player (+ for chasing batters, + for defending bowlers).")
                wc1, wc2 = st.columns(2)
                with wc1:
                    st.markdown("**Chasing Batters WPA**")
                    st.dataframe(bat_wpa, width="stretch", hide_index=True)
                with wc2:
                    st.markdown("**Defending Bowlers WPA**")
                    st.dataframe(bowl_wpa, width="stretch", hide_index=True)

        if len(replay.get("ball_log_df", [])) > 0:
            with st.expander("📋 Full Ball-by-Ball Log (2nd Innings — Official 0.1–19.6 Notation)"):
                st.dataframe(replay["ball_log_df"], width="stretch", hide_index=True)

        st.markdown("#### ⏱️ Phase-by-Phase Breakdown")
        st.dataframe(replay["phase_df"], width="stretch", hide_index=True)

        pb1, pb2, pb3 = st.columns(3)
        with pb1:
            st.markdown("**Top Partnerships**")
            st.dataframe(replay["partnerships_df"], width="stretch", hide_index=True)
        with pb2:
            st.markdown("**Top Batters**")
            st.dataframe(replay["top_batters"], width="stretch", hide_index=True)
        with pb3:
            st.markdown("**Top Bowlers**")
            st.dataframe(replay["top_bowlers"], width="stretch", hide_index=True)

        if len(replay.get("dismissal_df", [])) > 0:
            st.markdown("#### 🎯 Dismissal & Fielding Breakdown")
            st.dataframe(replay["dismissal_df"], width="stretch", hide_index=True)

        # Auto-compare any logged predictions matching this fixture
        p_log_rep = load_prediction_log(engine, limit=500)
        if len(p_log_rep) > 0:
            match_preds = p_log_rep[
                (
                    ((p_log_rep["team1"] == m_sel["team1"]) & (p_log_rep["team2"] == m_sel["team2"]))
                    | ((p_log_rep["team1"] == m_sel["team2"]) & (p_log_rep["team2"] == m_sel["team1"]))
                )
                & (p_log_rep["match_date"].astype(str) == str(m_sel["match_date"]))
            ]
            if len(match_preds) > 0:
                st.markdown("#### 🔍 Prediction vs. Actual (Logged for This Match)")
                st.dataframe(
                    match_preds[["stage", "team1", "predicted_prob", "predicted_score", "actual_outcome", "is_correct"]],
                    width="stretch",
                    hide_index=True,
                )

# ==========================================================
# TAB 6: PREDICTION AUDIT LOG, CALIBRATION & EXPLAINABILITY
# ==========================================================
with tab6:
    st.subheader("Prediction Audit Log & Model Explainability")

    log_df = load_prediction_log(engine)
    summary = compute_log_summary(log_df)

    lk1, lk2, lk3, lk4, lk5 = st.columns(5)
    lk1.metric("Logged Predictions", f"{summary['total']}")
    lk2.metric("Resolved", f"{summary['resolved']}")
    lk3.metric("Hit Rate", f"{summary['hit_rate']:.1f}%" if summary["hit_rate"] is not None else "—")
    lk4.metric("Live Brier Score", f"{summary['brier']:.4f}" if summary["brier"] is not None else "—")
    lk5.metric("1st-Inn MAE", f"{summary['score_mae']:.1f}" if summary["score_mae"] is not None else "—")

    unresolved = log_df[log_df["actual_outcome"].isna()] if len(log_df) > 0 else pd.DataFrame()
    if len(unresolved) > 0:
        with st.expander("✅ Resolve an Actual Outcome", expanded=False):
            opts = {
                f"#{int(r['id'])} | {r['stage']} | {r['team1']} vs {r['team2']} ({r['context_note']})": int(r["id"])
                for _, r in unresolved.iterrows()
            }
            pick = st.selectbox("Select Logged Prediction", list(opts.keys()), key="res_pick")
            hist_opts = ["— Enter manually below —"] + [
                f"{r['match_date']} | {r['team1']} vs {r['team2']} → {r['winner']}"
                for _, r in match_catalog_df[match_catalog_df["winner"].notna()].head(100).iterrows()
            ]
            hist_pick = st.selectbox("Or auto-fill winner from recent DB match", hist_opts, key="res_hist_pick")
            auto_winner = hist_pick.split("→ ")[-1].strip() if hist_pick != hist_opts[0] else ""
            actual_txt = st.text_input(
                "Actual Outcome (winning team name for win-prob logs, or final numeric score for 1st-inn logs)",
                value=auto_winner,
                key="res_actual",
            )
            if st.button("Save Outcome", key="res_save_btn") and actual_txt.strip():
                try:
                    resolve_prediction(engine, opts[pick], actual_txt.strip())
                    st.success("Outcome saved and scored!")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    st.markdown("#### 📋 Recent Logged Predictions")
    if len(log_df) > 0:
        st.dataframe(log_df, width="stretch", hide_index=True)
    else:
        st.caption("No predictions logged yet. Run a prediction in **Tabs 1, 2, 3, or 4** — every forecast auto-saves to PostgreSQL & Power BI!")

    st.divider()
    st.markdown("#### 🧠 Global Model Feature Drivers (Standardized Weights)")
    ex1, ex2 = st.columns(2)
    with ex1:
        st.markdown("**Pre-Match Model (Top Drivers)**")
        pm_coef = get_global_coefficients(prematch_model, top_n=10, numeric_only=True)
        if len(pm_coef) > 0:
            st.bar_chart(pm_coef.set_index("Feature")["Weight"], height=260)
            st.dataframe(pm_coef, width="stretch", hide_index=True)
    with ex2:
        st.markdown("**Live Chase v2 Model (Top Numeric Drivers)**")
        ch_coef = get_global_coefficients(chase_model, top_n=10, numeric_only=True)
        if len(ch_coef) > 0:
            st.bar_chart(ch_coef.set_index("Feature")["Weight"], height=260)
            st.dataframe(ch_coef, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 🎯 Out-of-Sample Calibration Curves (2023–2026 Time-Split)")
    cal = load_calibration_data()
    if cal:
        cal1, cal2 = st.columns(2)
        with cal1:
            ch_c = cal.get("chase_v2", {})
            if ch_c:
                cdf = pd.DataFrame({
                    "Predicted %": [round(x * 100, 1) for x in ch_c["predicted"]],
                    "Actual Win %": [round(x * 100, 1) for x in ch_c["actual"]],
                    "Perfect": [round(x * 100, 1) for x in ch_c["predicted"]],
                }).set_index("Predicted %")
                st.markdown(f"**Live Chase v2** (`n = {ch_c['n_samples']:,}` deliveries)")
                st.line_chart(cdf, height=250)
                st.caption("Close fit above 55%; modern 2023–26 chasers outperform older baselines when trailing (under 50%).")
        with cal2:
            pm_c = cal.get("prematch", {})
            if pm_c:
                pdf = pd.DataFrame({
                    "Predicted %": [round(x * 100, 1) for x in pm_c["predicted"]],
                    "Actual Win %": [round(x * 100, 1) for x in pm_c["actual"]],
                    "Perfect": [round(x * 100, 1) for x in pm_c["predicted"]],
                }).set_index("Predicted %")
                st.markdown(f"**Pre-Match** (`n = {pm_c['n_samples']:,}` matches)")
                st.line_chart(pdf, height=250)
                st.caption("Tight probability spread (44–53%) reflects genuine pre-match uncertainty before a ball is bowled.")

    st.divider()
    st.markdown("#### 📈 Verified Validation Summary (`src/model_metrics.json`)")
    if metrics:
        def _fmt_m(val, dec: int = 4) -> str:
            return f"{float(val):.{dec}f}" if val is not None else "—"

        rows = []
        for k, v in metrics.items():
            rows.append({
                "Model": k,
                "Algorithm": v.get("algorithm", ""),
                "4-Yr CV Acc": _fmt_m(v.get("cv_time_accuracy"), 4),
                "4-Yr CV AUC": _fmt_m(v.get("cv_time_roc_auc"), 4),
                "4-Yr CV LogLoss": _fmt_m(v.get("cv_time_logloss"), 4),
                "4-Yr CV Brier": _fmt_m(v.get("cv_time_brier"), 4),
                "4-Yr CV MAE": _fmt_m(v.get("cv_time_mae"), 2),
                "4-Yr CV R²": _fmt_m(v.get("cv_time_r2"), 4),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Configure `CRICAPI_KEY` in `.env` (see `.env.example`) to enable optional live match feed in Tab 4.")

# ==========================================================
# TAB 7: IPL 2027 AUCTION SQUADS, STAFF & MONTE CARLO SIMULATOR
# ==========================================================
with tab7:
    st.subheader("IPL 2027 Hub — Verified Auction Squads, Coaching Staff & Title Projection")
    st.info(
        "📅 **Official IPL 2027 Window:** **March 27, 2027 – May 30, 2027** (74 matches, 10 teams; "
        "opener expected at M Chinnaswamy Stadium, Bengaluru hosted by defending champions RCB). "
        "*Day-by-day fixture list pending BCCI release.*"
    )
    st.caption(
        "Sources cross-checked post-Dec 16, 2026 Goa mini-auction (iplt20.com, thehindu.com, wikipedia.org, "
        "official franchise sites, crictracker.com, mykhel.com, mrcricketuae.com). "
        "Unannounced official vice-captains & unnamed support roles are honestly labeled."
    )

    # Interactive What-If Injury / Unavailability Override
    all_2027_names = sorted(squads_2027_df["player_name"].unique().tolist())
    what_if_out = st.multiselect(
        "🚑 What-If Injury / Unavailable Simulator (temporarily rule out players & re-simulate 2027)",
        all_2027_names,
        default=[],
        key="sim_2027_out",
    )
    eff_squads = squads_2027_df.copy()
    if what_if_out:
        eff_squads.loc[eff_squads["player_name"].isin(what_if_out), "is_available"] = False

    # 1. Monte Carlo IPL 2027 Season Simulation
    strength_2027 = get_2027_team_strength_table(
        eff_squads, staff_2027_df, bat_ratings, bowl_ratings, team_elo, matches_df
    )
    sim_n = st.slider("Monte Carlo Season Simulations", min_value=500, max_value=3000, value=1000, step=500, key="sim_2027_n")
    sim_df = simulate_ipl_2027_season(strength_2027, prematch_model, matches_df, n_sims=sim_n, seed=2027)
    sim_sig = (int(sim_n), tuple(sorted(what_if_out)))
    if st.session_state.get("last_saved_sim_sig") != sim_sig:
        try:
            run_id = save_2027_simulation(engine, sim_df, n_sims=sim_n, what_if_out=what_if_out)
            st.session_state["last_saved_sim_sig"] = sim_sig
            st.session_state["last_saved_sim_run_id"] = run_id
        except Exception:
            pass

    st.markdown("#### 🏆 Projected IPL 2027 Standings & Title Probabilities (Best Available XI, Max 4 OS)")
    saved_run_id = st.session_state.get("last_saved_sim_run_id")
    if saved_run_id:
        st.success(f"✅ Simulation run #{saved_run_id} auto-synced to PostgreSQL & Power BI (`vw_bi_latest_2027_projection`).")
    else:
        st.caption("Simulation ready (auto-sync to PostgreSQL temporarily unavailable).")
    st.bar_chart(sim_df.set_index("team_name")["Title %"], height=260)
    st.dataframe(sim_df, width="stretch", hide_index=True)

    # 1b. Bench Strength, Role Balance & Depth Matrix (Section 1.A)
    depth_2027_df = get_2027_squad_depth_matrix(eff_squads, staff_2027_df, bat_ratings, bowl_ratings)
    st.markdown("#### 📊 Squad Depth, Bench Strength & Role Balance Matrix (2027)")
    st.dataframe(depth_2027_df, width="stretch", hide_index=True)

    st.divider()
    # 2. All 10 Franchises — Captains, Vice-Captains & Coaching Staff
    st.markdown("#### 👔 All 10 Franchises — Captains, Leadership & Coaching Staff (2027)")
    st.dataframe(
        staff_2027_df.rename(columns={
            "team_name": "Team", "captain": "Captain", "vc_note": "Vice-Captain / Leadership",
            "head_coach": "Head Coach", "batting_coach": "Batting / Asst",
            "bowling_coach": "Bowling", "fielding_coach": "Fielding",
            "mentor": "Mentor / Advisor", "purse_remaining_cr": "Purse Left (Cr)",
            "squad_size": "Squad", "overseas_count": "OS",
        }),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    # 3. Franchise Squad Explorer
    st.markdown("#### 🧩 Franchise Squad Explorer (249 Players)")
    exp_team = st.selectbox("Select Franchise", active_2027_teams, key="sq27_team")
    t_sq = eff_squads[eff_squads["team_name"] == exp_team].copy()
    t_sq["Bat Rating"] = t_sq["db_player_name"].map(lambda k: bat_ratings.get(k, 0.0) if pd.notna(k) else 0.0)
    t_sq["Bowl Rating"] = t_sq["db_player_name"].map(lambda k: bowl_ratings.get(k, 0.0) if pd.notna(k) else 0.0)
    t_sq["Status"] = t_sq.apply(
        lambda r: ("C • " if r["is_captain"] else "") + ("OS" if r["is_overseas"] else "IND") + ("" if r["is_available"] else " • OUT"),
        axis=1,
    )
    disp_sq = t_sq[[
        "player_name", "role", "Status", "acquisition_type", "price_cr",
        "Bat Rating", "Bowl Rating", "note",
    ]].rename(columns={
        "player_name": "Player", "role": "Role", "acquisition_type": "Type",
        "price_cr": "Price (Cr)", "note": "Note",
    })
    st.dataframe(disp_sq, width="stretch", hide_index=True)

    best_xi = pick_best_available_xi(eff_squads, exp_team, bat_ratings, bowl_ratings)
    if best_xi:
        xi_names = {p["player_name"] for p in best_xi}
        st.caption(
            f"**Projected Best Available XI ({exp_team}, max 4 OS):** "
            + ", ".join(f"{p['player_name']}{' (C)' if p['is_captain'] else ''}{' ✈' if p['is_overseas'] else ''}" for p in best_xi)
        )
        bench_names = eff_squads[
            (eff_squads["team_name"] == exp_team)
            & (eff_squads["is_available"])
            & (~eff_squads["player_name"].isin(xi_names))
        ]["player_name"].tolist()
        if bench_names:
            st.caption(f"**Bench / Reserves ({len(bench_names)}):** " + ", ".join(bench_names))

# ==========================================================
# TAB 8: BCCI / FRANCHISE SCOUTING LAB (xRuns, RSB & DOSSIER)
# ==========================================================
with tab8:
    st.subheader("Scouting & Value Lab — Context-Adjusted xRuns (RAE), RSB & Opposition Dossier")
    st.caption(
        "Empirical baselines conditioned on **(Era: 2008–22 vs 2023–26, Phase: PP/Mid/Death, Wickets-in-Hand bucket)** "
        "across all 295,557 regulation IPL deliveries using official T20 legal-ball rules."
    )

    sc_c1, sc_c2 = st.columns([1.2, 1])
    with sc_c1:
        sc_era = st.selectbox(
            "Analysis Window",
            [("Impact-Sub Era (2023–2026)", 2023), ("Modern IPL (2020–2026)", 2020), ("All-Time IPL (2008–2026)", 2008)],
            format_func=lambda x: x[0],
            index=1,
            key="sc_era",
        )
    with sc_c2:
        sc_min_balls = st.slider("Min Balls Faced / Legal Balls Bowled", min_value=100, max_value=800, value=250, step=50, key="sc_min_b")

    bat_sc, bowl_sc = load_scouting_lab(sc_era[1], sc_min_balls)

    st.markdown("#### 🏏 Batting Value: Runs Above Expected (`RAE = Runs − xRuns`) & Role Archetypes")
    if len(bat_sc) > 0:
        b_roles = ["All Roles"] + sorted(bat_sc["Role Archetype"].unique().tolist())
        sel_b_role = st.selectbox("Filter Batter Role", b_roles, key="sc_b_role")
        b_view = bat_sc if sel_b_role == "All Roles" else bat_sc[bat_sc["Role Archetype"] == sel_b_role]
        b_scatter = (
            alt.Chart(b_view)
            .mark_circle(size=85, opacity=0.85)
            .encode(
                x=alt.X("SR:Q", title="Strike Rate", scale=alt.Scale(zero=False)),
                y=alt.Y("RAE / 100b:Q", title="Runs Above Expected / 100 Balls"),
                color=alt.Color("Role Archetype:N", title="Role"),
                tooltip=["Batter", "Role Archetype", "Runs", "Balls", "SR", "xRuns", "RAE", "RAE / 100b", "Avg Entry Ov", "Dot %"],
            )
            .properties(height=300)
            .interactive()
        )
        st.altair_chart(b_scatter, width="stretch")
        show_all_b = st.checkbox(f"Show all {len(b_view)} qualifying batters", value=False, key="sc_all_b")
        st.dataframe(b_view if show_all_b else b_view.head(30), width="stretch", hide_index=True)
    else:
        st.info("No batters meet the selected ball threshold.")

    st.divider()
    st.markdown("#### 🎯 Bowling Value: Runs Saved vs. Expected (`RSB = xRuns Allowed − Runs Conceded`)")
    if len(bowl_sc) > 0:
        bw_c1, bw_c2 = st.columns(2)
        with bw_c1:
            bw_types = ["All Types"] + sorted(bowl_sc["Type"].unique().tolist())
            sel_bw_type = st.selectbox("Filter Pace / Spin", bw_types, key="sc_bw_type")
        with bw_c2:
            bw_roles = ["All Roles"] + sorted(bowl_sc["Role Archetype"].unique().tolist())
            sel_bw_role = st.selectbox("Filter Bowler Role", bw_roles, key="sc_bw_role")
        bw_view = bowl_sc.copy()
        if sel_bw_type != "All Types":
            bw_view = bw_view[bw_view["Type"] == sel_bw_type]
        if sel_bw_role != "All Roles":
            bw_view = bw_view[bw_view["Role Archetype"] == sel_bw_role]
        if len(bw_view) > 0:
            bw_scatter = (
                alt.Chart(bw_view)
                .mark_point(filled=True, size=95, opacity=0.88)
                .encode(
                    x=alt.X("Econ:Q", title="Economy Rate (lower = tighter)", scale=alt.Scale(zero=False)),
                    y=alt.Y("RSB / Ov:Q", title="Runs Saved vs Expected / Over (higher = better)"),
                    color=alt.Color("Role Archetype:N", title="Role"),
                    shape=alt.Shape("Type:N", title="Type"),
                    tooltip=["Bowler", "Type", "Role Archetype", "Overs", "Wkts", "Econ", "xEcon", "RSB", "RSB / Ov", "Dot %"],
                )
                .properties(height=300)
                .interactive()
            )
            st.altair_chart(bw_scatter, width="stretch")
            show_all_bw = st.checkbox(f"Show all {len(bw_view)} qualifying bowlers", value=False, key="sc_all_bw")
            st.dataframe(bw_view if show_all_bw else bw_view.head(30), width="stretch", hide_index=True)
    else:
        st.info("No bowlers meet the selected ball threshold.")

    st.divider()
    st.markdown("#### 📄 One-Click Pre-Match Opposition Scouting Dossier (Coach-Ready Export)")
    dos_team = st.selectbox("Select Opponent Franchise (IPL 2027)", active_2027_teams, key="sc_dos_team")
    dos_staff = staff_2027_df[staff_2027_df["team_name"] == dos_team].iloc[0].to_dict() if dos_team in active_2027_teams else None
    dos_xi = pick_best_available_xi(squads_2027_df, dos_team, bat_ratings, bowl_ratings)
    dos_db_keys = squads_2027_df[squads_2027_df["team_name"] == dos_team]["db_player_name"].dropna().tolist()
    dos_md = f"*Scouting Window: **{sc_era[0]}** | Min Threshold: **{sc_min_balls}** balls*\n\n" + build_opposition_dossier_markdown(
        team_name=dos_team,
        staff_row=dos_staff,
        best_xi=dos_xi,
        bat_scouting=bat_sc,
        bowl_scouting=bowl_sc,
        squad_db_keys=dos_db_keys,
        home_away=get_team_home_away_split(inn_summary_df, venue_meta_map, dos_team),
        playoff_split=get_team_playoff_vs_league(inn_summary_df, dos_team),
        dismissal_mix=get_team_dismissal_mix(engine, dos_team),
    )
    st.download_button(
        label=f"⬇️ Download {dos_team} Scouting Dossier (.md)",
        data=dos_md,
        file_name=f"criciq_dossier_{dos_team.lower().replace(' ', '_')}.md",
        mime="text/markdown",
        type="primary",
    )
    with st.expander("Preview Scouting Dossier"):
        st.markdown(dos_md)

    st.divider()
    st.markdown("#### ⚡ Full-Season Win Probability Added (`WPA` — Clutch Leaderboard)")
    wpa_years = sorted(match_catalog_df["season"].astype(str).str[:4].astype(int).unique().tolist(), reverse=True)
    sel_wpa_yr = st.selectbox("Select IPL Season for Full-Season WPA", wpa_years, index=0, key="sc_wpa_yr")
    s_bat_wpa, s_bowl_wpa, n_wpa_matches = load_season_wpa_cached(int(sel_wpa_yr))
    if n_wpa_matches > 0:
        st.caption(
            f"Evaluated across **{n_wpa_matches}** non-D/L chases in **IPL {sel_wpa_yr}** using `win_predictor_v2.pkl` "
            "(strictly past-only pre-match context). Positive WPA = winning impact for that player."
        )
        sw1, sw2 = st.columns(2)
        with sw1:
            st.markdown(f"**Top 15 Chasing Batters (`IPL {sel_wpa_yr}` WPA)**")
            st.dataframe(s_bat_wpa.head(15), width="stretch", hide_index=True)
        with sw2:
            st.markdown(f"**Top 15 Defending Bowlers (`IPL {sel_wpa_yr}` WPA)**")
            st.dataframe(s_bowl_wpa.head(15), width="stretch", hide_index=True)
    else:
        st.info(f"No valid chases found for IPL {sel_wpa_yr}.")

    st.divider()
    st.markdown("#### 🔥 Phase × Bowling-Type Matchup Heatmap (Where Is a Batter Weak?)")
    hm_c1, hm_c2 = st.columns([1.2, 1])
    with hm_c1:
        hm_default = all_players.index("V Kohli") if "V Kohli" in all_players else 0
        hm_player = st.selectbox("Select Batter for Tactical Matchup Plan", all_players, index=hm_default, key="sc_hm_bat")
    with hm_c2:
        hm_window_opts = [
            ("All-Time (2008–2026)", None, None),
            ("Modern IPL (2020–2026)", 2020, 2026),
            ("Impact-Sub Era (2023–2026)", 2023, 2026),
            *[(f"Season {yr}", yr, yr) for yr in wpa_years],
        ]
        hm_win = st.selectbox("Year / Era Filter", hm_window_opts, format_func=lambda x: x[0], index=0, key="sc_hm_win")

    hm_df, hm_meta = get_batter_phase_bowling_type_matrix(engine, hm_player, min_year=hm_win[1], max_year=hm_win[2])
    if len(hm_df) > 0:
        yr_span = (
            f"{hm_meta['first_yr']}"
            if hm_meta["first_yr"] == hm_meta["last_yr"]
            else f"{hm_meta['first_yr']}–{hm_meta['last_yr']}"
        )
        st.caption(
            f"📅 **Actual Data Coverage for {hm_player}:** **{yr_span}** | "
            f"**{hm_meta['matches']}** matches | **{hm_meta['total_balls']:,}** verified Pace/Spin balls faced."
        )
        hm_rect = (
            alt.Chart(hm_df)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("Bowling Type:N", title="Bowling Type", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Phase:N", sort=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"], title="Phase"),
                color=alt.Color(
                    "SR:Q",
                    title="Strike Rate",
                    scale=alt.Scale(scheme="redyellowgreen", domain=[90, 190], clamp=True),
                ),
                tooltip=["Phase", "Bowling Type", "Runs", "Balls", "Outs", "Avg", "SR", "Dot %", "Boundary %"],
            )
        )
        hm_text = (
            alt.Chart(hm_df)
            .mark_text(fontSize=13, fontWeight="bold")
            .encode(
                x=alt.X("Bowling Type:N"),
                y=alt.Y("Phase:N", sort=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]),
                text="Label:N",
                color=alt.condition(
                    (alt.datum.SR < 110) | (alt.datum.SR > 172),
                    alt.value("#FFFFFF"),
                    alt.value("#0F172A"),
                ),
            )
        )
        st.altair_chart(
            (hm_rect + hm_text).properties(height=240).configure_axis(labelFontSize=12, titleFontSize=12),
            width="stretch",
        )
        st.dataframe(hm_df.drop(columns=["Label", "TextColor"]), width="stretch", hide_index=True)
    else:
        st.caption(f"No verified Pace/Spin deliveries faced by {hm_player} in **{hm_win[0]}**.")
