import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import MODELS_DIR, canonical_venue, get_engine, save_model_metrics

engine = get_engine()

# 1. Load matches chronologically
m_query = """
SELECT
    m.match_id, m.match_date, m.season, v.venue_name,
    t1.team_name AS team1, t2.team_name AS team2,
    tw.team_name AS toss_winner, m.toss_decision,
    w.team_name AS winner, m.result_type
FROM fact_match m
JOIN dim_venue v ON m.venue_id = v.venue_id
JOIN dim_team t1 ON m.team1_id = t1.team_id
JOIN dim_team t2 ON m.team2_id = t2.team_id
LEFT JOIN dim_team tw ON m.toss_winner_id = tw.team_id
LEFT JOIN dim_team w ON m.winner_id = w.team_id
WHERE m.winner_id IS NOT NULL
ORDER BY m.match_date, m.match_id;
"""
matches = pd.read_sql(m_query, engine)
matches["venue_name"] = matches["venue_name"].apply(canonical_venue)
matches["season_yr"] = matches["season"].astype(str).str[:4].astype(int)

# 2. Load regulation deliveries incl. extras_type
d_query = """
SELECT
    d.match_id, t_bat.team_name AS batting_team,
    d.innings, d.over_num, d.ball_num,
    d.runs_total, d.is_wicket, d.extras_type
FROM fact_delivery d
JOIN dim_team t_bat ON d.batting_team_id = t_bat.team_id
JOIN fact_match m ON d.match_id = m.match_id
WHERE m.winner_id IS NOT NULL AND d.innings IN (1, 2);
"""
deliv = pd.read_sql(d_query, engine)

# 3. Past-only team_last_5, h2h, venue_chase
team_history, h2h_history, venue_chase_hist = {}, {}, {}
chasing_team_map = deliv[deliv["innings"] == 2].groupby("match_id")["batting_team"].first().to_dict()

meta_rows = []
for _, row in matches.iterrows():
    mid = row["match_id"]
    t1, t2, winner, venue, toss_w = row["team1"], row["team2"], row["winner"], row["venue_name"], row["toss_winner"]
    chaser = chasing_team_map.get(mid)
    if not chaser:
        continue
    defender = t2 if chaser == t1 else t1

    ch_hist = team_history.get(chaser, [])[-5:]
    team_last_5 = float(np.mean(ch_hist)) if ch_hist else 0.5
    pair = tuple(sorted([chaser, defender]))
    past_h2h = h2h_history.get(pair, [])
    h2h_pct = float(np.mean([1 if x == chaser else 0 for x in past_h2h])) if past_h2h else 0.5
    v_hist = venue_chase_hist.get(venue, [])
    v_chase_pct = float(np.mean(v_hist)) if v_hist else 0.5

    meta_rows.append({
        "match_id": mid,
        "season_yr": row["season_yr"],
        "venue_name": venue,
        "batting_team": chaser,
        "winner": winner,
        "result_type": row["result_type"],
        "team_last_5_win_pct": team_last_5,
        "h2h_win_pct": h2h_pct,
        "venue_chase_win_pct": v_chase_pct,
        "toss_won_by_chaser": 1 if toss_w == chaser else 0,
    })

    team_history.setdefault(t1, []).append(1 if winner == t1 else 0)
    team_history.setdefault(t2, []).append(1 if winner == t2 else 0)
    h2h_history.setdefault(pair, []).append(winner)
    if row["result_type"] in ("runs", "wickets"):
        venue_chase_hist.setdefault(venue, []).append(1 if winner == chaser else 0)

meta_df = pd.DataFrame(meta_rows)

# 4. Target + legal-ball state + live momentum & phase features
inn1 = deliv[deliv["innings"] == 1].groupby("match_id")["runs_total"].sum().reset_index()
inn1 = inn1.rename(columns={"runs_total": "target"})
inn1["target"] += 1

reg_meta = meta_df[meta_df["result_type"].isin(["runs", "wickets"])]
chase = deliv[deliv["innings"] == 2].merge(inn1, on="match_id", how="inner")
chase = chase.merge(reg_meta, on=["match_id", "batting_team"], how="inner")
chase = chase.sort_values(["match_id", "over_num", "ball_num"]).reset_index(drop=True)

ext = chase["extras_type"].fillna("")
chase["is_legal_ball"] = (~(ext.str.contains("wides") | ext.str.contains("noballs"))).astype(int)
chase["current_score"] = chase.groupby("match_id")["runs_total"].cumsum()
chase["wickets_fallen"] = chase.groupby("match_id")["is_wicket"].cumsum()
chase["runs_left"] = (chase["target"] - chase["current_score"]).clip(lower=0)
chase["balls_bowled"] = chase.groupby("match_id")["is_legal_ball"].cumsum()
chase["balls_left"] = (120 - chase["balls_bowled"]).clip(lower=0)
chase["wickets_left"] = (10 - chase["wickets_fallen"]).clip(lower=0)
chase["crr"] = (chase["current_score"] * 6) / chase["balls_bowled"].replace(0, np.nan)
chase["rrr"] = (chase["runs_left"] * 6) / chase["balls_left"].replace(0, np.nan)

# Phase (0=PP, 1=Middle, 2=Death), last-12-ball momentum, and current partnership runs
chase["phase"] = np.where(chase["over_num"] <= 5, 0, np.where(chase["over_num"] <= 14, 1, 2))
chase["last_12_runs"] = chase.groupby("match_id")["runs_total"].transform(lambda s: s.rolling(12, min_periods=1).sum())
chase["last_12_wkts"] = chase.groupby("match_id")["is_wicket"].transform(lambda s: s.rolling(12, min_periods=1).sum())
# Partnership resets to 0 on the ball a wicket falls
wkt_stint = chase.groupby("match_id")["is_wicket"].shift(1, fill_value=0).groupby(chase["match_id"]).cumsum()
chase["partnership_runs"] = np.where(
    chase["is_wicket"] == 1,
    0,
    chase.groupby(["match_id", wkt_stint])["runs_total"].cumsum(),
)
chase["result"] = (chase["batting_team"] == chase["winner"]).astype(int)

chase = chase[(chase["balls_left"] > 0) & (chase["balls_bowled"] > 0)].dropna(subset=["crr", "rrr"]).reset_index(drop=True)

cat_cols = ["batting_team", "venue_name"]
num_cols = [
    "runs_left", "balls_left", "wickets_left", "target", "crr", "rrr",
    "team_last_5_win_pct", "h2h_win_pct", "venue_chase_win_pct", "toss_won_by_chaser",
    "phase", "last_12_runs", "last_12_wkts", "partnership_runs",
]
X = chase[cat_cols + num_cols]
y = chase["result"].values

cv_years = [yr for yr in [2023, 2024, 2025, 2026] if (chase["season_yr"] == yr).sum() > 0]


def make_candidates():
    prep_lr = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    prep_hgb = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    return {
        "LogisticRegression": Pipeline([
            ("preprocess", prep_lr),
            ("model", LogisticRegression(alpha=10.0, max_iter=1000, random_state=42)),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("preprocess", prep_hgb),
            ("model", HistGradientBoostingClassifier(
                max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=50, random_state=42
            )),
        ]),
    }


gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=chase["match_id"]))

results = []
for name in make_candidates():
    cv_accs, cv_aucs, cv_lls, cv_briers = [], [], [], []
    for yr in cv_years:
        tr = chase["season_yr"] < yr
        te = chase["season_yr"] == yr
        m = make_candidates()[name]
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        cv_accs.append(accuracy_score(y[te], (p >= 0.5).astype(int)))
        cv_aucs.append(roc_auc_score(y[te], p))
        cv_lls.append(log_loss(y[te], p))
        cv_briers.append(brier_score_loss(y[te], p))

    gm = make_candidates()[name]
    gm.fit(X.iloc[train_idx], y[train_idx])
    gp = gm.predict_proba(X.iloc[test_idx])[:, 1]
    g_acc = float(accuracy_score(y[test_idx], (gp >= 0.5).astype(int)))
    g_auc = float(roc_auc_score(y[test_idx], gp))

    res = {
        "name": name,
        "cv_acc": float(np.mean(cv_accs)),
        "cv_auc": float(np.mean(cv_aucs)),
        "cv_logloss": float(np.mean(cv_lls)),
        "cv_brier": float(np.mean(cv_briers)),
        "g_acc": g_acc,
        "g_auc": g_auc,
    }
    results.append(res)
    print(
        f"[{name}] 4-Yr CV Acc={res['cv_acc']:.4f} AUC={res['cv_auc']:.4f} "
        f"LogLoss={res['cv_logloss']:.4f} Brier={res['cv_brier']:.4f} | Group Acc={g_acc:.4f} AUC={g_auc:.4f}"
    )

best = min(results, key=lambda r: r["cv_logloss"])
best_pipe = make_candidates()[best["name"]]
best_pipe.fit(X, y)

out_path = MODELS_DIR / "win_predictor_v2.pkl"
joblib.dump(best_pipe, out_path)
save_model_metrics("chase_v2", {
    "algorithm": best["name"],
    "features": "Chase state + Form + H2H + Venue + Phase + Momentum (12b) + Partnership",
    "accuracy": round(best["g_acc"], 4),
    "roc_auc": round(best["g_auc"], 4),
    "cv_time_accuracy": round(best["cv_acc"], 4),
    "cv_time_roc_auc": round(best["cv_auc"], 4),
    "cv_time_logloss": round(best["cv_logloss"], 4),
    "cv_time_brier": round(best["cv_brier"], 4),
})
print(f"\nSaved BEST calibrated chase model ({best['name']}) -> {out_path} (4-Yr CV LogLoss: {best['cv_logloss']:.4f}, AUC: {best['cv_auc']:.4f})")
