import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import (
    MODELS_DIR,
    canonical_venue,
    get_engine,
    infer_chasing_winner,
    make_logistic_regression,
    save_model_metrics,
)
from src.player_ratings import build_prematch_xi_features

engine = get_engine()

print("Loading match history & past-only Playing XI ratings...")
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
    WHERE m.winner_id IS NOT NULL
    ORDER BY m.match_date ASC, m.match_id ASC
"""), engine)
matches["venue_name"] = matches["venue_name"].apply(canonical_venue)

chasing_df = pd.read_sql(text("""
    SELECT DISTINCT d.match_id, t.team_name AS chasing_team
    FROM fact_delivery d
    JOIN dim_team t ON d.batting_team_id = t.team_id
    WHERE d.innings = 2
"""), engine)
chasing_team_map = chasing_df.set_index("match_id")["chasing_team"].to_dict()

xi_df = build_prematch_xi_features(engine)

# Strictly past-only rolling features + Elo computed BEFORE each match
records = []
team_results = {}
team_elo = {}
h2h_results = {}
venue_chase = {}
K = 24.0

for _, row in matches.iterrows():
    mid = row["match_id"]
    t1, t2, v, w = row["team1"], row["team2"], row["venue_name"], row["winner"]
    toss_win_t1 = 1.0 if row["toss_winner"] == t1 else -1.0
    dec = str(row["toss_decision"]).strip().lower()
    t1_chases = 1 if (
        (row["toss_winner"] == t1 and dec == "field")
        or (row["toss_winner"] == t2 and dec == "bat")
    ) else 0

    r1 = team_elo.get(t1, 1500.0)
    r2 = team_elo.get(t2, 1500.0)

    t1_hist = team_results.get(t1, [])
    t2_hist = team_results.get(t2, [])
    t1_last5 = float(np.mean(t1_hist[-5:])) if t1_hist else 0.5
    t2_last5 = float(np.mean(t2_hist[-5:])) if t2_hist else 0.5
    t1_last10 = float(np.mean(t1_hist[-10:])) if t1_hist else 0.5
    t2_last10 = float(np.mean(t2_hist[-10:])) if t2_hist else 0.5

    h2h_t1 = float(np.mean(h2h_results.get((t1, t2), []))) if h2h_results.get((t1, t2)) else 0.5
    v_chase = float(np.mean(venue_chase.get(v, []))) if venue_chase.get(v) else 0.5

    # Signed venue chase edge from Team 1's perspective (+ when chasing at chase-friendly ground)
    t1_venue_chase_edge = (v_chase - 0.5) * (1.0 if t1_chases == 1 else -1.0)

    records.append({
        "match_id": mid,
        "season": int(str(row["season"])[:4]),
        "elo_diff": r1 - r2,
        "form_diff_5": t1_last5 - t2_last5,
        "form_diff_10": t1_last10 - t2_last10,
        "h2h_diff": h2h_t1 - 0.5,
        "t1_venue_chase_edge": t1_venue_chase_edge,
        "toss_won_by_t1": toss_win_t1,
        "t1_chases": float(t1_chases),
        "target": 1 if w == t1 else 0,
    })

    expected_t1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
    actual_t1 = 1.0 if w == t1 else 0.0
    team_elo[t1] = r1 + K * (actual_t1 - expected_t1)
    team_elo[t2] = r2 + K * ((1.0 - actual_t1) - (1.0 - expected_t1))

    team_results.setdefault(t1, []).append(int(actual_t1))
    team_results.setdefault(t2, []).append(int(1 - actual_t1))
    h2h_results.setdefault((t1, t2), []).append(int(actual_t1))
    h2h_results.setdefault((t2, t1), []).append(int(1 - actual_t1))

    if row["result_type"] in ("runs", "wickets"):
        chaser = chasing_team_map.get(mid)
        if chaser:
            chaser_won = 1 if w == chaser else 0
        else:
            chaser_won = 1 if infer_chasing_winner(row["toss_winner"], row["toss_decision"], w) else 0
        venue_chase.setdefault(v, []).append(chaser_won)

df = pd.DataFrame(records).merge(xi_df[["match_id", "xi_bat_diff", "xi_bowl_diff"]], on="match_id", how="left")
df[["xi_bat_diff", "xi_bowl_diff"]] = df[["xi_bat_diff", "xi_bowl_diff"]].fillna(0.0)

# Clean orthogonal, non-redundant features (zero t1/t2/diff collinearity!)
num_cols = [
    "elo_diff",
    "form_diff_5",
    "form_diff_10",
    "h2h_diff",
    "xi_bat_diff",
    "xi_bowl_diff",
    "t1_venue_chase_edge",
    "toss_won_by_t1",
    "t1_chases",
]
X = df[num_cols]
y = df["target"].values
print(f"Pre-match clean symmetric dataset ready: {df.shape}")

cv_years = [yr for yr in [2023, 2024, 2025, 2026] if (df["season"] == yr).sum() > 0]


def make_candidates():
    prep_lr = ColumnTransformer([("num", StandardScaler(), num_cols)])
    return {
        "LogisticRegression (diff+XI)": Pipeline([
            ("prep", prep_lr),
            ("model", make_logistic_regression(alpha=25.0, max_iter=1000, random_state=42)),
        ]),
        "LogisticRegression (diff+XI, alpha=80)": Pipeline([
            ("prep", prep_lr),
            ("model", make_logistic_regression(alpha=80.0, max_iter=1000, random_state=42)),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("prep", ColumnTransformer([("num", "passthrough", num_cols)])),
            ("model", HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.03, max_depth=3, min_samples_leaf=40, random_state=42
            )),
        ]),
    }


gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["match_id"]))

results = []
for name in make_candidates():
    cv_accs, cv_aucs, cv_lls, cv_briers = [], [], [], []
    for yr in cv_years:
        tr = df["season"] < yr
        te = df["season"] == yr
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
        f"LogLoss={res['cv_logloss']:.4f} Brier={res['cv_brier']:.4f} | Group AUC={g_auc:.4f}"
    )

# Prefer exact-explainable LogisticRegression when calibrated within 0.005 LogLoss of HGB
lr_results = [r for r in results if r["name"].startswith("LogisticRegression")]
best_overall = min(results, key=lambda r: r["cv_logloss"])
best_lr = min(lr_results, key=lambda r: r["cv_logloss"]) if lr_results else best_overall
best = best_lr if (best_lr["cv_logloss"] - best_overall["cv_logloss"]) <= 0.005 else best_overall
best_pipe = make_candidates()[best["name"]]
best_pipe.fit(X, y)

out_path = MODELS_DIR / "prematch_predictor.pkl"
joblib.dump(best_pipe, out_path)
save_model_metrics("prematch", {
    "algorithm": best["name"],
    "features": "Symmetric diffs: Elo + Form (5/10) + H2H + XI Bat/Bowl + Venue Chase Edge + Toss",
    "accuracy": round(best["g_acc"], 4),
    "roc_auc": round(best["g_auc"], 4),
    "cv_time_accuracy": round(best["cv_acc"], 4),
    "cv_time_roc_auc": round(best["cv_auc"], 4),
    "cv_time_logloss": round(best["cv_logloss"], 4),
    "cv_time_brier": round(best["cv_brier"], 4),
})
print(f"\nSaved BEST clean model ({best['name']}) -> {out_path} (4-Yr CV LogLoss: {best['cv_logloss']:.4f}, AUC: {best['cv_auc']:.4f})")
