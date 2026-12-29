import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

engine = create_engine("postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db")

print("Loading match history from PostgreSQL...")
matches = pd.read_sql(text("""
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
    WHERE m.winner_id IS NOT NULL
    ORDER BY m.match_date ASC, m.match_id ASC
"""), engine)

# Strictly leak-free rolling features + Elo ratings computed BEFORE each match
records = []
team_results = {}
team_elo = {}
h2h_results = {}
venue_chase = {}
K = 24.0

for _, row in matches.iterrows():
    t1, t2, v, w = row["team1"], row["team2"], row["venue_name"], row["winner"]
    toss_win = 1 if row["toss_winner"] == t1 else 0
    toss_field = 1 if str(row["toss_decision"]).lower() == "field" else 0

    r1 = team_elo.get(t1, 1500.0)
    r2 = team_elo.get(t2, 1500.0)

    t1_hist = team_results.get(t1, [])
    t2_hist = team_results.get(t2, [])
    t1_last5 = np.mean(t1_hist[-5:]) if t1_hist else 0.5
    t2_last5 = np.mean(t2_hist[-5:]) if t2_hist else 0.5
    t1_last10 = np.mean(t1_hist[-10:]) if t1_hist else 0.5
    t2_last10 = np.mean(t2_hist[-10:]) if t2_hist else 0.5

    h2h_t1 = np.mean(h2h_results.get((t1, t2), [])) if h2h_results.get((t1, t2)) else 0.5
    v_chase = np.mean(venue_chase.get(v, [])) if venue_chase.get(v) else 0.52

    records.append({
        "match_id": row["match_id"],
        "team1": t1,
        "team2": t2,
        "venue_name": v,
        "t1_elo": r1,
        "t2_elo": r2,
        "elo_diff": r1 - r2,
        "t1_last5_win_pct": t1_last5,
        "t2_last5_win_pct": t2_last5,
        "t1_last10_win_pct": t1_last10,
        "t2_last10_win_pct": t2_last10,
        "form_diff_10": t1_last10 - t2_last10,
        "h2h_t1_win_pct": h2h_t1,
        "venue_chase_win_pct": v_chase,
        "toss_won_by_t1": toss_win,
        "toss_decision_field": toss_field,
        "target": 1 if w == t1 else 0
    })

    # Update Elo & rolling histories AFTER recording features (zero leakage)
    expected_t1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
    actual_t1 = 1.0 if w == t1 else 0.0
    team_elo[t1] = r1 + K * (actual_t1 - expected_t1)
    team_elo[t2] = r2 + K * ((1.0 - actual_t1) - (1.0 - expected_t1))

    team_results.setdefault(t1, []).append(int(actual_t1))
    team_results.setdefault(t2, []).append(int(1 - actual_t1))
    h2h_results.setdefault((t1, t2), []).append(int(actual_t1))
    h2h_results.setdefault((t2, t1), []).append(int(1 - actual_t1))
    venue_chase.setdefault(v, []).append(1 if w == t2 else 0)

df = pd.DataFrame(records)
print(f"Boosted pre-match dataset ready: {df.shape}")

cat_cols = ["team1", "team2", "venue_name"]
num_cols = [
    "t1_elo", "t2_elo", "elo_diff",
    "t1_last5_win_pct", "t2_last5_win_pct",
    "t1_last10_win_pct", "t2_last10_win_pct", "form_diff_10",
    "h2h_t1_win_pct", "venue_chase_win_pct",
    "toss_won_by_t1", "toss_decision_field"
]
feature_cols = cat_cols + num_cols
X = df[feature_cols]
y = df["target"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["match_id"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

prep_lr = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols),
])
prep_hgb = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", "passthrough", num_cols),
])

candidates = {
    "LogisticRegression (C=0.15)": Pipeline([
        ("prep", prep_lr),
        ("model", LogisticRegression(C=0.15, max_iter=1000, random_state=42)),
    ]),
    "HistGradientBoosting (tuned)": Pipeline([
        ("prep", prep_hgb),
        ("model", HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=30, random_state=42
        )),
    ]),
}

best_name, best_pipe, best_auc = None, None, -1.0
for name, pipe in candidates.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    print(f"[{name}] Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    if auc > best_auc:
        best_name, best_pipe, best_auc = name, pipe, auc

joblib.dump(best_pipe, "src/prematch_predictor.pkl")
print(f"\nSaved BEST model ({best_name}) -> src/prematch_predictor.pkl (ROC-AUC: {best_auc:.4f}) ✅")