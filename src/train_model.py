"""Legacy v1 chase win predictor (superseded by src/train_model_v2.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import MODELS_DIR, canonical_venue, get_engine

engine = get_engine()

query = """
SELECT
    d.match_id,
    m.season,
    v.venue_name,
    t_bat.team_name AS batting_team,
    t_win.team_name AS winner,
    d.innings,
    d.over_num,
    d.ball_num,
    d.runs_total,
    d.is_wicket,
    d.extras_type
FROM fact_delivery d
JOIN fact_match m ON d.match_id = m.match_id
JOIN dim_venue v ON m.venue_id = v.venue_id
JOIN dim_team t_bat ON d.batting_team_id = t_bat.team_id
LEFT JOIN dim_team t_win ON m.winner_id = t_win.team_id
WHERE m.winner_id IS NOT NULL
  AND d.innings IN (1, 2);
"""
df = pd.read_sql(query, engine)
df["venue_name"] = df["venue_name"].apply(canonical_venue)
print(f"Loaded {len(df)} deliveries from PostgreSQL")

# Target score (1st innings total + 1)
inn1 = df[df["innings"] == 1].groupby("match_id")["runs_total"].sum().reset_index()
inn1 = inn1.rename(columns={"runs_total": "target"})
inn1["target"] += 1

# 2nd Innings (Chase) features using official legal balls
chase = df[df["innings"] == 2].merge(inn1, on="match_id", how="inner")
chase = chase.sort_values(["match_id", "over_num", "ball_num"]).reset_index(drop=True)

extras_str = chase["extras_type"].fillna("")
chase["is_legal_ball"] = (~(extras_str.str.contains("wides") | extras_str.str.contains("noballs"))).astype(int)
chase["current_score"] = chase.groupby("match_id")["runs_total"].cumsum()
chase["wickets_fallen"] = chase.groupby("match_id")["is_wicket"].cumsum()
chase["runs_left"] = (chase["target"] - chase["current_score"]).clip(lower=0)
chase["balls_bowled"] = chase.groupby("match_id")["is_legal_ball"].cumsum()
chase["balls_left"] = (120 - chase["balls_bowled"]).clip(lower=0)
chase["wickets_left"] = (10 - chase["wickets_fallen"]).clip(lower=0)

chase["crr"] = (chase["current_score"] * 6) / chase["balls_bowled"].replace(0, np.nan)
chase["rrr"] = (chase["runs_left"] * 6) / chase["balls_left"].replace(0, np.nan)
chase["result"] = (chase["batting_team"] == chase["winner"]).astype(int)

chase = chase[(chase["balls_left"] > 0) & (chase["balls_bowled"] > 0)].dropna(subset=["crr", "rrr"])

features = ["batting_team", "venue_name", "runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]
X = chase[features]
y = chase["result"]
groups = chase["match_id"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["batting_team", "venue_name"]),
    ("num", StandardScaler(), ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]),
])

pipe = Pipeline([
    ("preprocess", pre),
    ("model", LogisticRegression(max_iter=1000)),
])

pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
y_pred = pipe.predict(X.iloc[test_idx])
y_prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]

print(f"Test Accuracy: {accuracy_score(y.iloc[test_idx], y_pred):.4f}")
print(f"Test ROC-AUC : {roc_auc_score(y.iloc[test_idx], y_prob):.4f}")

out_path = MODELS_DIR / "win_predictor.pkl"
joblib.dump(pipe, out_path)
print(f"Model saved to {out_path}")
