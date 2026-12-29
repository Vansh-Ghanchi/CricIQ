import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from src.config import MODELS_DIR, canonical_venue, get_engine, save_model_metrics

engine = get_engine()

print("Loading 1st innings deliveries from PostgreSQL...")
df = pd.read_sql(text("""
    SELECT d.match_id,
           m.match_date,
           m.season,
           t.team_name AS batting_team,
           v.venue_name,
           d.over_num,
           d.ball_num,
           d.runs_total,
           d.is_wicket,
           d.extras_type
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    JOIN dim_team t ON d.batting_team_id = t.team_id
    JOIN dim_venue v ON m.venue_id = v.venue_id
    WHERE d.innings = 1
    ORDER BY d.match_id, d.over_num, d.ball_num
"""), engine)

df["venue_name"] = df["venue_name"].apply(canonical_venue)
df["season_yr"] = df["season"].astype(str).str[:4].astype(int)

ext = df["extras_type"].fillna("")
df["is_legal_ball"] = (~(ext.str.contains("wides") | ext.str.contains("noballs"))).astype(int)
df["current_score"] = df.groupby("match_id")["runs_total"].cumsum()
df["wickets_fallen"] = df.groupby("match_id")["is_wicket"].cumsum()
df["balls_bowled"] = df.groupby("match_id")["is_legal_ball"].cumsum()
df["balls_left"] = (120 - df["balls_bowled"]).clip(lower=0)
df["wickets_left"] = (10 - df["wickets_fallen"]).clip(lower=0)
df["crr"] = (df["current_score"] * 6) / df["balls_bowled"].clip(lower=1)

# Phase, last-12-ball momentum, and active partnership
df["phase"] = np.where(df["over_num"] <= 5, 0, np.where(df["over_num"] <= 14, 1, 2))
df["last_12_runs"] = df.groupby("match_id")["runs_total"].transform(lambda s: s.rolling(12, min_periods=1).sum())
df["last_12_wkts"] = df.groupby("match_id")["is_wicket"].transform(lambda s: s.rolling(12, min_periods=1).sum())
wkt_stint = df.groupby("match_id")["is_wicket"].shift(1, fill_value=0).groupby(df["match_id"]).cumsum()
df["partnership_runs"] = np.where(
    df["is_wicket"] == 1,
    0,
    df.groupby(["match_id", wkt_stint])["runs_total"].cumsum(),
)

match_summary = df.groupby("match_id").agg(
    final_score=("current_score", "max"),
    max_balls=("balls_bowled", "max"),
    max_wkts=("wickets_fallen", "max"),
)
valid_mids = match_summary[(match_summary["max_balls"] >= 114) | (match_summary["max_wkts"] == 10)]
print(f"Excluded {len(match_summary) - len(valid_mids)} shortened/abandoned 1st innings")
df = df.merge(valid_mids[["final_score"]], on="match_id", how="inner")

df = df[(df["balls_bowled"] >= 18) & (df["balls_bowled"] < 120)].copy().reset_index(drop=True)
print(f"1st Innings Phase 2 dataset ready: {df.shape}")

cat_cols = ["batting_team", "venue_name"]
num_cols = [
    "current_score", "balls_left", "wickets_left", "crr",
    "phase", "last_12_runs", "last_12_wkts", "partnership_runs",
]
X = df[cat_cols + num_cols]
y = df["final_score"].values


def build_pipe() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_depth=6, random_state=42
        )),
    ])


# 4-season expanding-window Time-Split CV (2023, 2024, 2025, 2026)
cv_years = [yr for yr in [2023, 2024, 2025, 2026] if (df["season_yr"] == yr).sum() > 0]
cv_maes, cv_r2s = [], []
for yr in cv_years:
    tr = df["season_yr"] < yr
    te = df["season_yr"] == yr
    m = build_pipe()
    m.fit(X[tr], y[tr])
    preds = m.predict(X[te])
    mae_y = float(mean_absolute_error(y[te], preds))
    r2_y = float(r2_score(y[te], preds))
    cv_maes.append(mae_y)
    cv_r2s.append(r2_y)
    print(f"  CV Year {yr}: MAE={mae_y:.2f} | R2={r2_y:.4f}")

cv_mae = float(np.mean(cv_maes))
cv_r2 = float(np.mean(cv_r2s))
print(f"1st Innings 4-Yr CV Avg MAE: {cv_mae:.2f} runs | R2: {cv_r2:.4f}")

# Match-wise GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["match_id"]))
gm = build_pipe()
gm.fit(X.iloc[train_idx], y[train_idx])
g_preds = gm.predict(X.iloc[test_idx])
g_mae = float(mean_absolute_error(y[test_idx], g_preds))
g_r2 = float(r2_score(y[test_idx], g_preds))
print(f"1st Innings Group-Split MAE: {g_mae:.2f} runs | R2: {g_r2:.4f}")

# Refit final model on all valid historical 1st innings for live predictions
final_pipe = build_pipe()
final_pipe.fit(X, y)

out_path = MODELS_DIR / "innings1_predictor.pkl"
joblib.dump(final_pipe, out_path)
save_model_metrics("innings1", {
    "algorithm": "HistGradientBoostingRegressor",
    "features": "Score state + Venue + Phase + Momentum (12b) + Partnership",
    "mae": round(g_mae, 2),
    "r2": round(g_r2, 4),
    "cv_time_mae": round(cv_mae, 2),
    "cv_time_r2": round(cv_r2, 4),
})
print(f"Saved {out_path}")
