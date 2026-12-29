import joblib
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

engine = create_engine("postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db")

print("Loading 1st innings deliveries from PostgreSQL...")
df = pd.read_sql(text("""
    SELECT d.match_id,
           t.team_name AS batting_team,
           v.venue_name,
           d.over_num,
           d.ball_num,
           d.runs_total,
           d.is_wicket
    FROM fact_delivery d
    JOIN fact_match m ON d.match_id = m.match_id
    JOIN dim_team t ON d.batting_team_id = t.team_id
    JOIN dim_venue v ON m.venue_id = v.venue_id
    WHERE d.innings = 1
    ORDER BY d.match_id, d.over_num, d.ball_num
"""), engine)

# Compute cumulative state ball-by-ball
df["current_score"] = df.groupby("match_id")["runs_total"].cumsum()
df["wickets_fallen"] = df.groupby("match_id")["is_wicket"].cumsum()
df["balls_bowled"] = (df["over_num"] * 6) + df["ball_num"]
df["balls_left"] = (120 - df["balls_bowled"]).clip(lower=0)
df["wickets_left"] = (10 - df["wickets_fallen"]).clip(lower=0)
df["crr"] = (df["current_score"] * 6) / df["balls_bowled"].clip(lower=1)

# Target: final 1st innings total for each match
final_totals = df.groupby("match_id")["current_score"].max().rename("final_score")
df = df.merge(final_totals, on="match_id")

# Filter to meaningful in-innings states (after 3 overs, before ball 120)
df = df[(df["balls_bowled"] >= 18) & (df["balls_bowled"] < 120)].copy()
print(f"1st Innings dataset ready: {df.shape}")

feature_cols = ["batting_team", "venue_name", "current_score", "balls_left", "wickets_left", "crr"]
X = df[feature_cols]
y = df["final_score"]

# Match-wise split (zero data leakage)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["match_id"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["batting_team", "venue_name"]),
    ("num", "passthrough", ["current_score", "balls_left", "wickets_left", "crr"]),
])

pipe = Pipeline([
    ("prep", preprocessor),
    ("model", HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )),
])

pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"1st Innings Score MAE : {mae:.2f} runs")
print(f"1st Innings Score R²  : {r2:.4f}")

joblib.dump(pipe, "src/innings1_predictor.pkl")
print("Saved src/innings1_predictor.pkl ✅")