import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

engine = create_engine("postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db")

# 1. Load matches (chronological order for leak-free rolling form & H2H)
m_query = """
SELECT
    m.match_id,
    m.match_date,
    v.venue_name,
    t1.team_name AS team1,
    t2.team_name AS team2,
    tw.team_name AS toss_winner,
    w.team_name AS winner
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

# 2. Load deliveries
d_query = """
SELECT
    d.match_id,
    t_bat.team_name AS batting_team,
    d.innings,
    d.over_num,
    d.ball_num,
    d.runs_total,
    d.is_wicket
FROM fact_delivery d
JOIN dim_team t_bat ON d.batting_team_id = t_bat.team_id
JOIN fact_match m ON d.match_id = m.match_id
WHERE m.winner_id IS NOT NULL;
"""
deliv = pd.read_sql(d_query, engine)

# 3. Compute strict PAST-ONLY team_last_5_win_pct, h2h_win_pct, venue_chase_win_pct
team_history = {}
h2h_history = {}
venue_chase_hist = {}

chasing_team_map = (
    deliv[deliv["innings"] == 2].groupby("match_id")["batting_team"].first().to_dict()
)

meta_rows = []
for _, row in matches.iterrows():
    mid = row["match_id"]
    t1, t2, winner, venue, toss_w = row["team1"], row["team2"], row["winner"], row["venue_name"], row["toss_winner"]
    chaser = chasing_team_map.get(mid)
    if not chaser:
        continue
    defender = t2 if chaser == t1 else t1

    # Past-only lookups
    ch_hist = team_history.get(chaser, [])[-5:]
    team_last_5 = float(np.mean(ch_hist)) if ch_hist else 0.5

    pair = tuple(sorted([chaser, defender]))
    past_h2h = h2h_history.get(pair, [])
    h2h_pct = float(np.mean([1 if x == chaser else 0 for x in past_h2h])) if past_h2h else 0.5

    v_hist = venue_chase_hist.get(venue, [])
    v_chase_pct = float(np.mean(v_hist)) if v_hist else 0.5

    meta_rows.append({
        "match_id": mid,
        "venue_name": venue,
        "batting_team": chaser,
        "bowling_team": defender,
        "winner": winner,
        "team_last_5_win_pct": team_last_5,
        "h2h_win_pct": h2h_pct,
        "venue_chase_win_pct": v_chase_pct,
        "toss_won_by_chaser": 1 if toss_w == chaser else 0,
    })

    # Update histories AFTER recording
    team_history.setdefault(t1, []).append(1 if winner == t1 else 0)
    team_history.setdefault(t2, []).append(1 if winner == t2 else 0)
    h2h_history.setdefault(pair, []).append(winner)
    venue_chase_hist.setdefault(venue, []).append(1 if winner == chaser else 0)

meta_df = pd.DataFrame(meta_rows)

# 4. Target & 2nd innings chase state
inn1 = deliv[deliv["innings"] == 1].groupby("match_id")["runs_total"].sum().reset_index()
inn1.rename(columns={"runs_total": "target"}, inplace=True)
inn1["target"] += 1

chase = deliv[deliv["innings"] == 2].merge(inn1, on="match_id", how="inner")
chase = chase.merge(meta_df, on=["match_id", "batting_team"], how="inner")
chase = chase.sort_values(["match_id", "over_num", "ball_num"]).reset_index(drop=True)

chase["current_score"] = chase.groupby("match_id")["runs_total"].cumsum()
chase["wickets_fallen"] = chase.groupby("match_id")["is_wicket"].cumsum()
chase["runs_left"] = (chase["target"] - chase["current_score"]).clip(lower=0)
chase["balls_bowled"] = (chase["over_num"] * 6) + chase["ball_num"]
chase["balls_left"] = (120 - chase["balls_bowled"]).clip(lower=0)
chase["wickets_left"] = (10 - chase["wickets_fallen"]).clip(lower=0)
chase["crr"] = (chase["current_score"] * 6) / chase["balls_bowled"].replace(0, np.nan)
chase["rrr"] = (chase["runs_left"] * 6) / chase["balls_left"].replace(0, np.nan)
chase["result"] = (chase["batting_team"] == chase["winner"]).astype(int)

chase = chase[(chase["balls_left"] > 0) & (chase["balls_bowled"] > 0)].dropna(subset=["crr", "rrr"])

features = [
    "batting_team", "venue_name",
    "runs_left", "balls_left", "wickets_left", "target", "crr", "rrr",
    "team_last_5_win_pct", "h2h_win_pct", "venue_chase_win_pct", "toss_won_by_chaser"
]
X = chase[features]
y = chase["result"]
groups = chase["match_id"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["batting_team", "venue_name"]),
], remainder="passthrough")

pipe = Pipeline([
    ("preprocess", pre),
    ("model", HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)),
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]

print(f"v2 Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"v2 Test ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")

joblib.dump(pipe, "src/win_predictor_v2.pkl")
print("Saved src/win_predictor_v2.pkl ✅")