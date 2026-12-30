import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import DATA_RAW_DIR, canonical_venue, get_engine

engine = get_engine()

# 1. Load Raw CSVs
matches = pd.read_csv(DATA_RAW_DIR / "ipl_matches_clean.csv")
match_meta = pd.read_csv(DATA_RAW_DIR / "matches.csv", usecols=["match_id", "stage", "method"])
matches = matches.merge(match_meta, on="match_id", how="left")
deliveries = pd.read_csv(DATA_RAW_DIR / "ipl_deliveries_clean.csv")
print(f"Loaded Matches: {matches.shape} | Deliveries: {deliveries.shape}")

# 2. Clean & Standardize
matches["city"] = matches["city"].fillna("Unknown").str.strip()
matches["date"] = pd.to_datetime(matches["date"]).dt.date
# Derive season from match_date year to prevent Cricsheet "2007/08"->"2007" / "2009/10"->"2009" truncation
matches["season"] = pd.to_datetime(matches["date"]).dt.year.astype(str)
matches["venue"] = matches["venue"].astype(str).str.strip().apply(canonical_venue)
for col in ["team1", "team2", "toss_winner", "winner", "player_of_match"]:
    matches[col] = matches[col].str.strip()
for col in ["batting_team", "batter", "bowler", "non_striker", "wicket_player_out"]:
    deliveries[col] = deliveries[col].str.strip()

# 3. Build Dimension DataFrames
teams = pd.concat([
    matches["team1"], matches["team2"], matches["toss_winner"],
    matches["winner"], deliveries["batting_team"],
]).dropna().unique()
dim_team = pd.DataFrame({"team_name": sorted(teams)})

dim_venue = (
    matches.sort_values(["date", "match_id"], ascending=[False, False])[["venue", "city"]]
    .dropna(subset=["venue"])
    .drop_duplicates(subset=["venue"])
    .rename(columns={"venue": "venue_name"})
    .sort_values("venue_name")
    .reset_index(drop=True)
)

players = pd.concat([
    matches["player_of_match"],
    deliveries["batter"],
    deliveries["bowler"],
    deliveries["non_striker"],
    deliveries["wicket_player_out"],
]).dropna().unique()
dim_player = pd.DataFrame({"player_name": sorted(players)})

# 4. Load Dimensions into PostgreSQL
with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE fact_delivery, fact_match, dim_player, dim_venue, dim_team RESTART IDENTITY CASCADE;"))

dim_team.to_sql("dim_team", engine, if_exists="append", index=False)
dim_venue.to_sql("dim_venue", engine, if_exists="append", index=False)
dim_player.to_sql("dim_player", engine, if_exists="append", index=False)
print("Dimensions loaded!")

team_map = pd.read_sql(text("SELECT team_id, team_name FROM dim_team"), engine).set_index("team_name")["team_id"].to_dict()
venue_map = pd.read_sql(text("SELECT venue_id, venue_name FROM dim_venue"), engine).set_index("venue_name")["venue_id"].to_dict()
player_map = pd.read_sql(text("SELECT player_id, player_name FROM dim_player"), engine).set_index("player_name")["player_id"].to_dict()

# 5. Prepare & Load fact_match
fact_match = pd.DataFrame({
    "match_id": matches["match_id"],
    "match_date": matches["date"],
    "season": matches["season"].astype(str),
    "venue_id": matches["venue"].map(venue_map),
    "team1_id": matches["team1"].map(team_map),
    "team2_id": matches["team2"].map(team_map),
    "toss_winner_id": matches["toss_winner"].map(team_map),
    "toss_decision": matches["toss_decision"],
    "winner_id": matches["winner"].map(team_map),
    "result_type": matches["result_type"],
    "result_margin": matches["result_margin"],
    "player_of_match_id": matches["player_of_match"].map(player_map),
    "stage": matches["stage"],
    "method": matches["method"],
})
fact_match.to_sql("fact_match", engine, if_exists="append", index=False)
print(f"fact_match loaded: {len(fact_match)} rows")

# 6. Prepare & Load fact_delivery (retired hurt is not a dismissal per Laws of Cricket)
is_wkt = deliveries["wicket"].fillna(0).astype(int)
is_wkt = is_wkt.where(deliveries["wicket_kind"] != "retired hurt", 0)
fact_delivery = pd.DataFrame({
    "match_id": deliveries["match_id"],
    "innings": deliveries["innings"],
    "batting_team_id": deliveries["batting_team"].map(team_map),
    "over_num": deliveries["over"],
    "ball_num": deliveries["ball"],
    "batter_id": deliveries["batter"].map(player_map),
    "bowler_id": deliveries["bowler"].map(player_map),
    "non_striker_id": deliveries["non_striker"].map(player_map),
    "runs_batter": deliveries["runs_batter"].fillna(0).astype(int),
    "runs_extras": deliveries["runs_extras"].fillna(0).astype(int),
    "runs_total": deliveries["runs_total"].fillna(0).astype(int),
    "is_wicket": is_wkt,
    "player_out_id": deliveries["wicket_player_out"].map(player_map),
    "wicket_kind": deliveries["wicket_kind"],
})
fact_delivery.to_sql("fact_delivery", engine, if_exists="append", index=False, chunksize=25000, method="multi")
print(f"fact_delivery loaded: {len(fact_delivery)} rows")

# 7. Populate fact_match.winner_id for Super Over ties from final Super Over pair (boundary-count tiebreaker)
so_inns = pd.read_sql(text("""
    SELECT d.match_id, d.innings, d.batting_team_id,
           SUM(d.runs_total) AS runs,
           COUNT(*) FILTER (WHERE d.runs_batter IN (4, 6)) AS boundaries
    FROM fact_match m
    JOIN fact_delivery d ON m.match_id = d.match_id
    WHERE m.result_type = 'tie'
    GROUP BY d.match_id, d.innings, d.batting_team_id
    ORDER BY d.match_id, d.innings
"""), engine)
with engine.begin() as conn:
    for mid, g in so_inns.groupby("match_id"):
        max_inn = g["innings"].max()
        pair = g[g["innings"].isin([max_inn - 1, max_inn])].sort_values("innings")
        if len(pair) != 2:
            continue
        r1, r2 = pair.iloc[0], pair.iloc[1]
        if r1["runs"] > r2["runs"]:
            win_tid = int(r1["batting_team_id"])
        elif r2["runs"] > r1["runs"]:
            win_tid = int(r2["batting_team_id"])
        else:
            win_tid = int(g.groupby("batting_team_id")["boundaries"].sum().idxmax())
        conn.execute(
            text("UPDATE fact_match SET winner_id = :tid WHERE match_id = :mid AND result_type = 'tie'"),
            {"tid": win_tid, "mid": int(mid)},
        )
print(f"Populated Super Over winners for {so_inns['match_id'].nunique()} tied matches.")

# 8. Refresh materialized views & update planner statistics
try:
    from src.db_maintenance import refresh_materialized_views, vacuum_analyze
    refresh_materialized_views(engine)
    vacuum_analyze(engine)
except Exception as exc:
    print(f"Note: run `python src/db_maintenance.py` after loading extras_type ({exc})")
