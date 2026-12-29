import pandas as pd
from sqlalchemy import create_engine, text

# 1. PostgreSQL Connection (apna password replace karna)
DB_USER = "criciq_user"
DB_PASS = "criciq_pass"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "criciq_db"

engine = create_engine(f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

# 2. Load Raw CSVs
matches = pd.read_csv("data/raw/ipl_matches_clean.csv")
deliveries = pd.read_csv("data/raw/ipl_deliveries_clean.csv")

print(f"Loaded Matches: {matches.shape} | Deliveries: {deliveries.shape}")

# 3. Clean & Standardize
matches["city"] = matches["city"].fillna("Unknown")
matches["date"] = pd.to_datetime(matches["date"]).dt.date

# 4. Build Dimension DataFrames
# Teams
teams = pd.concat([
    matches["team1"], matches["team2"], matches["toss_winner"],
    matches["winner"], deliveries["batting_team"]
]).dropna().str.strip().unique()
dim_team = pd.DataFrame({"team_name": sorted(teams)})

# Venues
dim_venue = (
    matches[["venue", "city"]]
    .dropna(subset=["venue"])
    .drop_duplicates(subset=["venue"])
    .rename(columns={"venue": "venue_name"})
    .sort_values("venue_name")
    .reset_index(drop=True)
)

# Players
players = pd.concat([
    matches["player_of_match"],
    deliveries["batter"],
    deliveries["bowler"],
    deliveries["non_striker"],
    deliveries["wicket_player_out"]
]).dropna().str.strip().unique()
dim_player = pd.DataFrame({"player_name": sorted(players)})

# 5. Load Dimensions into PostgreSQL
with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE fact_delivery, fact_match, dim_player, dim_venue, dim_team RESTART IDENTITY CASCADE;"))

dim_team.to_sql("dim_team", engine, if_exists="append", index=False)
dim_venue.to_sql("dim_venue", engine, if_exists="append", index=False)
dim_player.to_sql("dim_player", engine, if_exists="append", index=False)
print("Dimensions loaded!")

# Fetch generated IDs for FK mapping
team_map = pd.read_sql("SELECT team_id, team_name FROM dim_team", engine).set_index("team_name")["team_id"].to_dict()
venue_map = pd.read_sql("SELECT venue_id, venue_name FROM dim_venue", engine).set_index("venue_name")["venue_id"].to_dict()
player_map = pd.read_sql("SELECT player_id, player_name FROM dim_player", engine).set_index("player_name")["player_id"].to_dict()

# 6. Prepare & Load fact_match
fact_match = pd.DataFrame({
    "match_id": matches["match_id"],
    "match_date": matches["date"],
    "season": matches["season"].astype(str),
    "venue_id": matches["venue"].map(venue_map),
    "team1_id": matches["team1"].str.strip().map(team_map),
    "team2_id": matches["team2"].str.strip().map(team_map),
    "toss_winner_id": matches["toss_winner"].str.strip().map(team_map),
    "toss_decision": matches["toss_decision"],
    "winner_id": matches["winner"].str.strip().map(team_map),
    "result_type": matches["result_type"],
    "result_margin": matches["result_margin"],
    "player_of_match_id": matches["player_of_match"].str.strip().map(player_map),
})
fact_match.to_sql("fact_match", engine, if_exists="append", index=False)
print(f"fact_match loaded: {len(fact_match)} rows")

# 7. Prepare & Load fact_delivery (in chunks for fast performance)
fact_delivery = pd.DataFrame({
    "match_id": deliveries["match_id"],
    "innings": deliveries["innings"],
    "batting_team_id": deliveries["batting_team"].str.strip().map(team_map),
    "over_num": deliveries["over"],
    "ball_num": deliveries["ball"],
    "batter_id": deliveries["batter"].str.strip().map(player_map),
    "bowler_id": deliveries["bowler"].str.strip().map(player_map),
    "non_striker_id": deliveries["non_striker"].str.strip().map(player_map),
    "runs_batter": deliveries["runs_batter"].fillna(0).astype(int),
    "runs_extras": deliveries["runs_extras"].fillna(0).astype(int),
    "runs_total": deliveries["runs_total"].fillna(0).astype(int),
    "is_wicket": deliveries["wicket"].fillna(0).astype(int),
    "player_out_id": deliveries["wicket_player_out"].str.strip().map(player_map),
    "wicket_kind": deliveries["wicket_kind"],
})
fact_delivery.to_sql("fact_delivery", engine, if_exists="append", index=False, chunksize=25000, method="multi")
print(f"fact_delivery loaded: {len(fact_delivery)} rows ✅")