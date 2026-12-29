import glob
import json
import os
import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db")

folder = "data/raw/global_t20"
json_files = glob.glob(os.path.join(folder, "*.json"))
print(f"Found {len(json_files)} JSON files in {folder}")

rows = []
for i, fpath in enumerate(json_files, 1):
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        info = data.get("info", {})
        match_id = os.path.splitext(os.path.basename(fpath))[0]
        dates = info.get("dates", [])
        match_date = dates[0] if dates else None
        if not match_date:
            continue

        # Detect league name
        event = info.get("event", {}).get("name", "")
        match_type = info.get("match_type", "")
        if "Big Bash" in event:
            league = "BBL"
        elif "SA20" in event:
            league = "SA20"
        elif "International League" in event or "ILT20" in event:
            league = "ILT20"
        elif match_type == "T20":
            league = "T20I"
        else:
            league = event[:30] or "T20"

        # Aggregate batter & bowler stats per match
        player_stats = {}

        def get_p(name):
            return player_stats.setdefault(name, {
                "runs_scored": 0, "balls_faced": 0,
                "wickets_taken": 0, "runs_conceded": 0, "balls_bowled": 0
            })

        for inning in data.get("innings", []):
            for over in inning.get("overs", []):
                for d in over.get("deliveries", []):
                    batter = d.get("batter")
                    bowler = d.get("bowler")
                    runs = d.get("runs", {})
                    extras = d.get("extras", {})
                    is_wide = "wides" in extras
                    is_noball = "noballs" in extras

                    if batter:
                        b = get_p(batter)
                        b["runs_scored"] += runs.get("batter", 0)
                        if not is_wide:
                            b["balls_faced"] += 1

                    if bowler:
                        bw = get_p(bowler)
                        bw["runs_conceded"] += runs.get("total", 0) - extras.get("byes", 0) - extras.get("legbyes", 0)
                        if not is_wide and not is_noball:
                            bw["balls_bowled"] += 1
                        for w in d.get("wickets", []):
                            if w.get("kind") not in ("run out", "retired hurt", "obstructing the field"):
                                bw["wickets_taken"] += 1

        for pname, st in player_stats.items():
            rows.append({
                "match_id": match_id,
                "match_date": match_date,
                "league": league,
                "player_name": pname,
                **st
            })

    except Exception as e:
        continue

    if i % 500 == 0:
        print(f"Processed {i}/{len(json_files)} files...")

df = pd.DataFrame(rows)
df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
print(f"Total player-match rows extracted: {len(df)}")

with engine.begin() as conn:
    conn.execute(text("TRUNCATE TABLE fact_global_t20_form RESTART IDENTITY;"))

df.to_sql("fact_global_t20_form", engine, if_exists="append", index=False, chunksize=10000)
print("fact_global_t20_form loaded successfully! ✅")