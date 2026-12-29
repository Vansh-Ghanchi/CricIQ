import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import DATA_RAW_DIR, get_engine

engine = get_engine()

# 1. Add extras_type column if it doesn't exist
with engine.begin() as conn:
    conn.execute(text("ALTER TABLE fact_delivery ADD COLUMN IF NOT EXISTS extras_type VARCHAR(30);"))
print("Column extras_type ensured on fact_delivery.")

# 2. Load keys + extras_type from balls.csv (align 1-based over -> 0-based over)
balls = pd.read_csv(
    DATA_RAW_DIR / "balls.csv",
    usecols=["match_id", "innings", "over", "ball", "extras_type"],
    low_memory=False,
)
balls["over"] = balls["over"] - 1
balls = balls.dropna(subset=["extras_type"]).drop_duplicates(subset=["match_id", "innings", "over", "ball"])
print(f"Non-null extras_type rows to update: {len(balls)}")

# 3. Upload to a temp staging table & bulk UPDATE fact_delivery
balls.to_sql("tmp_extras_stage", engine, if_exists="replace", index=False, chunksize=10000)

with engine.begin() as conn:
    res = conn.execute(text("""
        UPDATE fact_delivery d
        SET extras_type = s.extras_type
        FROM tmp_extras_stage s
        WHERE d.match_id = s.match_id
          AND d.innings = s.innings
          AND d.over_num = s.over
          AND d.ball_num = s.ball;
    """))
    print(f"Updated rows in fact_delivery: {res.rowcount}")
    conn.execute(text("DROP TABLE IF EXISTS tmp_extras_stage;"))

print("Done! extras_type merged into fact_delivery.")
