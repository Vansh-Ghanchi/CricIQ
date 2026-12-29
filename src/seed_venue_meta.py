"""Seed verified IPL stadium physical & pitch metadata into dim_venue_meta."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import get_engine

# Verified specs (canonical_venue, home_team, city, straight_m, square_m, altitude_m, soil_type, pitch_nature, notes)
VENUE_META = [
    ("Wankhede Stadium", "Mumbai Indians", "Mumbai", "70–72m", "65–68m", 12, "Red soil", "Batting-friendly / Pace bounce", "True bounce & fast outfield; coastal sea breeze aids early swing."),
    ("M Chinnaswamy Stadium", "Royal Challengers Bengaluru", "Bengaluru", "68–72m", "58–62m", 920, "Red laterite soil", "Flat batting paradise", "Shortest square boundaries + highest IPL altitude (thinner air)."),
    ("Eden Gardens", "Kolkata Knight Riders", "Kolkata", "76–78m", "66–68m", 9, "Black soil", "Balanced / Slows late", "Good batting early; grips and slows for spinners as match progresses."),
    ("MA Chidambaram Stadium", "Chennai Super Kings", "Chennai", "70–78m", "60–66m", 6, "Red/clay dry mix", "Spin-friendly / Dry", "Slows and wears out; rewards cutters, grip, and spin control."),
    ("Narendra Modi Stadium", "Gujarat Titans", "Ahmedabad", "75–80m", "68–72m", 84, "Red & black soil strips", "Balanced (strip-dependent)", "Red soil offers bounce & pace; black soil plays slower & lower."),
    ("Arun Jaitley Stadium", "Delhi Capitals", "Delhi", "68m", "60–65m", 216, "Black soil", "Short boundaries / Slow turn", "Early powerplay value + short square hit; spinners enter mid-overs."),
    ("Rajiv Gandhi International Stadium", "Sunrisers Hyderabad", "Hyderabad", "72–74m", "67–68m", 542, "Flat hard clay", "Batting-friendly / Fast outfield", "True bounce rewards stroke-play; late grip for spinners."),
    ("Sawai Mansingh Stadium", "Rajasthan Royals", "Jaipur", "76–78m", "67–70m", 431, "Balanced clay", "Balanced / Large straight", "Long straight boundaries; slows slightly in middle/death overs."),
    ("Maharaja Yadavindra Singh International Cricket Stadium", "Punjab Kings", "Mullanpur", "74m", "67–69m", 321, "Sporting surface", "Sporting / Early seam", "New-ball movement early before settling into true batting track."),
    ("Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium", "Lucknow Super Giants", "Lucknow", "74–76m", "70–72m", 123, "Black & red soil strips", "Bowler-friendly (black soil)", "Longest square/straight mix; black soil keeps scoring controlled."),
    ("Himachal Pradesh Cricket Association Stadium", "Punjab Kings", "Dharamsala", "72m", "67m", 1457, "Bermuda grass", "Fast, bouncy & swing", "High altitude & cool air give seam/swing early and rapid carry."),
    ("IS Bindra Stadium, Mohali", "Punjab Kings", "Mohali", "72–74m", "66–68m", 316, "Sporting clay", "Pace & bounce", "Historically rewards fast bowlers early and chases under dew."),
    ("Barsapara Cricket Stadium", "Rajasthan Royals", "Guwahati", None, None, 55, "Balanced", "Alternate RR home", "Secondary home venue for Rajasthan Royals."),
    ("Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium", "Delhi Capitals", "Visakhapatnam", None, None, 45, "Balanced", "Alternate DC home", "Secondary home venue used by Delhi Capitals."),
]


def main():
    engine = get_engine()
    df = pd.DataFrame(VENUE_META, columns=[
        "canonical_venue", "home_team", "city", "straight_m", "square_m",
        "altitude_m", "soil_type", "pitch_nature", "notes",
    ])
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS dim_venue_meta (
                canonical_venue VARCHAR(150) PRIMARY KEY,
                home_team VARCHAR(100),
                city VARCHAR(100),
                straight_m VARCHAR(30),
                square_m VARCHAR(30),
                altitude_m INT,
                soil_type VARCHAR(60),
                pitch_nature VARCHAR(80),
                notes VARCHAR(250)
            );
        """))
        conn.execute(text("TRUNCATE TABLE dim_venue_meta;"))
    df.to_sql("dim_venue_meta", engine, if_exists="append", index=False)
    print(f"Seeded dim_venue_meta with {len(df)} verified venues.")


if __name__ == "__main__":
    main()
