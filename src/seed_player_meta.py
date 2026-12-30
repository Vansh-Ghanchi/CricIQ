"""Seed verified Pace vs Spin bowling metadata (dim_player_meta) for major & active IPL bowlers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import get_engine

# Format: (db_player_name, bowling_type ['Pace' | 'Spin'], bowling_style)
# Covers high-volume all-time & active IPL 2027 bowlers/all-rounders with indisputable styles.
PLAYER_META = [
    # --- Pace (Active & All-Time Major IPL Bowlers) ---
    ("B Kumar", "Pace", "Right-arm fast-medium"),
    ("JJ Bumrah", "Pace", "Right-arm fast"),
    ("Sandeep Sharma", "Pace", "Right-arm medium"),
    ("Mohammed Shami", "Pace", "Right-arm fast"),
    ("TA Boult", "Pace", "Left-arm fast-medium"),
    ("Mohammed Siraj", "Pace", "Right-arm fast"),
    ("HV Patel", "Pace", "Right-arm medium-fast"),
    ("JD Unadkat", "Pace", "Left-arm medium-fast"),
    ("K Rabada", "Pace", "Right-arm fast"),
    ("SN Thakur", "Pace", "Right-arm medium-fast"),
    ("DL Chahar", "Pace", "Right-arm medium-fast"),
    ("Arshdeep Singh", "Pace", "Left-arm medium-fast"),
    ("PJ Cummins", "Pace", "Right-arm fast"),
    ("HH Pandya", "Pace", "Right-arm medium-fast"),
    ("Avesh Khan", "Pace", "Right-arm fast-medium"),
    ("M Prasidh Krishna", "Pace", "Right-arm fast"),
    ("KK Ahmed", "Pace", "Left-arm medium-fast"),
    ("JC Archer", "Pace", "Right-arm fast"),
    ("T Natarajan", "Pace", "Left-arm medium-fast"),
    ("SM Curran", "Pace", "Left-arm medium-fast"),
    ("JO Holder", "Pace", "Right-arm medium-fast"),
    ("JR Hazlewood", "Pace", "Right-arm fast-medium"),
    ("TU Deshpande", "Pace", "Right-arm medium-fast"),
    ("A Nortje", "Pace", "Right-arm fast"),
    ("MP Stoinis", "Pace", "Right-arm medium"),
    ("VG Arora", "Pace", "Right-arm fast-medium"),
    ("Yash Dayal", "Pace", "Left-arm medium-fast"),
    ("Mukesh Kumar", "Pace", "Right-arm medium-fast"),
    ("M Pathirana", "Pace", "Right-arm fast"),
    ("Kartik Tyagi", "Pace", "Right-arm fast"),
    ("BA Stokes", "Pace", "Right-arm fast-medium"),
    ("Harshit Rana", "Pace", "Right-arm fast-medium"),
    ("Mohsin Khan", "Pace", "Left-arm fast-medium"),
    ("L Ngidi", "Pace", "Right-arm fast-medium"),
    ("C Green", "Pace", "Right-arm fast-medium"),
    ("Vijaykumar Vyshak", "Pace", "Right-arm medium"),
    ("Rasikh Salam", "Pace", "Right-arm fast-medium"),
    ("E Malinga", "Pace", "Right-arm fast-medium"),
    ("A Kamboj", "Pace", "Right-arm medium-fast"),
    ("Mukesh Choudhary", "Pace", "Left-arm medium-fast"),
    ("Yash Thakur", "Pace", "Right-arm medium-fast"),
    ("PVD Chameera", "Pace", "Right-arm fast"),
    ("Arshad Khan", "Pace", "Left-arm medium-fast"),
    ("NT Ellis", "Pace", "Right-arm fast-medium"),
    ("N Burger", "Pace", "Left-arm fast"),
    ("R Shepherd", "Pace", "Right-arm fast-medium"),
    ("Azmatullah Omarzai", "Pace", "Right-arm medium-fast"),
    ("Nithish Kumar Reddy", "Pace", "Right-arm medium"),
    ("KA Jamieson", "Pace", "Right-arm fast-medium"),
    ("Akash Deep", "Pace", "Right-arm fast-medium"),
    ("XC Bartlett", "Pace", "Right-arm fast-medium"),
    ("Akash Singh", "Pace", "Left-arm medium-fast"),
    ("TK Curran", "Pace", "Right-arm fast-medium"),
    ("SH Johnson", "Pace", "Left-arm fast"),
    ("MP Yadav", "Pace", "Right-arm fast"),
    ("J Overton", "Pace", "Right-arm fast"),
    ("N Thushara", "Pace", "Right-arm fast-medium"),
    ("Ashwani Kumar", "Pace", "Left-arm medium-fast"),
    ("C Bosch", "Pace", "Right-arm fast-medium"),
    ("S Dube", "Pace", "Right-arm medium"),
    ("Gurjapneet Singh", "Pace", "Left-arm medium-fast"),
    ("JA Duffy", "Pace", "Right-arm fast-medium"),
    ("Yudhvir Singh", "Pace", "Right-arm fast-medium"),
    ("Arjun Tendulkar", "Pace", "Left-arm medium-fast"),
    ("VR Iyer", "Pace", "Right-arm medium"),
    ("RJ Gleeson", "Pace", "Right-arm fast-medium"),
    ("Ramandeep Singh", "Pace", "Right-arm medium"),
    ("Prince Yadav", "Pace", "Right-arm fast-medium"),
    ("Sakib Hussain", "Pace", "Right-arm medium-fast"),
    ("Ashok Sharma", "Pace", "Right-arm fast-medium"),
    ("Abhinandan Singh", "Pace", "Right-arm medium-fast"),
    ("Auqib Nabi", "Pace", "Right-arm medium-fast"),
    ("SS Mishra", "Pace", "Left-arm medium-fast"),
    ("M Tiwari", "Pace", "Right-arm medium"),
    ("BJ Dwarshuis", "Pace", "Left-arm fast-medium"),
    ("S Joseph", "Pace", "Right-arm fast"),
    # Historical IPL high-volume pace icons (keeps venue Pace/Spin shares accurate across 2008-2026)
    ("SL Malinga", "Pace", "Right-arm fast"),
    ("DJ Bravo", "Pace", "Right-arm medium-fast"),
    ("UT Yadav", "Pace", "Right-arm fast"),
    ("I Sharma", "Pace", "Right-arm fast-medium"),
    ("DW Steyn", "Pace", "Right-arm fast"),
    ("M Morkel", "Pace", "Right-arm fast"),
    ("MM Sharma", "Pace", "Right-arm medium-fast"),
    ("Z Khan", "Pace", "Left-arm fast-medium"),
    ("SR Watson", "Pace", "Right-arm fast-medium"),
    ("AD Russell", "Pace", "Right-arm fast-medium"),
    ("P Kumar", "Pace", "Right-arm medium"),
    ("IK Pathan", "Pace", "Left-arm medium-fast"),
    ("AB Dinda", "Pace", "Right-arm fast-medium"),
    ("A Nehra", "Pace", "Left-arm medium-fast"),
    ("RP Singh", "Pace", "Left-arm fast-medium"),
    ("DS Kulkarni", "Pace", "Right-arm medium-fast"),
    ("CH Morris", "Pace", "Right-arm fast-medium"),
    ("JH Kallis", "Pace", "Right-arm fast-medium"),
    ("KA Pollard", "Pace", "Right-arm medium-fast"),
    ("MA Starc", "Pace", "Left-arm fast"),
    ("TG Southee", "Pace", "Right-arm medium-fast"),
    ("L Balaji", "Pace", "Right-arm medium-fast"),
    ("R Vinay Kumar", "Pace", "Right-arm medium-fast"),
    ("MM Patel", "Pace", "Right-arm medium-fast"),
    ("JA Morkel", "Pace", "Right-arm medium-fast"),
    ("S Sreesanth", "Pace", "Right-arm fast-medium"),
    ("B Lee", "Pace", "Right-arm fast"),
    ("MG Johnson", "Pace", "Left-arm fast"),

    # --- Spin (Active & All-Time Major IPL Bowlers) ---
    ("SP Narine", "Spin", "Right-arm off-spin"),
    ("RA Jadeja", "Spin", "Left-arm orthodox"),
    ("YS Chahal", "Spin", "Right-arm leg-spin"),
    ("AR Patel", "Spin", "Left-arm orthodox"),
    ("Rashid Khan", "Spin", "Right-arm leg-spin"),
    ("KH Pandya", "Spin", "Left-arm orthodox"),
    ("Kuldeep Yadav", "Spin", "Left-arm wrist-spin"),
    ("CV Varun", "Spin", "Right-arm leg-spin"),
    ("Ravi Bishnoi", "Spin", "Right-arm leg-spin"),
    ("RD Chahar", "Spin", "Right-arm leg-spin"),
    ("Washington Sundar", "Spin", "Right-arm off-spin"),
    ("Noor Ahmad", "Spin", "Left-arm wrist-spin"),
    ("S Gopal", "Spin", "Right-arm leg-spin"),
    ("Harpreet Brar", "Spin", "Left-arm orthodox"),
    ("R Tewatia", "Spin", "Right-arm leg-spin"),
    ("Suyash Sharma", "Spin", "Right-arm leg-spin"),
    ("MJ Santner", "Spin", "Left-arm orthodox"),
    ("Shahbaz Ahmed", "Spin", "Left-arm orthodox"),
    ("DS Rathi", "Spin", "Right-arm leg-spin"),
    ("R Sai Kishore", "Spin", "Left-arm orthodox"),
    ("J Yadav", "Spin", "Right-arm off-spin"),
    ("Abhishek Sharma", "Spin", "Left-arm orthodox"),
    ("AS Roy", "Spin", "Left-arm orthodox"),
    ("R Parag", "Spin", "Right-arm leg-spin / off-spin"),
    ("V Nigam", "Spin", "Right-arm leg-spin"),
    ("Zeeshan Ansari", "Spin", "Right-arm leg-spin"),
    ("WG Jacks", "Spin", "Right-arm off-spin"),
    ("Harsh Dubey", "Spin", "Left-arm orthodox"),
    ("M Siddharth", "Spin", "Left-arm orthodox"),
    ("AJ Hosein", "Spin", "Left-arm orthodox"),
    ("MJ Suthar", "Spin", "Left-arm orthodox"),
    ("N Rana", "Spin", "Right-arm off-spin"),
    ("AK Markram", "Spin", "Right-arm off-spin"),
    ("PH Solanki", "Spin", "Right-arm leg-spin"),
    ("Raghu Sharma", "Spin", "Right-arm leg-spin"),
    # Historical IPL high-volume spin icons
    ("PP Chawla", "Spin", "Right-arm leg-spin"),
    ("R Ashwin", "Spin", "Right-arm off-spin"),
    ("A Mishra", "Spin", "Right-arm leg-spin"),
    ("Harbhajan Singh", "Spin", "Right-arm off-spin"),
    ("Imran Tahir", "Spin", "Right-arm leg-spin"),
    ("SK Warne", "Spin", "Right-arm leg-spin"),
    ("M Muralitharan", "Spin", "Right-arm off-spin"),
    ("PP Ojha", "Spin", "Left-arm orthodox"),
    ("SB Jakati", "Spin", "Left-arm orthodox"),
    ("YK Pathan", "Spin", "Right-arm off-spin"),
    ("A Kumble", "Spin", "Right-arm leg-spin"),
    ("KV Sharma", "Spin", "Right-arm leg-spin"),
    ("P Negi", "Spin", "Left-arm orthodox"),
    ("M Ashwin", "Spin", "Right-arm leg-spin"),
    ("J Suchith", "Spin", "Left-arm orthodox"),
    ("SK Raina", "Spin", "Right-arm off-spin"),
    ("JP Duminy", "Spin", "Right-arm off-spin"),
    ("GJ Maxwell", "Spin", "Right-arm off-spin"),
    ("MM Ali", "Spin", "Right-arm off-spin"),
    ("M Theekshana", "Spin", "Right-arm off-spin"),
    ("PWH de Silva", "Spin", "Right-arm leg-spin"),
    ("K Gowtham", "Spin", "Right-arm off-spin"),
    ("M Markande", "Spin", "Right-arm leg-spin"),
    ("R Sharma", "Spin", "Right-arm leg-spin"),
    ("S Nadeem", "Spin", "Left-arm orthodox"),
    ("A Zampa", "Spin", "Right-arm leg-spin"),
    ("Mujeeb Ur Rahman", "Spin", "Right-arm off-spin"),
]


def main():
    engine = get_engine()
    db_players = set(pd.read_sql(text("SELECT player_name FROM dim_player"), engine)["player_name"].tolist())

    rows = []
    missing = []
    for pname, btype, bstyle in PLAYER_META:
        if pname in db_players:
            rows.append({"player_name": pname, "bowling_type": btype, "bowling_style": bstyle})
        else:
            missing.append(pname)

    df = pd.DataFrame(rows).drop_duplicates(subset=["player_name"])
    print(f"Verified dim_player_meta rows: {len(df)} | Missing in dim_player: {missing}")

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS dim_player_meta (
                player_name VARCHAR(100) PRIMARY KEY REFERENCES dim_player(player_name) ON UPDATE CASCADE ON DELETE CASCADE,
                bowling_type VARCHAR(10) NOT NULL CHECK (bowling_type IN ('Pace', 'Spin')),
                bowling_style VARCHAR(50)
            );
        """))
        conn.execute(text("TRUNCATE TABLE dim_player_meta;"))
    df.to_sql("dim_player_meta", engine, if_exists="append", index=False)

    # Report coverage of all regulation IPL deliveries
    cov = pd.read_sql(text("""
        SELECT
            COUNT(*) AS total_balls,
            COUNT(pm.player_name) AS tagged_balls,
            ROUND(COUNT(pm.player_name)::NUMERIC * 100.0 / NULLIF(COUNT(*), 0), 1) AS pct_covered
        FROM fact_delivery d
        JOIN dim_player p ON d.bowler_id = p.player_id
        LEFT JOIN dim_player_meta pm ON p.player_name = pm.player_name
        WHERE d.innings IN (1, 2)
    """), engine).iloc[0].to_dict()
    print(f"Pace/Spin delivery coverage: {cov['tagged_balls']:,} / {cov['total_balls']:,} ({cov['pct_covered']}%)")


if __name__ == "__main__":
    main()
