"""Database optimization, materialized-view refresh, VACUUM ANALYZE, and benchmark runner."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import PROJECT_ROOT, get_engine


def apply_optimizations(engine) -> None:
    sql_path = PROJECT_ROOT / "sql" / "03_optimize.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql_text))
    print("Applied sql/03_optimize.sql successfully.")


def refresh_materialized_views(engine) -> None:
    mvs = ["mv_innings_summary", "mv_player_phase_stats", "mv_global_t20_180d", "mv_venue_era_split"]
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for mv in mvs:
            t0 = time.perf_counter()
            conn.execute(text(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {mv};"))
            print(f"  Refreshed {mv} in {(time.perf_counter() - t0)*1000:.1f} ms")


def vacuum_analyze(engine) -> None:
    tables = [
        "dim_team", "dim_venue", "dim_player",
        "fact_match", "fact_delivery", "fact_global_t20_form",
        "fact_prediction_log", "dim_squad_2027", "dim_franchise_staff_2027",
        "dim_venue_meta", "dim_player_meta",
        "fact_ipl_2027_simulation", "fact_match_replay_wp",
        "fact_model_metrics_bi", "fact_calibration_bi",
        "fact_batting_scouting_bi", "fact_bowling_scouting_bi",
        "mv_innings_summary", "mv_player_phase_stats", "mv_global_t20_180d", "mv_venue_era_split",
    ]
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for t in tables:
            conn.execute(text(f"VACUUM (ANALYZE) {t};"))
    print(f"VACUUM (ANALYZE) completed on {len(tables)} relations.")


def benchmark(engine) -> None:
    queries = {
        "inn_summary (MV)": "SELECT * FROM mv_innings_summary",
        "player_phase_kohli (MV)": "SELECT * FROM mv_player_phase_stats WHERE player_name = 'V Kohli'",
        "global_form_180d (MV)": "SELECT * FROM mv_global_t20_180d",
        "matchup_kohli_bumrah": """
            SELECT SUM(d.runs_batter), COUNT(*)
            FROM fact_delivery d
            JOIN dim_player bat ON d.batter_id = bat.player_id
            JOIN dim_player bowl ON d.bowler_id = bowl.player_id
            WHERE d.innings IN (1, 2) AND bat.player_name = 'V Kohli' AND bowl.player_name = 'JJ Bumrah'
        """,
        "match_replay_1473511": """
            SELECT d.innings, d.over_num, d.ball_num, d.runs_total, d.is_wicket
            FROM fact_delivery d
            WHERE d.match_id = 1473511 AND d.innings IN (1, 2)
            ORDER BY d.innings, d.over_num, d.ball_num
        """,
    }
    print("\n=== AFTER OPTIMIZATION BENCHMARKS ===")
    for name, q in queries.items():
        t0 = time.perf_counter()
        res = pd.read_sql(text("EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + q), engine)
        ms = (time.perf_counter() - t0) * 1000
        exec_line = res.iloc[-1, 0]
        print(f"  {name:26s}: {ms:6.2f} ms | {exec_line}")

    sizes = pd.read_sql(text("""
        SELECT relname AS table_name,
               pg_size_pretty(pg_table_size(relid)) AS data_size,
               pg_size_pretty(pg_indexes_size(relid)) AS idx_size,
               pg_size_pretty(pg_total_relation_size(relid)) AS total_size,
               n_live_tup
        FROM pg_stat_user_tables
        ORDER BY pg_total_relation_size(relid) DESC
    """), engine)
    print("\n=== UPDATED TABLE SIZES & LIVE TUPLE STATS ===")
    print(sizes.to_string(index=False))

    mvs = pd.read_sql(text("""
        SELECT relname AS mv_name,
               pg_size_pretty(pg_total_relation_size(relid)) AS total_size
        FROM pg_stat_user_tables
        WHERE relname LIKE 'mv_%'
        UNION ALL
        SELECT c.relname AS mv_name,
               pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind = 'm'
        ORDER BY mv_name
    """), engine)
    print("\n=== MATERIALIZED VIEW SIZES ===")
    print(mvs.to_string(index=False))


def main():
    engine = get_engine()
    if "--refresh-only" in sys.argv:
        refresh_materialized_views(engine)
        vacuum_analyze(engine)
        return
    apply_optimizations(engine)
    refresh_materialized_views(engine)
    vacuum_analyze(engine)
    benchmark(engine)


if __name__ == "__main__":
    main()
