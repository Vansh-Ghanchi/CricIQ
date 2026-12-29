"""Empirical IPL T20 Resource & Par Score Curve (DLS-style) derived directly from real fact_delivery data."""
import numpy as np
import pandas as pd
from sqlalchemy import text


def build_empirical_t20_resource_table(engine, min_year: int = 2018) -> tuple[pd.DataFrame, dict]:
    """Compute a monotonic empirical T20 resource % table R(overs_left, wkts_lost) from IPL 1st innings.

    Uses real 1st-innings remaining runs from every (over_num, wkts_before) state normalized by the
    era average 20-over 1st-innings score (so R(20, 0) = 100.0% and R(0, *) = 0.0%).
    """
    sql = text("""
        WITH inn_totals AS (
            SELECT
                d.match_id,
                SUM(d.runs_total) AS final_score,
                COUNT(*) FILTER (
                    WHERE d.extras_type IS NULL
                       OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
                ) AS legal_balls
            FROM fact_delivery d
            JOIN fact_match m ON d.match_id = m.match_id
            WHERE d.innings = 1
              AND CAST(LEFT(m.season, 4) AS INT) >= :min_year
            GROUP BY d.match_id
            HAVING COUNT(*) FILTER (
                WHERE d.extras_type IS NULL
                   OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
            ) >= 114
        ),
        states AS (
            SELECT
                d.match_id,
                d.over_num,
                t.final_score,
                COALESCE(SUM(d.runs_total) OVER (
                    PARTITION BY d.match_id
                    ORDER BY d.over_num, d.ball_num
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ), 0) AS runs_before,
                COALESCE(SUM(d.is_wicket) OVER (
                    PARTITION BY d.match_id
                    ORDER BY d.over_num, d.ball_num
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ), 0) AS wkts_before
            FROM fact_delivery d
            JOIN inn_totals t ON d.match_id = t.match_id
            WHERE d.innings = 1
        ),
        over_starts AS (
            SELECT DISTINCT ON (match_id, over_num)
                match_id,
                (20 - over_num) AS overs_left,
                LEAST(wkts_before, 9) AS wkts_lost,
                (final_score - runs_before) AS runs_remaining,
                final_score
            FROM states
            ORDER BY match_id, over_num, wkts_before ASC
        )
        SELECT
            overs_left,
            wkts_lost,
            COUNT(*) AS n_obs,
            AVG(runs_remaining::NUMERIC) AS avg_rem
        FROM over_starts
        WHERE overs_left BETWEEN 1 AND 20
        GROUP BY overs_left, wkts_lost
        ORDER BY overs_left DESC, wkts_lost ASC
    """)
    df = pd.read_sql(sql, engine, params={"min_year": int(min_year)})

    # Mean full 1st-innings total for the selected era
    avg_total = float(
        pd.read_sql(text("""
            WITH t AS (
                SELECT d.match_id, SUM(d.runs_total) AS s
                FROM fact_delivery d
                JOIN fact_match m ON d.match_id = m.match_id
                WHERE d.innings = 1 AND CAST(LEFT(m.season, 4) AS INT) >= :min_year
                GROUP BY d.match_id
                HAVING COUNT(*) FILTER (
                    WHERE d.extras_type IS NULL
                       OR (d.extras_type NOT LIKE '%wides%' AND d.extras_type NOT LIKE '%noballs%')
                ) >= 114
            )
            SELECT AVG(s) FROM t
        """), engine, params={"min_year": int(min_year)}).iloc[0, 0]
    )

    grid = np.zeros((21, 10), dtype=float)
    counts = np.zeros((21, 10), dtype=int)
    for _, r in df.iterrows():
        ov_l = int(r["overs_left"])
        wk = int(r["wkts_lost"])
        grid[ov_l, wk] = float(r["avg_rem"]) / avg_total * 100.0 if avg_total > 0 else 0.0
        counts[ov_l, wk] = int(r["n_obs"])

    # Fill sparse late/high-wicket cells via linear decay fallback before monotonicity enforcement
    for ov_l in range(1, 21):
        for wk in range(10):
            if counts[ov_l, wk] < 3:
                if wk > 0 and counts[ov_l, wk - 1] >= 1:
                    grid[ov_l, wk] = grid[ov_l, wk - 1] * 0.78
                elif ov_l > 0:
                    grid[ov_l, wk] = (ov_l / 20.0) * max(100.0 - wk * 9.5, 5.0)

    # Pin anchor boundary conditions
    grid[20, 0] = 100.0
    grid[0, :] = 0.0

    # Enforce strict cricket monotonicity:
    #   1. More wickets lost at same overs_left <= fewer wickets lost
    #   2. Fewer overs left at same wickets lost <= more overs left
    for ov_l in range(1, 21):
        for wk in range(1, 10):
            grid[ov_l, wk] = min(grid[ov_l, wk], grid[ov_l, wk - 1])
    for wk in range(10):
        for ov_l in range(1, 21):
            grid[ov_l, wk] = max(grid[ov_l, wk], grid[ov_l - 1, wk])
    grid = np.clip(grid, 0.0, 100.0)

    res_df = pd.DataFrame(
        np.round(grid, 1),
        index=pd.Index(range(21), name="overs_left"),
        columns=[w for w in range(10)],
    )
    meta = {
        "min_year": int(min_year),
        "avg_inn1_score": round(avg_total, 1),
        "n_innings_cells": int(counts.sum()),
    }
    return res_df, meta


def _interp_resource(res_df: pd.DataFrame, overs_left: float, wickets_lost: int) -> float:
    """Linearly interpolate resource % for fractional overs remaining (e.g., 7.3 overs)."""
    ov_clamped = max(0.0, min(20.0, float(overs_left)))
    wk = max(0, min(9, int(wickets_lost)))
    lo = int(np.floor(ov_clamped))
    hi = min(20, lo + 1)
    frac = ov_clamped - lo
    r_lo = float(res_df.loc[lo, wk])
    r_hi = float(res_df.loc[hi, wk])
    return (1.0 - frac) * r_lo + frac * r_hi


def compute_dls_par_score(
    res_df: pd.DataFrame,
    team1_score: int,
    overs_completed: int,
    balls_in_over: int,
    wickets_lost: int,
    current_score: int,
    total_overs: float = 20.0,
) -> dict:
    """Calculate live empirical DLS-style par score & ahead/behind margin during a chase."""
    balls_bowled = int(overs_completed) * 6 + int(balls_in_over)
    overs_left = max(0.0, float(total_overs) - balls_bowled / 6.0)
    res_rem = _interp_resource(res_df, overs_left, int(wickets_lost))
    res_total = _interp_resource(res_df, float(total_overs), 0)
    res_used = max(0.0, res_total - res_rem)
    par_score = int(round(float(team1_score) * (res_used / res_total))) if res_total > 0 else 0
    return {
        "par_score": par_score,
        "ahead_behind": int(current_score) - par_score,
        "resource_remaining_pct": round(res_rem, 1),
        "resource_used_pct": round(res_used, 1),
        "overs_left": round(overs_left, 2),
    }


def compute_rain_revised_target(
    res_df: pd.DataFrame,
    inn1_score: int,
    revised_chase_overs: int,
) -> dict:
    """Compute rain-curtailed T20 target when 2nd innings is shortened from 20 to revised_chase_overs."""
    r_full = _interp_resource(res_df, 20.0, 0)
    r_rev = _interp_resource(res_df, float(revised_chase_overs), 0)
    ratio = (r_rev / r_full) if r_full > 0 else 1.0
    revised_target = int(np.floor(float(inn1_score) * ratio)) + 1
    rev_rrr = revised_target / float(revised_chase_overs) if revised_chase_overs > 0 else 0.0
    return {
        "revised_overs": int(revised_chase_overs),
        "resource_pct": round(r_rev, 1),
        "revised_target": max(1, revised_target),
        "revised_rrr": round(rev_rrr, 2),
    }
