"""Automatic synchronization between Streamlit ML outputs, JSON metrics, and PostgreSQL Power BI tables."""
import datetime
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text
from src.config import MODELS_DIR, PROJECT_ROOT, get_engine, load_model_metrics


def ensure_bi_layer(engine) -> None:
    sql_path = PROJECT_ROOT / "sql" / "04_powerbi_views.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql_text))


def sync_model_artifacts(engine) -> None:
    """Sync model_metrics.json and calibration_data.json into PostgreSQL BI tables."""
    metrics = load_model_metrics()
    if metrics:
        with engine.begin() as conn:
            for key, m in metrics.items():
                conn.execute(text("""
                    INSERT INTO fact_model_metrics_bi (
                        model_key, algorithm, features,
                        group_accuracy, group_roc_auc, group_mae, group_r2,
                        cv_time_accuracy, cv_time_roc_auc, cv_time_logloss, cv_time_brier,
                        cv_time_mae, cv_time_r2, updated_at
                    ) VALUES (
                        :model_key, :algorithm, :features,
                        :group_accuracy, :group_roc_auc, :group_mae, :group_r2,
                        :cv_time_accuracy, :cv_time_roc_auc, :cv_time_logloss, :cv_time_brier,
                        :cv_time_mae, :cv_time_r2, NOW()
                    )
                    ON CONFLICT (model_key) DO UPDATE SET
                        algorithm = EXCLUDED.algorithm,
                        features = EXCLUDED.features,
                        group_accuracy = EXCLUDED.group_accuracy,
                        group_roc_auc = EXCLUDED.group_roc_auc,
                        group_mae = EXCLUDED.group_mae,
                        group_r2 = EXCLUDED.group_r2,
                        cv_time_accuracy = EXCLUDED.cv_time_accuracy,
                        cv_time_roc_auc = EXCLUDED.cv_time_roc_auc,
                        cv_time_logloss = EXCLUDED.cv_time_logloss,
                        cv_time_brier = EXCLUDED.cv_time_brier,
                        cv_time_mae = EXCLUDED.cv_time_mae,
                        cv_time_r2 = EXCLUDED.cv_time_r2,
                        updated_at = NOW();
                """), {
                    "model_key": key,
                    "algorithm": m.get("algorithm"),
                    "features": m.get("features"),
                    "group_accuracy": m.get("accuracy"),
                    "group_roc_auc": m.get("roc_auc"),
                    "group_mae": m.get("mae"),
                    "group_r2": m.get("r2"),
                    "cv_time_accuracy": m.get("cv_time_accuracy"),
                    "cv_time_roc_auc": m.get("cv_time_roc_auc"),
                    "cv_time_logloss": m.get("cv_time_logloss"),
                    "cv_time_brier": m.get("cv_time_brier"),
                    "cv_time_mae": m.get("cv_time_mae"),
                    "cv_time_r2": m.get("cv_time_r2"),
                })

    cal_path = MODELS_DIR / "calibration_data.json"
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(2027002)"))
            for key, payload in cal.items():
                preds = payload.get("predicted", [])
                acts = payload.get("actual", [])
                n_samples = int(payload.get("n_samples", 0))
                for idx, (p, a) in enumerate(zip(preds, acts)):
                    conn.execute(text("""
                        INSERT INTO fact_calibration_bi (model_key, bin_idx, predicted_pct, actual_pct, n_samples, updated_at)
                        VALUES (:k, :i, :p, :a, :n, NOW())
                        ON CONFLICT (model_key, bin_idx) DO UPDATE SET
                            predicted_pct = EXCLUDED.predicted_pct,
                            actual_pct = EXCLUDED.actual_pct,
                            n_samples = EXCLUDED.n_samples,
                            updated_at = NOW();
                    """), {
                        "k": key, "i": idx,
                        "p": round(float(p) * 100.0, 1),
                        "a": round(float(a) * 100.0, 1),
                        "n": n_samples,
                    })


def auto_log_prediction(
    engine,
    stage: str,
    team1: str,
    team2: str,
    venue_name: str,
    model_name: str,
    predicted_prob: float | None = None,
    predicted_score: float | None = None,
    context_note: str = "",
    match_date: datetime.date | None = None,
    target_score: int | None = None,
    current_score: int | None = None,
    wickets_fallen: int | None = None,
    overs_bowled: float | None = None,
    crr: float | None = None,
    rrr: float | None = None,
    xi_net_diff: float | None = None,
    dew_risk: str | None = None,
    drivers_df: pd.DataFrame | None = None,
) -> int:
    """Persist every ML prediction + full context immediately into PostgreSQL for Power BI."""
    dt = match_date or datetime.date.today()
    opp_prob = round(1.0 - float(predicted_prob), 4) if predicted_prob is not None else None
    drivers_json = None
    if drivers_df is not None and len(drivers_df) > 0:
        drivers_json = json.dumps(drivers_df.to_dict(orient="records"))

    with engine.begin() as conn:
        res = conn.execute(text("""
            INSERT INTO fact_prediction_log (
                match_date, stage, team1, team2, venue_name,
                model_name, predicted_prob, opp_prob, predicted_score,
                target_score, current_score, wickets_fallen, overs_bowled,
                crr, rrr, xi_net_diff, dew_risk, top_drivers_json,
                context_note, auto_logged
            ) VALUES (
                :match_date, :stage, :team1, :team2, :venue_name,
                :model_name, :predicted_prob, :opp_prob, :predicted_score,
                :target_score, :current_score, :wickets_fallen, :overs_bowled,
                :crr, :rrr, :xi_net_diff, :dew_risk, CAST(:drivers_json AS JSONB),
                :context_note, TRUE
            )
            RETURNING id
        """), {
            "match_date": dt,
            "stage": stage,
            "team1": team1,
            "team2": team2,
            "venue_name": venue_name,
            "model_name": model_name,
            "predicted_prob": round(float(predicted_prob), 4) if predicted_prob is not None else None,
            "opp_prob": opp_prob,
            "predicted_score": round(float(predicted_score), 1) if predicted_score is not None else None,
            "target_score": int(target_score) if target_score is not None else None,
            "current_score": int(current_score) if current_score is not None else None,
            "wickets_fallen": int(wickets_fallen) if wickets_fallen is not None else None,
            "overs_bowled": round(float(overs_bowled), 1) if overs_bowled is not None else None,
            "crr": round(float(crr), 2) if crr is not None else None,
            "rrr": round(float(rrr), 2) if rrr is not None else None,
            "xi_net_diff": round(float(xi_net_diff), 3) if xi_net_diff is not None else None,
            "dew_risk": dew_risk,
            "drivers_json": drivers_json,
            "context_note": context_note[:250],
        })
        return int(res.scalar_one())


def save_2027_simulation(engine, sim_df: pd.DataFrame, n_sims: int, what_if_out: list[str] | None = None) -> int:
    """Persist Monte Carlo IPL 2027 standings snapshot into fact_ipl_2027_simulation."""
    out_note = ", ".join(sorted(what_if_out)) if what_if_out else ""
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(2027001)"))
        next_id = int(conn.execute(text("SELECT COALESCE(MAX(sim_run_id), 0) + 1 FROM fact_ipl_2027_simulation")).scalar_one())
        for _, r in sim_df.iterrows():
            conn.execute(text("""
                INSERT INTO fact_ipl_2027_simulation (
                    sim_run_id, n_sims, what_if_out, team_name, captain, head_coach,
                    elo, xi_bat, xi_bowl, xi_net, proj_wins, playoff_pct, final_pct, title_pct
                ) VALUES (
                    :run_id, :n_sims, :out_note, :team_name, :captain, :head_coach,
                    :elo, :xi_bat, :xi_bowl, :xi_net, :proj_wins, :playoff_pct, :final_pct, :title_pct
                )
            """), {
                "run_id": next_id,
                "n_sims": int(n_sims),
                "out_note": out_note,
                "team_name": r["team_name"],
                "captain": r["captain"],
                "head_coach": r["head_coach"],
                "elo": float(r["elo"]),
                "xi_bat": float(r["xi_bat"]),
                "xi_bowl": float(r["xi_bowl"]),
                "xi_net": float(r["xi_net"]),
                "proj_wins": float(r["Proj Wins (14)"]),
                "playoff_pct": float(r["Playoff %"]),
                "final_pct": float(r["Final %"]),
                "title_pct": float(r["Title %"]),
            })
    return next_id


def save_match_replay_wp(engine, match_id: int, wp_detail_df: pd.DataFrame) -> int:
    """Upsert ball-by-ball win-probability curve for a replayed match into fact_match_replay_wp."""
    if wp_detail_df is None or len(wp_detail_df) == 0:
        return 0
    rows = []
    for _, r in wp_detail_df.iterrows():
        rows.append({
            "match_id": int(match_id),
            "ball_seq": int(r["ball_seq"]),
            "innings": int(r.get("innings", 2)),
            "over_num": int(r["over_num"]),
            "ball_num": int(r.get("ball_num", 1)),
            "over_ball": str(r["over_ball"]),
            "batting_team": str(r.get("batting_team", "")),
            "batter": str(r.get("batter", "")),
            "bowler": str(r.get("bowler", "")),
            "runs_total": int(r.get("runs_total", 0)),
            "is_wicket": int(r.get("is_wicket", 0)),
            "current_score": int(r["current_score"]),
            "wickets_fallen": int(r["wickets_fallen"]),
            "chaser_wp_pct": float(r["chaser_wp_pct"]),
            "delta_wp_pct": float(r["delta_wp_pct"]),
        })
    max_seq = max(r["ball_seq"] for r in rows)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO fact_match_replay_wp (
                match_id, ball_seq, innings, over_num, ball_num, over_ball,
                batting_team, batter, bowler, runs_total, is_wicket,
                current_score, wickets_fallen, chaser_wp_pct, delta_wp_pct, saved_at
            ) VALUES (
                :match_id, :ball_seq, :innings, :over_num, :ball_num, :over_ball,
                :batting_team, :batter, :bowler, :runs_total, :is_wicket,
                :current_score, :wickets_fallen, :chaser_wp_pct, :delta_wp_pct, NOW()
            )
            ON CONFLICT (match_id, ball_seq) DO UPDATE SET
                innings = EXCLUDED.innings,
                over_num = EXCLUDED.over_num,
                ball_num = EXCLUDED.ball_num,
                over_ball = EXCLUDED.over_ball,
                batting_team = EXCLUDED.batting_team,
                batter = EXCLUDED.batter,
                bowler = EXCLUDED.bowler,
                runs_total = EXCLUDED.runs_total,
                is_wicket = EXCLUDED.is_wicket,
                current_score = EXCLUDED.current_score,
                wickets_fallen = EXCLUDED.wickets_fallen,
                chaser_wp_pct = EXCLUDED.chaser_wp_pct,
                delta_wp_pct = EXCLUDED.delta_wp_pct,
                saved_at = NOW();
        """), rows)
        conn.execute(
            text("DELETE FROM fact_match_replay_wp WHERE match_id = :mid AND ball_seq > :max_seq"),
            {"mid": int(match_id), "max_seq": int(max_seq)},
        )
    return len(rows)


def sync_scouting_tables(engine, min_year: int = 2023, min_balls: int = 200) -> tuple[int, int]:
    """Sync context-adjusted xRuns/RAE & RSB scouting tables into PostgreSQL for Power BI."""
    from src.scouting import compute_xruns_and_scouting

    era_label = f"{min_year}-2026"
    bat_df, bowl_df = compute_xruns_and_scouting(engine, min_year=min_year, min_balls=min_balls)
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(2027003)"))
        conn.execute(text("TRUNCATE TABLE fact_batting_scouting_bi;"))
        conn.execute(text("TRUNCATE TABLE fact_bowling_scouting_bi;"))
        if len(bat_df) > 0:
            bat_rows = [
                {
                    "player_name": str(r["Batter"]),
                    "era_label": era_label,
                    "role_archetype": str(r["Role Archetype"]),
                    "runs": int(r["Runs"]),
                    "balls": int(r["Balls"]),
                    "strike_rate": float(r["SR"]),
                    "xruns": float(r["xRuns"]),
                    "rae": float(r["RAE"]),
                    "rae_per_100b": float(r["RAE / 100b"]),
                    "avg_entry_over": float(r["Avg Entry Ov"]),
                    "pp_pct": float(r["PP %"]),
                    "mid_pct": float(r["Mid %"]),
                    "death_pct": float(r["Death %"]),
                    "boundary_pct": float(r["Boundary %"]),
                    "dot_pct": float(r["Dot %"]),
                }
                for _, r in bat_df.iterrows()
            ]
            conn.execute(text("""
                INSERT INTO fact_batting_scouting_bi (
                    player_name, era_label, role_archetype, runs, balls, strike_rate,
                    xruns, rae, rae_per_100b, avg_entry_over,
                    pp_pct, mid_pct, death_pct, boundary_pct, dot_pct
                ) VALUES (
                    :player_name, :era_label, :role_archetype, :runs, :balls, :strike_rate,
                    :xruns, :rae, :rae_per_100b, :avg_entry_over,
                    :pp_pct, :mid_pct, :death_pct, :boundary_pct, :dot_pct
                )
            """), bat_rows)
        if len(bowl_df) > 0:
            bowl_rows = [
                {
                    "player_name": str(r["Bowler"]),
                    "era_label": era_label,
                    "bowling_type": str(r["Type"]),
                    "role_archetype": str(r["Role Archetype"]),
                    "overs": str(r["Overs"]),
                    "wickets": int(r["Wkts"]),
                    "economy": float(r["Econ"]),
                    "xeconomy": float(r["xEcon"]),
                    "rsb": float(r["RSB"]),
                    "rsb_per_over": float(r["RSB / Ov"]),
                    "bowl_sr": float(r["Bowl SR"]) if pd.notna(r["Bowl SR"]) else None,
                    "dot_pct": float(r["Dot %"]),
                    "pp_pct": float(r["PP %"]),
                    "mid_pct": float(r["Mid %"]),
                    "death_pct": float(r["Death %"]),
                }
                for _, r in bowl_df.iterrows()
            ]
            conn.execute(text("""
                INSERT INTO fact_bowling_scouting_bi (
                    player_name, era_label, bowling_type, role_archetype, overs, wickets,
                    economy, xeconomy, rsb, rsb_per_over, bowl_sr,
                    dot_pct, pp_pct, mid_pct, death_pct
                ) VALUES (
                    :player_name, :era_label, :bowling_type, :role_archetype, :overs, :wickets,
                    :economy, :xeconomy, :rsb, :rsb_per_over, :bowl_sr,
                    :dot_pct, :pp_pct, :mid_pct, :death_pct
                )
            """), bowl_rows)
    return len(bat_df), len(bowl_df)


def main():
    engine = get_engine()
    ensure_bi_layer(engine)
    sync_model_artifacts(engine)
    nb, nw = sync_scouting_tables(engine, min_year=2023, min_balls=200)
    print(f"Power BI layer ensured, ML metrics synced, and scouting tables refreshed ({nb} batters, {nw} bowlers)!")
    with engine.connect() as conn:
        views = conn.execute(text(
            "SELECT viewname FROM pg_views WHERE schemaname = 'public' AND viewname LIKE 'vw_bi_%' ORDER BY viewname"
        )).scalars().all()
        print("Ready Power BI views:", views)


if __name__ == "__main__":
    main()
