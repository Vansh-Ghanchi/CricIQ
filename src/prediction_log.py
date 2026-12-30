"""Persistent prediction audit trail stored in PostgreSQL (fact_prediction_log)."""
import datetime
import numpy as np
import pandas as pd
from sqlalchemy import text


def ensure_prediction_log_table(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS fact_prediction_log (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                match_date DATE,
                stage VARCHAR(30) NOT NULL,
                team1 VARCHAR(100),
                team2 VARCHAR(100),
                venue_name VARCHAR(150),
                model_name VARCHAR(80),
                model_version VARCHAR(20) DEFAULT 'v2',
                predicted_prob NUMERIC(6,4),
                predicted_score NUMERIC(6,1),
                context_note VARCHAR(250),
                actual_outcome VARCHAR(60),
                is_correct BOOLEAN
            );
        """))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_pred_log_stage ON fact_prediction_log(stage);"
        ))


def log_prediction(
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
) -> int:
    ensure_prediction_log_table(engine)
    dt = match_date or datetime.date.today()
    with engine.begin() as conn:
        res = conn.execute(
            text("""
                INSERT INTO fact_prediction_log (
                    match_date, stage, team1, team2, venue_name,
                    model_name, predicted_prob, predicted_score, context_note
                )
                VALUES (
                    :match_date, :stage, :team1, :team2, :venue_name,
                    :model_name, :predicted_prob, :predicted_score, :context_note
                )
                RETURNING id
            """),
            {
                "match_date": dt,
                "stage": stage,
                "team1": team1,
                "team2": team2,
                "venue_name": venue_name,
                "model_name": model_name,
                "predicted_prob": round(float(predicted_prob), 4) if predicted_prob is not None else None,
                "predicted_score": round(float(predicted_score), 1) if predicted_score is not None else None,
                "context_note": context_note[:250],
            },
        )
        return int(res.scalar_one())


def load_prediction_log(engine, limit: int = 200) -> pd.DataFrame:
    ensure_prediction_log_table(engine)
    return pd.read_sql(text("""
        SELECT id, created_at, match_date, stage, team1, team2, venue_name,
               model_name, predicted_prob, predicted_score, context_note,
               actual_outcome, is_correct
        FROM fact_prediction_log
        ORDER BY created_at DESC, id DESC
        LIMIT :lim
    """), engine, params={"lim": int(limit)})


def resolve_prediction(engine, log_id: int, actual_outcome: str) -> None:
    """Resolve a logged prediction with strict domain validation and auto-scoring."""
    cleaned = str(actual_outcome).strip()
    if not cleaned:
        raise ValueError("Actual outcome cannot be empty.")

    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT stage, team1, team2, predicted_prob, predicted_score FROM fact_prediction_log WHERE id = :id"),
            {"id": int(log_id)},
        ).mappings().first()
        if not row:
            raise ValueError(f"Prediction log #{log_id} not found.")

        is_correct = None
        if row["predicted_prob"] is not None:
            t1 = str(row["team1"] or "").strip()
            t2 = str(row["team2"] or "").strip()
            valid_teams = {t.lower(): t for t in (t1, t2) if t}
            if cleaned.lower() not in valid_teams:
                raise ValueError(
                    f"Invalid winner '{cleaned}' for {t1} vs {t2}. Enter exactly '{t1}' or '{t2}'."
                )
            cleaned = valid_teams[cleaned.lower()]
            prob = float(row["predicted_prob"])
            picked_t1 = prob >= 0.5
            actual_t1 = cleaned == t1
            is_correct = bool(picked_t1 == actual_t1)
        elif row["predicted_score"] is not None:
            try:
                actual_val = float(cleaned)
            except ValueError as exc:
                raise ValueError(
                    f"1st-innings prediction requires a numeric final score (got '{cleaned}')."
                ) from exc
            if not (0 <= actual_val <= 350):
                raise ValueError(f"Final T20 score must be between 0 and 350 (got {actual_val}).")
            cleaned = str(int(actual_val)) if actual_val.is_integer() else f"{actual_val:.1f}"
            is_correct = bool(abs(actual_val - float(row["predicted_score"])) <= 16.0)

        conn.execute(
            text("""
                UPDATE fact_prediction_log
                SET actual_outcome = :actual, is_correct = :ok
                WHERE id = :id
            """),
            {"actual": cleaned[:60], "ok": is_correct, "id": int(log_id)},
        )


def compute_log_summary(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"total": 0, "resolved": 0, "hit_rate": None, "brier": None, "score_mae": None}
    resolved = df[df["actual_outcome"].notna()].copy()
    hit_rate = None
    if len(resolved) > 0 and resolved["is_correct"].notna().any():
        hit_rate = round(float(resolved["is_correct"].dropna().mean() * 100.0), 1)

    prob_res = resolved[resolved["predicted_prob"].notna()].copy()
    if len(prob_res) > 0 and "team2" in prob_res.columns:
        valid_winner = (
            (prob_res["actual_outcome"].astype(str) == prob_res["team1"].astype(str))
            | (prob_res["actual_outcome"].astype(str) == prob_res["team2"].astype(str))
        )
        prob_res = prob_res[valid_winner]
    brier = None
    if len(prob_res) > 0:
        y = (prob_res["actual_outcome"].astype(str) == prob_res["team1"].astype(str)).astype(float)
        p = prob_res["predicted_prob"].astype(float)
        brier = round(float(np.mean((p - y) ** 2)), 4)

    sc_res = resolved[resolved["predicted_score"].notna()].copy()
    score_mae = None
    if len(sc_res) > 0:
        nums = pd.to_numeric(sc_res["actual_outcome"], errors="coerce")
        valid = nums.notna()
        if valid.any():
            score_mae = round(float(np.mean(np.abs(nums[valid] - sc_res.loc[valid, "predicted_score"].astype(float)))), 1)

    return {
        "total": len(df),
        "resolved": len(resolved),
        "hit_rate": hit_rate,
        "brier": brier,
        "score_mae": score_mae,
    }
