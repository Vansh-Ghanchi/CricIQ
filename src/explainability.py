"""Exact linear log-odds feature contributions & global coefficient summaries for scikit-learn Pipelines."""
import numpy as np
import pandas as pd

_NICE_NAMES = {
    "t1_elo": "Team 1 Elo",
    "t2_elo": "Team 2 Elo",
    "elo_diff": "Elo Difference (T1 - T2)",
    "form_diff_5": "Last-5 Form Diff (T1 - T2)",
    "t1_last5_win_pct": "Team 1 Last 5 Form",
    "t2_last5_win_pct": "Team 2 Last 5 Form",
    "t1_last10_win_pct": "Team 1 Last 10 Form",
    "t2_last10_win_pct": "Team 2 Last 10 Form",
    "form_diff_10": "Last-10 Form Diff (T1 - T2)",
    "h2h_diff": "H2H Edge (T1 vs T2)",
    "h2h_t1_win_pct": "H2H Win % (T1)",
    "t1_venue_chase_edge": "Venue Chase Edge (for T1)",
    "t1_chases": "Team 1 Chasing",
    "venue_chase_win_pct": "Venue Chase Bias",
    "toss_won_by_t1": "Toss Won (T1)",
    "toss_decision_field": "Chose to Bowl",
    "t1_xi_bat": "Team 1 XI Batting",
    "t2_xi_bat": "Team 2 XI Batting",
    "t1_xi_bowl": "Team 1 XI Bowling",
    "t2_xi_bowl": "Team 2 XI Bowling",
    "xi_bat_diff": "XI Batting Diff (T1 - T2)",
    "xi_bowl_diff": "XI Bowling Diff (T1 - T2)",
    "xi_net_diff": "XI Net Strength Diff",
    "runs_left": "Runs Needed",
    "balls_left": "Balls Remaining",
    "wickets_left": "Wickets in Hand",
    "target": "Target Score",
    "crr": "Current Run Rate",
    "rrr": "Required Run Rate",
    "team_last_5_win_pct": "Chaser Last 5 Form",
    "h2h_win_pct": "H2H Win % (Chaser)",
    "toss_won_by_chaser": "Chaser Won Toss",
    "phase": "Match Phase",
    "last_12_runs": "Runs (Last 2 Ov)",
    "last_12_wkts": "Wickets (Last 2 Ov)",
    "partnership_runs": "Partnership Runs",
}


def _pretty_name(raw: str) -> str:
    clean = raw.replace("num__", "").replace("cat__", "")
    if clean in _NICE_NAMES:
        return _NICE_NAMES[clean]
    if "_" in clean:
        col, val = clean.split("_", 1)
        if col in ("batting_team", "venue_name", "team1", "team2"):
            return f"{val}"
    return clean


def _get_prep_and_clf(pipe):
    prep = pipe.named_steps.get("prep") or pipe.named_steps.get("preprocess")
    clf = pipe.named_steps.get("model")
    return prep, clf


def explain_linear_prediction(pipe, X_row: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Return exact per-feature log-odds contributions for a LogisticRegression Pipeline."""
    prep, clf = _get_prep_and_clf(pipe)
    if prep is None or clf is None or not hasattr(clf, "coef_"):
        return pd.DataFrame()

    Xt = prep.transform(X_row)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    Xt = np.asarray(Xt).ravel()
    coef = np.asarray(clf.coef_).ravel()
    names = list(prep.get_feature_names_out())

    contrib = Xt * coef
    df = pd.DataFrame({
        "Feature": [_pretty_name(n) for n in names],
        "Log-Odds Impact": contrib,
    })
    # Keep non-zero contributors (filters inactive one-hot categories)
    df = df[df["Log-Odds Impact"].abs() > 1e-4].copy()
    df["Direction"] = np.where(df["Log-Odds Impact"] >= 0, "▲ Favors Team 1 / Chaser", "▼ Favors Opponent")
    df = df.reindex(df["Log-Odds Impact"].abs().sort_values(ascending=False).index).head(top_n)
    df["Log-Odds Impact"] = df["Log-Odds Impact"].round(3)
    return df.reset_index(drop=True)


def get_global_coefficients(pipe, top_n: int = 12, numeric_only: bool = False) -> pd.DataFrame:
    """Return top global standardized coefficients for a LogisticRegression Pipeline."""
    prep, clf = _get_prep_and_clf(pipe)
    if prep is None or clf is None or not hasattr(clf, "coef_"):
        return pd.DataFrame()

    names = list(prep.get_feature_names_out())
    coef = np.asarray(clf.coef_).ravel()
    df = pd.DataFrame({
        "raw": names,
        "Feature": [_pretty_name(n) for n in names],
        "Weight": coef,
    })
    if numeric_only:
        df = df[df["raw"].str.startswith("num__")]
    df = df.reindex(df["Weight"].abs().sort_values(ascending=False).index).head(top_n)
    df["Weight"] = df["Weight"].round(3)
    return df[["Feature", "Weight"]].reset_index(drop=True)
