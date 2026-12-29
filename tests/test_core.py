"""Unit & smoke tests for CricIQ core helpers and trained ML artifacts."""
import sys
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, canonical_venue, infer_chasing_winner
from src.explainability import explain_linear_prediction, get_global_coefficients
from src.player_ratings import summarize_xi
from src.prediction_log import compute_log_summary


class TestCricIQCore(unittest.TestCase):
    def test_canonical_venue_aliases_and_idempotency(self):
        self.assertEqual(canonical_venue("Feroz Shah Kotla"), "Arun Jaitley Stadium")
        self.assertEqual(canonical_venue("Sardar Patel Stadium"), "Narendra Modi Stadium")
        self.assertEqual(
            canonical_venue("Punjab Cricket Association IS Bindra Stadium"),
            "IS Bindra Stadium, Mohali",
        )
        self.assertEqual(canonical_venue("  Wankhede Stadium  "), "Wankhede Stadium")
        self.assertEqual(
            canonical_venue(canonical_venue("Feroz Shah Kotla")),
            "Arun Jaitley Stadium",
        )

    def test_infer_chasing_winner_all_cases(self):
        self.assertTrue(infer_chasing_winner("MI", "field", "MI"))
        self.assertFalse(infer_chasing_winner("MI", "bat", "MI"))
        self.assertTrue(infer_chasing_winner("CSK", "bat", "MI"))
        self.assertFalse(infer_chasing_winner("CSK", "field", "MI"))

    def test_summarize_xi(self):
        self.assertEqual(summarize_xi([], {}, {}), {"xi_bat": 0.0, "xi_bowl": 0.0, "xi_net": 0.0})
        players = [f"P{i}" for i in range(11)]
        bat = {f"P{i}": float(i) for i in range(11)}
        bowl = {f"P{i}": float(10 - i) for i in range(11)}
        s = summarize_xi(players, bat, bowl)
        # Top 7 batters: 10,9,8,7,6,5,4 -> mean = 7.0
        # Top 5 bowlers: 10,9,8,7,6 -> mean = 8.0
        self.assertAlmostEqual(s["xi_bat"], 7.0)
        self.assertAlmostEqual(s["xi_bowl"], 8.0)
        self.assertAlmostEqual(s["xi_net"], 15.0)

    def test_compute_log_summary(self):
        empty = compute_log_summary(pd.DataFrame())
        self.assertEqual(empty["total"], 0)
        df = pd.DataFrame([
            {"team1": "RCB", "predicted_prob": 0.8, "predicted_score": None, "actual_outcome": "RCB", "is_correct": True},
            {"team1": "MI", "predicted_prob": 0.6, "predicted_score": None, "actual_outcome": "CSK", "is_correct": False},
            {"team1": "GT", "predicted_prob": None, "predicted_score": 180.0, "actual_outcome": "190", "is_correct": True},
        ])
        s = compute_log_summary(df)
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["resolved"], 3)
        self.assertAlmostEqual(s["hit_rate"], 66.7, places=1)
        # Brier = ((0.8-1)^2 + (0.6-0)^2)/2 = (0.04 + 0.36)/2 = 0.2
        self.assertAlmostEqual(s["brier"], 0.2, places=4)
        self.assertAlmostEqual(s["score_mae"], 10.0, places=1)

    def test_models_load_and_predict_valid_ranges(self):
        pm = joblib.load(MODELS_DIR / "prematch_predictor.pkl")
        ch = joblib.load(MODELS_DIR / "win_predictor_v2.pkl")
        i1 = joblib.load(MODELS_DIR / "innings1_predictor.pkl")

        pm_row = pd.DataFrame({
            "elo_diff": [40.0], "form_diff_5": [0.2], "form_diff_10": [0.1],
            "h2h_diff": [0.05], "xi_bat_diff": [0.8], "xi_bowl_diff": [0.5],
            "t1_venue_chase_edge": [0.04], "toss_won_by_t1": [1.0], "t1_chases": [1.0],
        })
        p_pm = float(pm.predict_proba(pm_row)[0][1])
        self.assertTrue(0.0 <= p_pm <= 1.0 and np.isfinite(p_pm))
        self.assertGreater(len(explain_linear_prediction(pm, pm_row)), 0)
        self.assertGreater(len(get_global_coefficients(pm, numeric_only=True)), 0)

        ch_row = pd.DataFrame({
            "batting_team": ["Punjab Kings"],
            "venue_name": ["IS Bindra Stadium, Mohali"],
            "runs_left": [80], "balls_left": [60], "wickets_left": [8], "target": [170],
            "crr": [9.0], "rrr": [8.0], "team_last_5_win_pct": [0.6], "h2h_win_pct": [0.5],
            "venue_chase_win_pct": [0.55], "toss_won_by_chaser": [1],
            "phase": [1], "last_12_runs": [18], "last_12_wkts": [0], "partnership_runs": [32],
        })
        p_ch = float(ch.predict_proba(ch_row)[0][1])
        self.assertTrue(0.0 <= p_ch <= 1.0 and np.isfinite(p_ch))
        self.assertGreater(len(explain_linear_prediction(ch, ch_row)), 0)

        i1_row = pd.DataFrame({
            "batting_team": ["Punjab Kings"],
            "venue_name": ["IS Bindra Stadium, Mohali"],
            "current_score": [90], "balls_left": [60], "wickets_left": [8], "crr": [9.0],
            "phase": [1], "last_12_runs": [20], "last_12_wkts": [0], "partnership_runs": [40],
        })
        pred_score = float(i1.predict(i1_row)[0])
        self.assertTrue(90.0 <= pred_score <= 300.0 and np.isfinite(pred_score))


if __name__ == "__main__":
    unittest.main()
