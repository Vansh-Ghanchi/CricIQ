"""Unit & smoke tests for CricIQ core helpers and trained ML artifacts."""
import sys
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analytics import format_official_over_balls
from src.config import MODELS_DIR, canonical_venue, infer_chasing_winner
from src.dls import compute_dls_par_score, compute_rain_revised_target
from src.explainability import explain_linear_prediction, get_global_coefficients
from src.player_ratings import summarize_xi
from src.prediction_log import compute_log_summary
from src.scouting import build_opposition_dossier_markdown, compute_match_wpa
from src.season_2027 import get_2027_squad_depth_matrix, pick_best_available_xi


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
            {"team1": "RCB", "team2": "CSK", "predicted_prob": 0.8, "predicted_score": None, "actual_outcome": "RCB", "is_correct": True},
            {"team1": "MI", "team2": "CSK", "predicted_prob": 0.6, "predicted_score": None, "actual_outcome": "CSK", "is_correct": False},
            {"team1": "GT", "team2": "", "predicted_prob": None, "predicted_score": 180.0, "actual_outcome": "190", "is_correct": True},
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

    def test_pick_best_available_xi_constraints(self):
        sq = pd.DataFrame([
            {"team_name": "T", "player_name": "Cap", "db_player_name": "Cap", "role": "Batter", "is_overseas": False, "price_cr": 18.0, "is_captain": True, "is_available": True},
            {"team_name": "T", "player_name": "WK1", "db_player_name": "WK1", "role": "WK-Batter", "is_overseas": True, "price_cr": 10.0, "is_captain": False, "is_available": True},
            {"team_name": "T", "player_name": "OutStar", "db_player_name": "OutStar", "role": "Batter", "is_overseas": True, "price_cr": 20.0, "is_captain": False, "is_available": False},
            *[{"team_name": "T", "player_name": f"OSB{i}", "db_player_name": f"OSB{i}", "role": "Bowler", "is_overseas": True, "price_cr": 12.0, "is_captain": False, "is_available": True} for i in range(5)],
            *[{"team_name": "T", "player_name": f"IND{i}", "db_player_name": f"IND{i}", "role": "Batter" if i < 4 else "Bowler", "is_overseas": False, "price_cr": 5.0, "is_captain": False, "is_available": True} for i in range(9)],
        ])
        bat = {"Cap": 2.0, "WK1": 2.5, "OutStar": 9.0, **{f"IND{i}": 1.0 for i in range(4)}}
        bowl = {**{f"OSB{i}": 4.0 for i in range(5)}, **{f"IND{i}": 1.5 for i in range(4, 9)}}
        xi = pick_best_available_xi(sq, "T", bat, bowl, max_overseas=4)
        names = [p["player_name"] for p in xi]
        self.assertEqual(len(xi), 11)
        self.assertEqual(len(set(names)), 11)
        self.assertIn("Cap", names)
        self.assertIn("WK1", names)
        self.assertNotIn("OutStar", names)
        self.assertLessEqual(sum(1 for p in xi if p["is_overseas"]), 4)

    def test_get_2027_squad_depth_matrix(self):
        sq = pd.DataFrame([
            {"team_name": "T", "player_name": "Cap", "db_player_name": "Cap", "role": "Batter", "is_overseas": False, "acquisition_type": "Retained", "price_cr": 18.0, "is_captain": True, "is_available": True},
            {"team_name": "T", "player_name": "WK1", "db_player_name": "WK1", "role": "WK-Batter", "is_overseas": True, "acquisition_type": "Retained", "price_cr": 10.0, "is_captain": False, "is_available": True},
            {"team_name": "T", "player_name": "AR1", "db_player_name": "AR1", "role": "All-Rounder", "is_overseas": False, "acquisition_type": "Auction", "price_cr": 8.0, "is_captain": False, "is_available": True},
            *[{"team_name": "T", "player_name": f"B{i}", "db_player_name": f"B{i}", "role": "Batter" if i < 4 else "Bowler", "is_overseas": False, "acquisition_type": "Auction", "price_cr": 4.0, "is_captain": False, "is_available": True} for i in range(10)],
        ])
        staff = pd.DataFrame([{"team_name": "T", "purse_remaining_cr": 2.5}])
        bat = {"Cap": 2.0, "WK1": 1.8, "AR1": 1.2, **{f"B{i}": 0.5 for i in range(4)}}
        bowl = {"AR1": 1.0, **{f"B{i}": 1.5 for i in range(4, 10)}}
        dm = get_2027_squad_depth_matrix(sq, staff, bat, bowl)
        self.assertEqual(len(dm), 1)
        r = dm.iloc[0]
        self.assertEqual(int(r["Squad"]), 13)
        self.assertEqual(int(r["Retained"]), 2)
        self.assertEqual(int(r["Auction/Trade"]), 11)
        self.assertEqual(int(r["OS"]), 1)
        self.assertEqual(int(r["AR"]), 1)
        self.assertAlmostEqual(float(r["Purse Left (Cr)"]), 2.5)

    def test_format_official_over_balls(self):
        labels = format_official_over_balls(
            pd.Series([0, 0, 0, 19, 19, 19, 19, 19, 19, 19, 19, 19]),
            pd.Series([None, "wides", None, None, "wides", "wides", "noballs", None, None, None, None, None]),
        )
        self.assertEqual(
            labels,
            ["0.1", "0.2 (wd)", "0.2", "19.1", "19.2 (wd)", "19.2 (wd2)", "19.2 (nb3)", "19.2", "19.3", "19.4", "19.5", "19.6"],
        )
        self.assertEqual(len(labels), len(set(labels)))

    def test_compute_match_wpa_and_dossier(self):
        wp_df = pd.DataFrame([
            {"ball_seq": 1, "batter": "A", "bowler": "X", "runs_total": 6, "is_wicket": 0, "delta_wp_pct": 8.0},
            {"ball_seq": 2, "batter": "A", "bowler": "X", "runs_total": 0, "is_wicket": 1, "delta_wp_pct": -14.0},
            {"ball_seq": 3, "batter": "B", "bowler": "Y", "runs_total": 4, "is_wicket": 0, "delta_wp_pct": 5.0},
        ])
        bat_wpa, bowl_wpa = compute_match_wpa(wp_df)
        # Batter B: +5.0, Batter A: -6.0; Bowler X: +6.0 (inverted sign), Bowler Y: -5.0
        self.assertAlmostEqual(float(bat_wpa.iloc[0]["WPA"]), 5.0)
        self.assertEqual(bat_wpa.iloc[0]["Batter" if "Batter" in bat_wpa.columns else "batter"], "B")
        self.assertAlmostEqual(float(bowl_wpa.iloc[0]["WPA"]), 6.0)
        self.assertEqual(bowl_wpa.iloc[0]["bowler"], "X")

        md = build_opposition_dossier_markdown(
            "Mumbai Indians",
            {"captain": "Hardik Pandya", "head_coach": "Mahela Jayawardene"},
            [{"player_name": "Hardik Pandya", "is_captain": True, "is_overseas": False}],
            pd.DataFrame([{"Batter": "SA Yadav", "Role Archetype": "Death Finisher", "Runs": 500, "SR": 175.0, "RAE": 95.2, "RAE / 100b": 33.1, "Avg Entry Ov": 6.5}]),
            pd.DataFrame([{"Bowler": "JJ Bumrah", "Type": "Pace", "Role Archetype": "All-Phase Enforcer", "Wkts": 20, "Econ": 6.4, "xEcon": 8.9, "RSB": 75.0, "RSB / Ov": 2.5}]),
            ["SA Yadav", "JJ Bumrah"],
        )
        self.assertIn("Opposition Scouting Dossier — Mumbai Indians", md)
        self.assertIn("SA Yadav", md)
        self.assertIn("JJ Bumrah", md)

    def test_dls_par_and_rain_target(self):
        # Simple monotonic synthetic resource grid: R(ov, wk)
        grid = {wk: [round((ov / 20.0) * (100.0 - wk * 8.0), 1) for ov in range(21)] for wk in range(10)}
        res_df = pd.DataFrame(grid, index=pd.Index(range(21), name="overs_left"))
        # Start of chase -> par = 0, resource left = 100%
        start = compute_dls_par_score(res_df, 180, 0, 0, 0, 0)
        self.assertEqual(start["par_score"], 0)
        self.assertAlmostEqual(start["resource_remaining_pct"], 100.0)
        # Halfway (10 ov left, 0 wkts) -> 50% resource used -> par = 90
        mid = compute_dls_par_score(res_df, 180, 10, 0, 0, 102)
        self.assertEqual(mid["par_score"], 90)
        self.assertEqual(mid["ahead_behind"], 12)
        # Rain cut from 20 to 10 overs -> 50% of 180 = 90 -> target 91
        rev = compute_rain_revised_target(res_df, 180, 10)
        self.assertEqual(rev["revised_target"], 91)
        self.assertAlmostEqual(rev["revised_rrr"], 9.1)


if __name__ == "__main__":
    unittest.main()
