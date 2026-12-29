# CricIQ v2 — Power BI Live Integration Guide

Every ML prediction, 1st-innings projection, innings-break forecast, post-match win-probability curve, and IPL 2027 Monte Carlo simulation run in **Streamlit** is **automatically persisted to PostgreSQL (`criciq_db`)**. Power BI connects directly to the `vw_bi_*` views so your dashboard stays synchronized without running Python inside Power BI.

---

## 1. Connect Power BI Desktop to PostgreSQL

1. Open **Power BI Desktop** → **Get Data** → **Database** → **PostgreSQL database**.
2. Enter:
   - **Server:** `localhost:5432`
   - **Database:** `criciq_db`
   - **Data Connectivity mode:** **`DirectQuery`** *(recommended — reflects new Streamlit predictions immediately on refresh!)*
3. Authenticate with your database user (`criciq_user` / password from `.env`).
4. Select these **ready-made views & tables**:
   - `vw_bi_matches`
   - `vw_bi_venue_analytics`
   - `vw_bi_team_performance`
   - `vw_bi_player_phase_stats`
   - `vw_bi_prediction_audit` *(live auto-saved ML predictions!)*
   - `vw_bi_latest_2027_projection` *(latest Monte Carlo 2027 standings!)*
   - `vw_bi_squads_2027` *(all 249 verified IPL 2027 players + staff!)*
   - `vw_bi_global_t20_180d`
   - `vw_bi_match_replay_wp` *(auto-saved ball-by-ball win-prob curves!)*
   - `vw_bi_venue_era_split` *(Pre-Impact Sub 2008–22 vs. Impact-Sub Era 2023–26)*
   - `vw_bi_squad_depth_2027` *(10-franchise role balance & retained vs. auction counts)*
   - `vw_bi_batting_scouting` *(2023–26 xRuns/RAE, Avg Entry Ov & Role Archetypes)*
   - `vw_bi_bowling_scouting` *(2023–26 xEcon/RSB, Pace/Spin & Role Archetypes)*
   - `fact_model_metrics_bi`
   - `fact_calibration_bi`

---

## 2. Import Theme & Measures

1. **View** → **Themes** → **Browse for themes** → select `dashboard/criciq_powerbi_theme.json`.
2. **Modeling** → **New Table** → create `_Measures = {1}`.
3. Copy measures from `dashboard/criciq_powerbi_measures.dax` into `_Measures`.

---

## 3. Recommended Star-Schema Relationships

| From Table (Many) | Column | To Table (One) | Column |
| :--- | :--- | :--- | :--- |
| `vw_bi_matches` | `venue_name` | `vw_bi_venue_analytics` | `venue_name` |
| `vw_bi_prediction_audit` | `venue_name` | `vw_bi_venue_analytics` | `venue_name` |
| `vw_bi_match_replay_wp` | `match_id` | `vw_bi_matches` | `match_id` |
| `vw_bi_squads_2027` | `team_name` | `vw_bi_latest_2027_projection` | `team_name` |
| `fact_calibration_bi` | `model_key` | `fact_model_metrics_bi` | `model_key` |

---

## 4. Recommended 6-Page Report Layout

1. **Executive Overview:** KPI cards (`Total Matches`, `Decided Matches`, `Super Over Ties`, `Regulation Chase Win %`), matches by season bar chart, team win % matrix (`vw_bi_team_performance`).
2. **Live ML Prediction Center *(Auto-Synced!)*:** Live cards (`Latest Pre-Match T1 Win %`, `Latest Chase Win %`, `Total Predictions Logged`, `Live Hit Rate %`, `Live Brier Score`), full `vw_bi_prediction_audit` table, slicer by `stage` (`prematch`, `innings1`, `innings_break`, `chase_live`).
3. **Venue & Pitch Intelligence:** Map/table from `vw_bi_venue_analytics`, **Pace vs. Spin Wicket Share %** stacked bar, Avg 1st-innings phase breakdown (`PP`/`Mid`/`Death`), slicer by `soil_type` & `home_team`.
4. **Player Phase & Pace/Spin Lab:** Filterable `vw_bi_player_phase_stats` matrix (SR, Economy, Dot %, 4s/6s by phase + Pace/Spin), plus `vw_bi_global_t20_180d` recent-form table.
5. **Post-Match Win Probability Replay:** Line chart of `chaser_wp_pct` over `ball_seq` (or `over_ball` sorted by `ball_seq` via *Sort by column*) from `vw_bi_match_replay_wp`, Top Turning Points table sorted by `|delta_wp_pct|`.
6. **IPL 2027 Auction Hub & Calibration:** `Title %` bar chart & standings from `vw_bi_latest_2027_projection`, full 249-player `vw_bi_squads_2027` table (filter by `team_name`, `role`, `is_overseas`, `acquisition_type`), and reliability curves from `fact_calibration_bi`.

---

## 5. Keeping Data Synchronized

- **Predictions / Replays / 2027 Simulations:** Auto-saved **immediately** by Streamlit into PostgreSQL. With **DirectQuery**, click **Refresh** in Power BI Desktop (or enable **Automatic Page Refresh** in Power BI Service).
- **After new ETL data loads:** Run once:
  ```powershell
  python src/db_maintenance.py --refresh-only
  python src/bi_sync.py
  ```
- **One-Command System Start:**
  ```powershell
  .\scripts\start_criciq.ps1
  ```
