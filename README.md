# 🏏 CricIQ v2 — Full-Lifecycle IPL Match Intelligence & Prediction Platform

An end-to-end cricket analytics and machine learning platform built on a **PostgreSQL Star Schema (`295,557` regulation deliveries; `295,732` total incl. Super Overs)**, featuring **official T20 legal-ball domain rules**, **historical stadium canonicalization**, **live weather/dew/wind/cloud/pressure/UV integration**, **exact linear model explainability**, a **persistent prediction audit log**, **verified IPL 2027 auction squads/captains/coaching staff (`249` players post-Dec 16, 2026 Goa mini-auction)**, and a **7-tab match lifecycle & IPL 2027 simulator** (`Pre-Match & Toss` → `1st Innings` → `Innings Break` → `2nd Innings Chase` → `Post-Match Replay` → `Audit & Explainability` → `IPL 2027 Hub`).

---

## ✨ Key Features

- **1️⃣ Pre-Match, Toss & Venue Intelligence:**
  - Live **Open-Meteo Weather & Dew Risk** API integration (`Temp`, `Humidity`, `Rain %`, `Dew Risk`).
  - **Canonical Stadium Analytics:** Consolidates renamed/split venues (e.g., *Feroz Shah Kotla* + *Arun Jaitley Stadium*, *Sardar Patel Stadium* + *Narendra Modi Stadium*, *PCA Stadium* + *IS Bindra Stadium, Mohali*) consistently across ETL, ML models, weather lookup, and UI.
  - **Condition-Based Toss Recommendation:** Recommends **Bat First** vs. **Bowl First** using live dew risk and venue chase bias (calculated strictly on decided matches).
  - **Team Comparison Matrix:** Dynamic Elo ratings (`K=24`), Last-5/Last-10 rolling form, Head-to-Head record, and Avg 1st/2nd Innings scores & batting runs per wicket lost.
- **2️⃣ 1st Innings Par Score Predictor:**
  - Separate `Overs (0–19)` and `Balls (0–5)` inputs (no decimal rollover bugs, works from `0.0` overs).
  - Smoothly blends venue par with the ML projection during overs `0–2` (where the model is outside its `>= 18` legal-ball training range).
  - Projects final score, expected range (`±MAE`), and **vs. Par** delta against the venue's historical 1st-innings average.
- **3️⃣ 2nd Innings Live Chase Predictor:**
  - Real-time win probability using current score, legal balls left, wickets left, CRR, RRR, H2H, rolling form, toss, and canonical venue chase bias.
  - Short-circuits to `100.0%` when the target is reached (`score >= target`).
  - **Official Cricket Rules:** Excludes **wides** from batter balls faced/strike rate (`extras_type NOT LIKE '%wides%'`) and excludes **wides + no-balls** from legal balls bowled across ML features and SQL analytics.
  - **Global Recent T20 Form:** Displays batters' last-180-day form across T20I/BBL/SA20/ILT20.

---

## 🧠 Machine Learning Models (Phase 2)

All models use shared canonical venue names (`src/config.py`), official legal-ball counts, past-only era-adjusted Playing XI ratings (`src/player_ratings.py`), live 12-ball momentum, phase, and partnership features. Classification models are selected by lowest **4-season expanding-window Time-Split CV LogLoss (`2023–2026`)**, and all metrics are loaded dynamically from `src/model_metrics.json`.

| Model | File | Algorithm | 4-Yr Time-Split CV (2023–26) | Group-Split (80/20) |
| :--- | :--- | :--- | :--- | :--- |
| **Live Chase Predictor v2** | `src/win_predictor_v2.pkl` | `LogisticRegression` | **77.29% Acc** \| **0.8695 AUC** \| **0.4808 LL** | **80.93% Acc** \| **0.8980 AUC** |
| **1st Innings Par Score** | `src/innings1_predictor.pkl` | `HistGradientBoostingRegressor` | **16.23 MAE** \| **0.6070 R²** | **13.63 MAE** \| **0.6504 R²** |
| **Pre-Match / Toss Predictor** | `src/prematch_predictor.pkl` | `LogisticRegression (diff+XI, alpha=80)` | **49.67% Acc** \| **0.5071 AUC** \| **0.6937 LL** | **0.5751 AUC** |

> *Honest Modeling Note:* Dropping raw one-hot team/venue names in favor of numeric Elo + form + H2H + canonical venue chase + past-only Playing XI ratings improved out-of-sample pre-match Time-Split AUC (`0.4595` → `0.5193`). Similarly, regularized `LogisticRegression` with momentum & partnership features outperformed `HistGradientBoostingClassifier` on both calibration (`0.4808` vs `0.5210` LogLoss) and ranking (`0.8695` vs `0.8494` AUC) for live chases.

---

## 🏗️ Architecture & Database Schema

- **Database:** PostgreSQL 19 (`criciq_db`) — Normalized Star Schema (`fact_delivery`, `fact_match`, `fact_global_t20_form`, `fact_prediction_log`, `dim_team`, `dim_venue`, `dim_player`, `dim_squad_2027`, `dim_franchise_staff_2027`) with `CHECK`/`UNIQUE`/`FK` integrity constraints, partial covering `INCLUDE` indexes, and concurrent-refreshable materialized views (`mv_innings_summary`, `mv_player_phase_stats`, `mv_global_t20_180d`).
- **Config & Shared Helpers:** `src/config.py` (reads optional `.env` / `DATABASE_URL`, centralizes `VENUE_ALIAS_MAP`, model/data paths, and `model_metrics.json`).
- **ML Pipeline:** `scikit-learn==1.10.0`, `pandas`, `numpy`, `joblib`, `sqlalchemy`.
- **Frontend & Live Data:** `streamlit`, Open-Meteo Weather API.

### PostgreSQL Optimization Benchmarks (`sql/03_optimize.sql`, `src/db_maintenance.py`)
| Query | Before (`EXPLAIN ANALYZE`) | After (`EXPLAIN ANALYZE`) | Speedup |
| :--- | :---: | :---: | :---: |
| `inn_summary` | `779.55 ms` | **`0.48 ms`** *(MV)* | **1,638×** |
| `player_phase_kohli` | `22.06 ms` | **`0.18 ms`** *(MV)* | **124×** |
| `global_form_180d` | `18.51 ms` | **`0.27 ms`** *(MV)* | **69×** |
| `matchup_kohli_bumrah` | `7.59 ms` | **`0.44 ms`** *(covering partial index)* | **17×** |
| `match_replay_1473511` | `0.89 ms` | **`0.45 ms`** *(unique composite index)* | **2×** |

*(Scaling note: Physical table partitioning on `fact_delivery` is intentionally deferred until 20M+ rows to avoid unnecessary planning overhead at ~296K rows.)*

---

## 🚀 Quickstart

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Vansh-Ghanchi/CricIQ.git
cd CricIQ
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure PostgreSQL
Create a database `criciq_db` and optionally define `DATABASE_URL` in a local `.env` file:
```env
DATABASE_URL=postgresql+psycopg2://criciq_user:criciq_pass@localhost:5432/criciq_db
```

Apply the schema:
```bash
psql "$DATABASE_URL" -f sql/01_schema.sql
```

### 3. Run ETL Pipelines
With the raw Cricsheet/CricLogs datasets placed under `data/raw/`:
```bash
python src/etl_pipeline.py
python src/add_extras_type.py
python src/etl_global_t20.py
python src/seed_ipl_2027.py
python src/seed_venue_meta.py
python src/seed_player_meta.py
python src/db_maintenance.py
```

### 4. Train Models & Generate Metrics
```bash
python src/train_prematch_model.py
python src/train_innings1_model.py
python src/train_model_v2.py
```
This writes the trained `.pkl` artifacts and updates `src/model_metrics.json`.

### 5. Launch the Dashboard
```bash
streamlit run app/streamlit_app.py
```
(Paths are resolved relative to the project root, so launching from any working directory works.)

### 6. Run Tests
```bash
python -m unittest discover -s tests -v
```

### Optional Live Score Feed
Copy `.env.example` to `.env` and set `CRICAPI_KEY` (free tier at cricapi.com) to enable the live T20/IPL match panel in Tab 4. When unset, manual mode stays active cleanly.

---

## 📊 Analytics SQL

Run `sql/02_analytics.sql` against `criciq_db` for regulation-innings-only, official T20-rule queries:
- All-time top run scorers (wides excluded from balls faced / SR)
- All-time top wicket takers (byes/leg-byes excluded from runs conceded; legal overs only)
- Head-to-head matchup stats (V Kohli vs JJ Bumrah)
- Phase-wise run rates (Powerplay / Middle / Death)
- Canonical venue average 1st-innings scores (full innings only)

---

## 📈 Power BI Live Integration (`Streamlit ↔ PostgreSQL ↔ Power BI`)

Because ML predictions cannot execute natively inside Power BI, every action in Streamlit **automatically persists its outputs to PostgreSQL (`criciq_db`)**:
- **Tabs 1–4 (`Pre-Match`, `1st Innings`, `Innings Break`, `2nd Innings Chase`):** `auto_log_prediction()` writes probabilities, match state, `xi_net_diff`, `dew_risk`, and top SHAP/linear feature drivers into `fact_prediction_log` → exposed via `vw_bi_prediction_audit`.
- **Tab 5 (`Post-Match Replay`):** `save_match_replay_wp()` saves ball-by-ball win probability curves into `fact_match_replay_wp` → exposed via `vw_bi_match_replay_wp`.
- **Tab 7 (`IPL 2027 Hub`):** `save_2027_simulation()` stores each unique Monte Carlo projection run in `fact_ipl_2027_simulation` → exposed via `vw_bi_latest_2027_projection`.
- **Model Metrics & Calibration:** `src/bi_sync.py` syncs `src/model_metrics.json` and `src/calibration_data.json` into `fact_model_metrics_bi` and `fact_calibration_bi`.

### Ready-Made Assets
- SQL views & sync tables: [`sql/04_powerbi_views.sql`](sql/04_powerbi_views.sql) (`11` DirectQuery views: `vw_bi_matches`, `vw_bi_venue_analytics`, `vw_bi_venue_era_split`, `vw_bi_team_performance`, `vw_bi_player_phase_stats`, `vw_bi_prediction_audit`, `vw_bi_latest_2027_projection`, `vw_bi_squads_2027`, `vw_bi_squad_depth_2027`, `vw_bi_global_t20_180d`, `vw_bi_match_replay_wp`)
- Sync engine: [`src/bi_sync.py`](src/bi_sync.py)
- Power BI setup guide: [`dashboard/POWERBI_GUIDE.md`](dashboard/POWERBI_GUIDE.md)
- DAX measures pack: [`dashboard/criciq_powerbi_measures.dax`](dashboard/criciq_powerbi_measures.dax)
- Custom dark theme: [`dashboard/criciq_powerbi_theme.json`](dashboard/criciq_powerbi_theme.json)
- One-command launcher: [`scripts/start_criciq.ps1`](scripts/start_criciq.ps1)

```powershell
# Refreshes materialized views, syncs BI layer, and launches Streamlit on :8501
.\scripts\start_criciq.ps1
```
