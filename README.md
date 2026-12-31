# 🏏 CricIQ v2 — Full-Lifecycle IPL Match Intelligence & Prediction Platform

![CricIQ CI](https://github.com/Vansh-Ghanchi/CricIQ/actions/workflows/ci.yml/badge.svg)
[![Live Demo](https://img.shields.io/badge/Live%20App-criciq--ipl.streamlit.app-10B981?logo=streamlit&logoColor=white)](https://criciq-ipl.streamlit.app)

An end-to-end cricket analytics and machine learning platform built on a **PostgreSQL Star Schema (`295,557` regulation deliveries; `295,732` total incl. Super Overs)**, featuring **official ICC/BCCI legal-ball & `0.1–19.6` ball-by-ball notation**, **historical stadium canonicalization**, **live weather/dew/wind/cloud/pressure/UV integration**, **exact linear model explainability**, **context-adjusted `xRuns`/`RAE`, `RSB`, `WPA` & Opposition Dossier exports**, a **persistent prediction audit log**, **verified IPL 2027 auction squads/captains/coaching staff (`249` players post-Dec 16, 2026 Goa mini-auction)**, and an **8-tab match lifecycle, IPL 2027 simulator & Scouting Lab** (`Pre-Match & Toss` → `1st Innings` → `Innings Break` → `2nd Innings Chase` → `Post-Match Replay` → `Audit & Explainability` → `IPL 2027 Hub` → `Scouting & xRuns Lab`).

```mermaid
flowchart LR
    A["Cricsheet / CricLogs\n(2008–2026, 295,732 balls)"] --> B["Python ETL + Official\nT20 Rules & Aliasing"]
    B --> C[("PostgreSQL 19 (Neon)\nStar Schema + 4 MVs\n19 Constraints")]
    C --> D["scikit-learn ML\nPre-Match | 1st Inn | Chase v2\n(4-Yr Time-Split CV)"]
    D --> E["Streamlit Cloud 8-Tab App\n(Live Weather + Scouting Lab)"]
    E -- "Auto-sync every\nprediction, replay & sim" --> C
    C -- "13 DirectQuery\nvw_bi_* Views" --> F["Power BI Dashboard\n(7 Dark Pages + DAX Pack)"]
```

---

## 📸 Live Application Showcase

*Captured directly from the running dark-themed Streamlit application (`1440×920`, 2× HiDPI viewport — zero browser chrome).*

| **1. Pre-Match & Toss Intelligence** | **2. 2nd Innings Live Chase & DLS** |
| :---: | :---: |
| ![Pre-Match & Toss Intelligence](docs/screenshots/01_prematch_toss.png) | ![2nd Innings Live Chase & DLS](docs/screenshots/02_chase_live_dls.png) |
| **3. Ball-by-Ball Post-Match Replay (`0.1–19.6` + `wd`/`nb`)** | **4. Audit Log & Explainability** |
| ![Ball-by-Ball Post-Match Replay](docs/screenshots/03_replay_ball_by_ball.png) | ![Audit Log & Explainability](docs/screenshots/04_audit_calibration.png) |
| **5. IPL 2027 Hub & Monte Carlo Simulator** | **6. Scouting & xRuns Lab (`RAE`)** |
| ![IPL 2027 Hub & Monte Carlo Simulator](docs/screenshots/05_ipl_2027_hub.png) | ![Scouting & xRuns Lab](docs/screenshots/06_scouting_xruns_lab.png) |

**7. Tactical Phase × Bowling-Type Matchup Heatmap**
![Phase × Bowling-Type Matchup Heatmap](docs/screenshots/07_matchup_heatmap.png)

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
- **8️⃣ Scouting & xRuns Lab (`src/scouting.py`):**
  - Context-adjusted **Expected Runs (`xRuns` / `RAE`)** & **Expected Economy (`xEcon` / `RSB`)** conditioned on `(Era: 2008–22 vs 2023–26, Phase, Wickets-in-Hand bucket)`.
  - **Interpretable Role Archetypes** (`Powerplay Aggressor`, `Middle Anchor`, `Death Finisher`, `New-Ball Strike`, `Middle Choke`, `Death Specialist`).
  - **Match Win Probability Added (`WPA`)** tables inside Tab 5 Post-Match Replay.
  - **One-Click Opposition Scouting Dossier** (`.md` export) for pre-match team meetings.

---

## 🛠️ Real Cricket Data Bugs Caught & Fixed (Portfolio Highlights)
- **`9,023` overs (`18.9%` of IPL history)** had raw `ball_num > 6` due to wides/no-balls (e.g., 2008 Final winning run displayed as `19.7`); fixed to official ICC/BCCI `0.1–19.6` + `wd`/`nb` notation while honestly preserving the `4` genuine historic 7-legal-ball umpire miscounts.
- **`118` season labels shifted** (`2007→2008`, `2009→2010`), **`16` Super Over ties** missing winners (computed from `fact_delivery` innings `3–6`), and **`19` `retired hurt` rows** wrongly flagged as wickets (`is_wicket = 0`).
- **Multicollinearity & winner-selection bias** fixed in Pre-Match ML (`t1/t2/diff` → orthogonal symmetric diffs + strictly pre-match `team_last_xi` ratings).
- **2 false fuzzy-match mappings** caught in IPL 2027 auction seeding (`Rahul Kumar → R Vinay Kumar`, `Navpreet Singh → NB Singh`) replaced with exact zero-false-positive mappings (`190 / 249`).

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

- **Database:** PostgreSQL 19 (`criciq_db`, hosted live on **Neon Serverless Postgres**) — Normalized Star Schema (`fact_delivery`, `fact_match`, `fact_global_t20_form`, `fact_prediction_log`, `dim_team`, `dim_venue`, `dim_player`, `dim_squad_2027`, `dim_franchise_staff_2027`) with `CHECK`/`UNIQUE`/`FK` integrity constraints, partial covering `INCLUDE` indexes, and 4 concurrent-refreshable materialized views (`mv_innings_summary`, `mv_player_phase_stats`, `mv_global_t20_180d`, `mv_venue_era_split`).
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

## ☁️ Cloud Deployment (`Streamlit Community Cloud + Neon PostgreSQL`)

CricIQ v2 is pre-configured for zero-change cloud deployment via [`.streamlit/config.toml`](.streamlit/config.toml) (dark slate/emerald theme, XSRF/CORS enabled, headless mode) and connection-resilient pooling in [`src/config.py`](src/config.py):

1. **Provision Managed PostgreSQL (e.g., Neon / Supabase):**
   Export your local `criciq_db` and import it into the cloud database (never commit dumps — `*.dump` and `criciq_backup.sql` are gitignored):
   ```bash
   pg_dump -Fc --no-owner --no-privileges -d criciq_db -f criciq_backup.sql
   pg_restore --no-owner --no-privileges -d "$NEON_DATABASE_URL" criciq_backup.sql
   ```
2. **Deploy on Streamlit Community Cloud:**
   - Connect `Vansh-Ghanchi/CricIQ`, branch `main`, main file path **`app/streamlit_app.py`**.
   - Open **Advanced Settings → Secrets** and paste:
     ```toml
     DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require"
     # Optional:
     # CRICAPI_KEY = "your-cricapi-key"
     ```
   - `src/config.py` automatically checks `os.getenv("DATABASE_URL")` → `st.secrets["DATABASE_URL"]` → localhost fallback, normalizes `postgres://`/`postgresql://` to `postgresql+psycopg2://`, and enables `pool_pre_ping=True, pool_recycle=300` for serverless Postgres stability.
   - `init_bi_layer()` safely tolerates restricted read-only cloud roles without crashing the app.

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

### Power BI DirectQuery Showcase (7 Dark-Themed Pages)

| **1. IPL Executive Overview** | **2. Live ML Prediction Audit Center** |
| :---: | :---: |
| ![IPL Executive Overview](docs/screenshots/powerbi/pbi_01_executive_overview.png) | ![Live ML Prediction Audit Center](docs/screenshots/powerbi/pbi_02_live_ml_predictions.png) |
| **3. Venue, Pitch & Impact-Sub Era Shift** | **4. Scouting & Value Lab (`xRuns` / `RSB`)** |
| ![Venue, Pitch & Impact-Sub Era Shift](docs/screenshots/powerbi/pbi_03_venue_era_shift.png) | ![Scouting & Value Lab](docs/screenshots/powerbi/pbi_04_scouting_value_lab.png) |
| **5. Player Phase & Global T20 Form** | **6. Post-Match Win Probability Replay** |
| ![Player Phase & Global T20 Form](docs/screenshots/powerbi/pbi_05_player_phase_global_t20.png) | ![Post-Match Win Probability Replay](docs/screenshots/powerbi/pbi_06_post_match_replay.png) |

**7. IPL 2027 Hub & Model Calibration**
![IPL 2027 Hub & Model Calibration](docs/screenshots/powerbi/pbi_07_ipl_2027_calibration.png)

### Ready-Made Assets
- SQL views & sync tables: [`sql/04_powerbi_views.sql`](sql/04_powerbi_views.sql) (`13` DirectQuery views: `vw_bi_matches`, `vw_bi_venue_analytics`, `vw_bi_venue_era_split`, `vw_bi_team_performance`, `vw_bi_player_phase_stats`, `vw_bi_prediction_audit`, `vw_bi_latest_2027_projection`, `vw_bi_squads_2027`, `vw_bi_squad_depth_2027`, `vw_bi_batting_scouting`, `vw_bi_bowling_scouting`, `vw_bi_global_t20_180d`, `vw_bi_match_replay_wp`)
- Sync engine: [`src/bi_sync.py`](src/bi_sync.py)
- Power BI setup guide: [`dashboard/POWERBI_GUIDE.md`](dashboard/POWERBI_GUIDE.md)
- DAX measures pack: [`dashboard/criciq_powerbi_measures.dax`](dashboard/criciq_powerbi_measures.dax)
- Custom dark theme: [`dashboard/criciq_powerbi_theme.json`](dashboard/criciq_powerbi_theme.json)
- One-command launcher: [`scripts/start_criciq.ps1`](scripts/start_criciq.ps1)

```powershell
# Refreshes materialized views, syncs BI layer, and launches Streamlit on :8501
.\scripts\start_criciq.ps1
```
