# 🏏 CricIQ v2 — Full-Lifecycle IPL Match Intelligence & Prediction Platform

An end-to-end cricket analytics and machine learning platform built on a **PostgreSQL Star Schema (`295,557` deliveries)**, featuring **official T20 legal-ball domain rules**, **historical stadium canonicalization**, **live weather/dew integration**, and **three zero-leakage ML models** covering the entire match lifecycle inside a 3-tab Streamlit dashboard.

---

## ✨ Key Features

- **1️⃣ Pre-Match, Toss & Venue Intelligence:**
  - Live **Open-Meteo Weather & Dew Risk** API integration (`Temp`, `Humidity`, `Rain %`, `Dew Risk`).
  - **Canonical Stadium Analytics:** Consolidates renamed/split venues (e.g., *Feroz Shah Kotla* + *Arun Jaitley Stadium* → **104 matches**, *Sardar Patel Stadium* + *Narendra Modi Stadium* → **53 matches**) with exact **Total, Batting 1st Won, Chasing Won, No Result, and Chase Win %** (calculated strictly on decided matches).
  - **Condition-Based Toss Recommendation:** Automatically recommends **Bat First** vs. **Bowl First** using live dew risk and venue chase bias.
  - **Team Comparison Matrix:** Dynamic Elo ratings (`K=24`), Last-5/Last-10 rolling form, Head-to-Head record, and Avg 1st/2nd Innings scores & bowling runs/wicket.
- **2️⃣ 1st Innings Par Score Predictor:**
  - Separate `Overs (0–19)` and `Balls (0–5)` inputs (no decimal rollover bugs, works from `0.0` overs).
  - Projects final score, expected range (`±16 runs`), and **vs. Par** delta against the venue's historical 1st-innings average.
- **3️⃣ 2nd Innings Live Chase Predictor:**
  - Real-time win probability using current score, balls left, wickets left, CRR, RRR, H2H, rolling form, and venue chase bias.
  - **Official Cricket Rules:** Excludes **wides** from legal balls faced and strike rate (`extras_type NOT LIKE '%wides%'`).
  - **Global Recent T20 Form:** Displays batters' last-180-day form across T20I/BBL/SA20/ILT20.

---

## 🧠 Machine Learning Models (Zero Data Leakage)

All models are evaluated using **match-wise `GroupShuffleSplit`** so deliveries from the same match never appear in both train and test sets.

| Model | File | Algorithm | Validation Metrics |
| :--- | :--- | :--- | :--- |
| **Live Chase Predictor v2** | `src/win_predictor_v2.pkl` | `HistGradientBoostingClassifier` | **75.77% Accuracy** \| **0.8523 ROC-AUC** |
| **1st Innings Par Score** | `src/innings1_predictor.pkl` | `HistGradientBoostingRegressor` | **16.11 MAE (runs)** \| **0.5581 R²** |
| **Pre-Match / Toss Predictor** | `src/prematch_predictor.pkl` | `HistGradientBoostingClassifier` | **53.28% Accuracy** \| **0.5401 ROC-AUC** |

> *Honest Modeling Note:* Pre-match T20 prediction carries high natural variance (~53–56% accuracy) with zero in-match ball data. Pairing it with the 0.8523 ROC-AUC live chase model illustrates real-world signal progression across a match lifecycle.

---

## 🏗️ Architecture & Database Schema

- **Database:** PostgreSQL (`criciq_db`) — Star Schema (`fact_delivery`, `fact_match`, `fact_global_t20_form`, `dim_team`, `dim_venue`, `dim_player`).
- **ML Pipeline:** `scikit-learn`, `pandas`, `numpy`, `joblib`, `sqlalchemy`.
- **Frontend & Live Data:** `streamlit`, Open-Meteo Weather API.

---

## 🚀 Quickstart

### 1. Clone the Repository
```bash
git clone [https://github.com/Vansh-Ghanchi/CricIQ.git](https://github.com/Vansh-Ghanchi/CricIQ.git)
cd CricIQ