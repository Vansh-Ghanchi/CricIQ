# One-command CricIQ v2 launcher (PostgreSQL MVs + Power BI views + Streamlit)
$ErrorActionPreference = "Stop"

Write-Host "1/3 Refreshing PostgreSQL materialized views & stats..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe src/db_maintenance.py --refresh-only

Write-Host "2/3 Ensuring Power BI views & syncing ML metrics/calibration..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe src/bi_sync.py

Write-Host "3/3 Launching Streamlit dashboard on http://localhost:8501 ..." -ForegroundColor Green
Write-Host "    (Every ML prediction, replay & 2027 simulation auto-syncs to PostgreSQL for Power BI DirectQuery)" -ForegroundColor DarkGray
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501
