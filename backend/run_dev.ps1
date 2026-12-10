# Run the backend locally against SQLite (no Docker/Postgres needed).
# For Postgres, set $env:DATABASE_URL first (see .env.example) --
# `docker compose up postgres` from this directory provisions one.
$env:PYTHONPATH = (Resolve-Path "$PSScriptRoot\..").Path
& "$PSScriptRoot\..\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --app-dir "$PSScriptRoot" --port 8000
