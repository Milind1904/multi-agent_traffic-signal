# Backend (Phase 5)

FastAPI service that loads one of the project's trained checkpoints,
steps the real SUMO/TraCI simulation, and streams the live run over a
WebSocket -- plus JWT auth and a Postgres-backed (SQLite in local dev)
run history, per the project plan's Section 3 architecture.

## Architecture

- **One OS process per simulation run** (`app/worker.py`), not a thread
  or an in-process TraCI connection -- `traci` is a process-global
  singleton, so concurrent runs would otherwise clobber each other's
  SUMO connection. `SimulationManager` (`app/simulation_manager.py`)
  spawns the worker, tails its stdout (newline-delimited JSON, one line
  per sim step) on a background thread, and fans each line out to any
  WebSocket clients subscribed to that run.
- **REST** (`app/routers/runs.py`, `auth.py`): register/login (JWT),
  list available methods, start/list/inspect/stop a run. Starting a run
  returns immediately with a `run_id`; the simulation runs in the
  background.
- **WebSocket** (`app/routers/ws.py`): `GET /ws/runs/{run_id}?token=...`
  streams `{"type": "tick", ...}` messages (vehicle positions, signal
  phases, live per-agent queues) as the simulation proceeds, then one
  final `{"type": "done", "metrics": {...}}` and closes.
- **Database** (`app/models.py`, SQLAlchemy): `User`, `Run` (one row per
  simulation, final Section-2.4 metrics attached on completion).

## Running locally (SQLite, no Docker needed)

```powershell
cd backend
..\.venv\Scripts\pip install -r requirements.txt
.\run_dev.ps1
```

Then, e.g. with `curl` or the interactive docs at `http://localhost:8000/docs`:

```powershell
curl -X POST http://localhost:8000/auth/register -H "Content-Type: application/json" -d '{"username":"demo","password":"demo1234"}'
# -> {"access_token": "...", "token_type": "bearer"}

curl -X POST http://localhost:8000/runs -H "Authorization: Bearer <token>" -H "Content-Type: application/json" -d '{"method":"graph_attention","demand":"incident_day","seed":"42"}'
# -> {"id": "<run_id>", "status": "running", ...}
```

Then open a WebSocket to `ws://localhost:8000/ws/runs/<run_id>?token=<token>`
to watch it stream.

## Running with Postgres (Docker)

```powershell
docker compose up --build
```

**Not verified in this environment** (no Docker installed on the
machine this was built on) -- build it and sanity-check `/health`,
register/login, and a short run before relying on it. The Dockerfile
installs SUMO via apt so the container can run both the API and the
worker subprocess.

## Known gaps / next steps

- Run cancellation sends a termination signal to the worker process;
  on an unclean kill the underlying SUMO child process could in
  principle be left orphaned -- not yet stress-tested.
- No rate limiting or per-user concurrent-run cap -- fine for a demo,
  not for a multi-user deployment.
- `CHECKPOINTS` in `app/config.py` hardcodes the canonical Phase
  2/3/4 checkpoint paths; if you retrain, the backend auto-picks up
  the new files at those same paths (no code change needed), or edit
  the dict to point elsewhere.
