"""Backend settings, read from environment variables (see .env.example).

DATABASE_URL defaults to a local SQLite file so the backend is runnable
without any extra infrastructure; set it to a postgresql:// URL (the
docker-compose.yml here provisions one) for the Postgres-backed run
history the project plan calls for -- SQLAlchemy's ORM makes this a
config change, not a code change.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'backend' / 'traffic_marl.db'}")
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-secret-change-in-production")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
JWT_ALGORITHM = "HS256"

PYTHON_EXE = os.environ.get("TRAFFIC_MARL_PYTHON", str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"))
WORKER_SCRIPT = str(Path(__file__).resolve().parent / "worker.py")

CHECKPOINTS = {
    "fixed_time": None,
    "independent_ppo": str(REPO_ROOT / "training" / "logs" / "independent_ppo_normal_day.pt"),
    "vdn": str(REPO_ROOT / "training" / "logs" / "vdn_normal_day.pt"),
    "graph_attention": str(REPO_ROOT / "training" / "logs" / "graph_attention_normal_day.pt"),
    "demand_gated_gnn": str(REPO_ROOT / "training" / "logs" / "demand_gated_gnn_normal_day.pt"),
}
