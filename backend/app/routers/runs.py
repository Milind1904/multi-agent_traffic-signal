import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import CHECKPOINTS
from app.db import get_db
from app.deps import get_current_user
from app.models import Run, User
from app.schemas import RunCreate, RunOut
from app.simulation_manager import manager

router = APIRouter(tags=["runs"])

DEMANDS = ["normal_day", "incident_day"]


@router.get("/methods")
def list_methods():
    return [
        {"method": m, "has_checkpoint": m == "fixed_time" or bool(ckpt)}
        for m, ckpt in CHECKPOINTS.items()
    ]


@router.post("/runs", response_model=RunOut, status_code=status.HTTP_201_CREATED)
def create_run(payload: RunCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if payload.method not in CHECKPOINTS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown method '{payload.method}'")
    if payload.demand not in DEMANDS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown demand '{payload.demand}'")

    run_id = str(uuid.uuid4())
    run = Run(id=run_id, user_id=user.id, method=payload.method, demand=payload.demand,
              seed=payload.seed, status="running")
    db.add(run)
    db.commit()
    db.refresh(run)

    manager.start(run_id, payload.method, payload.demand, payload.seed)
    return run


@router.get("/runs", response_model=list[RunOut])
def list_runs(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return db.query(Run).filter(Run.user_id == user.id).order_by(Run.created_at.desc()).all()


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    run = db.query(Run).filter(Run.id == run_id, Run.user_id == user.id).first()
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    return run


@router.post("/runs/{run_id}/stop", response_model=RunOut)
def stop_run(run_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    run = db.query(Run).filter(Run.id == run_id, Run.user_id == user.id).first()
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    if run.status != "running":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Run is already '{run.status}'")
    if not manager.stop(run_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Run is not active in this server process")
    return run
