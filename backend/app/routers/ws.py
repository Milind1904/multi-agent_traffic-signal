from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Run
from app.security import decode_access_token
from app.simulation_manager import manager

router = APIRouter()


@router.websocket("/ws/runs/{run_id}")
async def stream_run(websocket: WebSocket, run_id: str, token: str = Query(...)):
    username = decode_access_token(token)
    if username is None:
        await websocket.close(code=4401)
        return

    db: Session = SessionLocal()
    try:
        run = db.query(Run).filter(Run.id == run_id).first()
    finally:
        db.close()
    if run is None:
        await websocket.close(code=4404)
        return

    await websocket.accept()

    if run.status == "failed":
        await websocket.send_json({"type": "error", "message": run.error or "run failed"})
        await websocket.close()
        return
    if run.status != "running":
        await websocket.send_json({
            "type": "done",
            "metrics": {
                "vehicles_completed": run.vehicles_completed,
                "avg_travel_time_s": run.avg_travel_time_s,
                "avg_queue_length": run.avg_queue_length,
                "throughput_veh_per_s": run.throughput_veh_per_s,
                "fairness_variance": run.fairness_variance,
            },
            "total_reward": run.total_reward,
        })
        await websocket.close()
        return

    queue = manager.subscribe(run_id)
    if queue is None:
        await websocket.close(code=4404)
        return

    handle = manager.get_handle(run_id)
    if handle and handle.last_tick:
        await websocket.send_json(handle.last_tick)

    try:
        while True:
            data = await queue.get()
            await websocket.send_json(data)
            if data.get("type") in ("done", "error"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        manager.unsubscribe(run_id, queue)
