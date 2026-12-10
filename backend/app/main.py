import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db import Base, engine
from app.routers import auth, runs, ws
from app.simulation_manager import manager

app = FastAPI(title="Traffic-MARL Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    Base.metadata.create_all(bind=engine)
    manager.bind_loop(asyncio.get_event_loop())


app.include_router(auth.router)
app.include_router(runs.router)
app.include_router(ws.router)


@app.get("/health")
def health():
    return {"status": "ok"}
