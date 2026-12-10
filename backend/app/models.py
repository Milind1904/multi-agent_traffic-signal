import datetime
import uuid

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.db import Base


def _uuid():
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=_uuid)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    runs = relationship("Run", back_populates="user")


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False)
    method = Column(String, nullable=False)
    demand = Column(String, nullable=False)
    seed = Column(String, nullable=False, default="42")
    status = Column(String, nullable=False, default="running")  # running | finished | stopped | failed
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    finished_at = Column(DateTime, nullable=True)

    vehicles_completed = Column(Integer, nullable=True)
    avg_travel_time_s = Column(Float, nullable=True)
    avg_queue_length = Column(Float, nullable=True)
    throughput_veh_per_s = Column(Float, nullable=True)
    fairness_variance = Column(Float, nullable=True)
    total_reward = Column(Float, nullable=True)
    error = Column(Text, nullable=True)

    user = relationship("User", back_populates="runs")
