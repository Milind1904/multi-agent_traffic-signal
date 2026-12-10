import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class UserCreate(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class RunCreate(BaseModel):
    method: str
    demand: str = "normal_day"
    seed: str = "42"


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    method: str
    demand: str
    seed: str
    status: str
    created_at: datetime.datetime
    finished_at: Optional[datetime.datetime] = None
    vehicles_completed: Optional[int] = None
    avg_travel_time_s: Optional[float] = None
    avg_queue_length: Optional[float] = None
    throughput_veh_per_s: Optional[float] = None
    fairness_variance: Optional[float] = None
    total_reward: Optional[float] = None
    error: Optional[str] = None
