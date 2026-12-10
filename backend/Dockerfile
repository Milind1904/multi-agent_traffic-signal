# Backend API + simulation worker. Installs SUMO + the project's full
# Python stack so a run container can both serve the API and spawn
# worker.py subprocesses. NOTE: this Dockerfile is provided but
# untested in this environment (no Docker available here to build it
# against) -- review before relying on it for a real deployment.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    sumo sumo-tools sumo-doc build-essential \
    && rm -rf /var/lib/apt/lists/*
ENV SUMO_HOME=/usr/share/sumo

WORKDIR /srv/traffic

COPY requirements.txt requirements.txt
COPY backend/requirements.txt backend-requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -r backend-requirements.txt

COPY . .

ENV PYTHONPATH=/srv/traffic
ENV TRAFFIC_MARL_PYTHON=python3

WORKDIR /srv/traffic/backend
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
