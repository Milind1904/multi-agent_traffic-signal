#!/bin/bash
set -e
cd "C:/Users/Milind/Desktop/traffic"
PY=".venv/Scripts/python.exe"

$PY training/train.py --method graph_attention --demand normal_day --episodes 150 \
  --run-name graph_attention_normal_day_k1 --seed 42 --comm-k 1

$PY training/train.py --method demand_gated_gnn --demand normal_day --episodes 150 \
  --run-name demand_gated_gnn_normal_day_k1 --seed 42 --comm-k 1

echo "K1_TRAINING_DONE"
