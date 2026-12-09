#!/bin/bash
set -e
cd "C:/Users/Milind/Desktop/traffic"
PY=".venv/Scripts/python.exe"
OUT="training/logs/phase4_k1_eval.txt"
> "$OUT"

run() {
  method=$1; demand=$2; seed=$3; ckpt=$4
  echo "### $method(k1) on $demand seed=$seed ###" >> "$OUT"
  $PY evaluation/run_policy.py --method "$method" --demand "$demand" --checkpoint "$ckpt" --seed "$seed" --comm-k 1 2>&1 | grep -v "^Warning:" >> "$OUT"
  echo "" >> "$OUT"
}

run graph_attention normal_day 42 "training/logs/graph_attention_normal_day_k1.pt"
run demand_gated_gnn normal_day 42 "training/logs/demand_gated_gnn_normal_day_k1.pt"
for seed in 42 7 123; do
  run graph_attention incident_day "$seed" "training/logs/graph_attention_normal_day_k1.pt"
  run demand_gated_gnn incident_day "$seed" "training/logs/demand_gated_gnn_normal_day_k1.pt"
done

echo "K1_EVAL_DONE" >> "$OUT"
