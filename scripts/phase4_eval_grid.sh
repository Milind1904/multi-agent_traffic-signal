#!/bin/bash
set -e
cd "C:/Users/Milind/Desktop/traffic"
PY=".venv/Scripts/python.exe"
OUT="training/logs/phase4_eval_grid.txt"
> "$OUT"

run() {
  method=$1; demand=$2; seed=$3; ckpt=$4
  echo "### $method on $demand seed=$seed ###" >> "$OUT"
  if [ -z "$ckpt" ]; then
    $PY evaluation/run_policy.py --method "$method" --demand "$demand" --seed "$seed" 2>&1 | grep -v "^Warning:" >> "$OUT"
  else
    $PY evaluation/run_policy.py --method "$method" --demand "$demand" --checkpoint "$ckpt" --seed "$seed" 2>&1 | grep -v "^Warning:" >> "$OUT"
  fi
  echo "" >> "$OUT"
}

for seed in 42 7 123; do
  for demand in normal_day incident_day; do
    run fixed_time "$demand" "$seed" ""
    run independent_ppo "$demand" "$seed" "training/logs/independent_ppo_normal_day.pt"
    run vdn "$demand" "$seed" "training/logs/vdn_normal_day.pt"
    run graph_attention "$demand" "$seed" "training/logs/graph_attention_normal_day.pt"
    run demand_gated_gnn "$demand" "$seed" "training/logs/demand_gated_gnn_normal_day.pt"
  done
done

echo "ALL_DONE" >> "$OUT"
