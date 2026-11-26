#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATASETS_ROOT="${DATASETS_ROOT:-$PROJECT_ROOT/datasets}"
START_SCRIPT="${START_SCRIPT:-$SCRIPT_DIR/start_ascend_910b2.sh}"

if [[ ! -d "$DATASETS_ROOT" ]]; then
  echo "Datasets root not found: $DATASETS_ROOT" >&2
  exit 1
fi

if [[ ! -f "$START_SCRIPT" ]]; then
  echo "Ascend training entry script not found: $START_SCRIPT" >&2
  exit 1
fi

TOTAL_RUNS=0

for object_dir in "$DATASETS_ROOT"/*; do
  [[ -d "$object_dir" ]] || continue

  object_name="$(basename "$object_dir")"
  test_root="$object_dir/test"
  ground_truth_root="$object_dir/ground_truth"

  if [[ ! -d "$test_root" ]]; then
    echo "Skipping $object_name: missing test directory at $test_root" >&2
    continue
  fi

  if [[ ! -d "$ground_truth_root" ]]; then
    echo "Skipping $object_name: missing ground_truth directory at $ground_truth_root" >&2
    continue
  fi

  for anomaly_dir in "$test_root"/*; do
    [[ -d "$anomaly_dir" ]] || continue

    anomaly_name="$(basename "$anomaly_dir")"
    if [[ "$anomaly_name" == "good" ]]; then
      continue
    fi

    mask_dir="$ground_truth_root/$anomaly_name"
    if [[ ! -d "$mask_dir" ]]; then
      echo "Skipping $object_name/$anomaly_name: missing ground truth at $mask_dir" >&2
      continue
    fi

    TOTAL_RUNS=$((TOTAL_RUNS + 1))
    echo "[$TOTAL_RUNS] Ascend training OBJECT_NAME=$object_name ANOMALY_NAME=$anomaly_name"
    echo "    INSTANCE_DIR=$anomaly_dir"
    echo "    MASK_DIR=$mask_dir"

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      continue
    fi

    OBJECT_NAME="$object_name" \
    ANOMALY_NAME="$anomaly_name" \
    INSTANCE_DIR="$anomaly_dir" \
    MASK_DIR="$mask_dir" \
    bash "$START_SCRIPT"
  done
done

if [[ "$TOTAL_RUNS" -eq 0 ]]; then
  echo "No trainable object/anomaly pairs found under $DATASETS_ROOT" >&2
  exit 1
fi

echo "Completed $TOTAL_RUNS Ascend training job(s)."
