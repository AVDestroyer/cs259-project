#!/usr/bin/env bash
# Flat-512 ChipDiffusion baseline on already-clustered IBM circuits.
# Reuses existing cluster512 graphs + hierarchy level_512.pt; does NOT run hMetis.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "$project_dir/.." && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-}"
if [[ -z "$python_bin" ]]; then
  if [[ -x "$project_dir/.venv/bin/python" ]]; then
    python_bin="$project_dir/.venv/bin/python"
  else
    python_bin="$(command -v python)"
  fi
fi

cluster_root="${CLUSTER_ROOT:-$repo_root/mPL-eval-results-ibm}"
checkpoint="${CHECKPOINT:-$project_dir/checkpoints/large-v2/large-v2.ckpt}"
config="${CONFIG:-$project_dir/checkpoints/large-v2/config.yaml}"
results_root="${RESULTS_ROOT:-$repo_root/mPL-eval-results-ibm-flat512}"
device="${DEVICE:-cuda}"
seed="${SEED:-91}"
total_calls="${TOTAL_DENOISER_CALLS:-1000}"
legalizer="${LEGALIZER:-scheduled}"
legalize_steps="${LEGALIZE_STEPS:-5000}"
circuits_csv="${CIRCUITS:-ibm01,ibm02,ibm03,ibm04,ibm05,ibm06,ibm07,ibm08,ibm09,ibm10,ibm11,ibm12,ibm13,ibm14,ibm15,ibm16,ibm17,ibm18}"

if [[ ! -f "$checkpoint" || ! -f "$config" ]]; then
  echo "Missing checkpoint/config under checkpoints/large-v2/" >&2
  exit 2
fi
if [[ ! -d "$cluster_root" ]]; then
  echo "Missing clustered IBM root: $cluster_root" >&2
  exit 2
fi

mkdir -p "$results_root"
summary_csv="$results_root/timings.csv"
echo "circuit,diffusion_512_seconds,wall_seconds,normalized_hpwl,legality,boundary_violations,denoiser_calls,status" \
  > "$summary_csv"

echo "==== START $(date -Is) ====" | tee "$results_root/run.log"
echo "cluster_root=$cluster_root" | tee -a "$results_root/run.log"
echo "checkpoint=$checkpoint" | tee -a "$results_root/run.log"
echo "total_calls=$total_calls seed=$seed legalizer=$legalizer" | tee -a "$results_root/run.log"
overall_start=$(date +%s)

IFS=',' read -r -a circuits <<< "$circuits_csv"
for circuit in "${circuits[@]}"; do
  circuit_start=$(date +%s)
  src_dir="$cluster_root/$circuit"
  circuit_dir="$results_root/$circuit"
  mkdir -p "$circuit_dir"/{placements/flat,logs}

  echo "==== $circuit $(date -Is) ====" | tee -a "$results_root/run.log"

  circuit_num="${circuit#ibm}"
  graph_index=$((10#$circuit_num - 1))
  graph="$src_dir/data/processed/graph/raw.cluster512.v1/graph${graph_index}.pickle"
  placement="$src_dir/data/processed/graph/raw.cluster512.v1/output${graph_index}.pickle"
  hierarchy="$src_dir/hierarchy"
  level512="$hierarchy/level_512.pt"

  if [[ ! -f "$graph" || ! -f "$placement" ]]; then
    echo "$circuit missing graph pickles" | tee -a "$results_root/run.log"
    echo "$circuit,,,,,,,missing_graph" >> "$summary_csv"
    continue
  fi
  if [[ ! -f "$level512" ]]; then
    echo "$circuit missing level_512.pt (no hMetis re-run)" | tee -a "$results_root/run.log"
    echo "$circuit,,,,,,,missing_level512" >> "$summary_csv"
    continue
  fi

  # Symlink inputs into the result tree for provenance (no data copies of large tensors).
  ln -sfn "$graph" "$circuit_dir/graph.pickle"
  ln -sfn "$placement" "$circuit_dir/placement.pickle"
  ln -sfn "$hierarchy" "$circuit_dir/hierarchy"

  out="$circuit_dir/placements/flat"
  diff_start=$(date +%s)
  set +e
  PYTHONUNBUFFERED=1 "$python_bin" mPL/vcycle/main.py \
    --hierarchy "$hierarchy" \
    --checkpoint "$checkpoint" \
    --config "$config" \
    --start 512 \
    --refine diffusion \
    --interpolation parent \
    --full-steps "$total_calls" \
    --refine-steps 100 \
    --legalizer "$legalizer" \
    --legalize-steps "$legalize_steps" \
    --seed "$seed" \
    --device "$device" \
    --output "$out" \
    >"$circuit_dir/logs/flat512.log" 2>&1
  diff_rc=$?
  set -e
  diff_end=$(date +%s)
  diffusion_seconds=$((diff_end - diff_start))
  echo "$circuit flat512_seconds=$diffusion_seconds rc=$diff_rc" | tee -a "$results_root/run.log"

  circuit_end=$(date +%s)
  wall_seconds=$((circuit_end - circuit_start))

  hpwl=""
  legality=""
  boundary=""
  calls=""
  if (( diff_rc == 0 )) && [[ -f "$out/metrics.json" ]]; then
    read -r hpwl legality boundary calls < <(
      "$python_bin" - "$out/metrics.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
f = m["final"]
print(f["normalized_hpwl"], f["legality"], f["boundary_violations"], m["denoiser_calls"])
PY
    )
    set +e
    PYTHONUNBUFFERED=1 "$python_bin" mPL/evaluation/evaluate.py \
      --graph "$graph" \
      --placement "$placement" \
      --baseline flat \
      --sample "flat=$out/sample0.pkl" \
      --output "$circuit_dir/comparison.json" \
      >"$circuit_dir/logs/evaluate.log" 2>&1
    set -e
    status=ok
  else
    status=diffusion_failed
  fi

  echo "$circuit,$diffusion_seconds,$wall_seconds,$hpwl,$legality,$boundary,$calls,$status" \
    | tee -a "$summary_csv"
done

overall_end=$(date +%s)
echo "TOTAL_WALL_SECONDS=$((overall_end - overall_start))" | tee -a "$results_root/run.log"
echo "==== DONE $(date -Is) ====" | tee -a "$results_root/run.log"
