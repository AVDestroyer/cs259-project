#!/usr/bin/env bash
# mPL / flat ChipDiffusion on already-clustered IBM circuits.
# Reuses existing cluster512 graphs + hierarchy tensors; does NOT run hMetis.
# Runs start levels 512, 256, 128, 64 with a matched 1000-denoiser-call budget.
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
checkpoint="${CHECKPOINT:?CHECKPOINT is required}"
config="${CONFIG:-$project_dir/checkpoints/large-v2/config.yaml}"
results_root="${RESULTS_ROOT:?RESULTS_ROOT is required}"
device="${DEVICE:-cuda}"
seed="${SEED:-91}"
total_calls="${TOTAL_DENOISER_CALLS:-1000}"
refine_steps="${REFINE_STEPS:-100}"
legalizer="${LEGALIZER:-scheduled}"
legalize_steps="${LEGALIZE_STEPS:-5000}"
interpolation="${INTERPOLATION:-parent}"
noise_t="${NOISE_T:-0.2}"
starts_csv="${STARTS:-512,256,128,64}"
circuits_csv="${CIRCUITS:-ibm01,ibm02,ibm03,ibm04,ibm05,ibm06,ibm07,ibm08,ibm09,ibm10,ibm11,ibm12,ibm13,ibm14,ibm15,ibm16,ibm17,ibm18}"

if [[ ! -f "$checkpoint" || ! -f "$config" ]]; then
  echo "Missing checkpoint/config: $checkpoint / $config" >&2
  exit 2
fi
if [[ ! -d "$cluster_root" ]]; then
  echo "Missing clustered IBM root: $cluster_root" >&2
  exit 2
fi

mkdir -p "$results_root"
summary_csv="$results_root/timings.csv"
echo "circuit,diffusion_512_seconds,diffusion_256_seconds,diffusion_128_seconds,diffusion_64_seconds,diffusion_total_seconds,wall_seconds,status" \
  > "$summary_csv"

echo "==== START $(date -Is) ====" | tee "$results_root/run.log"
echo "cluster_root=$cluster_root" | tee -a "$results_root/run.log"
echo "checkpoint=$checkpoint" | tee -a "$results_root/run.log"
echo "config=$config" | tee -a "$results_root/run.log"
echo "starts=$starts_csv total_calls=$total_calls seed=$seed legalizer=$legalizer" | tee -a "$results_root/run.log"
overall_start=$(date +%s)

IFS=',' read -r -a circuits <<< "$circuits_csv"
IFS=',' read -r -a starts <<< "$starts_csv"

placement_name() {
  local start="$1"
  if (( start == 512 )); then
    echo flat
  else
    echo "mpl${start}"
  fi
}

for circuit in "${circuits[@]}"; do
  circuit_start=$(date +%s)
  src_dir="$cluster_root/$circuit"
  circuit_dir="$results_root/$circuit"
  mkdir -p "$circuit_dir"/{placements,logs}

  echo "==== $circuit $(date -Is) ====" | tee -a "$results_root/run.log"

  circuit_num="${circuit#ibm}"
  graph_index=$((10#$circuit_num - 1))
  graph="$src_dir/data/processed/graph/raw.cluster512.v1/graph${graph_index}.pickle"
  placement="$src_dir/data/processed/graph/raw.cluster512.v1/output${graph_index}.pickle"
  hierarchy="$src_dir/hierarchy"

  if [[ ! -f "$graph" || ! -f "$placement" ]]; then
    echo "$circuit missing graph pickles" | tee -a "$results_root/run.log"
    echo "$circuit,,,,,,,missing_graph" >> "$summary_csv"
    continue
  fi
  if [[ ! -d "$hierarchy" || ! -f "$hierarchy/level_512.pt" ]]; then
    echo "$circuit missing hierarchy/level_512.pt" | tee -a "$results_root/run.log"
    echo "$circuit,,,,,,,missing_hierarchy" >> "$summary_csv"
    continue
  fi

  ln -sfn "$graph" "$circuit_dir/graph.pickle"
  ln -sfn "$placement" "$circuit_dir/placement.pickle"
  ln -sfn "$hierarchy" "$circuit_dir/hierarchy"

  declare -A diff_seconds
  diff_seconds[512]=""
  diff_seconds[256]=""
  diff_seconds[128]=""
  diff_seconds[64]=""
  samples=()
  any_ok=0
  any_fail=0

  for start in "${starts[@]}"; do
    case "$start" in
      512) rounds=0 ;;
      256) rounds=1 ;;
      128) rounds=2 ;;
      64) rounds=3 ;;
      *)
        echo "unsupported start=$start" >&2
        exit 2
        ;;
    esac
    full_steps=$((total_calls - rounds * refine_steps))
    if (( full_steps < 1 )); then
      echo "TOTAL_DENOISER_CALLS must exceed rounds * REFINE_STEPS" >&2
      exit 2
    fi

    # Skip starts that need missing hierarchy levels (e.g. ibm07 lacks level_64).
    missing_level=0
    for need in 512 256 128 64; do
      if (( need >= start )) && [[ ! -f "$hierarchy/level_${need}.pt" ]]; then
        missing_level=1
        break
      fi
    done
    if (( missing_level == 1 )); then
      echo "$circuit start=$start skipped (missing hierarchy level)" | tee -a "$results_root/run.log"
      diff_seconds[$start]=""
      any_fail=1
      continue
    fi

    name="$(placement_name "$start")"
    out="$circuit_dir/placements/$name"
    diff_start=$(date +%s)
    set +e
    PYTHONUNBUFFERED=1 "$python_bin" mPL/vcycle/main.py \
      --hierarchy "$hierarchy" \
      --checkpoint "$checkpoint" \
      --config "$config" \
      --start "$start" \
      --refine diffusion \
      --interpolation "$interpolation" \
      --noise-t "$noise_t" \
      --full-steps "$full_steps" \
      --refine-steps "$refine_steps" \
      --legalizer "$legalizer" \
      --legalize-steps "$legalize_steps" \
      --seed "$seed" \
      --device "$device" \
      --output "$out" \
      >"$circuit_dir/logs/${name}.log" 2>&1
    diff_rc=$?
    set -e
    diff_end=$(date +%s)
    diff_seconds[$start]=$((diff_end - diff_start))
    echo "$circuit ${name}_seconds=${diff_seconds[$start]} rc=$diff_rc" | tee -a "$results_root/run.log"
    if (( diff_rc == 0 )) && [[ -f "$out/sample0.pkl" ]]; then
      any_ok=1
      samples+=(--sample "$name=$out/sample0.pkl")
    else
      any_fail=1
    fi
  done

  diffusion_total=0
  for start in "${starts[@]}"; do
    if [[ -n "${diff_seconds[$start]}" ]]; then
      diffusion_total=$((diffusion_total + diff_seconds[$start]))
    fi
  done

  circuit_end=$(date +%s)
  wall_seconds=$((circuit_end - circuit_start))

  if (( any_ok == 1 )); then
    baseline=flat
    if [[ ! -f "$circuit_dir/placements/flat/sample0.pkl" ]]; then
      # Fall back to the coarsest successful start as baseline label.
      for start in 512 256 128 64; do
        name="$(placement_name "$start")"
        if [[ -f "$circuit_dir/placements/$name/sample0.pkl" ]]; then
          baseline="$name"
          break
        fi
      done
    fi
    set +e
    PYTHONUNBUFFERED=1 "$python_bin" mPL/evaluation/evaluate.py \
      --graph "$graph" \
      --placement "$placement" \
      --baseline "$baseline" \
      "${samples[@]}" \
      --output "$circuit_dir/comparison.json" \
      >"$circuit_dir/logs/evaluate.log" 2>&1
    set -e
  fi

  if (( any_ok == 1 && any_fail == 0 )); then
    status=ok
  elif (( any_ok == 1 )); then
    status=partial
  else
    status=diffusion_failed
  fi

  echo "$circuit,${diff_seconds[512]},${diff_seconds[256]},${diff_seconds[128]},${diff_seconds[64]},$diffusion_total,$wall_seconds,$status" \
    | tee -a "$summary_csv"
done

overall_end=$(date +%s)
echo "TOTAL_WALL_SECONDS=$((overall_end - overall_start))" | tee -a "$results_root/run.log"
echo "==== DONE $(date -Is) ====" | tee -a "$results_root/run.log"
