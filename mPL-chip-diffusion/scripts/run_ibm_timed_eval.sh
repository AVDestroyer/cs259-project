#!/usr/bin/env bash
# Timed IBM mPL eval: re-cluster each circuit, build hierarchy, place at 256/128/64.
# Records separate wall times for (1) initial 512 clustering, (2) hierarchy hMetis,
# and (3) diffusion placement (including scheduled legalization).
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

ibm_src="${IBM_SRC:-$repo_root/chipdiffusion/benchmarks/ibm}"
hmetis_bin="${HMETIS_BIN:-$project_dir/initialize/data/tools/hmetis}"
checkpoint="${CHECKPOINT:-$project_dir/checkpoints/large-v2/large-v2.ckpt}"
config="${CONFIG:-$project_dir/checkpoints/large-v2/config.yaml}"
results_root="${RESULTS_ROOT:-$repo_root/mPL-eval-results-ibm}"
device="${DEVICE:-cuda}"
seed="${SEED:-91}"
noise_t="${NOISE_T:-0.2}"
refine_steps="${REFINE_STEPS:-100}"
total_calls="${TOTAL_DENOISER_CALLS:-1000}"
legalizer="${LEGALIZER:-scheduled}"
legalize_steps="${LEGALIZE_STEPS:-5000}"
interpolation="${INTERPOLATION:-parent}"
circuits_csv="${CIRCUITS:-ibm01,ibm02,ibm03,ibm04,ibm05,ibm06,ibm07,ibm08,ibm09,ibm10,ibm11,ibm12,ibm13,ibm14,ibm15,ibm16,ibm17,ibm18}"

if [[ ! -x "$hmetis_bin" ]]; then
  echo "Missing hMetis executable: $hmetis_bin" >&2
  exit 2
fi
if [[ ! -f "$checkpoint" || ! -f "$config" ]]; then
  echo "Missing checkpoint/config under checkpoints/large-v2/" >&2
  exit 2
fi
if [[ ! -d "$ibm_src" ]]; then
  echo "Missing IBM source benchmarks: $ibm_src" >&2
  exit 2
fi

mkdir -p "$results_root"
summary_csv="$results_root/timings.csv"
echo "circuit,cluster_seconds,hierarchy_seconds,hmetis_total_seconds,diffusion_256_seconds,diffusion_128_seconds,diffusion_64_seconds,diffusion_total_seconds,wall_seconds,status" \
  > "$summary_csv"

echo "==== START $(date -Is) ====" | tee "$results_root/run.log"
overall_start=$(date +%s)

IFS=',' read -r -a circuits <<< "$circuits_csv"
for circuit in "${circuits[@]}"; do
  circuit_start=$(date +%s)
  circuit_dir="$results_root/$circuit"
  rm -rf "$circuit_dir"
  mkdir -p "$circuit_dir"/{raw/"$circuit",data,hierarchy,placements,logs}

  echo "==== $circuit $(date -Is) ====" | tee -a "$results_root/run.log"
  if [[ ! -d "$ibm_src/$circuit" ]]; then
    echo "$circuit,<<<<<<<MISSING>>>>>>>" | tee -a "$results_root/run.log"
    echo "$circuit,,,,,,,,missing_source" >> "$summary_csv"
    continue
  fi
  # Fresh single-circuit raw tree so clustering cannot reuse prior pickles.
  cp -a "$ibm_src/$circuit/." "$circuit_dir/raw/$circuit/"

  # --- (1) Initial 512 clustering (ChipDiffusion parser + hMetis) ---
  cluster_start=$(date +%s)
  set +e
  PYTHONUNBUFFERED=1 "$python_bin" initialize/prepare_ibm.py \
    --benchmark-dir "$circuit_dir/raw" \
    --data-dir "$circuit_dir/data" \
    --hmetis "$hmetis_bin" \
    --limit 1 \
    --name v1 \
    >"$circuit_dir/logs/cluster.log" 2>&1
  cluster_rc=$?
  set -e
  cluster_end=$(date +%s)
  cluster_seconds=$((cluster_end - cluster_start))
  echo "$circuit cluster_seconds=$cluster_seconds rc=$cluster_rc" | tee -a "$results_root/run.log"
  if (( cluster_rc != 0 )); then
    echo "$circuit,$cluster_seconds,,,,,,,cluster_failed" >> "$summary_csv"
    continue
  fi

  graph_dir="$circuit_dir/data/processed/graph/raw.cluster512.v1"
  # pickle index is ibm number - 1 even for a single-circuit raw tree
  circuit_num="${circuit#ibm}"
  graph_index=$((10#$circuit_num - 1))
  graph="$graph_dir/graph${graph_index}.pickle"
  placement="$graph_dir/output${graph_index}.pickle"
  if [[ ! -f "$graph" || ! -f "$placement" ]]; then
    echo "$circuit missing graph pickles at $graph" | tee -a "$results_root/run.log"
    echo "$circuit,$cluster_seconds,,,,,,,missing_graph" >> "$summary_csv"
    continue
  fi

  # --- (2) Hierarchy build 512→256→128→64 (hMetis) ---
  hier_start=$(date +%s)
  set +e
  PYTHONUNBUFFERED=1 "$python_bin" mPL/hierarchy/build_hierarchy.py \
    --graph "$graph" \
    --placement "$placement" \
    --hmetis "$hmetis_bin" \
    --output "$circuit_dir/hierarchy" \
    >"$circuit_dir/logs/hierarchy.log" 2>&1
  hier_rc=$?
  set -e
  hier_end=$(date +%s)
  hierarchy_seconds=$((hier_end - hier_start))
  hmetis_total=$((cluster_seconds + hierarchy_seconds))
  echo "$circuit hierarchy_seconds=$hierarchy_seconds rc=$hier_rc" | tee -a "$results_root/run.log"
  if (( hier_rc != 0 )); then
    echo "$circuit,$cluster_seconds,$hierarchy_seconds,$hmetis_total,,,,,hierarchy_failed" >> "$summary_csv"
    continue
  fi

  # --- (3) Diffusion placement at 256 / 128 / 64 (matched denoiser budget) ---
  declare -A diff_seconds=([256]=0 [128]=0 [64]=0)
  diffusion_ok=1
  for start in 256 128 64; do
    case "$start" in
      256) rounds=1 ;;
      128) rounds=2 ;;
      64) rounds=3 ;;
    esac
    full_steps=$((total_calls - rounds * refine_steps))
    out="$circuit_dir/placements/mpl${start}"
    diff_start=$(date +%s)
    set +e
    PYTHONUNBUFFERED=1 "$python_bin" mPL/vcycle/main.py \
      --hierarchy "$circuit_dir/hierarchy" \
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
      >"$circuit_dir/logs/mpl${start}.log" 2>&1
    diff_rc=$?
    set -e
    diff_end=$(date +%s)
    diff_seconds[$start]=$((diff_end - diff_start))
    echo "$circuit mpl${start}_seconds=${diff_seconds[$start]} rc=$diff_rc" | tee -a "$results_root/run.log"
    if (( diff_rc != 0 )); then
      diffusion_ok=0
      break
    fi
  done

  diffusion_total=$((diff_seconds[256] + diff_seconds[128] + diff_seconds[64]))
  circuit_end=$(date +%s)
  wall_seconds=$((circuit_end - circuit_start))

  if (( diffusion_ok == 1 )); then
    # Score the three mPL placements on the original 512 graph (baseline = mpl256).
    set +e
    PYTHONUNBUFFERED=1 "$python_bin" mPL/evaluation/evaluate.py \
      --graph "$graph" \
      --placement "$placement" \
      --baseline mpl256 \
      --sample "mpl256=$circuit_dir/placements/mpl256/sample0.pkl" \
      --sample "mpl128=$circuit_dir/placements/mpl128/sample0.pkl" \
      --sample "mpl64=$circuit_dir/placements/mpl64/sample0.pkl" \
      --output "$circuit_dir/comparison.json" \
      >"$circuit_dir/logs/evaluate.log" 2>&1
    set -e
    status=ok
  else
    status=diffusion_failed
  fi

  echo "$circuit,$cluster_seconds,$hierarchy_seconds,$hmetis_total,${diff_seconds[256]},${diff_seconds[128]},${diff_seconds[64]},$diffusion_total,$wall_seconds,$status" \
    | tee -a "$summary_csv"
done

overall_end=$(date +%s)
echo "TOTAL_WALL_SECONDS=$((overall_end - overall_start))" | tee -a "$results_root/run.log"
echo "==== DONE $(date -Is) ====" | tee -a "$results_root/run.log"
