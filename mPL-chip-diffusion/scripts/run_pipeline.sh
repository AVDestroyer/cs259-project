#!/usr/bin/env bash
# Prepare IBM01, build the hierarchy, run matched-budget placements, and compare them.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
benchmark_dir="${BENCHMARK_DIR:-$project_dir/initialize/data/raw}"
hmetis_bin="${HMETIS_BIN:-$project_dir/initialize/data/tools/hmetis}"
graph_dir="${GRAPH_DIR:-$project_dir/initialize/data/processed/graph/$(basename "$benchmark_dir").cluster512.v1}"
graph_index="${GRAPH_INDEX:-0}"
hierarchy_dir="${HIERARCHY_DIR:-$project_dir/mPL/hierarchy/data}"
guidance="${GUIDANCE:-all}"
renoise="${RENOISE:-1}"
renoise_suffix=""
no_renoise_args=()
if [[ "$renoise" == 0 ]]; then
  renoise_suffix="-no-renoise"
  no_renoise_args=(--no-renoise)
fi
output_dir="${OUTPUT_DIR:-$project_dir/mPL/vcycle/data/pipeline-guidance-${guidance}${renoise_suffix}}"
device="${DEVICE:-cuda}"
seed="${SEED:-91}"
noise_t="${NOISE_T:-0.2}"
refine_steps="${REFINE_STEPS:-100}"
total_calls="${TOTAL_DENOISER_CALLS:-1000}"
legalizer="${LEGALIZER:-scheduled}"
legalize_steps="${LEGALIZE_STEPS:-5000}"
interpolation="${INTERPOLATION:-parent}"
run_interpolation_controls="${RUN_INTERPOLATION_CONTROLS:-0}"
run_weighted="${RUN_WEIGHTED:-0}"
prepare_inputs="${PREPARE_INPUTS:-1}"

if [[ ! "$guidance" =~ ^(all|final|none)$ ]]; then
  echo "GUIDANCE must be all, final, or none" >&2
  exit 2
fi
if [[ ! "$renoise" =~ ^(0|1)$ ]]; then
  echo "RENOISE must be 0 or 1" >&2
  exit 2
fi

if [[ "$prepare_inputs" == "1" ]]; then
  "$python_bin" initialize/prepare_ibm.py \
    --benchmark-dir "$benchmark_dir" --hmetis "$hmetis_bin" --limit "$((graph_index + 1))"

  "$python_bin" mPL/hierarchy/build_hierarchy.py \
    --graph "$graph_dir/graph${graph_index}.pickle" \
    --placement "$graph_dir/output${graph_index}.pickle" \
    --hmetis "$hmetis_bin" --output "$hierarchy_dir"
fi

samples=()
for start in 512 256 128 64; do
  rounds=0
  case "$start" in
    256) rounds=1 ;;
    128) rounds=2 ;;
    64) rounds=3 ;;
  esac
  full_steps=$((total_calls - rounds * refine_steps))
  if (( full_steps < 1 )); then
    echo "TOTAL_DENOISER_CALLS must exceed 3 * REFINE_STEPS" >&2
    exit 2
  fi
  if (( start == 512 )); then
    name=flat
  else
    name="mpl${start}"
  fi
  "$python_bin" mPL/vcycle/main.py \
    --hierarchy "$hierarchy_dir" --start "$start" --refine diffusion \
    --interpolation "$interpolation" --noise-t "$noise_t" \
    --full-steps "$full_steps" --refine-steps "$refine_steps" \
    --guidance "$guidance" \
    "${no_renoise_args[@]}" \
    --legalizer "$legalizer" --legalize-steps "$legalize_steps" \
    --seed "$seed" --device "$device" --output "$output_dir/$name"
  samples+=(--sample "$name=$output_dir/$name/sample0.pkl")
done

if [[ "$run_interpolation_controls" == "1" ]]; then
  for start in 256 128 64; do
    name="interpolate${start}"
    "$python_bin" mPL/vcycle/main.py \
      --hierarchy "$hierarchy_dir" --start "$start" --refine none \
      --interpolation parent --full-steps "$total_calls" \
      --guidance "$guidance" \
      "${no_renoise_args[@]}" \
      --legalizer "$legalizer" --legalize-steps "$legalize_steps" \
      --seed "$seed" --device "$device" --output "$output_dir/$name"
    samples+=(--sample "$name=$output_dir/$name/sample0.pkl")
  done
fi

if [[ "$run_weighted" == "1" ]]; then
  for start in 256 128 64; do
    case "$start" in
      256) rounds=1 ;;
      128) rounds=2 ;;
      64) rounds=3 ;;
    esac
    full_steps=$((total_calls - rounds * refine_steps))
    name="weighted${start}"
    "$python_bin" mPL/vcycle/main.py \
      --hierarchy "$hierarchy_dir" --start "$start" --refine diffusion \
      --interpolation weighted --noise-t "$noise_t" \
      --full-steps "$full_steps" --refine-steps "$refine_steps" \
      --guidance "$guidance" \
      "${no_renoise_args[@]}" \
      --legalizer "$legalizer" --legalize-steps "$legalize_steps" \
      --seed "$seed" --device "$device" --output "$output_dir/$name"
    samples+=(--sample "$name=$output_dir/$name/sample0.pkl")
  done
fi

"$python_bin" mPL/evaluation/evaluate.py \
  --graph "$graph_dir/graph${graph_index}.pickle" \
  --placement "$graph_dir/output${graph_index}.pickle" \
  --baseline flat --output "$output_dir/comparison.json" "${samples[@]}"
