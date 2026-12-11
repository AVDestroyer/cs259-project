#!/usr/bin/env bash
# Compare flat ChipDiffusion with one mPL start on the same saved hierarchy.
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

usage() {
  cat <<'EOF'
Usage: bash scripts/evaluate_start.sh --start 64|128|256 [--seed N ...] [--device cpu|cuda] [--guidance all|final|none] [--no-renoise] [--output DIR]

Uses one prepared 512-cluster graph and its saved hierarchy. For each seed, runs
flat ChipDiffusion and the selected mPL schedule with equal denoiser-call budgets,
then compares placements before and after the same final legalization.
Both use upstream opt guidance on every diffusion step by default.
With --guidance final, flat sampling is guided and only mPL's 512-level
refinement is guided. Use --guidance none for the previous unguided comparison.
--guidance-final is an alias for --guidance final.
--no-renoise skips initial forward noise at each mPL refinement; reverse steps still run.

Environment options: PYTHON_BIN, GRAPH_DIR, GRAPH_INDEX, HIERARCHY_DIR,
CHECKPOINT, CONFIG, TOTAL_DENOISER_CALLS, REFINE_STEPS, NOISE_T, RENOISE (1|0),
INTERPOLATION (parent|weighted), LEGALIZER (scheduled|none), LEGALIZE_STEPS.
EOF
}

start=""
seeds=()
device="${DEVICE:-cuda}"
guidance="${GUIDANCE:-all}"
renoise="${RENOISE:-1}"
output_dir=""
while (($#)); do
  case "$1" in
    --start|--seed|--device|--output|--guidance)
      if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in
        --start) start="$2" ;;
        --seed) seeds+=("$2") ;;
        --device) device="$2" ;;
        --output) output_dir="$2" ;;
        --guidance) guidance="$2" ;;
      esac
      shift 2 ;;
    --guidance-final) guidance=final; shift ;;
    --no-renoise) renoise=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! "$start" =~ ^(64|128|256)$ ]]; then
  echo "--start must be 64, 128, or 256" >&2
  exit 2
fi
if [[ "$device" != cpu && "$device" != cuda ]]; then
  echo "--device must be cpu or cuda" >&2
  exit 2
fi
if [[ ! "$guidance" =~ ^(all|final|none)$ ]]; then
  echo "--guidance must be all, final, or none" >&2
  exit 2
fi
if [[ ! "$renoise" =~ ^(0|1)$ ]]; then
  echo "RENOISE must be 0 or 1" >&2
  exit 2
fi
if ((${#seeds[@]} == 0)); then seeds=(91); fi
for seed in "${seeds[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then echo "Seeds must be nonnegative integers" >&2; exit 2; fi
done

python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
graph_dir="${GRAPH_DIR:-$project_dir/initialize/data/processed/graph/raw.cluster512.v1}"
graph_index="${GRAPH_INDEX:-0}"
hierarchy_dir="${HIERARCHY_DIR:-$project_dir/mPL/hierarchy/data}"
checkpoint="${CHECKPOINT:-$project_dir/checkpoints/large-v2/large-v2.ckpt}"
config="${CONFIG:-$project_dir/checkpoints/large-v2/config.yaml}"
total_calls="${TOTAL_DENOISER_CALLS:-1000}"
refine_steps="${REFINE_STEPS:-100}"
noise_t="${NOISE_T:-0.2}"
interpolation="${INTERPOLATION:-parent}"
legalizer="${LEGALIZER:-scheduled}"
legalize_steps="${LEGALIZE_STEPS:-5000}"
renoise_suffix=""
no_renoise_args=()
if [[ "$renoise" == 0 ]]; then
  renoise_suffix="-no-renoise"
  no_renoise_args=(--no-renoise)
fi
output_dir="${output_dir:-$project_dir/mPL/vcycle/data/eval-start${start}-guidance-${guidance}${renoise_suffix}}"
graph="$graph_dir/graph${graph_index}.pickle"
placement="$graph_dir/output${graph_index}.pickle"

if [[ ! "$total_calls" =~ ^[0-9]+$ || ! "$refine_steps" =~ ^[0-9]+$ || ! "$legalize_steps" =~ ^[0-9]+$ ]]; then
  echo "Step counts must be nonnegative integers" >&2; exit 2
fi
case "$start" in
  256) rounds=1 ;;
  128) rounds=2 ;;
  64) rounds=3 ;;
esac
mpl_full_steps=$((total_calls - rounds * refine_steps))
if ((mpl_full_steps < 1 || refine_steps < 1 || total_calls < 1)); then
  echo "Budget must leave at least one initial step and one step per refinement level" >&2
  exit 2
fi
if [[ ! "$interpolation" =~ ^(parent|weighted)$ || ! "$legalizer" =~ ^(scheduled|none)$ ]]; then
  echo "Invalid INTERPOLATION or LEGALIZER value" >&2; exit 2
fi
if [[ "$legalizer" == scheduled ]] && ((legalize_steps < 1)); then
  echo "Scheduled legalization needs positive LEGALIZE_STEPS" >&2; exit 2
fi
for path in "$graph" "$placement" "$hierarchy_dir/level_512.pt" "$hierarchy_dir/level_${start}.pt" "$checkpoint" "$config"; do
  if [[ ! -f "$path" ]]; then echo "Missing input: $path" >&2; exit 2; fi
done

# Verify graph identity before spending time on either model run.
"$python_bin" mPL/evaluation/evaluate.py \
  --graph "$graph" --placement "$placement" \
  --verify-hierarchy "$hierarchy_dir" --verify-only

mkdir -p "$output_dir"
for seed in "${seeds[@]}"; do
  seed_dir="$output_dir/seed_$seed"
  for method in flat mpl; do
    if [[ "$method" == flat ]]; then
      method_start=512
      full_steps="$total_calls"
    else
      method_start="$start"
      full_steps="$mpl_full_steps"
    fi
    "$python_bin" mPL/vcycle/main.py \
      --hierarchy "$hierarchy_dir" --checkpoint "$checkpoint" --config "$config" \
      --start "$method_start" --full-steps "$full_steps" \
      --refine-steps "$refine_steps" --noise-t "$noise_t" \
      --interpolation "$interpolation" --legalizer "$legalizer" \
      --legalize-steps "$legalize_steps" --seed "$seed" --device "$device" \
      --guidance "$guidance" \
      "${no_renoise_args[@]}" \
      --output "$seed_dir/$method"
  done
  "$python_bin" mPL/evaluation/evaluate.py \
    --graph "$graph" --placement "$placement" --baseline flat \
    --sample "flat=$seed_dir/flat/prelegalization.pkl" \
    --sample "mpl=$seed_dir/mpl/prelegalization.pkl" \
    --output "$seed_dir/prelegalization.json"
  "$python_bin" mPL/evaluation/evaluate.py \
    --graph "$graph" --placement "$placement" --baseline flat \
    --sample "flat=$seed_dir/flat/sample0.pkl" \
    --sample "mpl=$seed_dir/mpl/sample0.pkl" \
    --output "$seed_dir/postlegalization.json"
done

summary_seed_args=()
for seed in "${seeds[@]}"; do summary_seed_args+=(--seed "$seed"); done
"$python_bin" mPL/evaluation/evaluate.py \
  --summary-root "$output_dir" --start "$start" \
  --expected-calls "$total_calls" "${summary_seed_args[@]}" \
  --output "$output_dir/summary.json"
