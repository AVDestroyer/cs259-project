# Generative chip placement

Upstream and project code used for the results in this repository:

- [ChipDiffusion](chipdiffusion/README.md) — [paper](https://proceedings.mlr.press/v267/lee25y.html)
- [mPL-chip-diffusion](mPL-chip-diffusion/) — multi-level (hierarchical) ChipDiffusion placement

For a fresh checkout, use `git clone --recurse-submodules https://github.com/AVDestroyer/cs259-project.git`, or run `git submodule update --init --recursive` after cloning.

Start each command block from the parent project directory on a machine with a CUDA GPU and Conda. ChipDiffusion supplies `environment.yaml` (Python 3.10.4, PyTorch 2.2.1).

## ChipDiffusion

```bash
cd chipdiffusion
conda env create -f environment.yaml
conda activate chipdiffusion
PYTHONPATH=. python data-gen/generate_parallel.py versions@_global_=v1
PYTHONPATH=. python data-gen/generate_parallel.py versions@_global_=v2 num_train_samples=5000 num_val_samples=2500
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py method=train_large task=v1.61 logger.wandb=False
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py method=finetune_large task=v2.61 mode@_global_=finetune from_checkpoint=v1.61.train_large.61/step_3000000.ckpt train_steps=250000 logger.wandb=False
```

The `v1` generator defaults to 40,000 training and 2,000 validation circuits. Pretraining runs for 3,000,000 steps; the `v2` fine-tuning command uses its 3,000,000-step checkpoint and runs for the paper's reported 250,000 steps. The upstream `finetune` config defaults to 500,000 steps, so the explicit override matches the paper's training budget. The upstream README also gives `v0` generation for dataset ablations and evaluation commands for IBM/ISPD benchmarks. Check that fine-tuning prints `successfully loaded state dict for model` before continuing; otherwise it may start from random weights.

### Download Large+v2 checkpoint

ChipDiffusion releases the *Large+v2* weights on [Google Drive](https://drive.google.com/drive/folders/16b8RkVwMqcrlV_55JKwgprv-DevZOX8v?usp=sharing). Place the `large-v2` directory under ChipDiffusion's `logs/diffusion_debug/` so eval and fine-tune commands can use `from_checkpoint=large-v2/large-v2.ckpt`. For mPL scripts, also copy or symlink that directory into `mPL-chip-diffusion/checkpoints/`.

```bash
cd chipdiffusion
conda activate chipdiffusion
# requires: pip install gdown
mkdir -p logs/diffusion_debug
gdown --folder "https://drive.google.com/drive/folders/16b8RkVwMqcrlV_55JKwgprv-DevZOX8v" \
  -O logs/diffusion_debug
# Expect: logs/diffusion_debug/large-v2/large-v2.ckpt and config.yaml
ls -l logs/diffusion_debug/large-v2/

# For mPL-chip-diffusion:
mkdir -p ../mPL-chip-diffusion/checkpoints
ln -sfn "$(pwd)/logs/diffusion_debug/large-v2" ../mPL-chip-diffusion/checkpoints/large-v2
```

If the checkpoint loads correctly, training and evaluation print `successfully loaded state dict for model`. A message of only `successfully loaded model` usually means random weights were used instead (often from a config mismatch).

### PEKO and PEKU synthetic data

From the parent project directory, after creating the ChipDiffusion Conda environment above:

```bash
conda activate chipdiffusion
PYTHONPATH=chipdiffusion python data-gen-peko/generate_parallel.py versions@_global_=v1
PYTHONPATH=chipdiffusion python data-gen-peku/generate_parallel.py versions@_global_=v1
```

The scripts live in this parent project. They write ChipDiffusion-compatible datasets to its ignored `data-gen/outputs/peko.61` and `data-gen/outputs/peku.61` directories so its unmodified loader can find them. Each defaults to 40,000 training and 2,000 validation examples. The default configs use 256 cells and illustrative net-degree counts; set `gen_params.num_cells` and `gen_params.net_degree_counts` to the desired benchmark statistics. Reproducing the papers' original benchmark distributions requires their ISPD98 net-degree vectors. PEKU's fraction of randomly connected nets is `gen_params.alpha` (default `0.05`).

Fine-tune the released *Large+v2* checkpoint on either dataset for 100,000 steps (from `chipdiffusion/`):

```bash
cd chipdiffusion
conda activate chipdiffusion
# Assumes Large+v2 was downloaded as above
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py \
  method=finetune_large task=peko.61 mode@_global_=finetune \
  from_checkpoint=large-v2/large-v2.ckpt train_steps=100000 \
  print_every=2000 eval_every=10000 logger.wandb=False
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py \
  method=finetune_large task=peku.61 mode@_global_=finetune \
  from_checkpoint=large-v2/large-v2.ckpt train_steps=100000 \
  print_every=2000 eval_every=10000 logger.wandb=False
```

Checkpoints land under `logs/diffusion_debug/peko.61.finetune_large.61/` and `logs/diffusion_debug/peku.61.finetune_large.61/` (`best.ckpt` is selected by validation diffusion loss).

## Benchmarks: IBM and ISPD2005

All commands in this section run from `chipdiffusion/` with the ChipDiffusion Conda env active. Clustering needs the [hMetis 1.5](http://glaros.dtc.umn.edu/gkhome/metis/hmetis/overview) `hmetis` / `shmetis` binaries in the ChipDiffusion repo root (or on `PATH`). On 64-bit Ubuntu, install 32-bit runtime libs first (`sudo apt-get install -y libc6-i386 lib32stdc++6`).

### Download IBM (ICCAD04 DEF/LEF)

ChipDiffusion hosts a convenience copy of the IBM DEF/LEF files. Place them under `benchmarks/ibm/ibm01` … `ibm18` (each circuit directory should contain the matching `.lef` / `.def`):

```bash
cd chipdiffusion
conda activate chipdiffusion
mkdir -p benchmarks/ibm
# requires: pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1zRZHaaxyvi8K41CKv4-02JVPxscmvtxv" -O /tmp/ibm_lefdef
# Move/copy the ibm01..ibm18 folders into benchmarks/ibm/
cp -a /tmp/ibm_lefdef/. benchmarks/ibm/
ls benchmarks/ibm
```

### Process IBM into ChipDiffusion graph pickles

```bash
cd chipdiffusion
# place hmetis/shmetis in this directory (or configure parsing to find them)
PYTHONPATH=. python parsing/cluster.py
# optional: also build an unclustered view
PYTHONPATH=. python parsing/cluster.py num_clusters=0
```

This writes clustered pickles to `datasets/graph/ibm.cluster512.v1/` (and `ibm.cluster0.v1/` when `num_clusters=0`). For the macros-only evals in this repo (skip `ibm05`, which has no macros), build a filtered task directory that keeps indices `0–3` and `5–17`:

```bash
SRC=datasets/graph/ibm.cluster512.v1
DST=datasets/graph/ibm.cluster512.eval_macros
mkdir -p "$DST"
printf 'train_samples: 0\nval_samples: 17\nscale: 1\n' > "$DST/config.yaml"
for i in 0 1 2 3 5 6 7 8 9 10 11 12 13 14 15 16 17; do
  ln -sfn "$(pwd)/$SRC/graph${i}.pickle" "$DST/graph${i}.pickle"
  ln -sfn "$(pwd)/$SRC/output${i}.pickle" "$DST/output${i}.pickle"
done
```

Raw IBM LEF/DEF under `benchmarks/ibm/` are also what `mPL-chip-diffusion/scripts/run_ibm_timed_eval.sh` clusters from scratch.

### Download ISPD2005 (Bookshelf)

Contest archives are under [ISPD 2005](http://www.ispd.cc/contests/05/contest.htm). `adaptec1` / `adaptec3` live at the contest root; the rest are under `benchmarks/`:

```bash
cd chipdiffusion
ISPD_DIR="$(pwd)/benchmarks/ispd2005"
mkdir -p "$ISPD_DIR" /tmp/ispd_dl
cd /tmp/ispd_dl
BASE=http://www.ispd.cc/contests/05/ispd05-contest
for name in adaptec1 adaptec3; do
  wget -c "$BASE/${name}.tar.gz" -O "${name}.tar.gz"
done
for name in adaptec2 adaptec4 bigblue1 bigblue2 bigblue3 bigblue4; do
  wget -c "$BASE/benchmarks/${name}.tar.gz" -O "${name}.tar.gz"
done
for f in *.tar.gz; do tar -xzf "$f" -C "$ISPD_DIR"; done
```

Normalize so each circuit is `benchmarks/ispd2005/<name>/<name>.{nodes,nets,pl}` (some tarballs extract flat or leave `.gz` members):

```bash
cd chipdiffusion/benchmarks/ispd2005
for name in adaptec1 adaptec3; do
  mkdir -p "$name"
  for ext in aux nets nodes pl scl wts; do
    [[ -f "${name}.${ext}.gz" ]] && mv "${name}.${ext}.gz" "$name/"
    [[ -f "${name}.${ext}" ]] && mv "${name}.${ext}" "$name/"
  done
done
find . -name '*.gz' -exec gunzip -f {} +
# expect: adaptec1/adaptec1.nodes, …, bigblue4/bigblue4.pl
```

### Process ISPD2005 into ChipDiffusion graph pickles

```bash
cd chipdiffusion
PYTHONPATH=. python parsing/parse_bookshelf.py
# writes datasets/graph/ispd2005-s0/ (graph0..7 / output0..7, adaptec1-4 then bigblue1-4)
# optional convenience copy used by some configs:
cp -a datasets/graph/ispd2005-s0 datasets/graph/ispd2005
```

Filtered eval views (skip `bigblue2` = index 5; optionally also skip `bigblue4` = index 7):

```bash
SRC=datasets/graph/ispd2005-s0
# skip bigblue2 → ispd2005.eval_macros (7 circuits)
DST=datasets/graph/ispd2005.eval_macros
mkdir -p "$DST"
printf 'train_samples: 0\nval_samples: 7\nscale: 1\n' > "$DST/config.yaml"
for i in 0 1 2 3 4 6 7; do
  ln -sfn "$(pwd)/$SRC/graph${i}.pickle" "$DST/graph${i}.pickle"
  ln -sfn "$(pwd)/$SRC/output${i}.pickle" "$DST/output${i}.pickle"
done
# also skip bigblue4 → ispd2005.eval_macros_nobb4 (6 circuits)
DST=datasets/graph/ispd2005.eval_macros_nobb4
mkdir -p "$DST"
printf 'train_samples: 0\nval_samples: 6\nscale: 1\n' > "$DST/config.yaml"
for i in 0 1 2 3 4 6; do
  ln -sfn "$(pwd)/$SRC/graph${i}.pickle" "$DST/graph${i}.pickle"
  ln -sfn "$(pwd)/$SRC/output${i}.pickle" "$DST/output${i}.pickle"
done
```

## Reproducing repository results

The checked-in result directories are listed below. Commands assume the ChipDiffusion Conda env is active, IBM/ISPD graphs were prepared as in **Benchmarks: IBM and ISPD2005**, and *Large+v2* was installed as in **Download Large+v2 checkpoint**.

Shared macros-only eval overrides:

```bash
COMMON=(
  legalizer@_global_=opt-adam
  guidance@_global_=opt
  model.grad_descent_steps=20
  model.hpwl_guidance_weight=16e-4
  legalization.alpha_lr=8e-3
  legalization.hpwl_weight=12e-5
  legalization.legality_potential_target=0
  legalization.grad_descent_steps=20000
  macros_only=True
  logger.wandb=False
  seed=300
)
```

### ChipDiffusion macros-only (`chipdiffusion-eval-results*`)

From `chipdiffusion/`. Skip `ibm05` (no macros). Baseline ISPD skips `bigblue2`; PEKO/PEKU also skip `bigblue4`.

```bash
cd chipdiffusion
conda activate chipdiffusion

# large-v2 → chipdiffusion-eval-results/
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only from_checkpoint=large-v2/large-v2.ckpt \
  task=ibm.cluster512.eval_macros num_output_samples=17
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only from_checkpoint=large-v2/large-v2.ckpt \
  task=ispd2005.eval_macros num_output_samples=7

# PEKO → chipdiffusion-eval-results-peko/
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only_peko from_checkpoint=peko.61.finetune_large.61/best.ckpt \
  task=ibm.cluster512.eval_macros num_output_samples=17
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only_peko from_checkpoint=peko.61.finetune_large.61/best.ckpt \
  task=ispd2005.eval_macros_nobb4 num_output_samples=6

# PEKU → chipdiffusion-eval-results-peku/
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only_peku from_checkpoint=peku.61.finetune_large.61/best.ckpt \
  task=ibm.cluster512.eval_macros num_output_samples=17
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/eval.py "${COMMON[@]}" \
  method=eval_macro_only_peku from_checkpoint=peku.61.finetune_large.61/best.ckpt \
  task=ispd2005.eval_macros_nobb4 num_output_samples=6
```

Copy each run's `metrics.csv`, `config.yaml`, and logs from `logs/diffusion_debug/<task>.<method>.300/` into the matching `chipdiffusion-eval-results*` directory.

### mPL on IBM (`mPL-eval-results-ibm*`)

From `mPL-chip-diffusion/`, using the ChipDiffusion Conda env. Matched denoiser budget is 1000 calls per placement; legalization uses the scheduled legalizer.

```bash
cd mPL-chip-diffusion
conda activate chipdiffusion
export PYTHON_BIN="$(which python)"

# large-v2, re-cluster from raw IBM LEF/DEF, starts 256/128/64
# → mPL-eval-results-ibm/
CHECKPOINT="$(pwd)/checkpoints/large-v2/large-v2.ckpt" \
CONFIG="$(pwd)/checkpoints/large-v2/config.yaml" \
RESULTS_ROOT="$(pwd)/../mPL-eval-results-ibm" \
  bash scripts/run_ibm_timed_eval.sh

# flat-512 baseline on the clusters produced above (no hMetis)
# → mPL-eval-results-ibm-flat512/
CHECKPOINT="$(pwd)/checkpoints/large-v2/large-v2.ckpt" \
CONFIG="$(pwd)/checkpoints/large-v2/config.yaml" \
CLUSTER_ROOT="$(pwd)/../mPL-eval-results-ibm" \
RESULTS_ROOT="$(pwd)/../mPL-eval-results-ibm-flat512" \
  bash scripts/run_ibm_flat512_eval.sh

# PEKO / PEKU: all starts 512/256/128/64, reuse the same clusters
# → mPL-eval-results-ibm-peko/ and mPL-eval-results-ibm-peku/
CHECKPOINT="$(pwd)/../chipdiffusion/logs/diffusion_debug/peko.61.finetune_large.61/best.ckpt" \
CONFIG="$(pwd)/checkpoints/large-v2/config.yaml" \
CLUSTER_ROOT="$(pwd)/../mPL-eval-results-ibm" \
RESULTS_ROOT="$(pwd)/../mPL-eval-results-ibm-peko" \
  bash scripts/run_ibm_reuse_cluster_eval.sh

CHECKPOINT="$(pwd)/../chipdiffusion/logs/diffusion_debug/peku.61.finetune_large.61/best.ckpt" \
CONFIG="$(pwd)/checkpoints/large-v2/config.yaml" \
CLUSTER_ROOT="$(pwd)/../mPL-eval-results-ibm" \
RESULTS_ROOT="$(pwd)/../mPL-eval-results-ibm-peku" \
  bash scripts/run_ibm_reuse_cluster_eval.sh
```

`ibm07` may lack a level-64 hierarchy partition (hMetis failure); flat-512 and starts 256/128 still run when coarser levels exist. Timings and per-circuit metrics are written under each results directory (`timings.csv`, `*/placements/*/metrics.json`, `*/comparison.json`).
