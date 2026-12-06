# Generative chip placement

Upstream implementations, pinned as Git submodules:

- [ChipDiffusion](chipdiffusion/README.md) — [paper](https://proceedings.mlr.press/v267/lee25y.html)
- [FlowPlace](flowplace/README.md) — [paper](https://arxiv.org/abs/2604.23658)
- [DDPOPlace](ddpoplace/README.md) — [implementation report](DDPO_IMPLEMENTATION_REPORT.md), [code and results review](DDPOPLACE_REVIEW.md)

For a fresh checkout, use `git clone --recurse-submodules <this-project-url>`, or run `git submodule update --init --recursive` after cloning.

Start each command block from the parent project directory on a machine with a CUDA GPU and Conda. Each repository supplies its own `environment.yaml` (Python 3.10.4, PyTorch 2.2.1). The commands below use the upstream implementations and settings. The DDPOPlace block stages a temporary run copy and saves its checkpoints at the project root; the other upstream commands write inside their corresponding repositories.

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

### PEKO and PEKU synthetic data

From the parent project directory, after creating the ChipDiffusion Conda environment above:

```bash
conda activate chipdiffusion
PYTHONPATH=chipdiffusion python data-gen-peko/generate_parallel.py versions@_global_=v1
PYTHONPATH=chipdiffusion python data-gen-peku/generate_parallel.py versions@_global_=v1
```

The scripts live in this parent project. They write ChipDiffusion-compatible datasets to its ignored `data-gen/outputs/peko.61` and `data-gen/outputs/peku.61` directories so its unmodified loader can find them. Each defaults to 40,000 training and 2,000 validation examples. To train, run the `diffusion/train_graph.py` command above from `chipdiffusion`, replacing `task=v1.61` with `task=peko.61` or `task=peku.61`. The default configs use 256 cells and illustrative net-degree counts; set `gen_params.num_cells` and `gen_params.net_degree_counts` to the desired benchmark statistics. Reproducing the papers' original benchmark distributions requires their ISPD98 net-degree vectors. PEKU's fraction of randomly connected nets is `gen_params.alpha` (default `0.05`).

## DDPOPlace fine-tuning on PEKO or PEKU data

First generate the chosen dataset above and train a ChipDiffusion `continuous_diffusion` model on it. For example, from the project root:

```bash
cd chipdiffusion
conda activate chipdiffusion
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py method=train_large task=peko.61 logger.wandb=False
cd ..
```

This writes a checkpoint under `chipdiffusion/logs/diffusion_debug/peko.61.train_large.61/`; `best.ckpt` is selected by ChipDiffusion's validation diffusion loss. Use `task=peku.61` for PEKU. The model architecture must match DDPOPlace's default large graph diffusion model.

The following commands run the **released DDPOPlace trainer** on that same dataset and load the trained ChipDiffusion weights. Set `DATASET=peku.61` to use PEKU instead. Run this block from the project root, after the chosen dataset and checkpoint exist:

```bash
PROJECT_ROOT="$(pwd)"
DATASET=peko.61
DATASET_DIR="$PROJECT_ROOT/chipdiffusion/data-gen/outputs/$DATASET"
CKPT="$PROJECT_ROOT/chipdiffusion/logs/diffusion_debug/${DATASET}.train_large.61/best.ckpt"
ls -l "$DATASET_DIR/config.yaml" "$CKPT"

conda env create -f ddpoplace/environment.yaml  # skip if already created
conda activate DDPOPlace

RUN_DIR="$(mktemp -d /tmp/ddpoplace-run.XXXXXX)"
git -C "$PROJECT_ROOT/ddpoplace" archive HEAD | tar -x -C "$RUN_DIR"
mkdir -p "$RUN_DIR/data-gen/outputs"
ln -s "$DATASET_DIR" "$RUN_DIR/data-gen/outputs/$DATASET"
cd "$RUN_DIR"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py \
    method=ddpo task="$DATASET" mode@_global_=ddpo \
    from_checkpoint="$CKPT" log_dir="$PROJECT_ROOT/ddpoplace-runs" \
    time_stamp=run1 logger.wandb=False
```

Check the startup log for the exact message `successfully loaded state dict for model`; if it is absent, stop because the checkpoint may not have loaded. Change `time_stamp` for another run. DDPOPlace reads synthetic data relative to its own source directory, so the temporary source copy and data link let it use ChipDiffusion's pickles without modifying either submodule. Checkpoints go to `ddpoplace-runs/<task>.ddpo.61/run1/`. The temporary source copy can be removed after training; the checkpoints remain at the project root. The [review](DDPOPLACE_REVIEW.md) identifies implementation issues to account for when interpreting results, and the default legality gate may reject many trajectories on tightly packed PEKO/PEKU layouts. The command and Hydra overrides were checked in a temporary source copy, but training has not been run end to end because this checkout has no generated dataset or trained checkpoint yet.

## FlowPlace

```bash
cd flowplace
conda env create -f environment.yaml
conda activate flowplace
bash scripts/gen_training_data.sh
bash scripts/train_flow_matching.sh
```

The generator writes the paper's mask-guided `mask.61` synthetic dataset (40,000 training and 2,000 validation circuits by default). The training script uses a uniform prior and 1,000,000 training steps. It also loads the `iccad2015-s0` benchmark test set **before training starts**, even though optimization uses synthetic data. Prepare ICCAD2015 and its converted PyG graphs using the upstream README and `benchmark_utils` notebooks first. The script's comment suggests `test_every=0` to skip testing, but that alone does not bypass the unconditional test-set load in `train_graph_with_test.py`.

Both training programs enable Weights & Biases by default. Configure the entity/project in their upstream configs if using it; ChipDiffusion commands above disable it. For FlowPlace without W&B, use `WANDB_MODE=disabled bash scripts/train_flow_matching.sh` instead of the final command above.
