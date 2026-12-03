# Generative chip placement

Upstream implementations, pinned as Git submodules:

- [ChipDiffusion](chipdiffusion/README.md) — [paper](https://proceedings.mlr.press/v267/lee25y.html)
- [FlowPlace](flowplace/README.md) — [paper](https://arxiv.org/abs/2604.23658)

For a fresh checkout, use `git clone --recurse-submodules <this-project-url>`, or run `git submodule update --init --recursive` after cloning.

Start each command block from the parent project directory on a machine with a CUDA GPU and Conda. Each repository supplies its own `environment.yaml` (Python 3.10.4, PyTorch 2.2.1). The commands below use the upstream implementations and settings. Dataset generation, training, and checkpoints write inside the corresponding repository.

## ChipDiffusion

```bash
cd chipdiffusion
conda env create -f environment.yaml
conda activate chipdiffusion
PYTHONPATH=. python data-gen/generate_parallel.py versions@_global_=v1
PYTHONPATH=. python data-gen/generate_parallel.py versions@_global_=v2 num_train_samples=5000 num_val_samples=2500
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py method=train_large task=v1.61 logger.wandb=False
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python diffusion/train_graph.py method=finetune_large task=v2.61 mode@_global_=finetune from_checkpoint=v1.61.train_large.61/step_3000000.ckpt logger.wandb=False
```

The `v1` generator defaults to 40,000 training and 2,000 validation circuits. Pretraining runs for 3,000,000 steps; the `v2` fine-tuning command uses its 3,000,000-step checkpoint. The upstream README also gives `v0` generation for dataset ablations and evaluation commands for IBM/ISPD benchmarks. Check that fine-tuning prints `successfully loaded state dict for model` before continuing; otherwise it may start from random weights.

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
