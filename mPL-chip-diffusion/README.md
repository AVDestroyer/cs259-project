# Coarse-to-fine placement with ChipDiffusion

This project compares a flat ChipDiffusion placement with one coarse-to-fine pass over the **same** clustered netlist. The stages prepare a 512-standard-cell-cluster graph, build a 512→256→128→64 hierarchy with hMetis, sample at a chosen level, expand and partially denoise up to 512, then score all final placements on the original graph. Macros and ports stay separate at every level. See [PLAN.md](PLAN.md) for the mathematical design.

Run commands below from `mPL-chip-diffusion/`. The default input is IBM01. Put matching `ibm01.def` and `ibm01.lef` under `initialize/data/raw/ibm01/`, the official hMetis executable at `initialize/data/tools/hmetis`, and the Large-v2 checkpoint at `checkpoints/large-v2/large-v2.ckpt`. Install ChipDiffusion's Python dependencies in `.venv`.

## Entire pipeline

```bash
bash scripts/run_pipeline.sh
```

This prepares the graph, builds the hierarchy, runs flat 512 plus starts at 256, 128, and 64, then writes `mPL/vcycle/data/pipeline-guidance-all/comparison.json`. Flat and mPL both use upstream `opt` guidance by default. Each run gets 1,000 denoiser calls, with 100 calls per refinement level; all final placements receive the same scheduled legalizer. Set `PREPARE_INPUTS=0` to reuse an existing graph and hierarchy. Optional `RUN_INTERPOLATION_CONTROLS=1` adds interpolation-only runs; `RUN_WEIGHTED=1` adds weighted-interpolation runs.

Common script settings are `DEVICE`, `SEED`, `NOISE_T`, `RENOISE` (`1` or `0`; default `1`), `REFINE_STEPS`, `TOTAL_DENOISER_CALLS`, `GUIDANCE` (`all`, `final`, or `none`; default `all`), `INTERPOLATION` (`parent` or `weighted`), `LEGALIZER` (`scheduled` or `none`), `LEGALIZE_STEPS`, `BENCHMARK_DIR`, `HMETIS_BIN`, `GRAPH_DIR`, `GRAPH_INDEX`, `HIERARCHY_DIR`, and `OUTPUT_DIR`:

```bash
NOISE_T=0.1 SEED=7 TOTAL_DENOISER_CALLS=1200 bash scripts/run_pipeline.sh
RENOISE=0 bash scripts/run_pipeline.sh
```

## Compare one starting level with flat ChipDiffusion

Use an existing graph and hierarchy to compare one mPL schedule against flat 512 sampling. The script checks that the hierarchy's finest graph is the exact graph used for both placements and scoring. In the default `all` guidance mode, it matches denoiser-call and guidance-optimization budgets and uses the same checkpoint, seed, and final legalizer. It writes per-seed comparisons before and after legalization, plus a `summary.json` with HPWL improvement, legality, and runtime.

```bash
bash scripts/evaluate_start.sh --start 256 --seed 91
```

`--start` accepts `64`, `128`, or `256`; repeat `--seed` for paired trials, and use `--device cpu|cuda`, `--guidance all|final|none`, `--no-renoise`, or `--output DIR` as needed. The default is one seed, CUDA, and `all` guidance for both flat and mPL. Settings such as `TOTAL_DENOISER_CALLS` (1000), `REFINE_STEPS` (100), `NOISE_T` (0.2), `RENOISE` (1), `INTERPOLATION` (`parent`), and `LEGALIZER` (`scheduled`) can be set as environment variables. Results go to `mPL/vcycle/data/eval-start<start>-guidance-all/` by default, with `-no-renoise` appended when disabled. Use `--guidance none` to reproduce the earlier unguided comparison. A single seed is a pipeline check; use several seeds for a performance claim.

To test whether guiding only the final 256→512 refinement helps, run the same seed twice with separate output directories:

```bash
bash scripts/evaluate_start.sh --start 64 --seed 91 --device cpu --guidance all --output mPL/vcycle/data/start64-guided-all
bash scripts/evaluate_start.sh --start 64 --seed 91 --device cpu --guidance final --output mPL/vcycle/data/start64-guided-final
```

In `final` mode, flat sampling is guided throughout its single stage, while mPL guides only its 512-level refinement. Compare each run's `seed_91/prelegalization.json` and `seed_91/postlegalization.json`. Upstream `opt` guidance adds 10 Adam steps per guided reverse step by default, so CPU runtime can be substantially longer. Guidance does not retrain the checkpoint.

## Run stages separately

1. **Prepare and check the netlist.** `prepare_ibm.py` calls ChipDiffusion's parser and hMetis to create `initialize/data/processed/graph/raw.cluster512.v1/graph0.pickle` and `output0.pickle`. The graph adapter normalizes the graph, reconstructs multi-pin nets, and checks pin-aware HPWL. `output0.pickle` supplies benchmark reference coordinates for checking and fixed ports; movable model input is zeroed.

   ```bash
   .venv/bin/python initialize/prepare_ibm.py
   .venv/bin/python initialize/graph_adapter.py initialize/data/processed/graph/raw.cluster512.v1/graph0.pickle initialize/data/processed/graph/raw.cluster512.v1/output0.pickle
   ```

   Use `--benchmark-dir`, `--hmetis`, or `--limit -1` with `prepare_ibm.py` for other inputs or all circuits.

2. **Build the hierarchy.** hMetis partitions only standard-cell clusters; each coarser graph preserves area and keeps macros and ports as singletons. `mPL/hierarchy/data/` contains `level_*.pt`, adjacent `parent_*_to_*.pt` maps, and `manifest.json`. If hMetis leaves parts empty, the builder splits large groups to reach the requested counts and records the repair.

   ```bash
   .venv/bin/python mPL/hierarchy/build_hierarchy.py
   ```

   Options: `--graph`, `--placement`, `--hmetis`, `--output`, `--nruns` (default 25).

3. **Place.** `--start 512` is the flat baseline; `64`, `128`, or `256` samples that level first, then expands and denoises each finer graph. `parent` interpolation copies parent centers; `weighted` places non-anchor children from connected anchors. `--noise-t` controls added cosine noise and the reverse schedule's starting time (default 0.2), and `--refine-steps` controls reverse updates (default 100). `--no-renoise` skips the initial forward-noise injection at every refinement while keeping the positive-time reverse schedule and guidance. This makes the model treat the unnoised interpolation as a sample at `noise_t`; the reverse sampler can still inject stochastic noise. These defaults have not been tuned.

   ```bash
   .venv/bin/python mPL/vcycle/main.py --start 512 --output mPL/vcycle/data/flat-guided
   .venv/bin/python mPL/vcycle/main.py --start 256 --output mPL/vcycle/data/mpl256-guided
   ```

   Other options: `--interpolation parent|weighted`, `--refine diffusion|none`, `--no-renoise`, `--guidance all|final|none` (default `all`; `--guidance-final` is an alias for `final`), `--full-steps` (default 1000), `--legalizer scheduled|none`, `--legalize-steps` (default 5000), `--seed`, `--device`, `--checkpoint`, `--config`, `--hierarchy`, and `--output`. `--refine none` is the interpolation-only control.

4. **Compare on the original 512-level graph.** Every `sample0.pkl` must use that graph's vertex order. The file matches ChipDiffusion's output: a NumPy `[V, 2]` array of physical lower-left coordinates. `prelegalization.pkl`, normalized stage tensors, and `metrics.json` are also saved with each run.

   ```bash
   .venv/bin/python mPL/evaluation/evaluate.py \
     --sample flat=mPL/vcycle/data/flat-guided/sample0.pkl \
     --sample mpl256=mPL/vcycle/data/mpl256-guided/sample0.pkl \
     --baseline flat --output mPL/vcycle/data/guided-comparison.json
   ```

   Use `--graph` and `--placement` to select another prepared netlist. Evaluation reports pin-aware HPWL, legality, boundary violations, fixed-port displacement, and HPWL change against the baseline. The evaluator also provides `--verify-hierarchy DIR --verify-only` and `--summary-root DIR --start K --expected-calls N --seed S`; `scripts/evaluate_start.sh` calls these modes for graph checks and seed summaries.

The hierarchy and placement-format round-trip have been checked locally. The saved IBM01 comparison was unguided; guided comparisons have not yet been run.
