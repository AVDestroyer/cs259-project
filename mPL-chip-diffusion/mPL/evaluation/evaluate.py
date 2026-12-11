"""Compare ChipDiffusion-format sample0.pkl placements on the original IBM graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import statistics
import sys

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "initialize"))
from graph_adapter import hpwl_from_nets, load_clustered_graph, _upstream_utils  # noqa: E402

DEFAULT_INPUT = PROJECT / "initialize/data/processed/graph/raw.cluster512.v1"


def load_physical_sample(path: Path, condition) -> torch.Tensor:
    """Invert ChipDiffusion's postprocess_placement to normalized center positions."""
    with path.open("rb") as stream:
        physical = np.asarray(pickle.load(stream))
    if physical.shape != (condition.num_nodes, 2) or not np.issubdtype(physical.dtype, np.number):
        raise ValueError(f"{path} must contain a numeric NumPy [V,2] placement")
    if not np.isfinite(physical).all():
        raise ValueError(f"{path} has nonfinite coordinates")
    chip = torch.as_tensor(condition.chip_size, dtype=torch.float32)
    if len(chip) == 4:
        offset, size = chip[:2], chip[2:] - chip[:2]
    elif len(chip) == 2:
        offset, size = torch.zeros(2), chip
    else:
        raise ValueError("chip_size must have two dimensions or four bounds")
    lower_left = torch.as_tensor(physical, dtype=torch.float32)
    return 2 * ((lower_left - offset) / size) - 1 + condition.x / 2


def score(x: torch.Tensor, prepared) -> dict:
    cond = prepared.condition
    if x.shape != cond.x.shape:
        raise ValueError("placement and graph shapes differ")
    upstream = _upstream_utils()
    hpwl_normalized, hpwl_physical = upstream.hpwl_fast(x, cond, normalized_hpwl=False)
    independent_hpwl = hpwl_from_nets(prepared.nets, x)
    if not math.isclose(hpwl_normalized, independent_hpwl, rel_tol=2e-5, abs_tol=1e-3):
        raise ValueError("pin-aware HPWL disagrees with the independent net reconstruction")
    is_movable = ~cond.is_ports
    low = x - cond.x / 2
    high = x + cond.x / 2
    outside = ((low < -1) | (high > 1)).any(dim=1) & is_movable
    port_delta = (x[cond.is_ports] - prepared.model_input[cond.is_ports]).abs()
    macro_mask = ~cond.is_macros | cond.is_ports
    return {
        "hpwl_normalized": hpwl_normalized,
        "hpwl_physical": hpwl_physical,
        "legality": float(upstream.check_legality_new(x, prepared.model_input, cond, cond.is_ports, score=True)),
        "macro_legality": float(upstream.check_legality_new(x, prepared.model_input, cond, macro_mask, score=True)),
        "boundary_violations": int(outside.sum()),
        "max_fixed_port_displacement_normalized": float(port_delta.max()) if port_delta.numel() else 0.0,
    }


def verify_hierarchy_graph(prepared, hierarchy: Path) -> None:
    """Reject scoring a different finest graph from the one used for sampling."""
    saved = torch.load(hierarchy / "level_512.pt", map_location="cpu", weights_only=False)["condition"]
    for key in ("x", "edge_index", "edge_attr", "edge_pin_id", "is_ports", "is_macros", "cluster_map"):
        if not torch.equal(prepared.condition[key], saved[key]):
            raise ValueError(f"hierarchy level_512.pt does not match the selected graph: {key}")
    if list(prepared.condition.chip_size) != list(saved.chip_size):
        raise ValueError("hierarchy chip size does not match the selected graph")


def summarize_runs(root: Path, start: int, expected_calls: int, seeds: list[int]) -> dict:
    """Aggregate paired flat/mPL comparisons already written by this evaluator."""
    records = []
    expected_guidance = None
    for seed in seeds:
        folder = root / f"seed_{seed}"
        flat_meta = json.loads((folder / "flat/metrics.json").read_text())
        mpl_meta = json.loads((folder / "mpl/metrics.json").read_text())
        if flat_meta["denoiser_calls"] != expected_calls or mpl_meta["denoiser_calls"] != expected_calls:
            raise ValueError(f"denoiser-call budget mismatch for seed {seed}")
        if flat_meta["start"] != 512 or mpl_meta["start"] != start:
            raise ValueError(f"starting-level mismatch for seed {seed}")
        if flat_meta["seed"] != seed or mpl_meta["seed"] != seed:
            raise ValueError(f"seed mismatch for seed {seed}")
        for key in ("checkpoint", "config", "hierarchy", "legalizer"):
            if flat_meta[key] != mpl_meta[key]:
                raise ValueError(f"{key} mismatch for seed {seed}")
        flat_guidance = flat_meta.get("guidance", "none")
        mpl_guidance = mpl_meta.get("guidance", "none")
        if flat_guidance != mpl_guidance:
            raise ValueError(f"guidance mode mismatch for seed {seed}")
        if expected_guidance is not None and flat_guidance != expected_guidance:
            raise ValueError("guidance mode differs across seeds")
        expected_guidance = flat_guidance
        if flat_guidance == "all" and flat_meta["guidance_gradient_steps"] != mpl_meta["guidance_gradient_steps"]:
            raise ValueError(f"guidance optimization budget mismatch for seed {seed}")
        pre = json.loads((folder / "prelegalization.json").read_text())["results"]
        post = json.loads((folder / "postlegalization.json").read_text())["results"]
        records.append({
            "seed": seed,
            "prelegalization_hpwl_improvement_percent": -pre["mpl"]["hpwl_change_vs_baseline_percent"],
            "postlegalization_hpwl_improvement_percent": -post["mpl"]["hpwl_change_vs_baseline_percent"],
            "flat_final_legality": post["flat"]["legality"],
            "mpl_final_legality": post["mpl"]["legality"],
            "flat_seconds": flat_meta["elapsed_seconds"],
            "mpl_seconds": mpl_meta["elapsed_seconds"],
            "flat_guidance_gradient_steps": flat_meta.get("guidance_gradient_steps", 0),
            "mpl_guidance_gradient_steps": mpl_meta.get("guidance_gradient_steps", 0),
        })
    fields = [key for key in records[0] if key != "seed"]
    return {
        "start": start,
        "guidance": expected_guidance,
        "denoiser_calls_per_method": expected_calls,
        "seeds": seeds,
        "mean": {key: statistics.mean(row[key] for row in records) for key in fields},
        "median": {key: statistics.median(row[key] for row in records) for key in fields},
        "per_seed": records,
    }


def emit(payload: dict, output: Path | None) -> None:
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_INPUT / "graph0.pickle")
    parser.add_argument("--placement", type=Path, default=DEFAULT_INPUT / "output0.pickle",
                        help="benchmark placement needed by the graph adapter for port coordinates")
    parser.add_argument("--sample", action="append", default=[], metavar="LABEL=PATH",
                        help="repeat for baseline and each multilevel run")
    parser.add_argument("--baseline", default="flat", help="label used for HPWL differences")
    parser.add_argument("--verify-hierarchy", type=Path, help="check that level_512.pt matches --graph")
    parser.add_argument("--verify-only", action="store_true", help="check graph identity without scoring samples")
    parser.add_argument("--summary-root", type=Path, help="summarize seed_*/ results from paired runs")
    parser.add_argument("--start", type=int, choices=(64, 128, 256), help="mPL starting level for summary")
    parser.add_argument("--expected-calls", type=int, help="denoiser calls per method for summary")
    parser.add_argument("--seed", action="append", type=int, default=[], help="seed to include in summary; repeat")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.summary_root is not None:
        if args.start is None or args.expected_calls is None or args.expected_calls < 1 or not args.seed:
            parser.error("--summary-root requires --start, positive --expected-calls, and at least one --seed")
        emit(summarize_runs(args.summary_root, args.start, args.expected_calls, args.seed), args.output)
        return
    prepared = load_clustered_graph(args.graph, args.placement)
    if args.verify_hierarchy is not None:
        verify_hierarchy_graph(prepared, args.verify_hierarchy)
    if args.verify_only:
        if args.verify_hierarchy is None:
            parser.error("--verify-only requires --verify-hierarchy")
        emit({"graph": str(args.graph), "hierarchy": str(args.verify_hierarchy), "verified": True}, args.output)
        return
    if not args.sample:
        parser.error("provide at least one --sample, or use --verify-only or --summary-root")
    results = {}
    for entry in args.sample:
        if "=" not in entry:
            parser.error("--sample must use LABEL=PATH")
        label, raw_path = entry.split("=", 1)
        if not label or label in results:
            parser.error(f"invalid or duplicate sample label: {label}")
        path = Path(raw_path)
        results[label] = {"path": str(path), **score(load_physical_sample(path, prepared.condition), prepared)}
    if args.baseline not in results:
        parser.error(f"baseline label {args.baseline!r} is absent from --sample")
    flat_hpwl = results[args.baseline]["hpwl_physical"]
    for result in results.values():
        result["hpwl_change_vs_baseline_percent"] = 100 * (result["hpwl_physical"] / flat_hpwl - 1)
    payload = {"graph": str(args.graph), "baseline": args.baseline, "results": results}
    emit(payload, args.output)


if __name__ == "__main__":
    main()
