"""Compare ChipDiffusion-format sample0.pkl placements on the original IBM graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_INPUT / "graph0.pickle")
    parser.add_argument("--placement", type=Path, default=DEFAULT_INPUT / "output0.pickle",
                        help="benchmark placement needed by the graph adapter for port coordinates")
    parser.add_argument("--sample", action="append", required=True, metavar="LABEL=PATH",
                        help="repeat for baseline and each multilevel run")
    parser.add_argument("--baseline", default="flat", help="label used for HPWL differences")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    prepared = load_clustered_graph(args.graph, args.placement)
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
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
