"""Load and validate ChipDiffusion's clustered IBM graph without leaking its reference placement."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import sys

import torch
from torch import Tensor
from torch_geometric.data import Data


PROJECT_DIR = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = PROJECT_DIR.parent / "chipdiffusion"


@dataclass(frozen=True)
class Pin:
    node: int
    offset: tuple[float, float]
    pin_id: int | None


@dataclass(frozen=True)
class Net:
    source: Pin
    sinks: tuple[Pin, ...]
    forward_edge_ids: tuple[int, ...]


@dataclass
class PreparedGraph:
    condition: Data
    model_input: Tensor
    reference: Tensor
    nets: tuple[Net, ...]


def _upstream_utils():
    """Import upstream normalization and HPWL without modifying the submodule."""
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / "initialize" / "data" / "matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    for directory in (UPSTREAM_DIR, UPSTREAM_DIR / "diffusion"):
        path = str(directory)
        if path not in sys.path:
            sys.path.insert(0, path)
    module = importlib.import_module("utils")
    if Path(module.__file__).resolve() != (UPSTREAM_DIR / "diffusion" / "utils.py").resolve():
        raise RuntimeError("Imported a different utils module instead of ChipDiffusion's diffusion/utils.py")
    return module


def validate_condition(cond: Data, reference: Tensor | None = None) -> None:
    """Check the tensor and forward/reverse-edge conventions expected by ChipDiffusion."""
    if not isinstance(cond, Data):
        raise TypeError("graph pickle must contain a PyG Data object")
    required = ("x", "edge_index", "edge_attr", "is_ports", "is_macros")
    missing = [key for key in required if key not in cond]
    if missing:
        raise ValueError(f"missing graph fields: {missing}")

    if cond.x.ndim != 2 or cond.x.shape[1] != 2 or cond.x.shape[0] < 1:
        raise ValueError("cond.x must have shape [V,2] with V>0")
    if cond.edge_index.ndim != 2 or cond.edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,2E] with E>0")
    n = cond.x.shape[0]
    e = cond.edge_index.shape[1]
    if e % 2 or e == 0 or cond.edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("edge_index must have shape [2,2E] with E>0")
    if cond.edge_attr.shape != (e, 4):
        raise ValueError("edge_attr must have shape [2E,4]")
    for key in ("is_ports", "is_macros"):
        if cond[key].shape != (n,) or cond[key].dtype != torch.bool:
            raise ValueError(f"{key} must be a boolean [V] tensor")
    if bool((cond.is_ports & cond.is_macros).any()):
        raise ValueError("a vertex cannot be both a port and a macro")
    if not bool(torch.isfinite(cond.x).all()) or not bool((cond.x > 0).all()):
        raise ValueError("object sizes must be finite and positive")
    if not bool(torch.isfinite(cond.edge_attr).all()):
        raise ValueError("pin offsets must be finite")
    if bool((cond.edge_index < 0).any()) or bool((cond.edge_index >= n).any()):
        raise ValueError("edge_index contains an invalid vertex ID")

    half = e // 2
    if not torch.equal(cond.edge_index[:, half:], cond.edge_index[:2, :half].flip(0)):
        raise ValueError("second half of edge_index must reverse the first half")
    reverse_attr = torch.cat((cond.edge_attr[:half, 2:], cond.edge_attr[:half, :2]), dim=1)
    if not torch.allclose(cond.edge_attr[half:], reverse_attr, atol=1e-6, rtol=1e-6):
        raise ValueError("reverse edges must swap source and destination pin offsets")
    if "edge_pin_id" in cond:
        if cond.edge_pin_id.shape != (e, 2):
            raise ValueError("edge_pin_id must have shape [2E,2]")
        if not torch.equal(cond.edge_pin_id[half:], cond.edge_pin_id[:half].flip(1)):
            raise ValueError("reverse edges must swap pin IDs")
    if "cluster_map" in cond:
        if cond.cluster_map.ndim != 1 or bool((cond.cluster_map < 0).any()) or bool((cond.cluster_map >= n).any()):
            raise ValueError("cluster_map must map original vertices to current vertices")
    if reference is not None:
        if reference.shape != (n, 2) or not bool(torch.isfinite(reference).all()):
            raise ValueError("reference placement must be finite with shape [V,2]")


def extract_nets(cond: Data) -> tuple[Net, ...]:
    """Reassemble multi-pin nets from the forward-edge source-pin stars."""
    validate_condition(cond)
    half = cond.edge_index.shape[1] // 2
    has_ids = "edge_pin_id" in cond
    groups: dict[tuple, list] = {}
    for edge_id in range(half):
        u, v = (int(x) for x in cond.edge_index[:, edge_id])
        offsets = cond.edge_attr[edge_id]
        source_id = int(cond.edge_pin_id[edge_id, 0]) if has_ids else None
        target_id = int(cond.edge_pin_id[edge_id, 1]) if has_ids else None
        source = Pin(u, (float(offsets[0]), float(offsets[1])), source_id)
        target = Pin(v, (float(offsets[2]), float(offsets[3])), target_id)
        # Pin IDs distinguish coincident source pins. Without IDs, the star
        # representation cannot distinguish nets sharing a source coordinate.
        key = (u, source_id) if has_ids else (u, source.offset)
        if key not in groups:
            groups[key] = [source, [], []]
        elif groups[key][0].offset != source.offset:
            raise ValueError(f"source pin {key} has inconsistent offsets")
        groups[key][1].append(target)
        groups[key][2].append(edge_id)
    return tuple(Net(source, tuple(sinks), tuple(ids)) for source, sinks, ids in groups.values())


def hpwl_from_nets(nets: tuple[Net, ...], placement: Tensor) -> float:
    """Independent pin-level HPWL for comparison with upstream's HPWL."""
    total = 0.0
    for net in nets:
        pins = (net.source, *net.sinks)
        xs = [float(placement[p.node, 0]) + p.offset[0] for p in pins]
        ys = [float(placement[p.node, 1]) + p.offset[1] for p in pins]
        total += max(xs) - min(xs) + max(ys) - min(ys)
    return total


def load_clustered_graph(graph_path: Path, placement_path: Path) -> PreparedGraph:
    """Normalize exactly as upstream evaluation, then hide movable reference positions."""
    with graph_path.open("rb") as stream:
        raw_cond = pickle.load(stream)
    with placement_path.open("rb") as stream:
        raw_reference = pickle.load(stream)
    if not isinstance(raw_cond, Data):
        raise TypeError("graph pickle must contain a PyG Data object")
    cond = raw_cond.clone()
    for key in ("is_ports", "is_macros"):
        if key in cond:
            cond[key] = cond[key].flatten().bool()

    bounds = torch.as_tensor(cond.chip_size, dtype=torch.float32)
    if bounds.numel() == 4:
        offset, chip_size = bounds[:2], bounds[2:] - bounds[:2]
    elif bounds.numel() == 2:
        offset, chip_size = torch.zeros(2), bounds
    else:
        raise ValueError("chip_size must have two dimensions or four bounds")
    if not bool((chip_size > 0).all()):
        raise ValueError("chip dimensions must be positive")

    reference, cond = _upstream_utils().preprocess_graph(
        raw_reference, cond, tuple(float(x) for x in chip_size), chip_offset=tuple(float(x) for x in offset)
    )
    validate_condition(cond, reference)
    nets = extract_nets(cond)
    model_input = torch.zeros_like(reference)
    model_input[cond.is_ports] = reference[cond.is_ports]
    return PreparedGraph(cond, model_input, reference, nets)


def verify_hpwl(data: PreparedGraph) -> dict[str, float]:
    """Check net reconstruction at reference and seeded random coordinates."""
    upstream = _upstream_utils()
    rng = torch.Generator().manual_seed(0)
    random_x = 2 * torch.rand(data.reference.shape, generator=rng) - 1
    random_x[data.condition.is_ports] = data.reference[data.condition.is_ports]
    scores = {}
    for name, placement in (("reference", data.reference), ("random", random_x)):
        ours = hpwl_from_nets(data.nets, placement)
        theirs = upstream.hpwl_fast(placement, data.condition)
        if not math.isclose(ours, theirs, rel_tol=2e-5, abs_tol=1e-3):
            raise ValueError(f"{name} HPWL mismatch: adapter={ours}, upstream={theirs}")
        scores[name] = ours
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("placement", type=Path)
    args = parser.parse_args()
    data = load_clustered_graph(args.graph, args.placement)
    scores = verify_hpwl(data)
    cond = data.condition
    print(json.dumps({
        "vertices": int(cond.num_nodes),
        "standard_cell_clusters": int((~cond.is_ports & ~cond.is_macros).sum()),
        "macros": int(cond.is_macros.sum()),
        "ports": int(cond.is_ports.sum()),
        "directed_edges": int(cond.num_edges),
        "nets": len(data.nets),
        "multi_pin_nets": sum(len(net.sinks) > 1 for net in data.nets),
        "reference_hpwl": scores["reference"],
        "random_hpwl": scores["random"],
        "movable_model_input_is_zero": bool(torch.all(data.model_input[~cond.is_ports] == 0)),
    }, indent=2))


if __name__ == "__main__":
    main()
