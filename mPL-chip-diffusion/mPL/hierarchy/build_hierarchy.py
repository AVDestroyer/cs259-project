"""Build an hMetis hierarchy over the standard-cell clusters of an IBM graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import Tensor
from torch_geometric.data import Data


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "initialize"))
from graph_adapter import Net, PreparedGraph, extract_nets, load_clustered_graph, validate_condition  # noqa: E402

DEFAULT_INPUT = PROJECT_DIR / "initialize/data/processed/graph/raw.cluster512.v1"
DEFAULT_HMETIS = PROJECT_DIR / "initialize/data/tools/hmetis"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data"
TARGETS = (256, 128, 64)


def standard_indices(cond: Data) -> Tensor:
    return torch.nonzero(~cond.is_ports & ~cond.is_macros, as_tuple=False).flatten()


def fill_empty_parts(assigned: list[int], hyperedges: list[list[int]], target: int) -> tuple[list[int], int]:
    """Split oversized hMetis parts so each requested level has its exact count."""
    assigned = assigned.copy()
    missing = sorted(set(range(target)) - set(assigned))
    for empty_part in missing:
        members_by_part: list[list[int]] = [[] for _ in range(target)]
        for vertex, part in enumerate(assigned):
            members_by_part[part].append(vertex)
        donor = max(range(target), key=lambda part: (len(members_by_part[part]), -part))
        if len(members_by_part[donor]) < 2:
            raise ValueError("cannot fill empty hMetis parts without emptying another part")
        # Move the vertex with the fewest same-part net connections.
        internal_connections = {vertex: 0 for vertex in members_by_part[donor]}
        for hyperedge in hyperedges:
            present = [vertex - 1 for vertex in hyperedge if assigned[vertex - 1] == donor]
            for vertex in present:
                internal_connections[vertex] += len(present) - 1
        moving = min(members_by_part[donor], key=lambda vertex: (internal_connections[vertex], vertex))
        assigned[moving] = empty_part
    return assigned, len(missing)


def partition_standards(
    cond: Data, nets: tuple[Net, ...], target: int, binary: Path, work_dir: Path,
    *, nruns: int = 25,
) -> tuple[Tensor, dict]:
    """Call hMetis on the movable induced hypergraph; return one part per standard vertex."""
    standards = standard_indices(cond)
    if not 1 < target < len(standards):
        raise ValueError(f"target {target} must be between 2 and {len(standards) - 1}")
    if nruns < 1:
        raise ValueError("nruns must be positive")
    local_id = {int(node): i + 1 for i, node in enumerate(standards)}
    hyperedges = []
    for net in nets:
        members = sorted({local_id[pin.node] for pin in (net.source, *net.sinks) if pin.node in local_id})
        if len(members) > 1:
            hyperedges.append(members)
    if not hyperedges:
        raise ValueError("no nets connect two or more standard-cell clusters")

    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / f"standards-{len(standards)}-to-{target}.hgr"
    with input_path.open("w") as stream:
        stream.write(f"{len(hyperedges)} {len(standards)}\n")
        for edge in hyperedges:
            stream.write(" ".join(map(str, edge)) + "\n")
    binary = binary.resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"hMetis executable not found: {binary}")
    command = [str(binary), str(input_path), str(target), "5", str(nruns), "1", "1", "3", "1", "0"]
    part_path = Path(f"{input_path}.part.{target}")
    part_path.unlink(missing_ok=True)
    start = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - start
    # The upstream legacy binary can exit nonzero after writing a valid partition.
    # Reject any run without a fresh, complete output file and a success summary.
    if not part_path.is_file() or "Summary for the" not in result.stdout:
        raise RuntimeError(
            f"hMetis failed with exit {result.returncode}: {result.stderr[-2000:]} {result.stdout[-2000:]}\n"
            "The legacy 32-bit executable may require running outside the filesystem sandbox."
        )
    assigned = [int(line.strip()) for line in part_path.read_text().splitlines()]
    if len(assigned) != len(standards) or any(not 0 <= part < target for part in assigned):
        raise ValueError("hMetis returned an invalid partition file")
    hmetis_actual = len(set(assigned))
    assigned, repaired = fill_empty_parts(assigned, hyperedges, target)
    used = sorted(set(assigned))
    remap = {part: i for i, part in enumerate(used)}
    return torch.tensor([remap[part] for part in assigned], dtype=torch.long), {
        "target": target,
        "actual": len(used),
        "hmetis_actual": hmetis_actual,
        "empty_parts_repaired": repaired,
        "induced_hyperedges": len(hyperedges),
        "partition_seconds": elapsed,
        "hmetis_exit_code": result.returncode,
        "hmetis_command": command,
    }


def aggregate(
    fine: Data, fine_input: Tensor, fine_nets: tuple[Net, ...], standard_parts: Tensor,
) -> tuple[Data, Tensor, Tensor, tuple[Net, ...], dict]:
    """Project sizes and pin-star nets through one child-to-parent map."""
    validate_condition(fine)
    if "edge_pin_id" not in fine:
        raise ValueError("hierarchy construction requires edge_pin_id to keep nets distinct")
    standards = standard_indices(fine)
    n_parts = int(standard_parts.max()) + 1
    if standard_parts.shape != (len(standards),) or bool((standard_parts < 0).any()):
        raise ValueError("one nonnegative part is required for each standard vertex")
    if set(standard_parts.tolist()) != set(range(n_parts)):
        raise ValueError("standard part IDs must be contiguous and nonempty")
    singleton = torch.nonzero(fine.is_ports | fine.is_macros, as_tuple=False).flatten()
    parent = torch.empty(fine.num_nodes, dtype=torch.long)
    parent[standards] = standard_parts
    parent[singleton] = torch.arange(n_parts, n_parts + len(singleton), dtype=torch.long)
    n_coarse = n_parts + len(singleton)

    area = fine.x[:, 0].double() * fine.x[:, 1].double()
    parent_area = torch.zeros(n_coarse, dtype=torch.float64)
    parent_area.index_add_(0, parent, area)
    sizes = torch.empty((n_coarse, 2), dtype=fine.x.dtype)
    side = parent_area[:n_parts].sqrt().to(fine.x.dtype)
    sizes[:n_parts] = side[:, None].expand(-1, 2)
    sizes[n_parts:] = fine.x[singleton]
    ports = torch.zeros(n_coarse, dtype=torch.bool)
    macros = torch.zeros(n_coarse, dtype=torch.bool)
    ports[parent[singleton]] = fine.is_ports[singleton]
    macros[parent[singleton]] = fine.is_macros[singleton]
    model_input = torch.zeros((n_coarse, 2), dtype=fine_input.dtype)
    model_input[parent[fine.is_ports]] = fine_input[fine.is_ports]

    forward_nodes: list[tuple[int, int]] = []
    forward_attr: list[tuple[float, float, float, float]] = []
    forward_pin_ids: list[tuple[int, int]] = []
    internal_nets = 0
    collapsed_pins = 0
    for net in fine_nets:
        src = net.source
        src_parent = int(parent[src.node])
        src_offset = src.offset if bool(fine.is_ports[src.node] or fine.is_macros[src.node]) else (0.0, 0.0)
        seen = {src_parent}
        retained = 0
        for sink in net.sinks:
            dst_parent = int(parent[sink.node])
            if dst_parent in seen:
                collapsed_pins += 1
                continue
            seen.add(dst_parent)
            dst_offset = sink.offset if bool(fine.is_ports[sink.node] or fine.is_macros[sink.node]) else (0.0, 0.0)
            forward_nodes.append((src_parent, dst_parent))
            forward_attr.append((*src_offset, *dst_offset))
            forward_pin_ids.append((int(src.pin_id), int(sink.pin_id)))
            retained += 1
        if retained == 0:
            internal_nets += 1
    if not forward_nodes:
        raise ValueError("all nets became internal at this level")
    edge_index = torch.tensor(forward_nodes, dtype=fine.edge_index.dtype).T.contiguous()
    edge_attr = torch.tensor(forward_attr, dtype=fine.edge_attr.dtype)
    edge_pin_id = torch.tensor(forward_pin_ids, dtype=fine.edge_pin_id.dtype)
    coarse = Data(
        x=sizes,
        is_ports=ports,
        is_macros=macros,
        edge_index=torch.cat((edge_index, edge_index.flip(0)), dim=1),
        edge_attr=torch.cat((edge_attr, torch.cat((edge_attr[:, 2:], edge_attr[:, :2]), dim=1)), dim=0),
        edge_pin_id=torch.cat((edge_pin_id, edge_pin_id.flip(1)), dim=0),
        chip_size=fine.chip_size,
    )
    if "cluster_map" in fine:
        coarse.cluster_map = parent[fine.cluster_map.long()].to(fine.cluster_map.dtype)
    validate_condition(coarse)
    if not torch.equal(coarse.x[n_parts:], fine.x[singleton]):
        raise AssertionError("macro or port geometry changed")
    if not torch.equal(model_input[parent[fine.is_ports]], fine_input[fine.is_ports]):
        raise AssertionError("fixed port positions changed")
    if not math.isclose(float(parent_area.sum()), float((coarse.x[:, 0].double() * coarse.x[:, 1].double()).sum()), rel_tol=1e-6):
        raise AssertionError("area was not conserved")
    coarse_nets = extract_nets(coarse)
    if len(coarse_nets) != len(fine_nets) - internal_nets:
        raise AssertionError("net identities merged during aggregation")
    children_per_parent = torch.bincount(standard_parts, minlength=n_parts)
    details = {
        "internal_nets_removed": internal_nets,
        "collapsed_pins": collapsed_pins,
        "children_per_standard_parent": {
            "min": int(children_per_parent.min()),
            "median": float(children_per_parent.median()),
            "max": int(children_per_parent.max()),
        },
        "standard_parent_area": {
            "min": float(parent_area[:n_parts].min()),
            "median": float(parent_area[:n_parts].median()),
            "max": float(parent_area[:n_parts].max()),
        },
    }
    return coarse, model_input, parent, coarse_nets, details


def level_stats(cond: Data, nets: tuple[Net, ...]) -> dict:
    sizes = cond.x.double()
    degrees = torch.tensor([len(net.sinks) + 1 for net in nets], dtype=torch.float64)
    return {
        "standard_clusters": int(len(standard_indices(cond))),
        "macros": int(cond.is_macros.sum()),
        "ports": int(cond.is_ports.sum()),
        "vertices": int(cond.num_nodes),
        "forward_edges": int(cond.edge_index.shape[1] // 2),
        "nets": len(nets),
        "multi_pin_nets": sum(len(net.sinks) > 1 for net in nets),
        "net_degree": {"min": int(degrees.min()), "median": float(degrees.median()), "max": int(degrees.max())},
        "total_area": float((sizes[:, 0] * sizes[:, 1]).sum()),
        "width": {"min": float(sizes[:, 0].min()), "median": float(sizes[:, 0].median()), "max": float(sizes[:, 0].max())},
        "height": {"min": float(sizes[:, 1].min()), "median": float(sizes[:, 1].median()), "max": float(sizes[:, 1].max())},
    }


def build(prepared: PreparedGraph, binary: Path, output: Path, *, nruns: int = 25) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    fine, fine_input, nets = prepared.condition, prepared.model_input, prepared.nets
    if int(len(standard_indices(fine))) != 512:
        raise ValueError("this schedule expects a 512-standard-cluster finest graph")
    manifest = {"levels": {}, "transitions": []}
    original_macro_sizes = fine.x[fine.is_macros].clone()
    original_port_positions = fine_input[fine.is_ports].clone()
    for target in (512, *TARGETS):
        if target != 512:
            parts, partition_info = partition_standards(fine, nets, target, binary, output / "hmetis", nruns=nruns)
            coarse, coarse_input, parent, coarse_nets, details = aggregate(fine, fine_input, nets, parts)
            if not torch.equal(coarse.x[coarse.is_macros], original_macro_sizes):
                raise AssertionError("macro sizes changed across levels")
            if not torch.equal(coarse_input[coarse.is_ports], original_port_positions):
                raise AssertionError("port positions changed across levels")
            torch.save(parent, output / f"parent_{len(standard_indices(fine))}_to_{len(standard_indices(coarse))}.pt")
            manifest["transitions"].append({"from": int(len(standard_indices(fine))), "to": int(len(standard_indices(coarse))), **partition_info, **details})
            fine, fine_input, nets = coarse, coarse_input, coarse_nets
        count = int(len(standard_indices(fine)))
        torch.save({"condition": fine, "model_input": fine_input}, output / f"level_{count}.pt")
        manifest["levels"][str(count)] = level_stats(fine, nets)
        print(json.dumps({"level": count, **manifest["levels"][str(count)]}), flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_INPUT / "graph0.pickle")
    parser.add_argument("--placement", type=Path, default=DEFAULT_INPUT / "output0.pickle")
    parser.add_argument("--hmetis", type=Path, default=DEFAULT_HMETIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nruns", type=int, default=25)
    args = parser.parse_args()
    prepared = load_clustered_graph(args.graph, args.placement)
    build(prepared, args.hmetis, args.output, nruns=args.nruns)


if __name__ == "__main__":
    main()
