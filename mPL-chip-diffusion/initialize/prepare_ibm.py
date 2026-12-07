"""Run ChipDiffusion's unmodified IBM parser into this project's data directory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from graph_adapter import load_clustered_graph, verify_hpwl


HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
PARSER = PROJECT_DIR.parent / "chipdiffusion" / "parsing" / "cluster.py"


def prepare(benchmark_dir: Path, data_dir: Path, hmetis: Path, limit: int, name: str) -> None:
    benchmark_dir = benchmark_dir.resolve()
    data_dir = data_dir.resolve()
    hmetis = hmetis.resolve()
    if not benchmark_dir.is_dir() or not list(benchmark_dir.rglob("*.def")):
        raise FileNotFoundError(f"no IBM DEF files under {benchmark_dir}")
    if not hmetis.is_file() or not os.access(hmetis, os.X_OK):
        raise FileNotFoundError(f"hMetis executable not found: {hmetis}")

    build_dir = data_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    linked_hmetis = build_dir / "hmetis"
    if linked_hmetis.is_symlink():
        if linked_hmetis.resolve() != hmetis:
            raise ValueError(f"{linked_hmetis} points to a different hMetis executable")
    elif linked_hmetis.exists():
        raise ValueError(f"{linked_hmetis} already exists and is not a symlink")
    else:
        linked_hmetis.symlink_to(hmetis)

    probe = subprocess.run([str(linked_hmetis)], cwd=build_dir, capture_output=True, text=True)
    if probe.returncode != 0:
        raise RuntimeError(
            f"hMetis could not execute (exit {probe.returncode}). "
            "The official Linux binary is 32-bit; this sandbox may block its syscalls."
        )

    graph_root = data_dir / "processed" / "graph"
    lefdef_root = data_dir / "processed" / "lefdef"
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(build_dir / "matplotlib"))
    command = [
        sys.executable,
        str(PARSER),
        f"benchmark_dir={benchmark_dir}",
        f"out_dir={lefdef_root}",
        f"pickle_out_dir={graph_root}",
        "num_clusters=512",
        "cluster_algorithm=hmetis",
        "use_placed_def=False",
        f"limit={limit}",
        f"name={name}",
    ]
    subprocess.run(command, cwd=build_dir, env=env, check=True)

    dataset_dir = graph_root / f"{benchmark_dir.name}.cluster512.{name}"
    graph_paths = sorted(dataset_dir.glob("graph*.pickle"))
    if not graph_paths:
        raise RuntimeError(f"parser produced no clustered graphs in {dataset_dir}")
    for graph_path in graph_paths:
        placement_path = graph_path.with_name(graph_path.name.replace("graph", "output", 1))
        data = load_clustered_graph(graph_path, placement_path)
        scores = verify_hpwl(data)
        cond = data.condition
        print(json.dumps({
            "graph": str(graph_path),
            "placement": str(placement_path),
            "vertices": int(cond.num_nodes),
            "standard_cell_clusters": int((~cond.is_ports & ~cond.is_macros).sum()),
            "macros": int(cond.is_macros.sum()),
            "ports": int(cond.is_ports.sum()),
            "nets": len(data.nets),
            "reference_hpwl": scores["reference"],
            "random_hpwl": scores["random"],
        }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=HERE / "data" / "raw")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--hmetis", type=Path, default=HERE / "data" / "tools" / "hmetis")
    parser.add_argument("--limit", type=int, default=1, help="number of circuits to parse; -1 means all")
    parser.add_argument("--name", default="v1", help="ChipDiffusion benchmark preprocessing version label")
    args = parser.parse_args()
    prepare(args.benchmark_dir, args.data_dir, args.hmetis, args.limit, args.name)


if __name__ == "__main__":
    main()
