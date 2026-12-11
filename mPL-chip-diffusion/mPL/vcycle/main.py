"""One coarse-to-fine ChipDiffusion placement pass over a saved IBM hierarchy."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data


PROJECT = Path(__file__).resolve().parents[2]
UPSTREAM = PROJECT.parent / "chipdiffusion"
sys.path.insert(0, str(PROJECT / "initialize"))
from graph_adapter import extract_nets, hpwl_from_nets, validate_condition  # noqa: E402

LEVELS = (64, 128, 256, 512)
DEFAULT_HIERARCHY = PROJECT / "mPL/hierarchy/data"
DEFAULT_CHECKPOINT = PROJECT / "checkpoints/large-v2/large-v2.ckpt"
DEFAULT_CONFIG = PROJECT / "checkpoints/large-v2/config.yaml"
OPT_GUIDANCE_CONFIG = UPSTREAM / "diffusion/configs/guidance/opt.yaml"
DEFAULT_OUTPUT = PROJECT / "mPL/vcycle/data"


def upstream_module(name: str):
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "mPL/vcycle/data/matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    for folder in (UPSTREAM / "diffusion", UPSTREAM):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    module = importlib.import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(UPSTREAM.resolve()):
        raise RuntimeError(f"{name} did not resolve to the ChipDiffusion submodule")
    return module


def load_hierarchy(
    directory: Path,
    start: int = LEVELS[0],
) -> tuple[dict[int, tuple[Data, Tensor]], dict[tuple[int, int], Tensor]]:
    """Read normalized levels and check the adjacent parent maps before inference.

    Only levels at or above ``start`` are required. Flat ChipDiffusion (start=512)
    therefore needs only ``level_512.pt``.
    """
    if start not in LEVELS:
        raise ValueError(f"start must be one of {LEVELS}")
    needed = [count for count in LEVELS if count >= start]
    levels = {}
    for count in needed:
        payload = torch.load(directory / f"level_{count}.pt", map_location="cpu", weights_only=False)
        cond, model_input = payload["condition"], payload["model_input"]
        validate_condition(cond)
        if int((~cond.is_ports & ~cond.is_macros).sum()) != count:
            raise ValueError(f"level_{count}.pt has the wrong standard-cluster count")
        if model_input.shape != cond.x.shape or not bool(torch.isfinite(model_input).all()):
            raise ValueError(f"level_{count}.pt has an invalid model input")
        if bool((model_input[~cond.is_ports] != 0).any()):
            raise ValueError("movable model input must be zero, not reference placement")
        levels[count] = (cond, model_input)
    parents = {}
    finest = levels[512][0]
    for coarse, fine in zip(LEVELS, LEVELS[1:]):
        if coarse < start:
            continue
        fine_cond, _ = levels[fine]
        coarse_cond, _ = levels[coarse]
        parent = torch.load(directory / f"parent_{fine}_to_{coarse}.pt", map_location="cpu", weights_only=True).long()
        if parent.shape != (fine_cond.num_nodes,) or bool((parent < 0).any()) or bool((parent >= coarse_cond.num_nodes).any()):
            raise ValueError(f"invalid {fine}→{coarse} parent map")
        if len(torch.unique(parent)) != coarse_cond.num_nodes:
            raise ValueError(f"{fine}→{coarse} parent map has unrepresented parents")
        if not torch.equal(parent[fine_cond.is_ports | fine_cond.is_macros],
                           torch.nonzero(coarse_cond.is_ports | coarse_cond.is_macros).flatten()):
            raise ValueError("macro or port singleton order changed")
        if not torch.equal(parent[fine_cond.cluster_map.long()], coarse_cond.cluster_map.long()):
            raise ValueError("parent map does not compose with the original cluster map")
        parents[(fine, coarse)] = parent
    for count in needed:
        cond, model_input = levels[count]
        if not torch.equal(cond.x[cond.is_macros], finest.x[finest.is_macros]):
            raise ValueError("macro geometry changed across hierarchy")
        if not torch.equal(model_input[cond.is_ports], levels[512][1][finest.is_ports]):
            raise ValueError("fixed port positions changed across hierarchy")
        area = float((cond.x[:, 0].double() * cond.x[:, 1].double()).sum())
        finest_area = float((finest.x[:, 0].double() * finest.x[:, 1].double()).sum())
        if not math.isclose(area, finest_area, rel_tol=1e-6):
            raise ValueError("area changed across hierarchy")
    return levels, parents


def expand_parent_center(coarse_x: Tensor, parent: Tensor, fine_cond: Data, fine_input: Tensor) -> Tensor:
    """mPL1-style interpolation: each child starts at its parent's center."""
    if coarse_x.ndim != 2 or coarse_x.shape[1] != 2 or parent.shape != (fine_cond.num_nodes,):
        raise ValueError("incompatible placement or parent map")
    fine_x = coarse_x[parent].clone()
    fine_x[fine_cond.is_ports] = fine_input[fine_cond.is_ports]
    return fine_x


def expand_weighted(coarse_x: Tensor, parent: Tensor, fine_cond: Data, fine_input: Tensor) -> Tensor:
    """One-hop mPL2-style ablation using an area-largest anchor in each parent."""
    fine_x = expand_parent_center(coarse_x, parent, fine_cond, fine_input)
    area = fine_cond.x[:, 0] * fine_cond.x[:, 1]
    anchors = torch.zeros(fine_cond.num_nodes, dtype=torch.bool, device=fine_cond.x.device)
    for part in torch.unique(parent):
        members = torch.nonzero(parent == part, as_tuple=False).flatten()
        largest = int(members[torch.argmax(area[members])])
        anchors[largest] = True
    anchors[fine_cond.is_ports | fine_cond.is_macros] = True
    neighbors: list[dict[int, float]] = [dict() for _ in range(fine_cond.num_nodes)]
    for net in extract_nets(fine_cond):
        members = sorted({pin.node for pin in (net.source, *net.sinks)})
        if len(members) < 2:
            continue
        weight = 1.0 / (len(members) - 1)
        for i in members:
            for j in members:
                if i != j and anchors[j]:
                    neighbors[i][j] = neighbors[i].get(j, 0.0) + weight
    for i in torch.nonzero(~anchors & ~fine_cond.is_ports, as_tuple=False).flatten().tolist():
        if neighbors[i]:
            weighted = sum(weight * fine_x[j] for j, weight in neighbors[i].items())
            fine_x[i] = weighted / sum(neighbors[i].values())
    fine_x[fine_cond.is_ports] = fine_input[fine_cond.is_ports]
    return fine_x


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device, vertices: int,
               guidance: str = "all"):
    from omegaconf import OmegaConf, open_dict

    models = upstream_module("models")
    config = OmegaConf.load(config_path)
    if config.family != "continuous_diffusion":
        raise ValueError("the supplied checkpoint must use continuous_diffusion")
    if guidance != "none":
        guidance_config = OmegaConf.load(OPT_GUIDANCE_CONFIG)
        config.model = OmegaConf.merge(config.model, guidance_config.model)
    with open_dict(config.model):
        config.model.input_shape = (vertices, 2)
        config.model.device = str(device)
        config.model.backbone_params.device = str(device)
    model = models.ContinuousDiffusionModel(**config.model).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def fresh_sample(model, cond: Data, model_input: Tensor, steps: int) -> Tensor:
    x_in = model_input.unsqueeze(0)
    sample, _ = model.reverse_samples(1, x_in, cond, num_timesteps=steps, intermediate_every=0)
    sample = sample[0]
    sample[cond.is_ports] = model_input[cond.is_ports]
    return sample


@torch.no_grad()
def partial_reverse(model, interpolated: Tensor, cond: Data, fixed_input: Tensor, noise_t: float,
                    steps: int, renoise: bool = True) -> Tensor:
    """Run the reverse schedule from noise_t, optionally without forward re-noising."""
    if not 0.0 < noise_t < 1.0 or steps < 1:
        raise ValueError("partial reverse needs 0 < noise_t < 1 and positive steps")
    scheduler = model._noise_scheduler
    batch_shape = (1, cond.num_nodes, 2)
    x_in = fixed_input.unsqueeze(0)
    mask = model.get_mask(x_in, cond)
    x = interpolated.unsqueeze(0)
    if renoise:
        epsilon = model._epsilon_dist.sample(batch_shape).squeeze(dim=-1)
        t_start = torch.tensor([noise_t], device=interpolated.device, dtype=interpolated.dtype)
        x = scheduler.add_noise(x, epsilon, t_start)
    x = torch.where(mask, x_in, x) if mask is not None else x
    scheduler.set_timesteps(steps)
    timesteps = torch.linspace(noise_t, 1e-4, steps + 1, device=interpolated.device)
    model.reset_guidance_state(dtype=x.dtype)
    for i, (t, t_next) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        if model.is_guided_sampling:
            if model.guidance_mode == "sgd":
                guidance_fn = lambda x_hat: model.reverse_guidance_force(x_hat, cond, t, mask)
            elif model.guidance_mode == "opt":
                guidance_fn = lambda x_hat: model.reverse_guidance_opt_force(x_hat, cond, t, mask)
            else:
                raise ValueError(f"unsupported guidance mode: {model.guidance_mode}")
        else:
            guidance_fn = None
        t_vec = t.expand(1)
        eps_predict = model(x, cond, t_vec)
        z = model._epsilon_dist.sample(batch_shape).squeeze(dim=-1) if i < steps - 1 else torch.zeros_like(x)
        x, _ = scheduler.step(eps_prediction=eps_predict, t=t, t_minus_one=t_next, xt=x, z=z,
                              mask=mask, guidance_fn=guidance_fn)
        x = torch.clamp(x, -2, 2)
        x = torch.where(mask, x_in, x) if mask is not None else x
    return x[0]


def stage_metrics(x: Tensor, cond: Data) -> dict:
    cpu_x = x.detach().cpu()
    cpu_cond = cond.clone().cpu()
    utils = upstream_module("utils")
    low = cpu_x - cpu_cond.x / 2
    high = cpu_x + cpu_cond.x / 2
    outside = ((low < -1) | (high > 1)).any(dim=1) & ~cpu_cond.is_ports
    return {
        "normalized_hpwl": hpwl_from_nets(extract_nets(cpu_cond), cpu_x),
        "legality": float(utils.check_legality_new(cpu_x, cpu_x, cpu_cond, cpu_cond.is_ports, score=True)),
        "boundary_violations": int(outside.sum()),
        "vertices": int(cond.num_nodes),
    }


def write_placement(directory: Path, normalized_x: Tensor, cond: Data, filename: str) -> None:
    """Match ChipDiffusion's sample*.pkl: NumPy [V,2] physical lower-left coordinates."""
    utils = upstream_module("utils")
    physical = utils.postprocess_placement(normalized_x.detach().cpu(), cond.clone().cpu()).numpy()
    if physical.shape != (cond.num_nodes, 2) or not np.isfinite(physical).all():
        raise ValueError("invalid physical placement")
    with (directory / filename).open("wb") as stream:
        pickle.dump(physical, stream)


def run(args: argparse.Namespace) -> dict:
    levels, parents = load_hierarchy(args.hierarchy, start=args.start)
    guidance = "final" if args.guidance_final else args.guidance
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    if args.seed < 0 or args.full_steps < 1 or args.refine_steps < 1:
        raise ValueError("seed and step counts must be nonnegative/positive")
    if args.legalizer == "scheduled" and (args.legalize_steps < 1 or args.legalize_step_size <= 0):
        raise ValueError("scheduled legalization needs positive steps and step size")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    start = args.start
    model = load_model(args.config, args.checkpoint, device, levels[start][0].num_nodes,
                       guidance=guidance)
    if guidance != "none" and not model.is_guided_sampling:
        raise ValueError("opt guidance configuration did not enable guided sampling")
    model.is_guided_sampling = guidance == "all" or (guidance == "final" and start == 512)
    stats = {"start": start, "refine": args.refine, "interpolation": args.interpolation,
             "seed": args.seed, "full_steps": args.full_steps, "refine_steps": args.refine_steps,
             "noise_t": args.noise_t, "renoise": not args.no_renoise,
             "legalizer": args.legalizer, "device": str(device),
             "guidance": guidance, "guidance_gradient_steps": 0,
             "checkpoint": str(args.checkpoint.resolve()), "config": str(args.config.resolve()),
             "hierarchy": str(args.hierarchy.resolve()), "stages": [], "denoiser_calls": 0}
    t0 = time.monotonic()
    cond_cpu, input_cpu = levels[start]
    x = fresh_sample(model, cond_cpu.clone().to(device), input_cpu.to(device), args.full_steps)
    stats["denoiser_calls"] += args.full_steps
    if model.is_guided_sampling:
        stats["guidance_gradient_steps"] += args.full_steps * model.grad_descent_steps
    stats["stages"].append({"level": start, "kind": "fresh", **stage_metrics(x, cond_cpu)})
    torch.save(x.detach().cpu(), output / f"normalized_{start}_fresh.pt")

    for coarse, fine in zip(LEVELS, LEVELS[1:]):
        if coarse < start:
            continue
        cond_cpu, input_cpu = levels[fine]
        cond, fixed_input = cond_cpu.clone().to(device), input_cpu.to(device)
        parent = parents[(fine, coarse)].to(device)
        if args.interpolation == "weighted":
            x = expand_weighted(x, parent, cond, fixed_input)
        else:
            x = expand_parent_center(x, parent, cond, fixed_input)
        stats["stages"].append({"level": fine, "kind": "expanded", **stage_metrics(x, cond_cpu)})
        torch.save(x.detach().cpu(), output / f"normalized_{fine}_expanded.pt")
        if args.refine == "diffusion":
            model.is_guided_sampling = guidance == "all" or (guidance == "final" and fine == 512)
            x = partial_reverse(model, x, cond, fixed_input, args.noise_t, args.refine_steps,
                                renoise=not args.no_renoise)
            stats["denoiser_calls"] += args.refine_steps
            if model.is_guided_sampling:
                stats["guidance_gradient_steps"] += args.refine_steps * model.grad_descent_steps
            stats["stages"].append({"level": fine, "kind": "refined", **stage_metrics(x, cond_cpu)})
            torch.save(x.detach().cpu(), output / f"normalized_{fine}_refined.pt")
    finest_cond_cpu, finest_input_cpu = levels[512]
    finest_cond = finest_cond_cpu.clone().to(device)
    finest_input = finest_input_cpu.to(device)
    if x.shape != finest_input.shape:
        raise AssertionError("the loop did not reach the 512-level graph")
    x[finest_cond.is_ports] = finest_input[finest_cond.is_ports]
    torch.save(x.detach().cpu(), output / "normalized_prelegalization.pt")
    write_placement(output, x, finest_cond_cpu, "prelegalization.pkl")
    if args.legalizer == "scheduled":
        legalization = upstream_module("legalization")
        x, _, _ = legalization.legalize(x.unsqueeze(0), finest_cond, step_size=args.legalize_step_size,
                                        grad_descent_steps=args.legalize_steps, softmax_min=5.0,
                                        softmax_max=50.0, save_videos=False, legality_weight=1.0,
                                        hpwl_weight=0.0, softmax_critical_factor=1.0,
                                        guidance_critical_factor=1.0, zero_hpwl_factor=1.0,
                                        legality_increase_factor=1.0)
        x = x[0]
        x[finest_cond.is_ports] = finest_input[finest_cond.is_ports]
    torch.save(x.detach().cpu(), output / "normalized_final.pt")
    write_placement(output, x, finest_cond_cpu, "sample0.pkl")
    stats["final"] = stage_metrics(x, finest_cond_cpu)
    stats["elapsed_seconds"] = time.monotonic() - t0
    (output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchy", type=Path, default=DEFAULT_HIERARCHY)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=int, choices=LEVELS, default=256,
                        help="512 gives the flat ChipDiffusion baseline")
    parser.add_argument("--refine", choices=("diffusion", "none"), default="diffusion")
    parser.add_argument("--guidance", choices=("all", "final", "none"), default="all",
                        help="upstream opt guidance on every stage (default), only at 512, or off")
    parser.add_argument("--guidance-final", action="store_true",
                        help="alias for --guidance final")
    parser.add_argument("--interpolation", choices=("parent", "weighted"), default="parent")
    parser.add_argument("--noise-t", type=float, default=0.2)
    parser.add_argument("--no-renoise", action="store_true",
                        help="skip forward noise injection before each refinement reverse schedule")
    parser.add_argument("--full-steps", type=int, default=1000)
    parser.add_argument("--refine-steps", type=int, default=100)
    parser.add_argument("--legalizer", choices=("none", "scheduled"), default="scheduled")
    parser.add_argument("--legalize-steps", type=int, default=5000)
    parser.add_argument("--legalize-step-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
