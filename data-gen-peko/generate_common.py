"""Hydra generation loop shared by PEKO and PEKU."""

import json
import multiprocessing as mp
import os
import pickle
import time
from functools import partial

from omegaconf import OmegaConf

from peko_generator import PekoGenerator


def _sample(generator, base_seed, index):
    return generator.sample(base_seed + index)


def run(cfg, method):
    OmegaConf.set_struct(cfg, True)
    if cfg.print_every <= 0 or cfg.num_workers <= 0:
        raise ValueError("print_every and num_workers must be positive")
    if cfg.num_train_samples < 0 or cfg.num_val_samples < 0:
        raise ValueError("sample counts must be nonnegative")
    params = OmegaConf.to_container(cfg.gen_params, resolve=True)
    if method == "peko" and float(params["alpha"]) != 0:
        raise ValueError("PEKO requires gen_params.alpha=0; use data-gen-peku for PEKU")
    if method == "peku" and not 0 < float(params["alpha"]) <= 1:
        raise ValueError("PEKU requires 0 < gen_params.alpha <= 1")
    generator = PekoGenerator(**params)
    out_dir = os.path.join(cfg.out_dir, f"{cfg.dataset_name}.{cfg.seed}")
    os.makedirs(out_dir, exist_ok=True)
    config_path = os.path.join(out_dir, "config.yaml")
    config_text = OmegaConf.to_yaml(cfg, resolve=True)
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            if f.read() != config_text:
                raise ValueError(f"existing dataset config differs: {config_path}")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(config_text)

    checkpoint_path = os.path.join(out_dir, "latest.ckpt")
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, encoding="utf-8") as f:
            step = int(json.load(f)["step"])
    else:
        step = 0
    total = cfg.num_train_samples + cfg.num_val_samples
    print(f"saving outputs to: {out_dir}; resuming at {step}/{total}")

    work = partial(_sample, generator, cfg.seed)
    started = time.monotonic()
    while step < total:
        end = min(step + cfg.print_every, total)
        indices = range(step, end)
        if cfg.num_workers == 1:
            batch = [work(i) for i in indices]
        else:
            with mp.Pool(processes=cfg.num_workers) as pool:
                batch = pool.map(work, indices, chunksize=1)
        # Keep the original generator's numbered batches of (positions, Data)
        # pairs so diffusion/utils.py can load the dataset without conversion.
        path = os.path.join(out_dir, f"{end:08d}.pickle")
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(batch, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
        with open(checkpoint_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"step": end}, f)
        os.replace(checkpoint_path + ".tmp", checkpoint_path)
        step = end
        print(f"{method}: {step}/{total} samples in {time.monotonic() - started:.1f}s")
