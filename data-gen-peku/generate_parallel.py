"""Generate PEKU training data with the same Hydra CLI as data-gen."""

import sys
from pathlib import Path

import hydra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data-gen-peko"))
from generate_common import run


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    run(cfg, "peku")


if __name__ == "__main__":
    main()
