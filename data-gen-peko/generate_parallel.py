"""Generate PEKO training data with the same Hydra CLI as data-gen."""

import hydra

from generate_common import run


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    run(cfg, "peko")


if __name__ == "__main__":
    main()
