from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    source = Path(path) if path is not None else ROOT / "env_cfg/palletizing_v3/tasks.yml"
    with source.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config
