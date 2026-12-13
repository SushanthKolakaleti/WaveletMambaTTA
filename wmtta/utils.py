"""Paths, seeds and configuration loading."""
import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WMTTA_DATA", ROOT / "datasets"))
CHECKPOINTS = Path(os.environ.get("WMTTA_CHECKPOINTS", ROOT / "checkpoints"))
THIRD_PARTY = Path(os.environ.get("WMTTA_THIRD_PARTY", ROOT / "third_party"))
OUTPUTS = Path(os.environ.get("WMTTA_OUTPUTS", ROOT / "outputs"))
CONFIGS = ROOT / "configs"


def stable_seed(*parts):
    """Give a seed that depends only on the parts (same function as CEB-MedSAM, so the noise streams pair)."""
    value = 0
    for part in parts:
        for byte in str(part).encode():
            value = (value * 131 + byte) % (2**31 - 1)
    return value


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(arm_path, overrides=None):
    """Merge configs/base.yaml, the arm file and command-line overrides (a dict)."""
    base = yaml.safe_load(open(CONFIGS / "base.yaml"))
    arm_path = Path(arm_path)
    if not arm_path.exists():
        arm_path = CONFIGS / "arms" / f"{arm_path}.yaml"
    cfg = _merge(base, yaml.safe_load(open(arm_path)))
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg
