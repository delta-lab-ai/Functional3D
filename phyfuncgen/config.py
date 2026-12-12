"""Config loading and the curriculum schedule.

Two files are merged into one dict: ``configs/base.yaml`` (pipeline) and
``configs/physics.yaml`` (simulation and reward, stored under ``cfg["physics"]``).
The training schedule preset named by ``schedule`` sets the run length and the
curriculum stage starts.  Overrides are a nested dict applied on top;
``parse_overrides`` builds one from ``a.b.c=value`` strings.

The curriculum has four stages.  Everything is keyed on the *object index*, so a
run that draws three samples per object and a run that draws five step their
difficulty at the same point in training.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

from phyfuncgen import categories as cat

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
NUM_STAGES = 4

_INTERPOLATION = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; lists and scalars from ``override`` replace."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_overrides(assignments: list[str] | None) -> dict[str, Any]:
    """Turn ``["online.total_objects=60", ...]`` into a nested dict."""
    overrides: dict[str, Any] = {}
    for assignment in assignments or []:
        dotted, _, raw = assignment.partition("=")
        if not _:
            raise ValueError(f"override must look like key=value, got {assignment!r}")
        node = overrides
        parts = dotted.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return overrides


def _interpolate(cfg: dict[str, Any]) -> dict[str, Any]:
    """Expand ``${a.b}`` references so paths are written once."""

    def lookup(dotted: str) -> Any:
        node: Any = cfg
        for part in dotted.split("."):
            node = node[part]
        return node

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if isinstance(node, str):
            return _INTERPOLATION.sub(lambda m: str(lookup(m.group(1))), node)
        return node

    return walk(cfg)


def resolve_path(value: str) -> Path:
    """Paths in the config are relative to the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def apply_schedule(cfg: dict[str, Any], name: Any) -> None:
    """Fill the run length and the curriculum stage starts from a schedule preset."""
    presets = {str(key): value for key, value in cfg["schedules"].items()}
    if str(name) not in presets:
        raise KeyError(f"unknown schedule {name!r}; choose from {sorted(presets)}")
    preset = presets[str(name)]
    cfg["schedule"] = str(name)
    cfg["online"]["total_objects"] = int(preset["total_objects"])
    cfg["curriculum"]["stage_starts"] = [int(v) for v in preset["stage_starts"]]


def load(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = _load_yaml(CONFIG_DIR / "base.yaml")
    cfg["physics"] = _load_yaml(CONFIG_DIR / "physics.yaml")
    overrides = overrides or {}
    apply_schedule(cfg, overrides.get("schedule", cfg["schedule"]))
    cfg = deep_merge(cfg, overrides)      # explicit overrides win over the preset
    cfg["schedule"] = str(cfg["schedule"])
    cfg = _interpolate(cfg)
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    """Fail at load time rather than after a GPU has been claimed."""
    cat.resolve_enabled(cfg["dataset"].get("categories"))
    if int(cfg["online"]["total_objects"]) <= 0:
        raise ValueError("online.total_objects must be positive")
    if int(cfg["online"]["update_every_objects"]) <= 0:
        raise ValueError("online.update_every_objects must be positive")

    curriculum = cfg["curriculum"]
    starts = [int(v) for v in curriculum["stage_starts"]]
    if len(starts) != NUM_STAGES - 1 or starts != sorted(starts):
        raise ValueError("curriculum.stage_starts needs three increasing object counts")
    if len(curriculum["samples_per_object"]) != NUM_STAGES:
        raise ValueError("curriculum.samples_per_object needs one value per stage")
    for branch, knobs in curriculum["knobs"].items():
        if branch not in cfg["physics"]["branches"]:
            raise KeyError(f"curriculum.knobs names an unknown branch: {branch}")
        for knob, values in knobs.items():
            if len(values) != NUM_STAGES:
                raise ValueError(f"curriculum.knobs.{branch}.{knob} needs one value per stage")
    if not 0 <= int(curriculum["fixed_stage"]) < NUM_STAGES:
        raise ValueError("curriculum.fixed_stage must be 0..3")
    if float(cfg["trainer"]["kl_weight"]) <= 1.0:
        raise ValueError("trainer.kl_weight must be above 1 (see configs/base.yaml)")
    missing = [name for name in cat.ALL_CATEGORY_NAMES if name not in cfg["trainer"]["score_thresholds"]]
    if missing:
        raise KeyError(f"trainer.score_thresholds has no threshold for {missing}")


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------

def stage_for_object(cfg: dict[str, Any], object_index: int) -> int:
    curriculum = cfg["curriculum"]
    if not bool(curriculum["enabled"]):
        return int(curriculum["fixed_stage"])
    return sum(object_index >= int(start) for start in curriculum["stage_starts"])


def samples_for_object(cfg: dict[str, Any], object_index: int) -> int:
    curriculum = cfg["curriculum"]
    if not bool(curriculum["enabled"]):
        return int(cfg["online"]["samples_per_object"])
    return int(curriculum["samples_per_object"][stage_for_object(cfg, object_index)])


def physics_for_stage(cfg: dict[str, Any], stage: int) -> dict[str, Any]:
    """Physics config with every curriculum knob set to its value at ``stage``."""
    physics = copy.deepcopy(cfg["physics"])
    for branch, knobs in cfg["curriculum"]["knobs"].items():
        for knob, values in knobs.items():
            physics["branches"][branch][knob] = values[stage]
    return physics
