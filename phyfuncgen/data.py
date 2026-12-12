"""Training data: manifest rows become Conditions, and the object schedule.

The schedule keeps the category round-robin of the original manifest order
(object ``i`` belongs to category ``i mod n``) but draws the object itself at
random, with replacement, from that category's pool.  The draw is a pure function
of ``(seed, object_index)``, so a resumed run continues the same sequence.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from phyfuncgen import categories as cat


@dataclass(frozen=True)
class Condition:
    """One object the generator is asked to produce."""

    object_id: str
    image_path: str
    category: cat.Category
    front_axis: str   # heading of airplanes and vehicles; "" elsewhere
    up_axis: str

    @property
    def branch(self) -> str:
        return self.category.branch


def load_conditions(manifest_csv: str | Path, categories: tuple[str, ...]) -> list[Condition]:
    """Read a manifest, keeping rendered rows of the enabled categories."""
    path = Path(manifest_csv).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    enabled = set(categories)
    conditions: list[Condition] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("cond_rendered", "true")).strip().lower() not in {"1", "true", "yes"}:
                continue
            name = (row.get("training_category") or "").strip()
            if name not in enabled:
                continue
            image = Path(row["condition_image"]).expanduser()
            if not image.exists():
                continue
            conditions.append(
                Condition(
                    object_id=str(row["sha256"]),
                    image_path=str(image),
                    category=cat.get(name),
                    front_axis=(row.get("front_axis") or "").strip(),
                    up_axis=(row.get("up_axis") or "").strip(),
                )
            )
    if not conditions:
        raise RuntimeError(f"no usable conditions in {path} for categories {sorted(enabled)}")
    return conditions


class ObjectSchedule:
    """Category round-robin with a random object inside the category."""

    def __init__(self, conditions: list[Condition], categories: tuple[str, ...], seed: int):
        self.categories = categories
        self.seed = int(seed)
        self.pools: dict[str, list[Condition]] = {name: [] for name in categories}
        for condition in conditions:
            self.pools[condition.category.name].append(condition)
        empty = [name for name, pool in self.pools.items() if not pool]
        if empty:
            raise RuntimeError(f"no training objects for categories: {empty}")

    def condition_for(self, object_index: int) -> Condition:
        category = self.categories[object_index % len(self.categories)]
        rng = random.Random(f"{self.seed}:{object_index}")
        return rng.choice(self.pools[category])

    def pool_sizes(self) -> dict[str, int]:
        return {name: len(pool) for name, pool in self.pools.items()}

