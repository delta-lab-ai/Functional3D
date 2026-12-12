"""Registry of trainable categories.

A *category* is the manifest's ``training_category``.  A *branch* is the physics
setup a category is scored under.  Vehicles and airplanes share the ``wind_drag``
branch (one simulation) but are scored by different formulas, which is what
``object_class`` selects.
"""

from __future__ import annotations

from dataclasses import dataclass

BRANCH_FLOAT = "water_float_stability"
BRANCH_STATIC = "static_stability"
BRANCH_CONTAINER = "container_leakage"
BRANCH_PIPE = "pipe_flow"
BRANCH_WIND = "wind_drag"

ALL_BRANCHES = (BRANCH_FLOAT, BRANCH_STATIC, BRANCH_CONTAINER, BRANCH_PIPE, BRANCH_WIND)


@dataclass(frozen=True)
class Category:
    name: str
    branch: str
    object_class: str | None = None


# Registry order is the round-robin order of the training loop.
CATEGORIES: dict[str, Category] = {
    c.name: c
    for c in (
        Category("container", BRANCH_CONTAINER),
        Category("floating_object", BRANCH_FLOAT),
        Category("pipe_or_tube", BRANCH_PIPE),
        Category("stable_object", BRANCH_STATIC),
        Category("wind_drag_airplane", BRANCH_WIND, object_class="airplane"),
        Category("wind_drag_vehicle", BRANCH_WIND, object_class="vehicle"),
    )
}

ALL_CATEGORY_NAMES = tuple(CATEGORIES)


def get(name: str) -> Category:
    try:
        return CATEGORIES[name]
    except KeyError:
        raise KeyError(
            f"unknown training_category {name!r}; known: {', '.join(ALL_CATEGORY_NAMES)}"
        ) from None


def resolve_enabled(requested: list[str] | str | None) -> tuple[str, ...]:
    """Normalise ``dataset.categories`` into a validated tuple in registry order."""
    if requested is None or requested == "all" or requested == ["all"]:
        return ALL_CATEGORY_NAMES
    if isinstance(requested, str):
        requested = [requested]
    unknown = [name for name in requested if name not in CATEGORIES]
    if unknown:
        raise KeyError(
            f"unknown categories {unknown}; known: {', '.join(ALL_CATEGORY_NAMES)}"
        )
    if not requested:
        raise ValueError("dataset.categories is empty")
    return tuple(name for name in ALL_CATEGORY_NAMES if name in set(requested))
