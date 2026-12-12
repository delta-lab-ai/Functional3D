"""Scored candidates -> binary rewards.

This is the only place a physics reward touches training.  A geometry whose
reward ``r`` reaches the threshold of its functional prior
(``trainer.score_thresholds``) gets the label ``y = +1``, every other one
``y = -1``.  A positive label pulls the generator toward a geometry, a negative
one pushes it away.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset


def binary_labels(records: list[dict[str, Any]], thresholds: dict[str, Any]) -> list[float]:
    """One label per record, in the order given."""
    return [1.0 if float(record["score"]) >= float(thresholds[record["category"]]) else -1.0
            for record in records]


class LabelledSampleDataset(Dataset):
    """Cycles through the records of one update; each item is one generated geometry."""

    def __init__(self, records: list[dict[str, Any]], labels: list[float], size: int):
        if not records:
            raise ValueError("no scored records with latents to train on")
        self.records = records
        self.labels = labels
        self.size = int(size)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, Any]:
        position = index % len(self.records)
        record = self.records[position]
        return {
            "cond": torch.load(record["cond_pt"], weights_only=True, map_location="cpu").float(),
            "x0": torch.load(record["sparse_x0_pt"], weights_only=True, map_location="cpu").float(),
            "label": torch.tensor(self.labels[position], dtype=torch.float32),
        }
