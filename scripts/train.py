#!/usr/bin/env python
"""Train, or continue training.

    python scripts/train.py                      # 1000 objects, curriculum stages every 200
    python scripts/train.py --schedule 2000      # 2000 objects, curriculum stages every 500
    python scripts/train.py --schedule 3000      # 3000 objects, curriculum stages every 500
    python scripts/train.py --set online.total_objects=6 curriculum.enabled=false
    python scripts/train.py --set "dataset.categories=[container, pipe_or_tube]"
    python scripts/train.py --resume runs/20261001_120000

Every setting lives in configs/base.yaml and configs/physics.yaml; ``--set``
overrides any of them by dotted path.  A resumed run reuses the config saved in
its run directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phyfuncgen import config as cfglib
from phyfuncgen.orchestrator import train
from phyfuncgen.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schedule", choices=["1000", "2000", "3000"],
                        help="training schedule preset of configs/base.yaml (default: 1000)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides by dotted path")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue an existing run")
    args = parser.parse_args()

    overrides = cfglib.parse_overrides(args.set)
    if args.schedule and not args.resume:
        overrides["schedule"] = args.schedule
    if args.resume:
        cfg = cfglib.deep_merge(read_json(Path(args.resume) / "resolved_config.json"), overrides)
        cfglib.validate(cfg)
        train(cfg, args.resume)
    else:
        train(cfglib.load(overrides))


if __name__ == "__main__":
    main()
