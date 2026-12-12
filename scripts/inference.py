#!/usr/bin/env python
"""Image to 3D with TRELLIS and the Functional3D adapter.

    python scripts/inference.py --image examples/cup.png examples/pipe.png \\
        --checkpoint checkpoints/functional3d_lora.safetensors --output outputs

Writes ``<output>/<image name>.glb`` for every image: the generated geometry, +Y up.
Without ``--checkpoint`` the pretrained TRELLIS model is sampled, which is the baseline
for the same image and seed.

The adapter is a LoRA on the sparse-structure flow model, the first stage of TRELLIS;
the sampling settings are the ``generation`` section of configs/base.yaml.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phyfuncgen import config as cfglib
from phyfuncgen import generation, runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", nargs="+", required=True, help="input images")
    parser.add_argument("--checkpoint", help="Functional3D LoRA weights (.safetensors); omit for pretrained TRELLIS")
    parser.add_argument("--output", default="outputs", help="output directory")
    parser.add_argument("--seed", type=int, default=0, help="noise seed")
    args = parser.parse_args()

    cfg = cfglib.load()
    gen_cfg = cfg["generation"]
    runtime.prepare(cfglib.resolve_path(cfg["paths"]["cache_root"]))
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline

    pipeline = TrellisImageTo3DPipeline.from_pretrained(cfg["paths"]["trellis_model"])
    generation.apply_lora(pipeline, args.checkpoint, gen_cfg["lora"])
    pipeline.rembg_session = generation.rembg_session(int(gen_cfg.get("rembg_threads", 8)))
    pipeline.cuda()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for image_path in args.image:
        mesh = generation.sample(pipeline, Image.open(image_path), args.seed, gen_cfg, {})
        target = output / f"{Path(image_path).stem}.glb"
        generation.export_glb(mesh, float(gen_cfg["glb_simplify"]), bool(gen_cfg["fill_holes"]), target)
        print(f"{image_path} -> {target}", flush=True)


if __name__ == "__main__":
    main()
