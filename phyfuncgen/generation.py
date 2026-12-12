"""Generation worker: sample a batch of candidate geometries with TRELLIS + LoRA.

Run as a subprocess by the orchestrator, one process per batch and GPU::

    python -m phyfuncgen.generation --job job.json

The pipeline is loaded once and every candidate of the job is sampled with it.
After each candidate the worker prints one JSON line, which is how the
orchestrator knows a mesh is ready to simulate while the next one is sampling.

Training needs two tensors per candidate: the image conditioning and the
sampled sparse-structure latent ``x0``.  They are saved before the mesh is
decoded, so a candidate whose decode fails still reaches the trainer -- as the
worst sample of its group rather than as a missing one.  The exception is a
candidate that fails because the GPU is out of memory: that is not the sample's
fault, so it is retried and, failing that, left out of training altogether.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from phyfuncgen import runtime
from phyfuncgen.utils.io import read_json, write_json


# A shared GPU can be full for a while; sample again before giving up on a candidate.
OUT_OF_MEMORY_ATTEMPTS = 5
OUT_OF_MEMORY_WAIT_SECONDS = 60


class VoxelBudgetExceeded(RuntimeError):
    """The sampled structure is too dense to decode (spconv indexes with int32)."""


def apply_lora(pipeline: Any, lora_path: str | None, lora_cfg: dict[str, Any]) -> None:
    """Wrap the sparse-structure flow model (the first stage of TRELLIS) with the trained adapter."""
    if not lora_path:
        return
    from peft import get_peft_model

    key = "sparse_structure_flow_model"
    base = pipeline.models[key]
    runtime.disable_peft_quantized_dispatch()
    model = get_peft_model(base, runtime.lora_config(lora_cfg))
    for attribute in ("resolution", "in_channels", "out_channels"):
        if hasattr(base, attribute) and not hasattr(model, attribute):
            setattr(model, attribute, getattr(base, attribute))
    runtime.load_lora_state(model, lora_path)
    model.eval()
    pipeline.models[key] = model


def sample(pipeline: Any, image: Any, seed: int, gen_cfg: dict[str, Any],
           latents: dict[str, Any]) -> Any:
    """TRELLIS sampling, done by hand so ``cond`` and ``x0`` can be captured.

    ``latents`` is filled as soon as the sparse structure exists, before the
    decode stages that can fail.
    """
    import torch

    with torch.no_grad():
        cond = pipeline.get_cond([pipeline.preprocess_image(image)])
        torch.manual_seed(seed)
        flow_model = pipeline.models["sparse_structure_flow_model"]
        resolution = flow_model.resolution
        noise = torch.randn(1, flow_model.in_channels, resolution, resolution, resolution).to(pipeline.device)
        sampler_params = {**pipeline.sparse_structure_sampler_params,
                          "steps": int(gen_cfg["sparse_structure_steps"]),
                          "cfg_strength": float(gen_cfg["sparse_structure_cfg_strength"])}
        sparse_x0 = pipeline.sparse_structure_sampler.sample(
            flow_model, noise, **cond, **sampler_params, verbose=False).samples
        latents["cond"] = cond["cond"][0]
        latents["sparse_x0"] = sparse_x0[0]

        decoder = pipeline.models["sparse_structure_decoder"]
        coords = torch.argwhere(decoder(sparse_x0) > 0)[:, [0, 2, 3, 4]].int()
        latents["active_voxels"] = int(coords.shape[0])
        budget = int(gen_cfg.get("max_active_voxels", 0) or 0)
        if budget and latents["active_voxels"] > budget:
            raise VoxelBudgetExceeded(f"{latents['active_voxels']} active voxels exceed {budget}")
        slat = pipeline.sample_slat(cond, coords, {"steps": int(gen_cfg["slat_steps"]),
                                                   "cfg_strength": float(gen_cfg["slat_cfg_strength"])})
        return pipeline.decode_slat(slat, ["mesh"])["mesh"][0]


def export_glb(mesh: Any, simplify: float, fill_holes: bool, path: Path) -> None:
    """Simplify, optionally fill holes, rotate z-up to y-up and write the mesh.

    The rotation is why every object reaches the physics layer with +Y up.
    Texture baking is skipped: nothing downstream reads appearance.
    """
    import trimesh
    from trellis.utils import postprocessing_utils

    vertices, faces = postprocessing_utils.postprocess_mesh(
        mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(),
        simplify=simplify > 0, simplify_ratio=simplify,
        fill_holes=fill_holes, fill_holes_max_hole_size=0.04,
        fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - simplify)),
        fill_holes_resolution=1024, fill_holes_num_views=1000, verbose=False)
    vertices = vertices @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    trimesh.Trimesh(vertices, faces).export(path)


def rembg_session(threads: int) -> Any:
    """Background-removal session with a bounded onnxruntime thread pool.

    onnxruntime sizes its default pool from the machine's physical cores, not
    from the job's CPU allocation, which oversubscribes a shared node and makes
    one u2net call many times slower.  rembg reads OMP_NUM_THREADS only while
    the session is created, so the variable is set just for that call.
    """
    import os
    import rembg

    saved = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = str(int(threads))
    try:
        return rembg.new_session("u2net")
    finally:
        if saved is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = saved


def generate_candidate(pipeline: Any, candidate: dict[str, Any], gen_cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from PIL import Image

    directory = Path(candidate["candidate_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    latents: dict[str, Any] = {}
    result: dict[str, Any] = {"status": "complete", "seed": int(candidate["seed"])}
    mesh = None
    for attempt in range(OUT_OF_MEMORY_ATTEMPTS):
        latents.clear()
        try:
            mesh = sample(pipeline, Image.open(candidate["image_path"]), int(candidate["seed"]),
                          gen_cfg, latents)
        except VoxelBudgetExceeded as exc:
            result.update(status="voxel_budget_exceeded", error=str(exc))
        except torch.cuda.OutOfMemoryError as exc:
            # The GPU ran out of memory, which says nothing about the sample.
            # Wait for memory and sample again; a sample that still does not
            # fit is recorded without latents so that it is never scored.
            torch.cuda.empty_cache()
            if attempt + 1 < OUT_OF_MEMORY_ATTEMPTS:
                time.sleep(OUT_OF_MEMORY_WAIT_SECONDS)
                continue
            latents.clear()
            result.update(status="out_of_memory", error=repr(exc)[:300])
        except RuntimeError as exc:
            if "sparse_x0" not in latents:
                raise
            result.update(status="decode_failed", error=repr(exc)[:300])
        break

    if "sparse_x0" in latents:
        torch.save(latents["cond"].to(dtype=torch.bfloat16).cpu(), directory / "cond.pt")
        torch.save(latents["sparse_x0"].to(dtype=torch.bfloat16).cpu(), directory / "sparse_x0.pt")
        result.update(cond_pt=str(directory / "cond.pt"),
                      sparse_x0_pt=str(directory / "sparse_x0.pt"),
                      active_voxels=latents.get("active_voxels"))
    if mesh is not None:
        try:
            export_glb(mesh, float(gen_cfg["glb_simplify"]), bool(gen_cfg["fill_holes"]),
                       directory / "generated.glb")
            result["glb"] = str(directory / "generated.glb")
        except Exception as exc:
            result.update(status="export_failed", error=repr(exc)[:300])
    write_json(directory / "generation.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a batch of candidates.")
    parser.add_argument("--job", required=True, help="job JSON written by the orchestrator")
    args = parser.parse_args()
    job = read_json(args.job)

    runtime.prepare(job["cache_root"])
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline

    pipeline = TrellisImageTo3DPipeline.from_pretrained(job["model_path"])
    apply_lora(pipeline, job.get("lora_path"), job["generation"]["lora"])
    pipeline.rembg_session = rembg_session(int(job["generation"].get("rembg_threads", 8)))
    pipeline.cuda()

    for candidate in job["candidates"]:
        result = generate_candidate(pipeline, candidate, job["generation"])
        torch.cuda.empty_cache()
        print(json.dumps({"event": "candidate_generated",
                          "candidate_dir": candidate["candidate_dir"],
                          "status": result["status"]}), flush=True)


if __name__ == "__main__":
    main()
