"""The online training loop.

A scheduler and nothing else: it never imports torch.  The heavy work runs in
three kinds of subprocess, and every boundary between them is a file::

    orchestrator --> generation worker (GPU)   candidates/*/generated.glb, cond.pt, sparse_x0.pt
                 --> evaluator (CPU, parallel) candidates/*/evaluation/reward.json
                 --> trainer (GPU)             updates/*/lora_step*.safetensors

The loop clock is objects visited.  Each iteration draws one object, generates k
samples of it with the current generator and scores them; every
``update_every_objects`` objects the trainer takes one LoRA update on that batch,
and the next batch is generated with the updated generator.

State is written to ``state.json`` after every update, and ``train`` continues
from it when pointed at an existing run directory.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from phyfuncgen import categories as cat
from phyfuncgen import config as cfglib
from phyfuncgen import data
from phyfuncgen.physics import settings as settingslib
from phyfuncgen.utils.io import (append_jsonl, emit, load_jsonl_index, read_json, read_jsonl,
                                 write_json, write_jsonl)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH", "")]))
    env.update(extra or {})
    return env


def visible_gpus() -> list[str]:
    listed = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    return listed or ["0"]


# ---------------------------------------------------------------------------
# One batch: generate, then simulate
# ---------------------------------------------------------------------------

class Tables:
    """Per-object lookup tables, loaded once per run."""

    def __init__(self, cfg: dict[str, Any]):
        dataset = cfg["dataset"]
        self.params = load_jsonl_index(dataset.get("per_object_params"), "object_id")
        self.references = load_jsonl_index(dataset.get("reference_meshes"), "condition_id")

    def reference_glb(self, object_id: str) -> str | None:
        row = self.references.get(object_id) or {}
        return row.get("reference_glb")


def make_candidate(cfg: dict[str, Any], tables: Tables, condition: data.Condition, stage: int,
                   seed: int, group_id: str, directory: Path) -> dict[str, Any]:
    """Write a candidate's simulation inputs and return its work item."""
    directory.mkdir(parents=True, exist_ok=True)
    physics = cfglib.physics_for_stage(cfg, stage)
    physics["splishsplash_python_lib"] = str(cfglib.resolve_path(cfg["paths"]["splishsplash_python_lib"]))
    settings = settingslib.build(condition, physics["branches"][condition.branch],
                                 tables.params.get(condition.object_id),
                                 tables.reference_glb(condition.object_id))
    write_json(directory / "physics.json", physics)
    write_json(directory / "settings.json", settings)
    return {
        "candidate_dir": str(directory),
        "object_id": condition.object_id,
        "category": condition.category.name,
        "branch": condition.branch,
        "image_path": condition.image_path,
        "seed": int(seed),
        "stage": int(stage),
        "group_id": group_id,
        "omp_threads": int(physics["solver"]["omp_threads"]),
    }


def simulate_candidate(item: dict[str, Any], glb_path: str | Path | None = None,
                       frame_every: int = 0) -> None:
    """Run the evaluator on one mesh; the result is evaluation/reward.json on disk.

    ``glb_path`` defaults to the candidate's own generated mesh.
    """
    directory = Path(item["candidate_dir"])
    command = [sys.executable, "-m", "phyfuncgen.evaluate",
               "--glb-path", str(glb_path or directory / "generated.glb"),
               "--output-dir", str(directory / "evaluation"),
               "--branch", item["branch"],
               "--physics-json", str(directory / "physics.json"),
               "--settings-json", str(directory / "settings.json"),
               "--frame-every", str(int(frame_every))]
    with open(directory / "evaluation.log", "w", encoding="utf-8") as log:
        subprocess.run(command, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT,
                       env=_subprocess_env({"OMP_NUM_THREADS": str(item["omp_threads"])}),
                       check=False)


def _generation_worker(cfg: dict[str, Any], items: list[dict[str, Any]], lora_path: str | None,
                       gpu: str, job_path: Path, pool: ThreadPoolExecutor,
                       futures: list[Future]) -> int:
    """Run one generation subprocess and queue each mesh for simulation as it appears."""
    write_json(job_path, {
        "cache_root": str(cfglib.resolve_path(cfg["paths"]["cache_root"])),
        "model_path": cfg["paths"]["trellis_model"],
        "lora_path": lora_path,
        "generation": cfg["generation"],
        "candidates": [{"candidate_dir": item["candidate_dir"], "image_path": item["image_path"],
                        "seed": item["seed"]} for item in items],
    })
    by_dir = {item["candidate_dir"]: item for item in items}
    command = [sys.executable, "-m", "phyfuncgen.generation", "--job", str(job_path)]
    with open(job_path.with_suffix(".log"), "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=str(REPO_ROOT), text=True, stdout=subprocess.PIPE,
                                   stderr=log, env=_subprocess_env({"CUDA_VISIBLE_DEVICES": gpu}))
        for line in process.stdout:
            log.write(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") != "candidate_generated":
                continue
            item = by_dir[event["candidate_dir"]]
            if (Path(item["candidate_dir"]) / "generated.glb").exists():
                futures.append(pool.submit(simulate_candidate, item))
        return process.wait()


def _collect(cfg: dict[str, Any], item: dict[str, Any], lora_path: str | None) -> dict[str, Any]:
    """Turn a candidate's files into its record."""
    directory = Path(item["candidate_dir"])
    generation = read_json(directory / "generation.json") if (directory / "generation.json").exists() else {}
    reward_path = directory / "evaluation" / "reward.json"
    reward = read_json(reward_path)["reward"] if reward_path.exists() else None

    has_latents = bool(generation.get("sparse_x0_pt"))
    if reward is not None and reward["score"] is None:
        status, score = "not_evaluable", None   # object-level limitation, see scenes.NotEvaluable
    elif reward is not None:
        status, score = "complete", float(reward["score"])
    elif not generation:
        status, score = "generation_failed", None
    else:
        # The generator produced something that could not be decoded or simulated:
        # the worst sample of its group, not a missing one.
        status = generation["status"] if generation["status"] != "complete" else "evaluation_failed"
        score = float(cfg["online"]["failed_candidate_score"]) if has_latents else None
    return {
        **{k: item[k] for k in ("object_id", "category", "branch", "seed", "stage", "group_id",
                                "candidate_dir", "image_path")},
        "status": status,
        "score": score,
        "raw_metrics": (reward or {}).get("raw_metrics", {}),
        "cond_pt": generation.get("cond_pt"),
        "sparse_x0_pt": generation.get("sparse_x0_pt"),
        "glb": generation.get("glb"),
        "lora_path": lora_path,
    }


def run_batch(cfg: dict[str, Any], items: list[dict[str, Any]], lora_path: str | None,
              batch_dir: Path) -> list[dict[str, Any]]:
    """Generate every candidate with the given adapter, simulate them, return their records."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    gpus = visible_gpus()
    shares = [items[i::len(gpus)] for i in range(len(gpus))]
    futures: list[Future] = []
    return_codes: list[int] = []
    with ThreadPoolExecutor(max_workers=int(cfg["online"]["simulation_workers"])) as pool:
        threads = []
        for gpu, share in zip(gpus, shares):
            if not share:
                continue
            thread = threading.Thread(
                target=lambda g=gpu, s=share: return_codes.append(_generation_worker(
                    cfg, s, lora_path, g, batch_dir / f"generation_gpu{g}.json", pool, futures)))
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        for future in futures:
            future.result()

    records = [_collect(cfg, item, lora_path) for item in items]
    if any(return_codes) and not any(r["status"] != "generation_failed" for r in records):
        raise RuntimeError(f"the generation worker failed for the whole batch; see {batch_dir}")
    simulated = [r for r in records if r["glb"] and r["status"] != "not_evaluable"]
    if simulated and all(r["status"] == "evaluation_failed" for r in simulated):
        raise RuntimeError(f"every simulation in the batch failed; see evaluation.log under {batch_dir}")
    return records


# ---------------------------------------------------------------------------
# One update
# ---------------------------------------------------------------------------

def run_update(cfg: dict[str, Any], run_dir: Path, records: list[dict[str, Any]], update_index: int,
               lora_path: str | None, trainer_state: str | None) -> dict[str, Any] | None:
    """One trainer subprocess on one batch; returns its result, or None if skipped."""
    usable = [r for r in records if r["score"] is not None and r["sparse_x0_pt"]]
    update_dir = run_dir / "updates" / f"{update_index:06d}"
    write_jsonl(update_dir / "records.jsonl", usable)
    if len(usable) < int(cfg["online"]["min_scored_records_before_update"]):
        emit("update_skipped", update=update_index, usable=len(usable))
        return None

    job_path = update_dir / "job.json"
    write_json(job_path, {
        "cache_root": str(cfglib.resolve_path(cfg["paths"]["cache_root"])),
        "model_path": cfg["paths"]["sparse_flow_model"],
        "lora": cfg["generation"]["lora"],
        "trainer": cfg["trainer"],
        "records_jsonl": str(update_dir / "records.jsonl"),
        "output_dir": str(update_dir),
        "update_index": update_index,
        "initial_lora_path": lora_path,
        "initial_trainer_state_path": trainer_state,
    })
    command = [sys.executable, "-m", "phyfuncgen.training.trainer", "--job", str(job_path)]
    with open(update_dir / "trainer.log", "w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT,
                                 env=_subprocess_env({"CUDA_VISIBLE_DEVICES": visible_gpus()[0]}),
                                 check=False)
    if process.returncode != 0:
        # A retry overwrites trainer.log, so keep the failed attempt's log next to it.
        failed_log = update_dir / f"trainer_failed_exit{process.returncode}.log"
        shutil.copyfile(update_dir / "trainer.log", failed_log)
        raise RuntimeError(f"update {update_index} failed; see {failed_log}")
    return read_json(update_dir / "result.json")


def recent_records(run_dir: Path, objects: int) -> list[dict[str, Any]]:
    """Scored records of the last ``objects`` training objects, for replay."""
    path = run_dir / "records.jsonl"
    if objects <= 0 or not path.exists():
        return []
    records = read_jsonl(path)
    groups: list[str] = []
    for record in reversed(records):
        if record["group_id"] not in groups:
            groups.append(record["group_id"])
        if len(groups) > objects:
            break
    keep = set(groups[:objects])
    return [r for r in records if r["group_id"] in keep and r.get("score") is not None]


def _prune_updates(run_dir: Path, keep: int, live: tuple[str | None, ...]) -> None:
    """Drop the weights of old updates; logs and records stay."""
    live_paths = {str(Path(p).resolve()) for p in live if p}
    update_dirs = sorted((run_dir / "updates").glob("[0-9]*"))
    for update_dir in update_dirs[:-keep] if keep > 0 else []:
        for path in list(update_dir.glob("*.safetensors")) + list(update_dir.glob("trainer_state.pt")):
            if str(path.resolve()) not in live_paths:
                path.unlink()


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def train(cfg: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    """Run, or continue, training until ``online.total_objects`` objects have been visited."""
    online = cfg["online"]
    if run_dir is None:
        run_dir = cfglib.resolve_path(cfg["paths"]["output_root"]) / time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    state_path = run_dir / "state.json"
    state = read_json(state_path) if state_path.exists() else {
        "object_index": 0, "candidate_index": 0, "update_index": 0,
        "lora_path": None, "trainer_state_path": None}
    write_json(run_dir / "resolved_config.json", cfg)

    names = cat.resolve_enabled(cfg["dataset"]["categories"])
    schedule = data.ObjectSchedule(data.load_conditions(cfg["dataset"]["train_manifest"], names),
                                   names, int(online["base_seed"]))
    tables = Tables(cfg)
    emit("run_start", run_dir=str(run_dir), resumed_at_object=state["object_index"],
         total_objects=int(online["total_objects"]), pools=schedule.pool_sizes())

    total = int(online["total_objects"])
    per_update = int(online["update_every_objects"])
    while state["object_index"] < total:
        first = state["object_index"]
        last = min(first + per_update, total)
        update_index = state["update_index"] + 1
        batch_dir = run_dir / "candidates" / f"update_{update_index:06d}"
        if batch_dir.exists():  # left over from an interrupted attempt at this batch
            shutil.rmtree(batch_dir)

        items = []
        candidate_index = state["candidate_index"]
        for object_index in range(first, last):
            condition = schedule.condition_for(object_index)
            stage = cfglib.stage_for_object(cfg, object_index)
            for _ in range(cfglib.samples_for_object(cfg, object_index)):
                items.append(make_candidate(
                    cfg, tables, condition, stage,
                    seed=int(online["base_seed"]) + candidate_index,
                    group_id=f"object_{object_index:06d}",
                    directory=batch_dir / f"{candidate_index:07d}"))
                candidate_index += 1

        records = run_batch(cfg, items, state["lora_path"], batch_dir)
        scores = [r["score"] for r in records if r["score"] is not None]
        emit("batch_scored", update=update_index, objects=[first, last], candidates=len(records),
             mean_score=sum(scores) / len(scores) if scores else None,
             statuses={s: sum(r["status"] == s for r in records) for s in {r["status"] for r in records}})

        replay = recent_records(run_dir, int(online["replay_objects"]))
        result = run_update(cfg, run_dir, records + replay, update_index,
                            state["lora_path"], state["trainer_state_path"])
        if result is not None:
            state["lora_path"] = result["lora_path"]
            state["trainer_state_path"] = result["trainer_state_path"]
            append_jsonl(run_dir / "updates.jsonl", {
                "update": update_index, "objects_seen": last,
                "mean_score": sum(scores) / len(scores) if scores else None, **result})
            emit("update_done", update=update_index, objects_seen=last,
                 loss=result["mean_loss"], fm=result["mean_fm"], kl=result["mean_kl"])

        # Written only now, so a batch redone after a crash is recorded once.
        for record in records:
            append_jsonl(run_dir / "records.jsonl", {"update": update_index, **record})
        state.update(object_index=last, candidate_index=candidate_index, update_index=update_index)
        every = int(online["milestone_every_objects"])
        if every > 0 and state["lora_path"] and last // every > first // every:
            milestone = run_dir / "milestones" / f"lora_object{(last // every) * every:06d}.safetensors"
            milestone.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(state["lora_path"], milestone)
        _prune_updates(run_dir, int(online["keep_latest_updates"]),
                       (state["lora_path"], state["trainer_state_path"]))
        write_json(state_path, state)

    emit("run_finished", run_dir=str(run_dir), **state)
    return {"run_dir": str(run_dir), **state}
