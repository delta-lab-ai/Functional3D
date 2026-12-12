"""One LoRA update, run as a subprocess by the orchestrator.

    python -m phyfuncgen.training.trainer --job job.json

Loads only the sparse-structure flow model (the first stage of TRELLIS), never the
full pipeline, and minimises the reward-weighted flow-matching loss with KL
regularisation (``phyfuncgen/training/losses.py``) on the geometries of the update.

The frozen reference is copied *after* PEFT wraps the model and *before* any
trained adapter is loaded.  A freshly initialised LoRA is an exact identity, so
that copy is the pretrained model; taking it after the load would anchor the KL
term to the current generator instead, and the anchor would drift with it.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from phyfuncgen import runtime
from phyfuncgen.utils.io import append_jsonl, read_json, read_jsonl, write_json


def train(job: dict[str, Any]) -> dict[str, Any]:
    import torch
    from peft import get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from trellis import models

    from phyfuncgen.training.dataset import LabelledSampleDataset, binary_labels
    from phyfuncgen.training.losses import reward_weighted_loss, sample_timesteps

    cfg = job["trainer"]
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"]) + int(job.get("update_index", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    records = [r for r in read_jsonl(job["records_jsonl"])
               if r.get("score") is not None and r.get("cond_pt") and r.get("sparse_x0_pt")]
    labels = binary_labels(records, cfg["score_thresholds"])
    steps = int(cfg["train_steps_per_update"])
    accumulation = int(cfg["gradient_accumulation_steps"])
    batch_size = int(cfg["batch_size"])
    dataset = LabelledSampleDataset(records, labels, steps * accumulation * batch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = models.from_pretrained(job["model_path"]).cuda()
    runtime.disable_peft_quantized_dispatch()
    model = get_peft_model(model, runtime.lora_config(job["lora"]))
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    if job.get("initial_lora_path"):
        runtime.load_lora_state(model, job["initial_lora_path"])
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]),
        betas=(float(cfg["adam_beta1"]), float(cfg["adam_beta2"])),
        weight_decay=float(cfg["adam_weight_decay"]),
        eps=float(cfg["adam_epsilon"]),
    )
    cumulative_steps = 0
    if job.get("initial_trainer_state_path"):
        state = torch.load(job["initial_trainer_state_path"], map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        cumulative_steps = int(state["cumulative_steps"])

    precision = str(cfg.get("mixed_precision", "")).lower()
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    log_path = out / "train_log.jsonl"
    totals: dict[str, float] = {}
    step = 0
    optimizer.zero_grad(set_to_none=True)
    for micro_step, batch in enumerate(loader, start=1):
        x0 = batch["x0"].cuda()
        cond = batch["cond"].cuda()
        label = batch["label"].cuda()
        t = sample_timesteps(float(cfg["t_logit_normal_mu"]), float(cfg["t_logit_normal_sigma"]),
                             x0.shape[0], x0.device)
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            loss, parts = reward_weighted_loss(model, reference, x0, cond, label, t, float(cfg["kl_weight"]))
        (loss / accumulation).backward()
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value / accumulation
        if micro_step % accumulation == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            append_jsonl(log_path, {"step": cumulative_steps + step, **totals})
            totals = {}

    cumulative_steps += step
    lora_path = out / f"lora_step{cumulative_steps:07d}.safetensors"
    save_file(get_peft_model_state_dict(model), str(lora_path))
    state_path = out / "trainer_state.pt"
    torch.save({"optimizer": optimizer.state_dict(), "cumulative_steps": cumulative_steps}, state_path)

    log = read_jsonl(log_path)
    result = {
        "lora_path": str(lora_path),
        "trainer_state_path": str(state_path),
        "cumulative_steps": cumulative_steps,
        "num_records": len(records),
        "num_groups": len({r["group_id"] for r in records}),
        "num_positive_labels": sum(y > 0 for y in labels),
        "num_negative_labels": sum(y < 0 for y in labels),
        **{f"mean_{key}": sum(row[key] for row in log) / len(log) for key in log[0] if key != "step"},
    }
    write_json(out / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="One LoRA update on a batch of scored candidates.")
    parser.add_argument("--job", required=True, help="job JSON written by the orchestrator")
    args = parser.parse_args()
    job = read_json(args.job)
    runtime.prepare(job["cache_root"])
    result = train(job)
    print(json.dumps({"event": "update_finished", **result}), flush=True)


if __name__ == "__main__":
    main()
