"""Process environment TRELLIS needs before it can be imported.

Used by the GPU processes (generation, trainer, inference).  None of this is part of
the method; it is what the software stack requires:

* cache redirection keeps the downloaded weights inside the repository's cache directory,
* cached weights are used without contacting GitHub or the Hugging Face Hub, so
  a network hiccup cannot kill a worker (export ``HF_HUB_OFFLINE=0`` to download
  a model that is not cached yet),
* the ittnotify stub supplies profiler symbols the installed torch/MKL expects,
* the two torch shims bridge a transformers / torch version gap that otherwise
  breaks ``import peft``.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_ITT_STUB_C = r"""
int iJIT_NotifyEvent(int event_type, void *event_specific_data) {
    (void)event_type; (void)event_specific_data; return 0;
}
int iJIT_IsProfilingActive(void) { return 0; }
unsigned int iJIT_GetNewMethodID(void) { static unsigned int id = 1; return id++; }
"""

_CACHE_DIRS = {
    "XDG_CACHE_HOME": ".cache",
    "HF_HOME": ".cache/huggingface",
    "HUGGINGFACE_HUB_CACHE": ".cache/huggingface/hub",
    "HF_XET_CACHE": ".cache/huggingface/xet",
    "TORCH_HOME": ".cache/torch",
    "WARP_CACHE_PATH": "warp",
    "NUMBA_CACHE_DIR": "numba",
    "MPLCONFIGDIR": "matplotlib",
}


def _configure_caches(cache_root: str | Path) -> None:
    root = Path(cache_root).expanduser().resolve()
    for name, relative in _CACHE_DIRS.items():
        if not os.environ.get(name):
            directory = root / relative
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(directory)


def _use_cached_weights() -> None:
    """Serve models from the local caches instead of asking the network first."""
    import torch

    if any(Path(os.environ["HUGGINGFACE_HUB_CACHE"]).glob("models--*")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    hub_load = torch.hub.load

    def load(repo_or_dir, model, *args, **kwargs):
        cached = Path(torch.hub.get_dir()) / (str(repo_or_dir).replace("/", "_") + "_main")
        if kwargs.get("source", "github") == "github" and cached.is_dir():
            return hub_load(str(cached), model, *args, **{**kwargs, "source": "local"})
        return hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = load


def _load_ittnotify_stub() -> None:
    stub = Path(tempfile.gettempdir()) / f"libittnotify_stub_{os.getuid()}.so"
    if not stub.exists():
        # Build under a private name and rename: several workers starting at
        # once must never see a half-written library.
        source = stub.with_name(f"{stub.stem}_{os.getpid()}.c")
        built = stub.with_name(f"{stub.stem}_{os.getpid()}.so")
        source.write_text(_ITT_STUB_C, encoding="utf-8")
        subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(built)],
                       check=True, capture_output=True, text=True)
        os.replace(built, stub)
    ctypes.CDLL(str(stub), mode=ctypes.RTLD_GLOBAL)


def _install_torch_shims() -> None:
    import torch

    if not hasattr(torch, "float8_e8m0fnu"):
        torch.float8_e8m0fnu = torch.uint8
    if "torch.distributed.tensor.device_mesh" not in sys.modules:
        import torch.distributed.device_mesh as device_mesh

        shim = types.ModuleType("torch.distributed.tensor.device_mesh")
        for name in ("DeviceMesh", "init_device_mesh", "_mesh_resources"):
            if hasattr(device_mesh, name):
                setattr(shim, name, getattr(device_mesh, name))
        sys.modules["torch.distributed.tensor.device_mesh"] = shim


def prepare(cache_root: str | Path) -> None:
    """Call once, before importing ``trellis`` or ``peft``."""
    _configure_caches(cache_root)
    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
    third_party = str(REPO_ROOT / "third_party")
    if third_party not in sys.path:
        sys.path.insert(0, third_party)
    try:
        _load_ittnotify_stub()
    except (OSError, subprocess.CalledProcessError):
        pass    # no C compiler: fine unless this torch/MKL build needs the symbols
    _install_torch_shims()
    _use_cached_weights()


def disable_peft_quantized_dispatch() -> None:
    """Stop PEFT from probing an optional quantisation package that breaks LoRA setup here."""
    try:
        import peft.import_utils as import_utils

        if hasattr(import_utils.is_gptqmodel_available, "cache_clear"):
            import_utils.is_gptqmodel_available.cache_clear()
        import_utils.is_gptqmodel_available = lambda: False
        for module_name in ("peft.tuners.lora.awq", "peft.tuners.lora.gptq"):
            try:
                module = __import__(module_name, fromlist=["_"])
                module.is_gptqmodel_available = lambda: False
            except Exception:
                pass
    except Exception:
        pass


def lora_config(lora_cfg: dict):
    from peft import LoraConfig

    return LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
    )


def load_lora_state(model, path: str | Path) -> None:
    """Load LoRA weights and refuse a checkpoint that does not match the adapter."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(str(path), device="cpu")
    result = set_peft_model_state_dict(model, state)
    unexpected = list(getattr(result, "unexpected_keys", []))
    missing = sorted(set(state) - set(get_peft_model_state_dict(model)))
    if unexpected or missing:
        raise RuntimeError(f"LoRA checkpoint did not load cleanly: {path}; "
                           f"unexpected={unexpected[:5]} missing={missing[:5]}")
