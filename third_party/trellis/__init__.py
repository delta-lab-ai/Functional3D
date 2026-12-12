import os
from pathlib import Path


def _configure_runtime_cache_dirs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scratch_root = Path(os.environ.get("TRELLIS_CACHE_ROOT", repo_root / ".cache"))
    configured_dirs = {}
    for env_name, rel_path in [
        ("XDG_CACHE_HOME", ".cache"),
        ("HF_HOME", ".cache/huggingface"),
        ("HUGGINGFACE_HUB_CACHE", ".cache/huggingface/hub"),
        ("TRANSFORMERS_CACHE", ".cache/huggingface/transformers"),
        ("HF_XET_CACHE", ".cache/huggingface/xet"),
        ("TORCH_HOME", ".cache/torch"),
        ("WARP_CACHE_PATH", ".cache/warp"),
        ("NUMBA_CACHE_DIR", ".cache/numba"),
        ("MPLCONFIGDIR", ".cache/matplotlib"),
    ]:
        current_value = os.environ.get(env_name)
        if not current_value:
            cache_dir = (scratch_root / rel_path).resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ[env_name] = str(cache_dir)
            configured_dirs[env_name] = str(cache_dir)
    try:
        from huggingface_hub import constants as hf_constants

        if "HF_HOME" in configured_dirs:
            hf_constants.HF_HOME = configured_dirs["HF_HOME"]
        if "HUGGINGFACE_HUB_CACHE" in configured_dirs:
            hf_constants.HF_HUB_CACHE = configured_dirs["HUGGINGFACE_HUB_CACHE"]
            hf_constants.HUGGINGFACE_HUB_CACHE = configured_dirs["HUGGINGFACE_HUB_CACHE"]
        if "HF_XET_CACHE" in configured_dirs and hasattr(hf_constants, "HF_XET_CACHE"):
            hf_constants.HF_XET_CACHE = configured_dirs["HF_XET_CACHE"]
    except Exception:
        pass


_configure_runtime_cache_dirs()


def _install_torch_transformers_compat() -> None:
    try:
        import torch
    except Exception:
        return
    if not hasattr(torch, "float8_e8m0fnu"):
        torch.float8_e8m0fnu = torch.uint8


_install_torch_transformers_compat()

from . import models
from . import modules
from . import pipelines
from . import renderers
from . import representations
from . import utils
