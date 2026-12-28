"""Small shared helpers: logging, seeding, dtypes, memory, json."""
from __future__ import annotations

import gc
import json
import logging
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

_LOGGER_NAME = "distill"


def get_logger(name: str = _LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def add_file_log(path: Path) -> None:
    """Also write log lines to a file (one handler per path)."""
    logger = get_logger()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path.resolve():
            return
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)


log = get_logger()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bf16_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def resolve_dtype(name: str) -> torch.dtype:
    """'auto' -> bf16 on Ampere+ GPUs, fp16 on older GPUs (T4), fp32 on CPU."""
    name = (name or "auto").lower()
    if name == "auto":
        if bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    table = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
             "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
             "fp32": torch.float32, "float32": torch.float32}
    if name not in table:
        raise ValueError(f"unknown dtype {name!r}")
    dt = table[name]
    if dt is torch.bfloat16 and torch.cuda.is_available() and not bf16_supported():
        raise RuntimeError("this GPU has no bf16 support (e.g. T4); use fp16 or auto")
    return dt


def device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def gpu_mem() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "gpu/alloc_gb": torch.cuda.memory_allocated() / 2**30,
        "gpu/reserved_gb": torch.cuda.memory_reserved() / 2**30,
        "gpu/peak_gb": torch.cuda.max_memory_allocated() / 2**30,
    }


def free_memory() -> None:
    """Collect garbage and release cached CUDA memory. Drop your references first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def disk_free_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def load_json(path: str | Path, default: Optional[Any] = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def count_params(model: torch.nn.Module) -> Dict[str, int]:
    total = trainable = 0
    for p in model.parameters():
        n = p.numel()
        # bnb 4-bit params pack two values per byte
        if p.__class__.__name__ == "Params4bit":
            n *= 2
        total += n
        if p.requires_grad:
            trainable += n
    return {"params_total": total, "params_trainable": trainable}


def describe_env() -> Dict[str, Any]:
    info: Dict[str, Any] = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1),
                    bf16=torch.cuda.is_bf16_supported())
    return info
