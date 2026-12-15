"""Shared helpers: configuration, seeding, hashing, I/O, environment capture."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]          # repository root
CONFIG_DIR = Path(os.environ.get("TPV_CONFIG_DIR", PKG_ROOT / "configs"))   # override only for tests


# ----------------------------------------------------------------------------- config
def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_study(config_dir: str | Path | None = None) -> dict:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    return load_yaml(d / "study.yaml")


def load_label_mapping(config_dir: str | Path | None = None) -> dict:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    return load_yaml(d / "label_mapping.yaml")


def load_analysis_plan(config_dir: str | Path | None = None) -> dict:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    return load_yaml(d / "analysis_plan.yaml")


# ----------------------------------------------------------------------------- seeding
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except ImportError:
        pass


def rng_for(*keys: Any) -> np.random.Generator:
    """Deterministic generator derived from arbitrary keys (e.g. image index),
    so that perturbations are identical across all models."""
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# ----------------------------------------------------------------------------- hashing
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def md5_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_tree_hash(root: str | Path | None = None, patterns: Iterable[str] = ("*.py", "*.yaml", "*.ipynb", "*.sh", "*.toml", "requirements.txt", "requirements-local.txt")) -> dict:
    """Hash every source and config file; returns {relative_path: sha256, '__tree__': combined}."""
    root = Path(root) if root else PKG_ROOT
    files = {}
    for pat in patterns:
        for p in sorted(root.rglob(pat)):
            # judge only the path inside the package (a parent folder such as ~/.local must not matter)
            if any(part.startswith(".") or part in {"__pycache__", "outputs", "tests_out"} for part in p.relative_to(root).parts):
                continue
            files[p.relative_to(root).as_posix()] = sha256_file(p)   # "/" on every OS (v1.3.1)
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    files["__tree__"] = combined
    return files


# ----------------------------------------------------------------------------- io
def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, sort_keys=True)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


# ----------------------------------------------------------------------------- environment
def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "numpy": np.__version__,
    }
    for mod in ("torch", "torchvision", "timm", "sklearn", "scipy", "pandas", "statsmodels"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        info["gpus"] = []
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        info["nvidia_smi"] = None
    return info


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


def arch_list(study: dict, n_architectures: int | None = None) -> list[dict]:
    archs = study["architectures"]
    if n_architectures is None or n_architectures >= len(archs):
        return archs
    # drop the most expensive (vgg16bn, swint, convnextt, resnext50) first, keeping family balance
    drop_order = ["vgg16bn", "swint", "convnextt", "resnext50", "effb2", "resnet34"]
    keep = [a for a in archs]
    for s in drop_order:
        if len(keep) <= n_architectures:
            break
        keep = [a for a in keep if a["short"] != s]
    return keep[:n_architectures]


def run_id(modality: str, arch_short: str, aug: str, seed: int) -> str:
    return f"{modality}__{arch_short}__{aug}__s{seed}"


def parse_run_id(rid: str) -> dict:
    mod, arch, aug, s = rid.split("__")
    return {"modality": mod, "arch": arch, "aug": aug, "seed": int(s[1:]), "config": f"{arch}__{aug}"}


def design_runs(study: dict, modality: str, design: dict | None = None) -> list[str]:
    design = design or {"n_architectures": len(study["architectures"]), "seeds": study["seeds"]}
    out = []
    for a in arch_list(study, design["n_architectures"]):
        for aug in study["augmentations"]:
            for s in design["seeds"]:
                out.append(run_id(modality, a["short"], aug, s))
    return out


def is_valid_done(run_dir) -> bool:
    """A run counts for the study only if it finished (DONE) under the full protocol:
    no pilot limits (epochs, subsets) and pretrained weights."""
    run_dir = Path(run_dir)
    if not (run_dir / "DONE").exists() or not (run_dir / "result.json").exists():
        return False
    if os.environ.get("TPV_TEST_MODE") == "1":      # synthetic tests only; recorded in the freeze manifest
        return True
    lim = read_json(run_dir / "result.json").get("limits", {})
    return all(lim.get(k) in (None, False, 0) for k in ("max_epochs", "train_limit", "xai_limit", "corr_limit", "ext_limit")) \
        and lim.get("pretrained", True) is True
