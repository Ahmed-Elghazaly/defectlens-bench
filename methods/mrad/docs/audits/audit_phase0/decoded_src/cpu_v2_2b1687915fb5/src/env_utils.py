"""Portable workspace management, atomic file I/O, determinism, and environment logging."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import torch

PINNED_COMMIT = "1fedf0e613343bdfa525889c800454c41b0394f7"
CLIP_MODEL_NAME = "ViT-L/14@336px"
CLIP_FILENAME = "ViT-L-14-336px.pt"
CLIP_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/{CLIP_FILENAME}"


def str2bool(v: Any) -> bool:
    """Strict argparse boolean parser (fixes Python bool('False') == True bug)."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {v!r}")


def detect_runtime() -> str:
    """Auto-detect execution runtime: 'kaggle', 'colab', or 'local'."""
    if os.path.isdir("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content"):
        return "colab"
    return "local"


@dataclasses.dataclass
class WorkspacePaths:
    runtime: str
    root: str
    repo: str
    raw_data: str
    work_data: str
    cache: str
    checkpoints: str
    results: str
    clip_dir: str
    tmp: str
    logs: str

    def ensure_dirs(self) -> "WorkspacePaths":
        for d in (
            self.root,
            self.raw_data,
            self.work_data,
            self.cache,
            self.checkpoints,
            self.results,
            self.clip_dir,
            self.tmp,
            self.logs,
        ):
            os.makedirs(d, exist_ok=True)
        return self

    def to_dict(self) -> Dict[str, str]:
        return dataclasses.asdict(self)


def resolve_workspace(
    workspace_override: Optional[str] = None,
    raw_data_override: Optional[str] = None,
) -> WorkspacePaths:
    """Resolve portable directory layout for Kaggle, Colab, or Local execution.

    On Kaggle, raw extracted datasets default to /kaggle/tmp/mrad_raw_data so they
    do not exhaust the 20 GB persistent /kaggle/working output quota.
    """
    runtime = detect_runtime()
    if workspace_override:
        root = os.path.abspath(workspace_override)
    elif runtime == "kaggle":
        root = "/kaggle/working"
    elif runtime == "colab":
        root = "/content/mrad_work"
    else:
        root = os.path.abspath(os.getcwd())

    if raw_data_override:
        raw_data = os.path.abspath(raw_data_override)
    elif runtime == "kaggle":
        raw_data = "/kaggle/tmp/mrad_raw_data"
    else:
        raw_data = os.path.join(root, "raw_data")

    tmp_dir = "/kaggle/tmp/mrad_tmp" if runtime == "kaggle" and not workspace_override else os.path.join(root, "tmp")

    return WorkspacePaths(
        runtime=runtime,
        root=root,
        repo=os.path.join(root, "MRAD"),
        raw_data=raw_data,
        work_data=os.path.join(root, "data"),
        cache=os.path.join(root, "cache"),
        checkpoints=os.path.join(root, "checkpoints"),
        results=os.path.join(root, "results"),
        clip_dir=os.path.join(root, "clip_ckpt"),
        tmp=tmp_dir,
        logs=os.path.join(root, "logs"),
    )


def format_lr_tag(lr: float) -> str:
    """Format learning rate compactly for EXP_TAG (e.g. 0.0005 -> '5e-4')."""
    s = f"{lr:.0e}" if abs(lr - float(f"{lr:.0e}")) < 1e-12 else f"{lr:g}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


def build_exp_tag(
    paper_exact: bool,
    lr: float,
    cls_loss: str,
    seed: int,
    suffix: str = "",
) -> str:
    """Construct collision-free experiment namespace tag."""
    mode = "paper_exact" if paper_exact else "repo_exact"
    tag = f"{mode}_lr{format_lr_tag(lr)}_{cls_loss}_seed{seed}"
    if suffix:
        clean = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in suffix)
        tag = f"{tag}_{clean}"
    return tag


def exp_ckpt_dir(ckpt_root: str, exp_tag: str, variant: str, aux_dataset: str) -> str:
    """Structured checkpoint dir: CKPT/<EXP_TAG>/<MODEL>_<AUX>/."""
    return os.path.join(ckpt_root, exp_tag, f"{variant}_{aux_dataset}")


def exp_res_dir(res_root: str, exp_tag: str, target_dataset: str, model_tag: str, k: float) -> str:
    """Structured result dir: RES/<EXP_TAG>/<TARGET>_<MODEL>_k<TEST_K>/."""
    k_str = f"{k:g}".replace(".", "p")
    return os.path.join(res_root, exp_tag, f"{target_dataset}_{model_tag}_k{k_str}")


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mktemp_sibling(path: str, suffix: str = ".tmp") -> str:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=suffix, dir=parent)
    os.close(fd)
    return tmp_path


def atomic_write_text(path: str, content: str, encoding: str = "utf-8") -> str:
    tmp_path = _mktemp_sibling(path)
    try:
        with open(tmp_path, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return path


def atomic_json_dump(path: str, obj: Any, indent: int = 2) -> str:
    return atomic_write_text(path, json.dumps(obj, indent=indent, sort_keys=False) + "\n")


def atomic_torch_save(obj: Any, path: str) -> str:
    """Atomically write a PyTorch artifact via sibling temp file + os.replace()."""
    tmp_path = _mktemp_sibling(path, suffix=".pth.tmp")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return path


def torch_load_compat(path: str, map_location: Any = "cpu") -> Any:
    """Load PyTorch file compatibly across PyTorch 2.0-2.15+ (weights_only=False)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_worker_init_fn(base_seed: int):
    """Deterministic DataLoader worker seeding function."""
    def _seed_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _seed_worker


def make_dataloader_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_rng_state() -> Dict[str, Any]:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: Dict[str, Any]) -> None:
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            if len(state["torch_cuda"]) > 0:
                torch.cuda.set_rng_state(state["torch_cuda"][0])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _pkg_version(name: str) -> Optional[str]:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def _git_info(repo_dir: Optional[str]) -> Dict[str, Any]:
    if not repo_dir or not os.path.isdir(os.path.join(repo_dir, ".git")):
        return {"git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"git_commit": commit, "git_dirty": bool(status), "git_dirty_files": status.splitlines() if status else []}
    except Exception as e:
        return {"git_commit": None, "git_dirty": None, "git_error": repr(e)}


def _nvidia_smi_driver() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_env_info(repo_dir: Optional[str] = None) -> Dict[str, Any]:
    """Collect full hardware, OS, CUDA, git, and package version metadata."""
    cuda_avail = torch.cuda.is_available()
    gpus = []
    if cuda_avail:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 3),
                "capability": f"{props.major}.{props.minor}",
            })
    packages = {
        pkg: _pkg_version(pkg)
        for pkg in (
            "torch",
            "torchvision",
            "numpy",
            "scipy",
            "sklearn",
            "skimage",
            "PIL",
            "timm",
            "pandas",
            "matplotlib",
            "tabulate",
            "tqdm",
            "ftfy",
            "regex",
            "thop",
            "cv2",
            "packaging",
        )
    }
    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "runtime": detect_runtime(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_avail else None,
        "nvidia_smi": _nvidia_smi_driver(),
        "gpus": gpus,
        "packages": packages,
        "git": _git_info(repo_dir),
        "pinned_commit_expected": PINNED_COMMIT,
    }


def save_env_info(path: str, repo_dir: Optional[str] = None) -> Dict[str, Any]:
    info = collect_env_info(repo_dir=repo_dir)
    atomic_json_dump(path, info)
    return info
