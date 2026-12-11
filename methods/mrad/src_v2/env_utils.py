"""Portable environment utilities, Kaggle/Colab input & credential helpers, reproducibility logging, and atomic I/O.

Python 3.11-3.13 compatible syntax and stdlib APIs only.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

PINNED_COMMIT = "1fedf0e613343bdfa525889c800454c41b0394f7"
CLIP_MODEL_NAME = "ViT-L/14@336px"
CLIP_FILENAME = "ViT-L-14-336px.pt"
CLIP_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/{CLIP_FILENAME}"

# Known Phase 0 Run B artifacts for integrity cross-checking Kaggle latest-version outputs
KNOWN_RUN_B_VISA_SHAS: Dict[str, str] = {
    "mrad_ft_final.pth": "d4ec5c080f0488e43c4359d9787ef55f1be00a38579e774d6cfd86d0cfd1cb18",
    "mrad_clip_final.pth": "b9f9487d3acb187a5d16c89a87c25535aab0b526e6040d1c17476fd9b71c17db",
    "cache_model_visa.pt": "5f66f4c2924f63266dfa2b02f1c67b510445e482124ddc07016ee17150ef7dc0",
    "cache_patch_model_visa.pt": "6b27c0f5d29a6c8d316c0e83c48503b4574b67be383304d7f21f429a70b4b85d",
}

DEFAULT_KAGGLE_QUOTA_REMAINING_H = 29.0
DEFAULT_COLAB_UNITS_AVAILABLE = 391.16


def str2bool(v: Any) -> bool:
    """Strict argparse boolean parser."""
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


def check_kaggle_credentials() -> Dict[str, Any]:
    """Detect Kaggle API credentials without leaking secrets or crashing."""
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    has_token = bool(os.environ.get("KAGGLE_API_TOKEN"))
    home_json = os.path.expanduser("~/.kaggle/kaggle.json")
    colab_json = "/content/kaggle.json"
    cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR", "")
    cfg_json = os.path.join(cfg_dir, "kaggle.json") if cfg_dir else ""

    source = None
    if has_env:
        source = "env:KAGGLE_USERNAME+KAGGLE_KEY"
    elif has_token:
        source = "env:KAGGLE_API_TOKEN"
    elif cfg_json and os.path.isfile(cfg_json):
        source = f"file:{cfg_json}"
    elif os.path.isfile(home_json):
        source = f"file:{home_json}"
    elif os.path.isfile(colab_json):
        source = f"file:{colab_json}"

    available = source is not None
    instructions = (
        "Kaggle API credentials detected."
        if available
        else (
            "No Kaggle API credentials detected (checked env KAGGLE_USERNAME/KAGGLE_KEY, "
            "KAGGLE_API_TOKEN, ~/.kaggle/kaggle.json, /content/kaggle.json). "
            "On Colab, either (A) upload kaggle.json to ~/.kaggle/kaggle.json (chmod 600) "
            "or set os.environ['KAGGLE_USERNAME'] & os.environ['KAGGLE_KEY'] before calling kagglehub, "
            "OR (B) mount Google Drive and place datasets/checkpoints under /content/drive/MyDrive/MRAD_v2_inputs."
        )
    )
    return {"available": available, "source": source, "instructions": instructions}


def resolve_search_roots(
    *,
    runtime: Optional[str] = None,
    explicit_roots: Optional[Sequence[str]] = None,
    drive_roots: Optional[Sequence[str]] = None,
    include_kagglehub_cache: bool = True,
) -> List[str]:
    """Build ordered, deduplicated existing search roots across Kaggle, Colab Drive, kagglehub, and local."""
    rt = runtime or detect_runtime()
    candidates: List[str] = []
    if explicit_roots:
        candidates.extend(explicit_roots)
    if rt == "kaggle":
        candidates.extend(["/kaggle/input", "/kaggle/working", "/kaggle/tmp/mrad_raw_data"])
    elif rt == "colab":
        if drive_roots:
            candidates.extend(drive_roots)
        else:
            candidates.extend([
                "/content/drive/MyDrive",
                "/content/drive/Shareddrives",
                "/content/drive/Shared drives",
                "/content/mrad_inputs",
                "/content/mrad_work",
                "/content",
            ])
        # Always include kagglehub / Kaggle mount paths on Colab so kagglehub-downloaded datasets auto-discover
        candidates.extend(["/kaggle/input", "/root/.cache/kagglehub", "/content/mrad_inputs"])
    else:
        candidates.append(os.path.abspath(os.getcwd()))

    if include_kagglehub_cache:
        kh_cache = os.environ.get("KAGGLEHUB_CACHE") or os.path.expanduser("~/.cache/kagglehub")
        if kh_cache:
            candidates.append(kh_cache)

    out: List[str] = []
    seen = set()
    for p in candidates:
        if not p:
            continue
        ap = os.path.abspath(p)
        if ap not in seen and os.path.isdir(ap):
            seen.add(ap)
            out.append(ap)
    return out


def estimate_colab_compute_units(
    est_hours_low: float,
    est_hours_high: float,
    live_ui_burn_rate: Optional[float] = None,
    available_units: float = DEFAULT_COLAB_UNITS_AVAILABLE,
) -> Dict[str, Any]:
    """Parameterized Colab compute unit estimator (never invents burn rates)."""
    if live_ui_burn_rate is None:
        return {
            "formula": "estimated_units = estimated_hours * live_UI_burn_rate",
            "estimated_hours_range": [round(float(est_hours_low), 3), round(float(est_hours_high), 3)],
            "live_UI_burn_rate": None,
            "estimated_units_range": None,
            "available_units": float(available_units),
            "fits_budget": None,
            "note": (
                "Read the live burn rate (compute units/hour) for your selected accelerator "
                "(A100 High-RAM / L4 / T4) directly from the Colab UI Resources pane and pass "
                "live_ui_burn_rate to compute estimated_units."
            ),
        }
    rate = float(live_ui_burn_rate)
    if rate <= 0.0:
        raise ValueError(f"live_ui_burn_rate must be positive, got {rate}")
    u_low = round(float(est_hours_low) * rate, 2)
    u_high = round(float(est_hours_high) * rate, 2)
    return {
        "formula": "estimated_units = estimated_hours * live_UI_burn_rate",
        "estimated_hours_range": [round(float(est_hours_low), 3), round(float(est_hours_high), 3)],
        "live_UI_burn_rate": rate,
        "estimated_units_range": [u_low, u_high],
        "available_units": float(available_units),
        "fits_budget": bool(u_high <= float(available_units)),
    }


@dataclasses.dataclass
class WorkspacePaths:
    runtime: str
    root: str
    raw_data: str
    work_data: str
    cache: str
    checkpoints: str
    outputs: str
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
            self.outputs,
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
    """Resolve portable directory layout for Kaggle, Colab, or Local execution."""
    runtime = detect_runtime()
    if workspace_override:
        root = os.path.abspath(workspace_override)
    elif runtime == "kaggle":
        root = "/kaggle/working"
    elif runtime == "colab":
        root = "/content/mrad_v2_work"
    else:
        root = os.path.abspath(os.getcwd())

    if raw_data_override:
        raw_data = os.path.abspath(raw_data_override)
    elif runtime == "kaggle":
        raw_data = "/kaggle/tmp/mrad_v2_raw"
    else:
        raw_data = os.path.join(root, "raw_data_v2")

    tmp_dir = (
        "/kaggle/tmp/mrad_v2_tmp"
        if runtime == "kaggle" and not workspace_override
        else os.path.join(root, "tmp_v2")
    )

    return WorkspacePaths(
        runtime=runtime,
        root=root,
        raw_data=raw_data,
        work_data=os.path.join(root, "work_data_v2"),
        cache=os.path.join(root, "cache_v2"),
        checkpoints=os.path.join(root, "checkpoints_v2"),
        outputs=os.path.join(root, "outputs"),
        clip_dir=os.path.join(root, "clip_ckpt"),
        tmp=tmp_dir,
        logs=os.path.join(root, "logs_v2"),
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


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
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
    tmp_path = _mktemp_sibling(path, suffix=".txt.tmp")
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
    return atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")


def atomic_torch_save(obj: Any, path: str) -> str:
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
    """Safely load PyTorch checkpoints across torch 2.4-2.15."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def setup_seed(seed: int, deterministic_algorithms: bool = False) -> None:
    """Set Python, NumPy, PyTorch, and CUDA deterministic flags (with PyTorch version guard)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if deterministic_algorithms and hasattr(torch, "use_deterministic_algorithms"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def make_worker_init_fn(base_seed: int):
    def _worker_init(worker_id: int) -> None:
        w_seed = (int(base_seed) + int(worker_id) + 1) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    return _worker_init


def _pkg_version(name: str) -> Optional[str]:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def _nvidia_smi_driver() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


def _disk_free_gb(path: str) -> Optional[float]:
    try:
        target = path if os.path.exists(path) else os.path.dirname(os.path.abspath(path))
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024.0**3), 2)
    except Exception:
        return None


def collect_env_info(
    repo_dir: Optional[str] = None,
    *,
    seed: Optional[int] = None,
    precision: str = "fp32",
) -> Dict[str, Any]:
    """Collect mandatory Sec. 3.3 reproducibility and hardware/software environment metadata."""
    gpus: List[Dict[str, Any]] = []
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024.0**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            })

    cudnn_ver = None
    cudnn_det = None
    cudnn_bench = None
    if hasattr(torch.backends, "cudnn"):
        try:
            cudnn_ver = torch.backends.cudnn.version()
        except Exception:
            cudnn_ver = None
        cudnn_det = bool(torch.backends.cudnn.deterministic)
        cudnn_bench = bool(torch.backends.cudnn.benchmark)

    det_algos_fn = getattr(torch, "are_deterministic_algorithms_enabled", None)
    det_algos = bool(det_algos_fn()) if callable(det_algos_fn) else None

    git_commit = None
    git_dirty = None
    if repo_dir and os.path.isdir(os.path.join(repo_dir, ".git")):
        try:
            git_commit = subprocess.check_output(
                ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            st = subprocess.check_output(
                ["git", "-C", repo_dir, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            git_dirty = bool(st)
        except Exception:
            pass

    return {
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "runtime": detect_runtime(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": cudnn_ver,
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "use_deterministic_algorithms": det_algos,
        "precision": precision,
        "seed": seed,
        "nvidia_driver": _nvidia_smi_driver(),
        "gpus": gpus,
        "disk_free_gb_cwd": _disk_free_gb(os.getcwd()),
        "packages": {
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "sklearn": _pkg_version("sklearn"),
            "skimage": _pkg_version("skimage"),
            "adeval": _pkg_version("adeval"),
            "PIL": _pkg_version("PIL"),
            "pandas": _pkg_version("pandas"),
            "torchvision": _pkg_version("torchvision"),
            "nbformat": _pkg_version("nbformat"),
            "nbclient": _pkg_version("nbclient"),
            "kagglehub": _pkg_version("kagglehub"),
        },
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def save_env_info(
    path: str,
    repo_dir: Optional[str] = None,
    *,
    seed: Optional[int] = None,
    precision: str = "fp32",
) -> Dict[str, Any]:
    info = collect_env_info(repo_dir=repo_dir, seed=seed, precision=precision)
    atomic_json_dump(path, info)
    return info


def patch_ref_repo_copy(repo_dir: str, clip_dir: str) -> List[str]:
    """Patch materialized read-only ref_repo copy (NEVER ./ref_repo_1fedf0e/) for runtime compat."""
    log: List[str] = []
    clip_norm = clip_dir.replace(chr(92), "/")

    ml_p = os.path.join(repo_dir, "AnomalyCLIP_lib", "model_load.py")
    if os.path.isfile(ml_p):
        with open(ml_p, "r", encoding="utf-8") as f:
            ml_s = f.read()
        ml_n = ml_s.replace("/root/data/xcr3/projects/AnomalyCLIP-main/checkpoint", clip_norm).replace(
            "from pkg_resources import packaging", "import packaging.version"
        )
        if ml_n != ml_s:
            atomic_write_text(ml_p, ml_n)
            log.append("patched:model_load.py")

    pl_p = os.path.join(repo_dir, "models", "prompt_learner.py")
    if os.path.isfile(pl_p):
        with open(pl_p, "r", encoding="utf-8") as f:
            pl_s = f.read()
        pl_n = pl_s.replace("from pkg_resources import packaging", "import packaging.version")
        if pl_n != pl_s:
            atomic_write_text(pl_p, pl_n)
            log.append("patched:prompt_learner.py")

    mr_p = os.path.join(repo_dir, "mrad.py")
    if os.path.isfile(mr_p):
        with open(mr_p, "r", encoding="utf-8") as f:
            mr_s = f.read()
        mr_n = mr_s.replace(
            "torch.load(cache_dir)",
            "torch.load(cache_dir, map_location=device, weights_only=False)",
        )
        if mr_n != mr_s:
            atomic_write_text(mr_p, mr_n)
            log.append("patched:mrad.py")

    ds_p = os.path.join(repo_dir, "utils", "dataset.py")
    if os.path.isfile(ds_p):
        with open(ds_p, "r", encoding="utf-8") as f:
            ds_s = f.read()
        ds_n = ds_s.replace(
            "Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')",
            "Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))",
        )
        ds_n = ds_n.replace(", mode='L')", ")")
        old_line = "        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)"
        new_block = (
            "        try:\n"
            "            self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)\n"
            "            if not all(c in self.class_name_map_class_id for c in self.cls_names):\n"
            "                raise KeyError('unlisted')\n"
            "        except Exception:\n"
            "            self.obj_list = list(self.cls_names)\n"
            "            self.class_name_map_class_id = {c: i for i, c in enumerate(self.obj_list)}"
        )
        if old_line in ds_n:
            ds_n = ds_n.replace(old_line, new_block)
        if ds_n != ds_s:
            atomic_write_text(ds_p, ds_n)
            log.append("patched:utils/dataset.py")

    ac_p = os.path.join(repo_dir, "AnomalyCLIP_lib", "AnomalyCLIP.py")
    if os.path.isfile(ac_p):
        with open(ac_p, "r", encoding="utf-8") as f:
            ac_s = f.read()
        ac_n = ac_s.replace(
            "from thop import profile",
            "try:\n    from thop import profile\nexcept ImportError:\n    profile = None",
        )
        if ac_n != ac_s:
            atomic_write_text(ac_p, ac_n)
            log.append("patched:AnomalyCLIP_lib/AnomalyCLIP.py")

    st_p = os.path.join(repo_dir, "AnomalyCLIP_lib", "simple_tokenizer.py")
    if os.path.isfile(st_p):
        with open(st_p, "r", encoding="utf-8") as f:
            st_s = f.read()
        st_n = st_s.replace(
            "import ftfy\nimport regex as re",
            (
                "import html as _html_mod\n"
                "import unicodedata as _unicodedata\n"
                "try:\n"
                "    import ftfy\n"
                "except ImportError:\n"
                "    class _FallbackFtfy:\n"
                "        @staticmethod\n"
                "        def fix_text(t):\n"
                "            return _unicodedata.normalize('NFC', _html_mod.unescape(str(t)))\n"
                "    ftfy = _FallbackFtfy()\n"
                "try:\n"
                "    import regex as re\n"
                "    _USING_REGEX_PKG = True\n"
                "except ImportError:\n"
                "    import re\n"
                "    _USING_REGEX_PKG = False"
            ),
        )
        st_n = st_n.replace(
            "self.pat = re.compile(r\"\"\"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+\"\"\", re.IGNORECASE)",
            (
                "_pat_str = (\n"
                "            r\"\"\"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+\"\"\"\n"
                "            if _USING_REGEX_PKG\n"
                "            else r\"\"\"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\\W\\d_]+|\\d|[^\\s\\w]+\"\"\"\n"
                "        )\n"
                "        self.pat = re.compile(_pat_str, re.IGNORECASE)"
            ),
        )
        if st_n != st_s:
            atomic_write_text(st_p, st_n)
            log.append("patched:AnomalyCLIP_lib/simple_tokenizer.py")
    return log
