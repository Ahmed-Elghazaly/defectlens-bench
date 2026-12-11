"""Building blocks shared by the Kaggle notebooks (they run in Kaggle's own Python; heavy work runs in our venv).

Why one module: each notebook is then a short list of steps, and these parts are tested on the Mac. Every step
raises on failure; the notebook records the verdict in STATUS.json and ends normally so Kaggle keeps every log
(pattern of AdaptCLIP-Repro's notebook.py, K§6). Stdlib only: Kaggle's Python must be able to import it.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import bundle

UV_VERSION = "0.13.8"  # same uv as on the Mac (K§4.1)


class Status:
    """STATUS.json: ok flag, current phase, phase start times and whatever the steps record."""

    def __init__(self, work: Path):
        self.work, self.t0 = work, time.time()
        self.data = {"ok": False, "phase": "start", "steps": {}, "notes": []}
        self.lock = threading.RLock()  # GPU threads change `data` while the other may be saving it

    def save(self) -> None:
        with self.lock:
            self.data["elapsed_s"] = round(time.time() - self.t0)
            (self.work / "STATUS.json").write_text(json.dumps(self.data, indent=1))

    def record(self, key: str, value, sub: str | None = None) -> None:
        """Set data[key] (or data[key][sub]) and save, atomically with respect to other threads."""
        with self.lock:
            if sub is None:
                self.data[key] = value
            else:
                self.data.setdefault(key, {})[sub] = value
            self.save()

    def phase(self, name: str) -> None:
        self.data["phase"] = name
        self.data["steps"][name] = {"start_s": round(time.time() - self.t0)}
        self.save()
        print(f"\n===== [{time.time() - self.t0:7.0f} s] {name} =====", flush=True)


class DeadlineReached(RuntimeError):
    """A run was stopped because the session's time budget ran out (Kaggle discards a run over 12 h)."""


def run(cmd: list, log: Path, env: dict | None = None, cwd: Path | None = None, timeout: float | None = None) -> str:
    """Run with output in `log`; raise with the log's tail on failure (DeadlineReached after `timeout` seconds,
    the process then killed); return the output."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        try:
            code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                  check=False, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            raise DeadlineReached(f"stopped after {timeout:.0f} s: {' '.join(map(str, cmd))}") from None
    text = log.read_text()
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(map(str, cmd))}\n--- {log} (tail) ---\n" + text[-4000:])
    return text


def last_json(text: str) -> dict:
    """The JSON object a tool printed on its last line."""
    return json.loads(text.strip().splitlines()[-1])


def materialize_bundle(tmp: Path, search: Path = Path("/kaggle/input")) -> tuple[Path, dict]:
    """Verify the code bundle among the inputs and copy it to tmp/bundle with original names."""
    B = bundle.materialize(bundle.find_bundle(search), tmp / "bundle")
    return B, bundle.verify(B, materialized=True)


def venv(B: Path, tmp: Path, logs: Path) -> tuple[Path, dict]:
    """The locked Python 3.10 venv (hashed lock) and an env whose PYTHONPATH holds our package."""
    run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], logs / "uv_install.log")
    py = tmp / "venv" / "bin" / "python"
    run(["uv", "venv", "--python", "3.10", tmp / "venv"], logs / "venv.log")
    run(["uv", "pip", "sync", "--python", py, "--require-hashes", B / "repo" / "env" / "requirements.lock.txt"],
        logs / "pip_sync.log")
    return py, dict(os.environ, PYTHONPATH=str(B / "repo" / "src"))


def patched_tree(py: Path, env: dict, B: Path, tmp: Path, logs: Path) -> Path:
    """The pinned AnomalyVFM tree with all patches, and a check that the shipped RADIO tree is the pin."""
    tree = tmp / "AnomalyVFM"
    run([py, "-m", "anomalyvfm_repro.upstream", "prepare", "AnomalyVFM", "--src", B / "upstream" / "AnomalyVFM",
         "--dst", tree], logs / "prepare.log", env)
    run([py, "-c", "import sys; from pathlib import Path; from anomalyvfm_repro.upstream import TREES, verify_tree; "
         "verify_tree(Path(sys.argv[1]), TREES['RADIO'].manifest); print('RADIO tree OK')", B / "upstream" / "RADIO"],
        logs / "radio_tree.log", env)
    return tree


def extract_archive(archive: Path, dest: Path) -> None:
    """Unpack a zip or tar into dest (created); no member may leave dest (tar: the 'data' filter; zip: checked)."""
    import tarfile  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".tar":
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
        return
    with zipfile.ZipFile(archive) as z:
        bad = [m for m in z.namelist() if m.startswith("/") or ".." in Path(m).parts]
        if bad:
            raise RuntimeError(f"{archive}: members that leave the folder: {bad[:3]}")
        z.extractall(dest)


def find_output(kind: str, name: str, search: Path = Path("/kaggle/input"), exclude: tuple = ()) -> Path:
    """The folder holding the single `name` manifest whose "kind" is `kind` (another notebook's output).

    `exclude`: folders to ignore, e.g. the code bundle, whose repo/outputs/ holds committed copies of manifests."""
    hits = [p.parent for p in search.rglob(name) if not any(p.is_relative_to(e) for e in exclude)
            and json.loads(p.read_text()).get("kind") == kind]
    if len(hits) != 1:
        raise RuntimeError(f"expected one {name} of kind {kind!r} under {search}, found {hits}")
    return hits[0]


def parallel(queues: dict) -> dict[str, str]:
    """Run one callable per GPU in threads (one job per T4, K§4); return {gpu: error} for those that raised."""
    errors: dict[str, str] = {}

    def wrap(gpu: str, fn) -> None:
        try:
            fn(gpu)
        except Exception as e:  # noqa: BLE001  (returned to the caller, which records it)
            errors[gpu] = f"{type(e).__name__}: {e}"

    threads = [threading.Thread(target=wrap, args=(g, f)) for g, f in queues.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors
