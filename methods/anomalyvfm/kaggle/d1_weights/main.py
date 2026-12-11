"""AnomalyVFM-Repro D1 weights notebook (Kaggle, CPU only, internet on). Registry entry: D1-weights.

What it does, in order (each step's result goes to STATUS.json; a failed step stops the notebook with its reason):
 1. find, verify and materialize the private code bundle (every file's SHA-256);
 2. build the locked Python 3.10 venv (hashed lock), prepare the patched AnomalyVFM tree, verify the RADIO tree,
    and record the environment: torch wheel build tag, CUDA build, compiled GPU architectures, cv2 (needs libGL);
 3. download the released checkpoints (4 HF safetensors, 4 Google Drive .pkl) and the RADIO base weights into
    /kaggle/working/weights (this notebook's output, ~13.2 GB), each checked for size and published SHA-256
    (Drive publishes none: computed and recorded);
 4. compare each backbone's HF and Drive files tensor by tensor (CPU);
 5. run test.py's own loading code for RADIO with the Drive .pkl and with the HF safetensors (strict loads);
 6. write WEIGHTS_MANIFEST.json (sources, sizes, hashes, environment, check results).
Findings of steps 4-5 (e.g. "HF differs from Drive") are results, not failures: they are recorded and the
notebook still finishes. It exits normally after recording a failure so Kaggle keeps every log.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "weights"
LOGS = WORK / "logs"
CHECKS = WORK / "checks"
TMP = Path("/tmp/vfm")  # no train/test/good/bad in any path (K§2.1)
UV_VERSION = "0.13.8"  # same uv as on the Mac (K§4.1)
BACKBONES = ("radio", "dinov2", "clip", "siglip2")
status = {"ok": False, "phase": "start", "steps": {}, "notes": []}


def save() -> None:
    status["elapsed_s"] = round(time.time() - T0)
    (WORK / "STATUS.json").write_text(json.dumps(status, indent=1))


def phase(name: str) -> None:
    status["phase"] = name
    status["steps"][name] = {"start_s": round(time.time() - T0)}
    save()
    print(f"\n===== [{time.time() - T0:7.0f} s] {name} =====", flush=True)


def run(cmd: list[str], log: Path, env: dict | None = None, cwd: Path | None = None) -> str:
    """Run with output in `log`; raise with the log's tail on failure; return the output."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                              check=False).returncode
    text = log.read_text()
    if code != 0:
        raise RuntimeError(f"exit {code}: {' '.join(map(str, cmd))}\n--- {log} (tail) ---\n" + text[-4000:])
    return text


def last_json(text: str) -> dict:
    return json.loads(text.strip().splitlines()[-1])


ENV_PROBE = """
import json, sys, importlib.metadata as m, torch, cv2
wheel = [l for l in m.distribution('torch').read_text('WHEEL').splitlines() if l.startswith(('Build', 'Tag'))]
try:
    arch = torch._C._cuda_getArchFlags()  # compiled GPU architectures; readable without a GPU
except Exception as e:  # noqa: BLE001
    arch = f'unavailable: {e}'
sys.path.insert(0, sys.argv[1])
import train, test, hf_model  # the whole official import chain, from the patched tree
print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_wheel': wheel,
                  'cuda_build': torch.version.cuda, 'arch_flags': arch, 'cv2': cv2.__version__}))
"""

try:
    # 1. code bundle ---------------------------------------------------------------------------------------
    phase("bundle")
    manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
    src = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
    sys.path.insert(0, str(src / "repo" / "src"))
    from anomalyvfm_repro import assets, bundle  # noqa: E402  (importable only after the bundle was found)

    TMP.mkdir(parents=True, exist_ok=False)
    B = bundle.materialize(bundle.find_bundle(Path("/kaggle/input")), TMP / "bundle")
    code = bundle.verify(B, materialized=True)
    status["repo_commit"], status["upstream"] = code["repo_commit"], code["upstream"]
    need = sum(a.nbytes for a in assets.ASSETS) + 2**30
    free = shutil.disk_usage(WORK).free
    if free < need:
        raise RuntimeError(f"/kaggle/working has {free} bytes free, need {need}")

    # 2. environment ---------------------------------------------------------------------------------------
    phase("venv")
    run([sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], LOGS / "uv_install.log")
    venv = TMP / "venv"
    py = venv / "bin" / "python"
    run(["uv", "venv", "--python", "3.10", venv], LOGS / "venv.log")
    run(["uv", "pip", "sync", "--python", py, "--require-hashes", B / "repo" / "env" / "requirements.lock.txt"],
        LOGS / "pip_sync.log")
    env = dict(os.environ, PYTHONPATH=str(B / "repo" / "src"))
    tree = TMP / "AnomalyVFM"
    run([py, "-m", "anomalyvfm_repro.upstream", "prepare", "AnomalyVFM", "--src", B / "upstream" / "AnomalyVFM",
         "--dst", tree], LOGS / "prepare.log", env)
    run([py, "-c", "import sys; from pathlib import Path; from anomalyvfm_repro.upstream import TREES, verify_tree; "
         "verify_tree(Path(sys.argv[1]), TREES['RADIO'].manifest); print('RADIO tree OK')", B / "upstream" / "RADIO"],
        LOGS / "radio_tree.log", env)
    status["environment"] = last_json(run([py, "-W", "ignore", "-c", ENV_PROBE, tree], LOGS / "env_probe.log", env,
                                          cwd=tree))
    save()

    # 3. downloads (Kaggle's Python, stdlib only) ----------------------------------------------------------
    phase("downloads")
    records = {}
    for a in assets.ASSETS:
        print(f"  {a.key}: {a.nbytes / 1e9:.2f} GB", flush=True)
        records[a.key] = assets.download(a, OUT)
        print(f"  ok {a.key} sha256 {records[a.key]['sha256']} ({records[a.key].get('seconds', 0)} s)", flush=True)
        status["downloads"] = records
        save()

    # 4. HF vs Drive, tensor by tensor ----------------------------------------------------------------------
    phase("compare")
    status["compare"] = {}
    for bb in BACKBONES:
        r = run([py, "-m", "anomalyvfm_repro.weights_check", "compare", OUT / assets.BY_KEY[f"drive_{bb}"].dest,
                 OUT / assets.BY_KEY[f"hf_{bb}"].dest, CHECKS / f"compare_{bb}.json"], LOGS / f"compare_{bb}.log", env)
        status["compare"][bb] = last_json(r)
        save()

    # 5. test.py's own loading code, RADIO, both formats -----------------------------------------------------
    phase("load")
    lenv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(OUT / "torch_home"))
    status["load"] = {}
    for kind in ("drive", "hf"):
        r = run([py, "-W", "ignore", "-m", "anomalyvfm_repro.weights_check", "load", tree,
                 OUT / assets.BY_KEY[f"{kind}_radio"].dest, CHECKS / f"load_radio_{kind}.json", "--",
                 "--model", "radio"], LOGS / f"load_radio_{kind}.log", lenv, cwd=tree)
        status["load"][f"radio_{kind}"] = last_json(r)
        save()
    if not all(v["loaded"] for v in status["load"].values()):
        status["notes"].append("a RADIO checkpoint did not load into test.py's model: see checks/load_radio_*.json")

    # 6. manifest ------------------------------------------------------------------------------------------
    phase("manifest")
    manifest = {"kind": "anomalyvfm-repro-weights", "repo_commit": code["repo_commit"], "upstream": code["upstream"],
                "files": records, "environment": status["environment"], "compare": status["compare"],
                "load": status["load"], "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "seconds": round(time.time() - T0)}
    (OUT / "WEIGHTS_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.rmtree(TMP)  # nothing in /tmp is output; free it
    status["ok"] = True
    phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status["error"] = f"{type(e).__name__}: {e}"
    status["traceback"] = traceback.format_exc()
    print(status["traceback"], flush=True)
finally:
    save()
    print(json.dumps({k: status.get(k) for k in ("ok", "phase", "error", "elapsed_s")}), flush=True)
