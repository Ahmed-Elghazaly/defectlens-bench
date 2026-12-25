"""Speed, memory and parameters of AdaptCLIP (benchmark/kaggle/speed/main.py), run from the eval-code bundle.

Not through gap_run.py: that one needs AnomalyVFM's code bundle, whose recorded manifests AdaptCLIP's input search would
also find."""

import importlib.util
import sys
import traceback
from pathlib import Path

INPUT = Path("/kaggle/input")
code = [p.parent for p in INPUT.rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
adaptclip = [p.parent for p in INPUT.rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
if len(code) != 1 or len(adaptclip) != 1:
    raise RuntimeError(f"expected one eval-code and one AdaptCLIP code bundle, found {code} and {adaptclip}")
sys.path.insert(0, str(adaptclip[0] / "repo" / "src"))
from adaptclip_repro import notebook  # noqa: E402

spec = importlib.util.spec_from_file_location("speed_main", code[0] / "benchmark_data" / "runners" / "speed_main.py")
runner = importlib.util.module_from_spec(spec)
sys.modules["speed_main"] = runner
spec.loader.exec_module(runner)
runner.METHOD = "adaptclip"
runner.status = notebook.Status(runner.WORK)
try:
    runner.main()
except Exception:
    runner.status.data["error"] = traceback.format_exc()
    runner.status.save()
    raise
