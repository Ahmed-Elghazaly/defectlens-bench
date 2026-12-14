"""Run one benchmark GPU runner on some datasets only (the gap-filling runs: Liver CT).

What: run(name, only) loads the runner's code from the eval-code bundle (benchmark_data/runners/<name>_main.py, a
copy of benchmark/kaggle/<name>/main.py made by make_code_bundle.py, checked by the bundle's manifest), sets its ONLY
to the requested canonical datasets and runs its main() with the same status file and error capture as the runner's
own entry point. The runner's GPU workers re-run the same file (sys.executable <file> --worker ...), so they use the
identical code; they read their jobs from the files main() writes, already limited to ONLY.
Why: one runner per method, no second copy of any runner's code; a gap run differs only in ONLY and its inputs.
Usage (a gap kernel's main.py): find the bundle, put benchmark_data on sys.path, gap_run.run("mrad", {"liver_ct"}).
"""

import importlib.util
import sys
import traceback
from pathlib import Path


def configure(runner, name: str, only: set[str], settings: dict | None) -> None:
    """Set the runner's ONLY and the other constants in settings; a name the runner lacks is an error (a typo would
    otherwise be ignored silently)."""
    runner.ONLY = set(only)
    for key, value in (settings or {}).items():
        if not hasattr(runner, key):
            raise AttributeError(f"{name} runner has no constant {key}")
        setattr(runner, key, value)


def run(name: str, only: set[str], data: Path, settings: dict | None = None) -> None:
    """settings: other runner constants to change (each must exist in the runner, e.g. SubspaceAD's BATCH)."""
    path = data / "runners" / f"{name}_main.py"
    spec = importlib.util.spec_from_file_location(f"runner_{name}", path)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)  # module level only: constants and functions (main runs below)
    vfm = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
           if "anomalyvfm-repro-code-bundle" in p.read_text()]  # as each runner's entry point finds it
    if len(vfm) != 1:
        raise RuntimeError(f"expected one AnomalyVFM code bundle, found {vfm}")
    sys.path.insert(0, str(vfm[0] / "repo" / "src"))
    from anomalyvfm_repro import notebook as _nb

    runner.status = _nb.Status(runner.WORK)
    configure(runner, name, only, settings)
    runner.status.data["gap_run"] = {"runner": name, "only": sorted(only), "file": str(path),
                                     "settings": settings or {}}
    try:
        runner.main()
    except Exception:
        runner.status.data["error"] = traceback.format_exc()
        runner.status.save()
        raise
