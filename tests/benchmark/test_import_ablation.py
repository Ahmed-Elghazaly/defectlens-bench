"""import_ablation.py: the checks that stop a wrong run before its rows reach a table."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("import_ablation", ROOT / "benchmark/import_ablation.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


def rows(n: int, auroc: float = 90.0) -> list[dict]:
    return [{"dataset": ds, "class": str(c), "shots": "0" if i == 0 else "1", "variant": "x",
             **{m: str(auroc) for m in imp.METRICS}}
            for ds, count in imp.CORE.items() for c in range(count) for i in range(n)]


def test_row_counts_per_arm():
    arms = ("vfm", "vfm-code", "ref-rot1", "ref-nomad", "ref-s13")
    assert [imp.expected_rows(a) for a in arms] == [10, 10, 19, 19, 21]
    good = rows(19)
    imp.check_rows("ref-rot1", good, len(good))
    with pytest.raises(SystemExit):
        imp.check_rows("ref-rot1", good[:-1], len(good) - 1)
    with pytest.raises(SystemExit):  # the run's own count disagrees
        imp.check_rows("ref-rot1", good, len(good) + 1)
    with pytest.raises(SystemExit):  # right total, one class twice and one missing
        imp.check_rows("ref-rot1", [{**r, "class": "0"} if r["dataset"] == "btad" else r for r in good], len(good))


def test_k0_stop_rule():
    imp.check_k0("vfm", rows(1, 90.05), rows(1), None, 0.1)
    with pytest.raises(SystemExit, match="stop rule"):
        imp.check_k0("vfm", rows(1, 90.2), rows(1), None, 0.1)
    with pytest.raises(SystemExit, match="differs"):
        imp.check_k0("ref-rot1", rows(1, 90.05), rows(1), 1e-3, 1e-3)
    with pytest.raises(SystemExit, match="without a known"):
        imp.check_k0("vfm", rows(1), rows(1)[:-1], None, 0.1)


def log(path: Path, losses: list[float]) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerows([["step", "loss"], *enumerate(losses)])
    return path


def test_training_checks(tmp_path):
    ok = [imp.FIRST_LOSS, *[0.1] * 199]
    assert imp.check_training("ref-nomad", log(tmp_path / "a.csv", ok)) == imp.FIRST_LOSS
    imp.check_training("ref-s13", log(tmp_path / "b.csv", [2.0, *[0.1] * 199]))  # another seed: another first loss
    for bad in ([2.0, *[0.1] * 199], ok[:-1], [*ok[:-1], float("nan")]):
        with pytest.raises(SystemExit):
            imp.check_training("ref-nomad", log(tmp_path / "c.csv", bad))


def test_slim_drops_only_the_maps(tmp_path):
    src = tmp_path / "arm"
    (src / "raw").mkdir(parents=True)
    (src / "per_class.csv").write_text("x\n")
    parts = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.savez(src / "raw" / "btad__01.npz", parts=parts, maps=np.zeros((2, 3, 4)), zt_maps=np.zeros(2), ids=["a", "b"])
    imp.slim(src, tmp_path / "out")
    with np.load(tmp_path / "out/raw/btad__01.npz") as z:
        assert set(z.files) == {"parts", "ids"} and np.array_equal(z["parts"], parts)
    assert (tmp_path / "out/per_class.csv").is_file()
