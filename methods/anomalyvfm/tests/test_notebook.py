"""Shared Kaggle notebook helpers (D2+)."""

import json
import sys

import pytest

from anomalyvfm_repro import notebook


def test_status_records_phases(tmp_path):
    s = notebook.Status(tmp_path)
    s.phase("a")
    s.data["x"] = 1
    s.phase("b")
    d = json.loads((tmp_path / "STATUS.json").read_text())
    assert d["phase"] == "b" and set(d["steps"]) == {"a", "b"} and d["x"] == 1 and d["ok"] is False


def test_run_returns_output_and_raises_with_the_tail(tmp_path):
    out = notebook.run([sys.executable, "-c", "print('hello'); print('{\"k\": 2}')"], tmp_path / "l" / "ok.log")
    assert notebook.last_json(out) == {"k": 2}
    with pytest.raises(RuntimeError, match=r"exit 3[\s\S]*boom"):
        notebook.run([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], tmp_path / "bad.log")


def test_find_output_by_kind(tmp_path):
    for sub, kind in (("a", "x"), ("b", "y"), ("c/d", "y-other")):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "M.json").write_text(json.dumps({"kind": kind}))
    assert notebook.find_output("y", "M.json", tmp_path) == tmp_path / "b"
    with pytest.raises(RuntimeError, match="expected one"):
        notebook.find_output("z", "M.json", tmp_path)


def test_find_output_ignores_the_copy_inside_the_bundle(tmp_path):
    for sub in ("code/repo/outputs/D1/weights", "weights_nb/weights"):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "M.json").write_text(json.dumps({"kind": "w"}))
    with pytest.raises(RuntimeError):
        notebook.find_output("w", "M.json", tmp_path)
    assert notebook.find_output("w", "M.json", tmp_path, exclude=(tmp_path / "code",)) == tmp_path / "weights_nb/weights"


def test_parallel_collects_errors_per_gpu():
    seen = []

    def ok(gpu):
        seen.append(gpu)

    def bad(gpu):
        raise ValueError(f"boom on {gpu}")

    assert notebook.parallel({"0": ok, "1": bad}) == {"1": "ValueError: boom on 1"}
    assert seen == ["0"]


def test_record_is_thread_safe(tmp_path):
    s = notebook.Status(tmp_path)
    notebook.parallel({str(g): (lambda gpu: [s.record("runs", i, sub=f"{gpu}-{i}") for i in range(200)])
                       for g in range(2)})
    d = json.loads((tmp_path / "STATUS.json").read_text())
    assert len(d["runs"]) == 400


def test_run_stops_a_process_at_its_timeout(tmp_path):
    import sys
    import time

    t0 = time.time()
    with pytest.raises(notebook.DeadlineReached, match="stopped after 1 s"):
        notebook.run([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "slow.log", timeout=1)
    assert time.time() - t0 < 30
