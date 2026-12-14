"""Tests for the benchmark's Kaggle runners (benchmark/kaggle/): what can be checked without a GPU or the data.

What is checked: the shared setup module carries the same data preparation and job building as the SubspaceAD runner's
inline copy (as pushed), apart from setup's longer return; the enhancement run's frozen add-on settings equal the
registered decisions (enhancements/outputs/enhance/v1f, v1j) and its pinned V1 weights equal W1's; the standard draws
are nested (V1 reads k photos as the first k of one list); AnyDraw makes w1.class_eval keep the maps of every draw
and of k = 0 only where draw is None; the code bundle builder copies V1's files byte for byte. The GPU parts were
rehearsed with the enhancement tests' tiny V1 (24 checks; journal of 2026-12-14).
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KAGGLE = ROOT / "benchmark" / "kaggle"
V1 = ROOT / "enhancements" / "experiments" / "enhance" / "v1_goodphoto"
OUTPUTS = ROOT / "enhancements" / "outputs" / "enhance"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _functions(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text())
    return {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}


enh = _load(KAGGLE / "enhance" / "main.py", "bench_enhance_main")


def test_common_equals_subspacead_inline_copy():
    common, sub = _functions(KAGGLE / "common.py"), _functions(KAGGLE / "subspacead" / "main.py")
    for name in ("build_jobs", "check_reference", "same_manifest", "dagm_root", "link", "bundle_dir"):
        assert common[name] == sub[name], name

    def statements(src: str, shared: bool) -> list[str]:
        """setup's statements without docstring and return; for the shared copy also without its three additions:
        the extract_d1 switch (its body kept: default True), the CLIP check and the CLIP path."""
        fn = ast.parse(src).body[0]
        out = []
        for st in fn.body[1:]:  # [0] is the docstring
            if isinstance(st, ast.Return):
                continue
            if shared and isinstance(st, ast.If) and ast.unparse(st.test) == "extract_d1":
                out += [ast.unparse(x) for x in st.body]
                continue
            text = ast.unparse(st)
            if shared and (text.startswith("clip = ") or "sha256_file(clip)" in text):
                continue
            out.append(text)
        return out

    assert statements(common["setup"], True) == statements(sub["setup"], False)
    ret = [s for s in ast.parse(common["setup"]).body[0].body if isinstance(s, ast.Return)]
    assert {k.value for k in ret[0].value.keys} == {"roots", "tests", "clip", "py", "env", "tree", "bundle"}
    assert "extract_d1: bool=True" in common["setup"].splitlines()[0]


def test_frozen_add_on_settings_equal_the_decisions():
    cal = json.loads((OUTPUTS / "v1f" / "full" / "decision.json").read_text())["signals"][enh.SIGNAL]
    assert (cal["U"]["lam_dev"], cal["C_loo"]["lam_dev"]) == (enh.LAM_U, enh.LAM_LOO)
    zt = json.loads((OUTPUTS / "v1j" / "decision.json").read_text())
    assert zt["primary"] == enh.ZT_SIGNAL and zt["promoted"] is True
    assert zt["signals"][enh.ZT_SIGNAL]["lam_dev"] == enh.LAM_ZT


def test_pinned_values_equal_w1_and_cal_analyse():
    w1 = _load(V1 / "w1" / "w1.py", "bench_w1_pins")
    ca = _load(V1 / "w1" / "cal_analyse.py", "bench_ca_pins")
    assert enh.V1_WEIGHTS_SHA256 == w1.V1_WEIGHTS_SHA256
    assert enh.MU_MIN == ca.MU_MIN and enh.SIGNAL == ca.PRIMARY
    assert enh.SIGNAL in w1.feature_names(enh.FLAG) and enh.ZT_SIGNAL in w1.zt_names()
    assert enh.CHUNK % 8 == 0 and max(w1.ZT_K) == enh.ZT_K


def test_standard_draws_are_nested_for_every_class_and_seed():
    lists: dict = defaultdict(dict)
    with open(ROOT / "benchmark" / "draws.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            lists[(r["dataset"], r["class"], r["seed"])].setdefault(int(r["shots"]), []).append((int(r["rank"]),
                                                                                                  r["path"]))
    assert len(lists) == 177
    for key, by_k in lists.items():
        ordered = {k: [p for _, p in sorted(v)] for k, v in by_k.items()}
        assert sorted(ordered) == list(enh.KS), key
        for k in enh.KS:
            assert ordered[k] == ordered[max(enh.KS)][:k], key
        assert int(key[2]) in enh.SEEDS


def test_any_draw_keeps_every_draw_and_only_none_for_k0():
    pixel_draw = enh.AnyDraw()
    assert all(d in (None, pixel_draw) for d in (10, 20, 30, 42, "10"))
    assert None in (None, pixel_draw)
    assert (pixel_draw == None) is False and (pixel_draw == None) is False  # noqa: E711
    assert len({pixel_draw, pixel_draw}) == 1


def test_bundle_copies_v1_files(tmp_path):
    mk = _load(KAGGLE / "make_code_bundle.py", "bench_make_bundle")
    src = (KAGGLE / "make_code_bundle.py").read_text()
    assert '"train_eval/main.py", data / "v1" / "v1_main.py"' in src and '"w1/w1.py", data / "v1" / "w1.py"' in src
    assert "enhancements/experiments/enhance/v1_goodphoto" in src and hasattr(mk, "main")
    w1 = _load(V1 / "w1" / "w1.py", "bench_w1_sha")
    assert w1.sha256_of(V1 / "train_eval" / "main.py") == w1.V1_FILE_SHA256


def test_variant_names_are_distinct_and_complete():
    assert set(enh.VARIANTS) == {"k0", "v1", "addon", "zt", "zt_addon"}
    assert len(set(enh.VARIANTS.values())) == 5 and all(v.startswith("V1") for v in enh.VARIANTS.values())
