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

import pytest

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


def test_subspacead_uses_the_shared_setup():
    """SubspaceAD runs v1-v3 carried an inline copy of common.setup (statements proven identical by the test this one
    replaces, in git history); now it imports the shared module, and its two kept helpers equal common's."""
    common, sub = _functions(KAGGLE / "common.py"), _functions(KAGGLE / "subspacead" / "main.py")
    for name in ("setup", "build_jobs", "check_reference", "same_manifest", "dagm_root", "link"):
        assert name not in sub, name
    for name in ("bundle_dir", "single"):
        assert common[name] == sub[name], name
    text = (KAGGLE / "subspacead" / "main.py").read_text()
    assert "kaggle_common.setup(" in text and "kaggle_common.build_jobs(" in text


def test_only_keeps_the_requested_datasets_and_refuses_missing_ones():
    common = _load(KAGGLE / "common.py", "bench_common")
    prep = {"roots": {}, "tests": {"mvtec_ad": {"bottle": []}, "liver_ct": {"liver_ct": []}, "ksdd": {"x": []}}}
    assert common.only(prep, None) is prep
    assert set(common.only(prep, {"liver_ct", "mvtec"})["tests"]) == {"liver_ct", "mvtec_ad"}
    import pytest

    with pytest.raises(RuntimeError, match="requested"):
        common.only(prep, {"liver_ct", "visa"})


def test_add_on_settings_equal_the_held_out_decision():
    d = json.loads((OUTPUTS / "s1" / "decision.json").read_text())
    assert d["selection_sets"] == ["mvtec_ad", "visa"]
    few, zt = d["few_shot"], d["transductive"]
    assert few["signal"] == enh.SIGNAL
    assert [(few[k]["form"], few[k]["lam"]) for k in ("k1", "k24")] == [("U", enh.LAM)] * 2  # one rule for every k
    assert (zt["signal"], zt["lam"], zt["m"]) == (enh.ZT_SIGNAL, enh.LAM_ZT, enh.ZT_K)


def test_pinned_values_equal_w1_and_cal_analyse():
    w1 = _load(V1 / "w1" / "w1.py", "bench_w1_pins")
    ca = _load(V1 / "w1" / "cal_analyse.py", "bench_ca_pins")
    assert enh.V1_WEIGHTS_SHA256 == w1.V1_WEIGHTS_SHA256
    assert enh.MU_MIN == ca.MU_MIN
    assert enh.SIGNAL in w1.feature_names(enh.FLAG) and enh.ZT_SIGNAL in w1.zt_names()
    assert enh.CHUNK % 8 == 0 and max(w1.ZT_K) == enh.ZT_K


def test_standard_draws_are_nested_for_every_class_and_seed():
    lists: dict = defaultdict(dict)
    with open(ROOT / "benchmark" / "draws.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            lists[(r["dataset"], r["class"], r["seed"])].setdefault(int(r["shots"]), []).append((int(r["rank"]),
                                                                                                  r["path"]))
    from defectlens_bench.eval.protocol import DATASETS, FEW_SHOT_DATASETS

    assert len(lists) == 3 * sum(len(DATASETS[d].classes) for d in FEW_SHOT_DATASETS)  # every class, 3 seeds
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


def test_runners_never_rename_across_disks():
    """os.replace fails between /tmp and /kaggle/working (different disks on Kaggle: MRAD v1 lost 2.5 GPU h to it).
    Every os.replace in a runner must be a same-folder rename and say so; moves between folders use shutil.move."""
    for f in sorted(KAGGLE.glob("*/main.py")) + [KAGGLE / "common.py"]:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if "os.replace(" in line:
                assert "same folder" in line, f"{f.relative_to(ROOT)}:{n} renames with os.replace across folders"


def test_mrad_wrapper_saves_maps_and_gives_mrad_the_scores_only(tmp_path):
    """The MRAD category hand-off: the class file gets the scores, labels and 256 px maps; MRAD's own evaluator gets
    image inputs only (its masks would be empty here, and its pixel metrics stalled the GPU loop in v1)."""
    import numpy as np

    mrad = _load(KAGGLE / "mrad" / "main.py", "bench_mrad_main")
    mrad.COMPACT = tmp_path / "compact"
    capture = {"ids": {"01": ["/01/test/ok/0000.bmp", "/01/test/ko/0001.bmp"]}, "ds": "btad",
               "variant": "stage1-models-{head}-rerun", "files": []}
    got = {}

    def orig(self, **kw):
        got.update(kw)
        return "ok"

    submit = mrad.make_submit(capture, orig)
    masks = np.zeros((2, 518, 518), np.uint8)
    masks[1, 100:200, 100:200] = 1
    maps = (np.random.default_rng(0).random((2, 518, 518)) * 1e-3 + masks * 5e-3).astype(np.float32)
    assert submit(None, head="mrad-ft", category="01", gt_labels=[0, 1], pred_scores=[0.2, 0.7], gt_masks=masks,
                  anomaly_maps=maps, has_pixel_masks=True, amaps_f64=None) == "ok"
    assert got["has_pixel_masks"] is False and got["gt_masks"] is None and got["anomaly_maps"] is None
    assert got["pred_scores"] == [0.2, 0.7] and got["gt_labels"] == [0, 1] and got["head"] == "mrad-ft"
    path, variant, category, _ = capture["files"][0]
    z = np.load(path)
    assert variant == "stage1-models-ft-rerun" and category == "01" and z["maps"].shape == (2, 256, 256)
    assert z["maps"].dtype == np.float16 and z["scores"].tolist() == [0.2, 0.7]
    assert float(z["maps"][1].max()) > float(z["maps"][0].max())  # the defect stays where it was


def test_scoring_runners_take_the_canonical_test_sets_from_the_bundle():
    """Ground truth comes from benchmark/testsets (in the bundle), never from a method's files: rescore-p7 v5 built
    its lists from AnomalyVFM's files and scored KSDD with 2 defective images labelled normal."""
    for f in sorted(KAGGLE.glob("*/main.py")):
        text = f.read_text()
        if "score_file(" in text:
            assert "load_testsets(" in text and "testset_rows(" not in text, f.relative_to(ROOT)


def test_runners_start_workers_only_for_gpus_with_jobs():
    """mrad-liver v1: a single job went to GPU 0, GPU 1's idle worker wrote no rows file and the summary failed after
    the GPU work was done. Workers start only for non-empty splits, and the summary reads only theirs."""
    for name in ("mrad", "subspacead", "enhance"):
        text = (KAGGLE / name / "main.py").read_text()
        assert "gpus = [g for g in (0, 1) if split[g]]" in text and "for g in (0, 1):\n        jp" not in text, name
        if "rows_gpu" in text:
            assert 'for g in gpus for x in (OUT / f"rows_gpu{g}.jsonl")' in text and "no result rows" in text, name


def test_every_runner_that_finishes_sets_ok():
    # anomalyvfm_repro.notebook.Status starts at ok = False; five runners once ended with "phase": "done" and ok false
    # (AnomalyVFM Liver CT v1, 2026-12-14), which reads like a failure
    import re

    kaggle = Path(__file__).resolve().parents[2] / "benchmark" / "kaggle"
    found = 0
    for f in sorted(kaggle.rglob("main.py")):
        lines = f.read_text().splitlines()
        for i, line in enumerate(lines):
            if re.match(r'\s*status\.phase\("done"\)', line):
                found += 1
                near = lines[i - 1:i + 2]  # just before "done", or just after it (then saved)
                assert any('status.data["ok"] = True' in x for x in near), f"{f}: sets no ok next to done"
    assert found >= 7


def _raw_class(rng, n=12, with_draws=True):
    """A small raw file as v1_class writes it: k = 0 (+ k = 1, 2 at seed 10), transductive, 8 px maps."""
    import numpy as np

    keys = ["0|", "1|10", "2|10"] if with_draws else ["0|"]
    labels = np.r_[np.zeros(n // 2, np.uint8), np.ones(n // 2, np.uint8)]
    names = ["block12_top1", "block18_top1"]
    return {
        "keys": np.array(keys), "prob": rng.random((n, len(keys))),
        "parts": rng.normal(size=(n, len(keys), 3)).astype(np.float32) + labels[:, None, None],
        "feats": rng.normal(size=(n, len(keys), len(names))).astype(np.float32),
        "mu_keys": np.array(["10|2"] if with_draws else [], dtype=str),
        "mu": np.array([1.5] if with_draws else [], dtype=np.float64), "self_max": np.array(0.0),
        "order": np.arange(n), "zt_parts": rng.normal(size=(n, 2)).astype(np.float32) + labels[:, None],
        "zt_feats": rng.normal(size=(n, 3)).astype(np.float32), "feat_names": np.array(names),
        "zt_names": np.array(["b12_top1", "mid_top1", "z"]), "zt_k": np.array(8),
        "zt_maps": rng.random((n, 8, 8)).astype(np.float32),
        "maps": rng.random((len(keys), n, 8, 8)).astype(np.float32),
        "ids": np.array([f"test/{'ko' if y else 'ok'}/{i:04d}.png" for i, y in enumerate(labels)]), "labels": labels,
    }


@pytest.mark.parametrize("with_draws", [True, False])
def test_enhance_class_rows_addon_rows_take_v1s_pixel_values_and_reason(tmp_path, with_draws):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    em = enh
    raw = _raw_class(np.random.default_rng(0), with_draws=with_draws)
    job = {"loader": "btad", "cls": "01", "ds": "btad", "c": "01", "ids": [str(i) for i in raw["ids"]],
           "labels": [int(x) for x in raw["labels"]]}
    rows, slim = em.class_rows(raw, job, None, None, tmp_path, keep_seed=10)
    by = {(r["variant"], int(r["shots"])): r for r in rows}
    assert len(rows) == (1 + 2 * 2 + 2 if with_draws else 1 + 2)
    pairs = [("V1-transductive-k8", "V1+addon-transductive-k8", 0)]
    if with_draws:
        pairs += [("V1-standard-draws", "V1+addon-standard-draws", k) for k in (1, 2)]
    for v1, addon, k in pairs:
        a, b = by[(v1, k)], by[(addon, k)]
        assert b["reason"] == a["reason"]
        assert all(b[m] == a[m] or (b[m] != b[m] and a[m] != a[m]) for m in em_pixel_metrics())
    zl = raw["zt_parts"].sum(1).astype(np.float64)
    fused = zl + em.LAM_ZT * raw["zt_feats"][:, list(raw["zt_names"]).index(em.ZT_SIGNAL)].astype(np.float64)
    assert abs(by[("V1+addon-transductive-k8", 0)]["I-AUROC"] - 100 * roc_auc_score(raw["labels"], fused)) < 1e-9
    assert list(slim["maps_keys"]) == (["0|", "1|10", "2|10"] if with_draws else ["0|"])


def em_pixel_metrics():
    from defectlens_bench.eval.metrics import PIXEL_METRICS

    return PIXEL_METRICS


mrad = _load(KAGGLE / "mrad" / "main.py", "bench_mrad_main")


def test_mrad_default_runs_are_unchanged():
    assert mrad.stage_runs(True, True, ("s111",)) == [("stage1", "stage1-models-{head}-rerun"),
                                                      ("stage3", "stage3-{head}-plus-rerun")]
    assert mrad.stage_runs(False, True, ("s111",)) == [("stage1", "stage1-models-{head}-rerun")]
    jobs = [{"stage3": True, "has_masks": True}, {"stage3": False, "has_masks": True}]
    assert mrad.expected_variants(jobs, True, ("s111",)) == {
        "stage1-models-tf-rerun", "stage1-models-ft-rerun", "stage1-models-clip-rerun",
        "stage3-ft-plus-rerun", "stage3-clip-plus-rerun"}


def test_mrad_seed_runs_score_ft_plus_alone():
    assert mrad.stage_runs(True, False, ("s222", "s333")) == [("stage3_s222", "stage3-{head}-plus-s222"),
                                                              ("stage3_s333", "stage3-{head}-plus-s333")]
    jobs = [{"stage3": True, "has_masks": True}]
    assert mrad.expected_variants(jobs, False, ("s222", "s333")) == {"stage3-ft-plus-s222", "stage3-ft-plus-s333"}


def test_mrad_ft_seed_checkpoints_equal_mrads_manifest_and_the_artifact_ledger():
    man = json.loads((ROOT / "methods/mrad/results/3_improvements/consolidated_phase2_manifest.json").read_text())
    with open(ROOT / "ledgers/ARTIFACTS.csv", newline="") as fh:
        ledger = {r["dest_path"]: r["sha256"] for r in csv.DictReader(fh)}
    base = "methods/mrad/results/3_improvements/checkpoints/final_ckpts"
    for (aux, seed), sha in mrad.EXPECT_FT.items():
        assert man["checkpoints"][aux][f"ft_plus_{seed}"]["sha256"] == sha
        assert ledger[f"{base}/{aux}/ft_plus_{seed}/mrad_ft_plus_final.pth"] == sha
    for aux in ("visa", "mvtec"):  # s111 = the checkpoint MRAD's final evaluation recorded
        assert man["checkpoints"][aux]["ft_plus_s111"]["sha256"] == mrad.EXPECT[("stage3", aux)]["mrad-ft"]


def test_mrad_seeds_job_covers_the_stage3_sets_with_valid_settings():
    tree = ast.parse((KAGGLE / "gap" / "mrad_seeds" / "main.py").read_text())
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SETS", "SETTINGS")}
    assert consts["SETS"] == set(mrad.STAGE3_SETS)
    assert consts["SETTINGS"] == {"STAGE1": False, "FT_SEEDS": ("s222", "s333")}
    assert all(hasattr(mrad, k) for k in consts["SETTINGS"])
