"""Phase 4 data check: the patched tree's own loaders run over toy copies of BTAD, MPDD, KSDD and DTD-Synthetic laid
out as the real archives are (AdaptCLIP-Repro K§3.3); missed files and wrong counts must be reported."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from anomalyvfm_repro import setcheck
from anomalyvfm_repro.upstream import TREES, patch_files, prepare


@pytest.fixture(scope="module")
def patched(tmp_path_factory, anomalyvfm_dir) -> Path:
    dst = tmp_path_factory.mktemp("patched") / "AnomalyVFM"
    prepare(anomalyvfm_dir, dst, TREES["AnomalyVFM"].manifest, patch_files(TREES["AnomalyVFM"].patch_dir))
    return dst


def img(path: Path, size=(40, 40), value=128, mode="RGB", dot=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new(mode, size, value if mode == "L" else (value,) * 3)
    if dot:  # a white square (x, y, side) in a mask
        x, y, s = dot
        for i in range(x, x + s):
            for j in range(y, y + s):
                im.putpixel((i, j), 255)
    im.save(path)


def toy_data(root: Path) -> None:
    """One class per dataset (the loaders return nothing for classes that are absent)."""
    b = root / "data" / "BTech_Dataset_transformed"
    for cls, ext, mext in (("01", ".bmp", ".png"), ("02", ".png", ".png"), ("03", ".bmp", ".bmp")):
        img(b / cls / "test" / "ok" / f"0000{ext}")
        img(b / cls / "test" / "ko" / f"0001{ext}")
        img(b / cls / "ground_truth" / "ko" / f"0001{mext}", mode="L", value=0, dot=(5, 5, 20))
    m = root / "data" / "MPDD" / "tubes"
    img(m / "test" / "good" / "000.png")
    img(m / "test" / "anomalous" / "001.png")
    img(m / "ground_truth" / "anomalous" / "001_mask.png", mode="L", value=0, dot=(5, 5, 20))
    d = root / "data" / "DTD-Synthetic" / "Woven_001"
    img(d / "test" / "good" / "000.png")
    img(d / "test" / "bad" / "001.png")
    img(d / "ground_truth" / "bad" / "001_mask.png", mode="L", value=0, dot=(5, 5, 20))
    k = root / "data" / "KSDD" / "kos01"
    img(k / "Part0.jpg", size=(50, 120))
    img(k / "Part0_label.bmp", size=(50, 120), mode="L", value=0)
    img(k / "Part1.jpg", size=(50, 120))
    img(k / "Part1_label.bmp", size=(50, 120), mode="L", value=0, dot=(10, 10, 30))  # survives any resize
    img(k / "Part2.jpg", size=(50, 120))
    img(k / "Part2_label.bmp", size=(50, 120), mode="L", value=0, dot=(25, 60, 1))  # one pixel: may vanish


TOY = {"btad": (3, 3), "mpdd": (1, 1), "dtd": (1, 1), "ksdd": (1, 2)}


def run_check(tree: Path, cwd: Path, expected: dict) -> dict:
    prog = (f"import sys, json; sys.path.insert(0, {str(tree)!r}); from anomalyvfm_repro import setcheck; "
            f"print(json.dumps(setcheck.check({sorted(expected)!r}, expected={expected!r})))")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", prog], cwd=cwd, check=True, capture_output=True,
                         text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_complete_toy_copies_pass_and_ksdd_labels_are_counted_at_each_mask_size(patched, tmp_path):
    toy_data(tmp_path)
    got = run_check(patched, tmp_path, TOY)
    assert {k: v["ok"] for k, v in got.items()} == dict.fromkeys(TOY, True), got
    assert got["btad"]["classes"]["02"] == {"loader_files": 2, "on_disk": 2, "normal": 1, "anomalous": 1}
    k = got["ksdd"]["classes"]["electrical commutators"]
    assert k["anomalous"] == 2 and k["anomalous_at_96"] >= 1 and k["anomalous_at_192"] >= 1
    assert k["anomalous_at_96"] <= k["anomalous_at_192"] <= 2  # a shrunk mask can only lose defects


def test_a_file_the_loader_misses_and_wrong_counts_are_reported(patched, tmp_path):
    toy_data(tmp_path)
    img(tmp_path / "data" / "BTech_Dataset_transformed" / "01" / "test" / "ko" / "0002.png")  # 01 globs only .bmp
    got = run_check(patched, tmp_path, dict(TOY, mpdd=(1, 2)))
    assert not got["btad"]["ok"] and got["btad"]["problems"] == ["01: the loader returns 2 of 3 images"]
    assert not got["mpdd"]["ok"] and "expected (1, 2)" in got["mpdd"]["problems"][0]
    assert got["dtd"]["ok"] and got["ksdd"]["ok"]


def test_cli_writes_the_json_and_leaves_the_decision_to_the_caller(patched, tmp_path):
    toy_data(tmp_path)
    out = tmp_path / "check.json"
    subprocess.run([sys.executable, "-W", "ignore", "-m", "anomalyvfm_repro.setcheck", patched, out, "dtd"],
                   cwd=tmp_path, check=True, capture_output=True)  # exit 0 although the toy counts are not real
    got = json.loads(out.read_text())
    assert not got["dtd"]["ok"] and got["dtd"]["problems"] == ["(normal, anomalous) = (1, 1), expected (357, 947)"]


def toy_medical(root: Path) -> None:
    h = root / "data" / "HeadCT" / "test"
    img(h / "good" / "000.png")
    img(h / "hemorrhage" / "001.png")
    b = root / "data" / "BrainMRI"
    img(b / "yes" / "Y1.jpg")
    img(b / "yes" / "Y2.png")
    img(b / "no" / "1 no.jpeg")
    i = root / "data" / "isbi" / "skin"
    for n in ("ISIC_0000003", "ISIC_0000012"):
        img(i / "test" / "ISBI2016_ISIC_Part1_Test_Data" / f"{n}.jpg")
        img(i / "ISBI2016_ISIC_Part1_Test_GroundTruth" / f"{n}_Segmentation.png", mode="L", value=0, dot=(5, 5, 9))
    k = root / "data" / "polyp" / "Kvasir"
    img(k / "images" / "1.png")
    img(k / "masks" / "1.png", mode="L", value=0, dot=(5, 5, 9))


def test_medical_sets_count_images_and_judge_labels_only_where_test_py_uses_them(patched, tmp_path):
    toy_medical(tmp_path)
    got = run_check(patched, tmp_path, {"headct": (1, 1), "brainmri": (1, 2), "isic": 2, "kvasir": 1})
    assert {k: v["ok"] for k, v in got.items()} == dict.fromkeys(("brainmri", "headct", "isic", "kvasir"), True), got
    assert got["isic"]["classes"]["skin"] == {"loader_files": 2, "on_disk": 2, "normal": 1, "anomalous": 1}  # 0, 1, ...
    img(tmp_path / "data" / "polyp" / "Kvasir" / "images" / "2.png")  # an image without its mask
    got = run_check(patched, tmp_path, {"kvasir": 2})
    assert not got["kvasir"]["ok"] and "the loader failed: FileNotFoundError" in got["kvasir"]["problems"][0]


def toy_phase7(root: Path) -> None:
    """KSDD2 (label = non-empty _GT mask) and DAGM (label = a Label/<id>_label.PNG exists), Phase 7 layouts."""
    k = root / "data" / "KSDD2" / "test"
    img(k / "10000.png", size=(40, 120))
    img(k / "10000_GT.png", size=(40, 120), mode="L", value=0)
    img(k / "10001.png", size=(40, 120))
    img(k / "10001_GT.png", size=(40, 120), mode="L", value=0, dot=(10, 10, 30))
    d = root / "data" / "DAGM_split" / "DAGM_KaggleUpload" / "Class1" / "Test"
    img(d / "0001.PNG", mode="L")
    img(d / "0002.PNG", mode="L")
    img(d / "Label" / "0002_label.PNG", mode="L", value=0, dot=(5, 5, 20))


def test_ksdd2_and_dagm_are_counted_with_their_loaders(patched, tmp_path):
    toy_phase7(tmp_path)
    got = run_check(patched, tmp_path, {"ksdd2": (1, 1), "dagm": (1, 1)})
    assert got["ksdd2"]["ok"] and got["dagm"]["ok"], got
    k = got["ksdd2"]["classes"]["metal_plates"]
    assert k["on_disk"] == 2 and k["anomalous_at_96"] == 1  # the _GT masks are not counted as images
    assert got["dagm"]["classes"]["Class1"] == {"loader_files": 2, "on_disk": 2, "normal": 1, "anomalous": 1}
    assert setcheck.EXPECTED["ksdd2"] == (894, 110) and setcheck.EXPECTED["dagm"] == (6996, 1054)
