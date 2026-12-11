"""Our AnomalyVFM patches apply cleanly, keep every official default, and do only what their headers say (S4)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from anomalyvfm_repro.upstream import PATCH_RECORD, TREES, patch_files, prepare

TREE = TREES["AnomalyVFM"]
EXPECTED = [
    "0001-dataset-root-from-env.patch",
    "0002-num-up-layers-and-l1-clip-flags.patch",
    "0003-test-mean-kernel-size-int.patch",
    "0004-radio-from-pinned-local-clone.patch",
    "0005-train-file-list-microbatch-checkpoint-resume-log.patch",
    "0006-test-image-scores-and-timing.patch",
    "0007-test-load-hf-safetensors.patch",
    "0008-pin-dinov2-clip-siglip2-base-backbones.patch",
    "0009-train-split-accumulation-across-gpus.patch",
    "0010-test-shared-fullmetrics-and-maps.patch",
]


@pytest.fixture(scope="module")
def patched(tmp_path_factory, anomalyvfm_dir) -> Path:
    dst = tmp_path_factory.mktemp("patched") / "AnomalyVFM"
    prepare(anomalyvfm_dir, dst, TREE.manifest, patch_files(TREE.patch_dir))
    return dst


def run_in(tree: Path, code: str, env: dict | None = None, argv: list[str] | None = None) -> dict:
    """Run `code` with `tree` as cwd and first on sys.path (as `python train.py` would); it prints one JSON line."""
    import os

    full_env = {k: v for k, v in os.environ.items() if not k.startswith("ANOMALYVFM_")}
    full_env.update(env or {})
    prog = f"import sys, json; sys.path.insert(0, {str(tree)!r}); sys.argv = {['x', *(argv or [])]!r}\n" + code
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", prog], cwd=tree, env=full_env, check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


ARGS_DUMP = "print(json.dumps({k: str(v) for k, v in vars(get_args()).items()}))"


def test_all_patches_apply_in_order_and_are_recorded(patched):
    assert [p.name for p in patch_files(TREE.patch_dir)] == EXPECTED
    recorded = [line.split(":")[0] for line in (patched / PATCH_RECORD).read_text().splitlines()]
    assert recorded == EXPECTED


def test_every_patch_has_a_header():
    for patch in patch_files(TREE.patch_dir):
        head = patch.read_text().split("diff --git", 1)[0]
        assert head.startswith(f"REPRO patch {patch.name[:4]}")
        for word in ("What:", "Why:", "Neutral:"):
            assert word in head, (patch.name, word)


def test_patched_python_files_compile(patched):
    for name in ("train.py", "test.py", "models/radio.py", "datasets/dataset.py", "aux_dataset.py",
                 "repro_train.py", "repro_test.py", "repro_split.py", "models/dinov2.py", "models/clip.py",
                 "models/siglip2.py"):
        compile((patched / name).read_text(), name, "exec")


def removed_lines(patch: Path) -> list[str]:
    """Lines a patch deletes (a single leading '-', excluding the '---' file header and our prose header)."""
    diff = "diff --git" + patch.read_text().split("diff --git", 1)[1]
    return [ln[1:] for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]


def test_patches_remove_only_the_lines_they_replace():
    removed = {p.name: removed_lines(p) for p in patch_files(TREE.patch_dir)}
    assert removed[EXPECTED[0]] == ['DATASET_ROOT="./data/"']
    assert removed[EXPECTED[1]] == ["    num_up_layers = 1", "    num_up_layers = 1",
                                    "            ) + mask_l1_loss(mask.sigmoid().clip(0.1, 0.9), mask_gt)"]
    assert removed[EXPECTED[2]] == ['    parser.add_argument("-k", "--mean-kernel-size", default=5)']
    assert removed[EXPECTED[3]] == ['                "NVlabs/RADIO", "radio_model", version="radio_v2.5-l", '
                                    "skip_validation=True"]
    # 0005 only re-indents the loop body; these are the official lines it replaces or moves
    gone = [ln.strip() for ln in removed[EXPECTED[4]]]
    assert "dataset = AuxilaryDataset(args.data_path, img_transform, mask_transform)" in gone
    assert "loss /= accumulation_steps" in gone and "for _, sample in zip(inner_loop, infinite_loader):" in gone
    assert removed[EXPECTED[5]] == []  # 0006 only adds lines
    assert removed[EXPECTED[6]] == ['    state_dicts = torch.load(f"{args.model_path}")']  # moved under an else
    assert removed[EXPECTED[7]] == ['            "openai/clip-vit-large-patch14-336"',
                                    '        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg")',
                                    '            "google/siglip2-so400m-patch16-naflex"']
    # 0009 only adds lines, apart from two 0005 lines it extends (rank 0 writes the served log and checkpoints)
    assert removed[EXPECTED[8]] == ["    served = ServedLog(args.served_log) if args.served_log else None",
                                    "        if args.checkpoint_every and (it + 1) % args.checkpoint_every == 0 and "
                                    "it + 1 < args.train_steps:"]
    # 0010 only adds lines, apart from one 0006 condition it widens (paths also collected for --full-metrics)
    assert removed[EXPECTED[9]] == ["            if image_scores is not None:  # REPRO 0006"]


@pytest.mark.parametrize("script", ["train", "test"])
def test_defaults_equal_the_official_arguments(patched, anomalyvfm_dir, script):
    code = f"from {script} import get_args\n" + ARGS_DUMP
    official = run_in(anomalyvfm_dir, code)
    ours = run_in(patched, code)
    added = {
        "train": {"num_up_layers": "1", "l1_clip": "True",  # 0002
                  "file_list": "None", "micro_batch_size": "None", "grad_checkpoint": "False",  # 0005: all off
                  "served_log": "None", "checkpoint_every": "0", "resume": "None",
                  "split_accumulation": "False", "rng_log": "None"},  # 0009: off
        "test": {"num_up_layers": "1", "image_scores": "None", "timing_json": "None",  # 0002, 0006
                 "full_metrics": "None", "maps_dir": "None"},  # 0010: off
    }[script]
    assert {k: v for k, v in ours.items() if k not in added} == official
    assert {k: ours[k] for k in added} == added


def test_paper_config_flags_parse(patched):
    got = run_in(patched, "from train import get_args\n" + ARGS_DUMP, argv=["--num-up-layers", "2", "--no-l1-clip"])
    assert (got["num_up_layers"], got["l1_clip"]) == ("2", "False")


def test_eval_flags_rebuild_the_trained_network(patched):
    """B3-gpu2-v1 evaluated the paper model with test.py's defaults and load_state_dict refused it: test.py must parse
    every network-shaping value exactly as train.py parsed it for that config."""
    from anomalyvfm_repro import configs

    defaults = {s: run_in(patched, f"from {s} import get_args\n" + ARGS_DUMP) for s in ("train", "test")}
    shared = set(defaults["train"]) & set(defaults["test"])
    keys = {f[2:].replace("-", "_") for f in configs.MODEL_FLAGS}
    assert shared - keys == {"mean_kernel_size", "out_path"}  # a new shared flag must be classified here
    for name in configs.CONFIGS:
        tr = run_in(patched, "from train import get_args\n" + ARGS_DUMP, argv=configs.train_flags(name))
        te = run_in(patched, "from test import get_args\n" + ARGS_DUMP, argv=configs.eval_flags(name))
        assert {k: te[k] for k in keys} == {k: tr[k] for k in keys}, name
    paper = run_in(patched, "from test import get_args\n" + ARGS_DUMP, argv=configs.eval_flags("paper"))
    assert (paper["peft_type"], paper["num_up_layers"]) == ("lora", "2")  # what the failed run lacked


def test_mean_kernel_size_is_an_int_only_after_0003(patched, anomalyvfm_dir):
    code = "from test import get_args\nprint(json.dumps(type(get_args().mean_kernel_size).__name__))"
    assert run_in(anomalyvfm_dir, code, argv=["-k", "3"]) == "str"  # the official bug (K§2.1)
    assert run_in(patched, code, argv=["-k", "3"]) == "int"
    assert run_in(patched, code) == "int"


def test_dataset_root_default_and_env(patched, tmp_path):
    code = ("from datasets.dataset import DATASET_ROOT, DATASET_RESOURCES\n"
            "print(json.dumps([DATASET_ROOT, [d.path for d in DATASET_RESOURCES if d.name in ('mvtec_ad', 'visa')]]))")
    assert run_in(patched, code) == ["./data/", ["./data//mvtec", "./data//visa"]]
    root = str(tmp_path / "testdata")
    assert run_in(patched, code, env={"ANOMALYVFM_DATA_ROOT": root}) == [root, [f"{root}/mvtec", f"{root}/visa"]]


RADIO_PROBE = """
import torch
calls = []
torch.hub.load = lambda *a, **k: calls.append([list(a), k]) or torch.nn.Identity()
from models.radio import RADIO
try:
    RADIO(768)
    print(json.dumps(calls))
except RuntimeError as e:
    print(json.dumps("error: " + str(e)))
"""


def test_radio_needs_the_pinned_clone(patched, tmp_path):
    msg = run_in(patched, RADIO_PROBE)
    assert msg.startswith("error: Set ANOMALYVFM_RADIO_DIR")
    assert run_in(patched, RADIO_PROBE, env={"ANOMALYVFM_RADIO_DIR": str(tmp_path)}).startswith("error: ")


def test_radio_loads_from_the_clone_with_the_official_arguments(patched, anomalyvfm_dir, radio_dir):
    ours = run_in(patched, RADIO_PROBE, env={"ANOMALYVFM_RADIO_DIR": str(radio_dir)})
    assert ours == [[[str(radio_dir), "radio_model"], {"source": "local", "version": "radio_v2.5-l"}]]
    official = run_in(anomalyvfm_dir, RADIO_PROBE)
    assert official == [[["NVlabs/RADIO", "radio_model"], {"version": "radio_v2.5-l", "skip_validation": True}]]


DINOV2_PROBE = """
import torch
calls = []
torch.hub.load = lambda *a, **k: calls.append([list(a), k]) or torch.nn.Identity()
from models.dinov2 import DINOv2
try:
    DINOv2(672)
    print(json.dumps(calls))
except RuntimeError as e:
    print(json.dumps("error: " + str(e)))
"""

HF_PROBE = """
import torch, transformers
calls = []
class Fake(torch.nn.Module):
    vision_model = torch.nn.Identity()
def fake(*a, **k):
    calls.append([list(a), k])
    return Fake()
transformers.AutoModel.from_pretrained = fake
from models.clip import CLIP
from models.siglip2 import SigLIP2
CLIP(672); SigLIP2(768)
print(json.dumps(calls))
"""


def test_dinov2_needs_the_pinned_clone(patched, anomalyvfm_dir):
    clone = str(TREES["dinov2"].checkout)
    assert run_in(patched, DINOV2_PROBE).startswith("error: Set ANOMALYVFM_DINOV2_DIR")
    assert run_in(patched, DINOV2_PROBE, env={"ANOMALYVFM_DINOV2_DIR": clone}) == [
        [[clone, "dinov2_vitl14_reg"], {"source": "local"}]]
    assert run_in(anomalyvfm_dir, DINOV2_PROBE) == [[["facebookresearch/dinov2", "dinov2_vitl14_reg"], {}]]


def test_clip_and_siglip2_pass_the_pinned_revisions(patched, anomalyvfm_dir):
    assert run_in(patched, HF_PROBE) == [
        [["openai/clip-vit-large-patch14-336"], {"revision": "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"}],
        [["google/siglip2-so400m-patch16-naflex"], {"revision": "cc24074f717b612951c2dead130904ab9b65a81e"}]]
    assert run_in(anomalyvfm_dir, HF_PROBE) == [[["openai/clip-vit-large-patch14-336"], {}],
                                                 [["google/siglip2-so400m-patch16-naflex"], {}]]
