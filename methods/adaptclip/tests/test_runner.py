"""Runner commands equal the official scripts' flags, with the train/test pairs fixed, and unsafe states refused."""

import re
import shlex
from pathlib import Path

import pytest

from adaptclip_repro import protocol, runner

REPO = Path(__file__).resolve().parents[1]


def official_flags(script: Path, entry: str) -> list[str]:
    """Flags of the first `python <entry>` call in an official script, with shell variables left as names."""
    text = script.read_text().replace("\\\n", " ")
    line = next(line for line in text.splitlines() if f"python {entry}" in line)
    tokens = shlex.split(line.split(f"python {entry}", 1)[1])
    return [t for t in tokens if t.startswith("--")]


def flags(cmd: list[str]) -> list[str]:
    return [t for t in cmd if t.startswith("--")]


def test_eval_flags_equal_official_script(upstream_dir):
    cmd = runner.eval_command("py", protocol.DIRECTIONS["mvtec2visa"], Path("/d"), Path("/c/e.pth"), Path("/o"), 1, 10)
    assert flags(cmd) == official_flags(upstream_dir / "scripts" / "test_adaptclip.sh", "test.py")


def test_train_flags_equal_official_script(upstream_dir):
    cmd = runner.train_command("py", "mvtec", Path("/d"), Path("/o"), 15, 0)
    assert flags(cmd) == official_flags(upstream_dir / "scripts" / "train_adaptclip.sh", "train.py")
    assert "--resume_epoch" in runner.train_command("py", "visa", Path("/d"), Path("/o"), 15, 7)
    assert "--seed" not in cmd  # official script: default seed 10
    assert runner.train_command("py", "visa", Path("/d"), Path("/o"), 15, 0, seed=20)[-2:] == ["--seed", "20"]


def test_official_values_in_scripts_match_protocol(upstream_dir):
    text = (upstream_dir / "scripts" / "test_adaptclip.sh").read_text()
    assert re.search(r"n_ctx=(\d+)", text).group(1) == str(protocol.N_CTX)
    assert re.search(r"vl_reduction=(\d+)", text).group(1) == str(protocol.VL_REDUCTION)
    assert re.search(r"pq_mid_dim=(\d+)", text).group(1) == str(protocol.PQ_MID_DIM)
    assert "for shot in 0 1 2 4" in text and 'seeds="10 20 30"' in text and 'seeds="10"' in text


def test_both_directions_are_distinct_and_explicit():
    m2v, v2m = protocol.DIRECTIONS["mvtec2visa"], protocol.DIRECTIONS["visa2mvtec"]
    assert (m2v.train, m2v.test, v2m.train, v2m.test) == ("mvtec", "visa", "visa", "mvtec")
    c1 = runner.eval_command("py", v2m, Path("/d"), Path("/c/e.pth"), Path("/o"), 0, 10)
    assert c1[c1.index("--dataset") + 1] == "mvtec" and c1[c1.index("--test_data_path") + 1] == "/d/mvtec"


def test_plan_eval_official_and_override():
    assert runner.plan_eval([0, 1, 2, 4], None) == [(0, 10)] + [(k, s) for k in (1, 2, 4) for s in (10, 20, 30)]
    assert runner.plan_eval([1], [10]) == [(1, 10)]
    with pytest.raises(ValueError):
        runner.plan_eval([3], None)


def make_layout(tmp_path: Path, train: str = "mvtec", test: str = "visa") -> tuple[Path, Path]:
    (tmp_path / "data" / test).mkdir(parents=True)
    (tmp_path / "data" / test / "meta.json").write_text("{}")
    ckpt = tmp_path / "ckpt" / protocol.checkpoint_dirname(train) / "epoch_15.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x")
    return tmp_path / "data", ckpt


def test_dry_run_single_pass_is_one_command_for_all_ten_settings(tmp_path, capsys):
    data, ckpt = make_layout(tmp_path)
    runner.main(["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root", str(data),
                 "--checkpoint", str(ckpt), "--out", str(tmp_path / "out"), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and "adaptclip_repro.multi_eval" in lines[0]
    runs = lines[0].split("--runs ")[1].split(" --save-root")[0].split()
    assert runs == ["0:10", "1:10", "1:20", "1:30", "2:10", "2:20", "2:30", "4:10", "4:20", "4:30"]
    assert "--dataset visa" in lines[0] and "train_on_mvtec" in lines[0]


def test_dry_run_official_engine_prints_ten_commands(tmp_path, capsys):
    data, ckpt = make_layout(tmp_path)
    runner.main(["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root", str(data),
                 "--checkpoint", str(ckpt), "--out", str(tmp_path / "out"), "--dry-run", "--engine", "official"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 10
    assert all("--dataset visa" in line and "train_on_mvtec" in line for line in lines)
    assert len({re.search(r"--save_path (\S+)", line).group(1) for line in lines}) == 10  # one folder per run


def test_checkpoint_from_wrong_training_set_is_refused(tmp_path):
    data, ckpt = make_layout(tmp_path, train="visa", test="visa")
    with pytest.raises(ValueError, match="must be in"):
        runner.main(["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root", str(data),
                     "--checkpoint", str(ckpt), "--out", str(tmp_path / "out"), "--dry-run"])


def test_existing_output_folder_is_refused(tmp_path):
    data, ckpt = make_layout(tmp_path)
    (tmp_path / "out" / "mvtec2visa" / "0shot_seed10").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        runner.main(["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root", str(data),
                     "--checkpoint", str(ckpt), "--out", str(tmp_path / "out"), "--dry-run"])


def test_missing_meta_json_is_refused(tmp_path):
    _, ckpt = make_layout(tmp_path)
    with pytest.raises(FileNotFoundError, match="meta.json"):
        runner.main(["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root",
                     str(tmp_path / "nowhere"), "--checkpoint", str(ckpt), "--out", str(tmp_path / "o"), "--dry-run"])


def test_real_run_needs_weights_and_a_prepared_upstream(tmp_path):
    data, ckpt = make_layout(tmp_path)
    args = ["eval", "--direction", "mvtec2visa", "--upstream", str(tmp_path), "--data-root", str(data),
            "--checkpoint", str(ckpt), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        runner.main(args)
    with pytest.raises(RuntimeError, match="REPRO_PATCHES"):
        runner.main(args + ["--clip-weights", str(ckpt)])


def test_train_save_folder_is_the_official_non_debug_name(tmp_path, capsys):
    (tmp_path / "data" / "mvtec").mkdir(parents=True)
    (tmp_path / "data" / "mvtec" / "meta.json").write_text("{}")
    runner.main(["train", "--dataset", "mvtec", "--upstream", str(tmp_path), "--data-root", str(tmp_path / "data"),
                 "--out", str(tmp_path / "ckpts"), "--dry-run"])
    out = capsys.readouterr().out
    assert f"{tmp_path}/ckpts/12_4_128_train_on_mvtec_3adapters_batch8" in out and "debug" not in out


def test_resume_needs_the_state_file(tmp_path):
    (tmp_path / "data" / "visa").mkdir(parents=True)
    (tmp_path / "data" / "visa" / "meta.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="state_3.pth"):
        runner.main(["train", "--dataset", "visa", "--upstream", str(tmp_path), "--data-root",
                     str(tmp_path / "data"), "--out", str(tmp_path / "ckpts"), "--resume-epoch", "3", "--dry-run"])


def test_clip_weights_hash_is_enforced(tmp_path, monkeypatch):
    weights = tmp_path / "ViT-L-14-336px.pt"
    weights.write_bytes(b"not the real weights")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.install_clip_weights(weights, cache_dir=tmp_path / "cache")
    monkeypatch.setattr(runner, "CLIP_SHA256", runner.sha256_file(weights))
    target = runner.install_clip_weights(weights, cache_dir=tmp_path / "cache")
    assert target.is_symlink() and target.name == "ViT-L-14-336px.pt"
    assert runner.install_clip_weights(weights, cache_dir=tmp_path / "cache") == target  # idempotent


def test_clip_hash_is_the_one_in_upstream_url(upstream_dir):
    assert runner.CLIP_SHA256 in (upstream_dir / "adaptcliplib" / "model_load.py").read_text()


def test_expected_outputs_include_prompts_only_for_few_shot():
    zero = [p.name for p in runner.expected_eval_outputs(Path("/o"), "visa", 0, 10)]
    one = [p.name for p in runner.expected_eval_outputs(Path("/o"), "visa", 1, 20)]
    assert "visa_10seed_0shot_test_log.txt" in zero and not any("prompts" in n for n in zero)
    assert "visa_20seed_1shot_test_prompts.txt" in one
