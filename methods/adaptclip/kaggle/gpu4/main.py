"""AdaptCLIP-Repro GPU notebook 4 (Kaggle, T4 x2): Phase 6 A1 proof, then training seeds 10/20/30 from the cache.

Registry entries A1-proof and P6-B3-training-seeds. One dataset per T4 (GPU 0 MVTec AD, GPU 1 VisA), in parallel.
Steps (verdict always in /kaggle/working/STATUS.json; the script exits normally so Kaggle keeps the logs):
 1. inputs, locked environment, datasets, G2 gate (new code: equality with official test.py is proven again);
 2. A1 rehearsal on a small subset (8 normal + 8 anomalous test images of one class, 16 train normals): build the
    subset's feature cache, compare cached with live features (`feature_cache check`), then train 2 epochs three
    times: uncached, uncached again (the GPU's own run-to-run noise), cached. Pass = features equal within
    1e-4 x their largest value and losses within notebook.a1_rehearsal_verdict's rule. A dataset that fails stops
    here (its cache is never used);
 3. full feature cache of the dataset (test split + train split), checked the same way;
 4. train seeds 10, 20, 30 from the cache (official recipe otherwise; one epoch per call, deadline-aware), all
    seeds first because the cache dies with the session while evaluation needs no cache;
 5. evaluate every finished seed's epoch 15 on the other dataset (single pass, paper's six metrics), as time allows.
Afterwards, on the Mac: cached seed 10 vs the uncached Step B run (losses per epoch, all metrics) = A1-proof (c).
"""

import json
import sys
import traceback
from pathlib import Path

OUT, TMP = Path("/kaggle/working"), Path("/tmp/r")
DEADLINE_S = 11.5 * 3600  # Kaggle stops a session at 12 h; leave 30 min for saving
UNCACHED_EPOCH_S = {"mvtec": 2070, "visa": 2810}  # measured gpu2-v1 (max): safe first estimate for a cached epoch
EVAL_S = 45 * 60  # one single-pass evaluation of a direction (measured 32-35 min) + margin
SEEDS = (10, 20, 30)
REHEARSAL = {"n_normal": 8, "n_anomaly": 8, "n_train": 16}
FEATURE_TOLERANCE = 1e-4  # registry A1-proof (a): max |cached - live| <= this x max |live|
GPU_OF = {"mvtec": "0", "visa": "1"}
DIRECTION_OF = {"mvtec": "mvtec2visa", "visa": "visa2mvtec"}

OUT.mkdir(exist_ok=True)
TMP.mkdir(parents=True, exist_ok=False)
found = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if "adaptclip-repro-code-bundle" in p.read_text()]
sys.path.insert(0, str(found[0] / "repo" / "src"))
from adaptclip_repro import notebook as nb, protocol  # noqa: E402
from adaptclip_repro.subset import make_subset_root  # noqa: E402

status = nb.Status(OUT)
try:
    status.phase("inputs")
    B, D, files = nb.inputs(status, TMP)
    status.phase("environment")
    py, env, up, up_no0001 = nb.environment(status, B, TMP, OUT)
    status.phase("data")
    data_root, gate_root = nb.datasets(py, env, files, TMP, OUT)
    nb.run([py, "-c", f"from pathlib import Path; from adaptclip_repro.runner import install_clip_weights; "
            f"print(install_clip_weights(Path('{files['clip']}')))"], OUT / "logs" / "clip_install.log", env)
    status.phase("G2_gate")
    engine = nb.gate(status, py, env, B, up, up_no0001, gate_root, files["clip"], OUT)
    status.data["engine"] = engine

    def build_and_check(gpu: str, dataset_dir: Path, cache: Path, record_dir: Path) -> dict:
        """Feature cache of one dataset folder, then cached vs live on a few batches; returns the check verdict."""
        genv = dict(env, CUDA_VISIBLE_DEVICES=gpu)
        nb.run([py, "-m", "adaptclip_repro.feature_cache", "build", "--upstream", str(up), "--data-root",
                str(dataset_dir), "--out", str(cache), "--report", str(record_dir / "info.json")],
               record_dir / "build.log", genv)
        nb.run([py, "-m", "adaptclip_repro.feature_cache", "check", "--upstream", str(up), "--data-root",
                str(dataset_dir), "--cache", str(cache), "--report", str(record_dir / "check.json")],
               record_dir / "check.log", genv)
        check = json.loads((record_dir / "check.json").read_text())
        info = json.loads((record_dir / "info.json").read_text())
        return {"max_abs_diff": check["max_abs_diff"], "max_abs_value": check["max_abs_value"],
                "pass": check["max_abs_diff"] <= FEATURE_TOLERANCE * check["max_abs_value"],
                "images": info["images"], "build_seconds": info["seconds"]}

    def rehearsal(gpu: str, ds: str) -> bool:
        """A1-proof (a) + (b) on a subset; True when this dataset may train from its cache."""
        sub_root = TMP / "a1_subset"
        make_subset_root(data_root / ds, sub_root / ds, [nb.GATE_CLASS[ds]], **REHEARSAL)
        R = OUT / "A1" / "rehearsal" / ds
        check = build_and_check(gpu, sub_root / ds, TMP / "a1_cache_subset" / ds, R)
        runs = {}
        for name, extra in (("live_a", []), ("live_b", []), ("cached", ["--feature-cache", str(TMP / "a1_cache_subset" / ds)])):
            nb.train(status, py, env, gpu, ds, sub_root, files["clip"], up, R / name, DEADLINE_S, 600, extra=extra,
                     record=("A1_rehearsal_training", f"{ds}_{name}"), epochs=2)
            runs[name] = nb.train_losses(R / name / protocol.checkpoint_dirname(ds))
        losses = nb.a1_rehearsal_verdict(runs["live_a"], runs["live_b"], runs["cached"])
        (R / "verdict.json").write_text(json.dumps({"features": check, "losses": losses}, indent=1))
        ok = check["pass"] and losses["pass"]
        status.data.setdefault("A1_rehearsal", {})[ds] = {"features": check, "losses_pass": losses["pass"], "pass": ok}
        status.save()
        return ok

    def phase6(gpu: str, ds: str) -> None:
        if not rehearsal(gpu, ds):
            status.data["notes"].append(f"A1 rehearsal failed for {ds}: no cached training (see A1/rehearsal/{ds})")
            return
        cache = TMP / "feature_cache" / ds
        full = build_and_check(gpu, data_root / ds, cache, OUT / "A1" / "full" / ds)
        status.data.setdefault("A1_full_cache", {})[ds] = full
        status.save()
        if not full["pass"]:
            status.data["notes"].append(f"A1 full-cache check failed for {ds}: no cached training")
            return
        epoch_estimate = UNCACHED_EPOCH_S[ds]
        trained = []
        for seed in SEEDS:  # all seeds first: the cache exists only in this session
            done = nb.train(status, py, env, gpu, ds, data_root, files["clip"], up, OUT / "P6" / f"seed{seed}",
                            DEADLINE_S, epoch_estimate, extra=["--feature-cache", str(cache), "--seed", str(seed)],
                            record=("P6_training", f"{ds}_seed{seed}"))
            seconds = status.data["P6_training"][f"{ds}_seed{seed}"]["epoch_seconds"]
            epoch_estimate = max(seconds) if seconds else epoch_estimate  # measured cached epochs from now on
            if not done:
                break
            trained.append(seed)
        for seed in trained:
            if status.elapsed() + EVAL_S > DEADLINE_S:
                status.data["notes"].append(f"evaluation of {ds} seed {seed} skipped: not enough time left")
                continue
            ckpt = OUT / "P6" / f"seed{seed}" / protocol.checkpoint_dirname(ds) / f"epoch_{protocol.EPOCHS}.pth"
            nb.evaluate(py, env, gpu, DIRECTION_OF[ds], ckpt, data_root, files["clip"], up, engine,
                        OUT / "P6" / f"eval_seed{seed}", OUT / "P6" / f"eval_seed{seed}" / "logs")
            status.data.setdefault("P6_evaluated", []).append(f"{DIRECTION_OF[ds]}_seed{seed}")
            status.save()

    status.phase("A1_and_P6_parallel")
    errors = nb.parallel({GPU_OF[ds]: (lambda gpu, ds=ds: phase6(gpu, ds)) for ds in GPU_OF})
    if errors:
        raise RuntimeError("parallel jobs failed: " + json.dumps(errors, indent=1))
    status.phase("done")
    status.data["ok"] = True
except Exception as error:  # noqa: BLE001  (recorded in STATUS.json; Kaggle keeps the output)
    status.data["error"] = f"{type(error).__name__}: {error}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data[k] for k in ("ok", "phase")}), flush=True)
