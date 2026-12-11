"""AnomalyVFM-Repro D2 sample notebook (Kaggle, CPU only, internet on). Registry entry: D2-sample.

What it does, in order (results in STATUS.json; a failed step stops the notebook with its reason):
 1. verify and materialize the code bundle; build the locked venv and the patched AnomalyVFM tree;
 2. find D1's output (weights notebook) and re-check the RADIO base weights' SHA-256;
 3. replay the training shuffle on this CPU for the code config and the paper config, and require each list to be
    byte-identical to the Mac replay shipped in the bundle (outputs/S5-replay-mac); stop otherwise, before pulling;
 4. pull the code config's 6,400 images and their 3,201 masks from the released zip by range requests, each
    CRC-checked, into /kaggle/working/synth (this notebook's output, ~10.7 GB), and measure the throughput (it
    budgets the paper config's 16,000-image pull inside the GPU session);
 5. write SAMPLE_MANIFEST.json (lists and their hashes, counts, throughput).
The data root /kaggle/working/synth (later /kaggle/input/.../synth) contains no train/test/good/bad (K§2.1).
"""

import json
import shutil
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
LOGS, SYNTH, LISTS = WORK / "logs", WORK / "synth", WORK / "lists"
TMP = Path("/tmp/vfm")
CONFIGS = {  # replay arguments (registry S5-replay-mac) and loader batches
    "code": (800, ["--train-steps", "200"]),
    "paper": (2000, ["--train-steps", "500", "--peft-type", "lora", "--num-up-layers", "2", "--no-l1-clip"]),
}
COMMON = ["--model", "radio", "--image-size", "768", "--seed", "12", "--no-evaluate",
          "-d", "./synthetic_dataset_flux_filter_dinov3"]

manifests = list(Path("/kaggle/input").rglob("MANIFEST.json"))
SRC = next(p.parent for p in manifests if "anomalyvfm-repro-code-bundle" in p.read_text())
sys.path.insert(0, str(SRC / "repo" / "src"))
from anomalyvfm_repro import assets, notebook, visa, zipfetch  # noqa: E402  (importable only after this)

status = notebook.Status(WORK)
try:
    # 1. code and environment ------------------------------------------------------------------------------
    status.phase("bundle")
    TMP.mkdir(parents=True, exist_ok=False)
    B, code = notebook.materialize_bundle(TMP)
    status.data["repo_commit"], status.data["upstream"] = code["repo_commit"], code["upstream"]
    visa.check_data_root(SYNTH)  # the root itself must not contain a loader word
    if shutil.disk_usage(WORK).free < 13 * 2**30:
        raise RuntimeError(f"/kaggle/working has only {shutil.disk_usage(WORK).free} bytes free")
    status.phase("venv")
    py, env = notebook.venv(B, TMP, LOGS)
    tree = notebook.patched_tree(py, env, B, TMP, LOGS)

    # 2. RADIO base weights from D1 ------------------------------------------------------------------------
    status.phase("weights")
    W = notebook.find_output("anomalyvfm-repro-weights", "WEIGHTS_MANIFEST.json", exclude=(SRC,))
    radio = W / assets.BY_KEY["radio_base"].dest
    if assets.sha256_file(radio) != assets.BY_KEY["radio_base"].sha256:
        raise RuntimeError(f"{radio} does not match the published SHA-256")
    status.data["weights_input"] = str(W)

    # 3. replay on this CPU, must equal the Mac -----------------------------------------------------------
    status.phase("replay")
    index = zipfetch.load_index(B / "repo" / "reference" / "synthetic_zip_index.csv")
    (TMP / "training_list.txt").write_text("\n".join(zipfetch.training_names(index)) + "\n")
    renv = dict(env, ANOMALYVFM_RADIO_DIR=str(B / "upstream" / "RADIO"), TORCH_HOME=str(W / "torch_home"))
    LISTS.mkdir(parents=True)
    status.data["replay"] = {}
    for cfg, (n_batches, extra) in CONFIGS.items():
        out = LISTS / f"{cfg}_config_samples.txt"
        t0 = time.time()
        notebook.run([py, "-W", "ignore", "-m", "anomalyvfm_repro.replay", tree, out, n_batches, "--", *COMMON,
                      "--file-list", TMP / "training_list.txt", *extra], LOGS / f"replay_{cfg}.log", renv, cwd=tree)
        mac = B / "repo" / "outputs" / "S5-replay-mac" / f"{cfg}_config_samples.txt"
        same = out.read_bytes() == mac.read_bytes()
        status.data["replay"][cfg] = {"sha256": assets.sha256_file(out), "identical_to_mac": same,
                                      "seconds": round(time.time() - t0, 1)}
        status.save()
        if not same:
            raise RuntimeError(f"{cfg} replay on Kaggle differs from the Mac replay: not pulling any data")

    # 4. pull the code config's files ----------------------------------------------------------------------
    status.phase("pull")
    samples = (LISTS / "code_config_samples.txt").read_text().split()
    names = zipfetch.files_for_samples(samples)
    stats = zipfetch.pull(names, SYNTH, index, workers=16)
    stats["mb_per_s"] = round(stats["bytes"] / 1e6 / stats["seconds"], 1)
    stats["files_per_s"] = round(stats["fetched"] / stats["seconds"], 2)
    stats.pop("failed")
    status.data["pull"] = stats
    counts = {d: len(list((SYNTH / d).glob("*.png"))) for d in ("train/ok", "train/bad", "ground_truth/bad")}
    expected = {"train/ok": sum("/ok/" in s for s in samples), "train/bad": sum("/bad/" in s for s in samples)}
    expected["ground_truth/bad"] = expected["train/bad"]
    if counts != expected:
        raise RuntimeError(f"file counts {counts} != expected {expected}")
    status.data["counts"] = counts

    # 5. manifest ------------------------------------------------------------------------------------------
    status.phase("manifest")
    (WORK / "SAMPLE_MANIFEST.json").write_text(json.dumps({
        "kind": "anomalyvfm-repro-sample", "repo_commit": code["repo_commit"], "zip_url": zipfetch.ZIP_URL,
        "data_root": "synth", "config": "code", "lists": status.data["replay"], "counts": counts, "pull": stats,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1) + "\n")
    shutil.rmtree(TMP)
    status.data["ok"] = True
    status.phase("done")
except Exception as e:  # noqa: BLE001  (recorded, then the notebook ends normally so every log is kept)
    status.data["error"] = f"{type(e).__name__}: {e}"
    status.data["traceback"] = traceback.format_exc()
    print(status.data["traceback"], flush=True)
finally:
    status.save()
    print(json.dumps({k: status.data.get(k) for k in ("ok", "phase", "error", "elapsed_s")}), flush=True)
