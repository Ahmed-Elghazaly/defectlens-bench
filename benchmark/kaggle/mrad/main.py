"""MRAD under the benchmark protocol (Kaggle, 2 x T4, internet on for the locked venv and the stage-3 weights).

What it runs, with MRAD's own code (methods/mrad/KAGGLE_READY_V2/mrad_v2_bundles.json: src_v2 + the pinned upstream
MRAD tree, unpacked and patched exactly as its notebooks do) and its own evaluators:
  - stage 1 (paper-exact models, seed 111): heads TF / FT / CLIP via src_v2.eval_all_heads.evaluate_dataset_shared_heads
    on the 14 of our 17 sets that have masks (HeadCT, BrainMRI, Br35H are image-only: a re-run there would only repeat
    the recorded image scores of the same checkpoints, so they are not re-run; Liver CT is not among our copies);
    models trained on VisA for every set except VisA (trained on MVTec AD), as MRAD's adapters say. Checkpoints and
    memory banks: the public outputs of Kaggle ahmed03aymann/mrad-baseline-gpu (VisA) and
    ahmed03aymann/mrad-reverse-visa-gpu (MVTec AD).
  - stage 3 (improved FT+ / CLIP+, inference as recorded: k 0.5, horizontal-flip TTA, top 1 %) via
    src_v2.phase2_eval_and_heatmaps.evaluate_dataset_phase2 on the 8 industrial sets; weights and official memory
    banks from Hugging Face Ahmed03Ayman/mrad-clip-v2.
Every checkpoint's SHA-256 must equal the one MRAD's stage-2 / stage-3 records name; CLIP is AdaptCLIP's verified copy
with MRAD's expected SHA-256. Test images: the canonical test sets (benchmark/kaggle/common.py), fed to MRAD's dataset
class as its meta.json. A wrapper around MRAD's category hand-off (BoundedAsyncCategoryEvaluator.submit_category)
saves each category's scores and maps (518 px -> 256 px, metric-neutral float16), then hands MRAD's own evaluator the
scores only: its pixel metrics would use the empty masks of our meta.json (the benchmark scores pixels on the
canonical masks), and they run on the CPU behind a bounded queue that holds the GPU loop: MRAD's recorded runs took
2.5-4 s per image on mask datasets against about 0.7 s on image-only ones. The saved files are scored by the shared
evaluator.
Outputs (/kaggle/working/mrad/): per_class.csv, summary.csv, RUN.json, maps/, mrad_outputs/ (MRAD's own metric files,
image metrics only: a parity check against the recorded stage-2 / stage-3 numbers).
"""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
OUT = WORK / "mrad"
MRAD_ROOT = Path("/tmp/mrad_work")
COMPACT = Path("/tmp/compact")
HF_DIR = Path("/tmp/hf_mrad_v2")
EXPECT = {  # checkpoint SHA-256 recorded by MRAD (stage 2 / stage 3 *_completion.json)
    ("stage1", "visa"): {"mrad-ft": "d4ec5c080f0488e43c4359d9787ef55f1be00a38579e774d6cfd86d0cfd1cb18",
                         "mrad-clip": "b9f9487d3acb187a5d16c89a87c25535aab0b526e6040d1c17476fd9b71c17db"},
    ("stage1", "mvtec"): {"mrad-ft": "ab65cdcf776434d9ddf72a1ae12351c9552d4aa6cf7591072d64e7640707f47b",
                          "mrad-clip": "4556f014aba09324c377a94aae6203e88a7da8c96d77e22f810ba23e0f3c8b1f"},
    ("stage3", "visa"): {"mrad-ft": "f0cefd04c1e65112038027957a4896e94508109e5701ddf03fd02ae76a556f43",
                         "mrad-clip": "31802729f4fb7ad490c2e980fabdb20990ea3c8e098d10747d845d312a06fabd"},
    ("stage3", "mvtec"): {"mrad-ft": "67f9325ebc0950d47e25f0f6be1a467b6cd7652ccf0b7e731f63709a9311cf4c",
                          "mrad-clip": "67c48d1a8c5b8bda6f22133ff301d7d469d6591e19378554dac6d74d7f418710"},
}
STAGE3_CONFIG = {"k": 0.5, "top_m": None, "use_hflip_tta": True, "top_percentiles": [0.01], "percentile_weights": [1.0]}
STAGE3_SETS = ["mvtec", "visa", "mpdd", "btad", "dtd_synthetic", "ksdd", "ksdd2", "dagm"]
MRAD_NAME = {"ksdd": "sdd"}  # canonical -> MRAD's dataset name (where they differ)
ONLY: set[str] | None = None  # canonical datasets to run (None = all); the gap-filling runs set it
STAGE1 = True  # score the stage-1 heads (a gap run may score stage 3 only)
FT_SEEDS = ("s111",)  # stage-3 FT+ training seeds to score: MRAD trained s111 / s222 / s333, evaluated s111 only;
#                       s111 runs both heads (variant stage3-<head>-plus-rerun), the others FT+ alone (CLIP+ has one
#                       seed) as variant stage3-ft-plus-<seed>
EXPECT_FT = {  # FT+ checkpoints of the other seeds: SHA-256 in MRAD's consolidated_phase2_manifest.json
    ("visa", "s222"): "b4e708f3e7a2c9121cf2b4ec8c8864421a5831516ee7990ae1ba3ac4783b3aaf",
    ("visa", "s333"): "e3b94a06eab7dc3ab9deda3462babd1053a87e26dcf6de163a3a105c91d8c073",
    ("mvtec", "s222"): "2aa9cfb1a0af65926406ae697c4c8872b5d0ffbf28947f53fafb4e9339207501",
    ("mvtec", "s333"): "005381906c613eb232e0f387336f3053278660e157ffe85c180e0d854d9d5629",
}
DD = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9, "learnabel_text_embedding_length": 4}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def aux_of(ds: str) -> str:
    return "mvtec" if ds == "visa" else "visa"


# ================================================================ main process: inputs, data, artifacts
def find_artifacts() -> dict:
    """Stage-1 checkpoints + banks from the two public MRAD notebook outputs, stage-3 from Hugging Face; checked."""
    arts: dict = {}
    tags = {"visa": "paper_exact_lr5e-4_bce_seed111", "mvtec": "paper_exact_lr5e-4_bce_seed111_rev_mvtec_to_visa"}
    for aux, tag in tags.items():
        bank = [p.parent for p in Path("/kaggle/input").rglob(f"cache_model_{aux}.pt")]
        if len(bank) != 1:
            raise RuntimeError(f"expected one stage-1 bank folder for aux={aux}, found {bank}")
        ck = {}
        for head, folder, fname in (("mrad-ft", f"mrad-ft_{aux}", "mrad_ft_final.pth"),
                                    ("mrad-clip", f"mrad-clip_{aux}", "mrad_clip_final.pth")):
            hits = [p for p in Path("/kaggle/input").rglob(fname)
                    if p.parent.name == folder and p.parent.parent.name == tag]
            if len(hits) != 1:
                raise RuntimeError(f"expected one {folder}/{fname} under {tag}, found {hits}")
            if sha256(hits[0]) != EXPECT[("stage1", aux)][head]:
                raise RuntimeError(f"{hits[0]} differs from the checkpoint MRAD's stage 2 used")
            ck[head] = str(hits[0])
        arts[("stage1", aux)] = {"bank_dir": str(bank[0]), "bank_prefix": aux, "ckpt": ck}
    from huggingface_hub import snapshot_download

    seeds = sorted({"s111", *FT_SEEDS})
    root = Path(snapshot_download("Ahmed03Ayman/mrad-clip-v2", local_dir=str(HF_DIR),
                                  allow_patterns=[*(f"final_ckpts/*/*_{s}/*.pth" for s in seeds),
                                                  "banks/official_banks/*/*"]))
    by_sha = {sha256(p): p for p in root.glob("final_ckpts/*/*/*.pth")}
    for aux in ("visa", "mvtec"):
        ck = {}
        for head in ("mrad-ft", "mrad-clip"):
            want = EXPECT[("stage3", aux)][head]
            if want not in by_sha:
                raise RuntimeError(f"no stage-3 {head} checkpoint with the recorded SHA-256 for aux={aux}")
            ck[head] = str(by_sha[want])
        bank_dir = root / "banks" / "official_banks" / f"{aux}_full_official"
        arts[("stage3", aux)] = {"bank_dir": str(bank_dir), "bank_prefix": f"{aux}_full_official", "ckpt": ck}
        for seed in FT_SEEDS:
            if seed == "s111":
                continue
            want = EXPECT_FT[(aux, seed)]
            if want not in by_sha:
                raise RuntimeError(f"no stage-3 FT+ {seed} checkpoint with the recorded SHA-256 for aux={aux}")
            arts[(f"stage3_{seed}", aux)] = {"bank_dir": str(bank_dir), "bank_prefix": f"{aux}_full_official",
                                             "ckpt": {"mrad-ft": str(by_sha[want])}}
    status.data["artifacts"] = {f"{k[0]}/{k[1]}": {"ckpt": {h: sha256(Path(p)) for h, p in v["ckpt"].items()},
                                                    "banks": {n: sha256(Path(v["bank_dir"]) / n) for n in
                                                              (f"cache_model_{v['bank_prefix']}.pt",
                                                               f"cache_patch_model_{v['bank_prefix']}.pt")}}
                                for k, v in arts.items()}
    status.save()
    return {f"{k[0]}/{k[1]}": v for k, v in arts.items()}


def write_metas(prep: dict, data: Path) -> list[dict]:
    """One MRAD meta.json per dataset (canonical test images, canonical labels, the loader's ids as sample ids)."""
    from defectlens_bench.eval.protocol import DATASETS, canonical, norm_id
    from defectlens_bench.eval.score import load_testsets

    testsets = load_testsets(data / "testsets")
    jobs = []
    for name, classes in prep["tests"].items():
        meta: dict = {"test": {}}
        ds = None
        n = 0
        for cls, items in classes.items():
            ds, c = canonical(name, cls)
            canon = testsets[(ds, c)]
            ids = [norm_id(i, ds) for i, _ in items]
            if sorted(ids) != sorted(canon) or len(set(ids)) != len(ids):
                raise RuntimeError(f"{ds}/{c}: the loader's images are not the canonical test set")
            meta["test"][cls] = [{"img_path": f, "mask_path": "", "cls_name": cls, "anomaly": canon[norm_id(i, ds)],
                                  "specie_name": "", "sample_id": i} for i, f in items]
            n += len(items)
        root = MRAD_ROOT / "work_data" / ds
        root.mkdir(parents=True, exist_ok=True)
        (root / "meta.json").write_text(json.dumps(meta))
        spec = DATASETS[ds]
        jobs.append({"ds": ds, "loader": name, "root": str(root), "n": n, "has_masks": spec.has_masks,
                     "has_normal": spec.has_normal_test, "stage3": ds in STAGE3_SETS})
    return jobs


def main() -> None:
    for d in (LOGS, OUT):
        d.mkdir(parents=True, exist_ok=True)
    code = single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                   if (p.parent / "defectlens_bench").is_dir()], "eval-code bundle")
    man = json.loads((code / "MANIFEST.json").read_text())
    bad = [f for f, h in man["files"].items() if sha256(code / f) != h]
    if bad:
        raise RuntimeError(f"eval-code bundle differs from its manifest: {bad}")
    sys.path.insert(0, str(code))
    data = code / "benchmark_data"
    sys.path.insert(0, str(data))
    import kaggle_common

    masks = single([p.parent for p in Path("/kaggle/input").rglob("MASKS_MANIFEST.json")], "canonical-mask store")
    status.data["eval_code_commit"] = man["commit"]
    prep = kaggle_common.setup(status, extract_d1=False)
    if ONLY and "liver_ct" in ONLY:
        kaggle_common.add_liver(prep, data)
    prep = kaggle_common.only(prep, ONLY)
    status.phase("mrad_code")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "thop", "ftfy", "regex", "prettytable"],
                   check=True)  # what MRAD's notebooks install first
    unpack_mrad(data / "mrad_v2_bundles.json", Path(prep["clip"]))
    status.phase("artifacts")
    arts = find_artifacts()
    jobs = [j for j in write_metas(prep, data) if (STAGE1 and j["has_masks"]) or j["stage3"]]  # image-only: no
    status.data["flags"] = {"STAGE1": STAGE1, "FT_SEEDS": list(FT_SEEDS)}
    load, split = [0.0, 0.0], [[], []]
    for j in sorted(jobs, key=lambda j: -j["n"]):
        g = load.index(min(load))
        split[g].append(j)
        s3 = sum(4 if s == "s111" else 2 for s in FT_SEEDS) if j["stage3"] else 0  # 2 heads (or FT+) x 2 (flip)
        load[g] += j["n"] * (3 * STAGE1 + s3)  # stage 1: 3 heads
    status.record("jobs", {"datasets": len(jobs), "images": sum(j["n"] for j in jobs)})
    status.phase("gpu")
    procs = []
    gpus = [g for g in (0, 1) if split[g]]  # one job (the gap runs) needs one GPU; no idle worker
    for g in gpus:
        jp = MRAD_ROOT / f"jobs_gpu{g}.json"
        jp.write_text(json.dumps({"jobs": split[g], "arts": arts, "stage1": STAGE1, "ft_seeds": list(FT_SEEDS)}))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=f"{code}:{MRAD_ROOT}:{MRAD_ROOT / 'MRAD'}")
        log = open(LOGS / f"gpu{g}.log", "w")  # noqa: SIM115  (closed after the worker ends)
        procs.append((subprocess.Popen([sys.executable, __file__, "--worker", str(g), str(jp), str(code), str(data),
                                        str(masks)], env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = [p.wait() for p, _ in procs]
    for _, log in procs:
        log.close()
    if any(codes):
        raise RuntimeError(f"GPU workers exited with {codes} (see logs/gpu*.log)")
    status.phase("summary")
    from defectlens_bench.eval.score import ROW_FIELDS, SUMMARY_FIELDS, aggregate, write_csv

    rows = [json.loads(x) for g in gpus for x in (OUT / f"rows_gpu{g}.jsonl").read_text().splitlines()]
    missing = {j["ds"] for j in jobs} - {r["dataset"] for r in rows}
    if missing:
        raise RuntimeError(f"no result rows for {sorted(missing)}")
    want = expected_variants(jobs, STAGE1, FT_SEEDS)
    if {r["variant"] for r in rows} != want:  # the workers got STAGE1 / FT_SEEDS through the job files
        raise RuntimeError(f"variants {sorted({r['variant'] for r in rows})} differ from the flags' {sorted(want)}")
    write_csv(OUT / "per_class.csv", rows, [*ROW_FIELDS, "map_scale_log2"])
    write_csv(OUT / "summary.csv", aggregate(rows), SUMMARY_FIELDS)
    (OUT / "RUN.json").write_text(json.dumps({
        "eval_code_commit": man["commit"], "rows": len(rows), "datasets": len(jobs),
        "non_canonical_rows": sum(r["testset"] != "canonical" for r in rows),
        "mask_sources": sorted({r["mask_source"] for r in rows}), "artifacts": status.data["artifacts"],
        "wall_min": round((time.time() - T0) / 60, 1)}, indent=1))
    status.data["ok"] = True  # Status starts False; set only when every step finished
    status.phase("done")
    status.save()


def stage_runs(stage3: bool, stage1: bool, ft_seeds) -> list[tuple[str, str]]:
    """(artifact stage key, variant template with {head}) of one dataset: stage 1's heads if stage1; on the stage-3
    sets, s111's FT+ and CLIP+ ("stage3") and each other FT+ seed alone ("stage3_<seed>")."""
    runs = [("stage1", "stage1-models-{head}-rerun")] if stage1 else []
    if stage3:
        for s in ft_seeds:
            runs.append(("stage3", "stage3-{head}-plus-rerun") if s == "s111"
                        else (f"stage3_{s}", f"stage3-{{head}}-plus-{s}"))
    return runs


def expected_variants(jobs: list[dict], stage1: bool, ft_seeds) -> set[str]:
    """Every variant the workers must produce for these jobs (stage 1 runs on the sets with masks, stage 3 on its 8)."""
    heads = {"stage1": ("tf", "ft", "clip"), "stage3": ("ft", "clip")}
    out = set()
    for j in jobs:
        for stage, template in stage_runs(j["stage3"], stage1 and j["has_masks"], ft_seeds):
            out |= {template.format(head=h) for h in heads.get(stage, ("ft",))}
    return out


def unpack_mrad(bundle: Path, clip: Path) -> None:
    """MRAD's src_v2 + upstream tree from its bundle (as its notebooks' _unpack_bundle), patched for the CLIP path."""
    bundles = json.loads(bundle.read_text())
    for key in ("_EMBEDDED_SRC_V2_BUNDLE", "_EMBEDDED_REF_REPO_BUNDLE"):
        for rel, entry in bundles[key].items():
            raw = zlib.decompress(base64.b64decode(entry["zlib_b64"]))
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"MRAD bundle file {rel} fails its checksum")
            dst = MRAD_ROOT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
    sys.path[:0] = [str(MRAD_ROOT), str(MRAD_ROOT / "MRAD")]
    from src_v2.env_utils import CLIP_FILENAME, CLIP_SHA256, patch_ref_repo_copy, resolve_workspace

    ws = resolve_workspace(workspace_override=str(MRAD_ROOT)).ensure_dirs()
    dest = Path(ws.clip_dir) / CLIP_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(clip.read_bytes())
    if sha256(dest) != CLIP_SHA256:
        raise RuntimeError("CLIP weights differ from MRAD's expected SHA-256")
    status.data["mrad_patches"] = patch_ref_repo_copy(str(MRAD_ROOT / "MRAD"), ws.clip_dir)
    status.data["mrad_bundle_sha256"] = sha256(bundle)
    status.save()


def single(hits: list, what: str):
    if len(hits) != 1:
        raise RuntimeError(f"expected one {what}, found {hits}")
    return hits[0]


def make_submit(capture: dict, orig):
    """MRAD's category hand-off, wrapped: save the category's scores and maps in the compact format (518 px -> 256 px,
    antialiased bilinear, metric-neutral float16) to COMPACT/<variant>/<dataset>/0shot_seed0/<class>.npz, record the
    file in capture["files"], then call MRAD's own submit_category with the scores only (image metrics; see the module
    docstring for why its pixel metrics are skipped).
    capture: {"ids": {category: [image ids in MRAD's order]}, "ds": canonical dataset, "variant": name with {head},
    "files": list}, set by the caller before each evaluation."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from defectlens_bench.eval import compact

    def submit(self, *, head, category, gt_labels, pred_scores, gt_masks=None, anomaly_maps=None,
               has_pixel_masks=True, amaps_f64=None, **kw):
        ids = capture["ids"][category]
        if len(ids) != len(pred_scores) or len(ids) != len(gt_labels):
            raise RuntimeError(f"{category}: {len(pred_scores)} scores for {len(ids)} images")
        maps16 = scale = None
        if anomaly_maps is not None:
            x = torch.as_tensor(np.asarray(anomaly_maps, dtype=np.float32))[:, None]
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=x.shape[-1] > 256)
            maps16, scale = compact.to_float16(x[:, 0].numpy())
        variant = capture["variant"].format(head=head.split("-")[1])
        path = COMPACT / variant / capture["ds"] / "0shot_seed0" / f"{category.replace(' ', '_')}.npz"
        compact.save(path, ids, np.asarray(pred_scores, dtype=np.float64), np.asarray(gt_labels), maps16)
        capture["files"].append((path, variant, category, scale))
        return orig(self, head=head, category=category, gt_labels=gt_labels, pred_scores=pred_scores,
                    gt_masks=None, anomaly_maps=None, has_pixel_masks=False, amaps_f64=None, **kw)

    return submit


# ================================================================ GPU worker
def worker(gpu: int, jobs_path: Path, code: Path, data: Path, masks: Path) -> None:
    import torch

    sys.path[:0] = [str(code), str(MRAD_ROOT), str(MRAD_ROOT / "MRAD")]
    import AnomalyCLIP_lib
    from models.mlp import MLP, AnomalyMLP, Projector, average_neighbor
    from models.prompt_learner import AnomalyCLIP_PromptLearner
    from mrad import build_cache_model, build_patch_cache_model, compute_patch_socre, compute_socre
    from src_v2 import async_pro
    from src_v2.datasets.base import NormalizedAnomalyDatasetV2
    from src_v2.env_utils import torch_load_compat
    from src_v2.eval_all_heads import evaluate_dataset_shared_heads
    from src_v2.phase2_eval_and_heatmaps import evaluate_dataset_phase2
    from utils.transforms import get_transform

    from defectlens_bench.eval.score import MaskStore, load_testsets, score_file

    spec = json.loads(jobs_path.read_text())
    dev = "cuda:0"
    clip_model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=dev, design_details=DD)
    clip_model.visual.DAPM_replace(DPAM_layer=24)
    for p in clip_model.parameters():
        p.requires_grad_(False)
    clip_model.eval()
    repo_imports = {"MLP": MLP, "Projector": Projector, "AnomalyMLP": AnomalyMLP,
                    "AnomalyCLIP_PromptLearner": AnomalyCLIP_PromptLearner, "average_neighbor": average_neighbor,
                    "compute_socre": compute_socre, "compute_patch_socre": compute_patch_socre,
                    "get_similarity_map": AnomalyCLIP_lib.get_similarity_map,
                    "compute_similarity": AnomalyCLIP_lib.compute_similarity, "get_transform": get_transform}
    preprocess, target_transform = get_transform(type("_Args", (), {"image_size": 518})())
    contexts: dict = {}

    def context(key: str) -> dict:
        """Memory banks + FT / CLIP heads of one (stage, aux) pair, loaded as MRAD's notebooks load them."""
        if key in contexts:
            return contexts[key]
        a = spec["arts"][key]
        bd, pre = Path(a["bank_dir"]), a["bank_prefix"]
        ck, cv = build_cache_model(load_cache=True, clip_model=clip_model, train_loader_cache=None, device=dev,
                                   dir=str(bd / f"cache_model_{pre}.pt"))
        pk, pv = build_patch_cache_model(load_cache=True, clip_model=clip_model, train_loader_cache=None, device=dev,
                                         dir=str(bd / f"cache_patch_model_{pre}.pt"))
        p_ft = torch_load_compat(a["ckpt"]["mrad-ft"], map_location="cpu")
        ip, im = int(pk.shape[1]), int(ck.shape[1])
        ft_im = MLP(d_model=im).to(dev).eval()
        ft_im.load_state_dict(p_ft["image_proj"])
        ft_pt = Projector(ip, im, length=2).to(dev).eval()
        ft_pt.load_state_dict(p_ft["patch_proj"])
        if "mrad-clip" not in a["ckpt"]:  # an FT+ training seed alone (CLIP+ has one seed)
            contexts[key] = {"cache_tuple": (ck, cv, pk, pv), "ft": {"image_proj": ft_im, "patch_proj": ft_pt},
                             "shas": {"mrad-ft": sha256(Path(a["ckpt"]["mrad-ft"]))}}
            return contexts[key]
        p_cl = torch_load_compat(a["ckpt"]["mrad-clip"], map_location="cpu")
        cl_im = MLP(d_model=im).to(dev).eval()
        cl_im.load_state_dict(p_cl["image_proj"])
        cl_pt = Projector(ip, im, length=2).to(dev).eval()
        cl_pt.load_state_dict(p_cl["patch_proj"])
        cl_pl = AnomalyCLIP_PromptLearner(clip_model.to("cpu"), DD)
        cl_pl.load_state_dict(p_cl["prompt_learner"])
        cl_pl.to(dev).eval()
        cl_pp = AnomalyMLP(d_model=im).to(dev).eval()
        cl_pp.load_state_dict(p_cl["prompt_proj"])
        clip_model.to(dev)
        contexts[key] = {"cache_tuple": (ck, cv, pk, pv),
                         "ft": {"image_proj": ft_im, "patch_proj": ft_pt},
                         "clip": {"image_proj": cl_im, "patch_proj": cl_pt, "prompt_learner": cl_pl,
                                  "prompt_proj": cl_pp},
                         "shas": {h: sha256(Path(p)) for h, p in a["ckpt"].items()}}
        return contexts[key]

    capture: dict = {}
    submit = make_submit(capture, async_pro.BoundedAsyncCategoryEvaluator.submit_category)
    async_pro.BoundedAsyncCategoryEvaluator.submit_category = submit
    store, testsets = MaskStore(masks), load_testsets(data / "testsets")
    out_rows = OUT / f"rows_gpu{gpu}.jsonl"
    for job in spec["jobs"]:
        ds, name = job["ds"], MRAD_NAME.get(job["ds"], job["ds"])
        dataset = NormalizedAnomalyDatasetV2(job["root"], name, mode="test", transform=preprocess,
                                             target_transform=target_transform)
        ids_by_cat: dict = {}
        for rec in dataset.data_all:
            ids_by_cat.setdefault(rec["cls_name"], []).append(rec["sample_id"])
        audit = {"observed_has_image_labels": job["has_normal"], "observed_has_pixel_masks": job["has_masks"],
                 "paper_comparable": True, "comparability_note": "benchmark canonical test set",
                 "split_comparison_status": "BENCHMARK_CANONICAL", "aux_dataset": aux_of(ds),
                 "benchmark_tier": "BENCHMARK", "dataset_manifest_hash": sha256(Path(job["root"]) / "meta.json")}
        for stage, variant in stage_runs(job["stage3"], spec["stage1"], spec["ft_seeds"]):
            t0 = time.time()
            ctx = context(f"{stage}/{aux_of(ds)}")
            capture.update(ids=ids_by_cat, ds=ds, variant=variant, files=[])
            out_dir = str(OUT / "mrad_outputs" / stage / ds)
            if stage == "stage1":
                evaluate_dataset_shared_heads(
                    dataset_name=name, dataset=dataset, dataset_audit=audit, out_dir=out_dir, exp_tag="benchmark",
                    clip_model=clip_model, cache_tuple=ctx["cache_tuple"],
                    heads_modules={"mrad-tf": None, "mrad-ft": ctx["ft"], "mrad-clip": ctx["clip"]},
                    ckpt_shas={"mrad-tf": None, **ctx["shas"]}, repo_imports=repo_imports, image_size=518, sigma=4,
                    k=0.5, device=dev, verify_pro_canary=False)
            else:
                heads = {h: ctx[h.split("-")[1]] for h in ("mrad-ft", "mrad-clip") if h.split("-")[1] in ctx}
                evaluate_dataset_phase2(
                    dataset_name=name, dataset=dataset, dataset_audit=audit, out_dir=out_dir, exp_tag="benchmark",
                    clip_model=clip_model, cache_tuple=ctx["cache_tuple"], heads_modules=heads,
                    head_inference_configs={h: dict(STAGE3_CONFIG) for h in heads},
                    ckpt_shas=ctx["shas"], repo_imports=repo_imports, image_size=518, sigma=4, device=dev,
                    save_heatmap_pack=False)
            rows = []
            for path, var, category, scale in capture["files"]:
                note = f"MRAD's own code ({stage}); trained on {aux_of(ds)}; 518 px maps resized to 256 px"
                row = score_file(path, source="mrad", variant=var, dataset=job["loader"], cls=category, shots=0,
                                 seed="0", note=note, testsets=testsets, masks=store)
                row["map_scale_log2"] = scale
                dest = OUT / "maps" / path.relative_to(COMPACT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, dest)  # /tmp and /kaggle/working are different disks (os.replace fails: v1)
                row["file"] = str(dest.relative_to(OUT))
                rows.append(row)
            with open(out_rows, "a") as fh:
                for r in rows:
                    fh.write(json.dumps(r, default=float) + "\n")
            torch.cuda.empty_cache()
            print(f"[gpu{gpu}] {ds} {stage}: {job['n']} images, {len(rows)} class files, {time.time() - t0:.0f} s",
                  flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    else:
        src = single([p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
                      if "anomalyvfm-repro-code-bundle" in p.read_text()], "AnomalyVFM code bundle")
        sys.path.insert(0, str(src / "repo" / "src"))
        from anomalyvfm_repro import notebook as _nb

        status = _nb.Status(WORK)
        try:
            main()
        except Exception:
            status.data["error"] = traceback.format_exc()
            status.save()
            raise
