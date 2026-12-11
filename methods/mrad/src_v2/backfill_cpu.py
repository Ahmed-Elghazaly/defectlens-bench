"""Sec. 4.3 Score-Artifact Completeness & Provenance Validator + 0-GPU Image-Metric Backfill Engine.

Features:
  - Deep discovery (max_depth=8) of attached Kaggle/Colab artifacts
  - Latest-committed-version SHA-256 verification (flags VERSION_MISMATCH_REJECTED, never silent reuse)
  - Reverse VisA UNTRACEABLE -> FILLED_VERIFIED resolution when verified .meta.json / eval_config.json match
  - Strict Sec. 4.3 scores.json completeness checks before backfilling 6 image metrics
  - Explicitly refuses pixel-metric backfill from incomplete/strided .npz map folders
  - Opt-in exploratory F5 k-fusion sweep ONLY when run_diagnostics=True (default False)
  - Python 3.11-3.13 compatible syntax only
"""

from __future__ import annotations

import datetime
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src_v2.datasets.adapters import get_adapter
from src_v2.env_utils import (
    CLIP_SHA256,
    KNOWN_RUN_B_VISA_SHAS,
    PINNED_COMMIT,
    atomic_json_dump,
    atomic_write_text,
    sha256_file,
)
from src_v2.unified_metrics import (
    ALL_14_METRICS,
    IMAGE_METRICS,
    aggregate_macro_metrics,
    compute_image_metrics_dict,
)

_ARTIFACT_WALK_PRUNE_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    "maps",
    "raw_data",
    "raw_data_v2",
    "work_data_v2",
    "node_modules",
    "clip_ckpt",
    "MVTEC",
    "VISA",
    "MPDD",
    "BTAD",
    "DTD_SYNTHETIC",
    "KSDD2",
})


def _walk_bounded_artifacts(search_roots: Sequence[str], max_depth: int = 8):
    visited_real = set()
    prune = _ARTIFACT_WALK_PRUNE_DIRS
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        base_depth = root.rstrip("/\\").count(os.sep)
        for dp, dns, fns in os.walk(root, followlinks=True):
            real_dp = os.path.realpath(dp)
            if real_dp in visited_real:
                dns[:] = []
                continue
            visited_real.add(real_dp)
            depth = dp.count(os.sep) - base_depth
            dns[:] = [d for d in sorted(dns) if d not in prune]
            if depth >= max_depth:
                dns[:] = []
            yield dp, dns, fns


def reconcile_attached_artifacts(
    search_roots: Sequence[str],
    *,
    expected_run_b_visa_shas: Optional[Dict[str, str]] = None,
    max_depth: int = 8,
) -> Dict[str, Any]:
    """Discover attached checkpoints, banks, manifests, and eval dirs, verifying SHA-256 hashes."""
    expected_shas = dict(KNOWN_RUN_B_VISA_SHAS if expected_run_b_visa_shas is None else expected_run_b_visa_shas)
    report: Dict[str, Any] = {
        "discovered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "search_roots": list(search_roots),
        "checkpoints": [],
        "memory_banks": [],
        "eval_dirs": [],
        "manifests": [],
        "version_mismatches": [],
        "reverse_visa_provenance": {"status": "UNTRACEABLE", "reasons": []},
    }

    ckpt_sha_by_variant_aux: Dict[Tuple[str, str, str], str] = {}
    rev_signals: Dict[str, Any] = {"ft_meta": False, "clip_meta": False, "mvtec_bank_ok": False, "rev_manifest": False}

    for dp, _, fns in _walk_bounded_artifacts(search_roots, max_depth=max_depth):
        # 1. Manifests
        if "run_manifest.json" in fns:
            mp = os.path.join(dp, "run_manifest.json")
            try:
                mdata = json.load(open(mp, "r", encoding="utf-8"))
                exp_tag = str(mdata.get("exp_tag", ""))
                if "rev_mvtec_to_visa" in exp_tag or str(mdata.get("config", {}).get("AUX")) == "mvtec":
                    rev_signals["rev_manifest"] = True
                report["manifests"].append({"path": mp, "exp_tag": exp_tag, "sha256": sha256_file(mp)})
            except Exception as e:
                report["manifests"].append({"path": mp, "error": repr(e)})

        # 2. Memory banks (counts_<aux>.json + .pt)
        for fn in sorted(fns):
            if fn.startswith("counts_") and fn.endswith(".json"):
                aux = fn[len("counts_") : -len(".json")]
                cnt_p = os.path.join(dp, fn)
                img_p = os.path.join(dp, f"cache_model_{aux}.pt")
                pat_p = os.path.join(dp, f"cache_patch_model_{aux}.pt")
                entry: Dict[str, Any] = {"aux_dataset": aux, "counts_path": cnt_p, "status": "VERIFIED"}
                try:
                    cmeta = json.load(open(cnt_p, "r", encoding="utf-8"))
                    if os.path.isfile(img_p) and os.path.isfile(pat_p):
                        got_img = sha256_file(img_p)
                        got_pat = sha256_file(pat_p)
                        exp_img = cmeta.get("image_bank", {}).get("sha256")
                        exp_pat = cmeta.get("patch_bank", {}).get("sha256")
                        if got_img != exp_img or got_pat != exp_pat:
                            entry["status"] = "VERSION_MISMATCH_REJECTED"
                            entry["reason"] = "Bank .pt SHA-256 != counts json"
                            report["version_mismatches"].append(dict(entry))
                        elif aux == "visa" and (
                            got_img != expected_shas.get("cache_model_visa.pt")
                            or got_pat != expected_shas.get("cache_patch_model_visa.pt")
                        ):
                            entry["status"] = "VERSION_MISMATCH_REJECTED"
                            entry["reason"] = "VisA bank SHA-256 != Run B baseline"
                            entry["got_shas"] = {"img": got_img, "pat": got_pat}
                            report["version_mismatches"].append(dict(entry))
                        else:
                            entry["image_bank_sha256"] = got_img
                            entry["patch_bank_sha256"] = got_pat
                            if aux == "mvtec":
                                rev_signals["mvtec_bank_ok"] = True
                    else:
                        entry["status"] = "METADATA_ONLY_NO_PT"
                except Exception as e:
                    entry["status"] = "ERROR"
                    entry["reason"] = repr(e)
                report["memory_banks"].append(entry)

        # 3. Checkpoints + .meta.json
        for fn in sorted(fns):
            if fn.endswith(".meta.json") and (fn.startswith("mrad_ft_") or fn.startswith("mrad_clip_")):
                meta_p = os.path.join(dp, fn)
                stem = fn[: -len(".meta.json")]
                pth_p = os.path.join(dp, stem + ".pth")
                mentry: Dict[str, Any] = {"meta_path": meta_p, "pth_path": pth_p if os.path.isfile(pth_p) else None}
                try:
                    mjson = json.load(open(meta_p, "r", encoding="utf-8"))
                    meta_block = mjson.get("meta", {})
                    ckpt_sha = str(mjson.get("checkpoint_sha256", ""))
                    mtype = str(meta_block.get("model_type", ""))
                    aux_ds = str(meta_block.get("aux_dataset", ""))
                    exp_tag = str(meta_block.get("exp_tag", ""))
                    mentry.update({"model_type": mtype, "aux_dataset": aux_ds, "exp_tag": exp_tag, "meta_sha256": ckpt_sha})

                    if os.path.isfile(pth_p):
                        actual_sha = sha256_file(pth_p)
                        mentry["actual_pth_sha256"] = actual_sha
                        if actual_sha != ckpt_sha:
                            mentry["status"] = "VERSION_MISMATCH_REJECTED"
                            mentry["reason"] = f".pth SHA {actual_sha[:12]} != .meta.json {ckpt_sha[:12]}"
                            report["version_mismatches"].append(dict(mentry))
                        elif aux_ds == "visa" and (stem + ".pth") in expected_shas and actual_sha != expected_shas[stem + ".pth"]:
                            mentry["status"] = "VERSION_MISMATCH_REJECTED"
                            mentry["reason"] = f"VisA {stem}.pth SHA {actual_sha[:12]} != Run B {expected_shas[stem + '.pth'][:12]}"
                            report["version_mismatches"].append(dict(mentry))
                        else:
                            mentry["status"] = "VERIFIED"
                            ckpt_sha_by_variant_aux[(exp_tag, mtype, aux_ds)] = actual_sha
                            if aux_ds == "mvtec" and mtype == "mrad-ft":
                                rev_signals["ft_meta"] = True
                            if aux_ds == "mvtec" and mtype == "mrad-clip":
                                rev_signals["clip_meta"] = True
                    else:
                        mentry["status"] = "METADATA_ONLY"
                        if aux_ds == "mvtec" and mtype == "mrad-ft" and ckpt_sha:
                            rev_signals["ft_meta"] = True
                        if aux_ds == "mvtec" and mtype == "mrad-clip" and ckpt_sha:
                            rev_signals["clip_meta"] = True
                except Exception as e:
                    mentry["status"] = "ERROR"
                    mentry["reason"] = repr(e)
                report["checkpoints"].append(mentry)

        # 4. Evaluation directories containing scores.json or metrics.json
        if "scores.json" in fns and "metrics.json" in fns:
            report["eval_dirs"].append(dp)

    if rev_signals["ft_meta"] and rev_signals["clip_meta"]:
        report["reverse_visa_provenance"] = {
            "status": "VERIFIED_COMPLETE" if rev_signals["rev_manifest"] else "PARTIAL_META_VERIFIED",
            "signals": rev_signals,
        }
    else:
        missing = [k for k, v in rev_signals.items() if not v]
        report["reverse_visa_provenance"] = {
            "status": "UNTRACEABLE",
            "signals": rev_signals,
            "reasons": [f"Missing reverse artifacts: {missing}"],
        }
    return report


def verify_scores_json_completeness(
    eval_dir: str,
    *,
    expected_category_counts: Optional[Dict[str, int]] = None,
    expected_k: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify Sec. 4.3 completeness & provenance before allowing 0-GPU metric backfill."""
    metrics_p = os.path.join(eval_dir, "metrics.json")
    cfg_p = os.path.join(eval_dir, "eval_config.json")
    scores_p = os.path.join(eval_dir, "scores.json")

    for req_p in (metrics_p, cfg_p, scores_p):
        if not os.path.isfile(req_p) or os.path.getsize(req_p) == 0:
            return {"status": "REJECTED_INCOMPLETE", "eval_dir": eval_dir, "reason": f"Missing or empty {os.path.basename(req_p)}"}

    try:
        metrics_json = json.load(open(metrics_p, "r", encoding="utf-8"))
        cfg_json = json.load(open(cfg_p, "r", encoding="utf-8"))
        scores_list = json.load(open(scores_p, "r", encoding="utf-8"))
    except Exception as e:
        return {"status": "REJECTED_CORRUPT", "eval_dir": eval_dir, "reason": f"JSON parse error: {e!r}"}

    if not isinstance(scores_list, list) or len(scores_list) == 0:
        return {"status": "REJECTED_INCOMPLETE", "eval_dir": eval_dir, "reason": "scores.json is empty or not a list"}

    dataset_name = str(metrics_json.get("dataset", "")).lower()
    variant = str(metrics_json.get("model_type", "")).lower()
    k_val = float(cfg_json.get("k", 0.5))
    if expected_k is not None and abs(k_val - float(expected_k)) > 1e-9:
        return {"status": "REJECTED_CONFIG_MISMATCH", "eval_dir": eval_dir, "reason": f"k={k_val} != expected {expected_k}"}

    if cfg_json.get("dataset") != metrics_json.get("dataset") or cfg_json.get("model_type") != metrics_json.get("model_type"):
        return {"status": "REJECTED_PROVENANCE_MISMATCH", "eval_dir": eval_dir, "reason": "dataset/model_type mismatch between metrics.json and eval_config.json"}
    if variant != "mrad-tf" and not metrics_json.get("checkpoint_sha256"):
        return {"status": "REJECTED_UNTRACEABLE", "eval_dir": eval_dir, "reason": "missing checkpoint_sha256"}
    if cfg_json.get("checkpoint_sha256") != metrics_json.get("checkpoint_sha256"):
        return {"status": "REJECTED_PROVENANCE_MISMATCH", "eval_dir": eval_dir, "reason": "checkpoint_sha256 mismatch"}

    # Sample uniqueness, finite values, fusion check
    seen_gidx = set()
    seen_paths = set()
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    n_norm = 0
    n_anom = 0

    for row in scores_list:
        gidx = row.get("global_idx")
        cls = str(row.get("cls", ""))
        ipath = str(row.get("img_path", ""))
        lbl = int(row.get("label", -1))
        sc = float(row.get("score", float("nan")))
        if lbl not in (0, 1) or not cls or not ipath:
            return {"status": "REJECTED_CORRUPT", "eval_dir": eval_dir, "reason": f"Malformed sample record: {row}"}
        if not math.isfinite(sc):
            return {"status": "REJECTED_NON_FINITE", "eval_dir": eval_dir, "reason": f"Non-finite score at {ipath}"}
        if gidx is not None:
            if gidx in seen_gidx:
                return {"status": "REJECTED_DUPLICATE", "eval_dir": eval_dir, "reason": f"Duplicate global_idx {gidx}"}
            seen_gidx.add(gidx)
        path_key = (cls, ipath)
        if path_key in seen_paths:
            return {"status": "REJECTED_DUPLICATE", "eval_dir": eval_dir, "reason": f"Duplicate sample path {path_key}"}
        seen_paths.add(path_key)

        if "y_cls" in row and "topk_mean" in row:
            yc = float(row["y_cls"])
            tk = float(row["topk_mean"])
            if not (math.isfinite(yc) and math.isfinite(tk)):
                return {"status": "REJECTED_NON_FINITE", "eval_dir": eval_dir, "reason": f"Non-finite y_cls/topk_mean at {ipath}"}
            expected_sc = (1.0 - k_val) * tk + k_val * yc
            if abs(expected_sc - sc) > 1e-4:
                return {"status": "REJECTED_FORMULA_MISMATCH", "eval_dir": eval_dir, "reason": f"Fused score mismatch at {ipath}: {sc} vs {expected_sc}"}

        if lbl == 0:
            n_norm += 1
        else:
            n_anom += 1
        by_cat.setdefault(cls, []).append(row)

    # Verify category counts
    per_cat_metrics = metrics_json.get("per_category", {})
    exp_counts = expected_category_counts
    if exp_counts is not None:
        got_counts = {c: len(v) for c, v in by_cat.items()}
        if got_counts != exp_counts:
            return {
                "status": "REJECTED_INCOMPLETE",
                "eval_dir": eval_dir,
                "reason": f"Category counts mismatch: got={got_counts} vs expected={exp_counts}",
            }
    elif isinstance(per_cat_metrics, dict) and per_cat_metrics:
        if set(by_cat.keys()) != set(per_cat_metrics.keys()):
            return {
                "status": "REJECTED_INCOMPLETE",
                "eval_dir": eval_dir,
                "reason": f"Categories in scores.json {sorted(by_cat.keys())} != metrics.json {sorted(per_cat_metrics.keys())}",
            }

    # Verify dataset split count parity against Paper Table 3 without rejecting differing valid splits
    split_note = ""
    paper_comparable = True
    try:
        ad = get_adapter(dataset_name)
        if ad.descriptor.expected_test_counts is not None:
            if (n_norm, n_anom) != ad.descriptor.expected_test_counts:
                paper_comparable = False
                split_note = f"team split, not paper-comparable (got=({n_norm},{n_anom}), paper={ad.descriptor.expected_test_counts})"
    except KeyError:
        pass

    # Compute full 6 image metrics macro + verify I-AUROC / I-AP against metrics.json['mean']
    per_cat_image: Dict[str, Dict[str, Any]] = {}
    all_labels: List[int] = []
    all_scores: List[float] = []
    for cls, recs in sorted(by_cat.items()):
        ys = [int(r["label"]) for r in recs]
        ps = [float(r["score"]) for r in recs]
        all_labels.extend(ys)
        all_scores.extend(ps)
        im_d = compute_image_metrics_dict(ys, ps)
        per_cat_image[cls] = {"n_images": len(recs), "metrics": im_d}

    mean_img, std_img = aggregate_macro_metrics(
        per_cat_image,
        has_image_labels=(n_norm > 0 and n_anom > 0),
        has_pixel_masks=False,
    )
    pooled_img = compute_image_metrics_dict(all_labels, all_scores)

    saved_mean = metrics_json.get("mean", {})
    if isinstance(saved_mean.get("I-AUROC"), (int, float)) and isinstance(mean_img.get("Image AUROC"), (int, float)):
        if abs(float(saved_mean["I-AUROC"]) - float(mean_img["Image AUROC"])) > 0.02:
            return {
                "status": "REJECTED_SCORE_MISMATCH",
                "eval_dir": eval_dir,
                "reason": f"Recomputed I-AUROC {mean_img['Image AUROC']:.4f} != metrics.json {saved_mean['I-AUROC']}",
            }
    if isinstance(saved_mean.get("I-AP"), (int, float)) and isinstance(mean_img.get("Image AP"), (int, float)):
        if abs(float(saved_mean["I-AP"]) - float(mean_img["Image AP"])) > 0.02:
            return {
                "status": "REJECTED_SCORE_MISMATCH",
                "eval_dir": eval_dir,
                "reason": f"Recomputed I-AP {mean_img['Image AP']:.4f} != metrics.json {saved_mean['I-AP']}",
            }

    # Check pixel map completeness (Sec. 4.3 forbids pixel backfill from strided/incomplete maps!)
    maps_dir = os.path.join(eval_dir, "maps")
    n_maps = len([f for f in os.listdir(maps_dir) if f.endswith(".npz")]) if os.path.isdir(maps_dir) else 0
    pixel_backfill_allowed = (n_maps == len(scores_list)) and (len(scores_list) > 0)
    pixel_reason = (
        "complete 100% map coverage"
        if pixel_backfill_allowed
        else f"incomplete/strided pixel maps ({n_maps}/{len(scores_list)}) — Sec. 4.3 prohibits backfilling pixel metrics"
    )

    return {
        "status": "VERIFIED_COMPLETE",
        "eval_dir": eval_dir,
        "dataset": dataset_name,
        "variant": variant,
        "exp_tag": metrics_json.get("exp_tag"),
        "k": k_val,
        "checkpoint_sha256": metrics_json.get("checkpoint_sha256"),
        "scores_sha256": sha256_file(scores_p),
        "metrics_sha256": sha256_file(metrics_p),
        "n_samples": len(scores_list),
        "n_normal": n_norm,
        "n_anomaly": n_anom,
        "paper_comparable": paper_comparable,
        "comparability_note": split_note,
        "image_metrics_macro": {m: mean_img[m] for m in IMAGE_METRICS},
        "image_metrics_std": {m: std_img[m] for m in IMAGE_METRICS},
        "image_metrics_pooled": pooled_img,
        "pixel_maps_present": n_maps,
        "pixel_backfill_allowed": pixel_backfill_allowed,
        "pixel_backfill_reason": pixel_reason,
    }


def run_exploratory_f5_k_sweep(scores_json_path: str) -> Dict[str, Any]:
    """Exploratory, test-informed fusion weight k sweep on saved (y_cls, topk_mean)."""
    rows = json.load(open(scores_json_path, "r", encoding="utf-8"))
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if "y_cls" not in r or "topk_mean" not in r:
            raise ValueError("scores.json lacks y_cls or topk_mean required for exploratory F5 k sweep")
        by_cat.setdefault(str(r["cls"]), []).append(r)

    sweep: List[Dict[str, Any]] = []
    for ki in range(11):
        k_val = round(ki * 0.1, 1)
        per_cat: Dict[str, Dict[str, Any]] = {}
        for cls, recs in sorted(by_cat.items()):
            ys = [int(r["label"]) for r in recs]
            ps = [(1.0 - k_val) * float(r["topk_mean"]) + k_val * float(r["y_cls"]) for r in recs]
            per_cat[cls] = {"metrics": compute_image_metrics_dict(ys, ps)}
        mean_d, _ = aggregate_macro_metrics(per_cat, has_image_labels=True, has_pixel_masks=False)
        sweep.append({
            "k": k_val,
            "Image AUROC": mean_d["Image AUROC"],
            "Image AP": mean_d["Image AP"],
            "Image F1-max": mean_d["Image F1-max"],
        })
    return {
        "classification": "exploratory, test-informed",
        "scores_json": scores_json_path,
        "k_sweep": sweep,
    }


_VARIANT_TO_KEY = {
    "MRAD-TF": "mrad-tf",
    "MRAD-FT": "mrad-ft",
    "MRAD-CLIP": "mrad-clip",
}


def run_cpu_backfill_pipeline(
    search_roots: Sequence[str],
    output_dir: str,
    table_fill_csv_in: Optional[str] = None,
    *,
    run_diagnostics: bool = False,
    expected_k: Optional[float] = 0.5,
    max_depth: int = 8,
) -> Dict[str, Any]:
    """Run complete 0-GPU artifact verification, Sec. 4.3 image backfill, and matrix export."""
    os.makedirs(output_dir, exist_ok=True)
    reconciliation = reconcile_attached_artifacts(search_roots, max_depth=max_depth)

    verified_backfills: Dict[Tuple[str, str], Dict[str, Any]] = {}
    rejected_evals: List[Dict[str, Any]] = []
    exploratory_f5: List[Dict[str, Any]] = []

    for ev_dir in reconciliation["eval_dirs"]:
        vrep = verify_scores_json_completeness(ev_dir, expected_k=expected_k)
        if vrep["status"] == "VERIFIED_COMPLETE":
            verified_backfills[(vrep["dataset"], vrep["variant"])] = vrep
            if run_diagnostics and vrep["dataset"] == "visa" and vrep["variant"] == "mrad-tf":
                exploratory_f5.append(run_exploratory_f5_k_sweep(os.path.join(ev_dir, "scores.json")))
        else:
            rejected_evals.append(vrep)

    updated_cells = 0
    backfilled_csv_out = None
    if table_fill_csv_in and os.path.isfile(table_fill_csv_in):
        df = pd.read_csv(table_fill_csv_in, dtype=str, keep_default_na=False)
        rev_status = reconciliation["reverse_visa_provenance"]["status"]
        for idx, row in df.iterrows():
            ds_id = str(row["dataset_id"]).lower()
            v_key = _VARIANT_TO_KEY.get(str(row["variant"]), "")
            metric_name = str(row["metric"])
            cur_status = str(row["status"])

            # Resolve Reverse VisA UNTRACEABLE if metadata verified from attached session
            if ds_id == "visa" and v_key in ("mrad-ft", "mrad-clip") and cur_status == "UNTRACEABLE":
                if rev_status == "VERIFIED_COMPLETE":
                    df.at[idx, "status"] = "FILLED_VERIFIED"
                    df.at[idx, "notes"] = str(row.get("notes", "")) + " | Reverse metadata SHA-256 verified in CPU backfill."
                    updated_cells += 1

            match = verified_backfills.get((ds_id, v_key))
            if match and metric_name in IMAGE_METRICS and str(row["status"]) not in ("FILLED_VERIFIED",):
                val = match["image_metrics_macro"].get(metric_name)
                if isinstance(val, (int, float)):
                    df.at[idx, "verified_local_value"] = str(round(float(val), 4))
                    df.at[idx, "status"] = "FILLED_FROM_ARTIFACT (CPU)"
                    df.at[idx, "source_artifact"] = os.path.join(match["eval_dir"], "scores.json").replace("\\", "/")
                    df.at[idx, "source_sha256"] = str(match["scores_sha256"])
                    df.at[idx, "cpu_backfill_vs_gpu_needed"] = "CPU_BACKFILLED_VERIFIED"
                    if not match["paper_comparable"] and match["comparability_note"]:
                        df.at[idx, "notes"] = str(row.get("notes", "")) + " | " + str(match["comparability_note"])
                    updated_cells += 1

        backfilled_csv_out = os.path.join(output_dir, "TABLE_FILL_MATRIX_BACKFILLED.csv")
        atomic_write_text(backfilled_csv_out, df.to_csv(index=False))

    out_report = {
        "schema_version": "mrad_backfill_report_v2",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "gpu_hours_used": 0.0,
        "reconciliation": reconciliation,
        "verified_evals_count": len(verified_backfills),
        "verified_evals": list(verified_backfills.values()),
        "rejected_evals_count": len(rejected_evals),
        "rejected_evals": rejected_evals,
        "table_cells_updated": updated_cells,
        "backfilled_csv_path": backfilled_csv_out,
        "run_diagnostics": bool(run_diagnostics),
        "exploratory_f5_k_sweeps": exploratory_f5,
    }
    report_path = os.path.join(output_dir, "BACKFILL_PROVENANCE_REPORT.json")
    atomic_json_dump(report_path, out_report)
    out_report["report_path"] = report_path
    return out_report
