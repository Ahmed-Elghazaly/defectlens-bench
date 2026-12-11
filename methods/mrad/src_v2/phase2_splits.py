"""Phase 2 family-level held-out auxiliary splits, bank-isolation manifests, and pre-registered selection rules.

Key guarantees (MRAD_V2_MASTER_SPEC.md Sec. 5 Phase 2):
  1. Family-level held-out auxiliary validation splits with ZERO category/family leakage:
       - VisA-aux:  train on 8 categories (keeps macaroni1+macaroni2 unsplit), validate on pcb1..pcb4.
       - MVTec-aux: train on 10 object categories, validate on 5 texture categories (carpet, grid, leather, tile, wood).
  2. Strict disjointness assertions + SHA-256 provenance of every split & sample-ID list.
  3. Pre-registered 5-metric model-selection rule considering:
       Pixel AUROC, Image AUROC, Image AP, Continuous AUPRO @30%, and Official PRO @30% (MRAD grid).
     Never hides or excludes official PRO; logs failed, disqualified, and inconclusive runs alike.
  4. Frozen YAML configuration serialization + SHA-256 verification for final_ft_plus.yaml & final_clip_plus.yaml.

Python 3.11-3.13 compatible syntax only.
"""

from __future__ import annotations

import copy
import csv
import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src_v2.env_utils import atomic_json_dump, sha256_file

# Pre-declared Phase 2 industrial evaluation scope (Phase 1 medical benchmarks are locked as final)
PHASE2_INDUSTRIAL_TARGETS: Tuple[str, ...] = (
    "mpdd",
    "sdd",
    "btad",
    "ksdd2",
    "dtd_synthetic",
    "mvtec",
    "visa",
    "dagm",
)

PHASE2_INDUSTRIAL_BATCH_PROFILES: Dict[str, Tuple[str, ...]] = {
    "industrial_small": ("mpdd", "sdd", "btad"),
    "industrial_medium": ("ksdd2", "dtd_synthetic"),
    "industrial_large": ("mvtec", "visa"),
    "industrial_dagm": ("dagm",),
    "industrial_non_dagm": ("mpdd", "sdd", "btad", "ksdd2", "dtd_synthetic", "mvtec", "visa"),
    "all_industrial": PHASE2_INDUSTRIAL_TARGETS,
}

# Pre-declared family-level held-out auxiliary validation splits (ZERO family splitting!)
AUX_FAMILY_SPLITS: Dict[str, Dict[str, Any]] = {
    "visa": {
        "aux_dataset": "visa",
        "split_name": "visa_aux_8train_4pcb_val",
        "train_categories": (
            "candle",
            "capsules",
            "cashew",
            "chewinggum",
            "fryum",
            "macaroni1",
            "macaroni2",
            "pipe_fryum",
        ),
        "val_categories": (
            "pcb1",
            "pcb2",
            "pcb3",
            "pcb4",
        ),
        "rationale": (
            "Holds out the complete 4-class PCB family (pcb1..pcb4) for auxiliary validation while "
            "keeping macaroni1+macaroni2 together in auxiliary training so zero near-duplicate family "
            "leakage occurs."
        ),
    },
    "mvtec": {
        "aux_dataset": "mvtec",
        "split_name": "mvtec_aux_10obj_5tex_val",
        "train_categories": (
            "bottle",
            "cable",
            "capsule",
            "hazelnut",
            "metal_nut",
            "pill",
            "screw",
            "toothbrush",
            "transistor",
            "zipper",
        ),
        "val_categories": (
            "carpet",
            "grid",
            "leather",
            "tile",
            "wood",
        ),
        "rationale": (
            "Holds out the complete 5-class texture family (carpet, grid, leather, tile, wood) for "
            "auxiliary validation while training strictly on the 10 object categories."
        ),
    },
}

# Pre-registered 5 selection metrics (ALL reported for every candidate regardless of ranking)
SELECTION_METRICS: Tuple[str, ...] = (
    "Pixel AUROC",
    "Image AUROC",
    "Image AP",
    "AUPRO @30%",
    "PRO @30% (MRAD grid)",
)

NON_DEGRADATION_METRICS: Tuple[str, ...] = (
    "Pixel AUROC",
    "Image AUROC",
    "Image AP",
    "AUPRO @30%",
)

PRE_REGISTERED_SELECTION_RULE: Dict[str, Any] = {
    "schema_version": "mrad_phase2_selection_rule_v1",
    "metrics": list(SELECTION_METRICS),
    "guardrail_max_drop_core_pts": 0.50,
    "guardrail_max_drop_official_pro_pts": 2.00,
    "official_pro_grid_coverage_exemption_pct": 75.0,
    "min_meaningful_mean_gain_pts": 0.15,
    "ranking_formula": "mean((cand[m] - base[m]) for m in SELECTION_METRICS)",
    "tie_breakers": [
        "1. Higher (delta_Image_AUROC + delta_Pixel_AUROC)",
        "2. Higher delta_AUPRO_30",
        "3. Lower inference_cost_multiplier (1.0 preferred over 2.0 TTA)",
        "4. Fewer modified hyperparameters (simplicity / baseline preference when |mean_5_delta| < 0.15)",
    ],
    "reporting_mandate": (
        "Report ALL 5 metrics (including official PRO @30% MRAD grid) plus AUPRO @5% and F2 coverage "
        "diagnostics for every candidate run, including disqualified, failed, and inconclusive runs."
    ),
}


def _sha256_strings(items: Sequence[str]) -> str:
    h = hashlib.sha256()
    for s in sorted(str(x) for x in items):
        h.update((s + "\n").encode("utf-8"))
    return h.hexdigest()


def _absolutize_record_paths(rec: Dict[str, Any], base_work_dir: str) -> Dict[str, Any]:
    out = copy.deepcopy(rec)
    img_p = str(out.get("img_path", ""))
    if img_p and not os.path.isabs(img_p):
        out["img_path"] = os.path.abspath(os.path.join(base_work_dir, img_p))
    mask_p = str(out.get("mask_path", "") or "")
    if mask_p and not os.path.isabs(mask_p):
        out["mask_path"] = os.path.abspath(os.path.join(base_work_dir, mask_p))
    return out


def build_auxiliary_split_dirs(
    full_work_dir: str,
    aux_dataset: str,
    out_root: str,
    *,
    custom_split: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build strictly disjoint aux_train/ and aux_val/ work directories referencing full_work_dir images.

    Avoids copying raw gigabytes of images by writing absolute paths into aux_train/meta.json and
    aux_val/meta.json, while strictly asserting zero category overlap and zero sample_id overlap.
    """
    aux_key = str(aux_dataset).strip().lower()
    if custom_split is not None:
        split_spec = custom_split
    else:
        if aux_key not in AUX_FAMILY_SPLITS:
            raise ValueError(f"Unsupported aux_dataset for Phase 2 split: {aux_dataset!r}")
        split_spec = AUX_FAMILY_SPLITS[aux_key]

    meta_path = os.path.join(os.path.abspath(full_work_dir), "meta.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"Expected prepared meta.json in {full_work_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        full_meta = json.load(f)

    # In MRAD protocol, the labeled auxiliary split (containing both normal + anomaly + masks) is meta['test']
    test_map = full_meta.get("test", {})
    if not isinstance(test_map, dict) or not test_map:
        raise ValueError(f"Empty or missing 'test' split in {meta_path}")

    train_cats = list(split_spec["train_categories"])
    val_cats = list(split_spec["val_categories"])
    overlap_cats = sorted(set(train_cats).intersection(set(val_cats)))
    if overlap_cats:
        raise ValueError(f"Auxiliary split category overlap detected: {overlap_cats}")

    missing_cats = [c for c in (train_cats + val_cats) if c not in test_map]
    if missing_cats:
        raise ValueError(
            f"Missing expected categories for {aux_key} split in {meta_path}: {missing_cats} "
            f"(available={sorted(test_map.keys())})"
        )

    train_split_map: Dict[str, List[Dict[str, Any]]] = {}
    val_split_map: Dict[str, List[Dict[str, Any]]] = {}
    train_ids: List[str] = []
    val_ids: List[str] = []
    train_norm, train_anom = 0, 0
    val_norm, val_anom = 0, 0

    for c in train_cats:
        recs = [_absolutize_record_paths(r, full_work_dir) for r in test_map[c]]
        train_split_map[c] = recs
        for r in recs:
            sid = str(r.get("sample_id") or r["img_path"])
            train_ids.append(sid)
            if int(r["anomaly"]) == 0:
                train_norm += 1
            else:
                train_anom += 1

    for c in val_cats:
        recs = [_absolutize_record_paths(r, full_work_dir) for r in test_map[c]]
        val_split_map[c] = recs
        for r in recs:
            sid = str(r.get("sample_id") or r["img_path"])
            val_ids.append(sid)
            if int(r["anomaly"]) == 0:
                val_norm += 1
            else:
                val_anom += 1

    overlap_ids = set(train_ids).intersection(set(val_ids))
    if overlap_ids:
        raise ValueError(f"CRITICAL LEAKAGE: {len(overlap_ids)} sample_id(s) overlap between aux_train and aux_val!")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError(f"Duplicate sample_ids detected inside aux_train for {aux_key}")
    if len(set(val_ids)) != len(val_ids):
        raise ValueError(f"Duplicate sample_ids detected inside aux_val for {aux_key}")
    if train_norm == 0 or train_anom == 0:
        raise ValueError(f"aux_train for {aux_key} must contain both normal and anomaly samples (got {train_norm}/{train_anom})")
    if val_norm == 0 or val_anom == 0:
        raise ValueError(f"aux_val for {aux_key} must contain both normal and anomaly samples (got {val_norm}/{val_anom})")

    split_dir = os.path.abspath(out_root)
    aux_train_dir = os.path.join(split_dir, "aux_train")
    aux_val_dir = os.path.join(split_dir, "aux_val")
    os.makedirs(aux_train_dir, exist_ok=True)
    os.makedirs(aux_val_dir, exist_ok=True)

    train_meta_path = os.path.join(aux_train_dir, "meta.json")
    val_meta_path = os.path.join(aux_val_dir, "meta.json")
    atomic_json_dump(train_meta_path, {"train": {}, "test": train_split_map})
    atomic_json_dump(val_meta_path, {"train": {}, "test": val_split_map})

    train_ids_sha = _sha256_strings(train_ids)
    val_ids_sha = _sha256_strings(val_ids)
    train_meta_sha = sha256_file(train_meta_path)
    val_meta_sha = sha256_file(val_meta_path)

    manifest = {
        "schema_version": "mrad_phase2_aux_split_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "aux_dataset": aux_key,
        "split_name": str(split_spec["split_name"]),
        "rationale": str(split_spec.get("rationale", "")),
        "full_source_meta_path": meta_path,
        "full_source_meta_sha256": sha256_file(meta_path),
        "aux_train_dir": aux_train_dir,
        "aux_val_dir": aux_val_dir,
        "train_categories": train_cats,
        "val_categories": val_cats,
        "train_counts": {"normal": train_norm, "anomaly": train_anom, "total": len(train_ids)},
        "val_counts": {"normal": val_norm, "anomaly": val_anom, "total": len(val_ids)},
        "train_sample_ids_sha256": train_ids_sha,
        "val_sample_ids_sha256": val_ids_sha,
        "train_meta_sha256": train_meta_sha,
        "val_meta_sha256": val_meta_sha,
        "disjoint_categories_verified": True,
        "disjoint_sample_ids_verified": True,
        "train_sample_ids": sorted(train_ids),
        "val_sample_ids": sorted(val_ids),
    }

    # Save concise audit manifests inside both dirs and split_dir
    atomic_json_dump(os.path.join(split_dir, "aux_split_manifest.json"), manifest)
    atomic_json_dump(
        os.path.join(aux_train_dir, "split_audit.json"),
        {
            "dataset": aux_key,
            "role": "aux_train",
            "split_name": manifest["split_name"],
            "categories": train_cats,
            "excluded_categories": val_cats,
            "counts": manifest["train_counts"],
            "sample_ids_sha256": train_ids_sha,
            "dataset_manifest_hash": train_meta_sha,
            "observed_has_image_labels": True,
            "observed_has_pixel_masks": True,
            "paper_comparable": False,
            "comparability_note": "held-out auxiliary train fold (Phase 2 internal)",
            "split_comparison_status": "AUX_TRAIN_FOLD",
        },
    )
    atomic_json_dump(
        os.path.join(aux_val_dir, "split_audit.json"),
        {
            "dataset": aux_key,
            "role": "aux_val",
            "split_name": manifest["split_name"],
            "categories": val_cats,
            "excluded_categories": train_cats,
            "counts": manifest["val_counts"],
            "sample_ids_sha256": val_ids_sha,
            "dataset_manifest_hash": val_meta_sha,
            "observed_has_image_labels": True,
            "observed_has_pixel_masks": True,
            "paper_comparable": False,
            "comparability_note": "family-level held-out auxiliary validation fold (Phase 2 selection)",
            "split_comparison_status": "AUX_VAL_FOLD",
        },
    )
    return manifest


def evaluate_selection_candidate(
    candidate_metrics: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
    *,
    candidate_name: str,
    inference_cost_multiplier: float = 1.0,
    num_changed_factors: int = 1,
    pro_fpr_coverage_pct: Optional[float] = None,
    rule: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply the pre-registered 5-metric Phase 2 selection rule to one candidate vs. split baseline."""
    r = rule or PRE_REGISTERED_SELECTION_RULE
    max_core_drop = float(r["guardrail_max_drop_core_pts"])
    max_pro_drop = float(r["guardrail_max_drop_official_pro_pts"])
    cov_exempt_pct = float(r["official_pro_grid_coverage_exemption_pct"])

    deltas: Dict[str, float] = {}
    cand_vals: Dict[str, float] = {}
    base_vals: Dict[str, float] = {}
    disqualify_reasons: List[str] = []
    notes: List[str] = []
    for m in SELECTION_METRICS:
        cv = candidate_metrics.get(m)
        bv = baseline_metrics.get(m)
        if not isinstance(bv, (int, float)) or isinstance(bv, bool) or (bv != bv) or abs(float(bv)) == float("inf"):
            raise ValueError(f"Baseline metric {m!r} must be finite numeric for {candidate_name}; got base={bv!r}")
        bv_f = round(float(bv), 4)
        base_vals[m] = bv_f
        if not isinstance(cv, (int, float)) or isinstance(cv, bool) or (cv != cv) or abs(float(cv)) == float("inf"):
            cand_vals[m] = 0.0
            deltas[m] = round(0.0 - bv_f, 4)
            disqualify_reasons.append(f"{m} is degenerate/non-numeric ({cv!r})")
            notes.append(
                f"Non-numeric candidate metric {m!r}={cv!r} recorded as 0.0 for leaderboard safety; candidate disqualified."
            )
        else:
            cand_vals[m] = round(float(cv), 4)
            deltas[m] = round(float(cv) - float(bv), 4)
    for m in NON_DEGRADATION_METRICS:
        if deltas[m] < -max_core_drop - 1e-9:
            disqualify_reasons.append(f"{m} dropped by {deltas[m]:.4f} pts (limit -{max_core_drop:.2f})")

    pro_delta = deltas["PRO @30% (MRAD grid)"]
    if pro_delta < -max_pro_drop - 1e-9:
        aupro_ok = deltas["AUPRO @30%"] >= -max_core_drop - 1e-9
        if pro_fpr_coverage_pct is not None and float(pro_fpr_coverage_pct) < cov_exempt_pct and aupro_ok:
            notes.append(
                f"Official PRO @30% dropped {pro_delta:.4f} pts with documented 200-grid coverage collapse "
                f"({float(pro_fpr_coverage_pct):.2f}% < {cov_exempt_pct:.1f}%) while Continuous AUPRO @30% held "
                f"({deltas['AUPRO @30%']:+.4f} pts) — logged transparently, not auto-disqualified."
            )
        else:
            disqualify_reasons.append(
                f"Official PRO @30% dropped by {pro_delta:.4f} pts (limit -{max_pro_drop:.2f}) without documented grid collapse"
            )

    mean_5_delta = round(sum(deltas[m] for m in SELECTION_METRICS) / float(len(SELECTION_METRICS)), 4)
    tie_ip = round(deltas["Image AUROC"] + deltas["Pixel AUROC"], 4)
    tie_aupro = deltas["AUPRO @30%"]
    eligible = len(disqualify_reasons) == 0

    return {
        "candidate_name": candidate_name,
        "eligible": eligible,
        "disqualify_reasons": disqualify_reasons,
        "notes": notes,
        "metrics": cand_vals,
        "baseline_metrics": base_vals,
        "deltas": deltas,
        "mean_5_delta": mean_5_delta,
        "tie_break_i_plus_p_auroc": tie_ip,
        "tie_break_aupro30": tie_aupro,
        "inference_cost_multiplier": float(inference_cost_multiplier),
        "num_changed_factors": int(num_changed_factors),
        "pro_fpr_coverage_pct": pro_fpr_coverage_pct,
    }


def rank_phase2_candidates(
    evaluated_candidates: Sequence[Dict[str, Any]],
    *,
    baseline_name: str,
    rule: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministically rank all evaluated candidates and select the pre-registered winner."""
    r = rule or PRE_REGISTERED_SELECTION_RULE
    min_gain = float(r["min_meaningful_mean_gain_pts"])

    def _sort_key(c: Dict[str, Any]) -> Tuple[int, float, float, float, float, int]:
        return (
            1 if c["eligible"] else 0,
            float(c["mean_5_delta"]),
            float(c["tie_break_i_plus_p_auroc"]),
            float(c["tie_break_aupro30"]),
            -float(c["inference_cost_multiplier"]),
            -int(c["num_changed_factors"]),
        )

    ranked = sorted(evaluated_candidates, key=_sort_key, reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    eligible_list = [c for c in ranked if c["eligible"]]
    if not eligible_list:
        winner_name = baseline_name
        decision_note = "All non-baseline candidates failed non-degradation guardrail -> retaining baseline."
    else:
        top = eligible_list[0]
        if top["candidate_name"] != baseline_name and float(top["mean_5_delta"]) < min_gain:
            winner_name = baseline_name
            decision_note = (
                f"Top candidate {top['candidate_name']!r} mean_5_delta={top['mean_5_delta']:+.4f} < "
                f"min_meaningful_mean_gain_pts={min_gain:.2f} -> preferring simpler baseline {baseline_name!r}."
            )
        else:
            winner_name = str(top["candidate_name"])
            decision_note = (
                f"Selected {winner_name!r} (mean_5_delta={top['mean_5_delta']:+.4f}, "
                f"deltas={top['deltas']})."
            )

    return {
        "schema_version": "mrad_phase2_leaderboard_v1",
        "selection_rule": r,
        "baseline_name": baseline_name,
        "selected_winner": winner_name,
        "decision_note": decision_note,
        "total_candidates": len(ranked),
        "eligible_candidates": len(eligible_list),
        "ranked_candidates": ranked,
    }


def export_leaderboard_csv(leaderboard: Dict[str, Any], out_csv_path: str) -> str:
    """Write complete auxiliary validation leaderboard CSV including all 5 selection metrics & statuses."""
    os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
    fields = [
        "rank",
        "candidate_name",
        "eligible",
        "mean_5_delta",
        "Pixel AUROC",
        "Image AUROC",
        "Image AP",
        "AUPRO @30%",
        "PRO @30% (MRAD grid)",
        "d_Pixel_AUROC",
        "d_Image_AUROC",
        "d_Image_AP",
        "d_AUPRO_30",
        "d_PRO_30",
        "inference_cost_multiplier",
        "num_changed_factors",
        "pro_fpr_coverage_pct",
        "disqualify_reasons",
        "notes",
    ]
    tmp = out_csv_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in leaderboard["ranked_candidates"]:
            w.writerow({
                "rank": c["rank"],
                "candidate_name": c["candidate_name"],
                "eligible": c["eligible"],
                "mean_5_delta": c["mean_5_delta"],
                "Pixel AUROC": c["metrics"]["Pixel AUROC"],
                "Image AUROC": c["metrics"]["Image AUROC"],
                "Image AP": c["metrics"]["Image AP"],
                "AUPRO @30%": c["metrics"]["AUPRO @30%"],
                "PRO @30% (MRAD grid)": c["metrics"]["PRO @30% (MRAD grid)"],
                "d_Pixel_AUROC": c["deltas"]["Pixel AUROC"],
                "d_Image_AUROC": c["deltas"]["Image AUROC"],
                "d_Image_AP": c["deltas"]["Image AP"],
                "d_AUPRO_30": c["deltas"]["AUPRO @30%"],
                "d_PRO_30": c["deltas"]["PRO @30% (MRAD grid)"],
                "inference_cost_multiplier": c["inference_cost_multiplier"],
                "num_changed_factors": c["num_changed_factors"],
                "pro_fpr_coverage_pct": c.get("pro_fpr_coverage_pct"),
                "disqualify_reasons": "; ".join(c.get("disqualify_reasons", [])),
                "notes": "; ".join(c.get("notes", [])),
            })
    os.replace(tmp, out_csv_path)
    return out_csv_path


def save_frozen_config_yaml(cfg: Dict[str, Any], yaml_path: str) -> Dict[str, str]:
    """Atomically write a Phase 2 YAML config plus sidecar SHA-256 hash file."""
    abs_p = os.path.abspath(yaml_path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp = abs_p + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False, allow_unicode=False)
    os.replace(tmp, abs_p)
    digest = sha256_file(abs_p)
    sha_path = abs_p + ".sha256"
    with open(sha_path + ".tmp", "w", encoding="utf-8", newline="\n") as sf:
        sf.write(f"{digest}  {os.path.basename(abs_p)}\n")
    os.replace(sha_path + ".tmp", sha_path)
    return {"yaml_path": abs_p, "sha256": digest, "sha256_path": sha_path}


def load_and_verify_config_yaml(
    yaml_path: str,
    *,
    expected_sha256: Optional[str] = None,
    require_sidecar_sha: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Load a Phase 2 YAML config and verify its SHA-256 checksum."""
    abs_p = os.path.abspath(yaml_path)
    if not os.path.isfile(abs_p):
        raise FileNotFoundError(f"Config YAML not found: {abs_p}")
    actual_sha = sha256_file(abs_p)
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(f"Config SHA-256 mismatch for {abs_p}: actual={actual_sha} != expected={expected_sha256}")
    sidecar = abs_p + ".sha256"
    if require_sidecar_sha:
        if not os.path.isfile(sidecar):
            raise FileNotFoundError(f"Missing required SHA-256 sidecar for frozen config: {sidecar}")
        recorded = open(sidecar, "r", encoding="utf-8").read().strip().split()[0]
        if recorded != actual_sha:
            raise RuntimeError(f"Frozen config modified after freeze ({abs_p}): actual={actual_sha} != sidecar={recorded}")
    with open(abs_p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML did not parse as dict: {abs_p}")
    return data, actual_sha
