"""Master thesis benchmark aggregator, Group B CPU analysis, multi-epoch progression & SubspaceAD template.

Anti-fabrication rule:
  Paper reference numbers are read STRICTLY from immutable PAPER_TABLE1_GROUP_A and
  PAPER_TABLE1_GROUP_B in src/analysis/paper_tables.py. For any dataset, model, or metric
  not present in those tables, Paper and Delta are always emitted as '--'.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.analysis.paper_tables import (
    PAPER_TABLE1_GROUP_A,
    PAPER_TABLE1_GROUP_B,
    build_paper_comparison,
    export_table_bundle,
)
from src.analysis.pro_diagnostics import analyze_npz_directory_pro
from src.analysis.visuals import (
    load_npz_maps_dir,
    plot_cross_dataset_generalization,
    plot_multi_epoch_progression,
    plot_per_category_grouped_bars,
    render_publication_heatmaps,
)
from src.env_utils import atomic_json_dump

CANONICAL_DATASET_ORDER: Tuple[str, ...] = (
    "mvtec",
    "visa",
    "mpdd",
    "btad",
    "dtd_synthetic",
    "ksdd2",
)

CANONICAL_MODEL_ORDER: Tuple[str, ...] = ("MRAD-TF", "MRAD-FT", "MRAD-CLIP")

DATASET_DISPLAY_NAMES: Dict[str, str] = {
    "mvtec": "MVTec AD",
    "visa": "VisA",
    "mpdd": "MPDD",
    "btad": "BTAD",
    "dtd_synthetic": "DTD-Synthetic",
    "ksdd2": "KSDD2",
    "mvtec_loco": "MVTec LOCO",
}

DEFAULT_PRO_DIAG_CATEGORIES: Dict[str, List[str]] = {
    "mvtec": ["carpet", "grid", "capsule", "zipper"],
    "visa": ["candle", "capsules", "pcb1", "pipe_fryum"],
}

_AGG_WALK_PRUNE = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    "maps",
    "raw_data",
    "data",
    "MVTEC",
    "VISA",
    "MPDD",
    "BTAD",
    "DTD_SYNTHETIC",
    "KSDD2",
    "clip_ckpt",
    "MRAD",
    "node_modules",
})


def _norm_ds_key(name: str) -> str:
    k = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "mvtec_ad": "mvtec",
        "dtd": "dtd_synthetic",
        "btech": "btad",
        "kolektorsdd2": "ksdd2",
        "mvtec_loco_ad": "mvtec_loco",
    }
    return aliases.get(k, k)


def _quality_score(ev: Dict[str, Any]) -> Tuple[int, int, int]:
    """Rank duplicate evaluation records preferring complete PRO + per_category + timings."""
    mean = ev.get("mean") if isinstance(ev, dict) else {}
    has_pro = 1 if isinstance(mean, dict) and mean.get("PRO") is not None else 0
    n_cats = len(ev.get("per_category") or {}) if isinstance(ev, dict) else 0
    has_time = 1 if isinstance(ev, dict) and bool(ev.get("timings_and_resources")) else 0
    return (has_pro, n_cats, has_time)


def discover_experiment_runs(
    search_roots: Sequence[str],
    *,
    max_depth: int = 8,
) -> Dict[str, List[str]]:
    """Find all run_manifest.json and extra_dataset_results.json files across search_roots."""
    manifests: List[str] = []
    extra_files: List[str] = []
    visited_real = set()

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
            dns[:] = [d for d in sorted(dns) if d not in _AGG_WALK_PRUNE]
            if depth >= max_depth:
                dns[:] = []
            if "run_manifest.json" in fns:
                manifests.append(os.path.join(dp, "run_manifest.json"))
            if "extra_dataset_results.json" in fns:
                extra_files.append(os.path.join(dp, "extra_dataset_results.json"))

    return {"manifests": sorted(set(manifests)), "extra_results": sorted(set(extra_files))}


def collect_all_benchmark_metrics(
    search_roots: Sequence[str],
    *,
    explicit_eval_by_dataset: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    max_depth: int = 8,
) -> Dict[str, Any]:
    """Aggregate verified evaluation results across multiple attached/local experiment outputs."""
    by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    multi_epoch: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sources: List[str] = []

    def _ingest(ds_raw: str, model_label: str, ev: Any) -> None:
        if not isinstance(ev, dict) or not isinstance(ev.get("mean"), dict):
            return
        ds_key = _norm_ds_key(ev.get("dataset") or ds_raw)
        if not ds_key:
            return
        if "epoch" in model_label.lower():
            bucket = multi_epoch.setdefault(ds_key, {})
            if model_label not in bucket or _quality_score(ev) >= _quality_score(bucket[model_label]):
                bucket[model_label] = ev
        else:
            bucket = by_dataset.setdefault(ds_key, {})
            if model_label not in bucket or _quality_score(ev) >= _quality_score(bucket[model_label]):
                bucket[model_label] = ev

    discovered = discover_experiment_runs(search_roots, max_depth=max_depth)

    for mp in discovered["manifests"]:
        try:
            man = json.load(open(mp, "r", encoding="utf-8"))
        except Exception:
            continue
        sources.append(mp)
        cfg_tgt = str((man.get("config") or {}).get("TARGET") or "")
        for m_label, ev in (man.get("evaluation_summaries") or {}).items():
            _ingest(cfg_tgt, m_label, ev)
        ext_block = man.get("extra_dataset_results") or {}
        if isinstance(ext_block, dict):
            # Supports both {ds: {model: ev}} and {'evaluated': {ds: {model: ev}}}
            eval_map = ext_block.get("evaluated") if isinstance(ext_block.get("evaluated"), dict) else ext_block
            for ds_name, ds_models in eval_map.items():
                if isinstance(ds_models, dict):
                    for m_label, ev in ds_models.items():
                        _ingest(ds_name, m_label, ev)

    for ep in discovered["extra_results"]:
        try:
            ext = json.load(open(ep, "r", encoding="utf-8"))
        except Exception:
            continue
        sources.append(ep)
        for ds_name, ds_models in (ext.get("evaluated") or {}).items():
            if isinstance(ds_models, dict):
                for m_label, ev in ds_models.items():
                    _ingest(ds_name, m_label, ev)

    for ds_name, ds_models in (explicit_eval_by_dataset or {}).items():
        if isinstance(ds_models, dict):
            for m_label, ev in ds_models.items():
                _ingest(ds_name, m_label, ev)

    # Also attach headline MRAD-CLIP into multi_epoch for datasets that have exploratory epoch entries
    for ds_key, ep_map in multi_epoch.items():
        if "MRAD-CLIP" in by_dataset.get(ds_key, {}):
            ep_map.setdefault("MRAD-CLIP", by_dataset[ds_key]["MRAD-CLIP"])

    return {
        "by_dataset": by_dataset,
        "multi_epoch": multi_epoch,
        "sources": sorted(set(sources)),
    }


def _ordered_datasets(keys: Sequence[str]) -> List[str]:
    ordered = [d for d in CANONICAL_DATASET_ORDER if d in keys]
    extras = sorted(d for d in keys if d not in ordered)
    return ordered + extras


def _ordered_models(keys: Sequence[str]) -> List[str]:
    ordered = [m for m in CANONICAL_MODEL_ORDER if m in keys]
    extras = sorted(m for m in keys if m not in ordered)
    return ordered + extras


def _fmt_num(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.2f}"
    return "--"


def build_master_table1_rows(
    by_dataset: Dict[str, Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Build Master Table 1 across all available Group A & Group B datasets.

    Strictly uses only paper values already present in PAPER_TABLE1_GROUP_A / PAPER_TABLE1_GROUP_B.
    Any dataset, model, or metric absent from those tables gets '--' for Paper and Delta.
    """
    rows: List[Dict[str, Any]] = []
    for ds_key in _ordered_datasets(list(by_dataset.keys())):
        ds_models = by_dataset[ds_key]
        if ds_key in PAPER_TABLE1_GROUP_A:
            group = "Group A"
            ref_ds = PAPER_TABLE1_GROUP_A[ds_key]
        elif ds_key in PAPER_TABLE1_GROUP_B:
            group = "Group B"
            ref_ds = PAPER_TABLE1_GROUP_B[ds_key]
        else:
            group = "Extended"
            ref_ds = {}

        disp = DATASET_DISPLAY_NAMES.get(ds_key, ds_key.upper())
        for model_name in _ordered_models(list(ds_models.keys())):
            ev = ds_models[model_name]
            ours_mean = ev.get("mean", {})
            base_model = model_name.split(" (")[0]
            ref_m = ref_ds.get(base_model, {})

            row: Dict[str, Any] = {
                "Group": group,
                "Dataset": disp,
                "Model": model_name,
            }
            for met in ("P-AUROC", "PRO", "I-AUROC", "I-AP"):
                ov = ours_mean.get(met)
                pv = ref_m.get(met)
                row[met] = _fmt_num(ov)
                row[f"Paper_{met}"] = f"{float(pv):.1f}" if isinstance(pv, (int, float)) else "--"
                if isinstance(ov, (int, float)) and isinstance(pv, (int, float)):
                    row[f"Delta_{met}"] = f"{float(ov) - float(pv):+.2f}"
                else:
                    row[f"Delta_{met}"] = "--"
            rows.append(row)
    return rows


def build_mrad_vs_subspacead_template(
    by_dataset: Dict[str, Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Build MRAD vs. SubspaceAD comparison table pre-filled with verified MRAD metrics.

    Includes an explicit Protocol column (`0-shot` vs `few-shot`) and clean `--` placeholder
    columns for SubspaceAD so thesis comparisons remain transparent and never fabricate numbers.
    """
    rows: List[Dict[str, Any]] = []
    for ds_key in _ordered_datasets(list(by_dataset.keys())):
        ds_models = by_dataset[ds_key]
        disp = DATASET_DISPLAY_NAMES.get(ds_key, ds_key.upper())
        for model_name in _ordered_models(list(ds_models.keys())):
            mean = ds_models[model_name].get("mean", {})
            rows.append({
                "Dataset": disp,
                "Model": model_name,
                "Protocol": "0-shot",
                "P-AUROC": _fmt_num(mean.get("P-AUROC")),
                "PRO": _fmt_num(mean.get("PRO")),
                "I-AUROC": _fmt_num(mean.get("I-AUROC")),
                "I-AP": _fmt_num(mean.get("I-AP")),
                "SubspaceAD_Protocol": "few-shot (verify 0-shot/k-shot)",
                "SubspaceAD_P-AUROC": "--",
                "SubspaceAD_PRO": "--",
                "SubspaceAD_I-AUROC": "--",
                "SubspaceAD_I-AP": "--",
            })
    return rows


def build_group_b_per_category_tables(
    extra_evaluated: Dict[str, Dict[str, Dict[str, Any]]],
    tables_dir: str,
) -> Dict[str, Dict[str, str]]:
    """Export per-category CSV/Markdown/LaTeX/JSON tables for each evaluated Group B dataset."""
    exported: Dict[str, Dict[str, str]] = {}
    for ds_name, ds_models in extra_evaluated.items():
        if not isinstance(ds_models, dict) or not ds_models:
            continue
        ds_key = _norm_ds_key(ds_name)
        disp = DATASET_DISPLAY_NAMES.get(ds_key, ds_key.upper())
        models = _ordered_models(list(ds_models.keys()))
        cats = sorted({
            c
            for m in models
            for c in (ds_models[m].get("per_category") or {}).keys()
        })
        rows: List[Dict[str, Any]] = []
        for cat in cats:
            for m in models:
                cm = (ds_models[m].get("per_category") or {}).get(cat, {})
                rows.append({
                    "Dataset": disp,
                    "Category": cat,
                    "Model": m,
                    "P-AUROC": _fmt_num(cm.get("P-AUROC")),
                    "PRO": _fmt_num(cm.get("PRO")),
                    "I-AUROC": _fmt_num(cm.get("I-AUROC")),
                    "I-AP": _fmt_num(cm.get("I-AP")),
                })
        for agg_key, agg_label in (("mean", "MEAN"), ("std", "STD")):
            for m in models:
                am = ds_models[m].get(agg_key) or {}
                if not am:
                    continue
                rows.append({
                    "Dataset": disp,
                    "Category": agg_label,
                    "Model": m,
                    "P-AUROC": _fmt_num(am.get("P-AUROC")),
                    "PRO": _fmt_num(am.get("PRO")),
                    "I-AUROC": _fmt_num(am.get("I-AUROC")),
                    "I-AP": _fmt_num(am.get("I-AP")),
                })
        if rows:
            cols = ["Dataset", "Category", "Model", "P-AUROC", "PRO", "I-AUROC", "I-AP"]
            exported[ds_key] = export_table_bundle(
                rows,
                cols,
                os.path.join(tables_dir, f"group_b_per_category_{ds_key}"),
                caption=f"Group B Per-Category Results on {disp} (Zero-Shot, VisA Auxiliary Memory Bank)",
                label=f"tab:group_b_per_cat_{ds_key}",
            )
    return exported


def discover_dataset_result_subdirs(
    exp_res_in: str,
    dataset_name: str,
    *,
    test_k: float = 0.5,
) -> Dict[str, Dict[str, Any]]:
    """Locate `<ds>_tf_k*`, `<ds>_ft_k*`, `<ds>_clip_final_k*` subdirectories under exp_res_in."""
    ds_key = _norm_ds_key(dataset_name)
    k_str = f"{test_k:g}".replace(".", "p")
    eval_summaries: Dict[str, Dict[str, Any]] = {}
    scores_by_model: Dict[str, List[Dict[str, Any]]] = {}
    quantiles_by_model: Dict[str, Dict[str, Any]] = {}
    maps_dir_by_model: Dict[str, str] = {}

    if not exp_res_in or not os.path.isdir(exp_res_in):
        return {
            "eval_summaries": eval_summaries,
            "scores_by_model": scores_by_model,
            "quantiles_by_model": quantiles_by_model,
            "maps_dir_by_model": maps_dir_by_model,
        }

    # Include standard variants plus any exploratory clip_<epoch> subdirs
    candidates: List[Tuple[str, List[str]]] = [
        ("MRAD-TF", [f"{ds_key}_tf_k{k_str}", f"{ds_key}_tf"]),
        ("MRAD-FT", [f"{ds_key}_ft_k{k_str}", f"{ds_key}_ft"]),
        ("MRAD-CLIP", [f"{ds_key}_clip_final_k{k_str}", f"{ds_key}_clip_final"]),
    ]
    for entry in sorted(os.listdir(exp_res_in)):
        m = re.match(rf"^{re.escape(ds_key)}_clip_(\d+)(?:_k[0-9p]+)?$", entry)
        if m and os.path.isdir(os.path.join(exp_res_in, entry)):
            lbl = f"MRAD-CLIP (epoch {m.group(1)} - exploratory)"
            candidates.append((lbl, [entry]))

    for label, sub_names in candidates:
        found_dir = next((os.path.join(exp_res_in, s) for s in sub_names if os.path.isdir(os.path.join(exp_res_in, s))), None)
        if not found_dir:
            continue
        mp = os.path.join(found_dir, "metrics.json")
        if os.path.isfile(mp):
            eval_summaries[label] = json.load(open(mp, "r", encoding="utf-8"))
        sp = os.path.join(found_dir, "scores.json")
        if os.path.isfile(sp):
            scores_by_model[label] = json.load(open(sp, "r", encoding="utf-8"))
        qp = os.path.join(found_dir, "category_quantiles.json")
        if os.path.isfile(qp):
            quantiles_by_model[label] = json.load(open(qp, "r", encoding="utf-8"))
        md = os.path.join(found_dir, "maps")
        if os.path.isdir(md):
            maps_dir_by_model[label] = md

    return {
        "eval_summaries": eval_summaries,
        "scores_by_model": scores_by_model,
        "quantiles_by_model": quantiles_by_model,
        "maps_dir_by_model": maps_dir_by_model,
    }


def run_group_b_cpu_analysis(
    exp_res_in: str,
    out_root: str,
    *,
    extra_evaluated: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    data_roots_by_dataset: Optional[Dict[str, str]] = None,
    test_k: float = 0.5,
    dpi: int = 220,
    save_pdf: bool = False,
    scale_mode: str = "p1_p99",
) -> Dict[str, Any]:
    """Run complete Group B CPU analysis: tables, per-category tables, PRO cliff diagnostics & 220-DPI RGB heatmaps."""
    tables_dir = os.path.join(out_root, "tables")
    figs_dir = os.path.join(out_root, "figures")
    heats_root = os.path.join(out_root, "heatmaps", "group_b")
    for d in (tables_dir, figs_dir, heats_root):
        os.makedirs(d, exist_ok=True)

    evaluated: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if extra_evaluated:
        for k, v in extra_evaluated.items():
            evaluated[_norm_ds_key(k)] = dict(v)
    else:
        ext_p = os.path.join(exp_res_in, "extra_dataset_results.json")
        if os.path.isfile(ext_p):
            ext_data = json.load(open(ext_p, "r", encoding="utf-8"))
            for k, v in (ext_data.get("evaluated") or {}).items():
                evaluated[_norm_ds_key(k)] = dict(v)

    # Also auto-discover any Group B dataset subdirs present directly inside exp_res_in
    for cand_ds in ("mpdd", "btad", "dtd_synthetic", "ksdd2", "mvtec_loco"):
        sub_info = discover_dataset_result_subdirs(exp_res_in, cand_ds, test_k=test_k)
        if sub_info["eval_summaries"] and cand_ds not in evaluated:
            evaluated[cand_ds] = sub_info["eval_summaries"]

    if not evaluated:
        return {"datasets_analyzed": [], "pro_rows": [], "heatmap_files": {}, "per_category_tables": {}}

    # 1. Group B Paper Comparison Table (strictly from PAPER_TABLE1_GROUP_B, '--' where absent)
    group_b_rows: List[Dict[str, Any]] = []
    for ds_key in _ordered_datasets(list(evaluated.keys())):
        group_b_rows.extend(build_paper_comparison(evaluated[ds_key], ds_key))
    comp_bundle = {}
    if group_b_rows:
        comp_bundle = export_table_bundle(
            group_b_rows,
            ["Dataset", "Model", "Metric", "Paper", "Ours", "Delta", "PctDiff", "Flag"],
            os.path.join(tables_dir, "group_b_cross_domain_benchmark"),
            caption="Group B — Extended Cross-Domain Industrial Benchmark (VisA Auxiliary Memory Bank)",
            label="tab:group_b_cross_domain",
        )

    # 2. Per-Category Group B Tables
    per_cat_tables = build_group_b_per_category_tables(evaluated, tables_dir)

    # 3. Group B PRO Diagnostics, Per-Category Bar Charts & 220-DPI RGB Heatmaps
    pro_diag_full: Dict[str, Any] = {}
    pro_rows: List[Dict[str, Any]] = []
    heatmap_files: Dict[str, List[str]] = {}
    bar_files: Dict[str, List[str]] = {}

    for ds_key in _ordered_datasets(list(evaluated.keys())):
        ds_models = evaluated[ds_key]
        bar_files[ds_key] = plot_per_category_grouped_bars(
            ds_models, figs_dir, dataset_name=ds_key, dpi=dpi, save_pdf=save_pdf
        )
        sub_info = discover_dataset_result_subdirs(exp_res_in, ds_key, test_k=test_k)
        maps_dirs = sub_info["maps_dir_by_model"]
        quantiles = sub_info["quantiles_by_model"]

        if maps_dirs:
            ds_pro: Dict[str, Any] = {}
            for model_name, mdir in maps_dirs.items():
                rep = analyze_npz_directory_pro(mdir, categories=None)
                ds_pro[model_name] = rep
                for cat, cr in rep.get("per_category", {}).items():
                    d = cr["distribution"]
                    l200 = cr["official_linear_200"]
                    l1000 = cr["diagnostic_linear_1000"]
                    nq = cr["diagnostic_neg_quantile_200"]
                    pro_rows.append({
                        "Dataset": DATASET_DISPLAY_NAMES.get(ds_key, ds_key.upper()),
                        "Model": model_name,
                        "Category": cat,
                        "N_Maps": cr["n_images"],
                        "Dtype": ",".join(rep.get("source_dtypes", [])),
                        "Frac_lt_0.01": f"{d['frac_lt_0.01']*100:.1f}%",
                        "P-AUROC": cr["p_auroc"],
                        "PRO_Official_200": l200["pro_official_norm"],
                        "Fmax_200": l200["fpr_max"],
                        "PRO_Diag_1000": l1000["pro_official_norm"],
                        "PRO_Diag_NegQ": nq["pro_official_norm"],
                        "Cliff": cr["discretization_cliff_detected"],
                    })
            pro_diag_full[ds_key] = ds_pro

            runs_maps = {m: load_npz_maps_dir(md) for m, md in maps_dirs.items()}
            runs_maps = {m: d for m, d in runs_maps.items() if d}
            if runs_maps:
                ds_heat_dir = os.path.join(heats_root, ds_key)
                ds_root = (data_roots_by_dataset or {}).get(ds_key)
                heatmap_files[ds_key] = render_publication_heatmaps(
                    runs_maps,
                    quantiles,
                    ds_heat_dir,
                    data_root=ds_root,
                    data_roots_by_dataset=data_roots_by_dataset,
                    target=ds_key,
                    dpi=dpi,
                    save_pdf=save_pdf,
                    scale_mode=scale_mode,
                )

    atomic_json_dump(os.path.join(tables_dir, "pro_diagnostics_group_b_full.json"), pro_diag_full)
    pro_bundle = {}
    if pro_rows:
        pro_bundle = export_table_bundle(
            pro_rows,
            list(pro_rows[0].keys()),
            os.path.join(tables_dir, "pro_diagnostics_group_b"),
            caption="Group B PRO Threshold Discretization Diagnostics (Official 200 Linear vs. 1000 Linear vs. Negative-Pixel Quantile)",
            label="tab:pro_diagnostics_group_b",
        )

    cross_figs = plot_cross_dataset_generalization(
        evaluated,
        os.path.join(figs_dir, "cross_dataset_group_b_generalization.png"),
        dpi=dpi,
        save_pdf=save_pdf,
    )

    return {
        "datasets_analyzed": _ordered_datasets(list(evaluated.keys())),
        "comparison_table": comp_bundle,
        "per_category_tables": per_cat_tables,
        "pro_table": pro_bundle,
        "pro_rows": pro_rows,
        "heatmap_files": heatmap_files,
        "bar_files": bar_files,
        "cross_dataset_figs": cross_figs,
    }


def build_multi_epoch_progression(
    eval_summaries: Dict[str, Dict[str, Any]],
    *,
    dataset_name: str = "mvtec",
) -> List[Dict[str, Any]]:
    """Build sorted multi-epoch MRAD-CLIP progression rows (exploratory epochs + prespecified final)."""
    entries: List[Tuple[int, str, str, Dict[str, Any]]] = []
    for label, ev in eval_summaries.items():
        if not isinstance(ev, dict) or not isinstance(ev.get("mean"), dict):
            continue
        m = re.search(r"epoch\s*(\d+)", label, flags=re.IGNORECASE)
        if m and "clip" in label.lower():
            ep_num = int(m.group(1))
            entries.append((ep_num, f"epoch_{ep_num}", "EXPLORATORY", ev))
        elif label == "MRAD-CLIP":
            entries.append((999, "final", "HEADLINE_FINAL", ev))

    if len([e for e in entries if e[2] == "EXPLORATORY"]) == 0:
        return []

    entries.sort(key=lambda t: t[0])
    rows: List[Dict[str, Any]] = []
    for _, ep_label, role, ev in entries:
        mean = ev.get("mean", {})
        rows.append({
            "Dataset": DATASET_DISPLAY_NAMES.get(_norm_ds_key(dataset_name), dataset_name.upper()),
            "Epoch": ep_label,
            "Role": role,
            "P-AUROC": round(float(mean["P-AUROC"]), 2) if mean.get("P-AUROC") is not None else "--",
            "PRO": round(float(mean["PRO"]), 2) if mean.get("PRO") is not None else "--",
            "I-AUROC": round(float(mean["I-AUROC"]), 2) if mean.get("I-AUROC") is not None else "--",
            "I-AP": round(float(mean["I-AP"]), 2) if mean.get("I-AP") is not None else "--",
        })
    return rows


def export_master_thesis_bundle(
    search_roots: Sequence[str],
    tables_dir: str,
    figs_dir: str,
    *,
    explicit_eval_by_dataset: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    max_depth: int = 8,
    dpi: int = 220,
    save_pdf: bool = False,
) -> Dict[str, Any]:
    """Aggregate all available benchmark outputs and export Master Table 1, SubspaceAD template, and multi-epoch plots."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)

    collected = collect_all_benchmark_metrics(
        search_roots,
        explicit_eval_by_dataset=explicit_eval_by_dataset,
        max_depth=max_depth,
    )
    by_dataset = collected["by_dataset"]
    multi_epoch = collected["multi_epoch"]

    out: Dict[str, Any] = {
        "datasets": _ordered_datasets(list(by_dataset.keys())),
        "sources": collected["sources"],
        "master_table1": {},
        "subspacead_template": {},
        "cross_dataset_figs": [],
        "multi_epoch": {},
    }

    master_rows = build_master_table1_rows(by_dataset)
    if master_rows:
        out["master_table1"] = export_table_bundle(
            master_rows,
            list(master_rows[0].keys()),
            os.path.join(tables_dir, "master_table1_all_benchmarks"),
            caption="Master Table 1 — MRAD Zero-Shot Anomaly Detection Across All Evaluated Industrial Benchmarks",
            label="tab:master_table1_all",
        )
        out["master_table1_rows"] = master_rows

    sub_rows = build_mrad_vs_subspacead_template(by_dataset)
    if sub_rows:
        out["subspacead_template"] = export_table_bundle(
            sub_rows,
            list(sub_rows[0].keys()),
            os.path.join(tables_dir, "mrad_vs_subspacead_template"),
            caption="MRAD (0-shot) vs. SubspaceAD Comparison Template (Verify Protocol Alignment: 0-shot vs. Few-Shot)",
            label="tab:mrad_vs_subspacead",
        )
        out["subspacead_rows"] = sub_rows

    if len(by_dataset) >= 1:
        ordered_map = {d: by_dataset[d] for d in _ordered_datasets(list(by_dataset.keys()))}
        out["cross_dataset_figs"] = plot_cross_dataset_generalization(
            ordered_map,
            os.path.join(figs_dir, "master_cross_dataset_generalization.png"),
            dpi=dpi,
            save_pdf=save_pdf,
        )

    for ds_key, ep_evals in multi_epoch.items():
        ep_rows = build_multi_epoch_progression(ep_evals, dataset_name=ds_key)
        if ep_rows:
            tbl = export_table_bundle(
                ep_rows,
                list(ep_rows[0].keys()),
                os.path.join(tables_dir, f"multi_epoch_clip_progression_{ds_key}"),
                caption=f"MRAD-CLIP Multi-Epoch Exploratory Progression on {DATASET_DISPLAY_NAMES.get(ds_key, ds_key.upper())}",
                label=f"tab:multi_epoch_{ds_key}",
            )
            fig_paths = plot_multi_epoch_progression(
                ep_rows,
                os.path.join(figs_dir, f"multi_epoch_clip_progression_{ds_key}.png"),
                dataset_name=ds_key,
                dpi=dpi,
                save_pdf=save_pdf,
            )
            out["multi_epoch"][ds_key] = {"table": tbl, "figures": fig_paths, "rows": ep_rows}

    return out
