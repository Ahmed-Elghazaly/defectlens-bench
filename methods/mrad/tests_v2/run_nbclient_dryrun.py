"""End-to-end CPU nbclient dry-run validator for BOTH KAGGLE_READY_V2 notebooks (Phase 1)."""

from __future__ import annotations

import ast
import copy
import datetime
import json
import os
import shutil
import tempfile
import time

import nbclient
import nbformat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V2_DIR = os.path.join(ROOT, "KAGGLE_READY_V2")
AUDIT_V2_DIR = os.path.join(ROOT, "audit_phase1_v2")


def _prepare_dryrun_copy(src_nb_path: str, dst_nb_path: str) -> nbformat.NotebookNode:
    nb = nbformat.read(src_nb_path, as_version=4)
    nbformat.validate(nb)

    # Assert shipped defaults FIRST before creating the temp DRY_RUN=True copy
    shipped_dry = None
    shipped_diag = None
    replaced = False
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(cell.source)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "DRY_RUN":
                    shipped_dry = ast.literal_eval(node.value)
                elif node.targets[0].id == "RUN_DIAGNOSTICS":
                    shipped_diag = ast.literal_eval(node.value)
        if "DRY_RUN = False" in cell.source:
            cell.source = cell.source.replace("DRY_RUN = False", "DRY_RUN = True", 1)
            replaced = True

    assert shipped_dry is False, f"{src_nb_path} must ship with DRY_RUN = False"
    assert shipped_diag is False, f"{src_nb_path} must ship with RUN_DIAGNOSTICS = False"
    assert replaced, f"Could not flip DRY_RUN in temp copy of {src_nb_path}"
    nbformat.write(nb, dst_nb_path)
    return nb


def run_dryrun() -> dict:
    results = {}
    with tempfile.TemporaryDirectory(prefix="mrad_v2_nbclient_") as tmp_dir:
        for key, fname in (
            ("MRAD_v2_backfill_cpu", "MRAD_v2_backfill_cpu.ipynb"),
            ("MRAD_v2_eval_all_heads_gpu", "MRAD_v2_eval_all_heads_gpu.ipynb"),
            ("MRAD_v2_improved_gpu", "MRAD_v2_improved_gpu.ipynb"),
            ("MRAD_v2_master_export_cpu", "MRAD_v2_master_export_cpu.ipynb"),
        ):
            src_p = os.path.join(V2_DIR, fname)
            work_sub = os.path.join(tmp_dir, key + "_work")
            os.makedirs(work_sub, exist_ok=True)
            dry_nb_p = os.path.join(tmp_dir, key + "_dryrun.ipynb")
            nb = _prepare_dryrun_copy(src_p, dry_nb_p)

            prev_work = os.environ.get("MRAD_V2_WORK_DIR")
            os.environ["MRAD_V2_WORK_DIR"] = work_sub
            t0 = time.perf_counter()
            try:
                client = nbclient.NotebookClient(nb, timeout=180, startup_timeout=30, kernel_name="python3")
                executed_nb = client.execute()
            finally:
                if prev_work is None:
                    os.environ.pop("MRAD_V2_WORK_DIR", None)
                else:
                    os.environ["MRAD_V2_WORK_DIR"] = prev_work
            elapsed = round(time.perf_counter() - t0, 2)

            errors = []
            cell_outputs_summary = []
            for ci, cell in enumerate(executed_nb.cells):
                if cell.cell_type != "code":
                    continue
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        errors.append({"cell": ci, "ename": out.get("ename"), "evalue": out.get("evalue")})
                cell_outputs_summary.append({"cell": ci, "num_outputs": len(cell.get("outputs", []))})

            assert not errors, f"Notebook {fname} raised errors during dry-run: {errors}"

            if key == "MRAD_v2_backfill_cpu":
                rep_p = os.path.join(work_sub, "outputs", "paper_exact_lr5e-4_bce_seed111", "backfill_cpu", "BACKFILL_PROVENANCE_REPORT.json")
                assert os.path.isfile(rep_p), f"Missing backfill report: {rep_p}"
                rep = json.load(open(rep_p, "r", encoding="utf-8"))
                results[key] = {
                    "status": "CPU_DRY_RUN_PASSED",
                    "elapsed_s": elapsed,
                    "shipped_DRY_RUN": False,
                    "shipped_RUN_DIAGNOSTICS": False,
                    "verified_evals_count": rep["verified_evals_count"],
                    "table_cells_updated": rep["table_cells_updated"],
                    "cells_executed": len(cell_outputs_summary),
                    "errors": errors,
                }
            elif key == "MRAD_v2_improved_gpu":
                out_root = os.path.join(work_sub, "outputs", "phase2_industrial_v2")
                gate_p = os.path.join(out_root, "phase2_shared_backbone_gate_report.json")
                lb_p = os.path.join(out_root, "aux_screening", "visa", "leaderboard_mrad_ft.csv")
                sum_p = os.path.join(out_root, "final_eval", "phase2_target_batch_summary.json")
                hm_p = os.path.join(out_root, "final_eval", "datasets", "mpdd", "heatmap_pack", "heatmap_pack_manifest.json")
                assert os.path.isfile(gate_p) and os.path.isfile(lb_p) and os.path.isfile(sum_p) and os.path.isfile(hm_p)
                gate = json.load(open(gate_p, "r", encoding="utf-8"))
                bsum = json.load(open(sum_p, "r", encoding="utf-8"))
                hm = json.load(open(hm_p, "r", encoding="utf-8"))
                assert gate["status"] == "PASS" and gate["active_heads"] == ["mrad-ft", "mrad-clip"]
                assert bsum["mrad_tf_skipped"] is True
                assert hm["true_rgb_guaranteed"] is True and hm["total_saved_samples"] >= 4
                results[key] = {
                    "status": "CPU_DRY_RUN_PASSED",
                    "elapsed_s": elapsed,
                    "shipped_DRY_RUN": False,
                    "shipped_RUN_DIAGNOSTICS": False,
                    "gate_status": gate["status"],
                    "gate_active_heads": gate["active_heads"],
                    "gate_max_feature_abs_diff": gate["max_feature_abs_diff"],
                    "mrad_tf_skipped": bsum["mrad_tf_skipped"],
                    "completed_newly": bsum["completed_newly"],
                    "heatmap_pack_samples": hm["total_saved_samples"],
                    "cells_executed": len(cell_outputs_summary),
                    "errors": errors,
                }
            elif key == "MRAD_v2_master_export_cpu":
                exp_root = os.path.join(work_sub, "outputs", "phase3_master_export")
                sum_p = os.path.join(exp_root, "PHASE3_EXPORT_SUMMARY.json")
                zip_p = os.path.join(exp_root, "MRAD_V2_THESIS_DELIVERABLES.zip")
                hm_idx_p = os.path.join(exp_root, "heatmaps", "HEATMAP_INDEX.json")
                assert os.path.isfile(sum_p) and os.path.isfile(zip_p) and os.path.isfile(hm_idx_p)
                ex_sum = json.load(open(sum_p, "r", encoding="utf-8"))
                results[key] = {
                    "status": "CPU_DRY_RUN_PASSED",
                    "elapsed_s": elapsed,
                    "shipped_DRY_RUN": False,
                    "shipped_RUN_DIAGNOSTICS": False,
                    "figures_count": len(ex_sum["figures_220dpi"]),
                    "heatmaps_count": ex_sum["heatmaps_220dpi_count"],
                    "zip_entries": ex_sum["submission_zip"]["entries_count"],
                    "cells_executed": len(cell_outputs_summary),
                    "errors": errors,
                }
            else:
                out_root = os.path.join(work_sub, "outputs", "paper_exact_lr5e-4_bce_seed111", "eval_all_heads")
                gate_p = os.path.join(out_root, "shared_backbone_gate_report.json")
                man_p = os.path.join(out_root, "consolidated_manifest.json")
                skip_p = os.path.join(out_root, "SKIPPED_DATASETS.csv")
                assert os.path.isfile(gate_p) and os.path.isfile(man_p) and os.path.isfile(skip_p)
                gate = json.load(open(gate_p, "r", encoding="utf-8"))
                man = json.load(open(man_p, "r", encoding="utf-8"))
                assert gate["status"] == "PASS"
                results[key] = {
                    "status": "CPU_DRY_RUN_PASSED",
                    "elapsed_s": elapsed,
                    "shipped_DRY_RUN": False,
                    "shipped_RUN_DIAGNOSTICS": False,
                    "gate_status": gate["status"],
                    "gate_max_feature_abs_diff": gate["max_feature_abs_diff"],
                    "gate_per_head": gate["per_head"],
                    "completed_newly": man["completed_newly"],
                    "cells_executed": len(cell_outputs_summary),
                    "errors": errors,
                }

        # Second pass on GPU notebook simulating Colab env var (COLAB_GPU=1 + Drive dir, testing credential pre-flight without crash)
        colab_work = os.path.join(tmp_dir, "colab_sim_work")
        os.makedirs(colab_work, exist_ok=True)
        colab_nb_p = os.path.join(tmp_dir, "MRAD_v2_eval_colab_dryrun.ipynb")
        nb_colab = _prepare_dryrun_copy(os.path.join(V2_DIR, "MRAD_v2_eval_all_heads_gpu.ipynb"), colab_nb_p)
        for cell in nb_colab.cells:
            if cell.cell_type == "code" and "USE_KAGGLEHUB = False" in cell.source:
                cell.source = cell.source.replace("USE_KAGGLEHUB = False", "USE_KAGGLEHUB = True", 1)
                break
        os.environ["MRAD_V2_WORK_DIR"] = colab_work
        os.environ["COLAB_GPU"] = "Tesla-A100"
        t0_c = time.perf_counter()
        try:
            client_c = nbclient.NotebookClient(nb_colab, timeout=180, startup_timeout=30, kernel_name="python3")
            exec_colab = client_c.execute()
        finally:
            os.environ.pop("MRAD_V2_WORK_DIR", None)
            os.environ.pop("COLAB_GPU", None)
        elapsed_c = round(time.perf_counter() - t0_c, 2)
        c_errs = [
            {"cell": ci, "ename": out.get("ename"), "evalue": out.get("evalue")}
            for ci, c in enumerate(exec_colab.cells)
            if c.cell_type == "code"
            for out in c.get("outputs", [])
            if out.get("output_type") == "error"
        ]
        assert not c_errs, f"Colab-mode dry-run raised errors: {c_errs}"
        c0_text = "".join(
            "".join(o.get("text", [])) for o in exec_colab.cells[1].get("outputs", []) if o.get("output_type") == "stream"
        )
        results["MRAD_v2_eval_all_heads_gpu_colab_mode"] = {
            "status": "CPU_DRY_RUN_PASSED",
            "elapsed_s": elapsed_c,
            "detected_runtime_colab": ("Runtime: colab" in c0_text),
            "printed_credential_instructions": ("COLAB CREDENTIAL INSTRUCTIONS" in c0_text or "estimated_units" in c0_text),
            "errors": c_errs,
        }

    report = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "execution_mode": "CPU_DRY_RUN (DRY_RUN=True on temp copy; zero GPU execution)",
        "notebooks": results,
    }
    os.makedirs(AUDIT_V2_DIR, exist_ok=True)
    out_p = os.path.join(AUDIT_V2_DIR, "NBCLIENT_DRYRUN_REPORT.json")
    with open(out_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    print("NBCLIENT DRY-RUN REPORT WRITTEN:", out_p)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_dryrun()
