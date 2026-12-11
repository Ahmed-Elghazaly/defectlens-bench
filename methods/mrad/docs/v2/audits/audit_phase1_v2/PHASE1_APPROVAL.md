# PHASE 1 APPROVAL & AUTHORIZED SCOPE (`MRAD v2`)

- **Approval Timestamp:** `2026-12-07`
- **Authoritative Spec:** `MRAD_V2_MASTER_SPEC.md` (`V-FINAL-UNIFIED-R5`) & `audit_phase0/IMPLEMENTATION_PLAN.md`
- **Authorized Scope:** **PHASE 1 ONLY** (local CPU engineering, unified `src_v2/`, `METRICS.md`, `tests_v2/`, offline-capable `KAGGLE_READY_V2/` notebooks, `audit_phase1_v2/` verification reports, full local `pytest` + `nbclient` CPU dry-runs, then **STOP** before Phase 2).
- **Explicit Exclusions:** ZERO model retraining, ZERO Phase 2 experiments (`MRAD-FT+` / `MRAD-CLIP+`), ZERO package installs, ZERO dataset downloads, ZERO local GPU execution (local environment verified CPU-only: `torch 2.15.0+cpu`, `cuda_available = False`).

---

## Verified GPU Budget & Target Compute Environment

- **Kaggle Weekly GPU Quota (Verified from Kaggle UI):** **`29.0 h` remaining** (out of `45 h` weekly availability; resets weekly with `30 h` minimum).
- **Colab Pro (Verified from Colab UI):** **`391.16` compute units available** (`A100 GPU High-RAM`, `L4`, and `T4` accelerators available).
- **Target Per-Session Caps:**
  - Kaggle `T4×2` (Internet OFF `"Save & Run All"`): `≤ 4.0 h` target per session (hard platform cap `9.0 h`), `< 20 GB` `/kaggle/working`.
  - Colab Pro `A100 GPU High-RAM`: `≤ 2.0 h` target per session, with Google Drive & `kagglehub` input modes.
- **Colab Unit Cost Formula:** `estimated_units = estimated_hours × live_UI_burn_rate` (parameterized only — user reads exact live burn rate per accelerator from the Colab UI; zero invented burn rates).

---

## Immutable Workspace Contract

The following paths remain **100% byte-identical** throughout Phase 1 (verified via SHA-256 before and after Phase 1):
- `./src/` (`20` files)
- `./ref_repo_1fedf0e/` (`HEAD = 1fedf0e613343bdfa525889c800454c41b0394f7`, zero tracked modifications)
- `./KAGGLE_READY/` (`4` notebooks)
- `./thesis_outputs/`
- `./audit_phase0/` (`10` deliverables + `decoded_src/`)
- `./audit_phase1/` (pre-existing secondary audit artifacts)

---

## Mandatory Phase 1 Requirements

1. **Kaggle Backfill Inputs (`MRAD_v2_backfill_cpu.ipynb`):**
   - `ahmed03aymann/mrad-baseline-gpu`
   - `ahmed03aymann/mrad-reverse-visa-gpu`
   - `ahmed03aymann/mrad-extra-datasets-groupb-gpu`
   - `ahmed03aymann/mrad-ksdd2-results`
   - Note: Kaggle attaches latest committed version only; verify every artifact SHA-256 against `run_manifest.json` / `.meta.json` and flag mismatches as `VERSION_MISMATCH_REJECTED`. Resolve Reverse `VisA` `UNTRACEABLE` status only once verified.
2. **Colab Dual Input Support:** Support Google Drive mounts and `kagglehub` cleanly with non-crashing Kaggle credential pre-flight checks and exact user setup instructions.
3. **Small-to-Large Ordering, Session Budget Guard & Ready Batch Profiles:**
   - Profiles: `small`, `medium`, `large` (`mvtec` / `visa` / `br35h` / `dagm`), `all_small_to_large`, each with `Unverified Projection` runtime estimates.
   - Atomic per-dataset completion manifests + clean stop before starting a dataset that would exceed session cap.
4. **Slug-Agnostic 18-Dataset Adapters (`max_depth=8`, Non-Failing Split Diffs & `TEAM_SPLIT`):**
   - Emit `MATCH_PAPER` or `DIFFERS_FROM_PAPER (Δ)` without hard-failing on count diffs; tag non-paper splits `"team split, not paper-comparable"`; hard-fail ONLY on genuine integrity defects. Support optional `TEAM_SPLIT` manifest with SHA-256 recording and emit `SKIPPED_DATASETS.csv`.
5. **Mandatory On-GPU Shared-Backbone Equivalence Hard-Stop Gate:**
   - Select 8 deterministic real normal+anomalous images per head (`TF`, `FT`, `CLIP`), run original `src/test_mrad` vs `src_v2` shared-backbone end-to-end, assert numerical equivalence across preprocessing, postprocessing, `518×518` maps, and image scores, and hard-stop on failure.
6. **Python `3.11–3.13` & PyTorch `2.4–2.11` Compatibility:**
   - Every `.py` file and extracted notebook code cell must pass `ast.parse(..., feature_version=(3, 11))` + PEP 701 f-string check + `py_compile`.
7. **Default Safety Switches:** Shipped notebooks have `DRY_RUN = False` and `RUN_DIAGNOSTICS = False`.
