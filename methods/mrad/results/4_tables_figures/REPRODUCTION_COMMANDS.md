# MRAD v2 Reproduction & Verification Commands

## 1. Local CPU Verification (`pytest` + Python 3.11 AST + Immutability + `nbclient` Dry-Runs)
```bash
python -B -m pytest tests_v2 -v -p no:cacheprovider
python -B -X utf8 tests_v2/run_nbclient_dryrun.py
```

## 2. Rebuild Unified `KAGGLE_READY_V2/` Notebooks & Bundle
```bash
python -B -m src_v2.notebook_builder
```

## 3. Execute Phase 3 Master Export (`0 GPU`)
```bash
python -B -c "from src_v2.phase3_master_export import run_phase3_master_export; run_phase3_master_export(workspace_root='.')"
```

## 4. Frozen Wave 2 Configs
- `configs/final_ft_plus.yaml` (SHA-256: `3f9cdfb5c473d0525458695f21f8553c7021ac3bc9f51ea3dc35c7575b4c3573`)
- `configs/final_clip_plus.yaml` (SHA-256: `e2991a28995b6751a335c0b7fac06fe2613f1eada77d9982423f46b7dc75d0e7`)
