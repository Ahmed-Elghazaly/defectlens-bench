# T0b · fresh-data test of label-free fusion fixes (backlog TASK-60, registry EXP-T0b-gated)

Purpose: T0 (zero-shot AnomalyVFM + 1-shot SubspaceAD) failed its rule because SubspaceAD is miscalibrated on MPDD's
shiny brackets and fixed weights cannot notice (ENHANCE.md §5, `../t0_fusion/diagnose.py`). The fixes found there were
designed on MPDD and VisA, so they are tested here, with every rule fixed before running, on MVTec AD (15 classes)
and BTAD (3 classes), which T0 never touched. Transductive track: the fixes look at the unlabelled test photos of a
product; no label of these datasets is used.

Variants (per class and draw): Z, R_pca (T0's SubspaceAD), R_boot (SubspaceAD fitted on the good photo + its 30
rotations + the 20% of test photos AnomalyVFM finds most normal, two folds so no photo scores itself), F3 (rank
average), **G1 (primary: rank(Z) + max(0, Spearman(Z, R)) x rank(R))**, G2 (gated sum of standardised scores),
G3 (gate from AnomalyVFM's top/bottom 20% as pseudo-labels), B_F3 and B_G1 (with R_boot); pixel PG and PB for draw 42.
Code: `main.py` = T0's functions copied byte for byte by an assembler (tests compare the source) + the new parts.
Inputs (SHA-256-checked): P7 maps (`nanonanite/anomalyvfm-repro-gpu8`), MVTec AD archive (`adaptclip-repro-data`),
BTAD archive (`adaptclip-repro-data2`), shared evaluator (`anomalyvfm-repro-code`). Outputs: `/kaggle/working/t0b/`.
Tests: `uv run --no-project --python 3.12 --with pytest --with torch --with torchvision --with transformers --with opencv-python-headless --with scikit-learn --with scipy --with pandas pytest tests/enhance/test_t0b_gated.py -q`
Run: `uvx --python 3.12 --with six kaggle kernels push -p experiments/enhance/t0b_gated` (MODE smoke first, then full).
