# STATE (updated 2026-12-07)

Goal: reproduce AdaptCLIP (arXiv 2505.09926v2) faithfully on Kaggle. Step A official checkpoints, Step B
retraining (1 seed for now). MVTec AD + VisA first, other datasets later. Plan: PLAN.md. Facts: docs/KNOWLEDGE.md.
Rules: AGENTS.md + CLAUDE.md. Fully separate from DefectLens (do not touch that folder).

Phase 0 (Mac setup) DONE. Kaggle CLI: always `scripts/kaggle.sh` (KNOWLEDGE §5). Kaggle runs have standing
approval (DECISIONS 2026-11-22), private only, registry entry first.
Upstream: submodule third_party/AdaptCLIP @ 354d9e3. Our code: src/adaptclip_repro/, patches/0001-0005,
tests/ (506 pass). Env: pyproject.toml + uv.lock -> env/requirements.lock.txt (hashed). Code bundle on Kaggle:
nanonanite/adaptclip-repro-code, latest version = commit 7e082b8 (verified remote = local; gpu9-v2 ran on it).

## Results so far (all measured; ledgers/RESULTS.csv, docs/REPORT.md section A)
- Step A DONE, both directions PASS. MVTec->VisA (gpu1-v2): all |delta| <= 0.2. VisA->MVTec (gpu2-v1): all 8
  headline numbers equal to Tables 1-2 (delta 0.0); largest per-class difference 0.4.
- Step B DONE (one training run per dataset, seed 10; REPORT sections B-C): MVTec-trained -> VisA I-AUROC
  85.2/90.2/91.9/92.8 (0/1/2/4-shot) vs paper 84.8/90.5/92.2/93.1, P-AUPR 25.6/37.3/39.4/40.6 vs
  26.1/38.9/40.7/41.8 (gpu2-v1). VisA-trained -> MVTec I-AUROC 92.5/94.9/95.9/96.9 vs 93.5/94.5/95.7/96.6,
  P-AUPR 38.4/54.5/55.7/57.7 vs 38.3/53.7/55.1/57.2 (gpu3-v1). Gaps concentrated in few classes (VisA pcb1
  pixel -7 to -11 vs authors' checkpoint; MVTec capsule zero-shot I-AUROC -8.8). No pass rule; hypotheses in REPORT C.
- Determinism across sessions: identical (gpu3-v1). Resume across sessions at full scale: works (gpu3-v1).

## PHASE 5 DONE (BTAD, MPDD, KSDD, DTD, Br35H, Kvasir, Endo; both checkpoints; numbers in ledgers + REPORT)
data2-v1, gpu5-v1/v2, gpu6-v1, gpu7-v2, gpu8-v1 (Br35H normal-only references). Authors' weights PASS everywhere
except KSDD P-AUPR (split exception) and Kvasir/Endo few-shot (-4..-5 P-AUPR, unexplained). DECISIONS 2026-11-30/12-01.

## NEXT (in order)
0. PHASE 7 DONE 2026-12-07 (owner request; DECISIONS 2026-12-07; branch u/P7-fullmetrics merged into main).
   Combined table docs/PHASE7_TABLE.md (AdaptCLIP gpu9-v2 + AnomalyVFM P7-gpu8-v1; 17 sets x 10 shared metrics;
   seed spread; image-level 95% bootstrap intervals). gpu9-v2: 195.7 min, parity 1,314 values 0 fail (max 0.0026
   pp), 2,900 RESULTS rows, maps 11.17 GB on Kaggle (outputs/gpu9-v2/P7/MAPS_INDEX.json). AnomalyVFM: parity 29/30,
   MPDD bracket_white AUPRO miss (-0.207 pp) checked = ADEval binning, accepted by the owner.
   Table fixes 2026-12-07: KSDD test sets differ between the two repos (340 strips vs 399 images; noted in the
   table); image intervals no longer printed from AnomalyVFM's placeholder labels on the 6 pixel-only sets.
   Few-shot < zero-shot on HeadCT/BrainMRI/Br35H explained from saved scores: the few-shot anomaly map (REPORT D).
1. gpu4 (A1 proof + training seeds) was CANCELLED on Kaggle (started 15:02 UTC 2026-11-23, empty log, no output;
   not by Claude). Ask the owner whether they cancelled it and whether to relaunch (bundle must be rebuilt: the
   current commit differs from 7e082b8).
2. Phase 6 next: B1 distinct references + A2 fp16 measurement (evaluation only), then B4, then B2.
3. Owner asked (2026-11-23) about a SubspaceAD baseline (CVPR 2026, training-free DINOv2 + PCA,
   github.com/CLendering/SubspaceAD): answered "much easier than AdaptCLIP"; not in PLAN; owner to decide.

## NEEDS OWNER
- gpu4 (A1 proof + training seeds, ~6-8 GPU-h [E]): owner 2026-12-07 "we'll see it later"; ask again next session.

## LAST RUNS (ledgers/RUNS.csv)
data3-v1..v3 (errors, fixed: KSDD2 duplicate file, two DAGM trees, DAGM split), data3-v4 OK (1.3 min).
gpu9-v1 error (23.6 min); gpu9-v2 ok (195.7 min); AnomalyVFM P7-gpu8-v1 (112.6 min). GPU this week ~19.2 h [E: 13.7 + 0.4 + 3.3 + 1.9].

## NOT VERIFIED YET
A1 on the GPU (gpu4). Observed 2026-12-07: a second GPU notebook on this account waits QUEUED while one runs
(AnomalyVFM gpu8 queued behind gpu9); after gpu9-v1 ended both stayed QUEUED >1.5 h (cause unknown: Kaggle
capacity or another session on the account [unverified]).
