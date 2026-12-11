# STATE (updated 2026-12-03, session 2: owner's guide and slide deck; no new runs)

Goal: reproduce AnomalyVFM (CVPR 2026, arXiv 2601.20524v2) on Kaggle, fast and faithfully: released code first
(Step A: released checkpoints vs the authors' results files; Step B: retrain RADIO), then the paper's settings.
RADIO fully; DINOv2/CLIP/SigLIP2 evaluated only. MVTec AD + VisA first. Plan: PLAN.md. Facts: docs/KNOWLEDGE.md.
Rules: AGENTS.md + CLAUDE.md. Separate from DefectLens; AdaptCLIP-Repro is a read-only source of patterns (K§6).
Owner's guide: docs/GUIDE.md (2026-12-01). Owner's slide deck (private artifact, 12 slides, tables only, no model
pictures; picture run V-viz cancelled 2026-12-03): https://claude.ai/artifact/LGbmZvbz3kRdrt1xXgk2L5

Phases 0-3 done; Phase 4 part 1 and medical part done. **Step A reproduced** (A1-gpu1-v2-*, P4/M released runs): the
released checkpoints = authors' files within 0.07 pp (MVTec AD, VisA; RADIO also on 4 more industrial and all 9
medical sets ≤ 0.03 pp; ClinicDB and Kvasir on the whole sets from figshare, GPU session 6, REPORT C.5).
**Step B measured** on 6 datasets (REPORT B-C, K§1.3): our code-config retrain = released RADIO within 0.22 pp on
every dataset mean but MPDD I-F1 (+0.61); our paper-config retrain vs Table 2: image level mostly close, pixel F1
far below on all 6 (−7 to −28); leading hypothesis: the unclipped confidence-weighted loss (REPORT C.2).
Pins: AnomalyVFM 4da96b4, RADIO fbd19ec, dinov2 7b187bd (third_party/, SHA-256 manifests in patches/<tree>/);
CLIP / SigLIP2 HF revisions ce19dc91 / cc24074f (patch 0008). Patches 0001-0009, all off by default.
Git: `main` (private remote Ahmed-Elghazaly/anomalyvfm-repro). Kaggle: standing approval for private runs;
CLI only via scripts/kaggle.sh. Owner 2026-11-29: correctness over usage pacing (DECISIONS).

## Kaggle assets (all private)
- code: dataset nanonanite/anomalyvfm-repro-code v14 (commit 74f6b6c); rebuild + version from HEAD before each run
  (`python -m anomalyvfm_repro.bundle build --out DIR`, `datasets version -p DIR -m .. -r tar -t`, `bundle remote`).
- weights: notebook output nanonanite/anomalyvfm-repro-weights v2 (9 files, DATA.csv).
- sample: nanonanite/anomalyvfm-repro-sample v2: synth/ = code-config 6,400 images + 3,201 masks (CRC-checked);
  lists (code fcf08793…, paper 109ae2ed…) identical on Mac and Kaggle.
- evalsets: nanonanite/anomalyvfm-repro-evalsets v1: sets/{mvtec,visa} (6,345 files). ANOMALYVFM_DATA_ROOT=<mount>/sets.
- GPU sessions: gpu1 v2 (outputs/G1-gpu1/v2), gpu2 v1 (outputs/B-gpu2/v1; its output keeps both trained model.pkl,
  DATA.csv), gpu3 v1 (outputs/B-gpu3/v1), gpu4 v1 (outputs/P4-gpu4/v1). Evaluate the paper model only with
  configs.eval_flags("paper"); gpu5 v1, gpu6 v1 (outputs/M-gpu5/v1, M-gpu6/v1). Phase 4 data: AdaptCLIP-Repro
  data2 output, attached read-only (DATA.csv); medical: nanonanite/anomalyvfm-repro-medical v1 output
  (MEDICAL_MANIFEST.json, DATA.csv); polyp: dataset nanonanite/anomalyvfm-repro-polyp v1 (figshare DataSet.zip as .raw).

## NEXT (critical path)
0. PHASE 7 (owner 2026-12-07, DECISIONS 2026-12-07; branch u/P7-fullmetrics): shared 10-metric evaluator from
   AdaptCLIP-Repro (vendored byte-identically, hash test) -> parity gate against ledgers/RESULTS.csv -> released
   RADIO + our code-config retrain (seed 12), zero-shot, 17 datasets (adds KSDD2, DAGM) -> 256x256 fp16 maps on
   Kaggle -> ledgers. The combined table lives in AdaptCLIP-Repro docs/.
   2026-12-07: code/tests done (branch u/P7-fullmetrics pushed); AdaptCLIP-Repro data3-v4 manifest committed
   (outputs/P7-data/). P7-gpu8-v1 DONE 2026-12-07 (112.6 min; outputs/P7-gpu8/v1; RUNS row; maps 6.27 GB on
   Kaggle): PARITY FAIL 29/30 -- released MPDD bracket_white AUPRO-0.3 88.41 -> 88.20 (-0.207 pp > 0.2); image
   metrics and F1-PIXEL exact (0.0) everywhere, only ADEval-binned metrics move. Owner: check, then accept; check
   done (scripts/p7_aupro_check.py; DECISIONS 2026-12-07) -> accepted. RESULTS rows P7-gpu8-v1-{released,code}
   (+ _pranet_colondb) written. PHASE 7 DONE: combined table AdaptCLIP-Repro docs/PHASE7_TABLE.md (gpu9-v2 + P7-gpu8-v1).
1. Phase 4 medical part done (owner 2026-12-01: "Medical sets first"; K§3.4): sessions 5 (nine sets) and 6
   (ClinicDB + Kvasir whole sets from the owner's figshare download) recorded; report.SUPERSEDED replaces session
   5's subset rows. Branch u/P4-polyp: full suite passed at 3a62ea9; merged into main.
2. Afterwards (owner decides): KSDD2 + DAGM; MVTec 3D-AD; the clip test; AdaptCLIP's medical sets (AdaptCLIP session).
Env (Mac): `MACOSX_DEPLOYMENT_TARGET=13.0 uv sync --locked --python-platform aarch64-apple-darwin`; tests
`uv run pytest -q -m "not slow"` (~2.5 min), full suite ~25 min. Lock: uv.lock b00c034a….

## NEEDS OWNER
- none now (NEXT 2 later).

## LAST RUNS
M-gpu6-v1 (15.6 min): ClinicDB 612 + Kvasir 1000: released matches both; code = released; paper short (P-F1 −7, −12).
M-gpu5-v1 (43.3 min): released matches 7 of 9 (subsets on the other 2); code = released; paper short on pixel F1.
P4-gpu4-v1 (26.7 min): released matches on all 4; code = released; paper short.
B-gpu3-v1 (33 min), B-gpu2-v1 (545 min): Step B. Kaggle GPU hours this project: ~12.2 (elapsed times). The
account is shared with AdaptCLIP-Repro (30 h/week in total; Kaggle's own counter not read).

## BLOCKERS
none

## NOT VERIFIED YET
why the paper config's pixel scores fall short (REPORT C.2: hypotheses, none tested); seed-to-seed spread (one run
per config, as the authors); why the Kaggle-reconciled DINOv2 file's hash differs from the Mac's (K§3.1); T4 bf16
in hf_model.py (not used for numbers); that the replayed sample equals the authors' run (indirect: served logs = lists,
and the code retrain matches). Full suite incl. slow tests: 448 passed, 1 skipped (network) at 3a62ea9.
