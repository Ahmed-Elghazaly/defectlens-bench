# KNOWLEDGE — every fact this reproduction depends on (one place; other files link here)

Purpose: the single store of facts about AnomalyVFM, its official code and assets, the data, Kaggle and the
environment. PLAN.md says what to do; this file says what is true. Cited as K§n.

Labels: **[V]** verified by Claude from the primary source on the date given · **[P]** reported by the paper
(arXiv 2601.20524v2) · **[C]** read in the official code at the pinned commit (§2) · **[I]** inherited from the
DefectLens paper note (`reference/anomalyvfm-2026_note.md`, read 2026-10-15/16, not re-fetched) · **[A]** measured
in the sibling project AdaptCLIP-Repro on the same Kaggle account (`~/Downloads/AdaptCLIP-Repro/docs/KNOWLEDGE.md`)
· **[E]** estimate, not measured · **[?]** unverified: check before relying on it.

Seed of this file: written 2026-11-29 by Claude in the DefectLens chat, after a full read of the official training,
test, model, decoder, PEFT, dataset and hub/HF code at the pinned commit, fresh checks of every Hugging Face asset
and of the synthetic dataset's zip directory (read over HTTP; 3 files fetched and CRC-checked), and the DefectLens
note on the paper. No model has been run. No number in this repo is a measured result yet.

---

## 1. The paper
- *AnomalyVFM — Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors*, Matic Fučka, Vitjan
  Zavrtanik, Danijel Skočaj, CVPR 2026, arXiv [2601.20524v2](https://arxiv.org/abs/2601.20524) (paper licence
  CC BY 4.0) [V 2026-10-16 via note]. Local copies (git-ignored): `reference/paper/`.
- Full structured note with every table: `reference/anomalyvfm-2026_note.md` (its §§10–12 discuss DefectLens
  leakage and ideas: ignore here). All 737 printed numbers: `reference/paper_numbers.csv`.

### 1.1 Method in plain words [P]
1. **Synthetic training data (no real product images):** FLUX generates a normal image (1024²) from a prompt
   "close-up photo of [object] … [texture] background"; IS-Net finds the foreground; a random rectangle (50–350 px)
   on the foreground is inpainted (RePaint-style) with an anomaly description; DINOv2 feature differences between
   the two images give the mask; pairs whose max difference ≤ 0.3 are rejected (~30 % rejected).
2. **Detector:** a frozen vision foundation model (default RADIOv2.5 ViT-L/16, 768² input → 48×48 patch grid)
   with low-rank adapters in the attention (Q, V and output projection), a small conv decoder for the anomaly map
   and a confidence map, and a linear image-score head on the CLS/summary tokens.
3. **Loss:** focal loss for the image score; for the map, L1 + 5·focal, weighted by a learned confidence
   C = 1 + exp(c) with a −0.1·log C term.
4. **Zero-shot use:** one forward pass per test image; no reference images, no target training.

### 1.2 Paper settings vs released code (the two targets of this project)
| Item | Paper [P] | Released code [C] (README: "more stable configuration … will be presented in a follow-up paper") |
|---|---|---|
| Adapter | LoRA rank 64 on Q, V, out-proj | **DoRA** rank 64 on Q, V (inside `qkv`) and `proj` (`--peft-type dora` default) |
| Train steps | 500, batch 32, AdamW, lr 1e-4 | 200, batch 32 = 8 × 4 accumulation, AdamW lr 1e-4, weight decay 1e-2, seed 12 |
| Decoder | 2 upsampling blocks | `num_up_layers = 1` **hard-coded** in train.py and test.py |
| L1 term | L1(M_o, M_GT) | L1 on `sigmoid(mask).clip(0.1, 0.9)` (comment: "makes training extremely more stable") |
| Data | 10,000 images, FLUX + DINOv2 filter; not among the released files (below) | released 28,203 pairs, FLUX.1-krea-dev + DINOv3 filter (§3.2) |
| Map smoothing | not stated | mean filter, kernel 5, at test time (`--mean-kernel-size`) |
| Paper weight decay, image-score source | not stated | wd 1e-2; image score from summary tokens (RADIO: 3 summary tokens → 3×1024 input) |

- **The paper's data vs its training length** [V paper text `reference/paper/2601.20524v2.pdf.txt` and README, read
  2026-12-03]: the paper says "A synthetic dataset of 10,000 images was generated for all experiments" and trains
  "500 iterations with a batch size of 32" (16,000 draws), so images repeat; it states neither how, nor whether
  "10,000 images" counts single images or normal/defect pairs. The authors never say that set is unreleased: the
  README says generation changed ("a more stable hyperparameter configuration for both synthetic dataset generation
  and model training"; "Current setup uses FLUX.1-krea [dev] and DINOv3 ViT-L/16"), and the only published set is
  the DINOv3-filtered 28,203 pairs [inference: the paper's 10,000 are not published]. Our paper-config run draws its
  16,000 from the 56,406 released images, so none repeats.

### 1.3 Targets (reported numbers; percent)
| | MVTec AD I-AUROC / I-F1 / P-AUROC / P-F1 | VisA I-AUROC / I-F1 / P-AUROC / P-F1 | Source |
|---|---|---|---|
| Paper, RADIO (Table 2) | 94.9 / 94.1 / 92.7 / 45.2 | 93.6 / 90.1 / 96.2 / 31.2 | [P] |
| Released code, RADIO (`results/radio/industrial/*/result.csv`) | 96.4 / 95.2 / 92.0 / 49.2 | 92.9 / 88.9 / 95.8 / 32.0 | [C] |
The repo CSVs hold **per-class full-precision values for all 7 metrics** (I-AUROC, I-F1, I-AP, P-AUROC, P-F1,
P-AP, AUPRO-0.3) for every backbone (radio, dinov2, dinov3, clip, siglip2) and 12 industrial + 3D + medical
datasets: the Step A yardstick. Their 9-dataset mean for RADIO (I-AUROC 94.49) equals the README table (94.5), so
the CSVs belong to the README's checkpoints [V 2026-11-29, arithmetic]. Whether those are the Google Drive files or
the Hugging Face files (README: Drive files "slightly changed" on 2026-04-20 when HF was added) **does not matter for
RADIO, CLIP and SigLIP2: their HF and Drive files hold bit-identical tensors** [measured D1-weights-v2, 2026-11-29];
for DINOv2 the shared 582 tensors are identical and the Drive file has 48 extra (K§3.1).
- **Step A reproduced [measured A1-gpu1-v2-{radio,dinov2,clip,siglip2}, 2026-11-30]**: on a T4, fp16, the released
  checkpoints give every dataset-mean metric (all 7, MVTec AD and VisA) within **0.07 pp** of the repo CSVs (rule
  0.2 pp: "matches" for all 8 backbone × dataset pairs); only 5 of ~1,500 class × metric values differ by more
  than 0.2 pp (largest: DINOv2 VisA pcb3 I-F1 −0.63 pp, a threshold-based metric). Means (ours, %), I-AUROC /
  I-F1 / P-AUROC / P-F1: RADIO MVTec 96.45 / 95.20 / 92.04 / 49.23, VisA 92.89 / 88.87 / 95.75 / 31.96; DINOv2
  87.36 / 91.67 / 91.58 / 47.31, 89.29 / 85.44 / 94.47 / 31.41; CLIP 88.93 / 90.93 / 91.12 / 44.01, 88.77 / 85.32 /
  94.47 / 30.40; SigLIP2 95.83 / 94.93 / 93.15 / 50.53, 89.84 / 86.18 / 94.36 / 28.69. RESULTS.csv holds all rows.
  The patched test.py reproduces the unchanged official one byte for byte on the full RADIO run [G2-gpu1-v2].
- **Step B [measured 2026-11-30; tables in docs/REPORT.md B, hypotheses in C]**: our code-config retrain
  (B3-gpu2-v1-code) equals the released RADIO checkpoint within 0.11 pp on every dataset mean (all 7 metrics) and
  0.6 pp on every class: **the released checkpoint is reproducible from the released code and data**. Our
  paper-config retrain (B3-gpu3-v1-paper), I-AUROC / I-F1 / P-AUROC / P-F1: MVTec 93.82 / 94.13 / 87.67 / 33.62, VisA
  93.16 / 89.73 / 92.35 / 14.88 vs Table 2 94.9 / 94.1 / 92.7 / 45.2 and 93.6 / 90.1 / 96.2 / 31.2: image level
  close, **pixel level far below** (Table 2 not reproduced by the stated settings on the released data). With 2 up
  layers test.py scores masks at 192 × 192 (test.py:414; train.py:187 trains at the same size).
- **Phase 4 [measured 2026-11-30, P4-gpu4-v1-*; REPORT A, B, C.4]**: BTAD, MPDD, KSDD (original 399 images),
  DTD-Synthetic from AdaptCLIP-Repro's data2 archives. Data check: the loaders return every test image; (normal,
  defective) 451/290, 176/282, 347/52, 357/947. Released RADIO = authors' files within 0.032 pp on every dataset
  mean (A1 rule: all match). Our code-config model = released within 0.22 pp (MPDD I-F1 +0.61). Our paper-config
  model vs Table 2, P-F1: BTAD −12.97, MPDD −18.98, KSDD −7.31, DTD −28.35. KSDD's loader labels an image
  defective from the resized mask: 50 of 52 at 96 × 96, 52 at 192 × 192 [measured, data check].
- **Confidence-weighted mask loss [C train.py:226-234; P Section 3]**: `L_base * C - 0.1 * log C`, `C = 1 + exp(c)`;
  per pixel the minimising C is 0.1 / L_base. Training targets are exactly 0 / 1 (aux_dataset.py:33), so the code's
  `clip(0.1, 0.9)` keeps the L1 term ≥ 0.1 and the best C is its floor 1 [verified arithmetic]; without the clip the
  loss is unbounded below. Measured mask loss: code 0.201 → 0.108 (steps 0-24 → 175-199); paper 0.006 → −0.366
  (0-49 → 450-499), not monotonic [B2-gpu2-v1-*, rng.csv logs].

## 2. Official code (read in full 2026-11-29)
- Repo https://github.com/MaticFuc/AnomalyVFM, **pinned commit `4da96b493a0b12e4e380fa5bf6573c126342855c`**
  (2026-04-21, newest on 2026-11-29; 9 commits since 2026-01-27). **No licence file** [V 2026-11-29]: private use
  only; never publish copies of their code (our repo holds it as a submodule pointer and as private Kaggle bundles).
- Issues [V 2026-11-29], snapshot `reference/anomalyvfm_issues_2026-11-29.txt`: #1 closed (HF uploads, author);
  **#2 open, no reply: a user reports that many released images and masks are misaligned** (others aligned);
  #3 open (Papers-with-Code verification request).
- S1 recheck [V 2026-11-29, `gh api`]: `main` is still `4da96b4` (last push 2026-04-21); no tags or releases;
  licence still none; issues unchanged (#2 and #3 have 0 comments). A second branch `master` (`97c00276…`,
  2026-01-27) is the project web page (index.html, images, PDF) with unrelated history: not code, ignore.
- The `flux/` and `flux2/` folders are vendored generator code (only for data generation; not needed here).

### 2.1 Files that matter [C]
| File | Role / facts |
|---|---|
| `train.py` | Training loop (above settings). `--evaluate` defaults to **True** and evaluates on 9 industrial + medical test sets every 100 steps: always pass `--no-evaluate` (README does). Saves only the final `model.pkl` (keys model/decoder/predictor_state_dict). No AMP: fp32. No resume. |
| `test.py` | Already writes per-category metrics at full precision to `<out>/results.csv` and dataset means to `results_dataset.csv` (pandas `to_csv`, every digit). Evaluation. `fast=True` → **fp16 autocast**; batch 16; masks and GT at `feat_size·2 = 96×96`; GT resized from the full mask with `T.Resize` then `> 0.5`; prediction = sigmoid map, nearest-resize to 96², then **AvgPool 5×5**; metrics per class, then class mean, then dataset mean. `-k/--mean-kernel-size` has no type: a CLI value arrives as a string and breaks `AvgPool2d` (default 5 works). |
| Metrics in test.py | I-AUROC, I-AP (sklearn), I-F1 = max F1 over sklearn PR curve (+1e-10), P-F1 = same over all pixels; P-AUROC, P-AP, AUPRO-0.3 from **ADEval `EvalAccumulatorCuda` with 200 strips (binned)**, min/max taken from the data. |
| `models/radio.py` | RADIO via `torch.hub.load("NVlabs/RADIO", "radio_model", version="radio_v2.5-l", skip_validation=True)` — **unpinned GitHub main** at run time; or `radio_local.RADIOModel` when `use_local=True` (used by `hf_model.py`). No input normalisation in the transform (RADIO normalises internally); transform = `Resize((768,768))` + `ToTensor` (torchvision v2). |
| `hf_model.py` / `hubconf.py` | `AnomalyVFM.from_pretrained("MaticFuc/anomalyvfm_<bb>")` builds with `use_local=True` and runs under **bf16 autocast** (T4 has no native bf16: behaviour on T4 [?]). Not the path test.py uses. |
| `decoder.py` | BottleNeck (2 × conv3×3 + GroupNorm(32) + ReLU) + `n` blocks (Upsample ×2 [nearest default], conv, GN, ReLU ×2), 1×1 heads for map and confidence. GroupNorm is per-sample, so the micro-batch size does not change the maths. |
| `peft_local/` | `_add_attn_peft` wraps modules named `qkv` (Q and V only; K untouched) and `proj`; skips `patch_embed`. LoRA/DoRA A ~ N(0, 0.01²), B = 0, **alpha 1 → scaling 1/r = 1/64**. DoRA keeps per-row magnitudes initialised to the weight norms. Same random draws for LoRA and DoRA (identical shapes), so they consume the CPU RNG identically. |
| `aux_dataset.py` | Training data = sorted `glob("{path}/train/*/*.png")` → **56,406 samples** (28,203 ok + 28,203 bad, each one sample; corrected 2026-11-29 S5 from 56,408: session 0 counted a folder entry); bad → mask `ground_truth/bad/<id>.png`, > 0.5; ok → zero mask; masks resized to 96×96. |
| `datasets/*.py`, `datasets/dataset.py` | `DATASET_ROOT="./data/"` hard-coded; MVTec at `data/mvtec/<cls>/test/*/*.png` (+ `_mask.png`); **VisA at `data/visa/<cls>/test/*/*.JPG` with `ground_truth/<type>/<id>.png`** = the spot-diff "1cls" re-organised layout (not the raw archive). |
| `utils.py` | `torch_seed`: torch/cuda/numpy/random seeds, `cudnn.deterministic=True`, `benchmark=False`. |
| `aux_dataset.py` pitfalls [C, read 2026-11-29 S4] | `is_anom = "bad" in file` tests the **whole path**, and the mask path is `file.replace("train", "ground_truth")` (**every** "train" in the path). So the data root must contain neither "bad" nor "train" (e.g. a Kaggle dataset slug `…-train-…` breaks every mask path). The length of the sorted glob (56,406) drives the shuffle, so with only the needed 6,400/16,000 files on disk the glob must be replaced by the full sorted list (patch 0005). |
| `train.py` details [C, read 2026-11-29 S4] | `model.train()` on the backbone too (RADIO's CPE `pos_dropout` 0.1 then draws from the **CUDA** RNG, not the CPU one); `test()` during training only with `--evaluate`; final save only; the loader is `DataLoader(dataset, 8, shuffle=True, num_workers=4)` wrapped in a restart-on-StopIteration generator. |
| `requirements.txt` | ADEval 1.1.0 (pure-Python wheel, BSD-3 [V]), diffusers 0.37.0, einops 0.8.2, huggingface_hub 0.36.2, numpy 2.1.2, opencv_contrib_python 4.12.0.88 **and** opencv_python 4.11.0.86 (duplicate cv2), pandas 2.3.1, Pillow 12.2.0, scikit_learn 1.6.1, timm 1.0.25, **torch 2.10.0, torchvision 0.25.0**, tqdm 4.67.1, transformers 4.56.1. README: Python **3.10** (conda). |
| `results/<backbone>/<group>/<dataset>/result.csv` | The authors' per-class results (§1.3). |

### 2.2 The training sample the authors' run saw [C]
- Shuffled `DataLoader(batch_size=32/4=8, shuffle=True, num_workers=4)`; one run = 200 × 4 = **800 batches =
  6,400 samples** (paper config: 500 × 4 × 8 = **16,000**), all within the first epoch (56,406), so each sample is
  used at most once and only the first permutation matters.
- The permutation comes from the global CPU RNG after `torch_seed(12)`, model construction (hub RADIO build,
  PEFT init), decoder/predictor init, then the DataLoader iterator's own draws. So **replaying the exact script up
  to the loader** (same torch version 2.10.0, same RADIO code, same config) and recording the indices gives the
  exact list; decoder depth (1 vs 2 blocks) changes the RNG consumption, so each config has its own list.
- CPU-RNG order after `torch_seed(12)` [C]: RADIO hub build (timm init, then `load_state_dict`, which draws
  nothing) → `add_peft` → decoder → predictor → optimizer/scheduler (no draws) → `iter(loader)` draws the workers'
  base seed and the RandomSampler's seed, which fixes the whole permutation. Nothing in the training loop touches the
  CPU generator before that. So a replay = the real script on CPU with `.cuda()` as a no-op and a stub dataset of
  length 56,406, recording the first 800 (2,000) batches; it needs the RADIO checkpoint's `args` (inside the 1.1 GB
  weights file) because model construction depends on them.
- Replay tool (S5, `src/anomalyvfm_repro/replay.py`): runs the patched train.py with `.cuda()` as a no-op, the
  dataset class swapped for one that returns paths only (same file list and length; picklable for the 4 spawn
  workers) and the infinite loader replaced by a recorder that calls `iter(loader)` at the same moment as the
  official one. Tested: on a tiny stand-in backbone the replayed order equals the served-sample log of a real
  CPU training run, and two replays are byte-identical (`tests/test_replay.py`). Registry `S5-replay-mac`.
- Zip tool (S5, `src/anomalyvfm_repro/zipfetch.py`): range requests at dataset revision `0187207a…`, local header
  parsed per file, raw inflate, size + CRC-32 check, 4 retries with backoff, threads, atomic writes, verified files
  kept on re-runs; `file-list` writes the 56,406 sorted names for `--file-list`. Live fetch tested 2026-11-29.
- Memory knobs (patch 0005) [C RADIO fbd19ec + timm 1.0.25, read 2026-11-29]: **gradient checkpointing** =
  timm's `set_grad_checkpointing` on RADIO's ViT (RADIO's `_forward_cpe` honours it); timm 1.0.25 defaults to
  non-reentrant checkpointing (gradients reach adapters inside frozen blocks) and torch keeps the RNG state for the
  recompute, so values are unchanged (tested on a tiny timm ViT). **Micro-batches** keep the samples, their order
  and the loss mean (GroupNorm is per sample), **but** RADIO's patch generator has `pos_dropout = 0.1` (the
  `enable_cpe` default; RADIO builds it without overriding) and in `train()` mode draws `torch.rand(B, 1, 1)` on the
  GPU per forward: splitting 8 into 2 × 4 changes which images lose their position encoding for the rest of the run.
  So micro-batching is "statistically equivalent, not bit-identical": the second choice, only if checkpointing at
  batch 8 does not fit (G3). The checkpoint's `drop_path` value (another per-sample draw if > 0) is [?] until G3.
- **Seed: same as the authors (12) [C README.md:298 + train.py:57 `--seed` default 12, read 2026-11-30]**; the
  paper states no seed, run count, ± or repeated runs (its "Average" is over datasets) [V LaTeX source
  reference/paper/latex, grep 2026-11-30]; the README uses `--seed 12` for every backbone and results/ holds one
  file per backbone × dataset: **one training run per model**, its seed-to-seed spread unknown. The paper says
  training took ~2 h on one A100 [P §6]. What the
  same seed fixes: the CPU draws (adapter/decoder init, the sample order, §2.2 above) if the authors ran the same
  code on torch 2.10.0 [inference; their run is not observable]. GPU draws: PyTorch caps a random kernel's grid at
  SMs × blocks-per-SM, so the values depend on the GPU model only for draws above that cap [V v2.10.0
  `aten/src/ATen/native/cuda/DistributionTemplates.h` `calc_execution_policy`, 2026-11-30]; RADIO's training draws
  (`pos_dropout` keeps, CPE scale/aspect/position, `vit_patch_generator.py:166-225`) have B = 8 elements, one
  block on any GPU, so on an A100 they would equal ours [inference from source, unverified]. What it cannot fix:
  GPU arithmetic. On Ampere+ GPUs cuDNN convolutions may use TF32 by default (`torch.backends.cudnn.allow_tf32`
  defaults to True; matmuls default to full FP32) [V PyTorch v2.10.0 docs/source/notes/cuda.rst, 2026-11-30];
  the authors' code sets neither; a T4 has no TF32, so our convolutions run in full FP32. Plus kernel choice and
  summation order (G3: a resumed T4 run already differed by up to 2.4e-7; B1 measures two plain runs).

## 3. Assets [V 2026-11-29 unless marked]
### 3.1 Released checkpoints
| Asset | Revision | File / size / SHA-256 (LFS) |
|---|---|---|
| HF `MaticFuc/anomalyvfm_radio` (not gated, licence not stated) | `17654e763c8fae5ae1c44e2ec421a427783d6196` (2026-04-20) | `model.safetensors` 1,421,491,228 B, `50a219ba436ed656ad3c0405f9e81df8ad00b2e715c98be66d7e2edb62a83a37`; `config.json`: radio, 768, dora, rank 64 |
| HF `MaticFuc/anomalyvfm_dinov2` | `c7698cefc6415ca43c93c3e924e02f6863c57e73` | 1,359,454,756 B, `8055083c1883a2753b858bf8656138ddc7016b5e3430ebfdb8b977a550fae53f` |
| HF `MaticFuc/anomalyvfm_clip` | `557839ccb972b5d4fc7982ef6d9e129b1d1e6913` | 1,356,004,404 B, `fb275a935a95a8a9a4f7f570499ce3293227b8c26816cc883b47e66b9a8a3e75` |
| HF `MaticFuc/anomalyvfm_siglip2` | `60e2eb33c5cc3b635a9c7f4778b068809a32451a` | 1,891,817,428 B, `c2bec4960057acde36ab40616c037c314654a052e0d4ee4ea1334a8a3317cce3` |
| Google Drive `.pkl` (test.py's format) | ids in `download_checkpoints.sh`: CLIP `12tv3BktV6eKYqMV90pA9qNPA-Toe70mG`, DINOv2 `1KDd2iGY_IZ_CxNLKCLKxQ8LdpwtH_dFH`, DINOv3 `1TgCH0cJytsSsUil6GG1npcB_yd_z4crQ`, **RADIO `1jkQH_SlrD4arflLk8jXPjG-ErbZ7kEfm`**, SigLIP2 `10LcEZ0wnJpk-sSFdxazQs9wHXegg0eep` | Public (no sign-in) [V 2026-11-29]. Exact bytes / Drive last-modified, read with a 1-byte range request through the virus-scan confirm link: **radio 1,421,633,217 / 2026-04-20 11:06**, clip 1,356,156,781 / 2026-04-20 11:03, siglip2 1,891,992,621 / 2026-04-20 11:10, dinov2 1,359,562,843 / 2026-04-08 14:56, dinov3 1,354,988,795 / 2026-04-08 14:58 (so the README's 2026-04-20 "slight change" touched radio, clip and siglip2, not dinov2) [V]. SHA-256 (D1, computed on download; ledgers/DATA.csv): radio `d4f735e2…17ecf9a`, dinov2 `1bb95013…a0980d34`, clip `e7bee623…1671cc4`, siglip2 `401e0de5…693dfef`. Downloaded by `anomalyvfm_repro.assets` through the confirm form (no gdown) |
| RADIOv2.5-L base weights (for retraining) | HF `nvidia/RADIO` rev `10f0448935988a74dd59b4969ac520dbcd7db293` (2025-07-04), not gated, card licence `nvidia-source-code-license` | `radio-v2.5-l_half.pth.tar` 1,104,806,006 B, LFS SHA-256 **`50324e8cb086885126a896ad9ecbac46355cf0e4c1d8363763b01693a4618ff1`** [V 2026-11-29]. RADIO's `radio/common.py` fetches it from `…/nvidia/RADIO/resolve/main/radio-v2.5-l_half.pth.tar?download=true` with `load_state_dict_from_url(weights_only=False)` → cached as `$TORCH_HOME/hub/checkpoints/radio-v2.5-l_half.pth.tar`: pre-place it there after the hash check [C RADIO `fbd19ec`] |
| RADIO code | github.com/NVlabs/RADIO; **pin `fbd19ec1e68483482d7d96a59cb639880a8b33ed`** (2026-02-11, the newest commit on or before the AnomalyVFM pin date 2026-04-21; DECISIONS 2026-11-29 S1). main = `4ffaf15d0ff48197c194e306772bdb5fb92db230` (2026-10-06) | Load with `torch.hub.load(<local dir>, "radio_model", source="local", version="radio_v2.5-l")`. Diffs read [V 2026-11-29]: from `056609d` (2025-06-30) to `4ffaf15` (2026-10-06) the `radio_v2.5-l` path (no adaptors) gains no modules and no parameters (changes: new C-RADIOv4/RADIO1D entries, `neck_name`/`num_tokens` options defaulting to the old behaviour, `token_slot` for adaptors, a `backward` helper), so model construction draws the same random numbers and computes the same forward on any commit in that window |
| RADIO licence | "NVIDIA Source Code License for RADIO" (LICENSE at `fbd19ec`, 4,295 B, SHA-256 `b3db9dbf…c1965c`; the HF copy differs only in the year and whitespace) [V 2026-11-29, full text read] | §2.1 use/reproduce/derive/distribute; §3.1 any redistribution must carry the licence and keep notices; **§3.3 non-commercial only = "research or evaluation purposes only"**; §3.4 patent-claim termination. This private research reproduction is within it; every bundle that contains RADIO code keeps its LICENSE file |
DINOv3 needs Meta's gated weights and a local DINOv3 clone: out of scope (owner chose RADIO + evaluate others).
- **Base backbones that test.py builds before loading a DINOv2 / CLIP / SigLIP2 checkpoint** (the checkpoint then
  overwrites every backbone tensor; the base files are still downloaded at construction) [V 2026-11-29, pins by the
  RADIO rule: newest on or before 2026-04-21 06:54 UTC; DECISIONS 2026-11-29 base-backbone pins]:
  | Backbone | Code / repo pin | File, bytes, SHA-256 |
  |---|---|---|
  | DINOv2 `torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg")` | GitHub `7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c` (2026-02-24; main is `7764ea0f…` 2026-06-03), Apache-2.0 | `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth` 1,217,607,321 B (Last-Modified 2023-10-27); no published SHA-256 (record on download) |
  | CLIP `AutoModel.from_pretrained("openai/clip-vit-large-patch14-336")` | HF `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` (2022-10-04, = main), licence not stated | `pytorch_model.bin` 1,711,974,081 B, `c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801` (no safetensors in the repo) |
  | SigLIP2 `AutoModel.from_pretrained("google/siglip2-so400m-patch16-naflex")` | HF `cc24074f717b612951c2dead130904ab9b65a81e` (2025-02-21, = main), Apache-2.0 | `model.safetensors` 4,542,792,928 B, `11a61a2068800d5f4f35cb041c1fea25de86ce87725e4c97a9ed046d0b22c076` |
  Patch 0008 (done) loads DINOv2 from `third_party/dinov2` and passes the HF revisions.
- **Evaluation settings per backbone** [V 2026-11-29: README line 189 + each HF checkpoint's config.json]: image size
  RADIO 768, SigLIP2 768, DINOv2 672, CLIP 672 ("to get the same feature size": 48×48 tokens); all `peft_type`
  dora, `peft_rank` 64. test.py: `--model <bb> --image-size <size> -p <ckpt> -d mvtec_ad visa` (README line 238;
  kernel 5 and fp16 by default).
- HF repos `MaticFuc/anomalyvfm_dinov3` and `_tipsv2` do not exist publicly (API: not found) [V 2026-11-29]. All 4
  HF revisions and LFS hashes above rechecked unchanged on 2026-11-29 (S1).
- HF `anomalyvfm_radio/model.safetensors` header (60,376 B, read by range request) [V 2026-11-29]: 532 tensors,
  all F32 except one I64 (`model.net.summary_idxs`): 510 `model.net.*` (the full RADIO, incl. its
  `input_conditioner`, plus DoRA tensors `…attn.qkv.lora_{A,B}_{q,v}`, `…attn.proj.lora_{A,B}`, `….magnitude`),
  20 `decoder.*`, 2 `predictor.lin.*`. So it holds the same three parts test.py loads from the `.pkl`
  (`model/decoder/predictor_state_dict`); the key mapping (prefix `model.`, `use_local` vs hub module names) is
  checked in S4/G2.
- **D1 results [measured D1-weights-v2, Kaggle CPU, 2026-11-29; outputs/D1-weights/v2/checks/]**: HF vs Drive,
  tensor by tensor: radio 532/532, clip 629/629, siglip2 716/716 **bit-identical** (same names, shapes, dtypes,
  values). dinov2: 582 common tensors identical, the Drive `.pkl` (dated 2026-04-08, before the 2026-04-20 PEFT
  wrapper change) has 48 more: `model.net.blocks.<0-23>.attn.proj.weight` and `….attn.proj.layer.bias`. So the
  Drive dinov2 file does not load strict into the current test.py.
- **DINOv2 dry run on the Mac [measured 2026-11-29, CPU]**: the pinned model expects `blocks.N.attn.proj.layer.bias`;
  the HF file has `proj.bias` instead (24 missing keys: HF does not load strict either); the Drive file has
  `proj.layer.bias` plus duplicates `proj.weight` / `proj.bias` (48 unexpected). All 296 Drive tensors present in the
  pretrained DINOv2 are bit-equal to it; HF == Drive on the 560 shared tensors. The Drive dinov2 `.pkl` stores CUDA
  tensors (needs a GPU or map_location to load; the radio `.pkl` loads on CPU). `weights_check.reconcile` drops the
  48 duplicates after proving each equals the frozen pretrained tensor: the result (SHA-256 `99fa7157…1350`,
  1,359,579,823 B) loads strict through test.py (DECISIONS "dinov2 checkpoint reconciled").
- **DINOv2 reconcile on Kaggle [measured G1-gpu1-v2, 2026-11-30, CPU in the GPU session]**: same proof (48 dropped,
  all equal pretrained; 560 kept; strict load through test.py OK); A1 used this file. Its SHA-256 `4b178dba…1522`
  differs from the Mac's `99fa7157…1350` although the source bytes are the same (the Mac's Drive file = DATA.csv
  `1bb95013…`) and torch.save on the Mac is not time-dependent (same dict saved twice → same bytes; records carry
  no timestamps). Cause not found (the Kaggle file was in /tmp and is gone); the A1 match does not depend on it.
  To settle it if DINOv2 is used again: compare per-record CRC32s from `zipfile` on both sides, not the file hash.
  The Mac side's 588 records (file SHA-256 re-checked `99fa7157…1350`) are saved in
  `outputs/D1-dinov2-mac/reconciled_records.json`; the Mac's four DINOv2 files (5.30 GB) were deleted 2026-11-30
  (owner's yes). Drive and HF files can be re-fetched from the weights output (DATA.csv), the base from its URL.
  test.py's own loading code (unchanged lines, strict) accepts **both RADIO files** with the hub-built RADIO
  (patch 0004): the HF names fit test.py's model, so patch 0007 needs no key map.

### 3.2 Released synthetic training data
- HF dataset `MaticFuc/AnomalyVFM_Synthetic_Dataset` (not gated, card licence MIT, last modified 2026-04-20):
  one `dataset.zip` of **93,805,724,049 B** [V]; revision `0187207aba275abc207f6edf9c1fa409851a07e2`, LFS
  SHA-256 `37be2d8194f927302a8c6e1446150396d8df9dee777716648be87684c9ae3b94` (whole file; we never download it,
  so range pulls are pinned by the revision in the URL and per-file CRC-32) [V 2026-11-29, S1].
- Its central directory (read over HTTP 2026-11-29, 11,814,733 B at offset 93,793,909,218; ZIP64) lists
  **84,615 entries**: `synthetic_dataset_flux_filter_dinov3/train/ok/` 28,203 PNGs (47.09 GB),
  `train/bad/` 28,203 (46.83 GB), `ground_truth/bad/` 28,203 masks (+ 6 folder entries = 84,615; recounted
  2026-11-29 S5, `tests/test_zipfetch.py`) (0.05 GB), 1024×1024 PNGs, deflate, flags 0
  (no data descriptors). Saved as `reference/synthetic_zip_index.csv` (name, local_header_offset,
  compressed_size, uncompressed_size, method, crc32, flags) [V].
- **Single files can be pulled with HTTP range requests** (read 30-byte local header, skip name+extra, inflate raw
  deflate, check CRC-32): tested on 3 files from the Mac, all CRC OK, ~1–2 s each sequentially [V 2026-11-29].
  So the 6,400 / 16,000 needed images (≈10.7 / 26.7 GB) can be fetched without the 94 GB download.
- **HF rate limit [measured D2-sample v1 + headers read 2026-11-29]**: each `huggingface.co/.../resolve/...` request
  counts against a "resolvers" quota of **3,000 per 300 s** (fixed window; response headers `ratelimit` /
  `ratelimit-policy`). D2 v1 sent ~12 range requests/s through the resolve URL: 9,169 of 9,601 files arrived in
  ~13 min, 432 failed with HTTP 429 after 5 tries. The resolve URL answers 302 to a signed CDN URL
  (`us.aws.cdn.hf.co`, `Expires` ≈ 60 min ahead) that serves ranges itself with no rate-limit header; `zipfetch`
  now resolves once per ~55 min and sends all ranges there (403 → resolve again; 429 → wait Retry-After).
- D2 replay on Kaggle's CPU = Mac replay, byte for byte, for both configs [measured D2-sample v1 and v2].
- **Pull throughput [measured D2-sample v2, Kaggle CPU, 16 threads, CDN URL]**: 9,601 files / 10.66 GB in 244 s =
  39 files/s, 43.7 MB/s, 1 resolve, every CRC-32 OK. So the paper config's 24,014 files (~26.7 GB) take ≈ 10-11 min:
  pull them into /tmp at the start of the GPU session (PLAN), no extra CPU notebooks needed [E from the measurement].
- Open issue #2: masks reported misaligned for some images (§2). Faithful runs use the data as released; a
  quick alignment audit on a sample is a useful side check, not a fix.

### 3.3 Test data
- MVTec AD and VisA archives are **already on this Kaggle account** as the output of the AdaptCLIP-Repro data
  notebook `nanonanite/adaptclip-repro-data` v1 [A]: `mvtec_anomaly_detection.tar.xz` 5,264,982,680 B, SHA-256
  `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`; `VisA_20220922.tar` 1,929,840,640 B,
  `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`; spot-diff `split_csv/1cls.csv` (commit
  `2a692ab575001cbde74d402d897a7286086c6199`) 660,329 B, `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`.
  Attach with `kernel_sources` and re-check the hashes in every run. Licences: MVTec AD CC BY-NC-SA 4.0, VisA
  CC BY 4.0: private only.
- VisA must be re-organised to the 1cls layout (`<cls>/{train/good, test/good, test/bad, ground_truth/bad}`) with
  spot-diff's own `utils/prepare_data.py --split-type 1cls` at the pinned commit [C: AnomalyVFM's VisA loader
  expects it]. Both files are kept byte-identical in `reference/spot-diff/` (script SHA-256 `bb87854a…89e6f`,
  Apache-2.0; split `a48557e6…`) and run unchanged by `anomalyvfm_repro.visa.prepare`, which then checks every
  per-class count against the split. The split holds 10,821 rows: train 8,659 normal, **test 962 normal + 1,200
  anomalous** [V 2026-11-29, counted]; every anomalous test row has a mask. The script copies images byte for byte
  and sets every non-zero mask pixel to 255. Tested on a tiny fake archive read back by `datasets/visa.py`.
- **Path pitfall in the test loaders** [C `datasets/mvtec_ad.py`, read 2026-11-29 S4]: `is_anom = "good" not in file`
  (whole path) and `mask_file = file.replace("test", "ground_truth").replace(".png", "_mask.png")` (every "test").
  So the MVTec root must contain neither "good" nor "test" (e.g. `/kaggle/tmp/test_sets/` breaks every mask path).
  BTAD uses "ok" and the same "test" replace; VisA (`datasets/visa.py`) has the same "good"/"test" rule.
  `anomalyvfm_repro.visa.check_data_root` refuses roots containing train/test/good/bad. Our CPU test keeps paths
  relative (`./data/…`) for this reason.
- **Prepared test sets [measured D3-evalsets-v1, 2026-11-29]**: `nanonanite/anomalyvfm-repro-evalsets` v1 output
  `sets/mvtec/<cls>/{test,ground_truth}` (2,983 files) and `sets/visa/<cls>/{test,ground_truth}` (3,362 files,
  spot-diff 1cls); set `ANOMALYVFM_DATA_ROOT=<mount>/sets` (patch 0001). Counts: MVTec 467 good + 1,258 defective
  (every defect has its mask); VisA 962 + 1,200. AnomalyVFM's own loaders read 1,725 (1,258 anomalous) and 2,162
  (1,200 anomalous) samples, every mask file opened. Per-file SHA-256 in EVALSETS_MANIFEST.json (tree
  `4a7f1e90…f781`). Note: `loader_check.json`'s "anomalous_with_mask_pixels" counts masks still non-empty after
  that check's own 16×16 resize (825 / 244): an artefact of the check, not of the data (test.py uses 96×96).
- The other 7 industrial sets of the paper's 9-set average (MPDD, BTAD, Real-IAD, KSDD, KSDD2, DAGM, DTD-Synthetic)
  and the medical sets: README links; each needs its own source/licence check (phase 5).

### 3.4 Medical test sets (Phase 4, medical part; sources read 2026-12-01)
- The paper's Table 3: HeadCT, BrainMRI, BR35H (image level: I-AUROC, I-F1-max), ISIC, ClinicDB, ColonDB, Kvasir,
  Endo, TN3K (pixel level: P-AUROC, P-F1-max), plus their averages Medical-I3 / Medical-P6 [P]. The authors'
  results files cover all nine (results/radio/medical_image, medical_pixel), with 0.0 for the metrics test.py does
  not compute (its only_img_level_ds / only_pixel_level_ds lists) [C test.py:303-311].
- Loaders [C datasets/*.py]: BrainMRI/Br35H read <root>/yes/* + no/* (abnormal = "yes" in the path); HeadCT reads
  <root>/test/*/*.png (normal = "good" in the path); the six pixel-level loaders alternate the image label 0, 1, 0, ...
  (self.st), unused because test.py computes only pixel metrics for them. Masks: ISIC <x>_Segmentation.png in
  ISBI2016_ISIC_Part1_Test_GroundTruth; polyps and Endo masks/ next to images/ (Endo .jpg → .png); TN3K
  test-mask/ (path "image" → "mask").
- Copies (anomalyvfm_repro.medsets; DECISIONS 2026-12-01): ISIC 2016 Part 1 test data 242,932,767 B + ground truth
  2,376,407 B, official ISIC S3, CC-0, 379 images [V challenge.isic-archive.com/data]; PraNet TestDataset.zip
  343,133,116 B (ClinicDB 62, ColonDB 380, Kvasir 100 test images) [V PraNet README Drive link];
  EndoTect_2020_Segmentation_Test_Dataset.zip 43,793,457 B (200 images .jpg, masks .png) [V AnomalyCLIP README
  Drive link: the exact folder name the loader uses]; TN3K "Thyroid Dataset.zip" 394,984,103 B (tn3k test 614
  images, masks .jpg) [V TRFE-Net README Drive link]; BrainMRI (navoneel, 155 yes / 98 no, licence
  "copyright-authors"), Br35H (ahmedhamada0, 1,500 / 1,500, "copyright-authors"), HeadCT (felipekitamura, 200 PNG +
  labels.csv 100 / 100, CC0-1.0) from Kaggle [V Kaggle CLI listing + metadata]. Sizes: HTTP Content-Length.
- Not used: AdaCLIP's processed copies (not original); the EndoTect organisers' Kaggle copy (test masks .jpg, which
  the loader cannot read). The official EndoTect test-set link was not found (simula.no URLs 404).
- M-data v1 [measured 2026-12-01, outputs/M-data/v1]: every archive at its registered size, no member leaves its
  folder, copies = the published counts; SHA-256 in MEDICAL_MANIFEST.json and ledgers/DATA.csv.
- **Correction (2026-12-01): PraNet's TestDataset holds only PraNet's test splits of ClinicDB (62) and Kvasir (100).**
  The benchmark AnomalyVFM says it follows (zero-shot methods, AdaCLIP's metrics) uses the whole sets: CVC-ClinicDB
  (0, 612), CVC-ColonDB (0, 380), Kvasir (0, 1000), Endo (0, 200), ISIC (0, 379), TN3K (0, 614) (normal, anomalous)
  [V AnomalyCLIP arXiv 2310.18961v8 appendix dataset table; AdaCLIP arXiv 2407.15795 appendix table: ClinicDB 612,
  ColonDB 380, ISIC 379, TN3K 614; read 2026-12-01]. AnomalyCLIP's README links ClinicDB, ColonDB and Kvasir to one
  figshare item, "Polyp DataSet" (article 21221579, file DataSet.zip 583,433,585 B, MD5
  0f544b107acb7c40af06a7961906f193, CC BY 4.0, research use only per its description) [V figshare API 2026-12-01];
  its contents are unlisted: figshare's download host answers scripted requests with an AWS WAF bot check (HTTP 202
  "challenge" / 403), so only a browser can fetch it. AnomalyCLIP's json generators read <set>/images and <set>/masks
  (generate_dataset_json/clinicDB.py, kvasir.py) [V GitHub 2026-12-01], the layout AnomalyVFM's loaders glob
  (images/*.png; mask = same name under masks/).
- M-gpu5-v1 [measured 2026-12-01, GPU session 5, 43.3 min]: data check pass on all nine (counts above, HeadCT 100
  good / 100 hemorrhage); the released RADIO checkpoint matches the authors' files on HeadCT, BrainMRI, Br35H, ISIC,
  ColonDB, Endo, TN3K (≤ 0.03 pp) and differs on ClinicDB (P-F1 −6.11, P-AP −6.54 pp) and Kvasir (AUPRO −3.56 pp):
  consistent with the subsets above [inference; a run on the whole sets would confirm]. Our code model = released
  within 0.22 pp on all nine; our paper model: pixel level 5.5-12.1 pp below Table 3 in P-F1 on ColonDB, Endo, TN3K
  (ISIC −1.3), Medical-I3 −2.29 / −3.65 (REPORT C.5).
- M-polyp / M-gpu6-v1 [measured 2026-12-01, GPU session 6, 15.6 min]: the owner's browser download of figshare
  DataSet.zip has figshare's size and MD5 (SHA-256 002f6dbe…57a8; private dataset nanonanite/anomalyvfm-repro-polyp,
  stored as DataSet.zip.raw). Inside: CVC-ClinicDB 612, CVC-ColonDB 380, Kvasir 1000, CVC-300 60, images/*.png +
  masks/*.png with the same names. PraNet's test images (ClinicDB 62, Kvasir 100, ColonDB 380) are all in it with the
  same name, size and CRC-32; none of PraNet's masks has the same size and CRC-32 (pixels not compared). On the
  whole sets the released RADIO checkpoint matches the authors' files on ClinicDB and Kvasir (≤ 0.003 pp): **the
  subsets were the whole cause of session 5's mismatch** [measured]. All nine medical copies are therefore the
  authors'. Medical-P6 (released) 88.84 / 59.80 vs Table 3 90.0 / 59.7; paper config 81.53 / 51.66 (REPORT C.5).

## 4. Kaggle (facts from AdaptCLIP-Repro, same account) [A]
- Account `nanonanite`; CLI only through `scripts/kaggle.sh` (Kaggle/kaggle-api main @ `ad776d4d` + kagglesdk
  0.1.38 via `uvx`; release 2.2.5 crashes and reports success on rejected pushes); token in
  `~/.kaggle/access_token` (owner's; never read). Never touch the unrelated notebook `nanonanite/chartqa-dt-run`.
- T4 × 2 (15,360 MiB each), 4 CPUs, 29 GB RAM, 12 h sessions, `/kaggle/working` 19.5 GiB saved,
  **`/tmp` ≈ 2.5 TB scratch** (lost after the session), weekly quota 30 h and a 2×T4 session counts once.
  Input mounts: `/kaggle/input/datasets/<owner>/<slug>/`, `/kaggle/input/notebooks/<owner>/<slug>/`.
- Kaggle image: Python 3.13; runs use our own `uv` venv (AdaptCLIP: Python 3.12, torch 2.7.1+cu126, driver
  580.178.04, built in ~1 min). Kaggle **decompresses uploaded archives** (e.g. `.gz`) → store such files with a
  `.raw` suffix and restore names in the notebook (AdaptCLIP `bundle.materialize`). `kaggle datasets files` pages
  at 200 entries. In zsh a failed `[[ … ]]` did not stop a `set -e` chain: add `|| exit 1`.
- `kaggle datasets create` flags [V pinned CLI `docs/datasets.md`, 2026-11-29]: `-u/--public` makes it public
  (**default private**); `-t/--keep-tabular` stops the CSV conversion; `-r tar` uploads folders uncompressed.
  `dataset-metadata.json`: title 6-50 chars, subtitle 20-80, exactly one licence from Kaggle's list (we use `other`
  with the terms in the description) [V `docs/datasets_metadata.md`].
- Code bundle (S6, `anomalyvfm_repro.bundle`): `repo/` (git archive of a clean HEAD + REPO_COMMIT),
  `upstream/AnomalyVFM/`, `upstream/RADIO/` (git archives of the pins, manifest-verified), MANIFEST.json with every
  SHA-256; dataset `nanonanite/anomalyvfm-repro-code` (not uploaded yet). No weights inside.
- Queue waits of hours happen (AdaptCLIP gpu2: ~3 h). Two sessions at once on this account: unverified.
- Measured speeds (AdaptCLIP, ViT-L/14@336 at 518²): ~1.2 s per training image fp32 on one T4; evaluation of
  ~2,000 images in ~35 min (10 settings). Shared 4 CPUs slow two parallel jobs by ~12 %.

### 4.1 Environment (S3 done 2026-11-29; DECISIONS 2026-11-29 S3)
- `pyproject.toml` + `uv.lock` (66 packages) + hashed export `env/requirements.lock.txt` (`uv export --format
  requirements-txt --no-dev --no-emit-project --locked`). **Python 3.10** (`==3.10.*`; Mac: CPython 3.10.22 from uv).
  Pins = the official 15 minus `opencv_contrib_python` and `diffusers` (test `tests/test_env.py`).
  `exclude-newer = 2026-04-21T06:54:29Z` (the AnomalyVFM pin's commit time) for every unpinned package, except
  certifi (resolved as of 2026-11-29 → 2026.11.20) because of GHSA-6q48-6c7w-9gw2 (critical; bundles < 2026.10.18
  trust compromised emSign intermediates) [V GitHub advisory API 2026-11-29].
- Import audit [V 2026-11-29, grep of every file train.py/test.py import, plus RADIO]: third-party imports are torch,
  torchvision, Pillow, transformers (via `models/model.py`, which imports every backbone), tqdm, numpy, timm
  (incl. `timm.optim.Muon`), scikit-learn, pandas, cv2, adeval, einops (RADIO), huggingface_hub. **`diffusers` is
  imported only by `image_gen_models/`** (generation). cv2 is used only by test.py's `--save-images`
  (`cvtColor`, `imwrite`). RADIO's `xformers`, `open_clip`, `indirect_grid_sample` imports are optional/lazy;
  `radio/extra_models.py` imports `distutils` (present in 3.10, gone in 3.12).
- **cv2 duplicate**: ADEval 1.1.0 depends on `opencv-python` by name, so the authors' `opencv_python==4.11.0.86`
  pin was load-bearing; with contrib also installed the two wheels overwrite the same `cv2/` files (seen on the
  Mac: `cv2.__version__` 4.13.0 when the unpinned one was pulled in). We keep `opencv-python==4.11.0.86` alone.
  It is the GUI (non-headless) build: needs `libGL` on Linux; the D1 CPU notebook imports cv2 first [?].
- Other backbone code fetched at run time (Step A evaluation of the other backbones; K§2.1): `models/dinov2.py`
  uses `torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg")` (unpinned GitHub main + Meta weight URL);
  `models/clip.py` uses HF `openai/clip-vit-large-patch14-336`, `models/siglip2.py` HF
  `google/siglip2-so400m-patch16-naflex` (unpinned revisions). Pin each (commit / HF revision) before A1 [?].
- **torch 2.10.0** (PyPI, `requires_python >=3.10`): Linux cp310 files `torch-2.10.0-cp310-…manylinux_2_28_x86_64`
  (2026-01-21) and a rebuild **`torch-2.10.0-3-…`** (2026-03-11; core METADATA identical, reason not found
  [V 2026-11-29: PyPI simple API + web search]); the lock holds both; installers prefer the higher build tag, so
  `-3` is expected on Kaggle (and is what a pip install after 2026-03-11 would get) [E until G1]. Mac picks `torch-2.10.0-2-cp310-none-macosx_11_0_arm64`
  (installed: `Build: 2`). G1 records the Linux `WHEEL` Build/Tag. CUDA runtime **12.8** (`nvidia-cuda-runtime-cu12
  ==12.8.90`, cuDNN 9.10.2.21, triton 3.6.0) [V PyPI].
- **Measured on Kaggle (D1 v1, CPU session, 2026-11-29; outputs/D1-weights/v1/STATUS.json)**: the locked venv
  installs `torch 2.10.0+cu128` from wheel **`Build: 3`** (`cp310-cp310-manylinux_2_28_x86_64`), CUDA build 12.8,
  compiled architectures **`sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120`** (T4 = sm_75 included); Python 3.10.22
  (uv-managed); `cv2` 4.11.0 imports (libGL present); the official train/test/hf_model import chain imports.
  uv install + venv + hashed sync took ~2.3 min. Downloads from HF and Google Drive ran at ~90-120 MB/s
  (1.1-1.9 GB files in 10-25 s); Drive's confirm-page flow worked for all four `.pkl` files.
- **Measured on a Kaggle 2×T4 session (G1-gpu1-v1, 2026-11-29)**: 2 × Tesla T4, driver 580.178.04, torch
  2.10.0+cu128 (CUDA 12.8), `torch.cuda.get_arch_list()` = sm_70 sm_75 sm_80 sm_86 sm_90 sm_100 sm_120; an fp16
  64×64 matmul is exact on both GPUs. The session reached the inputs step in ~2 min (venv + 3 trees + probe).
  G1-gpu1-v2 (2026-11-30, 67.1 min in all): environment 2.8 min, input checks (per-file hashes) 8.0 min, prepare
  1.8 min (dinov2 base 4.8 s from fbaipublicfiles, HF clip/siglip2 bases, 281 paper files in 6 s with 1 resolve).
- **sm_75 (T4) is in the build**: PyTorch v2.10.0 `.ci/manywheel/build_cuda.sh` sets `TORCH_CUDA_ARCH_LIST` to
  `7.0;7.5;8.0;8.6;9.0` + `10.0;12.0` for CUDA 12.8 [V source 2026-11-29]; G1 still prints `get_arch_list()`.
  Kaggle's driver 580 supports CUDA 12.8 [A].
- **Mac-only wheel quirk**: scipy 1.15.3 (the last line for Python 3.10; via scikit-learn) macOS-14 arm64 wheel
  fails to load on macOS 27.0.1 (`dyld: section '__DATA/__thread_bss' has a zero-fill section type, but offset
  field is not zero` in `_propack`); its macOS-12 wheel loads [V 2026-11-29, scratch venv]. Mac sync command:
  `MACOSX_DEPLOYMENT_TARGET=13.0 uv sync --locked --python-platform aarch64-apple-darwin` (then plain `uv run`
  keeps those wheels). Same versions; only the Mac's compiled builds differ. Kaggle unaffected.
- Kaggle install (AdaptCLIP pattern [A]): `uv venv --python 3.10 <dir>` then `uv pip sync --python <dir>/bin/python
  --require-hashes env/requirements.lock.txt`.
- T4 supports fp16 (test.py) but not native bf16 (`hf_model.py`): Step A numbers use test.py's fp16 path; the
  `.pkl` through unmodified test.py is the reference, HF safetensors load into the same test.py model
  (DECISIONS 2026-11-29 S1); `hf_model.py`'s bf16 path is not used for numbers.

### 4.2 Compute on a T4 [measured G3-gpu1-v2-*, A1-gpu1-v2-*, 2026-11-30; projections marked E]
- Training is fp32 (train.py has no autocast); `utils.torch_seed` sets cudnn deterministic, benchmark off, but not
  `torch.use_deterministic_algorithms` [C]. One step = 4 loader batches of 8 = 32 samples (served log: 128 names
  for 4 steps).
- Code config, batch 8, 768²: **plain OOMs** (15.37 GB allocated at failure); **`--grad-checkpoint` fits: peak
  7.00 GB, 76.4 s/step**. Paper config (2 up layers) with checkpointing: peak 10.07 GB (11.94 GB reserved),
  79.6 s/step. The estimate above (1.5–3 h / 4–7 h) was 2–3× too optimistic.
- Projection [E, from the measured step times]: **code config 200 steps ≈ 4.2 h; paper config 500 steps ≈ 11.0 h**
  on one T4, plus ~0.4 h set-up (paper pull of 24,014 files) and ~0.2 h evaluation: the paper config does not fit
  one 12 h session with a safe margin.
- Resume (code config, checkpoint at step 2, steps 3-4 resumed): runs, serves the same samples, losses equal to 4
  decimals, but the model.pkl is not bit-identical (188 of 532 tensors, max |diff| 2.4e-7). Two uninterrupted
  4-step runs on two T4s differ too: max |diff| 4.95e-6, 231 of 532 tensors [measured B1-gpu2-v1-gate]: GPU training
  here is not bit-reproducible. Evaluation is: the same model evaluated in two sessions on two machines gave
  byte-identical results files [measured B3-gpu3-v1-repeat].
- Evaluation fp16, MVTec AD + VisA: RADIO 11.9 min, DINOv2 12.1, CLIP 11.9, SigLIP2 18.5 (patched test.py); peak
  3.8–4.8 GB.
- Source of the run-to-run noise: **not identified**. Hypothesis [unverified]: the fp32 memory-efficient attention
  backward (timm uses `F.scaled_dot_product_attention`); it is not in the non-deterministic list of
  `torch.use_deterministic_algorithms`' docstring (v2.10.0, read 2026-11-30), so this is unconfirmed.
  B1-split-gate measures the noise directly with two one-GPU runs.
- Kaggle limits [V kaggle.com/docs/notebooks, 2026-11-30]: "12 hours execution time for CPU and GPU notebook
  sessions"; for Save & Run All "the entire Notebook must execute within 12 hours" to save (so a run over 12 h
  loses its outputs); 20 GB auto-saved in /kaggle/working. The weekly quota is not stated on that page (30 h [A]).
- Speed-ups considered (DECISIONS 2026-11-30): T4 has no TF32; fp16 training changes the numerics (rejected);
  checkpointing only some ViT blocks is neutral but worth ~5–10% [E] (not done); **splitting each step's 4
  micro-batches over the 2 T4s** (patch 0009) halves a run's time with the same maths: the step's micro-batch
  gradients are independent (decoder GroupNorm, no batch statistics), CUDA random positions are set as in a
  one-GPU run (PyTorch v2.10.0 `CUDAGeneratorImpl`: state = seed + Philox offset, every random op advances the
  offset by a multiple of 4, `get_offset`/`set_offset` [V source 2026-11-30]). Projection [E]: code config ≈ 2.2 h,
  paper config ≈ 5.7 h.

## 5. Accounts (owner; secrets never in chat)
- Kaggle: done (phone-verified, CLI token) [A]. Hugging Face: all needed AnomalyVFM/RADIO assets are **not gated**
  (no token needed) [V]. Google Drive `.pkl` files: public, no sign-in [V 2026-11-29].
- GitHub: private repo `Ahmed-Elghazaly/anomalyvfm-repro` (owner pattern from AdaptCLIP-Repro, 2026-11-29).

## 6. Reusable from AdaptCLIP-Repro (read-only source; copy and adapt, never import across repos)
`scripts/kaggle.sh` (copied as is), `.claude/hooks/*` (copied), and in `~/Downloads/AdaptCLIP-Repro/src/adaptclip_repro/`:
`bundle.py` (private code bundle build/verify/materialize, `.raw` trick, MANIFEST hashes), `data.py` (download
with size/hash checks, extraction by marker folder), `upstream.py` (manifest check of the pinned tree + patches),
`notebook.py` (STATUS.json, self-gating steps), `kaggle/*/main.py` (script-kernel layout, `kernel_sources`),
`session.py` (gate pattern). Their tests show the expected behaviour. Lessons there: preflight every path on real
files before an unattended run; never trust `kernels files` sizes; one job per T4.
