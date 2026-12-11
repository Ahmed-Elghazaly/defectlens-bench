# KNOWLEDGE — every fact this reproduction depends on (one place; other files link here)

Purpose: the single store of facts about AdaptCLIP, its official code, the data, Kaggle and the environment.
PLAN.md says what to do; this file says what is true. Each fact carries a label and, where it came from outside
this repo, a source and the date it was checked.

Labels: **[V]** verified by Claude from the primary source on the date given · **[P]** reported by the paper
(arXiv 2505.09926v2) · **[C]** read in the official code at the pinned commit (§2) · **[I]** inherited from the
DefectLens paper note (`reference/adaptclip-2025_note.md`, read 2026-10-08 to 10-22, not re-fetched) ·
**[E]** estimate, not measured: must be measured in the smoke run · **[?]** unverified: check before relying on it.

Seed of this file: written 2026-11-22 by Claude in the DefectLens chat, from (a) the DefectLens note on the paper
(a full read with numbers checked against the LaTeX tables), (b) a full read of the official training, testing,
dataset, metric, adapter and loss code at the pinned commit, (c) Kaggle's own documentation pages, read the same
day. No model has been run yet. No number in this repo is a measured result yet.

---

## 1. The paper

- Title: *AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection*, Bin-Bin Gao et al. arXiv
  [2505.09926v2](https://arxiv.org/abs/2505.09926) (May 2025); the official README cites it as AAAI 2026 [V 2026-11-22].
  Local copies (git-ignored, copyright): `reference/paper/` (PDF, PDF text, LaTeX source).
- Complete reading notes with every table: `reference/adaptclip-2025_note.md`. All 3,592 printed numbers as
  CSV: `reference/paper_numbers.csv` (columns: table, dataset, category, method, shots, metric, mean, pm, notes;
  `category = mean` is the dataset mean; `pm` is the printed ± with **no stated statistical meaning** [P]).
  These numbers were checked cell by cell against the LaTeX tables in DefectLens (1 error found in ~37,700 and
  fixed: Table 13 toothbrush zero-shot P-AUROC is 87.7) [I].

### 1.1 What AdaptCLIP is (plain words)
A frozen CLIP (OpenAI ViT-L/14@336px, run at 518×518) plus three small trained parts [P]:
1. **Visual adapter (VA):** residual MLPs on CLIP's image features (global token and last-layer patch tokens),
   compared with **fixed** text embeddings of "normal" and "anomalous".
2. **Textual adapter (TA):** learned prompt vectors (12 tokens each for "normal" and "anomalous") fed through the
   frozen text encoder, compared with **fixed** image features.
3. **Prompt-query adapter (PQA):** for each patch of the query image, find the most similar patch in the normal
   reference image(s); add the query feature to the absolute difference (`F_q + |F_q − F_ref_aligned|`); a small
   conv decoder makes a pixel map and an MLP makes an image score. Uses layers 6, 12, 18, 24.
- Zero-shot = VA + TA only. Few-shot (1, 2 or 4 normal reference images per class, no gradient updates) = VA +
  TA + PQA [P].
- "Alternating" learning means the two branches are anchored to frozen opposite-modality features; the code
  trains them **in the same step with one summed loss**, and the author confirmed alternation is conceptual
  (issue #15) [C][I]. Do not invent an epoch-by-epoch alternation schedule.

### 1.2 Protocol [P][C]
- Train on **MVTec AD test split** (normal + anomalous images, image labels, pixel masks) → evaluate on every
  other dataset. For evaluation on MVTec AD, train on **VisA test split** instead. No target fine-tuning.
- Training needs one normal reference per query: drawn at random (`random.choice`, with replacement) from the
  **train split normals of the same class** of the training dataset [C].
- Test references: k ∈ {1, 2, 4} per class, drawn from the **target train split** (normal images) with
  `torch.manual_seed(seed)` then `torch.randint(0, n, (k,))` per class → **with replacement; duplicates are
  possible** [C]. Measured 2026-11-22 [V: replay of the sampler, equal to the 9 reference lists saved by run
  gpu1-v2]: VisA never repeats a reference; MVTec AD repeats only with seed 30 (2-shot: metal_nut, screw, tile;
  4-shot: bottle, carpet, grid, metal_nut, screw, tile, toothbrush), because the generator is reset to the same seed
  for every class. If a dataset has no train split, references come from the test split, unfiltered (Kvasir/Endo
  have only anomalous images, so their references are anomalous and may also be queries) [C][I].
- Seeds in the official scripts: zero-shot seed 10; few-shot seeds 10, 20, 30; training seed 10 [C].
- Main metrics: I-AUROC (image) and P-AUPR (pixel). Supplement adds I-AUPR, I-F1max, P-AUROC, P-F1max [P].
  No AUPRO is reported in the paper [P]. Dataset value = mean over classes [P][C].

### 1.3 Targets for phase 1 (MVTec AD and VisA; I-AUROC / P-AUPR, reported by the paper, Tables 1–2)
| Test set (training set) | 0-shot | 1-shot | 2-shot | 4-shot |
|---|---|---|---|---|
| MVTec AD (trained on VisA) | 93.5 / 38.3 | 94.5±0.5 / 53.7±0.9 | 95.7±0.6 / 55.1±0.5 | 96.6±0.3 / 57.2±0.8 |
| VisA (trained on MVTec AD) | 84.8 / 26.1 | 90.5±1.2 / 38.9±0.3 | 92.2±0.8 / 40.7±0.6 | 93.1±0.2 / 41.8±0.6 |

Per-class values for all six metrics: Tables 13 (MVTec) and 14 (VisA) in `reference/paper_numbers.csv`.
**Known inconsistency [P]:** Tables 5 and 6 (ablations) print the full model's one-shot results as
94.2 / 52.5 (MVTec) and 92.0 / 38.8 (VisA), not the 94.5 / 53.7 and 90.5 / 38.9 of Tables 1–2; the paper does
not say why. Which one the released checkpoints reproduce is itself a finding to report.

## 2. Official code (verified 2026-11-22 by a full read)

- Repo: https://github.com/gaobb/AdaptCLIP, licence **GPL-2.0**, default branch `main`.
- **Pinned commit: `354d9e3332ec5348b3d8e4439111d34f8e94c0a9`** (2026-02-05, "add results on Real-IAD and
  Real-IAD-Variety"; the newest commit on 2026-11-22; history: initial code 2025-12-15, requirements fixed
  2025-12-18) [V].
- 2 open issues on 2026-11-22 [V]; the 20 issues up to 2026-10-07 are summarised in
  `reference/adaptclip-2025_note.md` §9 and saved in `reference/adaptclip-2025_issues_snapshot_2026-10-07.md` [I].
  Re-read new issues at the start of the work.
- **S1 re-check 2026-11-22 [V]** (GitHub API): no commit after `354d9e3` (repo `pushed_at` 2026-02-05); 2 open
  issues (#2 HF release, #20 other datasets). The only issue updated after the 2026-10-07 snapshot is #13
  (a general question on thresholds for industrial use, closed 2026-11-05 with no comment): no effect on this work.

### 2.1 Files that matter [C]
| File | Role |
|---|---|
| `train.py` | Training loop (all three adapters, one optimizer) |
| `test.py` | Evaluation: builds the reference memory, fuses branches, smooths, computes metrics |
| `dataset/dataset.py` | `Dataset` (queries; training reads `meta.json["test"]`!) and `PromptDataset` (references) |
| `dataset/mvtec.py`, `dataset/visa.py` | Write `meta.json`; their `__main__` has a hard-coded author path: call the classes with our root |
| `adaptcliplib/adaptclip.py` | CLIP model with attention change, VA, TA, PQA, fusion functions |
| `adaptcliplib/model_load.py` | Downloads CLIP weights (SHA-256 checked) |
| `adaptcliplib/loss.py` | Focal and Dice losses |
| `tools/effecient_metric.py` | The evaluator actually used by `test.py` (torchmetrics/anomalib-style metrics) |
| `tools/metric.py` | An older sklearn evaluator, **not** used by `test.py` |
| `tools/compute_fs_mean_std.py` | Mean ± std over seed CSVs (pandas sample std, ddof = 1; rounds to 1 decimal) |
| `metrics/aupr.py` | P-AUPR = trapezoidal area under the PR curve (`auc(recall, precision)`), **not** sklearn AP |
| `results/Real-IAD/*_test_prompts.txt` | The exact reference images the authors used on Real-IAD per seed/shot (a sampler check) |
| `scripts/*.sh` | Official commands (with bugs, §2.4) |

### 2.2 Training recipe (from the code) [C]
- Backbone `ViT-L/14@336px` (OpenAI), image size 518, patch 14, feature layers 6 12 18 24, width 768.
- `DAPM_replace(DPAM_layer=20)`: the attention of the **last 19 blocks** of the image encoder is replaced by a
  V-V style attention path (from AnomalyCLIP-style code); the paper does not describe or ablate this [C][I].
- Image encoder forward is wrapped in `@torch.no_grad()`; the text encoder gets gradients (learned prompts).
- Adapters: `n_ctx=12`, `vl_reduction=4` (bottleneck 768/4, `BatchNorm1d`, no bias), `pq_mid_dim=128`,
  `--pq_context` on. Checkpoint folder name pattern: `12_4_128_train_on_<dataset>_3adapters_batch8`.
- PQA detail: `self.local_adapter = nn.ModuleList([local_adapter]*4)` re-uses **one** module, so the four
  per-layer decoders and the four per-layer global MLPs **share weights**; the four `BatchNorm2d` (`sharebn`) are
  separate [C]. Decoder starts with a 3×3 conv (the paper says 1×1) [C][I]. Global pooling = (mean + top-10
  mean)/2 (the paper prints (avg + max)/2) [C][I]. Multi-shot: patches of all k references are pooled into one
  bank before nearest-patch matching [C].
- Optimizer: Adam, lr 0.001, betas (0.5, 0.999), no weight decay, no schedule; 15 epochs; batch 8;
  `shuffle=True`, `num_workers=4`; `setup_seed(10)` sets torch/numpy/random seeds and
  `cudnn.deterministic=True, benchmark=False` [C].
- Loss per step = sum over branches of [cross-entropy(image) + focal(pixel) + dice(anomalous channel, mask) +
  dice(normal channel, 1−mask)]; PQA adds these for each of its 4 layers. Focal: gamma 2, smooth 1e-5, applied to
  **softmax probabilities** (not logits) [C].
- Precision: float32 everywhere; no AMP [C]. Checkpoint saved every epoch as `epoch_<n>.pth` with keys
  `textual_learner`, `visual_learner`, `pq_learner`; evaluation uses `epoch_15.pth` [C].
- Masks: `Resize((518,518))` (PIL default bilinear) then threshold > 0.5 [C].

### 2.3 Inference recipe (from the code) [C]
- Preprocess: resize to 518×518 bicubic (no aspect ratio kept), centre crop 518 (a no-op), CLIP mean/std.
- Static text (VA anchor): 7 normal states × 21 templates = 147 prompts and 4 anomalous states × 21 = 84
  prompts with the word "object", averaged per class (the template list contains one duplicated template;
  keep it). Cosine scores use temperature 0.07.
- Zero-shot: pixel map = mean(VA map, TA map) → Gaussian smoothing σ = 4 → image score = mean(VA score, TA
  score, max of the smoothed map).
- Few-shot: PQA pixel map = mean over its 4 layers; alignment map = harmonic mean of the 4 layers' nearest-patch
  distances; pixel map = harmonic_mean(mean(VA, TA, PQA), alignment) → σ = 4 smoothing; image score =
  harmonic_mean(mean(VA, TA, PQA image scores), max of map).
- Real-IAD only: maps and masks resized to 256×256 before metrics; references are k **per camera view** [C].
- `test.py` default metrics: I-AUROC, I-AP, I-F1max, P-AUROC, P-AP, P-F1max, P-AUPRO (×100, one decimal).
  **The paper's "P-AUPR" is the code's `P-AP` column, and "I-AUPR" is `I-AP`; both are trapezoidal PR areas** [C].
- A class mean ("Avg") is appended after the last class: plain mean over classes [C].

### 2.4 Bugs and traps in the official code (all must be handled; none may change the numbers silently)
1. `scripts/test_adaptclip.sh`: the second block ("test on MVTec, model trained on VisA") still sets
   `train_dataset=mvtec test_dataset=visa`, so it repeats the first block [C]. Our runner passes explicit args.
2. `scripts/train_adaptclip.sh` writes the MVTec run to `./adaptclip_checkpoints-debug/` while the test script
   reads `./adaptclip_checkpoints/` [C].
3. **GPU memory in evaluation:** `test.py` keeps every pixel map and mask of the whole test set on the GPU
   (VisA: 2,162 × 518² × (4 B score + 4 B mask) ≈ 4.6 GB) and the torchmetrics objects are re-used across classes;
   `forward()` returns the per-class value but also **appends** every class's pixels to the metric's global state,
   which is never reset [C]. With three pixel metrics this can add several GB per dataset → likely
   out-of-memory on a 16 GB T4 [E]. Fix that keeps numbers identical: reset the metric objects after each class
   (or compute functionally), optionally collect maps on CPU. **Prove equality** against the unpatched evaluator on
   a small subset before using it.
4. Hard `.cuda()` calls in `train.py` and `TextualAdapter.prepare_static_text_feature` [C]: no CPU runs of the
   full model (fine: the Mac never runs the model).
5. `dataset/dataset.py` builds an empty mask with `np.zeros((img.size[0], img.size[1]))` (PIL size is (W, H)),
   so for non-square normal images the zero mask is transposed; harmless because it is all zeros and resized [C].
6. `train.py` squeezes the mask batch (`.squeeze()`): a final batch of size 1 would break; MVTec test (1,725) and
   VisA test (2,162) leave final batches of 5 and 2, so the official recipe is safe [C]. Keep in mind for subsets.
7. `PromptDataset` appends to its `*_prompts.txt` file ("a" mode): re-running in the same folder duplicates lines
   [C]. Use a fresh output folder per run; the file is the record of which references were used (keep it).
8. `dataset/visa.py` uses positional `Series[2]` indexing; fine with the pinned pandas 2.2.1, breaks in pandas 3 [C].
9. `requirements.txt` was auto-generated (pigar) on 2025-12-18 and lists both `opencv-python` and
   `opencv-python-headless` (same `cv2` module; only one should be installed) and `gradio 4.33.0`, which conflicts
   with `pillow 11.3.0` (issue #18) [C][I]. `cv2` is used only by `metrics/connected_components.py` (CPU CCA) and
   `tools/visualization.py`; `gradio` is not imported by any file [V 2026-11-22].
10. MVTec `meta.json`: the order of defect types comes from `os.listdir` (not sorted) [C]. It does not change
    metrics (test order) or references (train split has only `good`), but sort it in any new generator.
11. The README's 2025-12-15 note says `pq_context=False` was wrongly used for Real-IAD-Variety 1/2-shot in a
    later paper; `--pq_context` must be on [V].
12. **The official pins cannot be installed as written** [V 2026-11-22, uv 0.13.8 resolver]: `opencv-python-headless
    ==4.12.0.88` requires `numpy>=2`, but `numpy==1.26.2` is pinned. `opencv-python==4.11.0.86` (the other OpenCV
    pin) accepts numpy 1.26. Our lock uses `opencv-python-headless==4.11.0.86` (§4.1).
13. `adaptcliplib/adaptclip.py` and `model_load.py` do `from pkg_resources import packaging`; `pkg_resources` was
    removed in setuptools 82.0.0 (setuptools NEWS.rst, read 2026-11-22), and torch 2.7.1 pulls the newest setuptools
    on Python 3.12, so a fresh install fails at import. Our lock pins `setuptools==80.9.0` [V 2026-11-22].
14. `tools/compute_fs_mean_std.py` uses `Path` without importing it (the signature annotation fails at import) [C].
    Patch 0003 adds the import. The authors' mean ± std path is: log table (1 decimal) → `tools/parse_results_log.py`
    → `<dataset>_<seed>seed_<shot>shot.csv` (1 decimal, `Avg` row kept) → `compute_fs_mean_std.py` (mean and
    sample std of the **rounded** per-seed values, rounded to 1 decimal) [C]. test.py itself writes no CSV.
15. Metric state accumulation (item 3), exact mechanism [C, torchmetrics 1.7.3]: `AUROC`, `AUPR` and `AUPRO` are
    torchmetrics metrics with list states and `full_state_update=False`; each call (`forward`) resets, updates,
    computes the value from this call's inputs only, then concatenates them onto the saved global state. One `AUROC`
    object serves both I-AUROC and P-AUROC, one `AUPR` both I-AP and P-AP. `F1Max` keeps its state in a child
    metric and its `reset()` clears it on every call, so it does not accumulate. Patch 0001 resets around every
    call; values cannot change because the returned value never depended on the stored state.

### 2.5 Official checkpoints [V 2026-11-22]
- Hugging Face `csgaobb/AdaptCLIP`, gated = `auto` (the owner must log in and accept the conditions; access is
  then granted automatically), card licence GPL-2.0, repo revision `e9f5c06c9abd4015b73a8bb4e0477e48b7bd7b86`,
  last modified 2026-07-25.
- Files (7,520,074 bytes each): `adaptclip_checkpoints/12_4_128_train_on_mvtec_3adapters_batch8/epoch_15.pth`
  and `adaptclip_checkpoints/12_4_128_train_on_visa_3adapters_batch8/epoch_15.pth`. Record their SHA-256 after
  download (the API hides LFS hashes without login).
- **Access verified 2026-11-22 [V]:** owner logged in (`hf auth whoami` = `NanoPhotonic`; token stored by
  `uvx hf auth login`, never seen by Claude); `auth_check('csgaobb/AdaptCLIP')` passes; revision still `e9f5c06`.
  LFS SHA-256 from the Hub metadata (to compare after download): MVTec-trained `epoch_15.pth`
  `90b95703879af490b6ce841e141625516db63d23fdaef4cf86731b3d7bb3b1bb`, VisA-trained `epoch_15.pth`
  `777821da141eb57d159acef46868440faf773a2dd0acf5c276ec3f258c27edee` (both 7,520,074 bytes).
- These are adapter weights only; the CLIP backbone is downloaded separately (§2.6).

### 2.6 CLIP backbone weights [V 2026-11-22]
- `ViT-L-14-336px.pt` from
  `https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt`,
  934,088,680 bytes, served (HTTP 200) on 2026-11-22; the long hex in the URL is its SHA-256 and
  `model_load.py` checks it. Default cache `~/.cache/clip`.
- Store it once as a private Kaggle dataset so each session does not re-download ~0.9 GB and so a dead URL
  cannot stop the work.

### 2.7 Our layer around the official code (S3-S5, 2026-11-22)
- `patches/0001..0004` (headers say what / why / number-neutral proof); applied by `python -m
  adaptclip_repro.upstream prepare --src <pinned tree> --dst <new folder>`, which first checks every file against
  `patches/upstream_manifest.sha256` (113 files of `354d9e3`) and writes `REPRO_PATCHES.txt` into the copy.
- Patch 0002 outputs per test run: `<stem>_metrics_full.csv` (unrounded table), `<stem>_image_scores.csv`
  (per image: path, class, label, final score, VA/TA/PQA scores, map max), `<stem>_run_info.json` (forward and
  metric seconds, peak GPU memory); `<stem>` = `<dataset>_<seed>seed_<k>shot_test`.
- Patch 0004: `state_<n>.pth` next to `epoch_<n>.pth`; `--resume_epoch n`.
- `python -m adaptclip_repro.runner eval|train ...`: explicit pairs, one fresh folder per (shots, seed), refuses a
  checkpoint whose folder names the other training set, unverified CLIP weights (SHA-256), an unprepared upstream
  copy or a dirty repo; writes `run.json` + `console.log`, then the authors' CSV via `parse_results_log`.
- Verified by Mac tests (`uv run pytest -q`, 293 passed, 2026-11-22) [V]: patch 0001 gives bit-identical values for
  all 7 default metrics + I-Overkill@5 on random 4-class data (3 seeds) and leaves no stored state, while the
  original keeps tensors; upstream `AUPR` on scores (0.1, 0.4, 0.35, 0.8) / labels (0, 0, 1, 1) = **0.75**
  (trapezoid) vs sklearn AP 0.833; upstream `PromptDataset` picks exactly `torch.manual_seed(seed);
  torch.randint(0, n, (k,))` per class and appends to its prompt file; the official writers produce the expected
  meta.json on fake MVTec/VisA trees; on torch 2.7.1, restoring the RNG states saved at an epoch end reproduces the
  next epoch's shuffle and worker `random.choice` draws (fork workers, as on Linux).
- **S7 single-pass engine** (`src/adaptclip_repro/multi_eval.py`, runner default `--engine single-pass`): CLIP and
  the VA/TA adapters run once per test batch; PQA + fusion per (shots, seed) setting; each class is evaluated when
  its last image arrives (test order is class-contiguous, checked). Reuses upstream model loading, datasets,
  sampler, `build_prompt_memory`, `prompt_association`, `fusion_fun`, Evaluator; per-batch maths copied from test.py
  lines 211-313. Reuse is valid because no adapter modifies its inputs in place (read 2026-11-22: in-place ReLUs act
  on fresh intermediates only; normalisations create new tensors) [C]. Mac tests (2026-11-22) [V]: each setting's
  outputs are identical alone vs together (real upstream adapters at 56 px / 16 dims, stub CLIP); class-by-class
  evaluation over class-straddling batches equals collect-then-select with the patched Evaluator; table/'Avg' as
  test.py. Not yet shown: bit-identical to official test.py with the real model on GPU (G2 gate (a)).
- Not checkable on the Mac (no model runs there): patches 0002/0004 at run time, CLIP loading, GPU memory. G2/G3.
- **Phase 6 A1 feature cache** (2026-11-23; `src/adaptclip_repro/feature_cache.py` + patch 0005, runner `train
  --feature-cache DIR`): `build` encodes every image training can feed the encoder (test split = queries, train
  split = every possible reference) once with the encoder set up as train.py does (ViT-L/14@336px, fp32 since
  `convert_weights` is commented out in build_model.py, DPAM from layer 20, layers 6/12/18/24, 518 px, batch 8);
  stores global [N, 768] and patch [N, 4, 1370, 768] float32 memory maps (16.8 MB per image: MVTec 5,354 images
  ~90 GB, VisA 10,821 ~182 GB) [C]. Patch 0005 makes train.py read them instead of calling encode_image; images are
  still loaded (masks are needed; keeps the code path), so data order and reference draws are unchanged. Why it is
  valid [C, read 2026-11-23]: encode_image is @torch.no_grad, the model is in eval mode (dropout p = 0), the
  transform is deterministic (`image_transform(is_train=False)`), and the reference is a fresh `random.choice` from
  the class's train list each step, which only needs the cache to hold every train image. Mac tests (2026-11-23,
  342 pass) [V]: cache loading = upstream Dataset tensors (colour and grey, query and reference paths); cached =
  encoder output in encode_image's structure; patched vs unpatched Dataset give identical order, references and
  masks over 2 epochs (fork workers); train.py's feature block cached = live on a DataLoader batch (stub encoder).
  Not yet shown: cached = live with the real ViT-L on the GPU (`feature_cache check`), disk read speed on Kaggle,
  and training losses vs the uncached runs (gpu2/gpu3).

## 3. Data

### 3.1 MVTec AD
- Source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad (download after a form), licence
  **CC BY-NC-SA 4.0** (non-commercial) [I: DefectLens brief]. The owner filled the form and accepted the licence
  (2026-11-22). Archive [V 2026-11-22, HTTP headers only]: `https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz`,
  5,264,982,680 bytes, Last-Modified 2021-08-26, ETag `6127347e-139d14298`. No checksum is published: record our
  own SHA-256 at download (D2). Plan: download inside a Kaggle CPU notebook (no Mac download/upload).
- Counts the paper states (Table 7) [P]: 15 classes, train normal 3,629, test normal 467, test anomaly 1,258
  (test total 1,725, which matches the final-batch arithmetic in §2.4 item 6).
- Layout expected by `dataset/mvtec.py` [C]: `<root>/<class>/{train/good, test/<defect>, ground_truth/<defect>}`;
  `meta.json` written to `<root>/meta.json` with paths relative to `<root>`.
- Licence consequence: keep it in a **private** Kaggle dataset; never make it public.

### 3.2 VisA [V 2026-11-22]
- Archive `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`, 1,929,840,640 bytes,
  last modified 2022-09-22, public (no form). Licence **CC BY 4.0** (spot-diff README).
- Split file: `split_csv/1cls.csv` lives in the **GitHub repo** `amazon-science/spot-diff` (pinned commit
  `2a692ab575001cbde74d402d897a7286086c6199`, 660,329 bytes), not necessarily in the archive [?: check the tar
  listing]. Columns `object,split,label,image,mask`, image paths like `candle/Data/Images/Normal/0836.JPG`.
  Counts checked today: train normal 8,659, test normal 962, test anomaly 1,200 — equal to the paper's Table 7.
- `dataset/visa.py` reads `<root>/split_csv/1cls.csv` and uses the raw archive layout (no re-organisation);
  `meta.json` goes to `<root>/meta.json`.

### 3.2b How data and code reach Kaggle (D1-D4 design, 2026-11-22)
- **Code bundle** = private dataset `nanonanite/adaptclip-repro-code` built on the Mac by `python -m
  adaptclip_repro.bundle build --out DIR` from a clean commit: `repo/` (git archive + REPO_COMMIT), `upstream/`
  (pinned tree), `checkpoints/<official folder>/epoch_15.pth` (HF download with the owner's login, SHA-256 = Hub LFS
  value or stop), `MANIFEST.json` (SHA-256 of every file). Upload: `scripts/kaggle.sh datasets create -p DIR -r tar
  -t` (`-r tar` keeps folders, default `skip` would drop them; `-t` stops Kaggle converting tabular files; private
  is the default) [V kaggle-api docs/datasets.md, 2026-11-22]. Every notebook runs `bundle.verify` first.
  **Seen at the first upload (2026-11-22) [V]:** `-r tar` folders are stored as folders (paths kept), but Kaggle
  **decompresses uploaded archives**: upstream's `adaptcliplib/bpe_simple_vocab_16e6.txt.gz` arrived as `.txt`
  (the tokenizer opens the `.gz` by name, so it would have crashed; `bundle.verify` caught it). Fix: compressed
  files are stored as `<name>.raw`, and notebooks run `bundle.materialize` (local copy, names restored, all hashes
  re-checked). Version 2 (commit e1e1068) matches the local bundle by name and size (`bundle remote`).
  `kaggle datasets files` returns at most 200 files per page with a `Next Page Token = ...` first line;
  `bundle remote` follows all pages (fixed 2026-11-22 after it crashed on v5's 610 files). Lesson: in this Mac
  shell (zsh) a failed `[[ ... ]]` did not stop a `set -e` chain, so gates in shell commands need `|| exit 1`.
- **Data notebook** `kaggle/data/` (script kernel, CPU, internet, private) downloads the official VisA tar, the
  pinned split CSV, the MVTec tar.xz and the CLIP weights into its output (~8.1 GB < 20 GB [V Kaggle docs,
  2026-11-22]), extracts once in /tmp, writes meta.json with the official writers in a Python 3.12 venv holding only
  the pinned numpy/pandas (hashed sub-lock; the install commands were run on the Mac 2026-11-22 [V]), checks
  Table 7 counts and mask pairing, and writes DATA_MANIFEST.json. GPU notebooks attach it via `kernel_sources` and
  extract the archives (`data.prepare_root` + saved meta.json) so every run uses the same image order.
- Kaggle's notebook docs list CPU (4 cores, 30 GB), P100 and T4 x2 (4 cores, 29 GB) [V 2026-11-22]; the CLI docs
  also list NvidiaL4 and others as accelerators, some restricted to competitions/admins: L4 availability for this
  account is unverified.
- **D1-D3 done (run D1-data-v1, 2026-11-22, 5.3 min) [V]:** sizes as expected; SHA-256 VisA tar `2eb8690c…f362`,
  1cls.csv `a48557e6…2995`, MVTec tar.xz `cf4313b1…cd3d`, CLIP = published hash (full values in ledgers/DATA.csv).
  Both archives have the class folders at their top level (root "."). The VisA tar's split file, if present, equals
  the pinned one (prepare_root stops otherwise). Counts = Table 7 for both datasets. Kaggle CPU image: Python 3.13.18.

### 3.3 Later datasets (phase 5; check each source and licence at use time)
BTAD (3 classes), MPDD (6), MVTec 3D-AD RGB only (10), DTD-Synthetic (12), KSDD (the code calls it `SDD`,
class "electrical commutators"; KSDD, not KSDD2), Real-IAD (30 classes, 5 camera views, gated, very large),
Br35H, Covid (code comments it out as `COVID19`), Kvasir, Endo [P][C]. The official repo prepares only MVTec and
VisA; for the others, `meta.json` must follow the same structure (author, issue #20) [I]. Ready-made preparation
scripts and processed copies: AdaCLIP's `data_preprocess/` (https://github.com/caoyunkang/AdaCLIP; a co-author,
Yuezhi Cai, is on AdaptCLIP's author list) and AnomalyCLIP's `generate_dataset_json` [V 2026-11-22 that both
exist]. Prefer original sources; record exactly which copy is used.
- **Small industrial group, sources verified 2026-11-30 [V]** (sizes = Content-Length / API listing that day):
  - BTAD: `https://avires.dimi.uniud.it/papers/btad/btad.zip`, 1,229,193,337 B (link and "CC-BY-SA" 4.0 licence from
    github.com/pankajmishra000/VT-ADL README; the avires landing page returns 403). Zip index read by HTTP range:
    root `BTech_Dataset_transformed/`, classes 01/02/03, `train/ok`, `test/{ok,ko}`, `ground_truth/ko`; masks keep
    the image stem (01, 02: .png; 03: .bmp). Counts 1,799 / 451 / 290 = Table 7.
  - MPDD: OneDrive guest link in github.com/stepanje/MPDD README; repo LICENSE = CC BY-NC-SA 4.0 (whether it covers
    the files is not stated). Folder `Documents/MPDD`, MVTec layout, masks `<stem>_mask.png`; SharePoint REST API
    works with the guest cookie: 1,628 PNG, 1,824,764,281 B, counts 888 / 176 / 282 = Table 7.
  - KolektorSDD (KSDD): vicos.si page, `https://go.vicos.si/kolektorsdd` -> `data.vicos.si/datasets/KSDD/KolektorSDD.zip`,
    101,831,129 B, CC BY-NC-SA 4.0 (page). 399 images (52 defective), `kosNN/PartM.jpg` + `PartM_label.bmp`.
    The paper's counts come from AdaCLIP `data_preprocess/sdd-pre.py` (commit b762ac4): 3 strips per image, normal
    strips split 75/25 with train_test_split(random_state=42) in os.listdir order (undefined; we sort).
  - DTD-Synthetic: the authors' paper (WACV 2023, footnote 1) names Google Drive folder 10OyPzvI3H6llCZBxKxFlKWt1Pw1tkMK1;
    file `DTD-Synthetic.zip` id 1_8Puv1Hh0lpISDGx683_077NLkrWNhLE, 356,827,011 B (`&confirm=t` skips the virus-scan
    page). Licence not stated (DTD itself: "for research purposes"). MVTec layout, normal `good`, defects `bad`,
    masks `<stem>_mask.png`; counts 1,200 / 357 / 947 = Table 7 = the authors' supplement Table S2.
  - The official loader takes class names from meta.json and uses the dataset name only in file names (and for
    Real-IAD views), so new dataset names need no upstream change [C].

- **Medical few-shot, where references come from (2026-12-03).** gpu7-v2: 0-shot Kvasir/Endo = paper within 0.1,
  few-shot 4-5 P-AUPR low; per-seed spread is large (Kvasir 1-shot 41.1/47.8/42.5, Endo 2-shot 46.9/55.5/45.6 for
  seeds 10/20/30) [measured]. AnomalyCLIP's writers (github.com/zqhang/AnomalyCLIP generate_dataset_json/kvasir.py,
  endoTect.py, last change 2024-03-19 ff7ca47) write an empty train split and the test images in sorted order, as
  ours [V 2026-12-03]; with the same file names, seeds and sampler they would draw the same references as we do, so a
  different image ORDER explains the gap only if the authors' copies or writers differ. The author's reply in issue
  #14 says Kvasir/Endo references are sampled "from the training set" (their copies may have had a train split of
  anomalous images, which Table 7 would not show; or loose wording) [I]. Unresolved; only the authors can say.
  AnomalyVFM is zero-shot (no references), so its copies settle the test images, not the references.

## 4. Kaggle (Kaggle's own docs, read 2026-11-22)

From https://www.kaggle.com/docs/notebooks and https://www.kaggle.com/docs/datasets [V]:
- GPU options: **1 × P100 16 GB** or **2 × T4 16 GB**; GPU machines have **4 CPU cores and 29 GB RAM**.
- **12 hours** maximum per CPU/GPU session; interactive sessions stop after **20 minutes idle**; long jobs use
  "Save & Run All" (a fresh session runs the notebook top to bottom).
- **20 GB** of auto-saved output in `/kaggle/working`; extra scratch disk outside it is lost after the session.
- Internet is on by default in new notebooks (Settings → Internet); `pip install` works.
- Datasets: **200 GB per dataset**, 200 GB total for private datasets, at most 50 top-level files (use folders);
  uploaded archives are unpacked by Kaggle. Notebook outputs can be attached as inputs to other notebooks.
- Weekly GPU quota: **30 h** (owner read it in the account settings, 2026-11-22). After runs gpu1-v1 (~1 min) and
  gpu1-v2 (50.5 min) the account showed 29 h 08 min left = 52 min used, so **a 2×T4 session counts once, not twice**
  [V 2026-11-22, owner's reading + our run times].
- Colab Pro/Pro+ linking adds 15/30 GPU hours per week (an "experimental, limited time" promotion) [V].
- Image: built `FROM` the Colab runtime image `release-colab-external-images_20261027-060057_RC00`, **Python
  3.13** (github.com/Kaggle/docker-python, `Dockerfile.tmpl` and `kaggle_requirements.txt`, commit e1dbc17d of
  2026-11-16) [V]. The preinstalled torch version: [?] (check `torch.__version__` and
  `torch.cuda.get_arch_list()` in the smoke run). The image changes about every two weeks; a notebook can pin
  its "original environment".

- **Measured on Kaggle T4 x2 (run gpu1-v2, 2026-11-22) [V]:** our venv Python 3.12.3, torch 2.7.1+cu126, cuDNN
  9.5.1, arch list sm_50-sm_90 (includes T4's sm_75), driver 580.178.04, 2 x Tesla T4 15,360 MiB; /tmp had 2,514 GiB
  free, /kaggle/working 19.5 GiB. venv build + sync about 1 min. Input mounts: /kaggle/input/datasets/<owner>/<slug>/
  and /kaggle/input/notebooks/<owner>/<slug>/.
- **Timings (gpu1-v2):** single-pass evaluation of VisA (2,162 images, all 10 settings, 6 metrics) 37.5 min on one
  T4 with the other T4 busy, peak 12.0 GB allocated; training on 16 images: ~21 s per epoch (~1.3 s per image,
  includes data-loader start-up), peak 5.9 GB. Estimate for 15 epochs: MVTec 7-10 h, VisA 9-12 h per T4 [E].
- **Timings (gpu2-v1, 2026-11-22/23) [V]:** full training epoch on one T4 (other T4 busy): MVTec test split
  (1,725 images) ~2,000 s (1.16 s/image), VisA (2,162) ~2,770 s (1.28 s/image); very stable (±1 %); peak 5.89 GB.
  So 15 epochs = MVTec 8.4 h, VisA 11.6 h (does not fit one 11.5 h session next to anything else). Single-pass
  evaluation: VisA->MVTec (1,725 images) 32.3 min, peak reserved 9.98 GB; MVTec->VisA 34.6 min, 10.39 GB.
  Session start-up (inputs + venv + data + CLIP) ~3.5 min; G2 gate ~7 min. Queue wait: still QUEUED at
  16:11, started 19:27 UTC (a Sunday); the push time was not recorded. The `kernels files` listing shows wrong sizes (~930 for 7.5 MB
  checkpoints): do not trust its size column.
- **gpu3-v1 (2026-11-23) [V]:** resume across sessions works at full scale (VisA epoch 13 from gpu2's output ->
  epochs 14-15); cross-session determinism: zero-shot MVTec->VisA re-run byte-identical to gpu1-v2 (CSV, image
  scores, log table). VisA epochs took 2,445 s with the other T4 idle vs ~2,770 s with both training: the 4 shared
  CPUs (data loading) slow concurrent jobs by ~12 %.

### 4.1 Consequences for the environment (decisions in DECISIONS.md)
- **Lock (S4, 2026-11-22):** `pyproject.toml` holds the run environment = the 25 official pins minus `gradio` and
  `opencv-python`, with `opencv-python-headless` 4.12.0.88 → **4.11.0.86** and **`setuptools==80.9.0`** added (both
  forced, §2.4 items 12–13), plus `pyyaml` (ours). `uv lock` (universal: Mac and Linux, 78 packages; torch 2.7.1 pulls
  the CUDA 12.6 `nvidia-*` wheels on Linux x86_64) → `uv.lock`; Kaggle installs the hashed export
  `env/requirements.lock.txt` (`uv export --format requirements-txt --no-dev --no-emit-project --locked`) with
  `uv venv --python 3.12 <dir>` then `uv pip sync --python <dir>/bin/python --require-hashes env/requirements.lock.txt`
  (G1 must confirm it on Kaggle). Unpinned transitive packages resolved to their newest versions on 2026-11-22.
  On the Mac (Python 3.12.14, `uv sync --locked`) every upstream package imports [V 2026-11-22].
- **Date limit (2026-11-22, owner decision):** `[tool.uv] exclude-newer = 2025-12-18` (date of the authors'
  requirements file) for every package not pinned; `certifi` resolved as of 2026-11-22 (old bundles trust
  compromised roots). It moved 31 transitive packages to older versions (e.g. python-dateutil 4.0.0 -> 2.9.0.post0,
  which pandas 2.2.1 was released against); no pinned package changed; tests still pass (293) [V 2026-11-22].
- The official pins **cannot install on Python 3.13**: numpy 1.26.2, scipy 1.13.1 and numba 0.59.1 have no
  cp313 wheels [?: confirm by trying]. So the runs use a **separate Python 3.12 virtual environment** made with
  `uv` inside the Kaggle session, with the official pins (minus gradio and the duplicate OpenCV), locked with
  hashes. This also protects the runs from Kaggle's two-weekly image updates.
- torch 2.7.1 from PyPI is the CUDA 12.6 build; CUDA 12.6 builds still include Pascal (sm_60) and Turing
  (sm_75) kernels, while some CUDA 12.8/12.9 builds dropped Maxwell/Pascal
  (https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)
  [?: confirm with `torch.cuda.get_arch_list()` on Kaggle]. Prefer **T4 × 2**: two jobs can run in parallel
  (one per GPU, `CUDA_VISIBLE_DEVICES=0` / `1`).
- Neither GPU is the paper's V100, and the torch/CUDA versions differ from the authors' unknown environment:
  expect small numerical differences, not bit-identical numbers.

### 4.2 Compute estimates [E] (replace with measurements after the smoke run)
- Paper Table 3: 162–168 ms per image (ViT-L, 518², V100, batch 32; whether per image or per batch is not
  stated) [P]. A T4 has about half the FP32 throughput of a V100, so expect roughly 0.2–0.5 s per image forward.
- One evaluation run (one shot count, one seed) ≈ 10–30 min for VisA (2,162 images) or MVTec (1,725) plus
  metric time. Phase 3 = 2 directions × (1 + 3 × 3) = 20 runs ≈ 4–8 GPU hours.
- One training run (15 epochs, query + reference image through ViT-L per sample) ≈ 3–6 h per direction on one
  T4. Under the 12 h session limit, but save every epoch and support resume in case a session dies.

## 5. Accounts and secrets (the owner does these; secrets never enter the chat)
- Kaggle account with phone verification (needed for GPU and internet): done (owner, 2026-11-22).
- Kaggle API token for the CLI: the docs (github.com/Kaggle/kaggle-api `docs/README.md`, read 2026-11-22) accept
  a token in `~/.kaggle/access_token` or the env var `KAGGLE_API_TOKEN`, or a legacy key `~/.kaggle/kaggle.json`.
  The owner's Mac has both files, mode 600 (contents never read) [V 2026-11-22].
- **CLI method (S6, 2026-11-22) [V]:** always `scripts/kaggle.sh <args>`: `uvx` (no global install) running
  Kaggle/kaggle-api **main at `ad776d4d`** (2026-11-18) with `kagglesdk==0.1.38`. Release 2.2.5 (2026-10-22, the
  newest on PyPI) imports `six` without declaring it (crash; fixed on main 2026-11-03, #1239) and exits 0 when
  Kaggle rejects `datasets create` / `kernels push` / model writes (fixed 2026-11-12, #1243); main also fixes
  `kernels pull` overwriting another kernel's code file (#1242) and wrong-version downloads (#1247, #1249).
  Main still prints "Kaggle CLI 2.2.5": the commit SHA is the identifier. `kernels list --mine` works: account
  `nanonanite`, one unrelated notebook (`nanonanite/chartqa-dt-run`; never touch it). The non-zero exit on a
  rejected write is not yet seen in practice (would need a failing push); every push is also checked with a status
  command. Credentials: the CLI tries `KAGGLE_API_TOKEN` / `~/.kaggle/access_token` first and silently falls back to
  the legacy `~/.kaggle/kaggle.json` (read in `kaggle_api_extended.authenticate`). Claude deleted that file on
  2026-11-22 at the owner's request; the CLI still works with `access_token` alone [V]. The account is
  phone-verified (owner, 2026-11-22). The owner's account lists no legacy API keys (owner, 2026-11-22), so the
  deleted file held no active key. Homebrew has no Kaggle CLI formula [V 2026-11-22].
- Hugging Face account: accept the conditions on `csgaobb/AdaptCLIP`, create a read token for the one download.
- Hugging Face write login (owner, 2026-11-24): created by the owner with `uvx hf auth login --force` (a
  plain `hf auth login` keeps the old read token). Our weights repo: `NanoPhotonic/adaptclip-repro`, **private**,
  first revision `ea4b840` (2026-11-24); Hub LFS SHA-256 of both files = local values (ledgers/DATA.csv) [V].
- MVTec form on mvtec.com.
- GitHub: private repo `Ahmed-Elghazaly/adaptclip-repro` (owner decision 2026-11-22).

## 6. Reproduction gaps the paper leaves open (from the note §3–4; the code answers some)
Answered by the code: optimizer, betas, batch size, temperature 0.07, multi-shot pooling, smoothing σ = 4,
fusion rules, P-AUPR definition (trapezoid), reference sampling (with replacement, train split).
Still open: the authors' hardware/driver/torch versions; whether the released checkpoints came from this exact
code; the meaning of `±` (we assume std over seeds 10/20/30, as `compute_fs_mean_std.py` computes, but the
paper does not say); which category ordering and image identifiers the authors' `meta.json` had (only matters
for datasets without a train split).
