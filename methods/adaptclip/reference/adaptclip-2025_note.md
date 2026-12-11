---
id: "adaptclip-2025"
type: "paper-note"
tier: 1
status: "accepted"
title: "AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection"
authors: "Bin-Bin Gao et al."
venue_year: "arXiv 2025; AAAI 2026 according to the official README checked by the original reader on 2026-10-08"
arxiv: "2505.09926v2"
code: "https://github.com/gaobb/AdaptCLIP"
weights: "Original reader reported two epoch_15.pth adapter checkpoints on Hugging Face; 7.52 MB each; gated access; model card declares GPL-2.0; not downloaded or loaded"
code_licence: "Original reader reported GPL-2.0 licence text in the official repository"
regimes: "Z/R after supervised auxiliary anomaly training; target-trained A baselines; anomalous references for Kvasir and Endo"
read_by: "Codex (GPT-6)"
read_on: "2026-10-08"
read_fixup: "read_fixup v1; independent read-only correction against the paper, inventory, and Codex grade"
pages_read: "1-27 (all main text; references; supplementary material; all supplied figure and table pages)"
external_evidence: "Dated external findings are retained from the original note; external sources were not fetched again during this fixup"
confidence: "High for paper extraction and protocol identification; medium for reproduction because historical code correspondence and model execution were not verified"
---

## 1. Summary (plain words, 4–6 sentences)

AdaptCLIP trains three small components around frozen CLIP encoders to detect and localize anomalies in previously unseen datasets. Its visual and textual adapters learn separately against fixed representations from the opposite modality, while a prompt-query adapter compares each query with reference images using both query context and aligned feature differences. After supervised training on another dataset’s normal and anomalous images, it supports zero-shot inference or inference with a few target reference images without target fine-tuning. Reported by AdaptCLIP, its few-shot results lead many aggregate comparisons across eight industrial and four medical benchmarks, although individual datasets, categories, and metrics have clear exceptions. Its strongest ablation supports retaining context alongside reference residuals; its principal risks for DefectLens are source-test training exposure, ambiguous reference sampling, incomplete statistical reporting, and differences between the paper’s simplified inference and the released code.

All performance values below are **reported by AdaptCLIP**, with table references; none are DefectLens measurements. Arithmetic margins are labelled reader calculations. Scores use the paper’s percentage scale; differences between scores use percentage points. The paper version read is [2505.09926v2](https://arxiv.org/pdf/2505.09926v2); later repository material is identified separately.

This fixup checked the complete primary LaTeX, PDF text, supplied page images, inventory, grade, and reader instructions. Dated external observations from the original note are preserved as inherited evidence, not presented as fresh external checks or as statements from the paper.

## 2. Problem and setting (task, regime, information used at test time, assumptions)

**Authors’ motivation.** Conventional anomaly detectors often require target-product training data and separate models. Universal detection instead needs one model that transfers across products, textures, and medical domains. The authors identify scarce examples, privacy constraints, manual prompt design, expensive sliding-window processing, complicated internal token interactions, and target fine-tuning as obstacles to flexible deployment. These are motivations, rather than demonstrated properties of every competing method. Introduction and Related Work distinguish ordinary target-trained anomaly detection from cross-domain zero/few-shot transfer.

**Architectural proposal.** The paper treats CLIP as a foundation service and places three pluggable adapters at its input or output ends: learned textual prompts at the text input, visual adaptation of encoder outputs, and prompt-query comparison of visual outputs. Its stated design avoids adding learnable token interactions inside intermediate CLIP transformer layers. This is the paper’s architectural claim, not a demonstrated retention guarantee. The inherited current-code observation about `DAPM_replace` in §3 is separate evidence and leaves historical implementation correspondence unresolved. (Abstract; Introduction; §3.2; Figure 2, PDF p.3.)

**Task.** A query image receives an image-level anomaly score and a pixel-level anomaly map. Formal inputs are RGB images \(X\in\mathbb{R}^{H\times W\times3}\), binary image labels \(y\), and pixel masks \(Y\). The base training set contains normal **and anomalous** images with supervision. Thus “zero-shot” concerns the target dataset; AdaptCLIP is not an anomaly-label-free method overall. (§3 problem formulation.)

**Information regimes.**

| Regime | Target information | Actual setting |
|---|---|---|
| Z | Query image; no target reference images or target fine-tuning | Visual/textual adapters trained on an auxiliary anomaly dataset |
| R | Query plus \(k\in\{1,2,4\}\) target reference images per class | References used only at inference; no target gradient updates |
| Medical reference exception | Anomalous reference images on Kvasir and Endo | These datasets contain no normal images; this is not ordinary normal-reference R |
| A comparisons | Target normal training data | RegAD, PromptAD, SimpleNet, UniAD, and OneNIP comparisons use different information or adaptation budgets |

AdaptCLIP’s specified inference uses an individual query and, optionally, its selected references; it does not require an unlabelled target batch or the target test distribution. Related Work contrasts this with ACR’s batch-level testing information and MuSc’s full-shot testing images. This concerns the inference interface, not proof of independence from benchmark exposure during CLIP pretraining or model selection. (§2, Zero-Shot ADs; §3; Figure 2.)

Normal and abnormal textual states provide CLIP’s language prior. The learned textual adapter does not require a hand-designed class-specific description. Nevertheless, selecting reference images from the query’s category requires category association; the absence of textual class names does not eliminate that requirement.

The formulation assumes the base and novel datasets have different distributions. That assumption does not establish source-image disjointness, absence of derivatives, or absence of CLIP pretraining exposure. Reference alignment also assumes useful normal correspondence can be found in feature space. The authors attribute the medical anomalous-reference results to spatial alignment and the assumption that anomaly pixels are mostly sparse; neither assumption is a general contamination guarantee. (§§3, 3.3; §4.2, medical generalization; Conclusion.)

**Conditions and controls.** The experiments test source-trained transfer, reference count, separate versus joint adaptation, contextual versus residual features, and two CLIP backbones. They do not test calibrated accept/reject decisions, conformal guarantees, controlled error rates, explanations, causal diagnosis, severity/action policies, language reasoning, depth processing, or compute-matched target adaptation. (§§3–4; supplementary §8.)

The predictive-coding analogy motivates comparative learning, but no experiment validates a biological account. “Universal” describes the intended transfer task and evaluated domains, rather than a guarantee for arbitrary unseen defects.

## 3. Method (architecture, components, training data, losses with equation numbers, inference steps, key hyper-parameters)

### CLIP scores before adaptation

For a query \(X^q\), frozen CLIP produces local patch features \(F^q\in\mathbb{R}^{N\times d}\) and a global token \(f^q\in\mathbb{R}^{d}\), with \(N=HW/p^2\) for patch size \(p\). Normal and anomalous text embeddings are \(w_n,w_a\in\mathbb{R}^{d}\).

The two illustrative fixed prompts are “a photo of a normal object” and “a photo of a damaged object”. The paper also allows multiple textual descriptions of normal and abnormal states; these examples do not establish the complete historical template ensemble. (§3.1.)

Equation (1) computes each patch’s anomalous probability using a two-class softmax of cosine similarities to \(w_n\) and \(w_a\). Patch scores are reshaped into a grid and interpolated to form a pixel map. Equation (2) applies the analogous comparison to the global token. The equations do not print a temperature parameter.

### Visual adapter: VA

Equation (3) adapts local and global visual representations with residual MLPs:

\[
F^{q'}=F^q+\operatorname{MLP}(F^q;\theta_v^l),\qquad
f^{q'}=f^q+\operatorname{MLP}(f^q;\theta_v^g).
\]

The MLPs have two linear layers and a bottleneck of \(d/4\). The visual adapter learns against **fixed** two-class textual embeddings. This preserves a fixed language anchor while adapting visual features. (§3.2; supplementary §7.)

### Textual adapter: TA

Equation (4) learns separate normal/anomalous prompt embeddings, passed through the frozen textual encoder. Their parameter matrices are \(\theta_a,\theta_n\in\mathbb{R}^{r\times d}\), where \(r\) is prompt length; supplementary §7 sets \(r=12\). The text branch learns against **fixed** visual features. Learned prompts replace handcrafted semantic templates in this branch; they are not natural-language explanations. (§3.2, Equation 4; supplementary §7.)

The two branches are independently anchored to frozen representations. The paper calls this alternating learning and contrasts it with simultaneously adapting both sides of the same visual-text comparison. The released implementation can train the independent branches in the same optimization iteration; the original reader recorded the author’s clarification in issue #15. It should not be implemented by assuming an unstated epoch-by-epoch alternation schedule.

### Prompt-query adapter: PQA

PQA learns from a query and one normal prompt during auxiliary training, then supports multiple references at inference.

1. **Feature alignment, Equation (5).** For each query patch, find its nearest reference patch by Euclidean feature distance. Correspondence is independent for every query patch and need not be bijective. This is feature matching, not geometric registration with a known physical transformation. The paper motivates alignment because subtracting features at the same spatial position can fail when otherwise corresponding objects are rotated or translated. (§3.3.)
2. **Context plus residual, Equation (6).**

   \[
   \bar F=F^q+\left|F^q-F^{p,\mathrm{aligned}}\right|.
   \]

   The query features retain object context; absolute differences represent deviation from matched reference features. The operation is an elementwise **sum**, not concatenation.
3. **Segmentation head, Equation (7).** A learned decoder maps joint features to a pixel prediction. The paper describes an initial \(1\times1\) convolution followed by blocks containing \(3\times3\) convolution, batch normalization, ReLU, and \(2\times2\) transposed convolution, each upsampling by two. Supplementary §7 specifies first hidden width 128, then halved widths until the final width is two; this applies to the lightweight segmentation head as well as the global MLP.
4. **Global head, Equation (8).**

   \[
   \hat y_p=\operatorname{MLP}\left(
   \frac{\operatorname{AvgPool}(\bar F)+\operatorname{MaxPool}(\bar F)}{2};
   \theta_p^g\right).
   \]

   The MLP starts with hidden width 128, subsequently halves widths, and ends in two outputs.

PQA uses features from layers 6, 12, 18, and 24. TA and VA use the final layer; global image tokens are taken from layer 24. The authors say multilayer features improve prediction, but write the §3.3 equations for a single layer for simplicity. The paper supplies neither an independent layer-count ablation nor the exact operation that fuses the four layers’ features or predictions. (§3.3; supplementary §7.)

The exact rule for aggregating two or four reference images **inside PQA is not stated**. Figure 3 depicts one query and one prompt; the support for several inference references does not specify pooling, per-reference prediction averaging, or another aggregation rule. The inherited current-code observation about pooling patches across shots below is more specific than the paper and does not establish the historical rule. (§3 formulation; §3.3; Figure 3; supplementary §7.)

### Training and inference

The paper reports cross-entropy loss for image classification and Focal plus Dice losses for pixel segmentation, following AnomalyCLIP. It does not give full loss equations, weights, Focal parameters, or the detailed Dice implementation. Training lasts 15 epochs at learning rate 0.001, using PyTorch and one V100. (§3.4; supplementary §7.)

Paper-level inference averages:

- Z: visual and textual branch predictions.
- R: visual, textual, and prompt-query branch predictions.

Figure 3 switches between zero-shot and few-shot inference and explicitly marks **few-shot as the default**. It illustrates pixel inference; the text says the image-level counterpart follows by replacing patch features with global features. The alignment expression in that figure is illustrative pseudocode with malformed tensor/index syntax, not an executable implementation of pairwise nearest-patch matching. Equation (5) is the mathematical specification. (§3.4; Figure 3, PDF p.5.)

**Training data:** MVTec AD’s test split supplies supervised auxiliary queries for evaluation on other datasets; VisA’s test split supplies auxiliary queries for evaluation on MVTec. See §4 and §10.

**Additional paper reporting gaps.**

| Detail | Paper status and checked location |
|---|---|
| Optimizer, weight decay, learning-rate schedule, gradient clipping | **Not stated** in supplementary §7; the learning rate and epoch count alone do not define an optimization schedule. |
| Loss coefficients, Focal parameters, detailed Dice implementation | **Not stated** in §3.4 or supplementary §7. |
| Two-/four-reference aggregation within PQA | **Not stated** in §3.3, Figure 3, or supplementary §7. |
| Operation fusing four feature layers or their predictions | **Not stated** in §3.3 or supplementary §7. |
| Learned-prompt initialization, tokenization, special-token handling | **Not stated** in §3.2 or supplementary §7. |
| Logit temperature, explicit normalization, projection conventions beyond the printed cosine/Euclidean formulas | **Not stated sufficiently for reproduction** in Equations 1–5 or supplementary §7. Cosine similarity itself is defined mathematically; an additional normalization/projection implementation must not be inferred. |

### Current-code findings, distinct from the paper specification

The original reader recorded checking raw official source on 2026-10-08. These inherited findings concern that repository snapshot, whose exact correspondence to the May 2025 experiments remains unverified. The sources were not fetched again during this paper fixup.

| Finding | Reproduction implication |
|---|---|
| `train.py` uses Adam with learning rate 0.001 and betas `(0.5, 0.999)`; default training seed 10; one training reference | These details are available in code rather than fully specified in the paper. Independent branch losses are summed in one backward pass. |
| Official training script uses batch size 8 and `--pq_context` | Do not confuse this with Table 3’s batch-32 speed evaluation. |
| The model calls `DAPM_replace`; the implementation contains original and value-value attention paths | The released visual feature computation contains an internal attention modification beyond the paper’s input/output-adapter description. Its separate contribution is not ablated in the paper. |
| Static text for VA uses a template ensemble; TA uses learned prompts | “No handcrafted prompts” should be limited to the learned TA branch. |
| Features are normalized and cosine scores use temperature 0.07 | This is omitted from Equations (1)–(2). |
| Alignment pools reference patches across shots and uses nearest cosine similarity on normalized features | Euclidean and cosine rankings agree for normalized vectors; multi-shot pooling is more specific than the paper’s description. |
| PQA adds normalization; its decoder starts with a \(3\times3\) convolution | Check numerical parity with the paper’s \(1\times1\) description. |
| Global PQA pooling uses top-10 mean plus average pooling | It differs from the maximum-plus-average operation printed in Equation (8). |
| Few-shot inference adds harmonic fusion with an alignment-distance map; Gaussian smoothing uses sigma 4 | The final output is more elaborate than the three-way arithmetic average in Figure 3. |
| Image scoring also uses the anomaly map’s maximum | Reproducing only the global-token equations will not reproduce current inference. |

Sources retained from the original reading: [training implementation](https://github.com/gaobb/AdaptCLIP/blob/main/train.py), [test implementation](https://github.com/gaobb/AdaptCLIP/blob/main/test.py), [adapter and encoder implementation](https://github.com/gaobb/AdaptCLIP/blob/main/adaptcliplib/adaptclip.py), and [training script](https://github.com/gaobb/AdaptCLIP/blob/main/scripts/train_adaptclip.sh).

These are implementation observations, not evidence that a particular difference caused the paper’s reported gains.

## 4. Data and protocol (datasets, splits, auxiliary training data, resolution, metric definitions, seeds)

### Exact transfer protocol

Reported by AdaptCLIP (§4.1; supplementary §6):

- Train on **MVTec AD test data**, including normal images, anomaly images, image labels, and pixel masks; evaluate zero/few-shot on the other datasets.
- For evaluation on **MVTec AD**, train on **VisA test data** instead.
- Do not fine-tune on target data.
- Draw \(k=1,2,4\) reference images randomly from each target category for few-shot inference. Formal §3 states target references are inference-only.
- Kvasir and Endo have no normal images; their reference images are anomalous. The paper explicitly supports this exception in **main §4.2’s medical-generalization discussion**. Table 7 and supplementary §6 establish the absence of normal images; inherited author issue #14 provides a later clarification.

The **historical target reference split/pool is not stated**: random per-category selection does not identify whether references came from an ordinary training split, an independent reference split, or test data. Sampling with or without replacement, query exclusion, duplicate/near-duplicate screening, and screening for shared physical objects are also **not stated**. (§3 formulation; §4.1; supplementary §§6–7.)

Exact auxiliary image identifiers/manifests, subsampling rules, and actual consumed auxiliary training-image counts are **not stated**. The benchmark’s ordinary normal training split is not the same thing as AdaptCLIP’s supervised auxiliary query split. Table 7’s nominal counts must not be relabelled as measured training consumption or as proof of a historical reference pool. (§4.1; supplementary §§6–7; Table 7.)

### Complete Table 7: dataset statistics

**Reported by AdaptCLIP, Table 7.** Annotation columns indicate whether image-level and pixel-level anomaly annotations are present. “Pose-agnostic” preserves the authors’ designation.

| Dataset | Domain/modality | Category type | Classes | Pose-agnostic | Image annotation | Pixel annotation | Nominal train normal | Test normal | Test anomaly |
|---|---|---|---:|---|---|---|---:|---:|---:|
| MVTec | Industrial photography | Objects/textures | 15 | No | Yes | Yes | 3,629 | 467 | 1,258 |
| VisA | Industrial photography | Objects | 12 | No | Yes | Yes | 8,659 | 962 | 1,200 |
| BTAD | Industrial photography | Objects/textures | 3 | No | Yes | Yes | 1,799 | 451 | 290 |
| MVTec3D | Industrial photography | Objects | 10 | No | Yes | Yes | 2,656 | 249 | 948 |
| DTD | Industrial photography | Textures | 12 | No | Yes | Yes | 1,200 | 357 | 947 |
| KSDD | Industrial photography | Texture | 1 | No | Yes | Yes | 857 | 286 | 54 |
| MPDD | Industrial photography | Objects | 6 | Yes | Yes | Yes | 888 | 176 | 282 |
| Real-IAD | Industrial photography | Objects | 30 | No | Yes | Yes | 36,465 | 63,256 | 51,329 |
| Br35H | Medical MRI | Brain | 1 | Yes | Yes | No | 0 | 1,500 | 1,500 |
| Covid | Medical X-ray | Chest | 1 | Yes | Yes | No | 0 | 1,341 | 219 |
| Kvasir | Medical endoscopy | Gastrointestinal tract | 1 | Yes | No | Yes | 0 | 0 | 1,000 |
| Endo | Medical endoscopy | Gastrointestinal tract | 1 | Yes | No | Yes | 0 | 0 | 200 |

“MVTec3D” experiments use RGB imagery: the formulation is RGB and supplementary image paths explicitly identify RGB. No depth, point-cloud, or RGB-D processing is demonstrated. (§3; Figure 11 and its LaTeX image paths.)

DTD refers to the synthetic-anomaly texture benchmark; supplementary paths name `DTD-Synthetic`. The paper associates DTD with reference [1], Toshimichi Aota, Lloyd Teh Tzer Tong, and Takayuki Okatani, *Zero-shot versus many-shot: Unsupervised texture anomaly detection*, WACV 2023. This identifies the cited benchmark source; it does not supply a complete generation/provenance manifest. (§4.1; supplementary §6; Figure 12 source paths; reference [1].)

The paper names **KSDD**, with electrical commutators in Table 21, and cites reference [38], Domen Tabernik et al., *Segmentation-based deep-learning approach for surface-defect detection*, Journal of Intelligent Manufacturing 31(3):759–776, 2020. It does not name KSDD2; equivalence to our KSDD2 manifest is not established. (§4.1; Tables 7 and 21; reference [38].)

### Resolution and preprocessing

The main backbone is CLIP ViT-L/14@336px, run at **518×518**, rather than its nominal 336-pixel resolution. The smaller-backbone ablation uses ViT-B-16+240 at **512×512**. WinCLIP/InCTRL comparisons also include native 240-pixel settings, so not every comparison is resolution-matched. (Supplementary §7; Tables 3 and 6.)

The original reader recorded that current preprocessing resizes images to a square with bicubic interpolation and applies CLIP normalization. Masks are resized/cropped and thresholded. The current test code resizes Real-IAD evaluation maps and ground truth to **256×256**. This metric-grid detail is not stated in the paper. Exact augmentation, interpolation, smoothing, and resizing choices used for the historical results are not fully recoverable from the paper alone. Sources retained from the original reading: [dataset/preprocessing implementation](https://github.com/gaobb/AdaptCLIP/blob/main/dataset/dataset.py), [test implementation](https://github.com/gaobb/AdaptCLIP/blob/main/test.py).

### Metrics and uncertainty

Main tables use **I-AUROC** for image classification and **P-AUPR** for segmentation. The authors prefer pixel AUPR because anomaly pixels are scarce. Supplementary Tables 9–12 add I-AUPR, I-F1max, P-AUROC, and P-F1max. (§4.1; supplementary §8.)

The paper says results average over categories within a dataset. Industrial AVG summarizes eight industrial datasets; medical classification AVG uses Br35H/Covid, while medical segmentation AVG uses Kvasir/Endo. **Formal weighting formulas for category means and industrial/medical AVG columns are not stated.** The printed aggregates are retained; no replacement means were calculated for the extracts. (§4.2; supplementary §8; Tables 1–2 and 9–12.)

**AUPR is not AUPRO.** No AUPRO/FPR-limited result is reported in this paper. Whether AUPR uses average precision or trapezoidal precision-recall integration is **not stated**. The precise pixel aggregation/pooling convention is also **not stated**: the paper does not specify, for example, whether all pixels are pooled before computing a curve or per-image metrics are averaged, nor a complete formula across categories. (§4.1; supplementary §8.)

The original reader recorded that current `metrics/aupr.py` integrates a precision-recall curve with `auc`, while some test labels say AP. Historical metric-code correspondence still needs verification. Current F1max searches a labelled evaluation precision-recall curve: it does not supply an independently calibrated operating threshold. The paper itself does not state the precise threshold-search procedure. Sources retained from the original reading: [AUPR implementation](https://github.com/gaobb/AdaptCLIP/blob/main/metrics/aupr.py), [metric aggregation](https://github.com/gaobb/AdaptCLIP/blob/main/tools/effecient_metric.py).

The paper prints `±` values but does not state their statistical meaning, seed values, reference-resampling repetition counts, independently trained seed counts, or whether uncertainty includes training randomness. They must not be called confidence intervals. Confidence intervals, paired significance tests, bootstrap procedures, and other statistical tests supporting the word “significantly” are **not stated**. (§§4.2–4.4; Tables 1–2 and 9–22.)

The original reader recorded that current scripts use seed 10 for zero-shot and 10/20/30 for few-shot evaluation; that inherited code observation does not retroactively prove the exact paper-run protocol.

### Comparison fairness

The authors claim the same training/testing protocol and, specifically, the **same few-shot normal image prompts** for competing methods. This is an author-reported control; the paper does not provide the selected reference identifiers needed to independently verify matching. It must be read together with the following baseline exceptions. (§4.1; supplementary §7.1.)

| Comparator | What the authors used | Caveat |
|---|---|---|
| WinCLIP/WinCLIP+ | An unofficial implementation because official code was unavailable at the paper’s time. WinCLIP+ stores multiscale features from few-shot normal images in a memory bank, scores each query feature against its nearest reference feature by distance/similarity, and averages visual-reference and language-guided scores. | Different backbone/resolution; unofficial reproduction. The implementation named is `zqhang/Accurate-WinCLIP-pytorch`. (§7.1.) |
| AnomalyCLIP | Official models | A close auxiliary-trained CLIP comparator, but adaptation/feature extraction details differ. (§7.1.) |
| AnomalyCLIP+ | Authors’ addition of WinCLIP-like patch feature association and reference memory; averages zero-shot predictions guided by learned text prompts with few-shot predictions guided by normal images | This is an author-constructed few-shot extension, not simply the original AnomalyCLIP method. (§7.1.) |
| AdaCLIP† | Retrained using the same MVTec/VisA source protocol | The dagger identifies reimplementation. Original AdaCLIP uses industrial **and medical** auxiliary datasets, which complicates an industry-to-medical transfer comparison; the paper changes that setup for its † results. (§7.1; Tables 1–2.) |
| InCTRL | Official shot-specific models | No one-shot model was available, so the two-shot-trained checkpoint evaluates one-shot input. Pixel segmentation uses the authors’ residual-map extension; the original method targets image classification. (§7.1.) |
| PromptAD | Target per-class retraining, with separate image/pixel models | Target training is permitted for this comparator; only MVTec/VisA comparisons are supplied. (§7.1.) |
| RegAD | Eight-shot comparison | More references and a different training setup. (§4.3; Table 4.) |
| SimpleNet/UniAD/OneNIP | Full-shot target-trained methods | Different target-information budgets; Table 4 is not a matched-data or matched-compute causal test. (§4.3; Table 4.) |

Supplementary §7.1 gives these exceptions. There are **no MLLM baselines** and no numerical PatchCore comparison.

### Stated / not-stated checklist

| Item | Status and location |
|---|---|
| Auxiliary query datasets and split names | **Stated:** MVTec test; VisA test for MVTec evaluation (§4.1; supplementary §6). |
| Normal/anomaly auxiliary supervision | **Stated:** image labels and pixel masks (§3 formulation; §3.4). |
| Exact auxiliary identifiers/manifests and source-group provenance | **Not stated:** checked §§3–4 and supplementary §§6–7. |
| Auxiliary subsampling and actual consumed training-image counts | **Not stated:** §4.1 and supplementary §§6–7. Table 7 gives nominal benchmark counts. |
| PQA training reference pool and exact sampler | **Partly stated:** one-prompt training (§3.3); inherited current-code observations use auxiliary normal training references. Historical manifest/sampler not stated. |
| Target reference counts and selection | **Stated:** random per-class 1/2/4 images (§3 formulation). |
| Historical target reference split/pool | **Not stated:** §3, §4.1, supplementary §§6–7. Normal training counts do not identify the reference pool. |
| Sampling replacement and reference/query separation | **Not stated:** with/without replacement, query exclusion, duplicate/near-duplicate screening, and shared-physical-object screening (§§3–4; supplementary §§6–7). |
| Medical anomalous-reference exception | **Stated:** main §4.2 medical-generalization discussion; Table 7 establishes missing normal images. Later author issue #14 is separate inherited evidence. |
| Learned prompt length and shape | **Stated:** \(\theta_a,\theta_n\in\mathbb{R}^{r\times d}\), \(r=12\) (§3.2; supplementary §7). |
| Reference class association | **Stated:** references drawn per class (§3); no classifier for unknown reference category supplied. |
| Resolution/backbone/layers | **Stated:** 518², ViT-L/14@336, layers 6/12/18/24; Table 6 smaller-backbone settings (supplementary §7). |
| Complete preprocessing/postprocessing | **Not stated:** checked §§3.4, 4.1, supplementary §7; inherited current-code findings supply additional details. |
| Metric names and category means | **Stated:** §4.1 and supplementary §8. |
| Formal category/domain averaging weights | **Not stated:** supplementary §8; Tables 1–2 and 9–12. |
| Precise pixel pooling/aggregation | **Not stated:** §4.1 and supplementary §8. |
| AUPRO integration/FPR limit | **Not stated/not reported:** no paper AUPRO result. |
| AUPR integration convention; deployment threshold | **Not stated:** paper §§4.1 and 8; inherited current code differs from an AP interpretation. |
| Seeds and uncertainty | **Not stated:** exact seeds, reference-resampling repetitions, independently trained seed counts, and meaning of `±` (Tables 1–2 and 9–22). |
| Statistical inference | **Not stated:** confidence intervals, paired significance tests, bootstrap procedures, or other tests for claimed significance (§§4.2–4.4). |
| Development/calibration split | **Not stated:** checked §§3–4 and supplementary §§6–8. |
| Where architecture/hyperparameters/fusion were selected | **Not stated:** checked §§3–4, supplementary §7, Tables 5–6. |
| Epochs/learning rate/GPU | **Stated:** 15/0.001/one V100 (supplementary §7). |
| Optimizer/weight decay/schedule/gradient clipping | **Not stated:** supplementary §7. Inherited current code supplies some implementation details. |
| Training batch/precision | **Not fully stated:** batch-32 timing is not the training batch; historical provenance remains missing. |
| Loss coefficients/Focal parameters/Dice implementation | **Not stated:** §3.4; supplementary §7. |
| Prompt initialization/tokenization/special tokens | **Not stated:** §3.2; supplementary §7. |
| Multireference aggregation and multilayer fusion | **Not stated:** §3.3; Figure 3; supplementary §7. |
| Temperature/normalization/projection implementation conventions | **Not stated beyond the printed formulas:** Equations 1–5; supplementary §7. |
| Inference parameters/timing | **Stated:** Table 3; batch 32 and V100 (§4.2 efficiency discussion). |
| V100 memory capacity/training wall time/peak memory/cost | **Not stated:** supplementary §7 and efficiency discussion. |
| Official code/model release | **Promised:** abstract provides a future code-and-model release statement and URL. Later availability is external evidence (§9). |
| Paper code/weight licences | **Not stated:** abstract and supplementary §7. |
| Dataset licences/redistribution terms | **Not stated:** supplementary §6, Table 7, and references. |
| Foundation-weight licences/exact pretraining corpus/exposure | **Not stated:** §§3.1 and 7; benchmark pretraining exposure is not audited. |
| Package versions/commit/checkpoint hashes/file names | **Not stated:** supplementary §7 and abstract. |
| Checkpoint identities and exclusion of both MVTec/VisA test supervision | **Not stated:** the paper identifies training datasets but no downloadable checkpoint identifiers or supplied checkpoint excluding both (§4.1; supplementary §§6–7). |

## 5. Reported results (key numbers with table refs, labelled “reported by”; protocol caveats)

The complete numerical appendix is §15. It retains every numerical cell from performance Tables 1, 2, 4–6, and 9–22, including all baselines and categories. Tables 3, 7, and 8 are reproduced completely in §§7, 4, and 9 respectively.

### Main benchmarks

**Reported by AdaptCLIP, Tables 1–2.** Each cell is I-AUROC / P-AUPR, on the paper’s percentage scale.

| Dataset | Z | 1-shot | 2-shot | 4-shot |
|---|---|---|---|---|
| MVTec | 93.5 / 38.3 | 94.5±0.5 / 53.7±0.9 | 95.7±0.6 / 55.1±0.5 | 96.6±0.3 / 57.2±0.8 |
| VisA | 84.8 / 26.1 | 90.5±1.2 / 38.9±0.3 | 92.2±0.8 / 40.7±0.6 | 93.1±0.2 / 41.8±0.6 |
| BTAD | 91.0 / 41.8 | 93.4±0.0 / 60.6±1.0 | 93.4±0.2 / 61.0±0.6 | 93.3±0.3 / 62.3±0.3 |
| MVTec3D RGB | 78.6 / 31.4 | 81.7±1.5 / 40.7±0.6 | 82.9±1.1 / 42.3±1.1 | 84.2±0.6 / 44.5±0.3 |
| DTD | 96.0 / 68.7 | 98.0±0.0 / 76.9±0.1 | 98.3±0.0 / 77.4±0.2 | 98.5±0.1 / 78.2±0.2 |
| KSDD | 98.1 / 58.3 | 96.9±0.3 / 57.8±1.2 | 97.2±0.0 / 57.5±1.1 | 97.0±0.2 / 56.4±1.4 |
| MPDD | 73.6 / 25.3 | 83.8±2.2 / 33.5±2.5 | 84.4±0.7 / 35.0±0.7 | 86.8±1.1 / 37.4±1.1 |
| Real-IAD | 74.2 / 28.2 | 81.8±0.3 / 36.6±0.1 | 82.9±0.2 / 37.8±0.1 | 83.9±0.2 / 39.1±0.3 |

**Reported by AdaptCLIP, aggregate comparisons in Tables 1–2:**

- Z industrial I-AUROC: AdaptCLIP **86.2**, AnomalyCLIP 84.3, AdaCLIP† 83.1.
- Z industrial P-AUPR: AdaptCLIP **39.7**, below AdaCLIP† **41.3**, above AnomalyCLIP 37.7.
- 1/2/4-shot industrial I-AUROC: AdaptCLIP **90.1/90.8/91.7**, versus AnomalyCLIP+ **88.0/88.6/89.4**.
- 1/2/4-shot industrial P-AUPR: AdaptCLIP **49.8/50.9/52.1**, versus AnomalyCLIP+ **39.3/40.1/41.1**.
- Z medical classification I-AUROC: AdaptCLIP **90.7**, AdaCLIP† 83.0, AnomalyCLIP 86.0.
- Z medical segmentation P-AUPR: AdaptCLIP **48.7**, AdaCLIP† 40.1, AnomalyCLIP 43.1.
- Few-shot medical P-AUPR is **50.8/51.1/49.9**: more references do not monotonically improve it.

**Medical improvement conflict.** Main §4.2’s narrative claims a 6.3% AUROC improvement over AdaCLIP, but Table 1’s zero-shot medical averages do not support that subtraction. Reader calculation from the values **reported by AdaptCLIP, Table 1** is \(90.7-83.0=\mathbf{7.7}\) percentage points. The claimed 6.3 is retained as an unexplained narrative/table conflict, not as a verified table-derived result. The pixel improvement does match: reader calculation from **Table 2** is \(48.7-40.1=\mathbf{8.6}\) percentage points. Neither aggregate margin is a gain on every medical dataset.

**One-shot margins against AnomalyCLIP+.** From values reported by AdaptCLIP in Tables 1–2:

| Dataset | AdaptCLIP I-AUROC / P-AUPR | AnomalyCLIP+ I-AUROC / P-AUPR | Reader-calculated difference, percentage points |
|---|---|---|---|
| VisA | 90.5 / 38.9 | 86.1 / 24.8 | +4.4 / +14.1 |
| Real-IAD | 81.8 / 36.6 | 78.2 / 27.9 | +3.6 / +8.7 |

These are differences between printed means; no paired statistical significance is established.

### Supplementary aggregate metrics

**Reported by AdaptCLIP, Tables 9–12.** Columns are 0/1/2/4 shots.

| Table/metric | Industrial AVG | Medical AVG |
|---|---|---|
| 9: I-AUPR | 88.8 / 91.8 / 92.5 / 93.2 | 74.8 / 85.5 / 87.9 / 88.8 |
| 10: I-F1max | 86.4 / 88.7 / 89.2 / 89.7 | 71.6 / 80.5 / 83.5 / 84.8 |
| 11: P-AUROC | 95.5 / 96.9 / 97.1 / 97.3 | 84.3 / 84.9 / 85.1 / 84.4 |
| 12: P-F1max | 43.2 / 51.3 / 52.2 / 53.4 | 52.6 / 53.7 / 54.2 / 53.9 |

Z medical I-AUPR **74.8** is slightly below AnomalyCLIP’s **74.9**. Z industrial P-AUROC **95.5** is below AnomalyCLIP’s **95.6**. High aggregate AUROC does not establish strong localization precision.

### Complete Table 4: many/full-shot comparison

**Reported by AdaptCLIP, Table 4.** Cells are I-AUROC / P-AUPR.

| Method | Shots | MVTec | VisA | BTAD |
|---|---:|---|---|---|
| AdaptCLIP | 1 | 94.5 / 53.7 | 90.5 / 38.9 | 93.4 / 60.6 |
| AdaptCLIP | 4 | 96.6 / 57.2 | 93.1 / 41.8 | 93.3 / 62.3 |
| RegAD | 8 | 91.2 / 51.1 | 79.7 / 28.6 | 90.7 / 40.5 |
| PromptAD | 4 | 96.6 / 52.9 | 89.1 / 31.5 | — |
| SimpleNet | Full | 78.2 / 24.8 | 89.2 / 33.1 | 90.3 / 36.2 |
| UniAD | Full | 96.5 / 44.7 | 90.8 / 33.6 | 92.2 / 50.9 |
| OneNIP | Full | 97.9 / 63.7 | 92.5 / 43.3 | 92.6 / 56.8 |

Reader subtraction: four-shot AdaptCLIP trails OneNIP on MVTec by **1.3 I-AUROC and 6.5 P-AUPR percentage points**. On VisA it exceeds OneNIP by 0.6 I-AUROC but trails by 1.5 P-AUPR. On BTAD it exceeds OneNIP by 0.7/5.5 percentage points. These comparisons do not show that four-shot AdaptCLIP universally surpasses full-shot methods.

Against four-shot PromptAD, MVTec I-AUROC ties and P-AUPR improves by 4.3 percentage points; VisA improves by 4.0/10.3 percentage points. These margins concern the supplied implementations/protocols, without significance testing.

### Bold/best-claim audit

| Claim | What supports it | Qualification |
|---|---|---|
| State of the art across 12 benchmarks | Many winning aggregate and dataset cells in Tables 1–2 and 9–12 | Not every dataset, metric, or shot count; no statistical significance established. |
| Figure 1 caption: best image AUROC and pixel AUPR using one normal prompt across 12 benchmarks | Leading one-shot industrial/medical aggregates in Tables 1–2 | This is not true for every eligible dataset: Table 1 MVTec I-AUROC is 94.5 versus AnomalyCLIP+ 95.2; KSDD is 96.9 versus 97.5; Table 2 MPDD P-AUPR is 33.5 versus 34.2. Medical benchmarks also do not all provide both metrics. |
| Few-shot superiority | Strong industrial segmentation averages; Table 2 four-shot wins all listed industrial P-AUPR comparisons | One/two-shot MPDD P-AUPR trails AnomalyCLIP+; Table 1 one-shot MVTec and all few-shot KSDD I-AUROC trail AnomalyCLIP+. |
| Strong zero-shot detector | Best industrial/medical I-AUROC averages in Table 1 | MPDD zero-shot I-AUROC trails AnomalyCLIP; Br35H trails AdaCLIP†. Industrial zero-shot P-AUPR trails AdaCLIP†. |
| Better localization | Few-shot P-AUPR/P-F1max gains | Zero-shot P-AUPR loses to a baseline on every industrial dataset except KSDD. P-AUROC has additional exceptions. |
| More prompts generally help | Most industrial means improve | KSDD, Br35H, several categories, and medical segmentation show declines. |
| Alternating beats joint | Table 5 rows 3–4 | Supports independent fixed-anchor branches in this experiment; does not establish a temporal alternation schedule or universal mechanism. |
| Larger CLIP always improves performance | Table 6 mainly favours ViT-L | MVTec zero-shot P-AUPR ties; backbone and resolution change together. |
| Preserves original CLIP ability | Architectural argument; Figure 1/Table 8 checkmarks | No general CLIP classification/retrieval evaluation measures retained ability. |
| Simpler/more efficient | Few learned parameters; Table 3 | Total foundation-model footprint remains large; ViT-L AdaptCLIP is slightly slower than ViT-L AnomalyCLIP in the printed timing. |

Additional table checks: few-shot I-AUPR loses on DTD, KSDD, and MPDD; few-shot I-F1max loses on DTD and KSDD; P-AUROC loses on MVTec and KSDD at all few-shot counts, and on DTD at one/two shots. Table 12 one/two-shot MPDD P-F1max also trails AnomalyCLIP+. The complete extract preserves the cells needed to audit every highlighted entry.

## 6. Ablations and insights (what mattered and by how much)

### Complete Table 5

**Reported by AdaptCLIP, Table 5.** Cells are I-AUROC / P-AUPR.

| Row | Configuration | Shots | TA | VA | PQA | MVTec | VisA |
|---:|---|---:|---|---|---|---|---|
| 0 | Naive CLIP | 0 | No | No | No | 91.1 / 33.0 | 82.1 / 18.0 |
| 1 | TA only | 0 | Yes | No | No | 92.2 / 31.4 | 82.9 / 19.7 |
| 2 | VA only | 0 | No | Yes | No | 90.5 / 39.4 | 81.0 / 22.1 |
| 3 | Joint TA+VA | 0 | Yes | Yes | No | 89.3 / 36.2 | 81.6 / 21.5 |
| 4 | Alternating TA+VA | 0 | Yes | Yes | No | 93.5 / 38.3 | 84.8 / 26.1 |
| 5 | PQA without context | 1 | No | No | Yes | 62.6 / 7.0 | 85.3 / 28.7 |
| 6 | PQA with context | 1 | No | No | Yes | 88.1 / 50.2 | 88.9 / 38.1 |
| 7 | Full AdaptCLIP | 1 | Yes | Yes | Yes | 94.2 / 52.5 | 92.0 / 38.8 |

Reader calculations from those printed values; differences are percentage points:

| Change | MVTec ΔI / ΔP | VisA ΔI / ΔP | Interpretation |
|---|---|---|---|
| TA versus naive | +1.1 / −1.6 | +0.8 / +1.7 | Primarily helps classification; segmentation improvement is not universal. |
| VA versus naive | −0.6 / +6.4 | −1.1 / +4.1 | Helps localization while classification can decline. |
| Alternating versus joint | +4.2 / +2.1 | +3.2 / +4.6 | Fixed opposite-modality anchors outperform joint adaptation here. |
| Context versus residual-only PQA | +25.5 / +43.2 | +3.6 / +9.4 | Strongest evidence for retaining query context. |
| Full versus contextual PQA | +6.1 / +2.3 | +3.1 / +0.7 | Language/visual branches complement comparative prediction. |
| Full one-shot versus alternating zero-shot | +0.7 / +14.2 | +7.2 / +12.7 | Includes the additional reference information; not an equal-information ablation. |

The authors interpret joint adaptation’s weakness as overfitting a small anomaly dataset lacking fine-grained text supervision. No training/validation curves or direct overfitting diagnostic isolate that explanation. Residual-only MVTec’s 62.6/7.0 is a substantial failure; this supports the contextual feature design more strongly than an abstract appeal to comparative learning.

Table 5’s full one-shot **94.2/52.5 and 92.0/38.8** differ from Tables 1–2’s one-shot headline means **94.5/53.7 and 90.5/38.9**. Different experimental randomness/settings could explain this, but the paper does not identify the cause.

### Complete Table 6

**Reported by AdaptCLIP, Table 6.**

| Backbone | Input | Shots | MVTec I/P | VisA I/P |
|---|---|---:|---|---|
| ViT-B-16+240 | 512×512 | 0 | 83.9 / 38.3 | 75.4 / 19.5 |
| ViT-L/14@336px | 518×518 | 0 | 93.5 / 38.3 | 84.8 / 26.1 |
| ViT-B-16+240 | 512×512 | 1 | 92.4 / 52.3 | 85.2 / 30.3 |
| ViT-L/14@336px | 518×518 | 1 | 94.2 / 52.5 | 92.0 / 38.8 |

Reader calculations from Table 6: changing the zero-shot configuration from ViT-B to ViT-L improves I-AUROC by **9.6 percentage points on MVTec** and **9.4 on VisA**. MVTec zero-shot P-AUPR remains **38.3** for both configurations. The small backbone nearly matches MVTec one-shot segmentation but loses substantial VisA performance. Resolution also changes from 512² to 518², so this does not isolate model size alone.

**Not independently ablated:** alignment versus no alignment; sum versus concatenation; learned fusion versus fixed fusion; fusion weights; temperature; smoothing; top-k pooling; attention replacement; prompt length; bottleneck width; reference contamination; reference selection/sampling policies; one versus four feature layers; the multilayer fusion operation; exact head architecture; loss choices and independent loss contributions; input resolution. The paper does not identify which of these were selected on development data. (§4.4; Tables 5–6; supplementary §7.)

## 7. Compute and efficiency

**Complete Table 3, reported by AdaptCLIP.** Parameter counts are millions, shown as foundation parameters + learned parameters. Timing uses one V100 and batch size 32.

| Shots | Method | Backbone | Input | Parameters M | Inference ms |
|---:|---|---|---|---|---:|
| 0 | WinCLIP | ViT-B-16+240 | 240×240 | 208.4 + 0.0 | 201.3 |
| 0 | WinCLIP | ViT-B-16+240 | 512×512 | 208.4 + 0.0 | 3912.6 |
| 0 | AdaCLIP | ViT-L/14@336px | 518×518 | 428.8 + 10.7 | 212.0 |
| 0 | AnomalyCLIP | ViT-L/14@336px | 518×518 | 427.9 + 5.6 | 154.9 |
| 0 | AdaptCLIP-Zero | ViT-B-16+240 | 512×512 | 208.4 + 0.4 | 49.9 |
| 0 | AdaptCLIP-Zero | ViT-L/14@336px | 518×518 | 427.9 + 0.6 | 162.2 |
| 1 | WinCLIP+ | ViT-B-16+240 | 240×240 | 208.4 + 0.0 | 339.5 |
| 1 | WinCLIP+ | ViT-B-16+240 | 512×512 | 208.4 + 0.0 | 7434.9 |
| 1 | InCtrl | ViT-B-16+240 | 240×240 | 208.4 + 0.3 | 337.0 |
| 1 | AnomalyCLIP+ | ViT-L/14@336px | 518×518 | 427.9 + 5.6 | 158.6 |
| 1 | AdaptCLIP | ViT-B-16+240 | 512×512 | 208.4 + 1.4 | 54.0 |
| 1 | AdaptCLIP | ViT-L/14@336px | 518×518 | 427.9 + 1.8 | 168.2 |

The paper does not make sufficiently explicit whether the millisecond figure is per image or timed batch, nor reference preprocessing, caching, precision, warmup, synchronization, or timing repetitions. Do not convert these values into unsupported throughput.

Reader subtraction from Table 3 gives a zero-to-one-shot timing increment of **6.0 ms for ViT-L** (\(168.2-162.2\)) and **4.1 ms for ViT-B** (\(54.0-49.9\)). These differences retain the table’s unspecified timing basis; they are not measured per-image overheads or throughput estimates.

The claim of approximately 17× fewer parameters than AdaCLIP and 9× fewer than AnomalyCLIP concerns **learned zero-shot parameters**, not total model size. The frozen ViT-L model still has 427.9 million parameters. The timing does not show AdaptCLIP-L beating AnomalyCLIP-L: 162.2 versus 154.9 ms in zero-shot, and 168.2 versus 158.6 ms in one-shot. AdaptCLIP is much faster than the supplied dense-window WinCLIP implementation at large resolution.

The V100’s **memory capacity**, training wall time, peak memory, energy, storage footprint including backbone/data, monetary cost, and end-to-end production latency are **not stated**. (Supplementary §7; §4.2 efficiency discussion.) No local/GPU smoke or reproduction was run for this note.

## 8. Limitations and failure cases (stated / observed)

### Authors’ stated limitations and unresolved conditions

- Abnormal prompt images can confuse normal and anomalous instances and reduce performance. The proposed tolerance relies on most pixels remaining normal. (Conclusion limitation.)
- Main §4.2 attributes successful anomalous-reference medical results to **spatial alignment and mostly sparse anomaly pixels**. This is the authors’ explanation, not an independently isolated mechanism or a validated contamination tolerance bound.
- Diverse poses weaken normal-reference correspondence; the appendix identifies MPDD and the medical datasets as pose-agnostic. (Supplementary §6.)
- Noisy images, mentioned for KSDD, can reduce the value of references. Some few-shot results are worse than zero-shot. (Supplementary §6; Tables 21–22.)
- Joint visual/text adaptation may overfit limited anomaly training data lacking detailed text supervision. This is the authors’ interpretation, not independently demonstrated causation. (§4.4.)
- A performance gap remains relative to some full-shot methods. (§4.3; Table 4.)
- Medical benchmarks do not uniformly support both classification and segmentation evaluation. (§4.1; Table 7.)

There is **no controlled study** of contaminated reference pools, reference defect area, pose mismatch, or reference-selection quality. The anomalous Kvasir/Endo setting supplies evidence for that particular use case; it does not replace these controls. (§§4.2–4.4; supplementary §§6–9.)

No explicit, concrete future-work programme is given.

### Dataset/category failures preserved by the supplementary tables

All values here are **reported by AdaptCLIP**; arithmetic differences are identified separately:

| Table | Failure, weakness, or informative contrast |
|---|---|
| 13: MVTec | Screw I-AUROC falls from 85.9 zero-shot to 74.0±3.8 one-shot; four-shot 82.6±3.5 still trails zero-shot. Screw P-AUPR falls from 28.8 to 19.5±3.8 before recovering to 30.1±2.5. |
| 13: MVTec | Grid I-AUROC falls from 98.9 to 92.2±1.0 one-shot and 95.0±2.2 four-shot. Capsule one-shot I-AUROC 90.0±5.2 trails zero-shot 95.2. |
| 13: MVTec | Transistor localization remains weak: zero-shot P-AUROC/P-AUPR 69.3/15.6; four-shot 76.1±0.2/27.1±0.4. |
| 13: MVTec | Leather P-AUPR improves from 27.9 zero-shot to 60.2±0.6 one-shot: reader-calculated mean gain **32.3 percentage points**. Classification saturation does not imply localization saturation. |
| 13: MVTec | Carpet and leather already have zero-shot I-AUROC **100.0**, leaving no room for a positive gain in that metric on the printed scale. This constrains interpretations of small aggregate classification gains. |
| 14: VisA | Macaroni2 zero-shot P-AUROC is 98.2 while P-AUPR/F1max are only 2.2/6.4. Four-shot P-AUPR remains 16.3±0.4. |
| 14: VisA | PCB1 one-shot I-AUROC is 83.6±12.6, showing large printed variability. PCB2/PCB3 zero-shot I-AUROC are 64.6/65.3. |
| 15: MVTec3D RGB | Dowel one-shot I-AUROC 68.6±5.6 trails zero-shot 74.0; four-shot 73.9±3.6 does not clearly resolve it. Cable-gland P-AUPR drops from 30.1 to 22.0±4.3 one-shot. |
| 16: DTD | Mean P-AUROC drops from 97.7 to 97.4±0.0 one-shot while P-AUPR improves from 68.7 to 76.9±0.1. Metrics can move differently. |
| 17: MPDD | Four-shot bracket-brown P-AUROC is 94.4±0.2 but P-AUPR/F1max only 4.5±0.3/8.5±0.5. Bracket-white is 99.5±0.3 versus 9.2±4.3/19.1±7.1. |
| 17: MPDD | Bracket-black P-AUPR is 15.8 zero-shot, 8.6±2.2 one-shot, and 15.1±1.7 four-shot. Connector one-shot P-AUPR 19.8±9.5 and I-AUPR 67.2±13.0 are variable. |
| 18–19: Real-IAD | Regulator P-AUPR falls from 16.2 to 10.5±1.2 one-shot; fire-hood falls from 37.1 to 33.3±0.5; mounts falls from 39.0 to 37.0±0.4 and 36.6±0.8 four-shot. |
| 18–19: Real-IAD | Some categories improve strongly, such as phone-battery P-AUROC 76.1 zero-shot to 99.2±0.0 one-shot, but toy four-shot P-AUPR remains 16.7±1.7. |
| 20: BTAD | Class 02 I-AUROC 81.1 zero-shot and 83.8±0.3 four-shot is much weaker than classes 01/03. Mean I-AUROC 93.4 at one/two shots falls to 93.3 four-shot. |
| 21: KSDD | Zero-shot I-AUROC/P-AUPR 98.1/58.3 exceed four-shot 97.0±0.2/56.4±1.4. |
| 22: Medical | Br35H zero-shot I-AUROC 94.8 exceeds every few-shot mean. Covid improves, while Kvasir/Endo P-AUPR peaks at fewer than four references. |

These observations expose localization precision, reference sensitivity, pose variation, and class heterogeneity as unresolved, despite strong means.

### Every figure: plot, additional observation, and numeric interpretation

The following are **reader visual observations**, not measured error rates. All 21 supplied pages were viewed. Qualitative maps have image coordinates rather than metric axes; no calibrated colour bar, physical-unit scale, sample-selection rule, or reference-selection seed is supplied.

| Figure / PDF page | What is shown; axes/units | What it adds beyond the text; caveats |
|---|---|---|
| 1 / 1 | Capability comparison and industrial/medical aggregate bars; performance percentages | Separates zero/few-shot, original CLIP ability, and target fine-tuning. “Original ability” is an architectural judgement, not an evaluated preservation metric. The caption specifically claims best one-shot image AUROC and pixel AUPR across 12 benchmarks; Tables 1–2 contain exceptions detailed in §5. Numerical interpretation uses tables rather than tiny bar labels. |
| 2 / 3 | Architecture; frozen/trainable paths, cosine comparisons, alignment, summation, branch fusion | Shows input/output adapters, separate reference and language/visual comparison paths, and context added to an absolute residual. No performance axis. |
| 3 / 5 | Inference pseudocode; zero-shot or few-shot switch, with few-shot marked default | Reveals two-branch versus three-branch averaging. Alignment tensor syntax is not executable as printed; it does not specify complete current-code fusion/postprocessing or aggregation of several references. |
| 4 / 8 | **MVTec, VisA, Real-IAD, Kvasir, and Endo**; columns are query, GT mask, 0-shot, 1-shot, and 4-shot | The authors interpret references as improving segmentation and reducing false positives (§4.2 qualitative discussion). References sometimes suppress broad background responses, but several responses remain diffuse. No quantitative false-positive rate can be inferred. |
| 5 / 14 | Six radar plots; dataset spokes; radial AUROC/AUPR/F1max percentages; image/pixel rows and zero/one-shot series | Shows that method dominance depends on dataset and metric. The legend says **AlignCLIP**, while the caption says AdaptCLIP; the original reader also checked this on a high-resolution crop. Numerical results are taken from tables, not radar area or small labels. |
| 6 / 15 | MVTec qualitative examples; all 15 categories with an additional bottle example; query/GT/0-/1-/4-shot columns | Fine defects and normal structures can both produce broad responses. Selected improvements do not negate screw/grid regressions. |
| 7 / 16 | BTAD examples spanning **all three categories**; query/GT/0-/1-/4-shot columns | Reference maps can suppress texture background, but ring/chip regions can remain spatially broad. |
| 8 / 21 | MPDD query/GT/0-/1-/4-shot examples spanning **five distinct categories** | Pose and thin structures challenge correspondence. LaTeX source paths include metal-plate twice and omit bracket-white; the appendix’s all-category visual-coverage claim is not fully supported. Inventory item 234’s all-six claim is rejected. |
| 9 / 21 | KSDD normal-looking queries with empty or visually imperceptible GT overlays, plus thin-crack examples; query/GT/0-/1-/4-shot columns | Selected cracks are highlighted, often with wider response than the thin mask. The source assets are labelled `defect`, so an apparently empty overlay does **not** establish a genuinely normal image. Attractive examples do not override KSDD’s aggregate few-shot regression. |
| 10 / 25 | VisA examples spanning **all 12 categories**, including multiple objects and PCBs; query/GT/0-/1-/4-shot columns | Reference information can clean some PCB responses; small defects and unrelated object structure still compete. |
| 11 / 25 | MVTec3D **RGB** examples spanning all ten categories: bagel, cable-gland, carrot, cookie, dowel, foam, peach, tire, potato, and rope; query/GT/0-/1-/4-shot columns | Demonstrates RGB anomaly maps, not depth/3D reasoning; source paths explicitly identify RGB. Rope, foam, bagel, and tire structure can activate or obscure responses. |
| 12 / 26 | DTD examples spanning **all 12 texture categories**; query/GT/0-/1-/4-shot columns | References often sharpen texture localization, but faint/thin portions remain difficult. |
| 13 / 26 | Kvasir anomalous polyp queries, GT, and 0-/1-/4-shot maps | Maps can remain diffuse around polyps/reflections. References are anomalous under main §4.2’s protocol, and reference images are not shown. |
| 14 / 26 | Endo query/GT/0-/1-/4-shot examples | One query source is repeated across the four panels, leaving three distinct query sources; these are not four independent queries. The same anomalous-reference caveat applies. |
| 15 / 27 | Real-IAD examples across all 30 categories; query/GT/0-/1-/4-shot columns | Covers scratches, missing/changed components, and small defects, with persistent object-wide saliency in some cases. This is not a demonstration of multiview fusion. |

Supplementary §9 claims qualitative coverage of **all 91 categories across eight industrial and two medical segmentation datasets**. Figure 14 supplies Endo examples. Treat complete coverage as an author claim with a documented qualification: Figure 8 omits MPDD bracket-white and repeats metal-plate; Figure 14 also repeats a query. Category coverage and independent sample coverage are different claims.

There are no score-distribution plots, calibration curves, threshold-sensitivity studies, quantitative reference-contamination curves, or systematic qualitative sample-selection controls. No controlled reference-defect-area, pose-mismatch, or selection-quality study is supplied.

## 9. Reproducibility (code, weights, licence, missing details, known issues)

### Official assets and licences

The paper’s abstract **promises a future release of both code and model** at `gaobb/AdaptCLIP`. The URL alone does not prove that code or weights were released when this paper version appeared. The later repository/host observations below are inherited from the original reader’s external checks.

The original reader reported that the repository README identifies itself as the official implementation, confirming the code link’s authorship. That README identifies AAAI 2026, while the actual paper read remains the May 2025 arXiv v2. [Official README](https://github.com/gaobb/AdaptCLIP/blob/main/README.md).

The original reader reported GPL-2.0 licence text in the repository and GPL-2.0 in the Hugging Face model card. Dataset licences and the licences of all foundation weights were not independently verified, and a repository licence must not be assumed to relicense its datasets or backbone weights. Some metric-source headers separately state Apache-2.0. [Repository licence](https://github.com/gaobb/AdaptCLIP/blob/main/LICENSE), [weight model card](https://huggingface.co/csgaobb/AdaptCLIP).

The original reader listed two adapter checkpoint directories containing `epoch_15.pth`, each **7.52 MB**:

- [MVTec-trained checkpoint directory](https://huggingface.co/csgaobb/AdaptCLIP/tree/main/adaptclip_checkpoints/12_4_128_train_on_mvtec_3adapters_batch8).
- [VisA-trained checkpoint directory](https://huggingface.co/csgaobb/AdaptCLIP/tree/main/adaptclip_checkpoints/12_4_128_train_on_visa_3adapters_batch8).

The host was reported as gated and requesting contact information for access. No access form was submitted; no checkpoint or dataset was downloaded. Listed files establish an external listing, not successful loading, correct backbone compatibility, or reproduced performance. Their present availability was not rechecked during this fixup.

The inherited current-loader observation names OpenAI ViT-L/14@336 weights and OpenCLIP ViT-B-16+240 LAION weights. It also exposes another CLIPA option not validated by this paper’s tables. The two evaluated backbones therefore should not be treated as differing only in parameter count. [Model loader](https://github.com/gaobb/AdaptCLIP/blob/main/adaptcliplib/model_load.py).

**What the paper itself does not specify:**

| Required reproduction/legal detail | Paper status and location |
|---|---|
| Code licence and adapter-weight licence | **Not stated** in the abstract or supplementary §7. External licence declarations above are separate evidence. |
| Dataset licences and redistribution terms | **Not stated** in supplementary §6, Table 7, or the dataset citations. |
| CLIP-weight licences and exact pretraining-corpus provenance | **Not stated** in §3.1 or supplementary §7. A backbone identifier alone is not a complete provenance record. |
| Exposure of benchmark images or derivatives during foundation pretraining | **Not audited/stated** in §§3–4 or supplementary §§6–8. |
| Package and dependency versions, repository commit, checkpoint hashes, downloadable checkpoint file names | **Not stated** in the abstract or supplementary §7. PyTorch is named without a reproducible environment pin. |
| File names/identifiers distinguishing MVTec-trained from VisA-trained checkpoints | **Not stated** in the paper; training directions are described in §4.1 and supplementary §6. Later external directory names are separate evidence. |
| A supplied checkpoint excluding supervision from both MVTec and VisA test splits | **Not identified** by the paper. It does not establish that such a checkpoint exists (§4.1; supplementary §§6–7). |

### Complete Table 8: authors’ capability claims

**Reported by AdaptCLIP, Table 8.** Y/N transcribes check/cross marks. These are author classifications, not independent compatibility tests.

| Method | Z | Few-shot | Image cls | Pixel seg | Unified | Original ability | Pretraining | Post-fine-tuning | Sliding windows | Class names | Learned prompts | Image prompts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WinCLIP/WinCLIP+ | Y | Y | Y | Y | Y | Y | N | N | Y | Y | N | Y |
| AdaCLIP | Y | N | Y | Y | Y | N | Y | N | N | Y | Y | N |
| InCtrl | N | Y | Y | N | N | Y | Y | N | N | Y | N | Y |
| AnomalyCLIP | Y | N | Y | Y | Y | N | Y | N | N | N | Y | N |
| PromptAD | N | Y | Y | Y | N | Y | Y | Y | N | Y | Y | Y |
| AdaptCLIP | Y | Y | Y | Y | Y | Y | Y | N | N | N | Y | Y |

The pretraining column cannot mean absence of CLIP foundation pretraining for WinCLIP. Several column definitions are not operationalized through common measurements. InCTRL’s pixel-segmentation N also matters when interpreting the authors’ supplementary residual-map extension.

### Current implementation/protocol traps

The following are retained original-reader source observations, not fresh checks and not proof of the historical experiment settings:

- The test shell script’s two blocks both set training dataset MVTec and testing dataset VisA, despite the second block’s opposite-direction comment. The training script writes to a debug checkpoint root while the test script reads a different root. [Training script](https://github.com/gaobb/AdaptCLIP/blob/main/scripts/train_adaptclip.sh), [test script](https://github.com/gaobb/AdaptCLIP/blob/main/scripts/test_adaptclip.sh).
- `PromptDataset` uses the normal training split when available, otherwise the test split; selection uses replacement and does not filter the fallback by anomaly flag. The current evaluator does not visibly exclude selected test references from query evaluation. This creates a possible query/reference overlap, particularly for all-anomalous medical sets.
- For Real-IAD, the current sampler selects \(k\) references **per view**, so a multiview category can use more than \(k\) total images. The paper does not specify this accounting.
- Metadata needs image/mask paths, class, anomaly type, anomaly flag, and optionally view ID. Native preparation is not supplied for every evaluated dataset.
- Some paths call `.cuda()` despite a nominal CPU fallback; CPU operation was not tested.
- Current requirements pin Torch 2.7.1/Torchvision 0.22.1, Gradio 4.33.0, and Pillow 11.3.0. These are packaging observations, not the historical paper environment. No dependency installation was attempted.

Sources retained from the original reading: [dataset implementation](https://github.com/gaobb/AdaptCLIP/blob/main/dataset/dataset.py), [test implementation](https://github.com/gaobb/AdaptCLIP/blob/main/test.py), [requirements](https://github.com/gaobb/AdaptCLIP/blob/main/requirements.txt). See §3 for model and inference differences.

### Known issues

The original reader recorded reading all 20 issues, their comments, and the zero-PR snapshot in `adaptclip-2025.issues.md`. The snapshot was collected on 2026-10-07; these findings are retained without a fresh issue fetch. **User reports are not verified defects; author replies are author-reported clarifications.** Closed status alone does not demonstrate a working fix. “Owner” below means a poster marked OWNER in the saved issue evidence.

| Issue / date | Evidence and response | Consequence |
|---|---|---|
| [#1](https://github.com/gaobb/AdaptCLIP/issues/1), opened 2025-05-16 | Code-release request; Owner promised release on 05-17 and announced it on 12-15 | Release history, not a reproduction result. |
| [#2](https://github.com/gaobb/AdaptCLIP/issues/2), 2025-05-16 | Weight-hosting request; Owner replied 05-17 about Hugging Face | Original reader separately listed files; access/loading remain unverified. |
| [#3](https://github.com/gaobb/AdaptCLIP/issues/3), 2025-05-19 | Release request; Owner’s 12-15 release response | Same release history. |
| [#4](https://github.com/gaobb/AdaptCLIP/issues/4), 2025-07-29 | Owner replied 08-13 about waiting for acceptance, then 12-15 release | Explains delayed availability; no experiment. |
| [#5](https://github.com/gaobb/AdaptCLIP/issues/5), 2025-08-12 | Discussion/complaint about release | No technical reproduction evidence. |
| [#6](https://github.com/gaobb/AdaptCLIP/issues/6), 2025-12-12 | Owner announced release on 12-15 | No numerical verification. |
| [#7](https://github.com/gaobb/AdaptCLIP/issues/7), 2025-12-17 | Owner discussed medical-reference diversity and missing normal images; suggested abnormal references can be meaningful, and conventional normal-data training may suit full-shot use | Advice, not a measured full-shot AdaptCLIP extension. Closed 2026-01-14. |
| [#8](https://github.com/gaobb/AdaptCLIP/issues/8), 2025-12-17 | User reported missing functions; Owner said `load_checkpoint` was unused and `ModifiedResNet` existed in `clip.py` | Original reader confirmed class presence by source inspection; all loading paths were not executed. Closed 12-18. |
| [#9](https://github.com/gaobb/AdaptCLIP/issues/9), 2025-12-17 | Missing requirements, then incorrect versions reported; Owner described replacing automatically generated requirements on 12-18 | Original reader read requirements; installation not tested. Closed 12-19. |
| [#10](https://github.com/gaobb/AdaptCLIP/issues/10), 2025-12-23 | Benchmark-number confusion; Owner distinguished Real-IAD-Variety from Real-IAD | Later README comparisons are not this paper’s Real-IAD results. Closed 12-24. |
| [#11](https://github.com/gaobb/AdaptCLIP/issues/11), 2025-12-26 | User questioned test-split training; Owner confirmed normal/anomalous auxiliary test images are intended | Corroborates the paper’s central leakage-relevant protocol. Closed 12-27. |
| [#12](https://github.com/gaobb/AdaptCLIP/issues/12), 2026-01-14 | Owner suggested adapting AnomalyCLIP visualization on 01-15 | A later LOCO “not evaluated” statement was posted by NONE, not established as an author reply. Paper itself has no LOCO experiment. Closed 06-01. |
| [#13](https://github.com/gaobb/AdaptCLIP/issues/13), 2026-01-19 | User asked about thresholds/false positives across detectors; no Owner answer in snapshot | Unresolved deployment question, not a verified AdaptCLIP-specific failure. Open in snapshot. |
| [#14](https://github.com/gaobb/AdaptCLIP/issues/14), 2026-01-20 | User questioned unfiltered references; Owner on 01-21 said benchmark training images are assumed normal, Kvasir/Endo abnormal references are intentional, and a mixed pool should be filtered | Corroborates medical exception; custom mixed-reference filtering needs care. Closed 06-01. |
| [#15](https://github.com/gaobb/AdaptCLIP/issues/15), 2026-01-27 | Owner on 01-28 clarified independent branches can train simultaneously; alternation is conceptual | Avoid inventing a temporal alternating optimizer. Closed 01-29. |
| [#16](https://github.com/gaobb/AdaptCLIP/issues/16), 2026-01-30 | Owner on 02-01 said train once with one prompt and use one or more at inference; suggested training with other counts could bias behaviour | The bias suggestion is unquantified. Closed 06-01. |
| [#17](https://github.com/gaobb/AdaptCLIP/issues/17), 2026-02-03 | Owner confirmed training default one shot and zero/one-shot evaluation via independent branches | Training-reference count differs from evaluation regime. Closed 06-01. |
| [#18](https://github.com/gaobb/AdaptCLIP/issues/18), 2026-02-03 | User reported Pillow 11.3 versus Gradio 4.33 dependency constraints; Owner supplied no actionable resolution in the saved response | Original-reader requirements still contained both pins; resolver failure was not independently run. Closed 06-01. |
| [#19](https://github.com/gaobb/AdaptCLIP/issues/19), 2026-03-31 | Owner said ViT-B-16+240 was evaluated only on MVTec/VisA | Do not extrapolate small-backbone results to all 12 sets; requested smaller-model weights were not established. Closed 06-01. |
| [#20](https://github.com/gaobb/AdaptCLIP/issues/20), 2026-05-19 | Owner on 06-01 said native dataset preparation covers MVTec/VisA; other metadata should follow their structure | Custom dataset preparation is required. Open in snapshot. |

Separately, the original reader recorded that the README’s 2025-12-15 news reports `pq_context=False` had mistakenly been used for Real-IAD-Variety one/two-shot evaluation and that `True` is intended. This is an **author-reported later configuration error**, not evidence that the same error affected Tables 1–22 of the version read.

**Not verified:** checkpoint loading, dataset manifests, metric parity, historical dependency environment, GPU compatibility, output validity, numerical reproduction, or a paper-release commit pin. No installation, model experiment, repository edit, or git-state change was performed. External code, assets, issues, and licences were not fetched again during this fixup.

## 10. Leakage and overlap risks for us

| Source/target | Paper exposure | DefectLens implication |
|---|---|---|
| MVTec AD | Its **test split** trains the usual auxiliary checkpoint, including anomaly masks | That checkpoint cannot provide clean evidence on MVTec test images or reasoning datasets derived from them. |
| VisA | Its **test split** trains the checkpoint used for MVTec evaluation | That checkpoint cannot cleanly evaluate VisA test images or VisA-derived reasoning data. |
| MMAD/MMR-AD | Not evaluated in AdaptCLIP; our brief identifies reused MVTec/VisA source images | Audit each source group. Swapping checkpoints by dataset does not make a single checkpoint unseen on both. |
| VisA-D&R | Not named in the paper | A VisA-test-trained detector risks direct source-image overlap; require manifests. |
| MPDD/BTAD/DTD-Synthetic/KSDD/Real-IAD | Target benchmarks, not stated supervised auxiliary query datasets | No paper evidence of supervised training on these targets; derivatives and pretraining exposure remain unverified. |
| DAGM/KSDD2/MVTec AD 2/LOCO | Not named experiments or auxiliary datasets | Absence of mention is not proof of clean lineage. Do not conflate KSDD with KSDD2. |
| MVTec3D | RGB target benchmark | Source-group relation to other assets was not audited; no depth-specific leakage assessment supplied. |
| Kvasir/Endo | Anomalous target references; inherited current-code observations can sample test data | Possible reference/query reuse; no explicit exclusion or independent reference split is described. |
| CLIP pretraining | Foundation training exposure not audited | Neither paper nor inherited checkpoint listings establish benchmark non-exposure. |

Inherited current-code observations also draw auxiliary normal references from the dataset’s normal training split, adding an exposure source beyond the supervised query test split. Record both pools rather than assuming the paper’s nominal counts identify either consumed pool.

The paper **does not identify a supplied checkpoint excluding supervision from both MVTec and VisA test splits**. Its two training directions solve the stated cross-dataset evaluation protocol; they do not establish a single detector suitable for clean grounding across both source families. (§4.1; supplementary §§6–7; see §9.)

No source-group-disjoint development, calibration, and final partition is described. Hyperparameter selection location is missing, and ablations use public benchmark results; this creates an **unresolved selection risk**, not proof of deliberate test-set tuning.

For DefectLens, a detector trained on an image’s source dataset must not ground that image. Freeze configurations using disjoint development groups; keep calibration separate; exclude selected references and their derivatives from final queries. Those are project design requirements, not guarantees provided by AdaptCLIP.

## 11. Facts that matter for our plan (confirms / contradicts / new; each with location in the paper)

| Question/card item | Verdict | Evidence and implication |
|---|---|---|
| (a) Auxiliary training and exact protocol | **Confirms, with missing details** | MVTec test trains transfer to other sets; VisA test trains MVTec evaluation (§4.1). Supervised anomalies/masks; 1/2/4 per-category references; no target fine-tuning (§§3, 3.4). Historical reference pools, seeds/resampling repetitions, actual training consumption, duplicate/object screening, and uncertainty meaning are not stated. |
| (a) Resolution/metrics | **Confirms** | ViT-L at 518²; smaller backbone 512²; main I-AUROC/P-AUPR; supplementary six metrics (§7; Tables 3, 6, 9–12). No paper AUPRO; formal weighting and precise pixel aggregation remain unspecified. |
| (b) Architecture | **Confirms** | Three input/output adapters; frozen opposite-modality anchors; aligned context-plus-residual features; late fusion (Abstract; Figure 2; Equations 3–8). Intermediate-layer simplicity is a paper design claim with an inherited current-code qualification. |
| (b) What matters | **Confirms experimentally within tested settings** | Table 5 independent adaptation beats joint; adding context gives MVTec +25.5 I-AUROC/+43.2 P-AUPR percentage points by reader subtraction. Other component contributions are not isolated. |
| (c) Strong comparator on MVTec/VisA/other sets | **Confirms, qualified** | Tables 1–2 show strong few-shot means; zero-shot localization and several datasets lose. Full-shot OneNIP remains stronger on MVTec (Table 4). |
| (c) Like-for-like AnomalyCLIP/AdaCLIP/WinCLIP comparisons | **Partly contradicts an unrestricted fairness claim** | Authors claim the same training/testing protocol and few-shot prompts but modify/retrain several baselines; WinCLIP unofficial; InCTRL one-shot checkpoint and pixel extension differ; resolutions differ (§7.1; Table 3). |
| (c) MLLM comparator | **Not stated/not present** | No MLLM experimental row or reasoning benchmark. |
| (d) Language-model training and generation | **Not present** | No autoregressive language decoder, instruction SFT, RL/GRPO, reasoning traces, or generated explanations. Training is anomaly classification/segmentation supervision for CLIP adapters (Figure 2; §3.4; supplementary §7). |
| (d) Reasoning/grounding/explanation evaluation | **Not present** | No reasoning accuracy, MMAD QA, explanation faithfulness, region-language accuracy, or human/judge validation of explanations. No severity/action evaluation (§4.1; supplementary §8; Tables 1–22). |
| Calibration and decision guarantees | **Not present** | No calibrated accept/reject policy, conformal guarantee, controlled error-rate evaluation, or severity/action policy (§§3–4; supplementary §8). F1max is not an independently validated deployment policy. |
| (e) Source overlap | **Confirms a substantial risk** | Auxiliary training uses source test images (§4.1); other listed reasoning datasets are not audited. No supplied checkpoint unseen on both MVTec/VisA test supervision is identified. See §10. |
| (f) Code/weights | **Confirms a paper release promise and inherited external listings only** | Abstract promises code/model release; later official repository and adapter-file observations are external; gated loading untested (§9). |
| (f) Licences | **New inherited external finding; paper incomplete** | Repository/model card reported GPL-2.0; paper does not state code/weight licences, dataset redistribution terms, or foundation-weight licences (§9). |
| (f) Compute | **Partly confirms** | One V100; 15 epochs; Table 3 parameters/timing. V100 memory capacity, training wall time, peak memory, and cost not stated. |
| (g) Open problems | **Confirms unresolved reference and localization problems** | Conclusion; supplementary §6; Tables 13–22. No explicit future-work programme or controlled reference-contamination/quality study. |
| Abstract card: role “method”; family “zs-clip”; CLIP backbone | **Supported** | §§2–3; it is a detector, not a reasoner. |
| Abstract card: setting “zero-shot” only | **Incomplete** | Both zero-shot and few-shot reference inference are central. |
| Abstract card: datasets “none” | **Contradicted** | Twelve named benchmarks and two auxiliary-training protocols (§4.1; Table 7). |
| Abstract card: prompt/token/fine-tuning problem | **Supported as motivation** | Introduction; not a measured indictment of every baseline. |
| Abstract card: state of the art on twelve benchmarks | **Qualified support** | Leading selected aggregates and many cells, with explicit exceptions and unequal protocols. Figure 1’s all-benchmark best-one-shot wording is too broad (§5). |
| Abstract card: alternate adaptation and context/aligned residual comparison | **Supported** | §§3.2–3.3; “alternate” should not imply a temporal schedule absent from the paper and qualified by inherited code/author evidence. |
| W23: evidence for a 3D/RGB-D direction | **Not provided** | MVTec3D experiments are RGB. A depth encoder, depth/reference alignment, fusion, and actual 3D evaluation would be new work. |

## 12. Ideas and opportunities for DefectLens

All expected effects below are **design hypotheses**, not measured DefectLens gains.

| Idea | Mechanism | Evidence/location | Expected effect on us | Cost | Risk | Regime |
|---|---|---|---|---|---|---|
| Independent text/visual adaptation | Train each branch against fixed opposite-modality features | Table 5 rows 3–4; §3.2 | More stable auxiliary transfer than unconstrained joint adaptation | Two small adapters; auxiliary training | Backbone exposure; benefit may depend on source/task | Z/R |
| Context-preserving reference comparison | Add query features to aligned absolute residuals | Equation 6; Table 5 rows 5–6 | Reduce failures caused by losing object context | Reference encoding; matching; small decoder | Pose mismatch and abnormal references | R |
| Train with one reference; evaluate several | Learn a reusable comparison function | §3.3; inherited author issues #16–17 | Avoid separate models for each shot count | One auxiliary training configuration | Sampling and pooling must be specified; not guaranteed optimal | R |
| Benchmark a smaller backbone | Keep adapter design but use ViT-B | Tables 3 and 6 | Cheaper candidate baseline with competitive MVTec localization | New reproduction/benchmark runs | VisA losses; only two datasets tested for small backbone | Z/R |
| Evaluate precision-sensitive localization | Report AUPR beside AUROC and AUPRO | §4.1; Tables 14 and 17 | Expose broad-map errors hidden by high AUROC | Metric validation | AUPR/AP conventions and class imbalance | Z/R/A |
| Validate reference quality and pose | Test clean/abnormal/mismatched references on development groups | Conclusion; supplementary §6; Tables 17, 21–22 | Identify when reference evidence should receive less weight | Controlled reference experiments | Choosing fusion on final data would leak | R |
| Make fusion policy dataset-independent or development-selected | Compare fixed fusion with a policy trained on disjoint development data | Tables 21–22 show reference regressions; **new design proposal** | Avoid assuming every extra reference helps | Policy ablation and held-out confirmation | Additional tuning complexity | Z/R |
| Use comparative features as VLM evidence | Provide localized maps/regions to the reasoner | Equations 5–7; Figure 2; **speculation for language grounding** | Potentially supply explicit deviation evidence | Region extraction and separate grounding evaluation | Map correctness does not prove explanation fidelity | R + reasoning |
| Add independent calibration | Calibrate image scores on held-out normal groups | No calibration in paper; inherited issue #13; **speculation** | Produce operational accept/reject decisions | Calibration data and guarantee checks | F1max thresholds cannot substitute for calibration | C/R |
| Explore depth/context residuals | Extend correspondence to depth/RGB-D features with controlled fusion | Equation 6 is transferable intuition; **speculation**, no 3D result | Test whether geometry resolves RGB ambiguities | New encoder/data/3D metrics | Registration, sensor noise, and source overlap | 3D/RGB-D candidate |

The strongest supported transfer idea is context-plus-aligned-residual comparison. None of these proposals establishes novelty without comparison to neighbouring methods.

## 13. Connections (builds on / compares with / read next — with arXiv ids)

The original reader recorded checking the primary paper identities on 2026-10-08. These links and identifiers are retained; they were not externally checked again during this fixup.

| Paper | Relationship and reason to read next |
|---|---|
| [AnomalyCLIP — 2310.18961](https://arxiv.org/abs/2310.18961) | Main auxiliary-trained CLIP baseline; object-agnostic prompts and the inherited supervision/loss protocol. |
| [WinCLIP — 2303.14814](https://arxiv.org/abs/2303.14814) | Frozen language prior, patch association, normal-reference memory, and sliding-window efficiency comparison. |
| [InCTRL — 2403.06495](https://arxiv.org/abs/2403.06495) | Residual/context comparison; particularly important because AdaptCLIP extends its classification-oriented evaluation to pixel maps. |
| [AdaCLIP — 2407.15795](https://arxiv.org/abs/2407.15795) | Visual information in learned text prompts; original industrial-plus-medical auxiliary data versus retrained † protocol. |
| [PromptAD — 2404.05231](https://arxiv.org/abs/2404.05231) | Strong target-adapted few-shot comparator with different training and model-count requirements. |
| [OneNIP — 2505.09264](https://arxiv.org/abs/2505.09264) | Full-shot unified detector that remains stronger on some headline cells; prevents overstating few-shot superiority. |

The paper also situates itself among CLIP, PatchCore, PaDiM, RegAD, SimpleNet, UniAD, MuSc, and other unified or prompt-based methods. Only the numeric comparisons actually printed are included in §15. The later Real-IAD-Variety README results are outside this paper version.

## 14. Open questions and things to verify

1. Pin the code/checkpoint combination corresponding to the paper’s actual runs. Resolve attention replacement, pooling, decoder kernel, fusion, smoothing, and metric-grid differences before claiming a faithful port.
2. Obtain exact auxiliary query/reference manifests and lineage, including consumed image counts and subsampling. Establish the historical target reference pool and whether references, duplicates, derivatives, or shared physical objects are excluded from final queries, especially medical references.
3. Clarify reference sampling replacement, class/view accounting, seeds, reference-resampling repetitions, independently trained seed counts, and the meaning of every `±`.
4. Resolve Table 2 versus Table 22 Kvasir P-AUPR uncertainties: **49.2±4.7 versus 49.2±3.8**, **49.0±4.1 versus 49.0±3.4**, **47.5±2.7 versus 47.5±2.2**. Both versions are preserved below.
5. Explain the Table 5/6 one-shot means versus Tables 1–2 headline means.
6. Establish historical AUPR integration, pixel pooling/aggregation, F1max threshold procedure, resizing, and formal category/domain weighting; verify AUPRO separately if used by DefectLens.
7. Test dependency resolution and loading before relying on inherited packaging observations. A closed issue is insufficient.
8. Verify dataset/backbone licences, redistribution terms, exact foundation-pretraining provenance, and gated-weight access conditions from their primary sources.
9. Measure reference preprocessing, cached-query inference, end-to-end latency, peak memory, and training time on the intended device; identify V100 capacity for any claimed historical reproduction.
10. Evaluate reference contamination, defect area, pose mismatch, selection quality, small defects, broad normal-object responses, and class regressions on development groups.
11. Validate retained CLIP ability if making that claim; no paper experiment does so.
12. Treat 3D, calibration, and language grounding as new hypotheses requiring dedicated data and controls.
13. Explain the medical narrative’s 6.3 AUROC improvement claim, which conflicts with the 7.7-percentage-point subtraction from Table 1’s zero-shot medical averages.
14. Obtain checkpoint identifiers/hashes and determine whether any supplied detector excludes both MVTec and VisA test supervision; the paper does not identify one.
15. Recover prompt initialization/tokenization, special tokens, optimizer/weight decay/schedule/clipping, Focal/Dice details, multireference aggregation, multilayer fusion, and projection/normalization conventions before declaring a paper-faithful implementation.

### Written coverage pass

| Source section/item | Coverage |
|---|---|
| Abstract/Introduction | Covered: motivation, input/output adapter design, flexibility/SOTA claims, future code/model promise, scope qualifications (§§1–2, 5, 9, 11). |
| Related Work | Covered: target-trained versus universal regimes; target-batch independence and ACR/MuSc contrast; baseline connections/fairness (§§2, 4, 13). |
| §3 formulation and §§3.1–3.4 | Covered: supervision, inputs/shapes, Equations 1–8, all adapters, illustrative prompts, alignment rationale, losses, training/inference and reporting gaps (§§2–3). |
| §§4.1–4.4 | Covered: all benchmarks, protocol, anomalous medical references, headline/many-shot comparisons, ablations, efficiency, narrative/table conflict (§§4–8). |
| Conclusion | Covered: abnormal-reference limitation; no explicit future programme (§8; open-problem extract). |
| Supplementary §6 | Covered: modalities, nominal counts, pose/noise, missing normal medical examples (§§4, 8, 10). The anomalous-reference use is explicitly supported by main §4.2. |
| Supplementary §7 | Covered: implementation settings, both head widths, and each baseline exception (§§3–4, 9). No §7.2 exists in this version. |
| Supplementary §8 | Covered: six metrics and all detailed results; statistical/aggregation gaps (§§4–5, 8, 15). |
| Supplementary §9 | Covered: every qualitative figure; all-91 coverage claim with duplicate/missing-category qualifications (§8). |
| References | Read in full; decision-relevant connections and DTD/KSDD benchmark citations retained (§§4, 13). |
| Tables 1–2 | Complete numerical transcription in §15; main claims audited in §5. |
| Table 3 | Complete in §7; timing differences labelled reader calculations. |
| Table 4 | Complete in §§5 and 15. |
| Tables 5–6 | Complete in §§6 and 15; calculated margins labelled. |
| Table 7 | Complete in §4; nominal counts distinguished from consumed training images and reference pools. |
| Table 8 | Complete in §9; checkmarks qualified. |
| Tables 9–12 | Complete in §15; metric-specific exceptions in §5. |
| Tables 13–14 | Complete in §15; MVTec/VisA failures, leather gain, and classification saturation in §8. |
| Tables 15–17 | Complete in §15; RGB-only, DTD, and MPDD caveats in §§4 and 8. |
| Tables 18–19 | Complete in §15; every Real-IAD category and printed mean retained. |
| Tables 20–22 | Complete in §15; BTAD/KSDD/medical regressions and uncertainty conflicts retained. |
| Figures 1–15 | Every figure individually covered in §8; all supplied pages visually checked. |
| Official issues/PRs/comments | Original reader’s complete issue-snapshot findings retained; all issue numbers covered in §9; no fresh external fetch in fixup. |
| Abstract card and plan questions (a)–(g) | Explicit verdicts in §11, including absent language training/evaluation and decision guarantees. |
| Recommendation audit | Every §12 idea cites evidence or is labelled proposal/speculation. |

**Extraction verification:** The original reader recorded parsing LaTeX tables by row delimiters and `&` cells, resolving formatting and inherited labels, and checking one row from each table against the corresponding image. The supplied grade independently found the numerical extract complete and matching. This fixup read the tables and preserves all **3,592 printed numerical cells**, including duplicates across different tables and conflicting printed uncertainties. CSV decoding, per-table record counts, value syntax, and a decoded CSV round trip were checked during this fixup. These are extraction checks, not model experiments.

**Skipped/unverified:** no installation, paid work, GPU/model run, weight loading, dataset download, reproduction, general-CLIP preservation test, licence audit of external datasets/backbones, historical-run provenance verification, or fresh external code/issue/asset fetch. The corrected note is the deliverable; repository/session files and git state were not changed.

## 15. Extracts (machine-readable; v1.9)

### Results: complete normalized numerical appendix

Every value is **reported by AdaptCLIP**, from the numbered table, on the paper’s percentage scale. Scores are percentages; score differences elsewhere in this note are percentage points. No computed averages are inserted. `±` transcribes the paper’s printed uncertainty without assigning it a statistical interpretation.

The fixup changes no printed performance cell. The medical narrative’s unsupported 6.3 claim is discussed as a conflict in §5 and is not inserted as a table-derived result. The differing Kvasir uncertainties in Tables 2 and 22 remain intact.

To keep the full appendix compact, this CSV uses an explicit **carry-forward convention**: an empty field repeats the preceding nonempty field in that column, including across table boundaries. `value` is always populated. Decode before importing into a conventional results ledger. This preserves all eight schema fields and every numerical cell; blanks do not mean missing results.

`setting` is the printed shot count: `0` = zero-shot; `1/2/4/8` = that many references/shots; `full` = full-shot. Exact auxiliary training and comparator exceptions are in §4. `†` means author reimplementation. Tables 5–6 add configuration metadata in notes. Industrial/Medical AVG are printed aggregate columns, not additional datasets. Table 4’s PromptAD BTAD dash and Table 22’s unavailable image/pixel metric cells contain no numbers and are therefore not numerical records.

Decoder for the **first CSV block only**:

```python
import csv
import io

def decode_results(csv_text):
    previous = {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        for key in row:
            if key != "value" and row[key] == "":
                row[key] = previous[key]
        previous = row.copy()
        yield row
```

Expected record counts by table: `1:192; 2:192; 4:40; 5:32; 6:16; 9:192; 10:192; 11:192; 12:192; 13:384; 14:312; 15:264; 16:312; 17:168; 18:372; 19:372; 20:96; 21:24; 22:48`.

```csv
table,dataset,subset,method,setting,metric,value,notes
1,MVTec,mean,WinCLIP,0,I-AUROC,90.4,paper; see protocol in note §4
,VisA,,,,,75.5,
,BTAD,,,,,68.2,
,MVTec3D,,,,,69.4,
,DTD,,,,,95.1,
,KSDD,,,,,92.9,
,MPDD,,,,,61.5,
,Real-IAD,,,,,67.0,
,Industrial AVG,,,,,77.5,
,Br35H,,,,,80.5,
,Covid,,,,,66.4,
,Medical AVG,,,,,73.5,
,MVTec,,AdaCLIP†,,,90.7,
,VisA,,,,,81.7,
,BTAD,,,,,89.9,
,MVTec3D,,,,,76.2,
,DTD,,,,,92.7,
,KSDD,,,,,96.6,
,MPDD,,,,,64.0,
,Real-IAD,,,,,73.3,
,Industrial AVG,,,,,83.1,
,Br35H,,,,,96.7,
,Covid,,,,,69.4,
,Medical AVG,,,,,83.0,
,MVTec,,AnomalyCLIP,,,91.6,
,VisA,,,,,82.0,
,BTAD,,,,,88.3,
,MVTec3D,,,,,73.9,
,DTD,,,,,93.9,
,KSDD,,,,,97.8,
,MPDD,,,,,77.5,
,Real-IAD,,,,,69.5,
,Industrial AVG,,,,,84.3,
,Br35H,,,,,94.2,
,Covid,,,,,77.7,
,Medical AVG,,,,,86.0,
,MVTec,,AdaptCLIP-Zero,,,93.5,
,VisA,,,,,84.8,
,BTAD,,,,,91.0,
,MVTec3D,,,,,78.6,
,DTD,,,,,96.0,
,KSDD,,,,,98.1,
,MPDD,,,,,73.6,
,Real-IAD,,,,,74.2,
,Industrial AVG,,,,,86.2,
,Br35H,,,,,94.8,
,Covid,,,,,86.5,
,Medical AVG,,,,,90.7,
,MVTec,,WinCLIP+,1,,93.6±0.4,
,VisA,,,,,80.0±2.4,
,BTAD,,,,,84.4±1.5,
,MVTec3D,,,,,74.1±0.4,
,DTD,,,,,97.9±0.2,
,KSDD,,,,,93.8±0.4,
,MPDD,,,,,69.3±2.9,
,Real-IAD,,,,,74.7±0.2,
,Industrial AVG,,,,,83.4,
,Br35H,,,,,80.1±2.1,
,Covid,,,,,90.1±3.6,
,Medical AVG,,,,,85.1,
,MVTec,,InCtrl,,,91.3±0.4,
,VisA,,,,,83.2±2.4,
,BTAD,,,,,88.5±0.4,
,MVTec3D,,,,,75.3±1.3,
,DTD,,,,,97.9±0.3,
,KSDD,,,,,92.0±0.9,
,MPDD,,,,,73.0±2.7,
,Real-IAD,,,,,76.6±0.0,
,Industrial AVG,,,,,84.7,
,Br35H,,,,,83.9±6.4,
,Covid,,,,,89.2±5.3,
,Medical AVG,,,,,86.6,
,MVTec,,AnomalyCLIP+,,,95.2±0.2,
,VisA,,,,,86.1±0.7,
,BTAD,,,,,88.5±0.8,
,MVTec3D,,,,,76.7±2.1,
,DTD,,,,,98.0±0.2,
,KSDD,,,,,97.5±0.3,
,MPDD,,,,,83.4±2.6,
,Real-IAD,,,,,78.2±0.0,
,Industrial AVG,,,,,88.0,
,Br35H,,,,,90.8±5.1,
,Covid,,,,,87.3±2.6,
,Medical AVG,,,,,89.1,
,MVTec,,AdaptCLIP,,,94.5±0.5,
,VisA,,,,,90.5±1.2,
,BTAD,,,,,93.4±0.0,
,MVTec3D,,,,,81.7±1.5,
,DTD,,,,,98.0±0.0,
,KSDD,,,,,96.9±0.3,
,MPDD,,,,,83.8±2.2,
,Real-IAD,,,,,81.8±0.3,
,Industrial AVG,,,,,90.1,
,Br35H,,,,,93.7±2.4,
,Covid,,,,,91.8±2.5,
,Medical AVG,,,,,92.8,
,MVTec,,WinCLIP+,2,,94.5±1.0,
,VisA,,,,,82.7±1.0,
,BTAD,,,,,85.8±1.8,
,MVTec3D,,,,,74.3±0.3,
,DTD,,,,,98.1±0.2,
,KSDD,,,,,93.8±0.2,
,MPDD,,,,,69.3±2.3,
,Real-IAD,,,,,76.1±0.1,
,Industrial AVG,,,,,84.3,
,Br35H,,,,,81.6±0.6,
,Covid,,,,,91.8±2.5,
,Medical AVG,,,,,86.7,
,MVTec,,InCtrl,,,91.8±0.9,
,VisA,,,,,86.3±1.4,
,BTAD,,,,,86.2±2.0,
,MVTec3D,,,,,75.4±0.5,
,DTD,,,,,98.3±0.2,
,KSDD,,,,,91.6±0.9,
,MPDD,,,,,74.2±1.8,
,Real-IAD,,,,,78.5±0.0,
,Industrial AVG,,,,,85.3,
,Br35H,,,,,86.1±1.7,
,Covid,,,,,89.7±5.1,
,Medical AVG,,,,,87.9,
,MVTec,,AnomalyCLIP+,,,95.4±0.1,
,VisA,,,,,87.8±0.5,
,BTAD,,,,,89.2±1.1,
,MVTec3D,,,,,78.3±1.3,
,DTD,,,,,98.2±0.1,
,KSDD,,,,,97.9±0.2,
,MPDD,,,,,83.4±1.5,
,Real-IAD,,,,,78.3±0.0,
,Industrial AVG,,,,,88.6,
,Br35H,,,,,91.5±4.0,
,Covid,,,,,89.3±2.7,
,Medical AVG,,,,,90.4,
,MVTec,,AdaptCLIP,,,95.7±0.6,
,VisA,,,,,92.2±0.8,
,BTAD,,,,,93.4±0.2,
,MVTec3D,,,,,82.9±1.1,
,DTD,,,,,98.3±0.0,
,KSDD,,,,,97.2±0.0,
,MPDD,,,,,84.4±0.7,
,Real-IAD,,,,,82.9±0.2,
,Industrial AVG,,,,,90.8,
,Br35H,,,,,94.0±1.7,
,Covid,,,,,94.9±0.9,
,Medical AVG,,,,,94.5,
,MVTec,,WinCLIP+,4,,95.3±0.1,
,VisA,,,,,84.3±0.6,
,BTAD,,,,,87.8±0.8,
,MVTec3D,,,,,75.7±0.3,
,DTD,,,,,98.2±0.0,
,KSDD,,,,,94.0±0.2,
,MPDD,,,,,71.2±1.6,
,Real-IAD,,,,,77.0±0.0,
,Industrial AVG,,,,,85.4,
,Br35H,,,,,82.3±0.4,
,Covid,,,,,92.9±2.1,
,Medical AVG,,,,,87.6,
,MVTec,,InCtrl,,,93.1±0.7,
,VisA,,,,,87.8±0.2,
,BTAD,,,,,67.5±2.4,
,MVTec3D,,,,,78.1±1.1,
,DTD,,,,,97.7±0.1,
,KSDD,,,,,91.6±0.9,
,MPDD,,,,,78.6±2.3,
,Real-IAD,,,,,81.8±0.0,
,Industrial AVG,,,,,84.5,
,Br35H,,,,,89.1±1.2,
,Covid,,,,,91.4±4.1,
,Medical AVG,,,,,90.3,
,MVTec,,AnomalyCLIP+,,,96.1±0.1,
,VisA,,,,,88.8±0.5,
,BTAD,,,,,90.5±1.2,
,MVTec3D,,,,,79.2±1.3,
,DTD,,,,,98.4±0.1,
,KSDD,,,,,97.8±0.1,
,MPDD,,,,,86.3±1.8,
,Real-IAD,,,,,78.4±0.0,
,Industrial AVG,,,,,89.4,
,Br35H,,,,,91.1±4.4,
,Covid,,,,,91.4±3.0,
,Medical AVG,,,,,91.3,
,MVTec,,AdaptCLIP,,,96.6±0.3,
,VisA,,,,,93.1±0.2,
,BTAD,,,,,93.3±0.3,
,MVTec3D,,,,,84.2±0.6,
,DTD,,,,,98.5±0.1,
,KSDD,,,,,97.0±0.2,
,MPDD,,,,,86.8±1.1,
,Real-IAD,,,,,83.9±0.2,
,Industrial AVG,,,,,91.7,
,Br35H,,,,,93.7±2.0,
,Covid,,,,,95.8±0.9,
,Medical AVG,,,,,94.8,
2,MVTec,,WinCLIP,0,P-AUPR,18.2,
,VisA,,,,,5.4,
,BTAD,,,,,12.9,
,MVTec3D,,,,,5.3,
,DTD,,,,,9.8,
,KSDD,,,,,7.1,
,MPDD,,,,,14.1,
,Real-IAD,,,,,3.3,
,Industrial AVG,,,,,9.5,
,Kvasir,,,,,27.8,
,Endo,,,,,23.8,
,Medical AVG,,,,,25.8,
,MVTec,,AdaCLIP†,,,39.1,
,VisA,,,,,31.0,
,BTAD,,,,,42.9,
,MVTec3D,,,,,37.5,
,DTD,,,,,75.2,
,KSDD,,,,,48.2,
,MPDD,,,,,25.9,
,Real-IAD,,,,,30.5,
,Industrial AVG,,,,,41.3,
,Kvasir,,,,,36.6,
,Endo,,,,,43.7,
,Medical AVG,,,,,40.1,
,MVTec,,AnomalyCLIP,,,34.5,
,VisA,,,,,21.3,
,BTAD,,,,,45.5,
,MVTec3D,,,,,30.5,
,DTD,,,,,62.6,
,KSDD,,,,,51.9,
,MPDD,,,,,28.9,
,Real-IAD,,,,,26.7,
,Industrial AVG,,,,,37.7,
,Kvasir,,,,,39.6,
,Endo,,,,,46.6,
,Medical AVG,,,,,43.1,
,MVTec,,AdaptCLIP-Zero,,,38.3,
,VisA,,,,,26.1,
,BTAD,,,,,41.8,
,MVTec3D,,,,,31.4,
,DTD,,,,,68.7,
,KSDD,,,,,58.3,
,MPDD,,,,,25.3,
,Real-IAD,,,,,28.2,
,Industrial AVG,,,,,39.7,
,Kvasir,,,,,45.3,
,Endo,,,,,52.0,
,Medical AVG,,,,,48.7,
,MVTec,,WinCLIP+,1,,38.3±0.8,
,VisA,,,,,15.8±0.2,
,BTAD,,,,,41.3±2.6,
,MVTec3D,,,,,18.4±1.1,
,DTD,,,,,47.8±0.9,
,KSDD,,,,,19.2±0.3,
,MPDD,,,,,29.8±2.0,
,Real-IAD,,,,,13.9±0.2,
,Industrial AVG,,,,,28.1,
,Kvasir,,,,,27.6±2.9,
,Endo,,,,,23.6±0.1,
,Medical AVG,,,,,25.6,
,MVTec,,InCtrl,,,47.8±1.1,
,VisA,,,,,17.7±0.6,
,BTAD,,,,,44.1±1.4,
,MVTec3D,,,,,18.7±0.5,
,DTD,,,,,64.3±0.5,
,KSDD,,,,,26.7±0.7,
,MPDD,,,,,27.9±2.2,
,Real-IAD,,,,,19.1±0.0,
,Industrial AVG,,,,,33.3,
,Kvasir,,,,,22.1±1.7,
,Endo,,,,,20.3±3.7,
,Medical AVG,,,,,21.2,
,MVTec,,AnomalyCLIP+,,,40.8±0.1,
,VisA,,,,,24.8±0.9,
,BTAD,,,,,41.3±1.1,
,MVTec3D,,,,,30.6±1.1,
,DTD,,,,,67.4±0.4,
,KSDD,,,,,47.5±0.5,
,MPDD,,,,,34.2±0.8,
,Real-IAD,,,,,27.9±0.0,
,Industrial AVG,,,,,39.3,
,Kvasir,,,,,46.9±3.9,
,Endo,,,,,47.8±4.9,
,Medical AVG,,,,,47.4,
,MVTec,,AdaptCLIP,,,53.7±0.9,
,VisA,,,,,38.9±0.3,
,BTAD,,,,,60.6±1.0,
,MVTec3D,,,,,40.7±0.6,
,DTD,,,,,76.9±0.1,
,KSDD,,,,,57.8±1.2,
,MPDD,,,,,33.5±2.5,
,Real-IAD,,,,,36.6±0.1,
,Industrial AVG,,,,,49.8,
,Kvasir,,,,,49.2±4.7,
,Endo,,,,,52.4±4.7,
,Medical AVG,,,,,50.8,
,MVTec,,WinCLIP+,2,,39.5±0.6,
,VisA,,,,,17.2±0.8,
,BTAD,,,,,42.8±1.3,
,MVTec3D,,,,,19.1±0.8,
,DTD,,,,,48.2±0.9,
,KSDD,,,,,19.0±0.5,
,MPDD,,,,,30.7±1.1,
,Real-IAD,,,,,14.8±0.1,
,Industrial AVG,,,,,28.9,
,Kvasir,,,,,29.1±0.2,
,Endo,,,,,27.6±2.3,
,Medical AVG,,,,,28.4,
,MVTec,,InCtrl,,,49.2±0.7,
,VisA,,,,,18.5±0.2,
,BTAD,,,,,44.2±0.8,
,MVTec3D,,,,,20.3±0.6,
,DTD,,,,,64.4±0.4,
,KSDD,,,,,26.4±2.5,
,MPDD,,,,,29.2±1.3,
,Real-IAD,,,,,20.1±0.0,
,Industrial AVG,,,,,34.0,
,Kvasir,,,,,24.9±1.9,
,Endo,,,,,24.5±7.5,
,Medical AVG,,,,,24.7,
,MVTec,,AnomalyCLIP+,,,41.5±0.1,
,VisA,,,,,26.2±0.7,
,BTAD,,,,,41.9±0.6,
,MVTec3D,,,,,32.4±1.5,
,DTD,,,,,68.1±0.2,
,KSDD,,,,,47.6±0.4,
,MPDD,,,,,35.3±1.1,
,Real-IAD,,,,,28.1±0.0,
,Industrial AVG,,,,,40.1,
,Kvasir,,,,,47.3±2.9,
,Endo,,,,,49.6±4.8,
,Medical AVG,,,,,48.5,
,MVTec,,AdaptCLIP,,,55.1±0.5,
,VisA,,,,,40.7±0.6,
,BTAD,,,,,61.0±0.6,
,MVTec3D,,,,,42.3±1.1,
,DTD,,,,,77.4±0.2,
,KSDD,,,,,57.5±1.1,
,MPDD,,,,,35.0±0.7,
,Real-IAD,,,,,37.8±0.1,
,Industrial AVG,,,,,50.9,
,Kvasir,,,,,49.0±4.1,
,Endo,,,,,53.1±4.2,
,Medical AVG,,,,,51.1,
,MVTec,,WinCLIP+,4,,41.2±0.9,
,VisA,,,,,18.1±1.3,
,BTAD,,,,,44.0±0.4,
,MVTec3D,,,,,19.9±0.6,
,DTD,,,,,49.3±0.1,
,KSDD,,,,,19.1±0.7,
,MPDD,,,,,32.0±0.2,
,Real-IAD,,,,,15.4±0.2,
,Industrial AVG,,,,,29.9,
,Kvasir,,,,,29.6±0.8,
,Endo,,,,,27.7±0.5,
,Medical AVG,,,,,28.7,
,MVTec,,InCtrl,,,50.9±0.3,
,VisA,,,,,19.2±0.6,
,BTAD,,,,,44.0±0.2,
,MVTec3D,,,,,22.2±1.2,
,DTD,,,,,64.9±0.3,
,KSDD,,,,,26.0±1.4,
,MPDD,,,,,31.4±0.8,
,Real-IAD,,,,,21.0±0.0,
,Industrial AVG,,,,,35.0,
,Kvasir,,,,,24.7±1.6,
,Endo,,,,,22.3±1.0,
,Medical AVG,,,,,23.5,
,MVTec,,AnomalyCLIP+,,,42.4±0.0,
,VisA,,,,,27.5±1.1,
,BTAD,,,,,45.8±3.0,
,MVTec3D,,,,,33.4±1.3,
,DTD,,,,,68.5±0.2,
,KSDD,,,,,46.4±0.7,
,MPDD,,,,,36.8±1.0,
,Real-IAD,,,,,28.2±0.0,
,Industrial AVG,,,,,41.1,
,Kvasir,,,,,45.9±1.5,
,Endo,,,,,49.2±3.4,
,Medical AVG,,,,,47.6,
,MVTec,,AdaptCLIP,,,57.2±0.8,
,VisA,,,,,41.8±0.6,
,BTAD,,,,,62.3±0.3,
,MVTec3D,,,,,44.5±0.3,
,DTD,,,,,78.2±0.2,
,KSDD,,,,,56.4±1.4,
,MPDD,,,,,37.4±1.1,
,Real-IAD,,,,,39.1±0.3,
,Industrial AVG,,,,,52.1,
,Kvasir,,,,,47.5±2.7,
,Endo,,,,,52.2±3.1,
,Medical AVG,,,,,49.9,
4,MVTec,,,1,I-AUROC,94.5,
,,,,,P-AUPR,53.7,
,VisA,,,,I-AUROC,90.5,
,,,,,P-AUPR,38.9,
,BTAD,,,,I-AUROC,93.4,
,,,,,P-AUPR,60.6,
,MVTec,,,4,I-AUROC,96.6,
,,,,,P-AUPR,57.2,
,VisA,,,,I-AUROC,93.1,
,,,,,P-AUPR,41.8,
,BTAD,,,,I-AUROC,93.3,
,,,,,P-AUPR,62.3,
,MVTec,,RegAD,8,I-AUROC,91.2,
,,,,,P-AUPR,51.1,
,VisA,,,,I-AUROC,79.7,
,,,,,P-AUPR,28.6,
,BTAD,,,,I-AUROC,90.7,
,,,,,P-AUPR,40.5,
,MVTec,,PromptAD,4,I-AUROC,96.6,
,,,,,P-AUPR,52.9,
,VisA,,,,I-AUROC,89.1,
,,,,,P-AUPR,31.5,
,MVTec,,SimpleNet,full,I-AUROC,78.2,
,,,,,P-AUPR,24.8,
,VisA,,,,I-AUROC,89.2,
,,,,,P-AUPR,33.1,
,BTAD,,,,I-AUROC,90.3,
,,,,,P-AUPR,36.2,
,MVTec,,UniAD,,I-AUROC,96.5,
,,,,,P-AUPR,44.7,
,VisA,,,,I-AUROC,90.8,
,,,,,P-AUPR,33.6,
,BTAD,,,,I-AUROC,92.2,
,,,,,P-AUPR,50.9,
,MVTec,,OneNIP,,I-AUROC,97.9,
,,,,,P-AUPR,63.7,
,VisA,,,,I-AUROC,92.5,
,,,,,P-AUPR,43.3,
,BTAD,,,,I-AUROC,92.6,
,,,,,P-AUPR,56.8,
5,MVTec,,CLIP,0,I-AUROC,91.1,ablation row 0; TA no; VA no; PQA no
,,,,,P-AUPR,33.0,
,VisA,,,,I-AUROC,82.1,
,,,,,P-AUPR,18.0,
,MVTec,,TA only,,I-AUROC,92.2,ablation row 1; TA yes; VA no; PQA no
,,,,,P-AUPR,31.4,
,VisA,,,,I-AUROC,82.9,
,,,,,P-AUPR,19.7,
,MVTec,,VA only,,I-AUROC,90.5,ablation row 2; TA no; VA yes; PQA no
,,,,,P-AUPR,39.4,
,VisA,,,,I-AUROC,81.0,
,,,,,P-AUPR,22.1,
,MVTec,,TA+VA joint,,I-AUROC,89.3,ablation row 3; TA yes; VA yes; PQA no
,,,,,P-AUPR,36.2,
,VisA,,,,I-AUROC,81.6,
,,,,,P-AUPR,21.5,
,MVTec,,TA+VA alternating,,I-AUROC,93.5,ablation row 4; TA yes; VA yes; PQA no
,,,,,P-AUPR,38.3,
,VisA,,,,I-AUROC,84.8,
,,,,,P-AUPR,26.1,
,MVTec,,PQA without context,1,I-AUROC,62.6,ablation row 5; TA no; VA no; PQA yes
,,,,,P-AUPR,7.0,
,VisA,,,,I-AUROC,85.3,
,,,,,P-AUPR,28.7,
,MVTec,,PQA with context,,I-AUROC,88.1,ablation row 6; TA no; VA no; PQA yes
,,,,,P-AUPR,50.2,
,VisA,,,,I-AUROC,88.9,
,,,,,P-AUPR,38.1,
,MVTec,,AdaptCLIP,,I-AUROC,94.2,ablation row 7; TA yes; VA yes; PQA yes
,,,,,P-AUPR,52.5,
,VisA,,,,I-AUROC,92.0,
,,,,,P-AUPR,38.8,
6,MVTec,,AdaptCLIP ViT-B-16+240,0,I-AUROC,83.9,backbone ablation; 512×512
,,,,,P-AUPR,38.3,
,VisA,,,,I-AUROC,75.4,
,,,,,P-AUPR,19.5,
,MVTec,,AdaptCLIP ViT-L/14@336px,,I-AUROC,93.5,backbone ablation; 518×518
,,,,,P-AUPR,38.3,
,VisA,,,,I-AUROC,84.8,
,,,,,P-AUPR,26.1,
,MVTec,,AdaptCLIP ViT-B-16+240,1,I-AUROC,92.4,backbone ablation; 512×512
,,,,,P-AUPR,52.3,
,VisA,,,,I-AUROC,85.2,
,,,,,P-AUPR,30.3,
,MVTec,,AdaptCLIP ViT-L/14@336px,,I-AUROC,94.2,backbone ablation; 518×518
,,,,,P-AUPR,52.5,
,VisA,,,,I-AUROC,92.0,
,,,,,P-AUPR,38.8,
9,MVTec,,WinCLIP,0,I-AUPR,95.6,paper; see protocol in note §4
,VisA,,,,,78.7,
,BTAD,,,,,70.9,
,MVTec3D,,,,,89.6,
,DTD,,,,,97.7,
,KSDD,,,,,84.9,
,MPDD,,,,,69.2,
,Real-IAD,,,,,62.9,
,Industrial AVG,,,,,81.2,
,Br35H,,,,,82.2,
,Covid,,,,,42.9,
,Medical AVG,,,,,62.6,
,MVTec,,AdaCLIP†,,,95.6,
,VisA,,,,,84.3,
,BTAD,,,,,95.5,
,MVTec3D,,,,,92.7,
,DTD,,,,,96.4,
,KSDD,,,,,89.3,
,MPDD,,,,,70.8,
,Real-IAD,,,,,70.2,
,Industrial AVG,,,,,86.9,
,Br35H,,,,,96.7,
,Covid,,,,,43.6,
,Medical AVG,,,,,70.2,
,MVTec,,AnomalyCLIP,,,96.4,
,VisA,,,,,85.3,
,BTAD,,,,,88.2,
,MVTec3D,,,,,91.8,
,DTD,,,,,97.2,
,KSDD,,,,,94.2,
,MPDD,,,,,82.5,
,Real-IAD,,,,,64.3,
,Industrial AVG,,,,,87.5,
,Br35H,,,,,94.2,
,Covid,,,,,55.5,
,Medical AVG,,,,,74.9,
,MVTec,,AdaptCLIP,,,96.7,
,VisA,,,,,87.6,
,BTAD,,,,,92.2,
,MVTec3D,,,,,93.4,
,DTD,,,,,98.4,
,KSDD,,,,,95.7,
,MPDD,,,,,74.5,
,Real-IAD,,,,,70.8,
,Industrial AVG,,,,,88.8,
,Br35H,,,,,95.1,
,Covid,,,,,54.4,
,Medical AVG,,,,,74.8,
,MVTec,,WinCLIP+,1,,96.8±0.2,
,VisA,,,,,81.7±1.5,
,BTAD,,,,,80.5±3.3,
,MVTec3D,,,,,91.5±0.2,
,DTD,,,,,99.0±0.1,
,KSDD,,,,,84.6±0.9,
,MPDD,,,,,73.5±2.2,
,Real-IAD,,,,,71.2±0.3,
,Industrial AVG,,,,,84.9,
,Br35H,,,,,79.4±1.9,
,Covid,,,,,76.9±6.4,
,Medical AVG,,,,,78.2,
,MVTec,,InCtrl,,,95.2±0.3,
,VisA,,,,,84.1±1.5,
,BTAD,,,,,83.4±9.3,
,MVTec3D,,,,,91.9±0.7,
,DTD,,,,,98.9±0.2,
,KSDD,,,,,81.5±2.2,
,MPDD,,,,,75.7±0.8,
,Real-IAD,,,,,69.9±0.0,
,Industrial AVG,,,,,85.1,
,Br35H,,,,,82.6±8.7,
,Covid,,,,,65.1±5.6,
,Medical AVG,,,,,73.9,
,MVTec,,AnomalyCLIP+,,,97.2±0.1,
,VisA,,,,,87.7±1.1,
,BTAD,,,,,74.2±1.5,
,MVTec3D,,,,,92.4±0.9,
,DTD,,,,,99.2±0.2,
,KSDD,,,,,95.2±0.1,
,MPDD,,,,,85.6±2.8,
,Real-IAD,,,,,76.7±0.0,
,Industrial AVG,,,,,88.5,
,Br35H,,,,,86.2±7.8,
,Covid,,,,,64.0±4.9,
,Medical AVG,,,,,75.1,
,MVTec,,AdaptCLIP,,,97.5±0.1,
,VisA,,,,,92.3±0.9,
,BTAD,,,,,95.8±0.9,
,MVTec3D,,,,,94.5±0.5,
,DTD,,,,,99.1±0.0,
,KSDD,,,,,91.8±0.2,
,MPDD,,,,,83.1±3.7,
,Real-IAD,,,,,80.4±0.2,
,Industrial AVG,,,,,91.8,
,Br35H,,,,,92.1±3.1,
,Covid,,,,,78.8±4.6,
,Medical AVG,,,,,85.5,
,MVTec,,WinCLIP+,2,,97.3±0.5,
,VisA,,,,,84.0±0.7,
,BTAD,,,,,82.5±3.2,
,MVTec3D,,,,,91.6±0.1,
,DTD,,,,,99.1±0.1,
,KSDD,,,,,84.5±0.6,
,MPDD,,,,,73.6±2.0,
,Real-IAD,,,,,72.7±0.1,
,Industrial AVG,,,,,85.7,
,Br35H,,,,,80.5±0.4,
,Covid,,,,,80.3±3.1,
,Medical AVG,,,,,80.4,
,MVTec,,InCtrl,,,95.5±0.7,
,VisA,,,,,86.8±1.7,
,BTAD,,,,,81.6±8.0,
,MVTec3D,,,,,91.8±0.2,
,DTD,,,,,99.1±0.3,
,KSDD,,,,,81.0±2.5,
,MPDD,,,,,75.9±0.7,
,Real-IAD,,,,,71.7±0.0,
,Industrial AVG,,,,,85.4,
,Br35H,,,,,84.8±2.9,
,Covid,,,,,66.2±4.4,
,Medical AVG,,,,,75.5,
,MVTec,,AnomalyCLIP+,,,97.3±0.1,
,VisA,,,,,89.1±0.7,
,BTAD,,,,,75.4±1.5,
,MVTec3D,,,,,92.9±0.4,
,DTD,,,,,99.3±0.1,
,KSDD,,,,,95.6±0.2,
,MPDD,,,,,85.4±2.4,
,Real-IAD,,,,,76.9±0.0,
,Industrial AVG,,,,,89.0,
,Br35H,,,,,86.8±6.2,
,Covid,,,,,66.7±4.5,
,Medical AVG,,,,,76.8,
,MVTec,,AdaptCLIP,,,97.9±0.2,
,VisA,,,,,93.6±0.6,
,BTAD,,,,,95.9±0.1,
,MVTec3D,,,,,94.8±0.4,
,DTD,,,,,99.2±0.0,
,KSDD,,,,,92.4±0.4,
,MPDD,,,,,84.7±2.1,
,Real-IAD,,,,,81.5±0.1,
,Industrial AVG,,,,,92.5,
,Br35H,,,,,92.2±2.5,
,Covid,,,,,83.6±1.9,
,Medical AVG,,,,,87.9,
,MVTec,,WinCLIP+,4,,97.7±0.0,
,VisA,,,,,85.5±0.9,
,BTAD,,,,,88.1±1.4,
,MVTec3D,,,,,92.2±0.1,
,DTD,,,,,99.2±0.1,
,KSDD,,,,,84.9±0.5,
,MPDD,,,,,75.3±0.1,
,Real-IAD,,,,,73.6±0.1,
,Industrial AVG,,,,,87.1,
,Br35H,,,,,81.0±0.2,
,Covid,,,,,81.1±3.2,
,Medical AVG,,,,,81.1,
,MVTec,,InCtrl,,,96.3±0.5,
,VisA,,,,,88.0±0.3,
,BTAD,,,,,80.9±1.7,
,MVTec3D,,,,,92.8±0.6,
,DTD,,,,,98.3±0.4,
,KSDD,,,,,84.6±1.7,
,MPDD,,,,,79.5±2.7,
,Real-IAD,,,,,75.6±0.0,
,Industrial AVG,,,,,87.0,
,Br35H,,,,,88.6±1.0,
,Covid,,,,,66.9±3.4,
,Medical AVG,,,,,77.8,
,MVTec,,AnomalyCLIP+,,,97.8±0.0,
,VisA,,,,,90.1±0.7,
,BTAD,,,,,77.5±3.1,
,MVTec3D,,,,,93.3±0.4,
,DTD,,,,,99.4±0.1,
,KSDD,,,,,95.0±0.2,
,MPDD,,,,,88.0±2.2,
,Real-IAD,,,,,77.1±0.0,
,Industrial AVG,,,,,89.8,
,Br35H,,,,,86.3±6.5,
,Covid,,,,,70.7±4.7,
,Medical AVG,,,,,78.5,
,MVTec,,AdaptCLIP,,,98.4±0.2,
,VisA,,,,,94.3±0.2,
,BTAD,,,,,96.4±0.1,
,MVTec3D,,,,,95.3±0.2,
,DTD,,,,,99.3±0.0,
,KSDD,,,,,91.7±0.9,
,MPDD,,,,,87.7±2.4,
,Real-IAD,,,,,82.6±0.0,
,Industrial AVG,,,,,93.2,
,Br35H,,,,,91.8±2.9,
,Covid,,,,,85.8±1.2,
,Medical AVG,,,,,88.8,
10,MVTec,,WinCLIP,0,I-F1max,92.7,
,VisA,,,,,78.2,
,BTAD,,,,,67.8,
,MVTec3D,,,,,89.7,
,DTD,,,,,94.1,
,KSDD,,,,,80.8,
,MPDD,,,,,77.5,
,Real-IAD,,,,,65.3,
,Industrial AVG,,,,,80.8,
,Br35H,,,,,74.1,
,Covid,,,,,42.7,
,Medical AVG,,,,,58.4,
,MVTec,,AdaCLIP†,,,92.4,
,VisA,,,,,80.0,
,BTAD,,,,,90.2,
,MVTec3D,,,,,89.6,
,DTD,,,,,92.6,
,KSDD,,,,,85.4,
,MPDD,,,,,76.7,
,Real-IAD,,,,,67.8,
,Industrial AVG,,,,,84.3,
,Br35H,,,,,92.3,
,Covid,,,,,42.9,
,Medical AVG,,,,,67.6,
,MVTec,,AnomalyCLIP,,,92.7,
,VisA,,,,,80.4,
,BTAD,,,,,83.8,
,MVTec3D,,,,,88.8,
,DTD,,,,,93.6,
,KSDD,,,,,89.7,
,MPDD,,,,,80.4,
,Real-IAD,,,,,65.9,
,Industrial AVG,,,,,84.4,
,Br35H,,,,,86.8,
,Covid,,,,,54.2,
,Medical AVG,,,,,70.5,
,MVTec,,AdaptCLIP,,,93.7,
,VisA,,,,,83.0,
,BTAD,,,,,89.5,
,MVTec3D,,,,,89.3,
,DTD,,,,,95.1,
,KSDD,,,,,92.3,
,MPDD,,,,,79.7,
,Real-IAD,,,,,68.9,
,Industrial AVG,,,,,86.4,
,Br35H,,,,,87.7,
,Covid,,,,,55.4,
,Medical AVG,,,,,71.6,
,MVTec,,WinCLIP+,1,,94.0±0.4,
,VisA,,,,,81.3±0.8,
,BTAD,,,,,77.1±3.5,
,MVTec3D,,,,,90.3±0.2,
,DTD,,,,,96.7±0.3,
,KSDD,,,,,80.1±1.6,
,MPDD,,,,,81.5±0.9,
,Real-IAD,,,,,69.5±0.1,
,Industrial AVG,,,,,83.8,
,Br35H,,,,,75.2±1.8,
,Covid,,,,,71.7±5.5,
,Medical AVG,,,,,73.5,
,MVTec,,InCtrl,,,93.9±0.4,
,VisA,,,,,83.1±1.4,
,BTAD,,,,,81.5±5.6,
,MVTec3D,,,,,89.8±0.3,
,DTD,,,,,97.7±0.1,
,KSDD,,,,,80.3±1.2,
,MPDD,,,,,80.9±2.2,
,Real-IAD,,,,,70.8±0.0,
,Industrial AVG,,,,,84.8,
,Br35H,,,,,78.1±2.7,
,Covid,,,,,65.4±3.0,
,Medical AVG,,,,,71.8,
,MVTec,,AnomalyCLIP+,,,94.6±0.2,
,VisA,,,,,83.2±0.6,
,BTAD,,,,,76.6±0.8,
,MVTec3D,,,,,90.1±0.5,
,DTD,,,,,97.2±0.4,
,KSDD,,,,,93.0±1.3,
,MPDD,,,,,84.7±1.3,
,Real-IAD,,,,,70.6±0.0,
,Industrial AVG,,,,,86.3,
,Br35H,,,,,86.3±4.9,
,Covid,,,,,58.7±6.1,
,Medical AVG,,,,,72.5,
,MVTec,,AdaptCLIP,,,95.0±0.0,
,VisA,,,,,86.5±1.0,
,BTAD,,,,,91.6±1.0,
,MVTec3D,,,,,91.0±0.3,
,DTD,,,,,97.2±0.1,
,KSDD,,,,,89.6±0.5,
,MPDD,,,,,85.3±1.3,
,Real-IAD,,,,,73.3±0.2,
,Industrial AVG,,,,,88.7,
,Br35H,,,,,87.8±3.2,
,Covid,,,,,73.1±6.6,
,Medical AVG,,,,,80.5,
,MVTec,,WinCLIP+,2,,94.5±0.4,
,VisA,,,,,82.3±1.1,
,BTAD,,,,,78.7±2.9,
,MVTec3D,,,,,90.3±0.2,
,DTD,,,,,97.0±0.1,
,KSDD,,,,,80.3±2.0,
,MPDD,,,,,81.0±1.2,
,Real-IAD,,,,,70.3±0.1,
,Industrial AVG,,,,,84.3,
,Br35H,,,,,76.4±0.3,
,Covid,,,,,75.1±2.0,
,Medical AVG,,,,,75.8,
,MVTec,,InCtrl,,,94.2±0.2,
,VisA,,,,,84.3±1.3,
,BTAD,,,,,81.4±5.8,
,MVTec3D,,,,,90.0±0.2,
,DTD,,,,,97.9±0.1,
,KSDD,,,,,80.5±0.2,
,MPDD,,,,,81.4±1.7,
,Real-IAD,,,,,72.1±0.0,
,Industrial AVG,,,,,85.2,
,Br35H,,,,,78.4±1.2,
,Covid,,,,,65.8±1.5,
,Medical AVG,,,,,72.1,
,MVTec,,AnomalyCLIP+,,,94.9±0.1,
,VisA,,,,,84.5±0.5,
,BTAD,,,,,77.2±0.5,
,MVTec3D,,,,,90.2±0.4,
,DTD,,,,,97.7±0.1,
,KSDD,,,,,93.6±1.0,
,MPDD,,,,,84.8±0.5,
,Real-IAD,,,,,70.7±0.0,
,Industrial AVG,,,,,86.7,
,Br35H,,,,,86.9±4.1,
,Covid,,,,,61.7±5.8,
,Medical AVG,,,,,74.3,
,MVTec,,AdaptCLIP,,,95.4±0.1,
,VisA,,,,,88.0±0.7,
,BTAD,,,,,91.7±0.5,
,MVTec3D,,,,,91.2±0.2,
,DTD,,,,,97.7±0.1,
,KSDD,,,,,89.4±0.9,
,MPDD,,,,,85.7±0.7,
,Real-IAD,,,,,74.2±0.1,
,Industrial AVG,,,,,89.2,
,Br35H,,,,,88.3±2.0,
,Covid,,,,,78.7±2.4,
,Medical AVG,,,,,83.5,
,MVTec,,WinCLIP+,4,,94.8±0.1,
,VisA,,,,,82.8±0.6,
,BTAD,,,,,83.8±0.3,
,MVTec3D,,,,,90.4±0.1,
,DTD,,,,,97.1±0.1,
,KSDD,,,,,81.0±2.2,
,MPDD,,,,,82.0±0.4,
,Real-IAD,,,,,70.8±0.0,
,Industrial AVG,,,,,85.3,
,Br35H,,,,,76.7±0.2,
,Covid,,,,,75.8±2.3,
,Medical AVG,,,,,76.3,
,MVTec,,InCtrl,,,94.7±0.2,
,VisA,,,,,85.1±0.2,
,BTAD,,,,,87.5±0.1,
,MVTec3D,,,,,90.5±0.3,
,DTD,,,,,98.1±0.1,
,KSDD,,,,,78.7±1.1,
,MPDD,,,,,84.5±0.5,
,Real-IAD,,,,,74.2±0.0,
,Industrial AVG,,,,,86.7,
,Br35H,,,,,82.7±1.1,
,Covid,,,,,67.0±4.3,
,Medical AVG,,,,,74.9,
,MVTec,,AnomalyCLIP+,,,95.5±0.1,
,VisA,,,,,85.2±0.3,
,BTAD,,,,,78.9±1.1,
,MVTec3D,,,,,90.0±0.3,
,DTD,,,,,97.9±0.2,
,KSDD,,,,,92.5±0.9,
,MPDD,,,,,85.2±1.0,
,Real-IAD,,,,,70.8±0.0,
,Industrial AVG,,,,,87.0,
,Br35H,,,,,86.6±4.3,
,Covid,,,,,66.0±5.4,
,Medical AVG,,,,,76.3,
,MVTec,,AdaptCLIP,,,96.0±0.0,
,VisA,,,,,88.5±0.2,
,BTAD,,,,,92.1±0.4,
,MVTec3D,,,,,91.3±0.3,
,DTD,,,,,97.8±0.1,
,KSDD,,,,,88.6±1.7,
,MPDD,,,,,87.8±0.0,
,Real-IAD,,,,,75.2±0.1,
,Industrial AVG,,,,,89.7,
,Br35H,,,,,88.3±2.3,
,Covid,,,,,81.2±1.1,
,Medical AVG,,,,,84.8,
11,MVTec,,WinCLIP,0,P-AUROC,82.3,
,VisA,,,,,73.2,
,BTAD,,,,,72.7,
,MVTec3D,,,,,91.2,
,DTD,,,,,79.5,
,KSDD,,,,,93.0,
,MPDD,,,,,71.2,
,Real-IAD,,,,,84.5,
,Industrial AVG,,,,,81.0,
,Kvasir,,,,,69.7,
,Endo,,,,,68.2,
,Medical AVG,,,,,69.0,
,MVTec,,AdaCLIP†,,,88.3,
,VisA,,,,,95.7,
,BTAD,,,,,91.6,
,MVTec3D,,,,,97.1,
,DTD,,,,,98.3,
,KSDD,,,,,97.6,
,MPDD,,,,,95.5,
,Real-IAD,,,,,96.1,
,Industrial AVG,,,,,95.0,
,Kvasir,,,,,77.8,
,Endo,,,,,83.8,
,Medical AVG,,,,,80.8,
,MVTec,,AnomalyCLIP,,,91.1,
,VisA,,,,,95.5,
,BTAD,,,,,94.2,
,MVTec3D,,,,,96.2,
,DTD,,,,,97.9,
,KSDD,,,,,98.1,
,MPDD,,,,,96.5,
,Real-IAD,,,,,95.1,
,Industrial AVG,,,,,95.6,
,Kvasir,,,,,79.0,
,Endo,,,,,84.2,
,Medical AVG,,,,,81.6,
,MVTec,,AdaptCLIP,,,90.9,
,VisA,,,,,95.7,
,BTAD,,,,,93.8,
,MVTec3D,,,,,97.2,
,DTD,,,,,97.7,
,KSDD,,,,,98.1,
,MPDD,,,,,95.9,
,Real-IAD,,,,,94.9,
,Industrial AVG,,,,,95.5,
,Kvasir,,,,,82.1,
,Endo,,,,,86.5,
,Medical AVG,,,,,84.3,
,MVTec,,WinCLIP+,1,,93.4±0.2,
,VisA,,,,,94.7±0.1,
,BTAD,,,,,95.6±0.2,
,MVTec3D,,,,,96.8±0.2,
,DTD,,,,,96.5±0.1,
,KSDD,,,,,97.6±0.1,
,MPDD,,,,,94.7±1.3,
,Real-IAD,,,,,95.0±0.0,
,Industrial AVG,,,,,95.5,
,Kvasir,,,,,73.1±2.6,
,Endo,,,,,72.3±0.3,
,Medical AVG,,,,,72.7,
,MVTec,,InCtrl,,,94.6±0.2,
,VisA,,,,,89.0±0.2,
,BTAD,,,,,96.6±0.1,
,MVTec3D,,,,,94.4±0.2,
,DTD,,,,,98.6±0.1,
,KSDD,,,,,97.8±0.2,
,MPDD,,,,,94.4±1.0,
,Real-IAD,,,,,95.4±0.0,
,Industrial AVG,,,,,95.1,
,Kvasir,,,,,65.8±1.3,
,Endo,,,,,66.5±6.2,
,Medical AVG,,,,,66.2,
,MVTec,,AnomalyCLIP+,,,92.8±0.0,
,VisA,,,,,96.4±0.1,
,BTAD,,,,,95.3±0.3,
,MVTec3D,,,,,96.6±0.1,
,DTD,,,,,97.6±0.1,
,KSDD,,,,,98.6±0.1,
,MPDD,,,,,97.4±0.2,
,Real-IAD,,,,,96.5±0.0,
,Industrial AVG,,,,,96.4,
,Kvasir,,,,,81.3±0.4,
,Endo,,,,,84.8±1.5,
,Medical AVG,,,,,83.1,
,MVTec,,AdaptCLIP,,,94.3±0.1,
,VisA,,,,,96.8±0.0,
,BTAD,,,,,96.6±0.2,
,MVTec3D,,,,,97.7±0.0,
,DTD,,,,,97.4±0.0,
,KSDD,,,,,98.2±0.1,
,MPDD,,,,,97.4±0.2,
,Real-IAD,,,,,97.1±0.0,
,Industrial AVG,,,,,96.9,
,Kvasir,,,,,83.3±0.5,
,Endo,,,,,86.5±1.2,
,Medical AVG,,,,,84.9,
,MVTec,,WinCLIP+,2,,93.8±0.1,
,VisA,,,,,95.1±0.1,
,BTAD,,,,,95.7±0.1,
,MVTec3D,,,,,96.9±0.2,
,DTD,,,,,96.6±0.1,
,KSDD,,,,,97.6±0.1,
,MPDD,,,,,94.2±0.2,
,Real-IAD,,,,,95.3±0.0,
,Industrial AVG,,,,,95.7,
,Kvasir,,,,,74.6±0.5,
,Endo,,,,,75.5±1.6,
,Medical AVG,,,,,75.1,
,MVTec,,InCtrl,,,95.2±0.2,
,VisA,,,,,89.8±0.2,
,BTAD,,,,,96.7±0.1,
,MVTec3D,,,,,94.7±0.1,
,DTD,,,,,98.7±0.1,
,KSDD,,,,,97.6±0.6,
,MPDD,,,,,94.3±0.2,
,Real-IAD,,,,,96.0±0.0,
,Industrial AVG,,,,,95.4,
,Kvasir,,,,,70.0±0.9,
,Endo,,,,,70.2±6.1,
,Medical AVG,,,,,70.1,
,MVTec,,AnomalyCLIP+,,,92.9±0.1,
,VisA,,,,,96.7±0.1,
,BTAD,,,,,95.5±0.2,
,MVTec3D,,,,,96.8±0.1,
,DTD,,,,,97.7±0.1,
,KSDD,,,,,98.6±0.1,
,MPDD,,,,,97.5±0.1,
,Real-IAD,,,,,96.6±0.0,
,Industrial AVG,,,,,96.5,
,Kvasir,,,,,81.7±1.0,
,Endo,,,,,85.1±1.4,
,Medical AVG,,,,,83.4,
,MVTec,,AdaptCLIP,,,94.5±0.0,
,VisA,,,,,97.1±0.0,
,BTAD,,,,,96.7±0.1,
,MVTec3D,,,,,97.8±0.0,
,DTD,,,,,97.6±0.0,
,KSDD,,,,,98.1±0.1,
,MPDD,,,,,97.7±0.0,
,Real-IAD,,,,,97.3±0.0,
,Industrial AVG,,,,,97.1,
,Kvasir,,,,,83.5±0.8,
,Endo,,,,,86.6±1.1,
,Medical AVG,,,,,85.1,
,MVTec,,WinCLIP+,4,,94.2±0.2,
,VisA,,,,,95.1±0.2,
,BTAD,,,,,95.9±0.1,
,MVTec3D,,,,,97.0±0.1,
,DTD,,,,,96.8±0.1,
,KSDD,,,,,97.5±0.2,
,MPDD,,,,,94.7±0.3,
,Real-IAD,,,,,95.5±0.0,
,Industrial AVG,,,,,95.8,
,Kvasir,,,,,75.0±0.8,
,Endo,,,,,75.3±0.3,
,Medical AVG,,,,,75.2,
,MVTec,,InCtrl,,,95.8±0.2,
,VisA,,,,,90.2±0.2,
,BTAD,,,,,96.8±0.0,
,MVTec3D,,,,,95.2±0.1,
,DTD,,,,,98.7±0.1,
,KSDD,,,,,97.5±0.3,
,MPDD,,,,,95.1±0.5,
,Real-IAD,,,,,96.4±0.0,
,Industrial AVG,,,,,95.7,
,Kvasir,,,,,70.6±1.2,
,Endo,,,,,69.4±1.3,
,Medical AVG,,,,,70.0,
,MVTec,,AnomalyCLIP+,,,93.2±0.1,
,VisA,,,,,96.9±0.1,
,BTAD,,,,,95.7±0.1,
,MVTec3D,,,,,97.0±0.1,
,DTD,,,,,97.8±0.0,
,KSDD,,,,,98.6±0.1,
,MPDD,,,,,97.8±0.1,
,Real-IAD,,,,,96.7±0.0,
,Industrial AVG,,,,,96.7,
,Kvasir,,,,,81.3±0.4,
,Endo,,,,,84.5±0.9,
,Medical AVG,,,,,82.9,
,MVTec,,AdaptCLIP,,,94.8±0.1,
,VisA,,,,,97.3±0.0,
,BTAD,,,,,96.8±0.0,
,MVTec3D,,,,,98.0±0.0,
,DTD,,,,,97.8±0.1,
,KSDD,,,,,98.0±0.1,
,MPDD,,,,,97.9±0.1,
,Real-IAD,,,,,97.4±0.0,
,Industrial AVG,,,,,97.3,
,Kvasir,,,,,83.0±0.5,
,Endo,,,,,85.8±0.7,
,Medical AVG,,,,,84.4,
12,MVTec,,WinCLIP,0,P-F1max,24.8,
,VisA,,,,,8.8,
,BTAD,,,,,18.3,
,MVTec3D,,,,,10.0,
,DTD,,,,,15.7,
,KSDD,,,,,15.5,
,MPDD,,,,,15.3,
,Real-IAD,,,,,7.7,
,Industrial AVG,,,,,14.5,
,Kvasir,,,,,35.7,
,Endo,,,,,32.9,
,Medical AVG,,,,,34.3,
,MVTec,,AdaCLIP†,,,42.1,
,VisA,,,,,36.9,
,BTAD,,,,,46.6,
,MVTec3D,,,,,42.2,
,DTD,,,,,70.7,
,KSDD,,,,,38.7,
,MPDD,,,,,29.5,
,Real-IAD,,,,,35.4,
,Industrial AVG,,,,,42.8,
,Kvasir,,,,,44.2,
,Endo,,,,,48.7,
,Medical AVG,,,,,46.5,
,MVTec,,AnomalyCLIP,,,38.0,
,VisA,,,,,28.1,
,BTAD,,,,,49.4,
,MVTec3D,,,,,36.0,
,DTD,,,,,62.2,
,KSDD,,,,,56.5,
,MPDD,,,,,34.0,
,Real-IAD,,,,,34.5,
,Industrial AVG,,,,,42.3,
,Kvasir,,,,,46.1,
,Endo,,,,,50.3,
,Medical AVG,,,,,48.2,
,MVTec,,AdaptCLIP,,,43.2,
,VisA,,,,,32.6,
,BTAD,,,,,46.3,
,MVTec3D,,,,,36.1,
,DTD,,,,,63.6,
,KSDD,,,,,58.1,
,MPDD,,,,,29.9,
,Real-IAD,,,,,35.6,
,Industrial AVG,,,,,43.2,
,Kvasir,,,,,50.6,
,Endo,,,,,54.5,
,Medical AVG,,,,,52.6,
,MVTec,,WinCLIP+,1,,42.0±0.8,
,VisA,,,,,22.9±0.2,
,BTAD,,,,,46.8±2.3,
,MVTec3D,,,,,24.8±0.7,
,DTD,,,,,50.7±0.7,
,KSDD,,,,,29.2±0.2,
,MPDD,,,,,31.1±2.2,
,Real-IAD,,,,,21.8±0.2,
,Industrial AVG,,,,,33.7,
,Kvasir,,,,,39.0±1.9,
,Endo,,,,,36.8±0.3,
,Medical AVG,,,,,37.9,
,MVTec,,InCtrl,,,51.0±1.6,
,VisA,,,,,25.2±0.4,
,BTAD,,,,,49.9±1.3,
,MVTec3D,,,,,25.3±0.7,
,DTD,,,,,62.9±0.5,
,KSDD,,,,,38.0±0.6,
,MPDD,,,,,29.9±1.7,
,Real-IAD,,,,,27.0±0.0,
,Industrial AVG,,,,,38.7,
,Kvasir,,,,,33.2±1.1,
,Endo,,,,,33.0±3.7,
,Medical AVG,,,,,33.1,
,MVTec,,AnomalyCLIP+,,,45.7±0.2,
,VisA,,,,,34.6±0.6,
,BTAD,,,,,45.7±1.4,
,MVTec3D,,,,,36.9±1.1,
,DTD,,,,,66.5±0.5,
,KSDD,,,,,51.8±0.3,
,MPDD,,,,,37.8±0.9,
,Real-IAD,,,,,35.9±0.0,
,Industrial AVG,,,,,44.4,
,Kvasir,,,,,50.1±1.1,
,Endo,,,,,53.2±2.3,
,Medical AVG,,,,,51.7,
,MVTec,,AdaptCLIP,,,54.0±0.7,
,VisA,,,,,44.6±0.4,
,BTAD,,,,,58.7±0.7,
,MVTec3D,,,,,43.7±0.7,
,DTD,,,,,72.4±0.2,
,KSDD,,,,,58.4±0.5,
,MPDD,,,,,36.4±2.4,
,Real-IAD,,,,,42.5±0.1,
,Industrial AVG,,,,,51.3,
,Kvasir,,,,,52.1±0.7,
,Endo,,,,,55.2±2.0,
,Medical AVG,,,,,53.7,
,MVTec,,WinCLIP+,2,,43.2±0.7,
,VisA,,,,,24.3±0.8,
,BTAD,,,,,48.1±1.1,
,MVTec3D,,,,,25.5±0.5,
,DTD,,,,,51.0±0.7,
,KSDD,,,,,29.6±0.1,
,MPDD,,,,,32.0±1.3,
,Real-IAD,,,,,23.0±0.0,
,Industrial AVG,,,,,34.6,
,Kvasir,,,,,40.2±0.6,
,Endo,,,,,39.1±0.9,
,Medical AVG,,,,,39.7,
,MVTec,,InCtrl,,,52.3±0.8,
,VisA,,,,,26.3±0.5,
,BTAD,,,,,49.9±0.8,
,MVTec3D,,,,,27.0±0.5,
,DTD,,,,,63.0±0.4,
,KSDD,,,,,37.5±2.1,
,MPDD,,,,,31.0±1.2,
,Real-IAD,,,,,28.0±0.0,
,Industrial AVG,,,,,39.4,
,Kvasir,,,,,36.4±0.4,
,Endo,,,,,35.2±4.2,
,Medical AVG,,,,,35.8,
,MVTec,,AnomalyCLIP+,,,46.3±0.1,
,VisA,,,,,36.0±0.5,
,BTAD,,,,,46.2±1.3,
,MVTec3D,,,,,38.5±1.4,
,DTD,,,,,66.9±0.3,
,KSDD,,,,,51.9±0.5,
,MPDD,,,,,38.9±0.8,
,Real-IAD,,,,,36.0±0.0,
,Industrial AVG,,,,,45.1,
,Kvasir,,,,,50.6±1.9,
,Endo,,,,,54.1±2.1,
,Medical AVG,,,,,52.4,
,MVTec,,AdaptCLIP,,,55.0±0.3,
,VisA,,,,,46.1±0.4,
,BTAD,,,,,58.8±0.4,
,MVTec3D,,,,,45.4±1.1,
,DTD,,,,,72.8±0.3,
,KSDD,,,,,58.1±0.6,
,MPDD,,,,,38.2±0.2,
,Real-IAD,,,,,43.4±0.2,
,Industrial AVG,,,,,52.2,
,Kvasir,,,,,52.6±1.4,
,Endo,,,,,55.8±1.7,
,Medical AVG,,,,,54.2,
,MVTec,,WinCLIP+,4,,44.6±0.6,
,VisA,,,,,25.3±1.2,
,BTAD,,,,,49.5±0.7,
,MVTec3D,,,,,26.3±0.5,
,DTD,,,,,51.7±0.2,
,KSDD,,,,,29.9±0.8,
,MPDD,,,,,33.5±0.4,
,Real-IAD,,,,,23.9±0.3,
,Industrial AVG,,,,,35.6,
,Kvasir,,,,,40.7±0.8,
,Endo,,,,,39.2±0.2,
,Medical AVG,,,,,40.0,
,MVTec,,InCtrl,,,54.1±0.4,
,VisA,,,,,27.2±0.6,
,BTAD,,,,,50.3±0.7,
,MVTec3D,,,,,28.9±1.0,
,DTD,,,,,63.1±0.2,
,KSDD,,,,,36.7±1.0,
,MPDD,,,,,33.6±1.9,
,Real-IAD,,,,,29.0±0.0,
,Industrial AVG,,,,,40.4,
,Kvasir,,,,,36.9±0.8,
,Endo,,,,,34.6±1.4,
,Medical AVG,,,,,35.8,
,MVTec,,AnomalyCLIP+,,,47.1±0.1,
,VisA,,,,,37.5±0.9,
,BTAD,,,,,49.6±1.2,
,MVTec3D,,,,,39.4±1.0,
,DTD,,,,,67.2±0.1,
,KSDD,,,,,51.2±0.6,
,MPDD,,,,,40.1±1.1,
,Real-IAD,,,,,36.2±0.0,
,Industrial AVG,,,,,46.0,
,Kvasir,,,,,50.1±0.8,
,Endo,,,,,53.8±1.6,
,Medical AVG,,,,,52.0,
,MVTec,,AdaptCLIP,,,56.8±0.7,
,VisA,,,,,47.2±0.5,
,BTAD,,,,,59.6±0.2,
,MVTec3D,,,,,47.6±0.2,
,DTD,,,,,73.5±0.1,
,KSDD,,,,,57.2±0.7,
,MPDD,,,,,40.7±1.1,
,Real-IAD,,,,,44.6±0.3,
,Industrial AVG,,,,,53.4,
,Kvasir,,,,,52.1±0.8,
,Endo,,,,,55.6±1.2,
,Medical AVG,,,,,53.9,
13,MVTec,carpet,,0,I-AUROC,100.0,paper; category results; see protocol in note §4
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.9,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-F1max,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,99.6±0.3,
,,,,0,P-AUROC,99.2,
,,,,1,,99.2±0.0,
,,,,2,,99.3±0.0,
,,,,4,,99.2±0.0,
,,,,0,P-AUPR,68.2,
,,,,1,,71.3±0.2,
,,,,2,,71.3±0.4,
,,,,4,,71.4±0.3,
,,,,0,P-F1max,67.2,
,,,,1,,68.4±0.1,
,,,,2,,68.5±0.1,
,,,,4,,68.4±0.2,
,,bottle,,0,I-AUROC,90.7,
,,,,1,,99.1±0.1,
,,,,2,,99.2±0.2,
,,,,4,,99.5±0.2,
,,,,0,I-AUPR,97.1,
,,,,1,,99.7±0.0,
,,,,2,,99.7±0.0,
,,,,4,,99.8±0.0,
,,,,0,I-F1max,90.8,
,,,,1,,97.7±0.6,
,,,,2,,98.1±0.4,
,,,,4,,98.2±0.3,
,,,,0,P-AUROC,92.4,
,,,,1,,95.6±0.0,
,,,,2,,95.8±0.0,
,,,,4,,95.9±0.0,
,,,,0,P-AUPR,60.3,
,,,,1,,75.1±0.3,
,,,,2,,75.9±0.4,
,,,,4,,76.4±0.4,
,,,,0,P-F1max,56.4,
,,,,1,,71.1±0.4,
,,,,2,,72.0±0.3,
,,,,4,,72.6±0.4,
,,hazelnut,,0,I-AUROC,94.8,
,,,,1,,99.9±0.1,
,,,,2,,99.8±0.2,
,,,,4,,99.9±0.0,
,,,,0,I-AUPR,97.0,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.1,
,,,,4,,100.0±0.0,
,,,,0,I-F1max,92.4,
,,,,1,,99.3±0.6,
,,,,2,,98.8±0.9,
,,,,4,,99.5±0.3,
,,,,0,P-AUROC,97.6,
,,,,1,,98.9±0.0,
,,,,2,,98.9±0.0,
,,,,4,,98.9±0.0,
,,,,0,P-AUPR,51.0,
,,,,1,,74.7±0.5,
,,,,2,,74.0±0.9,
,,,,4,,74.8±0.9,
,,,,0,P-F1max,53.7,
,,,,1,,70.3±0.4,
,,,,2,,70.1±0.3,
,,,,4,,70.9±0.6,
,,leather,,0,I-AUROC,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.9,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-F1max,99.5,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.1,
,,,,1,,99.6±0.0,
,,,,2,,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,0,P-AUPR,27.9,
,,,,1,,60.2±0.6,
,,,,2,,60.5±0.6,
,,,,4,,60.9±0.6,
,,,,0,P-F1max,43.7,
,,,,1,,60.8±0.2,
,,,,2,,60.8±0.1,
,,,,4,,60.9±0.3,
,,cable,,0,I-AUROC,83.6,
,,,,1,,88.7±2.0,
,,,,2,,90.5±1.3,
,,,,4,,92.1±0.7,
,,,,0,I-AUPR,89.9,
,,,,1,,92.9±1.3,
,,,,2,,94.2±0.9,
,,,,4,,95.3±0.4,
,,,,0,I-F1max,82.5,
,,,,1,,85.9±0.8,
,,,,2,,88.2±1.2,
,,,,4,,88.5±0.5,
,,,,0,P-AUROC,76.6,
,,,,1,,88.3±0.7,
,,,,2,,88.6±0.0,
,,,,4,,88.8±0.4,
,,,,0,P-AUPR,15.6,
,,,,1,,40.7±0.9,
,,,,2,,41.9±0.8,
,,,,4,,44.0±0.6,
,,,,0,P-F1max,24.7,
,,,,1,,42.7±1.1,
,,,,2,,44.1±1.0,
,,,,4,,45.9±1.0,
,,capsule,,0,I-AUROC,95.2,
,,,,1,,90.0±5.2,
,,,,2,,94.3±4.9,
,,,,4,,97.5±0.4,
,,,,0,I-AUPR,99.0,
,,,,1,,97.7±1.3,
,,,,2,,98.7±1.2,
,,,,4,,99.5±0.1,
,,,,0,I-F1max,95.0,
,,,,1,,95.5±1.2,
,,,,2,,96.3±1.1,
,,,,4,,97.1±0.5,
,,,,0,P-AUROC,95.8,
,,,,1,,97.3±0.1,
,,,,2,,97.5±0.2,
,,,,4,,97.6±0.1,
,,,,0,P-AUPR,35.4,
,,,,1,,40.4±6.0,
,,,,2,,45.3±5.9,
,,,,4,,49.4±1.0,
,,,,0,P-F1max,40.2,
,,,,1,,43.7±3.9,
,,,,2,,47.0±4.1,
,,,,4,,49.8±1.0,
,,grid,,0,I-AUROC,98.9,
,,,,1,,92.2±1.0,
,,,,2,,93.2±2.9,
,,,,4,,95.0±2.2,
,,,,0,I-AUPR,99.5,
,,,,1,,97.4±0.3,
,,,,2,,97.7±1.0,
,,,,4,,98.3±0.7,
,,,,0,I-F1max,97.3,
,,,,1,,90.2±0.6,
,,,,2,,91.2±2.5,
,,,,4,,93.0±2.1,
,,,,0,P-AUROC,97.4,
,,,,1,,96.5±0.3,
,,,,2,,97.4±0.4,
,,,,4,,97.5±0.4,
,,,,0,P-AUPR,27.5,
,,,,1,,35.9±0.3,
,,,,2,,37.8±2.2,
,,,,4,,40.0±2.6,
,,,,0,P-F1max,39.7,
,,,,1,,43.6±0.4,
,,,,2,,44.5±1.0,
,,,,4,,44.9±1.3,
,,pill,,0,I-AUROC,86.8,
,,,,1,,92.6±0.5,
,,,,2,,93.3±0.2,
,,,,4,,94.0±0.1,
,,,,0,I-AUPR,97.0,
,,,,1,,98.1±0.2,
,,,,2,,98.2±0.1,
,,,,4,,98.3±0.1,
,,,,0,I-F1max,93.9,
,,,,1,,95.2±0.3,
,,,,2,,95.5±0.3,
,,,,4,,95.9±0.1,
,,,,0,P-AUROC,89.9,
,,,,1,,93.3±0.1,
,,,,2,,93.3±0.2,
,,,,4,,93.4±0.0,
,,,,0,P-AUPR,33.1,
,,,,1,,55.3±0.3,
,,,,2,,55.4±1.2,
,,,,4,,56.0±0.4,
,,,,0,P-F1max,35.2,
,,,,1,,55.3±0.3,
,,,,2,,55.6±1.2,
,,,,4,,56.7±0.6,
,,transistor,,0,I-AUROC,88.7,
,,,,1,,94.8±1.6,
,,,,2,,95.1±0.5,
,,,,4,,95.5±1.3,
,,,,0,I-AUPR,87.1,
,,,,1,,93.3±1.7,
,,,,2,,93.3±0.7,
,,,,4,,94.0±2.0,
,,,,0,I-F1max,81.1,
,,,,1,,89.0±1.8,
,,,,2,,87.5±0.7,
,,,,4,,89.4±0.9,
,,,,0,P-AUROC,69.3,
,,,,1,,74.6±0.4,
,,,,2,,75.0±0.3,
,,,,4,,76.1±0.2,
,,,,0,P-AUPR,15.6,
,,,,1,,25.7±1.6,
,,,,2,,26.0±1.0,
,,,,4,,27.1±0.4,
,,,,0,P-F1max,19.5,
,,,,1,,26.9±1.4,
,,,,2,,26.8±0.9,
,,,,4,,27.9±0.5,
,,metal_nut,,0,I-AUROC,93.7,
,,,,1,,99.2±0.4,
,,,,2,,99.4±0.5,
,,,,4,,99.5±0.5,
,,,,0,I-AUPR,98.3,
,,,,1,,99.8±0.1,
,,,,2,,99.9±0.1,
,,,,4,,99.9±0.1,
,,,,0,I-F1max,94.7,
,,,,1,,98.7±0.2,
,,,,2,,98.9±0.4,
,,,,4,,98.9±0.4,
,,,,0,P-AUROC,76.5,
,,,,1,,89.0±0.3,
,,,,2,,89.5±0.2,
,,,,4,,90.2±0.2,
,,,,0,P-AUPR,27.6,
,,,,1,,64.9±1.3,
,,,,2,,66.8±1.2,
,,,,4,,69.9±1.1,
,,,,0,P-F1max,34.5,
,,,,1,,62.2±0.9,
,,,,2,,64.3±1.3,
,,,,4,,67.9±1.4,
,,screw,,0,I-AUROC,85.9,
,,,,1,,74.0±3.8,
,,,,2,,79.2±2.7,
,,,,4,,82.6±3.5,
,,,,0,I-AUPR,93.8,
,,,,1,,88.2±2.0,
,,,,2,,91.1±1.4,
,,,,4,,92.8±2.0,
,,,,0,I-F1max,90.3,
,,,,1,,87.4±0.1,
,,,,2,,87.8±0.6,
,,,,4,,89.2±1.6,
,,,,0,P-AUROC,97.9,
,,,,1,,97.5±0.1,
,,,,2,,97.9±0.1,
,,,,4,,98.2±0.1,
,,,,0,P-AUPR,28.8,
,,,,1,,19.5±3.8,
,,,,2,,22.8±2.3,
,,,,4,,30.1±2.5,
,,,,0,P-F1max,34.5,
,,,,1,,25.1±3.9,
,,,,2,,28.1±2.2,
,,,,4,,34.2±2.1,
,,toothbrush,,0,I-AUROC,86.4,
,,,,1,,90.7±1.2,
,,,,2,,93.5±4.7,
,,,,4,,96.6±4.3,
,,,,0,I-AUPR,92.5,
,,,,1,,96.0±0.2,
,,,,2,,97.2±2.0,
,,,,4,,98.4±2.0,
,,,,0,I-F1max,95.1,
,,,,1,,92.6±3.0,
,,,,2,,94.7±4.0,
,,,,4,,96.9±2.5,
,,,,0,P-AUROC,87.7,
,,,,1,,97.6±0.2,
,,,,2,,98.1±0.5,
,,,,4,,98.8±0.4,
,,,,0,P-AUPR,13.5,
,,,,1,,47.8±1.0,
,,,,2,,53.4±6.2,
,,,,4,,62.5±7.9,
,,,,0,P-F1max,22.9,
,,,,1,,49.9±0.5,
,,,,2,,54.2±4.8,
,,,,4,,62.6±7.1,
,,zipper,,0,I-AUROC,99.3,
,,,,1,,98.1±0.3,
,,,,2,,98.2±0.0,
,,,,4,,98.3±0.2,
,,,,0,I-AUPR,99.8,
,,,,1,,99.5±0.1,
,,,,2,,99.5±0.0,
,,,,4,,99.5±0.0,
,,,,0,I-F1max,98.3,
,,,,1,,97.9±0.3,
,,,,2,,97.9±0.3,
,,,,4,,98.0±0.2,
,,,,0,P-AUROC,91.8,
,,,,1,,93.5±0.1,
,,,,2,,93.7±0.0,
,,,,4,,93.8±0.0,
,,,,0,P-AUPR,44.4,
,,,,1,,49.9±0.5,
,,,,2,,50.2±0.3,
,,,,4,,50.1±0.2,
,,,,0,P-F1max,47.7,
,,,,1,,52.1±0.3,
,,,,2,,52.0±0.3,
,,,,4,,51.9±0.1,
,,tile,,0,I-AUROC,99.6,
,,,,1,,99.5±0.1,
,,,,2,,99.4±0.0,
,,,,4,,99.3±0.1,
,,,,0,I-AUPR,99.7,
,,,,1,,99.8±0.0,
,,,,2,,99.8±0.0,
,,,,4,,99.7±0.0,
,,,,0,I-F1max,98.2,
,,,,1,,97.5±0.3,
,,,,2,,97.5±0.3,
,,,,4,,97.4±0.2,
,,,,0,P-AUROC,95.8,
,,,,1,,96.1±0.0,
,,,,2,,96.2±0.0,
,,,,4,,96.3±0.0,
,,,,0,P-AUPR,68.2,
,,,,1,,72.3±0.1,
,,,,2,,72.4±0.1,
,,,,4,,72.6±0.1,
,,,,0,P-F1max,67.8,
,,,,1,,68.7±0.0,
,,,,2,,68.8±0.1,
,,,,4,,68.9±0.0,
,,wood,,0,I-AUROC,98.7,
,,,,1,,99.7±0.1,
,,,,2,,99.7±0.1,
,,,,4,,99.8±0.0,
,,,,0,I-AUPR,99.5,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,96.7,
,,,,1,,98.7±0.8,
,,,,2,,98.9±0.4,
,,,,4,,99.2±0.0,
,,,,0,P-AUROC,96.9,
,,,,1,,97.1±0.2,
,,,,2,,97.3±0.1,
,,,,4,,97.3±0.2,
,,,,0,P-AUPR,57.5,
,,,,1,,72.3±0.6,
,,,,2,,72.8±0.6,
,,,,4,,73.1±0.5,
,,,,0,P-F1max,60.9,
,,,,1,,68.6±0.3,
,,,,2,,68.8±0.2,
,,,,4,,68.9±0.3,
,,mean,,0,I-AUROC,93.5,
,,,,1,,94.5±0.5,
,,,,2,,95.7±0.6,
,,,,4,,96.6±0.3,
,,,,0,I-AUPR,96.7,
,,,,1,,97.5±0.1,
,,,,2,,97.9±0.2,
,,,,4,,98.4±0.2,
,,,,0,I-F1max,93.7,
,,,,1,,95.0±0.0,
,,,,2,,95.4±0.1,
,,,,4,,96.0±0.0,
,,,,0,P-AUROC,90.9,
,,,,1,,94.3±0.1,
,,,,2,,94.5±0.0,
,,,,4,,94.8±0.1,
,,,,0,P-AUPR,38.3,
,,,,1,,53.7±0.9,
,,,,2,,55.1±0.5,
,,,,4,,57.2±0.8,
,,,,0,P-F1max,43.2,
,,,,1,,54.0±0.7,
,,,,2,,55.0±0.3,
,,,,4,,56.8±0.7,
14,VisA,candle,,0,I-AUROC,87.4,
,,,,1,,92.9±0.9,
,,,,2,,95.0±0.5,
,,,,4,,96.0±0.1,
,,,,0,I-AUPR,90.5,
,,,,1,,94.0±0.6,
,,,,2,,95.3±0.3,
,,,,4,,95.8±0.2,
,,,,0,I-F1max,81.4,
,,,,1,,87.9±1.1,
,,,,2,,89.1±0.8,
,,,,4,,90.3±0.3,
,,,,0,P-AUROC,98.7,
,,,,1,,98.9±0.0,
,,,,2,,98.9±0.0,
,,,,4,,98.9±0.0,
,,,,0,P-AUPR,21.6,
,,,,1,,23.7±1.0,
,,,,2,,24.1±0.8,
,,,,4,,24.0±0.6,
,,,,0,P-F1max,35.2,
,,,,1,,37.6±1.4,
,,,,2,,38.0±0.7,
,,,,4,,37.8±0.4,
,,capsules,,0,I-AUROC,93.9,
,,,,1,,94.0±0.3,
,,,,2,,94.5±1.0,
,,,,4,,95.2±0.5,
,,,,0,I-AUPR,96.8,
,,,,1,,96.5±0.1,
,,,,2,,96.7±0.4,
,,,,4,,97.0±0.2,
,,,,0,I-F1max,91.6,
,,,,1,,90.7±0.6,
,,,,2,,91.9±0.8,
,,,,4,,92.5±0.9,
,,,,0,P-AUROC,94.2,
,,,,1,,96.8±0.6,
,,,,2,,97.4±0.3,
,,,,4,,97.7±0.2,
,,,,0,P-AUPR,33.4,
,,,,1,,29.0±2.5,
,,,,2,,32.9±1.7,
,,,,4,,34.0±1.0,
,,,,0,P-F1max,44.1,
,,,,1,,36.1±1.7,
,,,,2,,39.0±1.0,
,,,,4,,39.7±0.5,
,,cashew,,0,I-AUROC,86.1,
,,,,1,,96.2±0.5,
,,,,2,,96.0±0.3,
,,,,4,,95.9±0.1,
,,,,0,I-AUPR,94.0,
,,,,1,,98.3±0.2,
,,,,2,,98.2±0.1,
,,,,4,,98.2±0.0,
,,,,0,I-F1max,84.0,
,,,,1,,93.2±0.7,
,,,,2,,93.2±0.6,
,,,,4,,93.6±0.2,
,,,,0,P-AUROC,93.4,
,,,,1,,92.8±0.7,
,,,,2,,93.4±0.6,
,,,,4,,93.6±0.5,
,,,,0,P-AUPR,22.1,
,,,,1,,46.7±1.1,
,,,,2,,46.9±1.5,
,,,,4,,46.4±1.3,
,,,,0,P-F1max,27.2,
,,,,1,,53.8±0.7,
,,,,2,,54.0±1.2,
,,,,4,,54.3±1.0,
,,chewinggum,,0,I-AUROC,96.7,
,,,,1,,98.1±0.0,
,,,,2,,98.5±0.0,
,,,,4,,98.4±0.2,
,,,,0,I-AUPR,98.7,
,,,,1,,99.2±0.0,
,,,,2,,99.3±0.0,
,,,,4,,99.3±0.1,
,,,,0,I-F1max,96.4,
,,,,1,,96.3±0.5,
,,,,2,,96.7±0.6,
,,,,4,,96.5±0.4,
,,,,0,P-AUROC,99.5,
,,,,1,,99.7±0.0,
,,,,2,,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,0,P-AUPR,82.7,
,,,,1,,81.5±0.3,
,,,,2,,81.8±0.4,
,,,,4,,81.8±0.6,
,,,,0,P-F1max,77.8,
,,,,1,,76.4±0.4,
,,,,2,,76.6±0.2,
,,,,4,,76.6±0.4,
,,fryum,,0,I-AUROC,91.5,
,,,,1,,96.3±0.6,
,,,,2,,96.4±0.1,
,,,,4,,96.9±0.3,
,,,,0,I-AUPR,95.9,
,,,,1,,98.4±0.3,
,,,,2,,98.5±0.0,
,,,,4,,98.7±0.1,
,,,,0,I-F1max,88.5,
,,,,1,,93.2±1.2,
,,,,2,,94.0±0.7,
,,,,4,,94.8±0.0,
,,,,0,P-AUROC,95.3,
,,,,1,,96.7±0.0,
,,,,2,,96.9±0.1,
,,,,4,,96.9±0.1,
,,,,0,P-AUPR,26.5,
,,,,1,,41.2±1.4,
,,,,2,,42.0±1.6,
,,,,4,,42.4±1.0,
,,,,0,P-F1max,33.6,
,,,,1,,45.8±0.9,
,,,,2,,46.3±1.5,
,,,,4,,46.3±1.0,
,,macaroni1,,0,I-AUROC,83.3,
,,,,1,,93.2±0.6,
,,,,2,,91.8±0.8,
,,,,4,,93.0±0.7,
,,,,0,I-AUPR,85.1,
,,,,1,,94.2±0.7,
,,,,2,,93.3±0.9,
,,,,4,,94.4±0.6,
,,,,0,I-F1max,75.6,
,,,,1,,85.1±0.3,
,,,,2,,85.1±1.0,
,,,,4,,86.5±0.7,
,,,,0,P-AUROC,98.1,
,,,,1,,99.0±0.0,
,,,,2,,99.0±0.0,
,,,,4,,99.0±0.0,
,,,,0,P-AUPR,16.4,
,,,,1,,27.0±1.3,
,,,,2,,26.1±1.0,
,,,,4,,27.4±1.9,
,,,,0,P-F1max,23.0,
,,,,1,,33.9±0.6,
,,,,2,,32.9±1.7,
,,,,4,,33.7±1.3,
,,macaroni2,,0,I-AUROC,69.9,
,,,,1,,74.7±2.5,
,,,,2,,76.8±3.7,
,,,,4,,79.6±2.3,
,,,,0,I-AUPR,69.2,
,,,,1,,79.3±1.2,
,,,,2,,81.5±2.5,
,,,,4,,83.9±1.5,
,,,,0,I-F1max,71.5,
,,,,1,,71.0±1.8,
,,,,2,,72.1±2.5,
,,,,4,,72.6±2.3,
,,,,0,P-AUROC,98.2,
,,,,1,,98.5±0.2,
,,,,2,,98.8±0.2,
,,,,4,,99.1±0.1,
,,,,0,P-AUPR,2.2,
,,,,1,,14.2±0.7,
,,,,2,,15.2±0.6,
,,,,4,,16.3±0.4,
,,,,0,P-F1max,6.4,
,,,,1,,25.6±0.2,
,,,,2,,26.3±0.7,
,,,,4,,27.4±0.1,
,,pcb1,,0,I-AUROC,84.1,
,,,,1,,83.6±12.6,
,,,,2,,91.6±2.5,
,,,,4,,92.0±2.4,
,,,,0,I-AUPR,86.1,
,,,,1,,84.6±9.4,
,,,,2,,90.6±2.0,
,,,,4,,91.0±1.8,
,,,,0,I-F1max,80.4,
,,,,1,,80.4±7.7,
,,,,2,,84.9±3.6,
,,,,4,,84.9±2.5,
,,,,0,P-AUROC,96.2,
,,,,1,,98.3±0.0,
,,,,2,,98.6±0.1,
,,,,4,,98.6±0.1,
,,,,0,P-AUPR,15.7,
,,,,1,,57.9±2.2,
,,,,2,,65.2±5.8,
,,,,4,,67.5±4.7,
,,,,0,P-F1max,24.6,
,,,,1,,58.5±1.3,
,,,,2,,64.3±4.7,
,,,,4,,66.2±3.8,
,,pcb2,,0,I-AUROC,64.6,
,,,,1,,82.4±0.9,
,,,,2,,84.9±2.9,
,,,,4,,86.5±1.5,
,,,,0,I-AUPR,67.8,
,,,,1,,85.2±0.8,
,,,,2,,87.2±2.3,
,,,,4,,88.3±1.2,
,,,,0,I-F1max,69.9,
,,,,1,,76.1±1.4,
,,,,2,,78.2±2.7,
,,,,4,,79.0±2.5,
,,,,0,P-AUROC,93.0,
,,,,1,,94.7±0.2,
,,,,2,,95.3±0.2,
,,,,4,,95.6±0.0,
,,,,0,P-AUPR,12.4,
,,,,1,,18.9±0.6,
,,,,2,,20.9±0.3,
,,,,4,,23.0±0.2,
,,,,0,P-F1max,20.0,
,,,,1,,28.9±0.7,
,,,,2,,30.8±0.3,
,,,,4,,32.7±0.2,
,,pcb3,,0,I-AUROC,65.3,
,,,,1,,79.5±3.5,
,,,,2,,83.9±1.9,
,,,,4,,84.8±1.2,
,,,,0,I-AUPR,72.0,
,,,,1,,81.8±3.0,
,,,,2,,85.4±2.1,
,,,,4,,86.6±0.7,
,,,,0,I-F1max,67.3,
,,,,1,,74.3±1.5,
,,,,2,,78.4±0.7,
,,,,4,,78.2±1.5,
,,,,0,P-AUROC,87.9,
,,,,1,,91.8±0.0,
,,,,2,,92.1±0.0,
,,,,4,,92.3±0.0,
,,,,0,P-AUPR,4.6,
,,,,1,,28.8±0.9,
,,,,2,,33.3±0.9,
,,,,4,,36.3±0.6,
,,,,0,P-F1max,10.4,
,,,,1,,34.6±2.1,
,,,,2,,39.0±0.7,
,,,,4,,42.7±0.3,
,,pcb4,,0,I-AUROC,97.7,
,,,,1,,95.6±3.6,
,,,,2,,97.8±0.9,
,,,,4,,98.8±0.3,
,,,,0,I-AUPR,97.5,
,,,,1,,95.9±2.4,
,,,,2,,97.6±0.7,
,,,,4,,98.4±0.4,
,,,,0,I-F1max,93.5,
,,,,1,,90.7±5.2,
,,,,2,,93.4±1.9,
,,,,4,,95.5±0.6,
,,,,0,P-AUROC,95.3,
,,,,1,,95.8±0.1,
,,,,2,,96.4±0.2,
,,,,4,,96.8±0.1,
,,,,0,P-AUPR,31.9,
,,,,1,,34.6±3.1,
,,,,2,,38.3±3.4,
,,,,4,,40.2±3.2,
,,,,0,P-F1max,36.8,
,,,,1,,38.6±2.4,
,,,,2,,41.8±3.0,
,,,,4,,43.4±3.0,
,,pipe_fryum,,0,I-AUROC,96.7,
,,,,1,,99.6±0.1,
,,,,2,,99.6±0.1,
,,,,4,,99.7±0.0,
,,,,0,I-AUPR,98.0,
,,,,1,,99.7±0.1,
,,,,2,,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,0,I-F1max,95.6,
,,,,1,,98.5±0.0,
,,,,2,,98.0±0.4,
,,,,4,,98.2±0.2,
,,,,0,P-AUROC,98.4,
,,,,1,,99.2±0.2,
,,,,2,,99.2±0.1,
,,,,4,,99.3±0.0,
,,,,0,P-AUPR,44.0,
,,,,1,,63.4±4.3,
,,,,2,,61.8±0.3,
,,,,4,,62.6±0.4,
,,,,0,P-F1max,52.4,
,,,,1,,65.6±2.7,
,,,,2,,64.5±0.5,
,,,,4,,65.3±0.1,
,,mean,,0,I-AUROC,84.8,
,,,,1,,90.5±1.2,
,,,,2,,92.2±0.8,
,,,,4,,93.1±0.2,
,,,,0,I-AUPR,87.6,
,,,,1,,92.3±0.9,
,,,,2,,93.6±0.6,
,,,,4,,94.3±0.2,
,,,,0,I-F1max,83.0,
,,,,1,,86.5±1.0,
,,,,2,,88.0±0.7,
,,,,4,,88.5±0.2,
,,,,0,P-AUROC,95.7,
,,,,1,,96.8±0.0,
,,,,2,,97.1±0.0,
,,,,4,,97.3±0.0,
,,,,0,P-AUPR,26.1,
,,,,1,,38.9±0.3,
,,,,2,,40.7±0.6,
,,,,4,,41.8±0.6,
,,,,0,P-F1max,32.6,
,,,,1,,44.6±0.4,
,,,,2,,46.1±0.4,
,,,,4,,47.2±0.5,
15,MVTec3D,bagel,,0,I-AUROC,93.4,
,,,,1,,95.9±1.0,
,,,,2,,96.9±0.7,
,,,,4,,96.9±0.2,
,,,,0,I-AUPR,98.4,
,,,,1,,99.0±0.2,
,,,,2,,99.3±0.2,
,,,,4,,99.3±0.0,
,,,,0,I-F1max,92.7,
,,,,1,,95.0±1.2,
,,,,2,,95.7±1.0,
,,,,4,,95.9±0.5,
,,,,0,P-AUROC,99.6,
,,,,1,,99.6±0.0,
,,,,2,,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,73.1,
,,,,1,,77.0±0.4,
,,,,2,,76.8±0.7,
,,,,4,,77.2±1.4,
,,,,0,P-F1max,67.2,
,,,,1,,71.2±0.2,
,,,,2,,71.3±0.5,
,,,,4,,71.5±1.1,
,,cable_gland,,0,I-AUROC,73.6,
,,,,1,,70.5±4.2,
,,,,2,,71.3±3.9,
,,,,4,,75.6±1.1,
,,,,0,I-AUPR,92.4,
,,,,1,,91.5±1.6,
,,,,2,,91.6±1.5,
,,,,4,,93.2±0.4,
,,,,0,I-F1max,90.2,
,,,,1,,90.2±0.4,
,,,,2,,90.3±0.5,
,,,,4,,90.7±0.6,
,,,,0,P-AUROC,98.2,
,,,,1,,97.7±0.1,
,,,,2,,97.8±0.2,
,,,,4,,98.4±0.2,
,,,,0,P-AUPR,30.1,
,,,,1,,22.0±4.3,
,,,,2,,25.6±1.8,
,,,,4,,33.2±2.4,
,,,,0,P-F1max,33.6,
,,,,1,,28.0±5.9,
,,,,2,,32.2±3.1,
,,,,4,,38.5±1.3,
,,carrot,,0,I-AUROC,78.7,
,,,,1,,85.3±2.1,
,,,,2,,86.8±1.4,
,,,,4,,88.3±0.3,
,,,,0,I-AUPR,94.7,
,,,,1,,96.5±0.6,
,,,,2,,97.1±0.3,
,,,,4,,97.4±0.2,
,,,,0,I-F1max,91.3,
,,,,1,,92.1±0.8,
,,,,2,,92.3±0.7,
,,,,4,,92.7±0.3,
,,,,0,P-AUROC,98.1,
,,,,1,,99.2±0.0,
,,,,2,,99.1±0.0,
,,,,4,,99.0±0.0,
,,,,0,P-AUPR,24.5,
,,,,1,,40.2±1.1,
,,,,2,,41.0±2.0,
,,,,4,,43.4±0.1,
,,,,0,P-F1max,31.4,
,,,,1,,44.3±0.7,
,,,,2,,45.0±1.5,
,,,,4,,47.9±0.5,
,,cookie,,0,I-AUROC,72.7,
,,,,1,,74.7±0.4,
,,,,2,,77.5±0.8,
,,,,4,,79.2±1.6,
,,,,0,I-AUPR,92.0,
,,,,1,,92.2±0.3,
,,,,2,,93.3±0.2,
,,,,4,,93.8±0.4,
,,,,0,I-F1max,88.0,
,,,,1,,88.3±0.2,
,,,,2,,88.5±0.3,
,,,,4,,89.0±0.8,
,,,,0,P-AUROC,96.3,
,,,,1,,97.5±0.2,
,,,,2,,97.7±0.1,
,,,,4,,97.8±0.0,
,,,,0,P-AUPR,42.9,
,,,,1,,53.0±3.8,
,,,,2,,56.8±0.7,
,,,,4,,57.9±0.5,
,,,,0,P-F1max,44.2,
,,,,1,,51.7±3.6,
,,,,2,,55.6±0.4,
,,,,4,,56.8±0.7,
,,tire,,0,I-AUROC,78.9,
,,,,1,,82.0±2.0,
,,,,2,,83.3±2.4,
,,,,4,,83.4±1.3,
,,,,0,I-AUPR,93.7,
,,,,1,,94.4±0.6,
,,,,2,,94.9±0.8,
,,,,4,,95.2±0.4,
,,,,0,I-F1max,87.4,
,,,,1,,88.8±0.8,
,,,,2,,89.2±0.8,
,,,,4,,88.4±0.5,
,,,,0,P-AUROC,97.9,
,,,,1,,98.8±0.0,
,,,,2,,98.9±0.0,
,,,,4,,98.9±0.0,
,,,,0,P-AUPR,29.7,
,,,,1,,41.3±1.2,
,,,,2,,42.7±1.0,
,,,,4,,44.1±1.1,
,,,,0,P-F1max,36.7,
,,,,1,,44.3±1.1,
,,,,2,,45.6±0.8,
,,,,4,,46.8±0.8,
,,rope,,0,I-AUROC,76.8,
,,,,1,,95.3±3.1,
,,,,2,,96.0±2.5,
,,,,4,,96.0±0.7,
,,,,0,I-AUPR,90.2,
,,,,1,,98.0±1.3,
,,,,2,,98.3±1.0,
,,,,4,,98.3±0.3,
,,,,0,I-F1max,81.5,
,,,,1,,93.4±2.8,
,,,,2,,93.6±2.0,
,,,,4,,92.5±0.9,
,,,,0,P-AUROC,96.9,
,,,,1,,98.0±0.4,
,,,,2,,98.1±0.2,
,,,,4,,98.1±0.1,
,,,,0,P-AUPR,27.2,
,,,,1,,40.6±1.2,
,,,,2,,41.3±0.8,
,,,,4,,41.2±1.0,
,,,,0,P-F1max,29.8,
,,,,1,,46.0±0.5,
,,,,2,,47.0±0.4,
,,,,4,,47.2±0.8,
,,foam,,0,I-AUROC,81.2,
,,,,1,,79.7±1.8,
,,,,2,,80.6±1.6,
,,,,4,,80.0±1.7,
,,,,0,I-AUPR,95.0,
,,,,1,,94.5±0.6,
,,,,2,,94.7±0.5,
,,,,4,,94.6±0.5,
,,,,0,I-F1max,89.9,
,,,,1,,90.2±0.9,
,,,,2,,91.0±0.5,
,,,,4,,91.0±0.7,
,,,,0,P-AUROC,89.9,
,,,,1,,89.6±0.4,
,,,,2,,90.1±0.3,
,,,,4,,90.5±0.2,
,,,,0,P-AUPR,23.7,
,,,,1,,32.7±0.4,
,,,,2,,33.2±0.3,
,,,,4,,33.4±0.1,
,,,,0,P-F1max,32.4,
,,,,1,,42.8±0.2,
,,,,2,,42.9±0.0,
,,,,4,,43.0±0.2,
,,dowel,,0,I-AUROC,74.0,
,,,,1,,68.6±5.6,
,,,,2,,69.6±6.2,
,,,,4,,73.9±3.6,
,,,,0,I-AUPR,91.1,
,,,,1,,89.6±2.5,
,,,,2,,89.9±2.8,
,,,,4,,91.0±0.8,
,,,,0,I-F1max,90.1,
,,,,1,,89.7±0.7,
,,,,2,,89.4±0.4,
,,,,4,,90.3±0.9,
,,,,0,P-AUROC,96.6,
,,,,1,,97.1±0.1,
,,,,2,,97.3±0.4,
,,,,4,,98.0±0.2,
,,,,0,P-AUPR,5.8,
,,,,1,,9.7±0.5,
,,,,2,,10.4±2.3,
,,,,4,,15.4±3.4,
,,,,0,P-F1max,11.9,
,,,,1,,14.3±0.4,
,,,,2,,15.0±2.9,
,,,,4,,21.1±3.4,
,,peach,,0,I-AUROC,86.5,
,,,,1,,88.4±2.1,
,,,,2,,90.1±1.2,
,,,,4,,90.0±0.9,
,,,,0,I-AUPR,96.4,
,,,,1,,97.0±0.5,
,,,,2,,97.5±0.3,
,,,,4,,97.5±0.2,
,,,,0,I-F1max,91.9,
,,,,1,,91.8±0.6,
,,,,2,,92.2±0.4,
,,,,4,,92.2±0.6,
,,,,0,P-AUROC,99.1,
,,,,1,,99.3±0.0,
,,,,2,,99.4±0.1,
,,,,4,,99.4±0.0,
,,,,0,P-AUPR,27.5,
,,,,1,,48.8±1.8,
,,,,2,,52.4±6.1,
,,,,4,,54.7±4.9,
,,,,0,P-F1max,37.4,
,,,,1,,48.7±2.0,
,,,,2,,51.3±4.8,
,,,,4,,53.2±3.2,
,,potato,,0,I-AUROC,70.8,
,,,,1,,76.4±2.1,
,,,,2,,77.0±0.5,
,,,,4,,78.8±1.2,
,,,,0,I-AUPR,90.0,
,,,,1,,92.1±0.3,
,,,,2,,92.0±0.2,
,,,,4,,92.9±0.6,
,,,,0,I-F1max,89.8,
,,,,1,,90.4±0.4,
,,,,2,,90.3±0.2,
,,,,4,,90.2±0.6,
,,,,0,P-AUROC,99.4,
,,,,1,,99.5±0.1,
,,,,2,,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,0,P-AUPR,29.9,
,,,,1,,41.5±5.0,
,,,,2,,43.3±2.1,
,,,,4,,44.7±1.9,
,,,,0,P-F1max,36.8,
,,,,1,,46.4±3.7,
,,,,2,,48.3±0.6,
,,,,4,,49.3±0.8,
,,mean,,0,I-AUROC,78.6,
,,,,1,,81.7±1.5,
,,,,2,,82.9±1.1,
,,,,4,,84.2±0.6,
,,,,0,I-AUPR,93.4,
,,,,1,,94.5±0.5,
,,,,2,,94.8±0.4,
,,,,4,,95.3±0.2,
,,,,0,I-F1max,89.3,
,,,,1,,91.0±0.3,
,,,,2,,91.2±0.2,
,,,,4,,91.3±0.3,
,,,,0,P-AUROC,97.2,
,,,,1,,97.7±0.0,
,,,,2,,97.8±0.0,
,,,,4,,98.0±0.0,
,,,,0,P-AUPR,31.4,
,,,,1,,40.7±0.6,
,,,,2,,42.3±1.1,
,,,,4,,44.5±0.3,
,,,,0,P-F1max,36.1,
,,,,1,,43.7±0.7,
,,,,2,,45.4±1.1,
,,,,4,,47.6±0.2,
16,DTD,Woven_001,,0,I-AUROC,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.8,
,,,,1,,99.8±0.0,
,,,,2,,99.8±0.0,
,,,,4,,99.8±0.0,
,,,,0,I-F1max,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,99.8±0.3,
,,,,0,P-AUROC,99.8,
,,,,1,,99.6±0.1,
,,,,2,,99.6±0.0,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,78.2,
,,,,1,,78.9±0.5,
,,,,2,,79.1±0.8,
,,,,4,,80.0±1.5,
,,,,0,P-F1max,71.7,
,,,,1,,74.1±0.2,
,,,,2,,74.0±0.5,
,,,,4,,74.6±1.2,
,,Woven_127,,0,I-AUROC,94.8,
,,,,1,,97.4±1.0,
,,,,2,,97.8±0.4,
,,,,4,,98.4±0.2,
,,,,0,I-AUPR,95.4,
,,,,1,,98.2±0.6,
,,,,2,,98.3±0.3,
,,,,4,,98.7±0.2,
,,,,0,I-F1max,88.4,
,,,,1,,95.6±1.3,
,,,,2,,96.6±0.3,
,,,,4,,96.8±0.5,
,,,,0,P-AUROC,94.5,
,,,,1,,93.2±0.5,
,,,,2,,94.1±0.7,
,,,,4,,94.7±1.2,
,,,,0,P-AUPR,54.0,
,,,,1,,57.6±1.9,
,,,,2,,61.7±1.5,
,,,,4,,62.6±2.5,
,,,,0,P-F1max,54.6,
,,,,1,,59.8±1.9,
,,,,2,,63.4±1.1,
,,,,4,,63.8±1.7,
,,Woven_104,,0,I-AUROC,98.9,
,,,,1,,98.2±0.4,
,,,,2,,99.0±0.2,
,,,,4,,99.1±0.0,
,,,,0,I-AUPR,99.7,
,,,,1,,99.6±0.1,
,,,,2,,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,0,I-F1max,98.1,
,,,,1,,97.1±0.3,
,,,,2,,98.3±0.6,
,,,,4,,97.7±0.3,
,,,,0,P-AUROC,95.2,
,,,,1,,94.8±0.6,
,,,,2,,95.7±0.4,
,,,,4,,95.9±0.1,
,,,,0,P-AUPR,67.6,
,,,,1,,67.6±0.8,
,,,,2,,69.8±0.5,
,,,,4,,70.1±0.2,
,,,,0,P-F1max,64.8,
,,,,1,,66.1±0.5,
,,,,2,,66.9±0.4,
,,,,4,,67.0±0.3,
,,Stratified_154,,0,I-AUROC,98.1,
,,,,1,,99.4±0.4,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.5,
,,,,1,,99.8±0.1,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,96.4,
,,,,1,,98.1±0.9,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.6,
,,,,1,,99.7±0.0,
,,,,2,,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,77.6,
,,,,1,,84.3±0.8,
,,,,2,,83.6±0.3,
,,,,4,,84.4±1.0,
,,,,0,P-F1max,68.9,
,,,,1,,74.6±1.2,
,,,,2,,74.1±0.2,
,,,,4,,75.7±1.1,
,,Blotchy_099,,0,I-AUROC,98.3,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.4,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,99.4,
,,,,1,,99.8±0.3,
,,,,2,,99.8±0.3,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.5,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,P-AUPR,79.7,
,,,,1,,92.1±0.1,
,,,,2,,92.1±0.0,
,,,,4,,92.1±0.0,
,,,,0,P-F1max,69.4,
,,,,1,,85.8±0.0,
,,,,2,,85.8±0.0,
,,,,4,,85.7±0.0,
,,Woven_068,,0,I-AUROC,97.0,
,,,,1,,96.5±1.0,
,,,,2,,96.9±0.5,
,,,,4,,96.9±0.5,
,,,,0,I-AUPR,98.3,
,,,,1,,98.2±0.6,
,,,,2,,98.4±0.2,
,,,,4,,98.4±0.3,
,,,,0,I-F1max,93.0,
,,,,1,,93.9±2.5,
,,,,2,,94.6±1.2,
,,,,4,,95.5±1.6,
,,,,0,P-AUROC,98.7,
,,,,1,,96.8±0.3,
,,,,2,,96.8±0.4,
,,,,4,,97.7±0.4,
,,,,0,P-AUPR,55.8,
,,,,1,,64.8±2.9,
,,,,2,,65.4±3.0,
,,,,4,,68.5±3.2,
,,,,0,P-F1max,53.4,
,,,,1,,60.4±2.7,
,,,,2,,61.2±2.9,
,,,,4,,64.4±2.7,
,,Woven_125,,0,I-AUROC,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.9,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,100.0,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.5,
,,,,1,,99.7±0.0,
,,,,2,,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,73.9,
,,,,1,,84.6±0.1,
,,,,2,,84.4±0.1,
,,,,4,,84.9±0.2,
,,,,0,P-F1max,66.4,
,,,,1,,76.8±0.0,
,,,,2,,76.7±0.2,
,,,,4,,77.4±0.3,
,,Marbled_078,,0,I-AUROC,99.1,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.7,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,98.1,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.2,
,,,,1,,99.6±0.0,
,,,,2,,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,0,P-AUPR,75.4,
,,,,1,,87.1±0.5,
,,,,2,,87.2±0.5,
,,,,4,,87.2±0.3,
,,,,0,P-F1max,67.5,
,,,,1,,80.4±0.6,
,,,,2,,80.6±0.4,
,,,,4,,80.5±0.3,
,,Perforated_037,,0,I-AUROC,93.7,
,,,,1,,95.1±1.0,
,,,,2,,96.1±0.4,
,,,,4,,96.5±0.2,
,,,,0,I-AUPR,98.4,
,,,,1,,98.8±0.2,
,,,,2,,99.0±0.1,
,,,,4,,99.1±0.0,
,,,,0,I-F1max,93.9,
,,,,1,,94.1±1.2,
,,,,2,,95.2±0.3,
,,,,4,,95.3±0.3,
,,,,0,P-AUROC,93.5,
,,,,1,,93.0±0.5,
,,,,2,,92.9±0.1,
,,,,4,,93.5±0.1,
,,,,0,P-AUPR,62.3,
,,,,1,,67.4±0.9,
,,,,2,,66.9±0.7,
,,,,4,,68.3±0.3,
,,,,0,P-F1max,61.7,
,,,,1,,65.1±0.5,
,,,,2,,64.7±0.1,
,,,,4,,65.4±0.3,
,,Mesh_114,,0,I-AUROC,85.6,
,,,,1,,90.0±0.4,
,,,,2,,90.1±0.6,
,,,,4,,90.8±1.3,
,,,,0,I-AUPR,94.2,
,,,,1,,96.2±0.2,
,,,,2,,96.2±0.2,
,,,,4,,96.5±0.4,
,,,,0,I-F1max,84.7,
,,,,1,,89.4±0.3,
,,,,2,,88.4±0.4,
,,,,4,,89.1±0.2,
,,,,0,P-AUROC,93.7,
,,,,1,,92.8±0.1,
,,,,2,,93.3±0.5,
,,,,4,,94.2±0.3,
,,,,0,P-AUPR,58.0,
,,,,1,,58.8±0.5,
,,,,2,,58.3±0.6,
,,,,4,,59.4±0.8,
,,,,0,P-F1max,58.1,
,,,,1,,59.5±0.5,
,,,,2,,59.0±0.4,
,,,,4,,60.0±0.5,
,,Fibrous_183,,0,I-AUROC,98.8,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,99.6,
,,,,1,,99.9±0.0,
,,,,2,,99.9±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,97.5,
,,,,1,,100.0±0.0,
,,,,2,,99.8±0.3,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,99.1,
,,,,1,,99.6±0.0,
,,,,2,,99.6±0.0,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,68.8,
,,,,1,,90.6±0.2,
,,,,2,,91.1±0.4,
,,,,4,,91.4±0.2,
,,,,0,P-F1max,60.7,
,,,,1,,84.1±0.2,
,,,,2,,84.5±0.4,
,,,,4,,84.8±0.2,
,,Matted_069,,0,I-AUROC,87.3,
,,,,1,,99.4±0.1,
,,,,2,,99.7±0.0,
,,,,4,,99.9±0.1,
,,,,0,I-AUPR,96.7,
,,,,1,,99.8±0.0,
,,,,2,,99.8±0.0,
,,,,4,,99.9±0.0,
,,,,0,I-F1max,91.2,
,,,,1,,98.3±0.8,
,,,,2,,99.2±0.3,
,,,,4,,99.8±0.3,
,,,,0,P-AUROC,99.5,
,,,,1,,99.5±0.1,
,,,,2,,99.6±0.1,
,,,,4,,99.7±0.0,
,,,,0,P-AUPR,73.6,
,,,,1,,88.9±0.4,
,,,,2,,89.5±0.3,
,,,,4,,89.8±0.2,
,,,,0,P-F1max,65.8,
,,,,1,,82.6±0.1,
,,,,2,,82.9±0.1,
,,,,4,,82.9±0.2,
,,mean,,0,I-AUROC,96.0,
,,,,1,,98.0±0.0,
,,,,2,,98.3±0.0,
,,,,4,,98.5±0.1,
,,,,0,I-AUPR,98.4,
,,,,1,,99.1±0.0,
,,,,2,,99.2±0.0,
,,,,4,,99.3±0.0,
,,,,0,I-F1max,95.1,
,,,,1,,97.2±0.1,
,,,,2,,97.7±0.1,
,,,,4,,97.8±0.1,
,,,,0,P-AUROC,97.7,
,,,,1,,97.4±0.0,
,,,,2,,97.6±0.0,
,,,,4,,97.8±0.1,
,,,,0,P-AUPR,68.7,
,,,,1,,76.9±0.1,
,,,,2,,77.4±0.2,
,,,,4,,78.2±0.2,
,,,,0,P-F1max,63.6,
,,,,1,,72.4±0.2,
,,,,2,,72.8±0.3,
,,,,4,,73.5±0.1,
17,MPDD,bracket_black,,0,I-AUROC,65.8,
,,,,1,,76.7±5.1,
,,,,2,,76.0±4.0,
,,,,4,,80.7±2.6,
,,,,0,I-AUPR,73.1,
,,,,1,,79.9±6.9,
,,,,2,,79.4±6.8,
,,,,4,,85.4±3.3,
,,,,0,I-F1max,77.9,
,,,,1,,81.5±2.8,
,,,,2,,80.0±0.8,
,,,,4,,81.5±0.5,
,,,,0,P-AUROC,96.4,
,,,,1,,97.7±0.3,
,,,,2,,97.7±0.3,
,,,,4,,98.1±0.0,
,,,,0,P-AUPR,15.8,
,,,,1,,8.6±2.2,
,,,,2,,10.8±4.1,
,,,,4,,15.1±1.7,
,,,,0,P-F1max,26.4,
,,,,1,,19.5±3.5,
,,,,2,,21.8±6.0,
,,,,4,,27.2±2.5,
,,bracket_brown,,0,I-AUROC,56.3,
,,,,1,,63.0±5.1,
,,,,2,,63.0±2.8,
,,,,4,,66.1±2.9,
,,,,0,I-AUPR,72.1,
,,,,1,,74.3±5.3,
,,,,2,,73.9±3.7,
,,,,4,,76.3±3.8,
,,,,0,I-F1max,80.3,
,,,,1,,80.3±0.0,
,,,,2,,80.1±0.3,
,,,,4,,81.2±0.3,
,,,,0,P-AUROC,92.6,
,,,,1,,93.0±0.4,
,,,,2,,93.7±0.2,
,,,,4,,94.4±0.2,
,,,,0,P-AUPR,2.9,
,,,,1,,3.2±0.2,
,,,,2,,3.7±0.1,
,,,,4,,4.5±0.3,
,,,,0,P-F1max,6.7,
,,,,1,,6.6±0.3,
,,,,2,,7.0±0.3,
,,,,4,,8.5±0.5,
,,bracket_white,,0,I-AUROC,61.4,
,,,,1,,82.6±5.7,
,,,,2,,79.4±3.9,
,,,,4,,83.3±4.8,
,,,,0,I-AUPR,54.7,
,,,,1,,78.7±9.8,
,,,,2,,76.2±8.3,
,,,,4,,79.6±8.9,
,,,,0,I-F1max,71.4,
,,,,1,,82.8±0.8,
,,,,2,,78.6±2.6,
,,,,4,,82.6±1.0,
,,,,0,P-AUROC,99.5,
,,,,1,,99.4±0.3,
,,,,2,,99.4±0.3,
,,,,4,,99.5±0.3,
,,,,0,P-AUPR,4.0,
,,,,1,,9.7±5.0,
,,,,2,,8.7±4.3,
,,,,4,,9.2±4.3,
,,,,0,P-F1max,9.1,
,,,,1,,17.4±6.7,
,,,,2,,17.9±7.5,
,,,,4,,19.1±7.1,
,,connector,,0,I-AUROC,71.4,
,,,,1,,83.5±7.6,
,,,,2,,89.8±3.2,
,,,,4,,93.0±0.9,
,,,,0,I-AUPR,53.3,
,,,,1,,67.2±13.0,
,,,,2,,79.4±6.3,
,,,,4,,86.4±3.0,
,,,,0,I-F1max,61.9,
,,,,1,,71.9±5.6,
,,,,2,,79.0±1.9,
,,,,4,,85.3±1.0,
,,,,0,P-AUROC,96.1,
,,,,1,,96.7±0.3,
,,,,2,,97.0±0.2,
,,,,4,,97.4±0.2,
,,,,0,P-AUPR,14.4,
,,,,1,,19.8±9.5,
,,,,2,,22.6±7.5,
,,,,4,,29.7±4.5,
,,,,0,P-F1max,20.5,
,,,,1,,24.5±6.9,
,,,,2,,27.8±4.2,
,,,,4,,32.8±2.5,
,,metal_plate,,0,I-AUROC,88.6,
,,,,1,,100.0±0.0,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,I-AUPR,94.8,
,,,,1,,99.8±0.0,
,,,,2,,99.8±0.0,
,,,,4,,99.8±0.0,
,,,,0,I-F1max,91.8,
,,,,1,,99.8±0.3,
,,,,2,,100.0±0.0,
,,,,4,,100.0±0.0,
,,,,0,P-AUROC,93.3,
,,,,1,,98.9±0.4,
,,,,2,,99.2±0.1,
,,,,4,,99.3±0.0,
,,,,0,P-AUPR,60.4,
,,,,1,,93.1±2.8,
,,,,2,,95.1±0.6,
,,,,4,,95.9±0.4,
,,,,0,P-F1max,61.5,
,,,,1,,85.7±2.9,
,,,,2,,87.6±0.8,
,,,,4,,89.0±0.6,
,,tubes,,0,I-AUROC,97.8,
,,,,1,,96.9±1.4,
,,,,2,,98.2±0.7,
,,,,4,,97.7±0.8,
,,,,0,I-AUPR,98.9,
,,,,1,,98.6±0.7,
,,,,2,,99.1±0.3,
,,,,4,,99.0±0.3,
,,,,0,I-F1max,94.8,
,,,,1,,95.4±2.3,
,,,,2,,96.6±0.9,
,,,,4,,96.0±1.3,
,,,,0,P-AUROC,97.8,
,,,,1,,98.8±0.1,
,,,,2,,98.9±0.3,
,,,,4,,98.9±0.1,
,,,,0,P-AUPR,54.6,
,,,,1,,66.5±2.0,
,,,,2,,69.0±3.1,
,,,,4,,70.2±1.8,
,,,,0,P-F1max,55.1,
,,,,1,,64.8±2.0,
,,,,2,,66.8±2.9,
,,,,4,,67.7±2.2,
,,mean,,0,I-AUROC,73.6,
,,,,1,,83.8±2.2,
,,,,2,,84.4±0.7,
,,,,4,,86.8±1.1,
,,,,0,I-AUPR,74.5,
,,,,1,,83.1±3.7,
,,,,2,,84.7±2.1,
,,,,4,,87.7±2.4,
,,,,0,I-F1max,79.7,
,,,,1,,85.3±1.3,
,,,,2,,85.7±0.7,
,,,,4,,87.8±0.0,
,,,,0,P-AUROC,95.9,
,,,,1,,97.4±0.2,
,,,,2,,97.7±0.0,
,,,,4,,97.9±0.1,
,,,,0,P-AUPR,25.3,
,,,,1,,33.5±2.5,
,,,,2,,35.0±0.7,
,,,,4,,37.4±1.1,
,,,,0,P-F1max,29.9,
,,,,1,,36.4±2.4,
,,,,2,,38.2±0.2,
,,,,4,,40.7±1.1,
18,Real-IAD,audiojack,,0,I-AUROC,63.5,
,,,,1,,72.9±0.7,
,,,,0,I-AUPR,48.2,
,,,,1,,62.8±1.7,
,,,,0,I-F1max,53.4,
,,,,1,,57.6±1.2,
,,,,0,P-AUROC,94.9,
,,,,1,,96.8±0.0,
,,,,0,P-AUPR,11.3,
,,,,1,,24.7±4.3,
,,,,0,P-F1max,20.9,
,,,,1,,32.0±4.7,
,,bottle_cap,,0,I-AUROC,66.2,
,,,,1,,80.2±0.5,
,,,,0,I-AUPR,63.1,
,,,,1,,77.8±0.6,
,,,,0,I-F1max,61.2,
,,,,1,,71.5±0.3,
,,,,0,P-AUROC,98.0,
,,,,1,,98.7±0.0,
,,,,0,P-AUPR,26.6,
,,,,1,,32.6±0.2,
,,,,0,P-F1max,36.8,
,,,,1,,39.2±0.0,
,,button_battery,,0,I-AUROC,70.6,
,,,,1,,75.1±0.6,
,,,,0,I-AUPR,78.0,
,,,,1,,82.4±0.4,
,,,,0,I-F1max,73.4,
,,,,1,,74.1±0.2,
,,,,0,P-AUROC,98.2,
,,,,1,,98.3±0.0,
,,,,0,P-AUPR,50.8,
,,,,1,,58.5±1.0,
,,,,0,P-F1max,54.2,
,,,,1,,57.8±0.7,
,,end_cap,,0,I-AUROC,66.1,
,,,,1,,75.1±2.2,
,,,,0,I-AUPR,70.9,
,,,,1,,81.3±1.6,
,,,,0,I-F1max,74.0,
,,,,1,,75.5±0.7,
,,,,0,P-AUROC,95.2,
,,,,1,,96.7±0.2,
,,,,0,P-AUPR,10.0,
,,,,1,,26.0±1.5,
,,,,0,P-F1max,18.2,
,,,,1,,33.7±1.4,
,,eraser,,0,I-AUROC,86.4,
,,,,1,,88.2±1.1,
,,,,0,I-AUPR,85.8,
,,,,1,,86.2±1.2,
,,,,0,I-F1max,75.9,
,,,,1,,75.2±1.6,
,,,,0,P-AUROC,99.4,
,,,,1,,99.5±0.0,
,,,,0,P-AUPR,37.2,
,,,,1,,50.6±0.1,
,,,,0,P-F1max,45.6,
,,,,1,,50.9±0.1,
,,fire_hood,,0,I-AUROC,80.0,
,,,,1,,87.0±0.3,
,,,,0,I-AUPR,70.6,
,,,,1,,79.0±0.4,
,,,,0,I-F1max,64.8,
,,,,1,,74.1±0.3,
,,,,0,P-AUROC,99.0,
,,,,1,,99.2±0.0,
,,,,0,P-AUPR,37.1,
,,,,1,,33.3±0.5,
,,,,0,P-F1max,42.8,
,,,,1,,41.6±0.2,
,,mint,,0,I-AUROC,66.4,
,,,,1,,70.8±0.4,
,,,,0,I-AUPR,65.7,
,,,,1,,70.1±0.1,
,,,,0,I-F1max,65.0,
,,,,1,,66.8±0.3,
,,,,0,P-AUROC,93.6,
,,,,1,,92.7±0.1,
,,,,0,P-AUPR,26.2,
,,,,1,,26.5±0.4,
,,,,0,P-F1max,38.6,
,,,,1,,37.6±0.3,
,,mounts,,0,I-AUROC,79.9,
,,,,1,,85.7±0.4,
,,,,0,I-AUPR,66.7,
,,,,1,,72.0±0.7,
,,,,0,I-F1max,67.5,
,,,,1,,73.8±0.6,
,,,,0,P-AUROC,97.9,
,,,,1,,98.4±0.0,
,,,,0,P-AUPR,39.0,
,,,,1,,37.0±0.4,
,,,,0,P-F1max,46.3,
,,,,1,,43.1±0.6,
,,pcb,,0,I-AUROC,61.9,
,,,,1,,73.7±1.5,
,,,,0,I-AUPR,73.0,
,,,,1,,83.2±0.9,
,,,,0,I-F1max,75.5,
,,,,1,,76.3±0.4,
,,,,0,P-AUROC,94.4,
,,,,1,,97.4±0.1,
,,,,0,P-AUPR,7.4,
,,,,1,,24.3±1.1,
,,,,0,P-F1max,13.5,
,,,,1,,32.0±1.3,
,,phone_battery,,0,I-AUROC,82.1,
,,,,1,,88.2±0.9,
,,,,0,I-AUPR,81.1,
,,,,1,,88.0±1.1,
,,,,0,I-F1max,70.7,
,,,,1,,78.7±1.5,
,,,,0,P-AUROC,76.1,
,,,,1,,99.2±0.0,
,,,,0,P-AUPR,23.3,
,,,,1,,59.5±1.2,
,,,,0,P-F1max,34.5,
,,,,1,,62.9±0.7,
,,plastic_nut,,0,I-AUROC,68.4,
,,,,1,,79.0±0.1,
,,,,0,I-AUPR,55.5,
,,,,1,,72.7±0.6,
,,,,0,I-F1max,54.7,
,,,,1,,64.0±0.3,
,,,,0,P-AUROC,96.1,
,,,,1,,97.6±0.0,
,,,,0,P-AUPR,33.3,
,,,,1,,41.9±0.2,
,,,,0,P-F1max,43.4,
,,,,1,,44.9±0.3,
,,plastic_plug,,0,I-AUROC,69.5,
,,,,1,,82.0±0.5,
,,,,0,I-AUPR,57.6,
,,,,1,,78.2±0.6,
,,,,0,I-F1max,60.5,
,,,,1,,68.2±1.0,
,,,,0,P-AUROC,96.3,
,,,,1,,97.2±0.3,
,,,,0,P-AUPR,23.0,
,,,,1,,26.9±0.8,
,,,,0,P-F1max,33.4,
,,,,1,,37.7±0.2,
,,porcelain_doll,,0,I-AUROC,77.9,
,,,,1,,92.5±0.3,
,,,,0,I-AUPR,60.7,
,,,,1,,88.3±0.7,
,,,,0,I-F1max,67.5,
,,,,1,,79.8±0.5,
,,,,0,P-AUROC,99.1,
,,,,1,,99.5±0.0,
,,,,0,P-AUPR,42.9,
,,,,1,,49.0±0.5,
,,,,0,P-F1max,44.9,
,,,,1,,49.4±0.3,
,,regulator,,0,I-AUROC,73.0,
,,,,1,,73.0±0.8,
,,,,0,I-AUPR,53.4,
,,,,1,,58.3±1.0,
,,,,0,I-F1max,53.7,
,,,,1,,53.8±1.1,
,,,,0,P-AUROC,92.1,
,,,,1,,96.0±0.2,
,,,,0,P-AUPR,16.2,
,,,,1,,10.5±1.2,
,,,,0,P-F1max,29.3,
,,,,1,,19.3±1.3,
,,rolled_strip_base,,0,I-AUROC,87.1,
,,,,1,,90.5±0.5,
,,,,0,I-AUPR,93.5,
,,,,1,,95.0±0.4,
,,,,0,I-F1max,85.7,
,,,,1,,88.0±0.4,
,,,,0,P-AUROC,98.6,
,,,,1,,99.4±0.0,
,,,,0,P-AUPR,35.2,
,,,,1,,34.1±0.4,
,,,,0,P-F1max,40.8,
,,,,1,,42.9±1.0,
,,sim_card_set,,0,I-AUROC,89.4,
,,,,1,,95.8±0.2,
,,,,0,I-AUPR,92.9,
,,,,1,,96.6±0.1,
,,,,0,I-F1max,84.6,
,,,,1,,90.6±0.3,
,,,,0,P-AUROC,99.5,
,,,,1,,99.7±0.0,
,,,,0,P-AUPR,58.8,
,,,,1,,58.4±0.6,
,,,,0,P-F1max,59.6,
,,,,1,,61.8±0.1,
,,switch,,0,I-AUROC,67.8,
,,,,1,,83.4±0.7,
,,,,0,I-AUPR,72.8,
,,,,1,,86.9±0.6,
,,,,0,I-F1max,70.5,
,,,,1,,76.4±0.6,
,,,,0,P-AUROC,84.6,
,,,,1,,93.8±0.0,
,,,,0,P-AUPR,11.8,
,,,,1,,34.1±0.9,
,,,,0,P-F1max,18.9,
,,,,1,,43.2±0.9,
,,tape,,0,I-AUROC,93.0,
,,,,1,,94.1±0.3,
,,,,0,I-AUPR,91.4,
,,,,1,,92.9±0.3,
,,,,0,I-F1max,82.8,
,,,,1,,84.7±0.6,
,,,,0,P-AUROC,97.0,
,,,,1,,98.9±0.0,
,,,,0,P-AUPR,40.5,
,,,,1,,45.5±0.2,
,,,,0,P-F1max,50.0,
,,,,1,,51.3±0.1,
,,terminalblock,,0,I-AUROC,76.8,
,,,,1,,84.6±0.7,
,,,,0,I-AUPR,81.8,
,,,,1,,88.1±0.6,
,,,,0,I-F1max,71.5,
,,,,1,,77.2±0.5,
,,,,0,P-AUROC,96.8,
,,,,1,,98.8±0.0,
,,,,0,P-AUPR,36.5,
,,,,1,,47.7±0.4,
,,,,0,P-F1max,44.2,
,,,,1,,52.1±0.6,
,,toothbrush,,0,I-AUROC,58.4,
,,,,1,,75.2±1.0,
,,,,0,I-AUPR,66.2,
,,,,1,,81.3±0.9,
,,,,0,I-F1max,69.9,
,,,,1,,71.6±0.2,
,,,,0,P-AUROC,91.1,
,,,,1,,93.6±0.3,
,,,,0,P-AUPR,11.1,
,,,,1,,23.3±1.3,
,,,,0,P-F1max,17.7,
,,,,1,,31.7±1.3,
,,toy,,0,I-AUROC,63.3,
,,,,1,,69.4±2.7,
,,,,0,I-AUPR,71.4,
,,,,1,,76.2±2.1,
,,,,0,I-F1max,73.5,
,,,,1,,75.4±0.9,
,,,,0,P-AUROC,81.9,
,,,,1,,84.1±0.4,
,,,,0,P-AUPR,9.6,
,,,,1,,12.7±0.8,
,,,,0,P-F1max,17.8,
,,,,1,,19.6±1.1,
,,toy_brick,,0,I-AUROC,69.3,
,,,,1,,70.6±0.5,
,,,,0,I-AUPR,61.0,
,,,,1,,64.3±1.2,
,,,,0,I-F1max,61.6,
,,,,1,,61.5±0.3,
,,,,0,P-AUROC,97.6,
,,,,1,,97.2±0.1,
,,,,0,P-AUPR,22.7,
,,,,1,,22.9±3.0,
,,,,0,P-F1max,29.8,
,,,,1,,29.0±2.7,
,,transistor1,,0,I-AUROC,71.3,
,,,,1,,73.8±1.3,
,,,,0,I-AUPR,75.5,
,,,,1,,77.9±2.2,
,,,,0,I-F1max,75.5,
,,,,1,,75.2±0.4,
,,,,0,P-AUROC,91.8,
,,,,1,,95.5±0.0,
,,,,0,P-AUPR,22.7,
,,,,1,,31.1±3.9,
,,,,0,P-F1max,32.3,
,,,,1,,38.0±3.8,
,,u_block,,0,I-AUROC,77.2,
,,,,1,,83.8±0.4,
,,,,0,I-AUPR,64.9,
,,,,1,,78.5±0.8,
,,,,0,I-F1max,62.8,
,,,,1,,68.2±0.8,
,,,,0,P-AUROC,98.6,
,,,,1,,99.0±0.0,
,,,,0,P-AUPR,33.9,
,,,,1,,49.7±1.3,
,,,,0,P-F1max,43.1,
,,,,1,,55.9±1.0,
,,usb,,0,I-AUROC,63.0,
,,,,1,,79.0±0.5,
,,,,0,I-AUPR,57.7,
,,,,1,,79.3±0.6,
,,,,0,I-F1max,65.0,
,,,,1,,70.5±0.7,
,,,,0,P-AUROC,93.2,
,,,,1,,96.6±0.1,
,,,,0,P-AUPR,5.1,
,,,,1,,23.9±0.6,
,,,,0,P-F1max,9.9,
,,,,1,,34.8±0.5,
,,usb_adaptor,,0,I-AUROC,72.8,
,,,,1,,83.4±0.2,
,,,,0,I-AUPR,62.2,
,,,,1,,78.9±0.2,
,,,,0,I-F1max,63.6,
,,,,1,,70.5±0.6,
,,,,0,P-AUROC,97.1,
,,,,1,,98.8±0.0,
,,,,0,P-AUPR,15.3,
,,,,1,,31.3±0.3,
,,,,0,P-F1max,25.3,
,,,,1,,36.4±0.4,
,,vcpill,,0,I-AUROC,80.2,
,,,,1,,85.1±0.4,
,,,,0,I-AUPR,75.6,
,,,,1,,83.7±0.8,
,,,,0,I-F1max,67.7,
,,,,1,,72.6±1.0,
,,,,0,P-AUROC,98.0,
,,,,1,,97.9±0.0,
,,,,0,P-AUPR,48.4,
,,,,1,,53.8±1.2,
,,,,0,P-F1max,53.0,
,,,,1,,60.3±1.2,
,,wooden_beads,,0,I-AUROC,82.6,
,,,,1,,88.3±0.3,
,,,,0,I-AUPR,79.7,
,,,,1,,88.3±0.2,
,,,,0,I-F1max,73.1,
,,,,1,,77.6±0.3,
,,,,0,P-AUROC,98.4,
,,,,1,,98.7±0.0,
,,,,0,P-AUPR,41.9,
,,,,1,,49.0±0.4,
,,,,0,P-F1max,46.2,
,,,,1,,53.7±0.3,
,,woodstick,,0,I-AUROC,75.6,
,,,,1,,79.7±0.6,
,,,,0,I-AUPR,55.9,
,,,,1,,65.7±0.9,
,,,,0,I-F1max,56.2,
,,,,1,,59.7±0.5,
,,,,0,P-AUROC,97.5,
,,,,1,,97.7±0.0,
,,,,0,P-AUPR,46.6,
,,,,1,,53.4±1.1,
,,,,0,P-F1max,52.2,
,,,,1,,55.0±0.9,
,,zipper,,0,I-AUROC,86.1,
,,,,1,,95.0±1.0,
,,,,0,I-AUPR,90.5,
,,,,1,,96.9±0.6,
,,,,0,I-F1max,86.2,
,,,,1,,90.8±1.3,
,,,,0,P-AUROC,95.5,
,,,,1,,97.4±0.2,
,,,,0,P-AUPR,22.3,
,,,,1,,26.4±0.9,
,,,,0,P-F1max,26.2,
,,,,1,,27.0±0.8,
,,mean,,0,I-AUROC,74.2,
,,,,1,,81.8±0.3,
,,,,0,I-AUPR,70.8,
,,,,1,,80.4±0.2,
,,,,0,I-F1max,68.9,
,,,,1,,73.3±0.2,
,,,,0,P-AUROC,94.9,
,,,,1,,97.1±0.0,
,,,,0,P-AUPR,28.2,
,,,,1,,36.6±0.1,
,,,,0,P-F1max,35.6,
,,,,1,,42.5±0.1,
19,,audiojack,,2,I-AUROC,74.7±1.1,
,,,,4,,75.7±0.6,
,,,,2,I-AUPR,66.2±0.9,
,,,,4,,67.6±1.6,
,,,,2,I-F1max,58.5±1.4,
,,,,4,,59.4±0.7,
,,,,2,P-AUROC,96.9±0.0,
,,,,4,,97.1±0.1,
,,,,2,P-AUPR,29.4±4.2,
,,,,4,,33.7±3.1,
,,,,2,P-F1max,36.8±4.3,
,,,,4,,41.2±3.2,
,,bottle_cap,,2,I-AUROC,80.5±0.6,
,,,,4,,81.6±0.2,
,,,,2,I-AUPR,77.8±0.8,
,,,,4,,79.1±0.4,
,,,,2,I-F1max,71.9±0.7,
,,,,4,,73.3±0.3,
,,,,2,P-AUROC,98.8±0.0,
,,,,4,,98.8±0.0,
,,,,2,P-AUPR,32.7±0.8,
,,,,4,,33.2±0.3,
,,,,2,P-F1max,39.2±0.6,
,,,,4,,39.3±0.2,
,,button_battery,,2,I-AUROC,76.3±1.0,
,,,,4,,76.8±0.3,
,,,,2,I-AUPR,83.6±0.6,
,,,,4,,83.9±0.4,
,,,,2,I-F1max,74.4±0.5,
,,,,4,,74.6±0.4,
,,,,2,P-AUROC,98.5±0.0,
,,,,4,,98.6±0.0,
,,,,2,P-AUPR,61.3±0.4,
,,,,4,,62.5±0.8,
,,,,2,P-F1max,60.1±0.4,
,,,,4,,60.8±0.7,
,,end_cap,,2,I-AUROC,77.3±0.4,
,,,,4,,79.6±0.5,
,,,,2,I-AUPR,83.0±0.1,
,,,,4,,84.6±0.4,
,,,,2,I-F1max,76.3±0.3,
,,,,4,,77.7±0.3,
,,,,2,P-AUROC,97.0±0.0,
,,,,4,,97.3±0.0,
,,,,2,P-AUPR,27.3±0.2,
,,,,4,,28.2±0.6,
,,,,2,P-F1max,34.5±0.5,
,,,,4,,34.9±0.4,
,,eraser,,2,I-AUROC,88.9±1.0,
,,,,4,,89.9±0.1,
,,,,2,I-AUPR,87.1±0.9,
,,,,4,,88.1±0.0,
,,,,2,I-F1max,76.2±1.3,
,,,,4,,78.1±0.2,
,,,,2,P-AUROC,99.5±0.0,
,,,,4,,99.6±0.0,
,,,,2,P-AUPR,49.9±0.0,
,,,,4,,49.9±0.4,
,,,,2,P-F1max,50.5±0.0,
,,,,4,,50.5±0.2,
,,fire_hood,,2,I-AUROC,87.4±0.3,
,,,,4,,87.6±0.2,
,,,,2,I-AUPR,79.5±0.3,
,,,,4,,79.9±0.3,
,,,,2,I-F1max,74.5±0.7,
,,,,4,,74.9±0.3,
,,,,2,P-AUROC,99.3±0.0,
,,,,4,,99.3±0.0,
,,,,2,P-AUPR,33.3±0.4,
,,,,4,,33.4±0.5,
,,,,2,P-F1max,41.4±0.2,
,,,,4,,41.4±0.4,
,,mint,,2,I-AUROC,71.9±0.4,
,,,,4,,72.9±0.1,
,,,,2,I-AUPR,71.5±0.8,
,,,,4,,73.1±0.5,
,,,,2,I-F1max,67.4±0.2,
,,,,4,,67.7±0.2,
,,,,2,P-AUROC,93.2±0.0,
,,,,4,,93.5±0.0,
,,,,2,P-AUPR,27.4±0.7,
,,,,4,,28.6±0.5,
,,,,2,P-F1max,38.0±0.5,
,,,,4,,38.3±0.3,
,,mounts,,2,I-AUROC,86.5±0.1,
,,,,4,,86.5±0.2,
,,,,2,I-AUPR,72.5±0.2,
,,,,4,,72.1±0.3,
,,,,2,I-F1max,74.5±0.3,
,,,,4,,75.1±0.3,
,,,,2,P-AUROC,98.5±0.0,
,,,,4,,98.6±0.0,
,,,,2,P-AUPR,37.1±0.4,
,,,,4,,36.6±0.8,
,,,,2,P-F1max,43.3±0.3,
,,,,4,,42.3±0.4,
,,pcb,,2,I-AUROC,76.1±0.8,
,,,,4,,76.5±1.1,
,,,,2,I-AUPR,85.0±0.6,
,,,,4,,85.4±0.6,
,,,,2,I-F1max,76.8±0.3,
,,,,4,,76.7±0.5,
,,,,2,P-AUROC,97.8±0.0,
,,,,4,,98.1±0.0,
,,,,2,P-AUPR,28.2±0.8,
,,,,4,,31.4±0.9,
,,,,2,P-F1max,35.5±1.0,
,,,,4,,38.1±1.0,
,,phone_battery,,2,I-AUROC,89.5±0.1,
,,,,4,,90.3±0.4,
,,,,2,I-AUPR,89.2±0.0,
,,,,4,,89.8±0.3,
,,,,2,I-F1max,79.6±0.1,
,,,,4,,81.0±0.6,
,,,,2,P-AUROC,99.3±0.0,
,,,,4,,99.3±0.0,
,,,,2,P-AUPR,61.9±0.4,
,,,,4,,62.9±0.4,
,,,,2,P-F1max,63.4±0.1,
,,,,4,,63.4±0.2,
,,plastic_nut,,2,I-AUROC,79.9±0.1,
,,,,4,,80.4±0.1,
,,,,2,I-AUPR,74.0±0.3,
,,,,4,,74.9±0.1,
,,,,2,I-F1max,65.3±0.2,
,,,,4,,65.2±0.3,
,,,,2,P-AUROC,97.8±0.0,
,,,,4,,97.9±0.0,
,,,,2,P-AUPR,42.0±0.1,
,,,,4,,41.7±0.2,
,,,,2,P-F1max,44.8±0.2,
,,,,4,,44.9±0.1,
,,plastic_plug,,2,I-AUROC,82.6±0.3,
,,,,4,,82.7±0.1,
,,,,2,I-AUPR,78.3±0.4,
,,,,4,,78.4±0.1,
,,,,2,I-F1max,67.7±0.5,
,,,,4,,68.4±0.4,
,,,,2,P-AUROC,97.4±0.1,
,,,,4,,97.4±0.1,
,,,,2,P-AUPR,28.1±0.1,
,,,,4,,28.1±0.1,
,,,,2,P-F1max,37.8±0.2,
,,,,4,,37.9±0.3,
,,porcelain_doll,,2,I-AUROC,92.9±0.1,
,,,,4,,92.9±0.2,
,,,,2,I-AUPR,89.0±0.2,
,,,,4,,88.7±0.3,
,,,,2,I-F1max,80.6±0.3,
,,,,4,,80.6±0.3,
,,,,2,P-AUROC,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,2,P-AUPR,49.2±0.2,
,,,,4,,49.2±0.3,
,,,,2,P-F1max,49.2±0.1,
,,,,4,,49.0±0.3,
,,regulator,,2,I-AUROC,74.1±0.8,
,,,,4,,75.6±0.4,
,,,,2,I-AUPR,60.6±1.9,
,,,,4,,63.5±2.1,
,,,,2,I-F1max,55.7±0.5,
,,,,4,,56.5±0.7,
,,,,2,P-AUROC,96.7±0.1,
,,,,4,,97.3±0.1,
,,,,2,P-AUPR,15.7±2.9,
,,,,4,,18.8±3.7,
,,,,2,P-F1max,25.2±4.0,
,,,,4,,29.1±4.6,
,,rolled_strip_base,,2,I-AUROC,92.4±1.1,
,,,,4,,93.8±1.1,
,,,,2,I-AUPR,95.8±0.8,
,,,,4,,96.4±0.9,
,,,,2,I-F1max,89.7±0.8,
,,,,4,,91.5±0.1,
,,,,2,P-AUROC,99.6±0.0,
,,,,4,,99.6±0.0,
,,,,2,P-AUPR,37.1±2.5,
,,,,4,,40.1±1.9,
,,,,2,P-F1max,44.8±2.6,
,,,,4,,47.3±1.8,
,,sim_card_set,,2,I-AUROC,96.2±0.2,
,,,,4,,96.4±0.2,
,,,,2,I-AUPR,96.9±0.1,
,,,,4,,97.0±0.2,
,,,,2,I-F1max,90.8±0.3,
,,,,4,,91.3±0.4,
,,,,2,P-AUROC,99.7±0.0,
,,,,4,,99.7±0.0,
,,,,2,P-AUPR,58.3±0.3,
,,,,4,,58.1±0.7,
,,,,2,P-F1max,61.6±0.0,
,,,,4,,61.3±0.3,
,,switch,,2,I-AUROC,85.9±0.6,
,,,,4,,87.6±0.5,
,,,,2,I-AUPR,89.2±0.6,
,,,,4,,90.7±0.5,
,,,,2,I-F1max,78.4±0.9,
,,,,4,,80.2±0.5,
,,,,2,P-AUROC,93.9±0.0,
,,,,4,,94.0±0.0,
,,,,2,P-AUPR,36.6±0.4,
,,,,4,,38.5±0.3,
,,,,2,P-F1max,45.9±0.2,
,,,,4,,47.6±0.4,
,,tape,,2,I-AUROC,94.5±0.2,
,,,,4,,94.9±0.1,
,,,,2,I-AUPR,93.4±0.2,
,,,,4,,93.9±0.3,
,,,,2,I-F1max,85.8±0.4,
,,,,4,,86.1±0.8,
,,,,2,P-AUROC,99.0±0.0,
,,,,4,,99.0±0.0,
,,,,2,P-AUPR,46.0±0.3,
,,,,4,,45.9±0.3,
,,,,2,P-F1max,51.2±0.1,
,,,,4,,51.1±0.2,
,,terminalblock,,2,I-AUROC,86.4±1.2,
,,,,4,,89.1±0.2,
,,,,2,I-AUPR,89.4±0.9,
,,,,4,,91.4±0.1,
,,,,2,I-F1max,78.6±0.8,
,,,,4,,81.2±0.5,
,,,,2,P-AUROC,98.9±0.0,
,,,,4,,99.1±0.0,
,,,,2,P-AUPR,49.2±0.9,
,,,,4,,50.2±0.7,
,,,,2,P-F1max,53.1±0.5,
,,,,4,,53.7±0.4,
,,toothbrush,,2,I-AUROC,76.2±0.6,
,,,,4,,77.6±0.4,
,,,,2,I-AUPR,82.1±0.4,
,,,,4,,83.2±0.1,
,,,,2,I-F1max,72.0±0.5,
,,,,4,,72.9±0.5,
,,,,2,P-AUROC,93.6±0.4,
,,,,4,,93.6±0.1,
,,,,2,P-AUPR,23.5±1.9,
,,,,4,,23.9±0.9,
,,,,2,P-F1max,32.3±2.0,
,,,,4,,33.0±1.1,
,,toy,,2,I-AUROC,68.7±3.7,
,,,,4,,70.4±2.6,
,,,,2,I-AUPR,75.7±2.8,
,,,,4,,78.2±1.8,
,,,,2,I-F1max,74.9±1.4,
,,,,4,,74.5±0.6,
,,,,2,P-AUROC,84.2±0.2,
,,,,4,,84.3±0.1,
,,,,2,P-AUPR,11.4±1.0,
,,,,4,,16.7±1.7,
,,,,2,P-F1max,17.8±1.1,
,,,,4,,24.1±1.8,
,,toy_brick,,2,I-AUROC,71.4±0.2,
,,,,4,,72.5±0.4,
,,,,2,I-AUPR,65.3±0.2,
,,,,4,,66.7±1.2,
,,,,2,I-F1max,61.7±0.2,
,,,,4,,62.6±0.4,
,,,,2,P-AUROC,97.4±0.1,
,,,,4,,97.5±0.0,
,,,,2,P-AUPR,23.6±0.3,
,,,,4,,26.4±2.3,
,,,,2,P-F1max,30.1±0.9,
,,,,4,,31.9±1.7,
,,transistor1,,2,I-AUROC,74.6±1.3,
,,,,4,,78.9±1.1,
,,,,2,I-AUPR,78.9±1.7,
,,,,4,,84.1±0.9,
,,,,2,I-F1max,75.2±0.2,
,,,,4,,76.5±0.5,
,,,,2,P-AUROC,95.4±0.2,
,,,,4,,95.5±0.1,
,,,,2,P-AUPR,32.1±2.6,
,,,,4,,37.2±0.7,
,,,,2,P-F1max,38.7±2.9,
,,,,4,,43.6±0.5,
,,u_block,,2,I-AUROC,84.3±0.3,
,,,,4,,85.0±0.3,
,,,,2,I-AUPR,79.2±0.4,
,,,,4,,80.8±0.4,
,,,,2,I-F1max,68.7±0.4,
,,,,4,,71.2±0.9,
,,,,2,P-AUROC,99.1±0.0,
,,,,4,,99.2±0.0,
,,,,2,P-AUPR,49.6±0.6,
,,,,4,,50.9±0.5,
,,,,2,P-F1max,55.9±0.5,
,,,,4,,56.7±0.2,
,,usb,,2,I-AUROC,81.4±0.3,
,,,,4,,83.2±0.1,
,,,,2,I-AUPR,82.1±0.5,
,,,,4,,84.0±0.2,
,,,,2,I-F1max,72.7±0.7,
,,,,4,,75.0±0.0,
,,,,2,P-AUROC,96.9±0.0,
,,,,4,,97.2±0.0,
,,,,2,P-AUPR,26.3±0.9,
,,,,4,,29.6±0.2,
,,,,2,P-F1max,37.1±0.7,
,,,,4,,39.7±0.1,
,,usb_adaptor,,2,I-AUROC,84.0±0.1,
,,,,4,,84.8±0.2,
,,,,2,I-AUPR,79.4±0.1,
,,,,4,,79.9±0.2,
,,,,2,I-F1max,71.5±0.4,
,,,,4,,72.4±0.5,
,,,,2,P-AUROC,98.9±0.0,
,,,,4,,98.9±0.0,
,,,,2,P-AUPR,31.9±0.2,
,,,,4,,32.0±0.4,
,,,,2,P-F1max,36.5±0.3,
,,,,4,,36.4±0.4,
,,vcpill,,2,I-AUROC,88.0±0.5,
,,,,4,,88.5±0.4,
,,,,2,I-AUPR,86.2±0.4,
,,,,4,,86.9±0.5,
,,,,2,I-F1max,74.9±0.7,
,,,,4,,76.0±0.7,
,,,,2,P-AUROC,98.0±0.0,
,,,,4,,98.0±0.0,
,,,,2,P-AUPR,54.3±0.7,
,,,,4,,54.8±0.6,
,,,,2,P-F1max,60.6±0.8,
,,,,4,,61.2±0.4,
,,wooden_beads,,2,I-AUROC,88.8±0.2,
,,,,4,,88.9±0.0,
,,,,2,I-AUPR,88.7±0.2,
,,,,4,,88.7±0.1,
,,,,2,I-F1max,78.4±0.3,
,,,,4,,78.4±0.1,
,,,,2,P-AUROC,98.7±0.0,
,,,,4,,98.7±0.0,
,,,,2,P-AUPR,48.7±0.2,
,,,,4,,48.4±0.1,
,,,,2,P-F1max,53.7±0.2,
,,,,4,,53.5±0.0,
,,woodstick,,2,I-AUROC,80.8±0.2,
,,,,4,,81.0±0.3,
,,,,2,I-AUPR,67.3±0.1,
,,,,4,,67.8±0.5,
,,,,2,I-F1max,61.4±0.2,
,,,,4,,61.5±0.9,
,,,,2,P-AUROC,97.9±0.0,
,,,,4,,97.9±0.0,
,,,,2,P-AUPR,54.6±0.3,
,,,,4,,55.3±0.2,
,,,,2,P-F1max,55.8±0.2,
,,,,4,,56.4±0.1,
,,zipper,,2,I-AUROC,96.2±0.4,
,,,,4,,97.0±0.0,
,,,,2,I-AUPR,97.6±0.3,
,,,,4,,98.1±0.0,
,,,,2,I-F1max,92.5±0.7,
,,,,4,,93.9±0.0,
,,,,2,P-AUROC,97.7±0.0,
,,,,4,,97.8±0.0,
,,,,2,P-AUPR,27.3±0.2,
,,,,4,,28.3±0.1,
,,,,2,P-F1max,27.8±0.3,
,,,,4,,29.4±0.2,
,,mean,,2,I-AUROC,82.9±0.2,
,,,,4,,83.9±0.2,
,,,,2,I-AUPR,81.5±0.1,
,,,,4,,82.6±0.0,
,,,,2,I-F1max,74.2±0.1,
,,,,4,,75.2±0.1,
,,,,2,P-AUROC,97.3±0.0,
,,,,4,,97.4±0.0,
,,,,2,P-AUPR,37.8±0.1,
,,,,4,,39.1±0.3,
,,,,2,P-F1max,43.4±0.2,
,,,,4,,44.6±0.3,
20,BTAD,01,,0,I-AUROC,96.1,
,,,,1,,97.8±0.5,
,,,,2,,97.9±0.2,
,,,,4,,97.2±0.9,
,,,,0,I-AUPR,98.6,
,,,,1,,99.2±0.2,
,,,,2,,99.1±0.0,
,,,,4,,99.0±0.3,
,,,,0,I-F1max,95.8,
,,,,1,,96.5±1.0,
,,,,2,,96.1±0.5,
,,,,4,,96.1±0.5,
,,,,0,P-AUROC,93.3,
,,,,1,,96.4±0.1,
,,,,2,,96.5±0.0,
,,,,4,,96.5±0.0,
,,,,0,P-AUPR,51.1,
,,,,1,,61.2±0.3,
,,,,2,,61.4±0.1,
,,,,4,,61.7±0.2,
,,,,0,P-F1max,54.0,
,,,,1,,60.3±0.5,
,,,,2,,60.3±0.2,
,,,,4,,60.4±0.2,
,,02,,0,I-AUROC,81.1,
,,,,1,,84.1±0.3,
,,,,2,,84.0±0.7,
,,,,4,,83.8±0.3,
,,,,0,I-AUPR,96.9,
,,,,1,,97.5±0.0,
,,,,2,,97.5±0.1,
,,,,4,,97.4±0.0,
,,,,0,I-F1max,93.2,
,,,,1,,93.7±0.0,
,,,,2,,93.5±0.0,
,,,,4,,93.6±0.2,
,,,,0,P-AUROC,93.4,
,,,,1,,96.3±0.1,
,,,,2,,96.3±0.1,
,,,,4,,96.3±0.0,
,,,,0,P-AUPR,60.5,
,,,,1,,71.8±0.4,
,,,,2,,71.6±0.2,
,,,,4,,71.8±0.1,
,,,,0,P-F1max,61.6,
,,,,1,,65.2±0.3,
,,,,2,,65.1±0.0,
,,,,4,,65.3±0.1,
,,03,,0,I-AUROC,95.9,
,,,,1,,98.2±0.8,
,,,,2,,98.5±0.1,
,,,,4,,98.8±0.1,
,,,,0,I-AUPR,81.0,
,,,,1,,90.7±2.9,
,,,,2,,91.2±0.5,
,,,,4,,92.6±0.3,
,,,,0,I-F1max,79.5,
,,,,1,,84.5±4.0,
,,,,2,,85.5±0.9,
,,,,4,,86.6±1.5,
,,,,0,P-AUROC,94.7,
,,,,1,,97.0±0.4,
,,,,2,,97.3±0.2,
,,,,4,,97.5±0.1,
,,,,0,P-AUPR,13.8,
,,,,1,,48.6±3.0,
,,,,2,,49.8±1.7,
,,,,4,,53.4±0.8,
,,,,0,P-F1max,23.4,
,,,,1,,50.6±2.0,
,,,,2,,51.0±1.1,
,,,,4,,53.2±0.7,
,,mean,,0,I-AUROC,91.0,
,,,,1,,93.4±0.0,
,,,,2,,93.4±0.2,
,,,,4,,93.3±0.3,
,,,,0,I-AUPR,92.2,
,,,,1,,95.8±0.9,
,,,,2,,95.9±0.1,
,,,,4,,96.4±0.1,
,,,,0,I-F1max,89.5,
,,,,1,,91.6±1.0,
,,,,2,,91.7±0.5,
,,,,4,,92.1±0.4,
,,,,0,P-AUROC,93.8,
,,,,1,,96.6±0.2,
,,,,2,,96.7±0.1,
,,,,4,,96.8±0.0,
,,,,0,P-AUPR,41.8,
,,,,1,,60.6±1.0,
,,,,2,,61.0±0.6,
,,,,4,,62.3±0.3,
,,,,0,P-F1max,46.3,
,,,,1,,58.7±0.7,
,,,,2,,58.8±0.4,
,,,,4,,59.6±0.2,
21,KSDD,electrical commutators,,0,I-AUROC,98.1,
,,,,1,,96.9±0.3,
,,,,2,,97.2±0.0,
,,,,4,,97.0±0.2,
,,,,0,I-AUPR,95.7,
,,,,1,,91.8±0.2,
,,,,2,,92.4±0.4,
,,,,4,,91.7±0.9,
,,,,0,I-F1max,92.3,
,,,,1,,89.6±0.5,
,,,,2,,89.4±0.9,
,,,,4,,88.6±1.7,
,,,,0,P-AUROC,98.1,
,,,,1,,98.2±0.1,
,,,,2,,98.1±0.1,
,,,,4,,98.0±0.1,
,,,,0,P-AUPR,58.3,
,,,,1,,57.8±1.2,
,,,,2,,57.5±1.1,
,,,,4,,56.4±1.4,
,,,,0,P-F1max,58.1,
,,,,1,,58.4±0.5,
,,,,2,,58.1±0.6,
,,,,4,,57.2±0.7,
22,Br35H,mean,,0,I-AUROC,94.8,
,,,,1,,93.7±2.4,
,,,,2,,94.0±1.7,
,,,,4,,93.7±2.0,
,,,,0,I-AUPR,95.1,
,,,,1,,92.1±3.1,
,,,,2,,92.2±2.5,
,,,,4,,91.8±2.9,
,,,,0,I-F1max,87.7,
,,,,1,,87.8±3.2,
,,,,2,,88.3±2.0,
,,,,4,,88.3±2.3,
,Covid,,,0,I-AUROC,86.5,
,,,,1,,91.8±2.5,
,,,,2,,94.9±0.9,
,,,,4,,95.8±0.9,
,,,,0,I-AUPR,54.4,
,,,,1,,78.8±4.6,
,,,,2,,83.6±1.9,
,,,,4,,85.8±1.2,
,,,,0,I-F1max,55.4,
,,,,1,,73.1±6.6,
,,,,2,,78.7±2.4,
,,,,4,,81.2±1.1,
,Kvasir,,,0,P-AUROC,82.1,
,,,,1,,83.3±0.5,
,,,,2,,83.5±0.8,
,,,,4,,83.0±0.5,
,,,,0,P-AUPR,45.3,
,,,,1,,49.2±3.8,
,,,,2,,49.0±3.4,
,,,,4,,47.5±2.2,
,,,,0,P-F1max,50.6,
,,,,1,,52.1±0.7,
,,,,2,,52.6±1.4,
,,,,4,,52.1±0.8,
,Endo,,,0,P-AUROC,86.5,
,,,,1,,86.5±1.2,
,,,,2,,86.6±1.1,
,,,,4,,85.8±0.7,
,,,,0,P-AUPR,52.0,
,,,,1,,52.4±4.7,
,,,,2,,53.1±4.2,
,,,,4,,52.2±3.1,
,,,,0,P-F1max,54.5,
,,,,1,,55.2±2.0,
,,,,2,,55.8±1.7,
,,,,4,,55.6±1.2,
```

### Datasets

This block is ordinary CSV; **no carry-forward encoding**. Counts are nominal benchmark statistics **reported by AdaptCLIP, Table 7**, not actual consumed auxiliary training counts. The paper does not identify the historical target reference split/pool. References or comparator target training must not be inferred solely from a nominal normal training split. Inherited current-code pool observations are separately labelled. Validation/calibration data are not specified.

```csv
dataset,role,split_or_subset,location,notes
MVTec AD,auxiliary-train,test normal and anomaly with masks,§4.1; §3 formulation; supplementary §6,Default supervised source for evaluating other datasets; actual consumed identifiers and counts not stated
VisA,auxiliary-train,test normal and anomaly with masks,§4.1; supplementary §6,Supervised source for MVTec evaluation; actual consumed identifiers and counts not stated
MVTec AD,train,nominal normal training split,Table 7; inherited current dataset-code observation,3629 nominal normal images; historical target reference pool not stated; original reader reported current code uses normal training references
VisA,train,nominal normal training split,Table 7; inherited current dataset-code observation,8659 nominal normal images; historical target reference pool not stated; original reader reported current code uses normal training references
MVTec AD,test,test split; 15 categories,Tables 1-2; 7; 13,467 normal; 1258 anomaly; target evaluation uses VisA-trained model
VisA,test,test split; 12 categories,Tables 1-2; 7; 14,962 normal; 1200 anomaly; target evaluation uses MVTec-trained model
BTAD,test,test split; 3 categories,Tables 1-2; 7; 20,451 normal; 290 anomaly
BTAD,train,nominal normal training split,Table 7; §3 formulation,1799 nominal normal images; historical reference pool and actual comparator training consumption not stated
MVTec 3D-AD,test,RGB images; 10 categories,Tables 1-2; 7; 15; Figure 11,249 normal; 948 anomaly; no demonstrated depth or point-cloud input
MVTec 3D-AD,train,nominal normal training split,Table 7; §3 formulation,2656 nominal normal images; historical target reference pool not stated
DTD-Synthetic,test,12 texture categories,Tables 1-2; 7; 16; Figure 12 source paths,357 normal; 947 anomaly; paper tables abbreviate DTD
DTD-Synthetic,train,nominal normal training split,Table 7; §3 formulation,1200 nominal normal images; historical target reference pool not stated
DTD-Synthetic,benchmark-built-from,DTD texture source with synthetic anomalies,Supplementary §6; Figure 12 source paths; reference [1] Aota et al. WACV 2023,Do not treat benchmark as ordinary texture classification; generation details not independently audited
KSDD,test,electrical commutators,Tables 1-2; 7; 21; reference [38] Tabernik et al. 2020,286 normal; 54 anomaly; paper does not name KSDD2
KSDD,train,nominal normal training split,Table 7; §3 formulation,857 nominal normal images; historical target reference pool not stated
MPDD,test,test split; 6 categories,Tables 1-2; 7; 17,176 normal; 282 anomaly; pose variation noted
MPDD,train,nominal normal training split,Table 7; §3 formulation,888 nominal normal images; historical target reference pool not stated
Real-IAD,test,test split; 30 categories,Tables 1-2; 7; 18-19,63256 normal; 51329 anomaly; distinguish later Real-IAD-Variety
Real-IAD,train,nominal normal training split,Table 7; inherited current dataset-code observation,36465 nominal normal images; historical target reference pool not stated; original reader reported current reference selection per view
Br35H,test,MRI brain image classification,Tables 1; 7; 22,1500 normal; 1500 anomaly; no pixel masks; nominal training normal count 0
Covid,test,X-ray chest image classification,Tables 1; 7; 22,1341 normal; 219 anomaly; no pixel masks; nominal training normal count 0
Kvasir,test,endoscopy pixel segmentation,§4.2 medical generalization; Tables 2; 7; 22,1000 anomaly images; no normal images; anomalous references; historical reference/query exclusion not stated; nominal training normal count 0
Endo,test,endoscopy pixel segmentation,§4.2 medical generalization; Tables 2; 7; 22,200 anomaly images; no normal images; anomalous references; historical reference/query exclusion not stated; nominal training normal count 0
```

### Authors’ open problems

This block is ordinary CSV; **no carry-forward encoding**. Statements are paraphrases. No explicit future-work statement was found; reader proposals in §12 are not inserted as author future work.

```csv
statement,location,kind
Obtaining large anomaly datasets is difficult because anomalies are scarce and medical privacy restricts collection,Introduction,unsolved-case
Target-specific models and fine-tuning limit flexible transfer to unseen objects and domains,Introduction; Related Work,unsolved-case
Handcrafted textual prompts and complicated token interactions make universal detectors harder to design,Abstract; Introduction,unsolved-case
Dense sliding-window CLIP processing carries computation and memory costs,Introduction; §4.2 efficiency discussion,unsolved-case
Joint visual and textual adaptation may overfit limited anomaly data without fine-grained text supervision,§4.4 alternating-learning discussion,unsolved-case
Residual features alone can lose visual-object context and degrade prediction or training,§4.4; Table 5 rows 5-6,unsolved-case
A performance gap remains relative to some full-shot anomaly detectors,§4.3; Table 4,unsolved-case
Abnormal images used as normal prompts can confuse normal and anomalous instances and lower performance,Conclusion limitation,stated-limitation
Tolerance of anomalous prompts relies on most reference pixels remaining normal,Conclusion limitation,stated-limitation
Diverse object poses can weaken the usefulness of normal image prompts,Supplementary §6,stated-limitation
Noisy images can reduce few-shot performance and some results are worse than zero-shot,Supplementary §6; Tables 21-22,stated-limitation
Medical datasets do not all provide both normal examples and pixel-level anomaly annotations,§4.1; Supplementary §6; Table 7,unsolved-case
```

## Audit log

**Scope.** Checked every HIGH item graded A or M, every MEDIUM item graded A or M, all listed errors, the named inventory text, the full paper and supplement, and every supplied page image. Existing correct material and the complete numerical appendix are retained. This is a correction pass, not a new independent grade or a reproduction.

### Items added or completed

| Inventory id | Note section | Addition/completion and paper location |
|---|---|---|
| 002 | §§2–3, 11 | Input/output adapter placement and avoidance of intermediate-layer learnable modifications as the paper design; inherited code qualification kept. Abstract; Introduction; Figure 2; §3.2. |
| 007 | §2 | Individual query/optional-reference inference without an unlabelled target batch/distribution; ACR batch-level and MuSc full-shot-test contrast. §2 Zero-Shot ADs. |
| 016 | §§9–10 | Paper does not identify a supplied checkpoint excluding both MVTec and VisA test supervision. §4.1; supplementary §§6–7. |
| 017 | §§4, 15 | Historical target reference split/pool explicitly not stated; unsupported pool assignments corrected in dataset extract. §3; §4.1; supplementary §§6–7. |
| 018 | §4 | Query exclusion, duplicate/near-duplicate screening, and shared-physical-object screening explicitly not stated. §§3–4; supplementary §§6–7. |
| 019 | §4 | Auxiliary identifiers/manifests, subsampling, and actual consumed training-image counts explicitly not stated; Table 7 counts remain nominal. §4.1; supplementary §§6–7. |
| 021 | §4 | Exact seeds, reference-resampling repetition counts, independently trained seed counts, and uncertainty coverage explicitly not stated. Tables 1–2, 9–22. |
| 023 | §4 | Same few-shot normal image prompts added to authors’ common-protocol claim, with baseline exceptions and no identifier-level verification. §4.1; supplementary §7.1. |
| 029 | §4 | Formal category and industrial/medical AVG weighting formulas explicitly not stated. Supplementary §8; Tables 1–2, 9–12. |
| 030 | §4 | AP versus trapezoidal AUPR and precise pixel pooling/aggregation explicitly not stated. §4.1; supplementary §8. |
| 033 | §4 | Confidence intervals, paired significance tests, bootstrap procedures, and statistical support for significance explicitly not stated. §§4.2–4.4. |
| 050 | §§4, 15 | DTD-Synthetic association with Aota, Tong, and Okatani, WACV 2023, reference [1]. §4.1; Figure 12 source paths; bibliography. |
| 051 | §§4, 15 | KSDD/electrical commutators linked to Tabernik et al. 2020, reference [38]; KSDD2 equivalence remains unsupported. Tables 7, 21; bibliography. |
| 059 | §3 | Both illustrative normal/damaged fixed prompt phrases. §3.1. |
| 066 | §§3–4 | Learned prompt matrices \(\theta_a,\theta_n\in\mathbb{R}^{r\times d}\), with \(r=12\). Equation 4; supplementary §7. |
| 072 | §3 | Authors’ multilayer advantage claim and single-layer equation simplification; no isolated quantitative layer ablation. §3.3. |
| 073 | §3 | Rotation/translation failure of same-position subtraction as alignment motivation. §3.3; Equation 5. |
| 081 | §3 | Hidden width 128, successive halving, and final width two apply to both segmentation head and global MLP. Supplementary §7. |
| 086 | §3 | Figure 3’s zero/few-shot switch and explicit few-shot default. Figure 3, PDF p.5. |
| 089 | §§3–4 | Optimizer, weight decay, learning-rate schedule, and gradient clipping explicitly not stated. Supplementary §7. |
| 091 | §§3–4 | Loss coefficients, Focal parameters, and detailed Dice implementation explicitly not stated. §3.4; supplementary §7. |
| 094 | §§3–4 | Two-/four-reference aggregation inside PQA explicitly not stated; inherited code pooling remains separate. §3.3; Figure 3; supplementary §7. |
| 095 | §§3–4 | Exact operation fusing four feature layers or predictions explicitly not stated. §3.3; supplementary §7. |
| 096 | §§3–4 | Prompt initialization, tokenization, and special-token handling explicitly not stated. §3.2; supplementary §7. |
| 097 | §§3–4 | Temperature, normalization, and projection conventions missing beyond printed formulas. Equations 1–5; supplementary §7. |
| 101 | §4 | WinCLIP+ multiscale memory, nearest-reference distance/similarity, and averaging with language scores. Supplementary §7.1. |
| 103 | §4 | AnomalyCLIP+ author extension and averaging learned-text zero-shot/reference-guided few-shot predictions. Supplementary §7.1. |
| 106 | §4 | Original AdaCLIP industrial-plus-medical auxiliary data and resulting transfer-comparison caveat; † retraining kept. Supplementary §7.1. |
| 123 | §7 | Reader-calculated timing increments 6.0 ms for ViT-L and 4.1 ms for ViT-B, without throughput inference. Table 3. |
| 125 | §§4, 7 | V100 memory capacity explicitly not stated alongside training wall time and peak memory. Supplementary §7; efficiency discussion. |
| 128 | §9 | Abstract’s future code **and model** release promise distinguished from later external listings. Abstract. |
| 129 | §§4, 9 | Code and weight licences explicitly not stated in the paper. Abstract; supplementary §7. |
| 130 | §§4, 9 | Dataset licences and redistribution terms explicitly not stated. Supplementary §6; Table 7; references. |
| 131 | §§4, 9–10 | CLIP-weight licences, exact pretraining-corpus provenance, and benchmark pretraining exposure explicitly missing. §3.1; supplementary §7. |
| 132 | §§4, 9 | Missing package/dependency versions, repository commit, checkpoint hashes, and downloadable file names. Abstract; supplementary §7. |
| 159 | §5 | One-shot VisA margins +4.4 I-AUROC/+14.1 P-AUPR percentage points, labelled reader calculations. Tables 1–2. |
| 160 | §5 | One-shot Real-IAD margins +3.6/+8.7 percentage points, labelled reader calculations. Tables 1–2. |
| 161 | §5 | Medical AUROC narrative/table conflict: claimed 6.3 versus table-derived 7.7; pixel 8.6 matches. §4.2; Tables 1–2. |
| 178 | §6 | Zero-shot ViT-L versus ViT-B I-AUROC gains +9.6 MVTec/+9.4 VisA; MVTec P-AUPR tie; resolution confound. Table 6. |
| 180 | §6 | Explicitly unablated alignment, multilayer fusion, head architecture, loss choices, fusion weights, prompt length, and input resolution, retaining other missing controls. §4.4; Tables 5–6; supplementary §7. |
| 197 | §8 | Leather P-AUPR 27.9 to 60.2±0.6 and reader-calculated +32.3-percentage-point mean gain. Table 13. |
| 198 | §8 | Carpet/leather zero-shot I-AUROC 100.0 saturation and implications for gain interpretation. Table 13. |
| 227 | §§5, 8 | Figure 1’s specific best-one-shot/across-12 claim and table counterexamples. Figure 1 caption; Tables 1–2. |
| 228 | §9 | Paper lacks file names/identifiers distinguishing its source-trained checkpoints; external directories not substituted for historical provenance. Abstract; §4.1; supplementary §§6–7. |
| 230 | §8 | Figure 4’s five datasets, query/GT/0-/1-/4-shot columns, and authors’ false-positive interpretation without measured FPR. Figure 4; §4.2. |
| 233 | §8 | Figure 7 spans all three BTAD categories with query/GT/0-/1-/4-shot columns. Figure 7 and source paths. LOW A item also completed. |
| 235 | §8 | Figure 9’s normal-looking/empty-overlay and thin-crack examples; source `defect` labels prevent asserting actual normality. Figure 9 and source paths. |
| 236 | §8 | Figure 10 spans all 12 VisA categories and specified columns. Figure 10 and source paths. LOW A item also completed. |
| 237 | §8 | Figure 11 spans all ten MVTec3D categories, RGB input, and specified columns. Figure 11 and source paths. |
| 238 | §8 | Figure 12 spans all 12 DTD texture categories and specified columns. Figure 12 and source paths. |
| 239 | §8 | Figure 13 anomalous Kvasir queries, GT, 0-/1-/4-shot maps, and anomalous-reference protocol. Figure 13; main §4.2. |
| 242 | §8 | Supplementary §9 all-91-category claim, eight industrial/two medical segmentation scope, Endo Figure 14, and actual coverage qualifications. Supplementary §9; Figures 8 and 14. |
| 244 | §§2, 8 | Authors’ spatial-alignment plus sparse-anomaly explanation for anomalous-reference results, without contamination guarantee. §4.2; Conclusion. |
| 247 | §8 | No controlled contaminated-pool, reference-defect-area, pose-mismatch, or selection-quality study. §§4.2–4.4; supplementary §§6–9. |
| 248 | §§2, 11 | No calibrated accept/reject decisions, conformal guarantees, controlled error rates, or severity/action policies. §§3–4; supplementary §8. |
| 249 | §11 | No autoregressive decoder, instruction SFT, RL/GRPO, reasoning traces, or generated explanations. Figure 2; §3.4; supplementary §7. |
| 250 | §11 | No reasoning accuracy, MMAD QA, explanation faithfulness, region-language accuracy, or human/judge explanation validation. §4.1; supplementary §8; experimental tables. |

### Errors corrected

| Old statement | Corrected statement | Paper location |
|---|---|---|
| Medical 6.3 I-AUROC improvement described as the zero-shot average subtraction | Table 1 subtraction is **7.7 percentage points**; §4.2’s **6.3** narrative claim is an unexplained conflict. Table 2’s **8.6** P-AUPR difference matches. | §4.2 medical generalization; Tables 1–2, PDF p.6 |
| Implementation references to supplementary §7.2 | Replaced with **supplementary §7**; comparator subsection is **§7.1**. | Supplementary Implementation Details, PDF pp.11–12 |
| Anomalous-reference use attributed to supplementary dataset discussion | Main **§4.2 medical-generalization discussion** supports anomalous-reference use; supplementary §6/Table 7 establish missing normal examples. | Main §4.2, PDF pp.6–7; supplementary §6/Table 7 |
| Score units called percentage points | Scores labelled **percentage-scale percentages**; arithmetic score differences labelled **percentage points**. | Tables 1–2 and 9–22; corrected §§5 and 15 |
| Dataset extract assigned nominal normal training splits as historical reference pools | Historical target reference pools explicitly **not stated**; nominal counts preserved, inherited code pool observations separately labelled. | §3 formulation; §4.1; supplementary §§6–7; Table 7 |

The performance extract remains complete. No conflicting printed uncertainty or unexplained ablation/headline difference was silently reconciled.

### Over-claims softened or explicitly bounded

- Input/output simplicity is identified as the **paper’s design claim**, with the inherited internal-attention code observation retained as unresolved historical correspondence. (Abstract; Figure 2; §3.2.)
- Best one-shot performance across all benchmarks is qualified by printed dataset counterexamples; aggregate superiority is not universal superiority. (Figure 1; Tables 1–2.)
- “Significantly” is not promoted to statistical significance without confidence intervals, paired tests, bootstrap procedures, or other specified tests. (§§4.2–4.4.)
- Spatial alignment/sparse anomalous references are the authors’ explanation, without a controlled contamination, defect-area, pose, or selection-quality guarantee. (§4.2; Conclusion.)
- Preserved original CLIP ability remains an architectural assertion without a retention evaluation. (Figure 1; Table 8.)
- Apparent normal KSDD examples remain **normal-looking**, because the source paths label the assets as defects. (Figure 9 and LaTeX paths.)
- Complete qualitative coverage remains an author claim with the MPDD omission and Endo duplication documented. (Supplementary §9; Figures 8 and 14.)
- Abstract release promises, inherited repository/weight listings, legal declarations, and issue reports are distinguished from successful loading, numerical reproduction, and fresh external verification. (Abstract; inherited evidence in §9.)
- Nominal dataset counts are not treated as consumed auxiliary training counts, exact manifests, or proof of historical reference pools. (Table 7; §4.1; supplementary §§6–7.)

### Inventory items rejected

| Inventory id | Rejected element | Reason and replacement evidence |
|---|---|---|
| 234 | Figure 8 covers all six MPDD categories | The figure and LaTeX asset paths show five distinct categories: metal-plate appears twice and bracket-white is absent. The corrected §8 records the actual coverage rather than adding the inventory’s unsupported all-six claim. Figure 8, PDF p.21; corresponding LaTeX image paths. |

No requested HIGH/MEDIUM A/M item was rejected wholesale; unsupported or ambiguous elements were recorded as missing, conflicting, or author claims at their paper locations. No new model result, significance claim, operational guarantee, or historical implementation detail was invented.

## Number check (Claude, 2026-10-19, tools/verify_numbers.py)
- §15 Table 13 MVTec toothbrush, AdaptCLIP zero-shot P-AUROC: 86.5 -> 87.7 (Table 13 row 'toothbrush & 86.4 & 92.5 & 95.1 && 87.7 & 13.5 & 22.9' in the LaTeX; PDF text line 1309 agrees).

## Leftover fixes (Claude, 2026-10-22; F-100)
Codex's final re-grade (regrade_adaptclip-2025_codex.md) flagged one new LOW error: §4 gave the KSDD reference's venue as
International Journal of Advanced Manufacturing Technology. Reference [38] in the LaTeX (bibitem jim2020ksdd) says
Journal of Intelligent Manufacturing 31(3):759-776, 2020. Corrected.
