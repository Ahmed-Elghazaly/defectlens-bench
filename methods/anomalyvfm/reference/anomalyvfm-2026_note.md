---
id: "anomalyvfm-2026"
type: "paper-note"
tier: 1
status: "accepted"
title: "AnomalyVFM - Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors"
authors: "Matic Fučka, Vitjan Zavrtanik, and Danijel Skočaj"
venue_year: "CVPR 2026"
arxiv: "2601.20524v2; revised 2026-04-09"
code: "https://github.com/MaticFuc/AnomalyVFM"
weights: "Released through Hugging Face and Google Drive; checked RADIO model card does not state a weight licence; released configuration differs from the paper"
code_licence: "Not stated; root LICENSE returns 404 and no licence file appears in the checked repository root"
regimes: "Z; few-shot target adaptation"
read_by: "Codex"
read_on: "2026-10-15"
pages_read: "1-19, all main text, references, and supplementary material; all 13 supplied figure/table pages inspected"
confidence: "High for extraction of printed evidence; limited for reproducibility because protocol details are missing, several source statements conflict, and no model was executed"
---

## 1. Summary

AnomalyVFM trains an image-only anomaly detector using generated normal/anomalous image pairs and automatically estimated masks. It adapts a pretrained transformer using low-rank attention adapters, a convolutional segmentation decoder, an image classifier, and a confidence-weighted segmentation loss. **Reported by AnomalyVFM, Table 2:** the RADIO model reaches **94.1 image AUROC** and **96.9 pixel AUROC**, averaged over nine industrial datasets, exceeding the strongest listed baseline averages by **3.3** and **0.9 percentage points**, respectively. Filtering generated examples and placing synthetic defects on foreground objects matter substantially more than the tested adapter alternatives. The paper challenges a CLIP-centered detector design, but does not establish universal superiority, calibrated decisions, reliable explanations, statistical significance, or freedom from foundation-model pretraining overlap. Its current public release explicitly changes the paper configuration, and the paper contains unresolved numerical and dataset-description discrepancies.

## 2. Problem and setting

**Source-reported setting, §§1–5:** detect whether an image is anomalous and localize anomalous pixels without normal or anomalous training images from the target object class. The detector receives a single image at inference and directly returns an image score and anomaly map. No text prompt, reference image, retrieval database, or unlabelled test batch is described as an inference input.

“Zero-shot” concerns access to **target-domain images during detector adaptation**. The method nevertheless uses substantial prior supervision:

- pretrained RADIO, DINOv2, or DINOv3;
- FLUX-generated normal and anomalous images;
- GPT-4o-generated object/background/anomaly vocabularies;
- IS-Net foreground segmentation;
- DINOv2 features for synthetic labels and filtering.

The generation process requires no supplied target photographs. This does not establish that the underlying pretrained models never encountered benchmark images or related categories.

**Few-shot extension, §5.5:** adapt the synthetic-pretrained model for another **50 iterations** using **1, 2, or 4 normal target samples**. This changes model parameters and is target adaptation; it is not merely calibration or reference-image lookup. How shots are sampled, whether counts are per category, and the adaptation objective are not specified.

**Motivation and controls:** the authors attribute earlier VFM underperformance to insufficient auxiliary-data diversity and shallow adaptation. Table 1 crosses auxiliary-data source with adaptation strategy for three backbones; Table 5 removes components; Supplementary Table 1 retrains five CLIP methods on synthetic data. These support the proposed mechanisms under the tested settings, without isolating every architectural or data-distribution difference.

- **Authors’ account of shallow adaptation (§1, p.2; §4, p.4):** earlier VFM approaches train a small output head, such as an MLP, with simple pixelwise losses while leaving internal visual representations essentially unchanged. The authors argue that this restricts learning transferable normal/anomalous appearance cues.
- **Few-shot architecture (§5.5, p.7):** the authors state that adapting the zero-shot detector to the few-shot setting requires no architecture changes.
- **SAA comparator (§2, p.3):** SAA combines GroundingDINO and SAM with handcrafted anomaly prompts to segment anomalies directly.

## 3. Method

### Synthetic auxiliary data: §3, Equations 1–2, Figures 2–3

1. **Generate a nominal image:** \(I=G(p)\), Equation 1, using FLUX unless otherwise stated.
2. **Choose a foreground location:** IS-Net supplies \(M_{fg}\); a positive foreground pixel is sampled as the center of rectangle \(R\).
3. **Choose rectangle dimensions:** sample width and height from the stated uniform distributions (independence is not specified in §3, Equation 2, p.3)
   \[
   w\sim U(w_{\min},w_{\max}),\qquad
   h\sim U(h_{\min},h_{\max}),
   \]
   Equation 2. Both ranges are **50–350 pixels** for generation at **1024×1024**.
4. **Inpaint an anomaly:** use an object-appropriate anomaly description, modifying \(R\) while retaining the rest of \(I\). The paper uses **RePaint-style iterative inpainting**, rather than a dedicated inpainting model.
5. **Estimate labels and reject failures:** extract DINOv2 features from \(I\) and \(I_a\); compute a spatial cosine-distance map \(M_d\); set \(D=\max M_d\); threshold the map to obtain mask \(M\). Accept a sample when \(D>T\), with default **\(T=0.3\)**.

The filtering rationale is that a failed defect generation should yield smaller feature changes. Feature change is therefore used as a proxy for successful anomaly generation, not a semantic guarantee.

**Prompt construction, transcribed as short fragments:** concatenate an object clause, view clause, and background clause.

| Component | Normal prompt | Anomalous prompt |
|---|---|---|
| Object clause | `A close-up photo of [Object] for industrial visual inspection.` | `A close-up photo of a [Anomaly] [Object] for industrial visual inspection.` |
| View clause | `Top-down view. Centered.` | `Top-down view. Centered.` |
| Background clause | `[Texture] background.` | `[Texture] background.` |

GPT-4o generates the vocabularies and object-conditioned anomaly descriptions. Its vocabulary-generation prompt and sampling configuration are absent. Supplementary §B says the authors manually removed object tags present in evaluation test sets, while retaining general anomaly and texture tags.

### Detector: §4, Figure 4

- Insert **rank-64 LoRA** adapters into the **query, value, and output projection** layers of each transformer block.
- Reshape final-block spatial tokens into a feature grid.
- Decode with **two sequential upsampling blocks**, each described as convolution, GroupNorm, ReLU, and bilinear upsampling.
- Predict anomaly map \(M_o\) and confidence map \(c\) with a final convolution.
- Feed backbone **CLS tokens** to a linear image-score predictor producing \(A_o\).
- Jointly train adapters, decoder, and score predictor.

For the default **RADIOv2.5 ViT-L/16**, input is **768×768** during training and evaluation. A **48×48 spatial patch grid** follows from the stated input and patch size; this is a reader derivation, not a separately reported tensor shape. Feature channel counts, CLS aggregation, decoder widths, mask interpolation, and exact output resolution are not specified in the paper.

### Losses: §4, Equations 3–4

Image classification uses focal loss. The segmentation base loss is

\[
\mathcal L_{\mathrm{base}}
=\mathcal L_1(M_o,M_{GT})
+5\,\mathcal L_{\mathrm{focal}}(M_o,M_{GT}).
\tag{3}
\]

The confidence-weighted loss is

\[
\mathcal L_{\mathrm{seg}}
=\mathcal L_{\mathrm{base}}\,C-0.1\log C,
\qquad C=1+\exp(c).
\tag{4}
\]

The full objective is \(\mathcal L_{\mathrm{seg}}+\mathcal L_{\mathrm{img}}\).

**Reader interpretation:** \(C>1\), so this is not a confidence probability or an unrestricted weight that suppresses noisy pixels below unit weight. Holding a positive local base loss \(\ell\) fixed gives the constrained optimum \(C=\max(1,0.1/\ell)\), with the boundary approached rather than attained by the exponential parameterization. It can emphasize low-error pixels relative to high-error pixels. The paper’s informal description of downweighting ambiguity should be understood in that relative sense. No calibration of \(c\), uncertainty benchmark, or downstream decision guarantee is reported.

**Training defaults, §5.2:** **500 iterations**, batch size **32**, **AdamW**, learning rate **\(10^{-4}\)**. The paper does not explain how these defaults were selected.

**Inference:** one forward pass returns \(M_o\) and \(A_o\). The image score is predicted from CLS features; the paper does not describe deriving it from the maximum map value.

- **Generator family (§3, p.3; §5.2, p.5):** FLUX, the default image generator, is described as based on flow matching.
- **Coupled annotation and acceptance (§3, p.4):** the distance map \(M_d\) is binarized using the same threshold \(T\) used to accept a sample when \(D=\max M_d>T\). Changing this threshold therefore changes both mask construction and sample filtering.
- **Generated examples (Figure 2, p.4):** the displayed normal/anomalous pairs and masks include tyres, bananas, onions, batteries, phones and watches.
- **Annotation details not stated (§3, pp.3–4):** the exact DINOv2 annotation checkpoint, extracted feature layers, feature-map resolution, and resizing procedure for the distance-derived masks are unspecified.

## 4. Data and protocol

### Evaluation and auxiliary-data roles

| Role | Datasets | What is stated |
|---|---|---|
| AnomalyVFM auxiliary training | Generated synthetic dataset | Default reported size: 10,000 images; normal/anomalous pairs and masks |
| Industrial evaluation | MVTec AD, VisA, BTAD, MPDD, Real-IAD, KSDD, KSDD2, DAGM, DTD-Synthetic | Nine datasets; image and pixel AUROC/F1-max |
| Medical image evaluation | HeadCT, BrainMRI, BR35H | Three datasets; image AUROC/F1-max |
| Medical pixel evaluation | ISIC, ClinicDB, ColonDB, Kvasir, Endo, TN3K | Six datasets; pixel AUROC/F1-max |
| Conventional auxiliary route | VisA test → MVTec AD evaluation; MVTec AD test → other evaluations | Stated collectively for recent auxiliary-trained methods and explicitly used in Table 1 |
| Few-shot target adaptation | Normal MVTec AD and VisA samples | 1/2/4 shots; 50 additional iterations |
| Validation/development/calibration | Not identified | No separate selection split or threshold-calibration protocol |

The collective baseline description should not be read as proof that **SAA or WinCLIP** were auxiliary-trained. Their individual settings are not documented here; §2 describes SAA as operating without training.

### Generated-dataset statistics

**Reported by AnomalyVFM, Supplementary Table 2 and §D:**

| Statistic | Printed value |
|---|---:|
| Images | 10,000 |
| Different objects | 100 |
| Different backgrounds | 50 |
| Different anomalies | 204 |
| Object/background combinations | 4,596 |
| Mean anomalous image area | 2.52% |
| Minimum anomalous image area | 0.28% |
| Maximum anomalous image area | 11.24% |

Supplementary §D contrasts this with **73 anomaly types** and **4.39% average anomalous image area** in MVTec AD. These are author-reported dataset descriptions, not independently recomputed dataset statistics.

**Reader count from the supplied LaTeX:** Supplementary Tables 4–5 contain **96 object rows**, comprising **50 A–L rows and 46 M–Z rows**, **445 object/anomaly associations**, and **198 distinct literal anomaly strings**. Table 6 contains **50 background tags**. The script counted text entries, not images. The differences from the reported **100 objects / 204 anomalies** are unresolved; distinct-string counting need not equal the authors’ intended anomaly taxonomy.

“10,000 images” is not disambiguated as normal images, anomalous images, pairs, or accepted examples after filtering. The default rejection rate is described as approximately **30%** in Supplementary §E; the number of attempted generations and final retained count are absent.

### Metrics and comparison conditions

The paper follows AdaCLIP’s evaluation convention and reports image/pixel **AUROC and F1-max**. It does not define within-dataset aggregation, threshold-search details, treatment of normal images in pixel metrics, or mask resizing. The cross-dataset “Average” rows are retained exactly as printed.

No paper results are reported for **AP, AUPRO, any AUPRO FPR limit, calibration, decision error control, explanation quality, or reasoning accuracy**. Current repository results include additional metrics, but they are not paper results and are excluded from the extracts below.

- **Few-shot configuration not stated (§5.5, p.7; Table 4):** the additional fine-tuning losses, trainable components, learning rate, and whether or how synthetic data are mixed with normal target samples are unspecified. The zero-shot defaults do not establish these few-shot settings.
- **Comparison controls not stated (§§5.1–5.5; Tables 2–4):** a common or matched backbone, input resolution and compute budget across comparators are not documented. Per-method exceptions to the collective auxiliary-training description are incompletely specified beyond explicit qualifiers such as AdaCLIP’s medical training; the paper also does not identify which comparator scores were rerun versus imported.
- **Aggregation not stated (§5.1; Tables 1–3):** category weighting within datasets and whether pixel metrics pool pixels across images or aggregate per-image values are unspecified, as is the full within-dataset aggregation convention.
- **Evaluation manifests not stated (§5.1, p.5):** complete evaluated image counts, dataset-version/subset manifests, and Real-IAD view and group handling are unspecified.
- **Evaluation preprocessing not stated (§§4–5.2):** beyond the stated square input resizing, image/mask resizing interpolation, image normalization, cropping and tiling rules, and anomaly-map postprocessing are unspecified. The decoder’s stated bilinear upsampling does not specify these evaluation transforms.
- **F1-max threshold protocol not stated (§5.1; Tables 2–4):** the data and procedure used to select the maximizing thresholds, and how selected thresholds would transfer to unseen deployment data, are unspecified.

## 5. Reported results

All performance numbers in this section are **reported by AnomalyVFM**, not measured by DefectLens. Values use the paper’s percentage scale. **I** means image level; **P** means pixel level. Within-dataset pooling/category averaging and run uncertainty are unspecified.

The headline comparison is against the **listed methods and their documented collective auxiliary-data route**, not an exhaustive contemporary leaderboard:

- Industrial nine-dataset mean: **94.1 I-AUROC** versus **90.8 Bayes-PFL**; **96.9 P-AUROC** versus **96.0 Bayes-PFL**.
- Industrial mean I-F1-max: **87.6**, slightly above AdaCLIP’s **87.5**.
- Industrial mean P-F1-max: **44.3**, below AdaCLIP’s **51.0**, FAPrompt’s **46.6**, and AnomalyCLIP’s **46.0**.
- Medical image-dataset mean: **94.0 I-AUROC**, below FAPrompt’s **95.0**.
- Medical pixel-dataset mean: **90.0 P-AUROC**, above AdaCLIP’s **88.8**; AdaCLIP additionally uses medical auxiliary training. AnomalyVFM’s **59.7 P-F1-max** remains below AdaCLIP’s **64.5**.

### Complete results-table appendix

The tables were extracted by splitting LaTeX tabular rows and cells with a script, then checked against page images. Printed annotations are retained even where inconsistent.

### Main Table 1 — backbone/data/adaptation controls

Scope: nine-industrial-dataset averages; conventional cross-dataset auxiliary training when SD is absent; generated data when SD is present. FA denotes the proposed adaptation strategy. Parentheses contain the **printed improvement annotation** over that backbone’s baseline.

| Backbone | SD | FA | I-AUROC | I-F1-max | P-AUROC | P-F1-max |
|---|---|---|---:|---:|---:|---:|
| DINOv2 | No | No | 83.0 | 78.9 | 80.4 | 23.9 |
| DINOv2 | Yes | No | 86.4 (+3.4) | 79.3 (+0.4) | 93.2 (+12.8) | 41.2 (+17.3) |
| DINOv2 | No | Yes | 89.3 (+6.3) | 82.7 (+3.7) | 82.5 (+2.1) | 27.1 (+3.2) |
| DINOv2 | Yes | Yes | 90.2 (+7.2) | 83.4 (+4.5) | 93.4 (+13.0) | 41.7 (+17.8) |
| DINOv3 | No | No | 85.3 | 80.1 | 88.0 | 32.5 |
| DINOv3 | Yes | No | 89.0 (+3.7) | 82.0 (+1.9) | 95.0 (+7.0) | 44.9 (+12.4) |
| DINOv3 | No | Yes | 90.5 (+5.2) | 83.9 (+3.8) | 90.2 (+2.2) | 39.3 (+7.3) |
| DINOv3 | Yes | Yes | 91.5 (+6.2) | 84.7 (+4.6) | 95.3 (+7.2) | 44.6 (+12.1) |
| RADIO | No | No | 89.1 | 83.9 | 84.9 | 30.8 |
| RADIO | Yes | No | 92.1 (+3.0) | 87.2 (+3.3) | 95.9 (+11.0) | 43.2 (+12.6) |
| RADIO | No | Yes | 93.0 (+3.9) | 88.9 (+5.0) | 95.2 (+10.3) | 42.8 (+12.0) |
| RADIO | Yes | Yes | 94.1 (+5.0) | 87.6 (+3.7) | 96.9 (+12.0) | 44.3 (+13.5) |

### Main Table 2 — industrial zero-shot comparisons

Each cell is **(AUROC, F1-max)**. AnomalyVFM uses synthetic auxiliary data and the default RADIO configuration; the baseline routes and missing settings are discussed in §4.

| Level | Dataset | SAA | WinCLIP | AnomalyCLIP | AdaCLIP | AACLIP | Bayes-PFL | FAPrompt | AnomalyVFM |
|---|---|---|---|---|---|---|---|---|---|
| I | MVTec AD | (63.5,87.4) | (91.8,92.9) | (91.6,92.7) | (89.2,90.6) | (90.5,90.4) | (92.3,93.1) | (91.1,92.2) | (94.9,94.1) |
| I | VisA | (67.1,75.9) | (78.1,80.7) | (82.0,80.4) | (85.8,83.1) | (84.6,78.8) | (87.0,84.1) | (82.8,81.3) | (93.6,90.1) |
| I | BTAD | (59.0,89.7) | (68.2,67.8) | (88.2,83.8) | (88.6,88.2) | (94.8,93.7) | (93.2,91.9) | (90.7,88.1) | (96.0,91.0) |
| I | MPDD | (42.7,73.9) | (61.4,77.5) | (77.5,80.4) | (76.0,82.5) | (75.1,79.8) | (81.2,83.5) | (76.6,80.4) | (85.5,87.8) |
| I | Real-IAD | (51.4,64.6) | (74.7,69.8) | (78.7,80.0) | (79.2,73.5) | (81.3,76.4) | (85.2,78.7) | (81.6,75.2) | (88.0,81.6) |
| I | KSDD | (68.6,37.6) | (93.3,79.0) | (84.5,71.1) | (97.1,90.7) | (69.3,57.1) | (88.2,56.0) | (81.3,71.1) | (92.5,69.7) |
| I | KSDD2 | (91.6,67.0) | (94.2,71.5) | (94.1,80.0) | (95.9,86.7) | (95.9,84.4) | (97.3,87.6) | (95.6,84.8) | (97.1,79.2) |
| I | DAGM | (87.1,88.8) | (91.8,87.6) | (97.7,90.1) | (99.1,97.5) | (93.2,79.4) | (97.7,95.7) | (97.3,89.3) | (99.6,95.8) |
| I | DTD-Synthetic | (94.4,93.5) | (95.1,94.1) | (93.9,93.6) | (95.5,94.7) | (90.4,92.8) | (95.1,95.1) | (95.9,94.7) | (99.4,99.0) |
| I | Average: nine industrial sets | (69.5,75.4) | (83.2,80.1) | (87.6,83.6) | (89.6,87.5) | (86.1,81.4) | (90.8,85.1) | (88.1,84.1) | (94.1,87.6) |
| P | MVTec AD | (75.5,38.1) | (88.7,43.4) | (91.1,39.1) | (88.7,43.4) | (91.4,46.4) | (91.8,49.0) | (90.8,39.3) | (92.7,45.2) |
| P | VisA | (76.5,31.6) | (95.5,37.7) | (95.5,28.3) | (95.5,37.7) | (94.8,30.2) | (95.6,34.3) | (95.6,27.6) | (96.2,31.2) |
| P | BTAD | (65.8,14.8) | (92.1,51.7) | (94.2,49.7) | (92.1,51.7) | (97.3,55.1) | (93.9,52.0) | (95.8,52.6) | (92.3,49.7) |
| P | MPDD | (81.7,18.9) | (96.1,34.9) | (96.5,34.2) | (96.1,32.8) | (96.7,30.0) | (97.8,35.0) | (95.5,31.9) | (97.0,38.1) |
| P | Real-IAD | (73.5,4.5) | (87.2,10.8) | (96.3,39.0) | (97.2,43.0) | (96.2,40.2) | (97.2,41.2) | (96.2,38.3) | (96.4,40.4) |
| P | KSDD | (78.8,6.6) | (97.7,54.5) | (90.6,42.5) | (97.7,54.5) | (87.1,28.0) | (96.5,6.6) | (93.1,47.2) | (99.0,10.1) |
| P | KSDD2 | (79.9,63.4) | (94.4,23.9) | (98.5,59.8) | (98.5,67.0) | (99.5,63.4) | (97.0,62.0) | (99.1,60.4) | (99.3,55.9) |
| P | DAGM | (91.5,57.5) | (91.5,57.5) | (95.6,58.9) | (91.5,57.5) | (96.2,53.3) | (95.9,49.8) | (98.6,60.2) | (99.4,61.3) |
| P | DTD-Synthetic | (97.9,71.6) | (97.9,71.6) | (97.9,62.2) | (97.9,71.6) | (95.8,59.6) | (98.4,65.2) | (98.1,61.9) | (99.4,66.5) |
| P | Average: nine industrial sets | (80.1,34.1) | (93.5,42.9) | (95.1,46.0) | (95.0,51.0) | (95.0,45.1) | (96.0,43.9) | (95.9,46.6) | (96.9,44.3) |

### Main Table 3 — medical zero-shot comparisons

Each cell is **(AUROC, F1-max)**. AdaCLIP additionally uses auxiliary medical datasets; the paper says the other methods do not.

| Level | Dataset | SAA | WinCLIP | AnomalyCLIP | AdaCLIP† | AACLIP | Bayes-PFL | FAPrompt | AnomalyVFM |
|---|---|---|---|---|---|---|---|---|---|
| I | HeadCT | (46.8,68.0) | (84.1,79.8) | (93.0,88.4) | (91.4,85.2) | (96.9,93.1) | (92.6,86.3) | (93.0,88.2) | (94.8,90.5) |
| I | BrainMRI | (34.4,76.7) | (89.9,86.9) | (90.0,86.5) | (94.8,91.2) | (80.2,91.5) | (95.2,94.4) | (95.5,93.2) | (92.9,92.5) |
| I | BR35H | (33.2,67.3) | (81.6,74.4) | (94.2,86.8) | (97.7,92.4) | (95.4,90.2) | (97.0,93.2) | (96.6,90.3) | (94.4,90.2) |
| I | Average: three image sets | (38.1,70.7) | (85.2,80.4) | (92.4,87.2) | (94.6,89.6) | (90.8,91.6) | (94.9,91.3) | (95.0,90.6) | (94.0,91.1) |
| P | ISIC | (83.8,74.2) | (83.3,64.1) | (89.4,71.6) | (89.3,71.4) | (94.6,80.4) | (92.3,76.8) | (90.1,72.0) | (90.8,74.4) |
| P | ClinicDB | (66.2,29.1) | (74.3,30.7) | (82.9,42.4) | (84.4,58.2) | (89.6,54.1) | (89.6,51.7) | (83.2,43.4) | (92.0,57.6) |
| P | ColonDB | (71.8,31.5) | (61.2,19.6) | (81.9,37.5) | (90.4,58.2) | (84.1,38.1) | (82.1,39.2) | (84.1,38.8) | (85.6,42.8) |
| P | Kvasir | (86.2,65.9) | (38.6,27.0) | (79.0,46.2) | (95.0,77.1) | (87.3,57.3) | (85.3,54.8) | (81.6,48.8) | (90.6,63.2) |
| P | Endo | (79.4,51.6) | (43.7,25.3) | (84.2,50.3) | (96.6,80.1) | (90.2,59.7) | (89.2,57.9) | (86.4,52.7) | (92.2,64.4) |
| P | TN3K | (66.8,32.6) | (67.2,30.0) | (81.4,47.8) | (77.2,41.9) | (80.5,43.0) | (85.4,42.4) | (84.4,49.2) | (89.0,55.6) |
| P | Average: six pixel sets | (75.7,47.5) | (61.4,32.8) | (83.1,49.3) | (88.8,64.5) | (87.7,55.4) | (87.3,53.8) | (85.0,50.8) | (90.0,59.7) |

### Main Table 4 — few-shot image AUROC

AnomalyVFM starts from synthetic pretraining and receives 50 target-normal adaptation iterations. Shot selection and baseline auxiliary pretraining are not specified.

| Method | MVTec AD 1-shot | MVTec AD 2-shot | MVTec AD 4-shot | VisA 1-shot | VisA 2-shot | VisA 4-shot |
|---|---:|---:|---:|---:|---:|---:|
| PatchCore | 83.4 | 86.3 | 88.8 | 79.9 | 81.6 | 85.3 |
| WinCLIP+ | 93.1 | 94.4 | 95.2 | 83.8 | 84.6 | 87.3 |
| PromptAD | 94.6 | 95.7 | 96.6 | 86.9 | 88.3 | 89.1 |
| INP-Former | 96.1 | 97.0 | 97.6 | 91.4 | **94.6** | **96.4** |
| AnomalyVFM | **97.2** | **97.9** | **98.2** | **93.8** | 94.2 | 94.5 |

### Main Table 5 — component ablations

Nine-industrial-dataset means. Ablation rows are **printed changes in percentage points** relative to the absolute default row.

| Group | Condition | I-AUROC | I-F1-max | P-AUROC | P-F1-max |
|---|---|---:|---:|---:|---:|
| Image generation | FLUX → QWEN-Image | −0.1 | +0.1 | −0.5 | −0.2 |
| Image generation | FLUX → WAN | −0.4 | −0.8 | −2.1 | −1.0 |
| Image generation | No filtering | −3.8 | −2.7 | −14.6 | −18.7 |
| Image generation | No foreground selection | −1.4 | −0.8 | −5.8 | −12.3 |
| Module | No confidence loss | −0.6 | −0.1 | −2.0 | −6.3 |
| Module | LoRA → AdaLN | −0.7 | −1.0 | −2.9 | −1.9 |
| Module | LoRA → VPT | −1.0 | +1.2 | −0.5 | +4.0 |
| Default | AnomalyVFM: absolute results | 94.1 | 87.6 | 96.9 | 44.3 |

### Main Table 6 — inference time

Average time for one sample on NVIDIA A100; authors state they follow EfficientAD’s timing protocol.

| Method | Inference time, ms |
|---|---:|
| Bayes-PFL | 208.5 |
| AdaCLIP | 82.4 |
| AnomalyVFM | **20.5** |

### Supplementary Table 1 — CLIP methods retrained with synthetic data

Nine-industrial-dataset averages. Parentheses retain printed change annotations; SD means the proposed synthetic dataset.

| Method | SD | I-AUROC | I-F1-max | P-AUROC | P-F1-max |
|---|---|---:|---:|---:|---:|
| AACLIP | No | 86.1 | 81.4 | 95.0 | 45.1 |
| AACLIP | Yes | 85.6 (−0.5) | 81.1 (−0.3) | 93.5 (−1.5) | 44.2 (−0.9) |
| AnomalyCLIP | No | 87.6 | 83.6 | 95.1 | 46.0 |
| AnomalyCLIP | Yes | 87.5 (−0.1) | 82.5 (−1.1) | 95.3 (+0.3) | 45.8 (−0.2) |
| FAPrompt | No | 88.1 | 84.1 | 95.9 | 46.6 |
| FAPrompt | Yes | 88.5 (+0.4) | 84.4 (+0.3) | 96.2 (+0.3) | 45.9 (−0.7) |
| AdaCLIP | No | 89.6 | 87.5 | 95.0 | 51.0 |
| AdaCLIP | Yes | 87.1 (−2.5) | 84.9 (−2.6) | 92.9 (−2.1) | 47.9 (−3.1) |
| Bayes-PFL | No | 90.8 | 85.1 | 96.0 | 43.9 |
| Bayes-PFL | Yes | 91.2 (+0.4) | 85.6 (+0.5) | 96.1 (+0.1) | 43.8 (−0.1) |

### Supplementary Table 3 — additional ablations

Nine-industrial-dataset means; changes are percentage points relative to the default RADIO ViT-L, LoRA rank 64, Q/V/output-projection configuration.

| Group | Condition | I-AUROC | I-F1-max | P-AUROC | P-F1-max |
|---|---|---:|---:|---:|---:|
| Module | ViT-L → ViT-B | −1.8 | −1.9 | −1.2 | −2.5 |
| Module | ViT-L → ViT-H | −0.6 | −0.4 | −0.8 | −2.3 |
| Module | LoRA rank 64 → 32 | −0.3 | 0.0 | −0.3 | +0.4 |
| Module | LoRA rank 64 → 128 | 0.0 | +0.1 | −0.3 | −0.2 |
| Module | LoRA: QKV and projection | −0.1 | +0.2 | −0.2 | −0.2 |
| Module | LoRA: all normalization layers | −0.1 | −0.4 | −0.4 | −1.1 |
| Module | LoRA: all linear layers | −0.3 | −1.3 | −0.1 | −0.5 |
| Default | LoRA: QV and projection; absolute | 94.1 | 87.6 | 96.9 | 44.3 |

- **Medical comparator qualification (reported by AnomalyVFM, Table 3, p.6; §5.4, p.7):** the six-dataset mean P-AUROC advantage over AdaCLIP is **1.2 percentage points**; AdaCLIP additionally uses auxiliary medical training. Among comparators without auxiliary medical training, **AACLIP** has the strongest mean P-AUROC, **87.7%**, versus AnomalyVFM’s **90.0%**. Their **2.3-point** difference is reader arithmetic on the printed table cells, not a separately reported result.

## 6. Ablations and insights

**What matters most under the tested nine-industrial-dataset protocol:**

- **Filtering:** removing it costs **3.8 I-AUROC / 14.6 P-AUROC points**, Table 5. This is the largest reported component effect.
- **Foreground placement:** removing it costs **1.4 / 5.8 points**. The center is foreground-constrained; full containment of the sampled rectangle is not specified.
- **Confidence loss:** removing it costs **0.6 / 2.0 AUROC points**, and **6.3 P-F1-max points**.
- **Adapter choice:** LoRA has the best AUROC among the tested adapters, but VPT improves **I-F1-max by 1.2** and **P-F1-max by 4.0 points**. There is no metric-independent winner.
- **Synthetic data versus adaptation:** Table 1 suggests synthetic data is especially influential for localization, while internal adaptation also strongly improves image detection. The FA comparison bundles the proposed strategy; it does not cleanly isolate LoRA from every decoder/loss difference.
- **CLIP controls:** Supplementary Table 1 shows mixed or negative transfer from synthetic data. This supports method-dependent benefits; it does not prove that all VLMs are immune to auxiliary-data diversity limitations.
- **Scale:** Supplementary §E tests up to 100 object tags and 10,000 images. Further gains are a hypothesis, not a demonstrated scaling law.
- **Capacity:** ViT-L beats the tested B/H alternatives under this setup. The explanation that larger datasets would favor ViT-H remains a hypothesis.

### Every-figure audit

Plot values below are **approximate reader readings from 300-dpi PDF crops**, not exact tabulated results. They are not included as exact values in §15.

| Figure / PDF page | What is shown; axes and units | What it shows that the text does not |
|---|---|---|
| Main Figure 1 / p1 | P-AUROC horizontally; I-AUROC vertically; conventional baselines and three adapted VFMs | The backbone/data/adaptation trajectories are visually distinct; better image and pixel ranking need not move together. Exact supporting backbone numbers are in Table 1. |
| Main Figure 2 / p4 | Generated normal images, anomalous counterparts, and binary masks | Defects vary greatly in extent and visibility; masks can be sparse and irregular rather than the rectangular inpainting region. No quantitative realism or annotation validation is provided. |
| Main Figure 3 / p4 | Normal egg image → foreground mask → rectangle → altered image → mask | The foreground mask, inpainting rectangle, and final defect mask are different objects; \(R\) is not itself the final label. |
| Main Figure 4 / p5 | Transformer architecture and two output branches | Q/V/output projections receive adapters while K is unchanged in the default diagram; spatial tokens and CLS information serve different outputs. The illustrated score is an example, not an evaluated operating point. |
| Main Figure 5 / p7 | Twelve image examples; Bayes-PFL, AdaCLIP, AnomalyVFM heatmaps; ground truth | Selected AnomalyVFM maps concentrate responses better in several examples, but remain spatially diffuse in places. The text identifies small defects in columns 4/5, larger ones in 2/3/10, and medical cases in 9/12. No representative sampling or shared color normalization is established. |
| Supplementary Figure 1 / p13 | Generated normal/anomalous pairs and masks for remote/vegetable examples | Nonempty masks can survive even when an intended defect is visually unclear; filtering does not eliminate failed generation. These are synthesis failures, not a quantified detector failure study. |
| Supplementary Figure 2 / p14 | Anomalous image area (%) horizontally; density vertically | The synthetic-mask area distribution is strongly concentrated near small areas, with a long right tail. Histogram bins/density are not a per-class quality audit. |
| Supplementary Figure 3 / p15 | Filtering threshold versus I-AUROC, P-AUROC, rejection percentage | Pixel performance is much more threshold-sensitive than image performance; stricter filtering eventually hurts despite removing more examples. Approximate values are below. |
| Supplementary Figure 4 / p16 | Object-tag count versus image/pixel AUROC | Gains are uneven: the pixel increase around 40→60 tags is especially large. The plot contains no error bars or evidence beyond 100 tags. |
| Supplementary Figure 5 / p16 | Training-image count versus image/pixel AUROC | Pixel performance changes more than image performance across the tested sizes. Unequal numerical steps are displayed at regularly spaced x positions, so the drawing is not a linear scaling curve. |
| Supplementary Figure 6 / p16 | Twelve additional images, AnomalyVFM heatmaps, and ground truth | Extra examples cover textures, objects, and medical images; some responses extend outside annotated regions. There is no baseline row, normal-case false-positive panel, or quantitative representativeness analysis. |

**Supplementary Figure 3: approximate crop-checked readings.** Scope: reported industrial ablation setting.

| \(T\) | I-AUROC ≈ | P-AUROC ≈ | Rejection % ≈ |
|---:|---:|---:|---:|
| 0.15 | 93.8 | 94.8 | 3 |
| 0.20 | 94.0 | 95.2 | 14 |
| 0.25 | 94.0 | 96.4 | 22 |
| 0.30 | 94.1 | 96.9 | 28 |
| 0.35 | 93.9 | 96.2 | 35 |
| 0.40 | 93.7 | 93.7 | 40 |
| 0.45 | 93.4 | 92.9 | 45 |

The plotted default rejection is roughly 28%; the text rounds it to approximately 30%. This is not evidence of a contradiction.

**Supplementary Figures 4–5: approximate crop-checked readings.**

| Variable | Value | I-AUROC ≈ | P-AUROC ≈ |
|---|---:|---:|---:|
| Object tags | 20 | 93.2 | 95.3 |
| Object tags | 40 | 93.5 | 95.6 |
| Object tags | 60 | 93.8 | 96.5 |
| Object tags | 80 | 94.0 | 96.6 |
| Object tags | 100 | 94.1 | 96.9 |
| Images | 100 | 93.3 | 93.0 |
| Images | 500 | 93.6 | 95.2 |
| Images | 1,000 | 93.9 | 96.2 |
| Images | 10,000 | 94.1 | 96.9 |

### Bold/best-claim checks and source conflicts

**Reader arithmetic below is a consistency check on printed numbers, not a new experimental result.**

- Table 2 supports AnomalyVFM’s best **average AUROC**, not best performance on every dataset or metric. KSDD I-AUROC is **92.5 versus AdaCLIP 97.1**; KSDD2 is **97.1 versus Bayes-PFL 97.3**.
- Localization weaknesses remain: BTAD P-AUROC is **92.3 versus AACLIP 97.3**; Real-IAD **96.4 versus 97.2**; MPDD **97.0 versus Bayes-PFL 97.8**; KSDD2 **99.3 versus AACLIP 99.5**.
- KSDD combines **99.0 P-AUROC** with **10.1 P-F1-max**. The paper does not investigate this particularly important discrepancy.
- Table 4’s bold winners are supported: AnomalyVFM wins all three MVTec AD shot settings and VisA 1-shot; INP-Former wins VisA 2/4-shot.
- Table 1: DINOv2 FA I-F1-max prints **+3.7**, although \(82.7-78.9=3.8\).
- Table 1: DINOv3 FA P-F1-max prints **+7.3**, although \(39.3-32.5=6.8\).
- Table 1: DINOv3 SD+FA P-AUROC prints **+7.2**, although \(95.3-88.0=7.3\).
- Table 1: RADIO SD P-F1-max prints **+12.6**, although \(43.2-30.8=12.4\).
- Supplementary Table 1: AnomalyCLIP P-AUROC prints **+0.3**, although \(95.3-95.1=0.2\).
- Supplementary §E says ViT-H loses **1.2 P-AUROC points**; Supplementary Table 3 prints **−0.8**. Both are retained as conflicting.
- Supplementary §E says rank 128 leaves image metrics unchanged, whereas its table gives **+0.1 I-F1-max**.
- §5.3 reports average backbone improvements of **6.1 I-AUROC / 10.7 P-AUROC points**. Arithmetic using the displayed absolute rows gives approximately **6.1 / 10.8**; the printed pixel improvement annotations contain the discrepancy above.
- “Significant” is the authors’ wording; no statistical test, confidence interval, or repeated-run uncertainty establishes statistical significance.
- “Any pretrained VFM” is broader than the evidence: three transformer backbone families are tested. General applicability to arbitrary architectures is not demonstrated.
- “Close to full-shot methods” in §5.4 lacks a full-shot comparison table or matched protocol.

- **No-adaptation control (§5.3, pp.5–6; Table 1):** the no-FA condition trains a simple decoder while leaving the backbone’s internal representations unchanged.
- **Whole-image foreground control (§6, p.8; Table 5):** removing foreground selection means setting \(M_{fg}\) to the whole image, allowing the sampled inpainting rectangle to fall on background. The authors attribute the deterioration to training the detector to attend to background anomalies as well as object anomalies; this is their explanation of the ablation.
- **Authors’ interpretation of the VLM controls (Supplementary §C, p.14; Supplementary Table 1, p.13):** the small, mixed or negative changes after synthetic-data retraining are interpreted as evidence that VLMs are less constrained by auxiliary-data diversity than VFMs. This interpretation is limited to the tested methods and settings.
- **Qualitative comparison claim (§5.4; Figure 5, p.7):** the authors describe AnomalyVFM’s maps as sharper than Bayes-PFL’s and successful in some cases where AdaCLIP fails. This concerns selected examples, without a quantitative sharpness or failure-rate evaluation.
- **All-linear adaptation hypothesis (Supplementary §E, p.15; Supplementary Table 3):** the authors assume that the deterioration with adapters in all linear layers arises because information passes only locally instead of globally. No validating information-flow analysis is presented.
- **Object-diversity comparison (Supplementary §E, p.14; Supplementary Figure 4, p.16):** the authors describe training with **20 synthetic object tags** as performing similarly to training AnomalyVFM on MVTec AD, which they describe as containing **15 object classes**. This is their qualitative similarity claim; no statistical equivalence test is reported.
- **Image-count stopping rationale (Supplementary §E, p.14; Supplementary Figure 5):** scaling beyond the **10,000 images** reported in Supplementary Table 2 was not tested because the authors wanted to keep training-set size comparable to related methods. Further improvement from scaling remains a hypothesis.

## 7. Compute and efficiency

**Reported by AnomalyVFM, §6 / Table 6 / Supplementary §A:**

- Detector training: approximately **2 hours on one A100**.
- Synthetic generation: approximately **one day on an A100**, described as a reusable one-time investment.
- Default model: **345.8 million total parameters**, **35.4 million trainable**.
- Mean single-image inference: **20.5 ms** on A100, compared with **82.4 ms AdaCLIP** and **208.5 ms Bayes-PFL**.

GPU memory, A100 memory capacity, numerical precision, software versions, inference resolution by baseline, warm-up count, synchronization, preprocessing inclusion, and timing sample count are not given. No financial cost is reported. None of these timings was reproduced here.

- **Generation amortization (Supplementary §A, p.13):** the authors describe generation as a one-time investment because the same synthetic dataset can be reused across VFMs. They also state that generating fewer images can shorten this bottleneck, referring to the image-count ablation; generation times for each smaller condition are not reported.

## 8. Limitations and failure cases

**Stated by the authors:**

- Synthetic generation dominates preparation time.
- Image filtering and mask estimation remain imperfect; normal-looking generations can pass.
- The tested image generators failed to produce sufficiently realistic medical training images.
- More/better object tags, more images, improved realism/labels, and detector-assisted filtering remain future work.
- RGB-D via monocular depth and use as a few-/full-shot backbone are proposed extensions.

**Reader observations, with evidence:**

- High AUROC does not ensure useful segmentation thresholds: KSDD’s Table 2 P-F1-max is very low.
- Some baseline advantages remain substantial, particularly on BTAD localization and medical subsets.
- A foreground-centered rectangle does not establish suitability for background, logical, relational, or nonlocal defects.
- The vocabulary contains conditions such as rancidity, flickering, or loose mechanisms that may not be verifiable from a single photograph. No semantic validity audit measures this.
- No calibrated accept/reject policy, explanation, causal diagnosis, severity policy, or action recommendation is evaluated.
- No systematic industrial detector failure taxonomy is supplied; qualitative panels are selected examples.

- **Surviving generation failures (Supplementary §B and Supplementary Figure 1, p.13):** the illustrated examples include a remote control, cabbage, potato and onion. The authors present them as images without successful anomalies that nevertheless survive filtering; no frequency of such accepted failures is quantified.
- **Deployment evidence not stated (§§4–6; Tables 2–4):** deployment thresholds, controlled false-alarm guarantees, conformal calibration, operational error rates and field-validation results are absent. The learned loss-confidence map and reported F1-max scores do not supply this evidence.

## 9. Reproducibility

**Primary reading source:** supplied comment-stripped LaTeX, marked **2601.20524v2**, cross-checked with the supplied PDF text and page images. The [arXiv record](https://arxiv.org/abs/2601.20524v2) identifies the April 9 revision and CVPR acceptance. Local PDF: :codex-file-citation{path="/Users/ahmed/Downloads/Defect Detection/research/literature/pdf/2601.20524.pdf" purpose="source"}.

**Release audit, checked 2026-10-15:**

- Official code is linked through the [project page](https://maticfuc.github.io/anomaly_vfm/).
- The [raw README](https://raw.githubusercontent.com/MaticFuc/AnomalyVFM/main/README.md) says released settings differ from the paper. It describes FLUX.1-krea-dev/DINOv3 generation, different backbone resolutions, and changed training schedules. It lists checkpoints and dataset downloads; these were not executed.
- Checked repository HEAD: [`4da96b493a0b12e4e380fa5bf6573c126342855c`](https://github.com/MaticFuc/AnomalyVFM/commit/4da96b493a0b12e4e380fa5bf6573c126342855c). This is a release-audit identifier, **not a demonstrated paper-reproduction commit**.
- Root `LICENSE` returns 404; the checked root listing contains no licence file. Code licence remains **not stated**, rather than inferred from dataset or upstream licences.
- The [RADIO weight card](https://huggingface.co/MaticFuc/anomalyvfm_radio) is accessible and advertises weights; its checked card does not state a weight licence. Weight files were not downloaded or validated.
- The [synthetic dataset card](https://huggingface.co/datasets/MaticFuc/AnomalyVFM_Synthetic_Dataset) labels its licence **MIT** and reports **93.8 GB** total size. This is card metadata, not verification of generator/backbone rights or paper-version identity. No dataset was downloaded.

**Current source differs materially:** checked [train.py](https://raw.githubusercontent.com/MaticFuc/AnomalyVFM/main/train.py) defaults to **DoRA**, **200 iterations**, **seed 12**, four accumulation steps, and a mean-kernel size of five. It clips sigmoid mask predictions to **[0.1,0.9]** in the L1 term and instantiates **one** upsampling block. It also performs periodic test evaluation by default; that does not itself prove test-set selection. The [decoder source](https://raw.githubusercontent.com/MaticFuc/AnomalyVFM/main/decoder.py) uses an upsampling layer without explicitly requesting bilinear mode. These observations must not be retroactively substituted for the paper’s stated LoRA/two-block protocol.

### Known issues and author answers

- **[#2, opened 2026-05-29](https://github.com/MaticFuc/AnomalyVFM/issues/2):** a user reports misalignment between some generated anomalous images and masks, while other examples align. They ask whether corruption or intended labeling explains it. API inspection found no comments. **User-reported; not independently verified.**
- **[#1, opened 2026-04-10; author reply 2026-04-20](https://github.com/MaticFuc/AnomalyVFM/issues/1):** the author says TorchHub/Hugging Face loading and uploads were added, except DINOv3 at that time. The issue was closed. This supports release availability, not reproduction accuracy.
- **[#3, opened 2026-07-22](https://github.com/MaticFuc/AnomalyVFM/issues/3):** asks the authors to verify imported leaderboard records. No comments were listed. Its “verified” wording is not independent numerical reproduction evidence.
- No OpenReview discussion was supplied; none was used.

**Verification performed:** read-only source parsing, table extraction, arithmetic checks, vocabulary counts, visual inspection, high-resolution plot crops, and official release/issue checks. **Not performed:** installation, checkpoint/data download, inference, training, benchmark reproduction, licence legal analysis, or an independent inventory-grade pass. No repository files or git state were changed.

- **Paper-to-artifact identity not stated (§§3–6; Supplementary §§A–G):** the paper does not pin an immutable code commit, checkpoint hash or dataset hash that ties released artifacts to its exact reported experiments. A release commit or externally listed file hash alone does not establish this correspondence.
- **External documentation recheck, 2026-10-16:** the [official README](https://raw.githubusercontent.com/MaticFuc/AnomalyVFM/main/README.md) supplies instructions for synthetic-data generation, detector training, evaluation and checkpoint downloads. These instructions were inspected without executing them; their presence does not establish successful reproduction.
- **External weight-metadata recheck, 2026-10-16:** the [RADIO file page](https://huggingface.co/MaticFuc/anomalyvfm_radio/blob/main/model.safetensors) lists **model.safetensors** at **1.42 GB**. This is listing metadata; the weights were neither downloaded nor tested.
- **External dataset-metadata recheck, 2026-10-16:** the [dataset file listing](https://huggingface.co/datasets/MaticFuc/AnomalyVFM_Synthetic_Dataset/tree/main) identifies **dataset.zip** itself as **93.8 GB** and labels the repository licence **MIT**. The archive was not downloaded; metadata does not verify its contents or identity with the paper’s training data.
- **Separate paper and website licences, externally checked 2026-10-16:** the [arXiv record](https://arxiv.org/abs/2601.20524v2) links the paper to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the [project-page footer](https://maticfuc.github.io/anomaly_vfm/) declares **CC BY-SA 4.0** for the website. These declarations do not establish licences for the detector code or trained weights.

## 10. Leakage and overlap risks for us

| Data/model relationship | Paper evidence | DefectLens implication |
|---|---|---|
| Main AnomalyVFM auxiliary adaptation | Synthetic images only, §§3/5 | No declared direct adaptation on benchmark photographs; foundation-model exposure remains unknown |
| Conventional auxiliary-trained baselines | VisA test for MVTec AD; MVTec AD test for other targets, §5.1 | Track checkpoint-specific source datasets; using a MVTec-trained checkpoint on MVTec-derived reasoning images would contaminate evaluation |
| MVTec AD, VisA | Evaluation; also conventional auxiliary sources; few-shot normal adaptation | Distinguish zero-shot, target-adapted, and source-trained checkpoints |
| MPDD, BTAD, DTD-Synthetic, DAGM, KSDD2, Real-IAD | Evaluation datasets | No declared direct training for default AnomalyVFM; no image-level pretraining overlap audit |
| KSDD | Additional evaluation dataset | Same uncertainty; keep its poor P-F1-max visible |
| MVTec AD 2, MVTec LOCO AD | Not evaluated or audited in the paper | No supported performance or non-overlap claim |
| MMAD, VisA-D&R, MMR-AD | Not used or audited | Their source-image relationships require our own lineage checks |
| IS-Net and DINOv2 filtering | Pretrained external models, §3 | Their training provenance must be audited before synthetic labels are treated as leakage-safe |
| GPT-4o / FLUX / RADIO / DINO pretraining | Exact corpora and benchmark overlap not specified | Generated data is not automatically independent of benchmark source data |
| Object-tag exclusion | Manual review asserted, Supplementary §B | A lexical exclusion policy does not establish semantic category disjointness or image deduplication |

**Specific semantic-overlap concern:** the supplied object vocabulary includes **smooth ceramic tile, stone tile, smooth wood plank, plywood, fabric**, and related materials. These require comparison with target-category manifests; the authors’ tag-exclusion statement is not proof of semantic separation. Background tags deliberately retain concepts such as **tile**. No synonym audit, exclusion list, duplicate search, source-group identifiers, or generator memorization analysis is reported.

- **Reader inference from the real-auxiliary protocol (§§5.1, 5.3):** a checkpoint trained on MVTec AD test images cannot support independent evaluation on those same images or their derivatives. The same restriction applies to a checkpoint trained on VisA test images when evaluating those VisA images or derivatives. Record the source dataset for each checkpoint; this warning concerns the real-auxiliary training route and does not assert such direct training for the default synthetic-only AnomalyVFM.

## 11. Facts that matter for our plan

### Requested plan questions

| Question | Verdict and paper location |
|---|---|
| (a) Auxiliary data / exact zero-/few-shot protocol | **Confirms** synthetic-only default detector adaptation and single-image inference, §§3–5. **Confirms** conventional cross-dataset test-split auxiliary training and 50-iteration normal-target adaptation, §§5.1/5.5. **Not stated:** exact splits/counts, shot selection, and few-shot objective. |
| (b) Architecture / ablations | **Confirms** internal Q/V/projection LoRA, decoder, separate image head, confidence loss, §4. Tables 1/5 and Supplementary Table 3 show effects; filtering and foreground placement dominate tested component removals. |
| (c) Headline results / fairness | **Confirms** headline average AUROC gains, Table 2. **Contradicts** universal per-dataset or per-metric superiority. Comparisons are not established as matched in resolution, auxiliary information, tuning, or compute. No MLLM comparison table. |
| (d) Reasoning / SFT / RL | **Not stated / not evaluated.** GPT-4o generates tag lists; there is no anomaly-reasoning model, SFT/RL pipeline, explanation evaluation, grounding metric, or validated judge. |
| (e) Leakage | **Confirms** manual object-tag screening and synthetic adaptation, Supplementary §B. **Does not establish** pretraining/source-image independence or safety on derived reasoning datasets. |
| (f) Release / licences / compute | **Confirms** reported A100 timings and parameter counts, §6. Official artifacts exist as of the external check; current code differs from the paper and code/weight licences remain unresolved. See §9. |
| (g) Gaps / future work | **Confirms** unresolved label/realism/filtering issues, medical generation failures, and proposed depth/few-/full-shot extensions, §7 and Supplementary §§A/B/E. |

**Abstract-card audit:** the backbone and synthetic-data/adaptation idea are supported. The card’s “datasets: none” is incomplete: the paper evaluates **nine industrial and nine medical datasets**. The **94.1 / +3.3** claim applies to the **nine-industrial-dataset image-AUROC average**, not medical averages or every dataset. “Vision-only” describes detector operation; it does not establish language-free upstream pretraining.

### Stated / not-stated checklist

- **Stated:** generated auxiliary data and conventional baseline source route (§§3, 5.1–5.3).
- **Stated:** single-image zero-shot inputs and direct score/map outputs (§4).
- **Stated:** 1/2/4 normal shots and 50 adaptation iterations (§5.5); **not stated:** selection and objective.
- **Stated:** 1024² generation, RADIO 768² input, rectangle ranges, \(T\), LoRA rank, losses, optimizer/batch/iterations (§§3–5).
- **Stated:** AUROC/F1-max at image/pixel levels (§5.1); **not stated:** precise aggregation and threshold conventions.
- **Not stated:** paper seeds, run count, variance, statistical tests, and independent tuning data (checked §§5–6, all result tables, Supplementary §E).
- **Stated:** A100 time and parameter summaries (§6); **not stated:** memory/precision and detailed timing controls.
- **Not stated in paper:** code/weight/data licences and a reproducible release commit; current external evidence is separately recorded in §9.

### Exhaustive missing-details register

Each line concerns the **paper**, unless it explicitly concerns a release.

- not stated: complete pretraining corpora and benchmark-image exposure for all foundation models (checked: §§2–5; Supplementary A–G).
- not stated: upstream dataset provenance and licences inherited by generators, backbones, and foreground/filtering models (checked: §§2–5; references; Supplementary A–G).
- not stated: exact FLUX variant/checkpoint used for paper experiments (checked: §§3, 5.2, 6; Supplementary A/E).
- not stated: generation steps, guidance, scheduler, RePaint schedule, and per-example generation seeds (checked: §3; Supplementary G).
- not stated: GPT-4o version, vocabulary-generation instructions, sampling parameters, and generated-list revision history (checked: §3; Supplementary B/G).
- not stated: selection data or search process for the normal/anomalous prompt templates (checked: §3; Supplementary B/G).
- not stated: sampling probabilities over objects, anomalies, backgrounds, or combinations (checked: §3; Supplementary D/G).
- not stated: exact removed object tags, synonym rules, reviewers, or exclusion audit records (checked: Supplementary B/G; Tables S4–S6).
- not stated: why 100 object tags and 50 backgrounds were chosen beyond the initially generated list (checked: §3; Supplementary E/G).
- not stated: reconciliation of 96 listed objects / 198 literal anomaly strings with reported 100 / 204 (checked: Tables S2/S4/S5; Supplementary D/G).
- not stated: whether 10,000 counts pairs, individual images, attempted generations, or retained examples (checked: §5.2; Table S2; Supplementary D/E).
- not stated: attempted and accepted generation counts, including counts for each filtering ablation (checked: §6; Supplementary D/E; Figure S3).
- not stated: per-object, per-anomaly, or per-background retained sample counts (checked: Table S2; Supplementary D/G).
- not stated: training/development/validation/final manifest identifiers and sizes (checked: §§5.1–5.5; Supplementary A–G).
- not stated: any separate dataset used to select thresholds, prompts, architectures, or checkpoints (checked: §§5–6; Supplementary E).
- not stated: exact benchmark subset/category inclusion and Real-IAD view handling (checked: §5.1; Tables 2–3).
- not stated: human annotation/review process for synthetic masks, reviewer count, or agreement (checked: §3; Supplementary B/D/G).
- not stated: mask IoU, annotation error rate, accepted-failure rate, or filtering precision/recall against human labels (checked: §6; Supplementary B/E; Figure S1).
- not stated: DINOv2 filtering checkpoint, feature layer, input resolution, spatial matching, or mask upsampling (checked: §3; Supplementary E).
- not stated: IS-Net checkpoint, training-source overlap, threshold, or empty-foreground handling (checked: §3; Supplementary G).
- not stated: rectangle clipping, boundary handling, aspect-ratio controls, or full foreground containment (checked: §3, Equation 2).
- not stated: how the 50–350 rectangle limits were selected and on which data (checked: §§3/5.2; Supplementary E).
- not stated: how \(T=0.3\) was originally selected or whether its sweep used held-out development data (checked: §5.2; Supplementary E; Figure S3).
- not stated: how learning rate, batch size, and 500 iterations were selected (checked: §5.2; Supplementary E).
- not stated: AdamW betas/epsilon/weight decay, scheduler, clipping, and mixed precision for paper runs (checked: §5.2).
- not stated: LoRA scaling, dropout, initialization, bias training, and exact frozen/trainable parameter allocation (checked: §§4/5.2; Supplementary E).
- not stated: exact DINOv2/DINOv3 backbone sizes, checkpoints, and backbone-specific paper input transforms (checked: §§5.2/5.3; Table 1).
- not stated: decoder channel widths, normalization groups, upsampling factors, and precise output-mask shape (checked: §4; Figure 4).
- not stated: focal-loss parameters, pixelwise reductions, label balance, and normal/anomalous batch sampling (checked: §4; Equations 3–4; §5.2).
- not stated: selection data and tuning process for \(\alpha=0.1\) and \(\beta=5\) (checked: §§4/5.2; Supplementary E).
- not stated: detailed image normalization, augmentation, crop policy, and paper map postprocessing (checked: §§4–5).
- not stated: CLS-token aggregation and exact image-head implementation for each backbone (checked: §4; Figure 4).
- not stated: operational binary thresholds or a calibration split independent of F1-max evaluation (checked: §§4–6; Tables 2–4).
- not stated: category-mean versus pooled metric computation within each dataset (checked: §5.1; all results tables).
- not stated: whether normal-image pixels enter pixel metrics and at what evaluation resolution (checked: §5.1; Tables 2–3).
- not stated: paper seeds, number of runs, shot resamplings, standard deviations, or confidence intervals (checked: §§5–6; all results tables; Supplementary E).
- not stated: statistical hypothesis tests supporting “significant” improvements (checked: abstract; §§1/5–7; Supplementary C/E).
- not stated: matched accepted-data size and compute controls for every data-generation ablation (checked: §6; Table 5; Supplementary E).
- not stated: an isolated control separating LoRA from every decoder/loss change in Table 1’s FA factor (checked: §§4/5.3; Table 1).
- not stated: which main-table baseline scores were rerun versus copied, and each exact checkpoint/configuration (checked: §5.1; Tables 2–4).
- not stated: baseline-specific resolutions, prompts, training duration, tuning budgets, and preprocessing parity (checked: §§5–6; Tables 2–4).
- not stated: full retraining configurations for the synthetic CLIP controls (checked: Supplementary C; Table S1).
- not stated: few-shot source split, per-category shot definition, sampling rule, and shared samples across methods (checked: §5.5; Table 4).
- not stated: few-shot optimizer, losses, regularization, frozen layers, and protection against all-normal adaptation collapse (checked: §5.5).
- not stated: few-shot localization results or uncertainty across support sets (checked: §5.5; Table 4).
- not stated: matched full-shot results substantiating the “close to full-shot” statement (checked: §5.4; Tables 2–4; §7).
- not stated: performance evidence for arbitrary non-transformer VFMs or all future backbone families (checked: abstract; §§1/5.3/7; Table 1).
- not stated: quantitative human validation of synthetic realism, object-appropriate defects, and claimed defect relevance (checked: §§1/3/7; Supplementary B/G).
- not stated: a systematic explanation of KSDD’s high P-AUROC / low P-F1-max or other dataset regressions (checked: §5.4; Table 2; Supplementary F).
- not stated: measured confidence calibration, epistemic uncertainty, or decision-risk guarantees (checked: §4; Equations 3–4; §§5–6).
- not stated: SFT/RL data, rewards, reasoning/grounding/explanation metrics, or human-validated judges (checked: §§1–7; Supplementary A–G).
- not stated: tested RGB-D architecture, depth-quality controls, multi-sensor alignment, or 3D evaluation protocol (checked: §7; Supplementary A–G).
- not stated: VRAM/RAM, software versions, precision, detailed timing controls, and generation-stage time breakdown (checked: §6; Table 6; Supplementary A).
- not stated: monetary cost, GPT-4o usage, energy, or paper dataset storage/transfer cost (checked: §§3/6; Supplementary A/D).
- not stated: paper-linked code commit, checkpoint hashes, or code/weights/data licence terms (checked: abstract/project link; §§1–7; Supplementary A–G).
- not stated: quantitative evidence for scaling beyond 100 tags/10,000 images or larger data making ViT-H preferable (checked: Supplementary E; Figures S4–S5).
- not stated: source-image/derivative overlap audits for MMAD, MMR-AD, VisA-D&R, MVTec AD 2, or LOCO AD (checked: §§3/5; Supplementary B/G).

## 12. Ideas and opportunities for DefectLens

All expected effects below are **design proposals**, not our measured gains.

| Idea | Mechanism | Paper evidence | Expected effect on us | Cost | Risk | Regime |
|---|---|---|---|---|---|---|
| Add a vision-only detector baseline | Synthetic auxiliary adaptation of RADIO/DINO | Table 2: 94.1 I-AUROC / 96.9 P-AUROC industrial means | Tests whether a CLIP-centered design misses a stronger detector | GPU reproduction and artifact audit | Current release differs; unknown overlap/licences | Z |
| Prioritize synthesis verification | Compare normal/anomalous features before accepting labels | Table 5: no filtering −3.8 I / −14.6 P AUROC | Potentially improves auxiliary-label quality | Feature extraction plus manual audit | Feature change can be non-anomalous; filter bias | Z |
| Constrain synthetic defect placement | Foreground-centered inpainting | Table 5: no foreground −1.4 I / −5.8 P AUROC | Reduces background shortcuts | Foreground model and provenance checks | Misses background/logical defects | Z |
| Test internal adaptation explicitly | Q/V/output adapters with fixed decoder/data controls | Table 1: FA improves all three backbones’ AUROC | Separates representation limitations from head limitations | Moderate adapter training | Original factor is partly bundled | Z/A |
| Treat noisy-mask weighting as an ablation | Compare Equation 4 with fixed weighting and audited masks | Table 5: no confidence −2.0 P-AUROC / −6.3 P-F1 | Could improve noisy synthetic supervision | Small extra head; validation | \(C>1\); no calibrated uncertainty evidence | Z/A |
| Evaluate maps with region/threshold metrics | Add AUPRO/AP and frozen operating points | Table 2: KSDD 99.0 P-AUROC / 10.1 P-F1 | Exposes deployment failures hidden by ranking metrics | Evaluation work | No AUPRO evidence in this paper | All |
| Explore target-normal adaptation carefully | Adapt synthetic-pretrained detector on limited normals | Table 4: MVTec AD 97.2/97.9/98.2 I-AUROC | Candidate few-shot path | Extra adaptation; support-set repeats | Objective and shot sampling unspecified | Target-adapted few-shot |
| Explore depth augmentation | Add monocular depth, with real-depth controls | §7 proposes Marigold; no reported result | **Speculation:** may expose geometric defects | Additional model and 3D data | Estimated depth may invent structure | Z/RGB-D |
| Ground explanations with detector evidence | Feed verified maps/regions to our reasoner | §4 supplies maps; no reasoning experiment | **Speculation:** alternative perception source | Reasoner integration/evaluation | Detector masks do not validate explanations | Reasoning |
| Calibrate scores independently | Separate decision calibration from learned loss confidence | No decision-calibration results; Equation 4 is training weighting | **Speculation:** controlled accept/reject behavior | Calibration data | Domain shift and dependent samples | C |

## 13. Connections

**Most useful next readings:** AnomalyCLIP; AdaCLIP; Bayesian Prompt Flow Learning; WinCLIP; AM-RADIO; DINOv3; INP-Former; Marigold. The first four clarify fairness and auxiliary protocols; the next two clarify backbone provenance; the last two clarify the proposed few-shot/depth directions.

| Connection | Role here | Identifier supplied by this paper |
|---|---|---|
| AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection | Main baseline; auxiliary-training precedent | Reference 85; arXiv ID not supplied |
| AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-shot Anomaly Detection | Baseline, metric convention, VFM adaptation comparison | Reference 9; arXiv ID not supplied |
| Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection | Strongest industrial mean-AUROC baseline | Reference 54; arXiv ID not supplied |
| WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation | Zero-/few-shot baseline | Reference 27; arXiv ID not supplied |
| AM-RADIO: Agglomerative Vision Foundation Model Reduce All Domains Into One | Default backbone family | Reference 56; arXiv ID not supplied |
| DINOv3 | Backbone and later release filtering model | **2508.10104**, reference 62 |
| Exploring Intrinsic Normal Prototypes Within a Single Image for Universal Anomaly Detection | INP-Former few-shot comparison | Reference 47; arXiv ID not supplied |
| Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation | Marigold; proposed RGB-D extension | Reference 33; arXiv ID not supplied |

Other direct building blocks: **LoRA** [24], **RePaint** [46], **IS-Net / Highly Accurate Dichotomous Image Segmentation** [53], **MemSeg** [76], **DUSt3R** [71], and uncertainty-weighted multi-task learning [34]. Generator alternatives: **Qwen-Image, 2508.02324** [74], and **WAN, 2503.20314** [69]. SAA is cited as **2305.10724** [8]. No IDs were filled from memory.

## 14. Open questions and things to verify

1. Can a pinned paper configuration and released checkpoint reproduce Tables 1–3 without the later DoRA/generation/decoder changes?
2. What explains the object/anomaly vocabulary counts, Table 1 annotations, and ViT-H text/table disagreement?
3. Do generated image/mask pairs align reliably, including the examples reported in issue #2?
4. Which development data selected filtering, adapter, resolution, and loss choices?
5. Does the advantage survive matched auxiliary information, input resolution, tuning budget, and multiple seeds?
6. How do AUROC gains translate to AUPRO, AP, calibrated false-reject/false-accept rates, and region fidelity?
7. Does the claimed category exclusion survive synonym, material, source-image, and pretrained-model audits?
8. What is the exact few-shot adaptation algorithm, and how sensitive is it to support sampling?
9. Can improved synthetic diversity help medical, logical, background, and geometric defects without introducing misleading labels?
10. Which artefacts have explicit licences covering the intended reuse?

### Written coverage and claim-to-source audit

| Material | Coverage |
|---|---|
| Abstract / §1 | Motivation, contributions, headline scope, and unsupported universality/significance qualifiers recorded |
| §2 | Related method families, auxiliary-training distinction, synthesis and batch assumptions recorded |
| §3 | Generation stages, prompt fragments, foreground sampling, feature labels/filtering, and missing settings recorded |
| §4 | Architecture, losses, direct inference, and confidence interpretation recorded |
| §§5.1–5.5 | All datasets, auxiliary route, defaults, zero-/few-shot results, fairness gaps recorded |
| §6 / §7 | All component effects, compute, limitations, and future directions recorded |
| References / PDF pp9–12 | Read; relevant connections extracted without invented identifiers |
| Supplementary A/B | Generation bottleneck, medical failures, remaining label errors, proposed filtering, and leakage assertion recorded |
| Supplementary C/D | Full competing-method controls and dataset statistics recorded |
| Supplementary E/F/G | All additional ablations, plots, qualitative examples, vocabulary, and discrepancies recorded |
| Main Tables 1–6 | Fully transcribed; image spot-checks include DINOv2, MVTec AD, HeadCT, PatchCore, no-filtering, and timing rows |
| Supplementary Tables 1–3 | Fully transcribed; AACLIP, statistics, and ViT-B rows checked visually |
| Supplementary Tables 4–6 | Vocabulary extracted below; counts checked by script |
| Main Figures 1–5 / Supplementary Figures 1–6 | Every figure discussed; numerical plot readings crop-checked at 300 dpi |
| §12 proposals | Each has a paper location/control; untested reasoning, calibration, and depth effects explicitly marked speculation |
| Final weak-spot passes | Missing facts, numerical qualifiers, baseline exceptions, and complete CSV fields checked |

### Supplementary Tables 4–6 — generation vocabulary

These are **source-provided labels**, not a validated defect taxonomy. The complete object/anomaly mapping is retained for generation reuse and overlap screening.

| Object | Anomaly descriptions |
|---|---|
| apple | bruised; wrinkled; rotten; moldy; dented; discolored; soft spots |
| apple slice | oxidized; bruised; dried out |
| asphalt | cracked; pitted; faded; eroded; oil-stained; uneven |
| ball | deflated; scuffed; punctured; faded; cracked surface |
| banana | bruised; overripe; blackened; split peel; mushy; spotted |
| battery | leaking; corroded; dented; faded label |
| belt | cracked leather; frayed edges; worn holes; peeling finish |
| bicycle | flat tire; rusty chain; scratched frame; worn seat |
| board game | torn box; missing pieces; faded board; bent cards |
| bread | stale; moldy; crumbling; burnt; hardened; soggy |
| brushed aluminum | scratched; dented; stained; faded; oxidized; pitted |
| butter | rancid; melted; discolored; greasy residue; hardened |
| car tire | bald tread; cracked rubber; punctured; worn sidewall |
| carbon fiber | frayed; chipped; cracked; delaminated; scratched; discolored |
| carrot | softened; cracked; dehydrated; spotted; moldy; bent |
| chair | scratched wood; stained cushion; wobbly leg |
| chalkboard | scratched; smudged; cracked; chipped; stained; uneven |
| cheese | moldy; dried out; cracked; discolored; sweating; crumbly |
| chocolate bar | melted; bloomed; crumbled; discolored |
| concrete | cracked; pitted; stained; eroded; chipped; weathered |
| cookies | crumbled; stale; burnt; moldy |
| cork | cracked; crumbled; stained; dried out; warped; pitted |
| corrugated metal | dented; rusted; bent; scratched; corroded; pitted |
| denim | frayed; torn; stained; faded; pilled; worn |
| doll | torn clothing; missing eye; stained; frayed hair; loose limbs |
| drill | worn chuck; scratched casing; broken switch; dented battery |
| egg | cracked; leaking; discolored shell; dented; rotten; thin shell |
| fabric | frayed; torn; stained; faded; pilled; snagged |
| fur | matted; shedding; stained; torn; faded; dull |
| garden hose | cracked; leaking; kinked; faded |
| garlic | sprouted; dried out; moldy |
| glasses | scratched lenses; bent frame; loose arms; cloudy lenses |
| gloves | frayed fingers; stretched out; stained |
| grape | wrinkled; moldy; shriveled |
| grill | rusty grates; blackened residue; scratched body |
| hammer | rusty; chipped; bent; dented; scratched; loose head |
| hat | faded color; stretched; frayed edges |
| headphones | frayed cable; scratched ear cups; loose padding |
| helmet | scratched shell; cracked foam; loose straps |
| hemp fabric | frayed; torn; faded; pilled; stained; snagged |
| jacket | broken zipper; faded color; torn lining |
| jeans | worn knees; frayed hem; ripped pocket; faded |
| key | bent; worn teeth; rusty; scratched surface |
| kite | torn fabric; bent frame; frayed string; missing tail |
| laminate | scratched; chipped; peeled; bubbled; stained; warped |
| lamp | flickering; scratched base; broken switch |
| laptop | scratched casing; cracked hinge; faded keyboard keys |
| lettuce | wilting; yellowing; rotting |
| light bulb | burnt out; cracked; blackened; loose filament |
| linen | wrinkled; stained; faded; torn; frayed; pilled |
| mesh | frayed; torn; snagged; discolored; brittle; stretched |
| milk carton | dented; leaking; stained; faded label; torn packaging |
| mirror | scratched; chipped edge; cloudy; stained surface |
| onion | sprouted; dried layers; rotting |
| orange | dried skin; moldy; bruised; discolored |
| paintbrush | frayed bristles; stiffened bristles; dried paint |
| paper | torn; wrinkled; stained; yellowed; brittle; moldy |
| parquet flooring | scratched; warped; faded; chipped; stained; dull |
| phone | cracked screen; scratched back; worn buttons |
| plastic | scratched; cracked; discolored; warped; brittle; faded |
| pliers | rusty; loose grip; scratched; chipped; stiff joint |
| plywood | warped; splintered; chipped; stained; delaminated; cracked |
| potato | sprouted; rotting; green spots; wrinkled; moldy; soft spots |
| rake | bent tines; rusty; loose handle |
| rattan | splintered; frayed; cracked; stained; brittle; discolored |
| rubber floor | cracked; brittle; discolored; stiffened; melted; torn |
| saw | rusty blade; dull teeth; chipped handle; bent blade |
| scarf | pilled fabric; snagged threads; stained |
| screwdriver | worn tip; rusty; scratched; bent; cracked handle |
| shoes | worn sole; scuffed leather; torn fabric; faded color |
| shovel | rusty blade; dented handle; worn grip |
| smooth ceramic tile | chipped; cracked; stained; crazed; dull; scratched |
| smooth glass | scratched; cracked; chipped; foggy; stained; shattered |
| smooth metal | rusted; scratched; dented; corroded; pitted; tarnished |
| smooth wood plank | cracked; splintered; warped; knotted; rotten; scratched; stained |
| socks | hole in toe; stretched elastic; faded |
| stainless steel | scratched; dented; stained; scuffed; fingerprinted; corroded |
| stone tile | chipped; cracked; eroded; stained; pitted; weathered |
| strawberry | moldy; bruised; shrinking |
| synthetic fiber | frayed; torn; stained; faded; pilled; melted |
| table | scratched surface; dented corner; water stains |
| tape measure | cracked casing; faded markings; stuck mechanism |
| teddy bear | ripped seam; matted fur; faded color; stained; missing stuffing |
| tent | torn fabric; bent poles; moldy spots |
| tomato | soft spots; cracked skin; moldy |
| toy car | scratched paint; missing wheel; cracked body; loose parts |
| TV remote | worn-out buttons; cracked case; faded labels |
| velvet | crushed; faded; stained; pilled; torn; frayed |
| wallet | worn edges; cracked leather; faded color; frayed stitching |
| wallpaper | peeled; torn; stained; faded; bubbled; wrinkled |
| watch | scratched face; broken strap; faded markings; cracked casing |
| whiteboard | scratched; stained; ghosting; cracked; faded; dented |
| window | scratched glass; cracked; foggy |
| woven mat | frayed; torn; faded; loose fibers; stained; worn |
| wrench | rusty; scratched; dented; worn edges; corroded |
| yo-yo | scratched; cracked; tangled string; chipped edge |

**All 50 background tags, Supplementary Table 6:** asphalt; bamboo; brick; brushed aluminum; canvas; carbon fiber; ceramic; chalkboard; clouds; concrete; cork; corrugated metal; denim; fabric; fleece; foam; fur; glass; granite; grass; gravel; hemp fabric; ice; laminate; linen; marble; mesh; metal; mirror; painted wall; paper; parquet flooring; pebbles; plastic; plywood; rattan; rubber; sand; snow; stainless steel; stone; synthetic fiber; tarpaulin; terrazzo; tile; velvet; wallpaper; whiteboard; wire mesh; woven mat.

## 15. Extracts

The results block contains **737 numeric records** generated from the LaTeX result tables, including printed improvement annotations. Every number is **reported by AnomalyVFM**; no DefectLens performance or reader-computed average is included. Approximate plot readings and current-release README results are excluded.

**Controlled vocabulary for complete compact records:**

- `Industrial9`: MVTec AD; VisA; BTAD; MPDD; Real-IAD; KSDD; KSDD2; DAGM; DTD-Synthetic.
- `Medical-I3`: HeadCT; BrainMRI; BR35H. `Medical-P6`: ISIC; ClinicDB; ColonDB; Kvasir; Endo; TN3K.
- `mean`: the paper’s dataset summary or printed cross-dataset average; **within-dataset aggregation remains unspecified**.
- `Z-S`: zero-shot; generated synthetic auxiliary data; default described size 10,000 images.
- `Z-V`: zero-shot; VisA-test auxiliary route stated collectively in §5.1.
- `Z-M`: zero-shot; MVTec-AD-test auxiliary route stated collectively in §5.1.
- `Z-X`: zero-shot; VisA-test auxiliary for MVTec AD and MVTec-AD-test auxiliary for other industrial targets.
- `Z-M+med`: zero-shot; conventional industrial route plus unspecified auxiliary medical data.
- `Z-?`: zero-shot; individual auxiliary-training configuration not established here.
- `1N/2N/4N+S`: normal-target few-shot adaptation after synthetic pretraining; sample selection unspecified.
- `1N/2N/4N+?`: reported normal-target few-shot baseline; auxiliary/pretraining details unspecified here.
- `U`: paper does not specify within-dataset aggregation, seeds/runs/variance, or complete baseline resolution/reproduction settings.
- `R`: default RADIO 768×768 paper input; aggregation and run uncertainty unspecified.
- `d` metric prefix: printed percentage-point change, **not an absolute score**.
- `printed`: printed arrow annotation; known arithmetic inconsistencies retained. Down arrows are encoded with a minus sign.
- `delta;R`: component change from the default RADIO result; matched-data/compute details unspecified.
- `retrained;U`: authors explicitly retrained that method on synthetic data; complete settings absent.
- `T` denotes main tables; `S` denotes supplementary tables.

```csv
table,dataset,subset,method,setting,metric,value,notes
T1,Industrial9,mean,DINOv2,Z-X,I-AUROC,83.0,U
T1,Industrial9,mean,DINOv2,Z-X,I-F1-max,78.9,U
T1,Industrial9,mean,DINOv2,Z-X,P-AUROC,80.4,U
T1,Industrial9,mean,DINOv2,Z-X,P-F1-max,23.9,U
T1,Industrial9,mean,DINOv2+SD,Z-S,I-AUROC,86.4,U
T1,Industrial9,mean,DINOv2+SD,Z-S,dI-AUROC,3.4,printed
T1,Industrial9,mean,DINOv2+SD,Z-S,I-F1-max,79.3,U
T1,Industrial9,mean,DINOv2+SD,Z-S,dI-F1-max,0.4,printed
T1,Industrial9,mean,DINOv2+SD,Z-S,P-AUROC,93.2,U
T1,Industrial9,mean,DINOv2+SD,Z-S,dP-AUROC,12.8,printed
T1,Industrial9,mean,DINOv2+SD,Z-S,P-F1-max,41.2,U
T1,Industrial9,mean,DINOv2+SD,Z-S,dP-F1-max,17.3,printed
T1,Industrial9,mean,DINOv2+FA,Z-X,I-AUROC,89.3,U
T1,Industrial9,mean,DINOv2+FA,Z-X,dI-AUROC,6.3,printed
T1,Industrial9,mean,DINOv2+FA,Z-X,I-F1-max,82.7,U
T1,Industrial9,mean,DINOv2+FA,Z-X,dI-F1-max,3.7,printed
T1,Industrial9,mean,DINOv2+FA,Z-X,P-AUROC,82.5,U
T1,Industrial9,mean,DINOv2+FA,Z-X,dP-AUROC,2.1,printed
T1,Industrial9,mean,DINOv2+FA,Z-X,P-F1-max,27.1,U
T1,Industrial9,mean,DINOv2+FA,Z-X,dP-F1-max,3.2,printed
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,I-AUROC,90.2,U
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,dI-AUROC,7.2,printed
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,I-F1-max,83.4,U
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,dI-F1-max,4.5,printed
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,P-AUROC,93.4,U
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,dP-AUROC,13.0,printed
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,P-F1-max,41.7,U
T1,Industrial9,mean,DINOv2+SD+FA,Z-S,dP-F1-max,17.8,printed
T1,Industrial9,mean,DINOv3,Z-X,I-AUROC,85.3,U
T1,Industrial9,mean,DINOv3,Z-X,I-F1-max,80.1,U
T1,Industrial9,mean,DINOv3,Z-X,P-AUROC,88.0,U
T1,Industrial9,mean,DINOv3,Z-X,P-F1-max,32.5,U
T1,Industrial9,mean,DINOv3+SD,Z-S,I-AUROC,89.0,U
T1,Industrial9,mean,DINOv3+SD,Z-S,dI-AUROC,3.7,printed
T1,Industrial9,mean,DINOv3+SD,Z-S,I-F1-max,82.0,U
T1,Industrial9,mean,DINOv3+SD,Z-S,dI-F1-max,1.9,printed
T1,Industrial9,mean,DINOv3+SD,Z-S,P-AUROC,95.0,U
T1,Industrial9,mean,DINOv3+SD,Z-S,dP-AUROC,7.0,printed
T1,Industrial9,mean,DINOv3+SD,Z-S,P-F1-max,44.9,U
T1,Industrial9,mean,DINOv3+SD,Z-S,dP-F1-max,12.4,printed
T1,Industrial9,mean,DINOv3+FA,Z-X,I-AUROC,90.5,U
T1,Industrial9,mean,DINOv3+FA,Z-X,dI-AUROC,5.2,printed
T1,Industrial9,mean,DINOv3+FA,Z-X,I-F1-max,83.9,U
T1,Industrial9,mean,DINOv3+FA,Z-X,dI-F1-max,3.8,printed
T1,Industrial9,mean,DINOv3+FA,Z-X,P-AUROC,90.2,U
T1,Industrial9,mean,DINOv3+FA,Z-X,dP-AUROC,2.2,printed
T1,Industrial9,mean,DINOv3+FA,Z-X,P-F1-max,39.3,U
T1,Industrial9,mean,DINOv3+FA,Z-X,dP-F1-max,7.3,printed
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,I-AUROC,91.5,U
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,dI-AUROC,6.2,printed
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,I-F1-max,84.7,U
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,dI-F1-max,4.6,printed
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,P-AUROC,95.3,U
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,dP-AUROC,7.2,printed
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,P-F1-max,44.6,U
T1,Industrial9,mean,DINOv3+SD+FA,Z-S,dP-F1-max,12.1,printed
T1,Industrial9,mean,RADIO,Z-X,I-AUROC,89.1,R
T1,Industrial9,mean,RADIO,Z-X,I-F1-max,83.9,R
T1,Industrial9,mean,RADIO,Z-X,P-AUROC,84.9,R
T1,Industrial9,mean,RADIO,Z-X,P-F1-max,30.8,R
T1,Industrial9,mean,RADIO+SD,Z-S,I-AUROC,92.1,R
T1,Industrial9,mean,RADIO+SD,Z-S,dI-AUROC,3.0,printed
T1,Industrial9,mean,RADIO+SD,Z-S,I-F1-max,87.2,R
T1,Industrial9,mean,RADIO+SD,Z-S,dI-F1-max,3.3,printed
T1,Industrial9,mean,RADIO+SD,Z-S,P-AUROC,95.9,R
T1,Industrial9,mean,RADIO+SD,Z-S,dP-AUROC,11.0,printed
T1,Industrial9,mean,RADIO+SD,Z-S,P-F1-max,43.2,R
T1,Industrial9,mean,RADIO+SD,Z-S,dP-F1-max,12.6,printed
T1,Industrial9,mean,RADIO+FA,Z-X,I-AUROC,93.0,R
T1,Industrial9,mean,RADIO+FA,Z-X,dI-AUROC,3.9,printed
T1,Industrial9,mean,RADIO+FA,Z-X,I-F1-max,88.9,R
T1,Industrial9,mean,RADIO+FA,Z-X,dI-F1-max,5.0,printed
T1,Industrial9,mean,RADIO+FA,Z-X,P-AUROC,95.2,R
T1,Industrial9,mean,RADIO+FA,Z-X,dP-AUROC,10.3,printed
T1,Industrial9,mean,RADIO+FA,Z-X,P-F1-max,42.8,R
T1,Industrial9,mean,RADIO+FA,Z-X,dP-F1-max,12.0,printed
T1,Industrial9,mean,RADIO+SD+FA,Z-S,I-AUROC,94.1,R
T1,Industrial9,mean,RADIO+SD+FA,Z-S,dI-AUROC,5.0,printed
T1,Industrial9,mean,RADIO+SD+FA,Z-S,I-F1-max,87.6,R
T1,Industrial9,mean,RADIO+SD+FA,Z-S,dI-F1-max,3.7,printed
T1,Industrial9,mean,RADIO+SD+FA,Z-S,P-AUROC,96.9,R
T1,Industrial9,mean,RADIO+SD+FA,Z-S,dP-AUROC,12.0,printed
T1,Industrial9,mean,RADIO+SD+FA,Z-S,P-F1-max,44.3,R
T1,Industrial9,mean,RADIO+SD+FA,Z-S,dP-F1-max,13.5,printed
T2,MVTec AD,mean,SAA,Z-?,I-AUROC,63.5,U
T2,MVTec AD,mean,SAA,Z-?,I-F1-max,87.4,U
T2,MVTec AD,mean,WinCLIP,Z-?,I-AUROC,91.8,U
T2,MVTec AD,mean,WinCLIP,Z-?,I-F1-max,92.9,U
T2,MVTec AD,mean,AnomalyCLIP,Z-V,I-AUROC,91.6,U
T2,MVTec AD,mean,AnomalyCLIP,Z-V,I-F1-max,92.7,U
T2,MVTec AD,mean,AdaCLIP,Z-V,I-AUROC,89.2,U
T2,MVTec AD,mean,AdaCLIP,Z-V,I-F1-max,90.6,U
T2,MVTec AD,mean,AACLIP,Z-V,I-AUROC,90.5,U
T2,MVTec AD,mean,AACLIP,Z-V,I-F1-max,90.4,U
T2,MVTec AD,mean,Bayes-PFL,Z-V,I-AUROC,92.3,U
T2,MVTec AD,mean,Bayes-PFL,Z-V,I-F1-max,93.1,U
T2,MVTec AD,mean,FAPrompt,Z-V,I-AUROC,91.1,U
T2,MVTec AD,mean,FAPrompt,Z-V,I-F1-max,92.2,U
T2,MVTec AD,mean,AnomalyVFM,Z-S,I-AUROC,94.9,R
T2,MVTec AD,mean,AnomalyVFM,Z-S,I-F1-max,94.1,R
T2,VisA,mean,SAA,Z-?,I-AUROC,67.1,U
T2,VisA,mean,SAA,Z-?,I-F1-max,75.9,U
T2,VisA,mean,WinCLIP,Z-?,I-AUROC,78.1,U
T2,VisA,mean,WinCLIP,Z-?,I-F1-max,80.7,U
T2,VisA,mean,AnomalyCLIP,Z-M,I-AUROC,82.0,U
T2,VisA,mean,AnomalyCLIP,Z-M,I-F1-max,80.4,U
T2,VisA,mean,AdaCLIP,Z-M,I-AUROC,85.8,U
T2,VisA,mean,AdaCLIP,Z-M,I-F1-max,83.1,U
T2,VisA,mean,AACLIP,Z-M,I-AUROC,84.6,U
T2,VisA,mean,AACLIP,Z-M,I-F1-max,78.8,U
T2,VisA,mean,Bayes-PFL,Z-M,I-AUROC,87.0,U
T2,VisA,mean,Bayes-PFL,Z-M,I-F1-max,84.1,U
T2,VisA,mean,FAPrompt,Z-M,I-AUROC,82.8,U
T2,VisA,mean,FAPrompt,Z-M,I-F1-max,81.3,U
T2,VisA,mean,AnomalyVFM,Z-S,I-AUROC,93.6,R
T2,VisA,mean,AnomalyVFM,Z-S,I-F1-max,90.1,R
T2,BTAD,mean,SAA,Z-?,I-AUROC,59.0,U
T2,BTAD,mean,SAA,Z-?,I-F1-max,89.7,U
T2,BTAD,mean,WinCLIP,Z-?,I-AUROC,68.2,U
T2,BTAD,mean,WinCLIP,Z-?,I-F1-max,67.8,U
T2,BTAD,mean,AnomalyCLIP,Z-M,I-AUROC,88.2,U
T2,BTAD,mean,AnomalyCLIP,Z-M,I-F1-max,83.8,U
T2,BTAD,mean,AdaCLIP,Z-M,I-AUROC,88.6,U
T2,BTAD,mean,AdaCLIP,Z-M,I-F1-max,88.2,U
T2,BTAD,mean,AACLIP,Z-M,I-AUROC,94.8,U
T2,BTAD,mean,AACLIP,Z-M,I-F1-max,93.7,U
T2,BTAD,mean,Bayes-PFL,Z-M,I-AUROC,93.2,U
T2,BTAD,mean,Bayes-PFL,Z-M,I-F1-max,91.9,U
T2,BTAD,mean,FAPrompt,Z-M,I-AUROC,90.7,U
T2,BTAD,mean,FAPrompt,Z-M,I-F1-max,88.1,U
T2,BTAD,mean,AnomalyVFM,Z-S,I-AUROC,96.0,R
T2,BTAD,mean,AnomalyVFM,Z-S,I-F1-max,91.0,R
T2,MPDD,mean,SAA,Z-?,I-AUROC,42.7,U
T2,MPDD,mean,SAA,Z-?,I-F1-max,73.9,U
T2,MPDD,mean,WinCLIP,Z-?,I-AUROC,61.4,U
T2,MPDD,mean,WinCLIP,Z-?,I-F1-max,77.5,U
T2,MPDD,mean,AnomalyCLIP,Z-M,I-AUROC,77.5,U
T2,MPDD,mean,AnomalyCLIP,Z-M,I-F1-max,80.4,U
T2,MPDD,mean,AdaCLIP,Z-M,I-AUROC,76.0,U
T2,MPDD,mean,AdaCLIP,Z-M,I-F1-max,82.5,U
T2,MPDD,mean,AACLIP,Z-M,I-AUROC,75.1,U
T2,MPDD,mean,AACLIP,Z-M,I-F1-max,79.8,U
T2,MPDD,mean,Bayes-PFL,Z-M,I-AUROC,81.2,U
T2,MPDD,mean,Bayes-PFL,Z-M,I-F1-max,83.5,U
T2,MPDD,mean,FAPrompt,Z-M,I-AUROC,76.6,U
T2,MPDD,mean,FAPrompt,Z-M,I-F1-max,80.4,U
T2,MPDD,mean,AnomalyVFM,Z-S,I-AUROC,85.5,R
T2,MPDD,mean,AnomalyVFM,Z-S,I-F1-max,87.8,R
T2,Real-IAD,mean,SAA,Z-?,I-AUROC,51.4,U
T2,Real-IAD,mean,SAA,Z-?,I-F1-max,64.6,U
T2,Real-IAD,mean,WinCLIP,Z-?,I-AUROC,74.7,U
T2,Real-IAD,mean,WinCLIP,Z-?,I-F1-max,69.8,U
T2,Real-IAD,mean,AnomalyCLIP,Z-M,I-AUROC,78.7,U
T2,Real-IAD,mean,AnomalyCLIP,Z-M,I-F1-max,80.0,U
T2,Real-IAD,mean,AdaCLIP,Z-M,I-AUROC,79.2,U
T2,Real-IAD,mean,AdaCLIP,Z-M,I-F1-max,73.5,U
T2,Real-IAD,mean,AACLIP,Z-M,I-AUROC,81.3,U
T2,Real-IAD,mean,AACLIP,Z-M,I-F1-max,76.4,U
T2,Real-IAD,mean,Bayes-PFL,Z-M,I-AUROC,85.2,U
T2,Real-IAD,mean,Bayes-PFL,Z-M,I-F1-max,78.7,U
T2,Real-IAD,mean,FAPrompt,Z-M,I-AUROC,81.6,U
T2,Real-IAD,mean,FAPrompt,Z-M,I-F1-max,75.2,U
T2,Real-IAD,mean,AnomalyVFM,Z-S,I-AUROC,88.0,R
T2,Real-IAD,mean,AnomalyVFM,Z-S,I-F1-max,81.6,R
T2,KSDD,mean,SAA,Z-?,I-AUROC,68.6,U
T2,KSDD,mean,SAA,Z-?,I-F1-max,37.6,U
T2,KSDD,mean,WinCLIP,Z-?,I-AUROC,93.3,U
T2,KSDD,mean,WinCLIP,Z-?,I-F1-max,79.0,U
T2,KSDD,mean,AnomalyCLIP,Z-M,I-AUROC,84.5,U
T2,KSDD,mean,AnomalyCLIP,Z-M,I-F1-max,71.1,U
T2,KSDD,mean,AdaCLIP,Z-M,I-AUROC,97.1,U
T2,KSDD,mean,AdaCLIP,Z-M,I-F1-max,90.7,U
T2,KSDD,mean,AACLIP,Z-M,I-AUROC,69.3,U
T2,KSDD,mean,AACLIP,Z-M,I-F1-max,57.1,U
T2,KSDD,mean,Bayes-PFL,Z-M,I-AUROC,88.2,U
T2,KSDD,mean,Bayes-PFL,Z-M,I-F1-max,56.0,U
T2,KSDD,mean,FAPrompt,Z-M,I-AUROC,81.3,U
T2,KSDD,mean,FAPrompt,Z-M,I-F1-max,71.1,U
T2,KSDD,mean,AnomalyVFM,Z-S,I-AUROC,92.5,R
T2,KSDD,mean,AnomalyVFM,Z-S,I-F1-max,69.7,R
T2,KSDD2,mean,SAA,Z-?,I-AUROC,91.6,U
T2,KSDD2,mean,SAA,Z-?,I-F1-max,67.0,U
T2,KSDD2,mean,WinCLIP,Z-?,I-AUROC,94.2,U
T2,KSDD2,mean,WinCLIP,Z-?,I-F1-max,71.5,U
T2,KSDD2,mean,AnomalyCLIP,Z-M,I-AUROC,94.1,U
T2,KSDD2,mean,AnomalyCLIP,Z-M,I-F1-max,80.0,U
T2,KSDD2,mean,AdaCLIP,Z-M,I-AUROC,95.9,U
T2,KSDD2,mean,AdaCLIP,Z-M,I-F1-max,86.7,U
T2,KSDD2,mean,AACLIP,Z-M,I-AUROC,95.9,U
T2,KSDD2,mean,AACLIP,Z-M,I-F1-max,84.4,U
T2,KSDD2,mean,Bayes-PFL,Z-M,I-AUROC,97.3,U
T2,KSDD2,mean,Bayes-PFL,Z-M,I-F1-max,87.6,U
T2,KSDD2,mean,FAPrompt,Z-M,I-AUROC,95.6,U
T2,KSDD2,mean,FAPrompt,Z-M,I-F1-max,84.8,U
T2,KSDD2,mean,AnomalyVFM,Z-S,I-AUROC,97.1,R
T2,KSDD2,mean,AnomalyVFM,Z-S,I-F1-max,79.2,R
T2,DAGM,mean,SAA,Z-?,I-AUROC,87.1,U
T2,DAGM,mean,SAA,Z-?,I-F1-max,88.8,U
T2,DAGM,mean,WinCLIP,Z-?,I-AUROC,91.8,U
T2,DAGM,mean,WinCLIP,Z-?,I-F1-max,87.6,U
T2,DAGM,mean,AnomalyCLIP,Z-M,I-AUROC,97.7,U
T2,DAGM,mean,AnomalyCLIP,Z-M,I-F1-max,90.1,U
T2,DAGM,mean,AdaCLIP,Z-M,I-AUROC,99.1,U
T2,DAGM,mean,AdaCLIP,Z-M,I-F1-max,97.5,U
T2,DAGM,mean,AACLIP,Z-M,I-AUROC,93.2,U
T2,DAGM,mean,AACLIP,Z-M,I-F1-max,79.4,U
T2,DAGM,mean,Bayes-PFL,Z-M,I-AUROC,97.7,U
T2,DAGM,mean,Bayes-PFL,Z-M,I-F1-max,95.7,U
T2,DAGM,mean,FAPrompt,Z-M,I-AUROC,97.3,U
T2,DAGM,mean,FAPrompt,Z-M,I-F1-max,89.3,U
T2,DAGM,mean,AnomalyVFM,Z-S,I-AUROC,99.6,R
T2,DAGM,mean,AnomalyVFM,Z-S,I-F1-max,95.8,R
T2,DTD-Synthetic,mean,SAA,Z-?,I-AUROC,94.4,U
T2,DTD-Synthetic,mean,SAA,Z-?,I-F1-max,93.5,U
T2,DTD-Synthetic,mean,WinCLIP,Z-?,I-AUROC,95.1,U
T2,DTD-Synthetic,mean,WinCLIP,Z-?,I-F1-max,94.1,U
T2,DTD-Synthetic,mean,AnomalyCLIP,Z-M,I-AUROC,93.9,U
T2,DTD-Synthetic,mean,AnomalyCLIP,Z-M,I-F1-max,93.6,U
T2,DTD-Synthetic,mean,AdaCLIP,Z-M,I-AUROC,95.5,U
T2,DTD-Synthetic,mean,AdaCLIP,Z-M,I-F1-max,94.7,U
T2,DTD-Synthetic,mean,AACLIP,Z-M,I-AUROC,90.4,U
T2,DTD-Synthetic,mean,AACLIP,Z-M,I-F1-max,92.8,U
T2,DTD-Synthetic,mean,Bayes-PFL,Z-M,I-AUROC,95.1,U
T2,DTD-Synthetic,mean,Bayes-PFL,Z-M,I-F1-max,95.1,U
T2,DTD-Synthetic,mean,FAPrompt,Z-M,I-AUROC,95.9,U
T2,DTD-Synthetic,mean,FAPrompt,Z-M,I-F1-max,94.7,U
T2,DTD-Synthetic,mean,AnomalyVFM,Z-S,I-AUROC,99.4,R
T2,DTD-Synthetic,mean,AnomalyVFM,Z-S,I-F1-max,99.0,R
T2,Industrial9,mean,SAA,Z-?,I-AUROC,69.5,U
T2,Industrial9,mean,SAA,Z-?,I-F1-max,75.4,U
T2,Industrial9,mean,WinCLIP,Z-?,I-AUROC,83.2,U
T2,Industrial9,mean,WinCLIP,Z-?,I-F1-max,80.1,U
T2,Industrial9,mean,AnomalyCLIP,Z-X,I-AUROC,87.6,U
T2,Industrial9,mean,AnomalyCLIP,Z-X,I-F1-max,83.6,U
T2,Industrial9,mean,AdaCLIP,Z-X,I-AUROC,89.6,U
T2,Industrial9,mean,AdaCLIP,Z-X,I-F1-max,87.5,U
T2,Industrial9,mean,AACLIP,Z-X,I-AUROC,86.1,U
T2,Industrial9,mean,AACLIP,Z-X,I-F1-max,81.4,U
T2,Industrial9,mean,Bayes-PFL,Z-X,I-AUROC,90.8,U
T2,Industrial9,mean,Bayes-PFL,Z-X,I-F1-max,85.1,U
T2,Industrial9,mean,FAPrompt,Z-X,I-AUROC,88.1,U
T2,Industrial9,mean,FAPrompt,Z-X,I-F1-max,84.1,U
T2,Industrial9,mean,AnomalyVFM,Z-S,I-AUROC,94.1,R
T2,Industrial9,mean,AnomalyVFM,Z-S,I-F1-max,87.6,R
T2,MVTec AD,mean,SAA,Z-?,P-AUROC,75.5,U
T2,MVTec AD,mean,SAA,Z-?,P-F1-max,38.1,U
T2,MVTec AD,mean,WinCLIP,Z-?,P-AUROC,88.7,U
T2,MVTec AD,mean,WinCLIP,Z-?,P-F1-max,43.4,U
T2,MVTec AD,mean,AnomalyCLIP,Z-V,P-AUROC,91.1,U
T2,MVTec AD,mean,AnomalyCLIP,Z-V,P-F1-max,39.1,U
T2,MVTec AD,mean,AdaCLIP,Z-V,P-AUROC,88.7,U
T2,MVTec AD,mean,AdaCLIP,Z-V,P-F1-max,43.4,U
T2,MVTec AD,mean,AACLIP,Z-V,P-AUROC,91.4,U
T2,MVTec AD,mean,AACLIP,Z-V,P-F1-max,46.4,U
T2,MVTec AD,mean,Bayes-PFL,Z-V,P-AUROC,91.8,U
T2,MVTec AD,mean,Bayes-PFL,Z-V,P-F1-max,49.0,U
T2,MVTec AD,mean,FAPrompt,Z-V,P-AUROC,90.8,U
T2,MVTec AD,mean,FAPrompt,Z-V,P-F1-max,39.3,U
T2,MVTec AD,mean,AnomalyVFM,Z-S,P-AUROC,92.7,R
T2,MVTec AD,mean,AnomalyVFM,Z-S,P-F1-max,45.2,R
T2,VisA,mean,SAA,Z-?,P-AUROC,76.5,U
T2,VisA,mean,SAA,Z-?,P-F1-max,31.6,U
T2,VisA,mean,WinCLIP,Z-?,P-AUROC,95.5,U
T2,VisA,mean,WinCLIP,Z-?,P-F1-max,37.7,U
T2,VisA,mean,AnomalyCLIP,Z-M,P-AUROC,95.5,U
T2,VisA,mean,AnomalyCLIP,Z-M,P-F1-max,28.3,U
T2,VisA,mean,AdaCLIP,Z-M,P-AUROC,95.5,U
T2,VisA,mean,AdaCLIP,Z-M,P-F1-max,37.7,U
T2,VisA,mean,AACLIP,Z-M,P-AUROC,94.8,U
T2,VisA,mean,AACLIP,Z-M,P-F1-max,30.2,U
T2,VisA,mean,Bayes-PFL,Z-M,P-AUROC,95.6,U
T2,VisA,mean,Bayes-PFL,Z-M,P-F1-max,34.3,U
T2,VisA,mean,FAPrompt,Z-M,P-AUROC,95.6,U
T2,VisA,mean,FAPrompt,Z-M,P-F1-max,27.6,U
T2,VisA,mean,AnomalyVFM,Z-S,P-AUROC,96.2,R
T2,VisA,mean,AnomalyVFM,Z-S,P-F1-max,31.2,R
T2,BTAD,mean,SAA,Z-?,P-AUROC,65.8,U
T2,BTAD,mean,SAA,Z-?,P-F1-max,14.8,U
T2,BTAD,mean,WinCLIP,Z-?,P-AUROC,92.1,U
T2,BTAD,mean,WinCLIP,Z-?,P-F1-max,51.7,U
T2,BTAD,mean,AnomalyCLIP,Z-M,P-AUROC,94.2,U
T2,BTAD,mean,AnomalyCLIP,Z-M,P-F1-max,49.7,U
T2,BTAD,mean,AdaCLIP,Z-M,P-AUROC,92.1,U
T2,BTAD,mean,AdaCLIP,Z-M,P-F1-max,51.7,U
T2,BTAD,mean,AACLIP,Z-M,P-AUROC,97.3,U
T2,BTAD,mean,AACLIP,Z-M,P-F1-max,55.1,U
T2,BTAD,mean,Bayes-PFL,Z-M,P-AUROC,93.9,U
T2,BTAD,mean,Bayes-PFL,Z-M,P-F1-max,52.0,U
T2,BTAD,mean,FAPrompt,Z-M,P-AUROC,95.8,U
T2,BTAD,mean,FAPrompt,Z-M,P-F1-max,52.6,U
T2,BTAD,mean,AnomalyVFM,Z-S,P-AUROC,92.3,R
T2,BTAD,mean,AnomalyVFM,Z-S,P-F1-max,49.7,R
T2,MPDD,mean,SAA,Z-?,P-AUROC,81.7,U
T2,MPDD,mean,SAA,Z-?,P-F1-max,18.9,U
T2,MPDD,mean,WinCLIP,Z-?,P-AUROC,96.1,U
T2,MPDD,mean,WinCLIP,Z-?,P-F1-max,34.9,U
T2,MPDD,mean,AnomalyCLIP,Z-M,P-AUROC,96.5,U
T2,MPDD,mean,AnomalyCLIP,Z-M,P-F1-max,34.2,U
T2,MPDD,mean,AdaCLIP,Z-M,P-AUROC,96.1,U
T2,MPDD,mean,AdaCLIP,Z-M,P-F1-max,32.8,U
T2,MPDD,mean,AACLIP,Z-M,P-AUROC,96.7,U
T2,MPDD,mean,AACLIP,Z-M,P-F1-max,30.0,U
T2,MPDD,mean,Bayes-PFL,Z-M,P-AUROC,97.8,U
T2,MPDD,mean,Bayes-PFL,Z-M,P-F1-max,35.0,U
T2,MPDD,mean,FAPrompt,Z-M,P-AUROC,95.5,U
T2,MPDD,mean,FAPrompt,Z-M,P-F1-max,31.9,U
T2,MPDD,mean,AnomalyVFM,Z-S,P-AUROC,97.0,R
T2,MPDD,mean,AnomalyVFM,Z-S,P-F1-max,38.1,R
T2,Real-IAD,mean,SAA,Z-?,P-AUROC,73.5,U
T2,Real-IAD,mean,SAA,Z-?,P-F1-max,4.5,U
T2,Real-IAD,mean,WinCLIP,Z-?,P-AUROC,87.2,U
T2,Real-IAD,mean,WinCLIP,Z-?,P-F1-max,10.8,U
T2,Real-IAD,mean,AnomalyCLIP,Z-M,P-AUROC,96.3,U
T2,Real-IAD,mean,AnomalyCLIP,Z-M,P-F1-max,39.0,U
T2,Real-IAD,mean,AdaCLIP,Z-M,P-AUROC,97.2,U
T2,Real-IAD,mean,AdaCLIP,Z-M,P-F1-max,43.0,U
T2,Real-IAD,mean,AACLIP,Z-M,P-AUROC,96.2,U
T2,Real-IAD,mean,AACLIP,Z-M,P-F1-max,40.2,U
T2,Real-IAD,mean,Bayes-PFL,Z-M,P-AUROC,97.2,U
T2,Real-IAD,mean,Bayes-PFL,Z-M,P-F1-max,41.2,U
T2,Real-IAD,mean,FAPrompt,Z-M,P-AUROC,96.2,U
T2,Real-IAD,mean,FAPrompt,Z-M,P-F1-max,38.3,U
T2,Real-IAD,mean,AnomalyVFM,Z-S,P-AUROC,96.4,R
T2,Real-IAD,mean,AnomalyVFM,Z-S,P-F1-max,40.4,R
T2,KSDD,mean,SAA,Z-?,P-AUROC,78.8,U
T2,KSDD,mean,SAA,Z-?,P-F1-max,6.6,U
T2,KSDD,mean,WinCLIP,Z-?,P-AUROC,97.7,U
T2,KSDD,mean,WinCLIP,Z-?,P-F1-max,54.5,U
T2,KSDD,mean,AnomalyCLIP,Z-M,P-AUROC,90.6,U
T2,KSDD,mean,AnomalyCLIP,Z-M,P-F1-max,42.5,U
T2,KSDD,mean,AdaCLIP,Z-M,P-AUROC,97.7,U
T2,KSDD,mean,AdaCLIP,Z-M,P-F1-max,54.5,U
T2,KSDD,mean,AACLIP,Z-M,P-AUROC,87.1,U
T2,KSDD,mean,AACLIP,Z-M,P-F1-max,28.0,U
T2,KSDD,mean,Bayes-PFL,Z-M,P-AUROC,96.5,U
T2,KSDD,mean,Bayes-PFL,Z-M,P-F1-max,6.6,U
T2,KSDD,mean,FAPrompt,Z-M,P-AUROC,93.1,U
T2,KSDD,mean,FAPrompt,Z-M,P-F1-max,47.2,U
T2,KSDD,mean,AnomalyVFM,Z-S,P-AUROC,99.0,R
T2,KSDD,mean,AnomalyVFM,Z-S,P-F1-max,10.1,R
T2,KSDD2,mean,SAA,Z-?,P-AUROC,79.9,U
T2,KSDD2,mean,SAA,Z-?,P-F1-max,63.4,U
T2,KSDD2,mean,WinCLIP,Z-?,P-AUROC,94.4,U
T2,KSDD2,mean,WinCLIP,Z-?,P-F1-max,23.9,U
T2,KSDD2,mean,AnomalyCLIP,Z-M,P-AUROC,98.5,U
T2,KSDD2,mean,AnomalyCLIP,Z-M,P-F1-max,59.8,U
T2,KSDD2,mean,AdaCLIP,Z-M,P-AUROC,98.5,U
T2,KSDD2,mean,AdaCLIP,Z-M,P-F1-max,67.0,U
T2,KSDD2,mean,AACLIP,Z-M,P-AUROC,99.5,U
T2,KSDD2,mean,AACLIP,Z-M,P-F1-max,63.4,U
T2,KSDD2,mean,Bayes-PFL,Z-M,P-AUROC,97.0,U
T2,KSDD2,mean,Bayes-PFL,Z-M,P-F1-max,62.0,U
T2,KSDD2,mean,FAPrompt,Z-M,P-AUROC,99.1,U
T2,KSDD2,mean,FAPrompt,Z-M,P-F1-max,60.4,U
T2,KSDD2,mean,AnomalyVFM,Z-S,P-AUROC,99.3,R
T2,KSDD2,mean,AnomalyVFM,Z-S,P-F1-max,55.9,R
T2,DAGM,mean,SAA,Z-?,P-AUROC,91.5,U
T2,DAGM,mean,SAA,Z-?,P-F1-max,57.5,U
T2,DAGM,mean,WinCLIP,Z-?,P-AUROC,91.5,U
T2,DAGM,mean,WinCLIP,Z-?,P-F1-max,57.5,U
T2,DAGM,mean,AnomalyCLIP,Z-M,P-AUROC,95.6,U
T2,DAGM,mean,AnomalyCLIP,Z-M,P-F1-max,58.9,U
T2,DAGM,mean,AdaCLIP,Z-M,P-AUROC,91.5,U
T2,DAGM,mean,AdaCLIP,Z-M,P-F1-max,57.5,U
T2,DAGM,mean,AACLIP,Z-M,P-AUROC,96.2,U
T2,DAGM,mean,AACLIP,Z-M,P-F1-max,53.3,U
T2,DAGM,mean,Bayes-PFL,Z-M,P-AUROC,95.9,U
T2,DAGM,mean,Bayes-PFL,Z-M,P-F1-max,49.8,U
T2,DAGM,mean,FAPrompt,Z-M,P-AUROC,98.6,U
T2,DAGM,mean,FAPrompt,Z-M,P-F1-max,60.2,U
T2,DAGM,mean,AnomalyVFM,Z-S,P-AUROC,99.4,R
T2,DAGM,mean,AnomalyVFM,Z-S,P-F1-max,61.3,R
T2,DTD-Synthetic,mean,SAA,Z-?,P-AUROC,97.9,U
T2,DTD-Synthetic,mean,SAA,Z-?,P-F1-max,71.6,U
T2,DTD-Synthetic,mean,WinCLIP,Z-?,P-AUROC,97.9,U
T2,DTD-Synthetic,mean,WinCLIP,Z-?,P-F1-max,71.6,U
T2,DTD-Synthetic,mean,AnomalyCLIP,Z-M,P-AUROC,97.9,U
T2,DTD-Synthetic,mean,AnomalyCLIP,Z-M,P-F1-max,62.2,U
T2,DTD-Synthetic,mean,AdaCLIP,Z-M,P-AUROC,97.9,U
T2,DTD-Synthetic,mean,AdaCLIP,Z-M,P-F1-max,71.6,U
T2,DTD-Synthetic,mean,AACLIP,Z-M,P-AUROC,95.8,U
T2,DTD-Synthetic,mean,AACLIP,Z-M,P-F1-max,59.6,U
T2,DTD-Synthetic,mean,Bayes-PFL,Z-M,P-AUROC,98.4,U
T2,DTD-Synthetic,mean,Bayes-PFL,Z-M,P-F1-max,65.2,U
T2,DTD-Synthetic,mean,FAPrompt,Z-M,P-AUROC,98.1,U
T2,DTD-Synthetic,mean,FAPrompt,Z-M,P-F1-max,61.9,U
T2,DTD-Synthetic,mean,AnomalyVFM,Z-S,P-AUROC,99.4,R
T2,DTD-Synthetic,mean,AnomalyVFM,Z-S,P-F1-max,66.5,R
T2,Industrial9,mean,SAA,Z-?,P-AUROC,80.1,U
T2,Industrial9,mean,SAA,Z-?,P-F1-max,34.1,U
T2,Industrial9,mean,WinCLIP,Z-?,P-AUROC,93.5,U
T2,Industrial9,mean,WinCLIP,Z-?,P-F1-max,42.9,U
T2,Industrial9,mean,AnomalyCLIP,Z-X,P-AUROC,95.1,U
T2,Industrial9,mean,AnomalyCLIP,Z-X,P-F1-max,46.0,U
T2,Industrial9,mean,AdaCLIP,Z-X,P-AUROC,95.0,U
T2,Industrial9,mean,AdaCLIP,Z-X,P-F1-max,51.0,U
T2,Industrial9,mean,AACLIP,Z-X,P-AUROC,95.0,U
T2,Industrial9,mean,AACLIP,Z-X,P-F1-max,45.1,U
T2,Industrial9,mean,Bayes-PFL,Z-X,P-AUROC,96.0,U
T2,Industrial9,mean,Bayes-PFL,Z-X,P-F1-max,43.9,U
T2,Industrial9,mean,FAPrompt,Z-X,P-AUROC,95.9,U
T2,Industrial9,mean,FAPrompt,Z-X,P-F1-max,46.6,U
T2,Industrial9,mean,AnomalyVFM,Z-S,P-AUROC,96.9,R
T2,Industrial9,mean,AnomalyVFM,Z-S,P-F1-max,44.3,R
T3,HeadCT,mean,SAA,Z-?,I-AUROC,46.8,U
T3,HeadCT,mean,SAA,Z-?,I-F1-max,68.0,U
T3,HeadCT,mean,WinCLIP,Z-?,I-AUROC,84.1,U
T3,HeadCT,mean,WinCLIP,Z-?,I-F1-max,79.8,U
T3,HeadCT,mean,AnomalyCLIP,Z-M,I-AUROC,93.0,U
T3,HeadCT,mean,AnomalyCLIP,Z-M,I-F1-max,88.4,U
T3,HeadCT,mean,AdaCLIP,Z-M+med,I-AUROC,91.4,U
T3,HeadCT,mean,AdaCLIP,Z-M+med,I-F1-max,85.2,U
T3,HeadCT,mean,AACLIP,Z-M,I-AUROC,96.9,U
T3,HeadCT,mean,AACLIP,Z-M,I-F1-max,93.1,U
T3,HeadCT,mean,Bayes-PFL,Z-M,I-AUROC,92.6,U
T3,HeadCT,mean,Bayes-PFL,Z-M,I-F1-max,86.3,U
T3,HeadCT,mean,FAPrompt,Z-M,I-AUROC,93.0,U
T3,HeadCT,mean,FAPrompt,Z-M,I-F1-max,88.2,U
T3,HeadCT,mean,AnomalyVFM,Z-S,I-AUROC,94.8,R
T3,HeadCT,mean,AnomalyVFM,Z-S,I-F1-max,90.5,R
T3,BrainMRI,mean,SAA,Z-?,I-AUROC,34.4,U
T3,BrainMRI,mean,SAA,Z-?,I-F1-max,76.7,U
T3,BrainMRI,mean,WinCLIP,Z-?,I-AUROC,89.9,U
T3,BrainMRI,mean,WinCLIP,Z-?,I-F1-max,86.9,U
T3,BrainMRI,mean,AnomalyCLIP,Z-M,I-AUROC,90.0,U
T3,BrainMRI,mean,AnomalyCLIP,Z-M,I-F1-max,86.5,U
T3,BrainMRI,mean,AdaCLIP,Z-M+med,I-AUROC,94.8,U
T3,BrainMRI,mean,AdaCLIP,Z-M+med,I-F1-max,91.2,U
T3,BrainMRI,mean,AACLIP,Z-M,I-AUROC,80.2,U
T3,BrainMRI,mean,AACLIP,Z-M,I-F1-max,91.5,U
T3,BrainMRI,mean,Bayes-PFL,Z-M,I-AUROC,95.2,U
T3,BrainMRI,mean,Bayes-PFL,Z-M,I-F1-max,94.4,U
T3,BrainMRI,mean,FAPrompt,Z-M,I-AUROC,95.5,U
T3,BrainMRI,mean,FAPrompt,Z-M,I-F1-max,93.2,U
T3,BrainMRI,mean,AnomalyVFM,Z-S,I-AUROC,92.9,R
T3,BrainMRI,mean,AnomalyVFM,Z-S,I-F1-max,92.5,R
T3,BR35H,mean,SAA,Z-?,I-AUROC,33.2,U
T3,BR35H,mean,SAA,Z-?,I-F1-max,67.3,U
T3,BR35H,mean,WinCLIP,Z-?,I-AUROC,81.6,U
T3,BR35H,mean,WinCLIP,Z-?,I-F1-max,74.4,U
T3,BR35H,mean,AnomalyCLIP,Z-M,I-AUROC,94.2,U
T3,BR35H,mean,AnomalyCLIP,Z-M,I-F1-max,86.8,U
T3,BR35H,mean,AdaCLIP,Z-M+med,I-AUROC,97.7,U
T3,BR35H,mean,AdaCLIP,Z-M+med,I-F1-max,92.4,U
T3,BR35H,mean,AACLIP,Z-M,I-AUROC,95.4,U
T3,BR35H,mean,AACLIP,Z-M,I-F1-max,90.2,U
T3,BR35H,mean,Bayes-PFL,Z-M,I-AUROC,97.0,U
T3,BR35H,mean,Bayes-PFL,Z-M,I-F1-max,93.2,U
T3,BR35H,mean,FAPrompt,Z-M,I-AUROC,96.6,U
T3,BR35H,mean,FAPrompt,Z-M,I-F1-max,90.3,U
T3,BR35H,mean,AnomalyVFM,Z-S,I-AUROC,94.4,R
T3,BR35H,mean,AnomalyVFM,Z-S,I-F1-max,90.2,R
T3,Medical-I3,mean,SAA,Z-?,I-AUROC,38.1,U
T3,Medical-I3,mean,SAA,Z-?,I-F1-max,70.7,U
T3,Medical-I3,mean,WinCLIP,Z-?,I-AUROC,85.2,U
T3,Medical-I3,mean,WinCLIP,Z-?,I-F1-max,80.4,U
T3,Medical-I3,mean,AnomalyCLIP,Z-M,I-AUROC,92.4,U
T3,Medical-I3,mean,AnomalyCLIP,Z-M,I-F1-max,87.2,U
T3,Medical-I3,mean,AdaCLIP,Z-M+med,I-AUROC,94.6,U
T3,Medical-I3,mean,AdaCLIP,Z-M+med,I-F1-max,89.6,U
T3,Medical-I3,mean,AACLIP,Z-M,I-AUROC,90.8,U
T3,Medical-I3,mean,AACLIP,Z-M,I-F1-max,91.6,U
T3,Medical-I3,mean,Bayes-PFL,Z-M,I-AUROC,94.9,U
T3,Medical-I3,mean,Bayes-PFL,Z-M,I-F1-max,91.3,U
T3,Medical-I3,mean,FAPrompt,Z-M,I-AUROC,95.0,U
T3,Medical-I3,mean,FAPrompt,Z-M,I-F1-max,90.6,U
T3,Medical-I3,mean,AnomalyVFM,Z-S,I-AUROC,94.0,R
T3,Medical-I3,mean,AnomalyVFM,Z-S,I-F1-max,91.1,R
T3,ISIC,mean,SAA,Z-?,P-AUROC,83.8,U
T3,ISIC,mean,SAA,Z-?,P-F1-max,74.2,U
T3,ISIC,mean,WinCLIP,Z-?,P-AUROC,83.3,U
T3,ISIC,mean,WinCLIP,Z-?,P-F1-max,64.1,U
T3,ISIC,mean,AnomalyCLIP,Z-M,P-AUROC,89.4,U
T3,ISIC,mean,AnomalyCLIP,Z-M,P-F1-max,71.6,U
T3,ISIC,mean,AdaCLIP,Z-M+med,P-AUROC,89.3,U
T3,ISIC,mean,AdaCLIP,Z-M+med,P-F1-max,71.4,U
T3,ISIC,mean,AACLIP,Z-M,P-AUROC,94.6,U
T3,ISIC,mean,AACLIP,Z-M,P-F1-max,80.4,U
T3,ISIC,mean,Bayes-PFL,Z-M,P-AUROC,92.3,U
T3,ISIC,mean,Bayes-PFL,Z-M,P-F1-max,76.8,U
T3,ISIC,mean,FAPrompt,Z-M,P-AUROC,90.1,U
T3,ISIC,mean,FAPrompt,Z-M,P-F1-max,72.0,U
T3,ISIC,mean,AnomalyVFM,Z-S,P-AUROC,90.8,R
T3,ISIC,mean,AnomalyVFM,Z-S,P-F1-max,74.4,R
T3,ClinicDB,mean,SAA,Z-?,P-AUROC,66.2,U
T3,ClinicDB,mean,SAA,Z-?,P-F1-max,29.1,U
T3,ClinicDB,mean,WinCLIP,Z-?,P-AUROC,74.3,U
T3,ClinicDB,mean,WinCLIP,Z-?,P-F1-max,30.7,U
T3,ClinicDB,mean,AnomalyCLIP,Z-M,P-AUROC,82.9,U
T3,ClinicDB,mean,AnomalyCLIP,Z-M,P-F1-max,42.4,U
T3,ClinicDB,mean,AdaCLIP,Z-M+med,P-AUROC,84.4,U
T3,ClinicDB,mean,AdaCLIP,Z-M+med,P-F1-max,58.2,U
T3,ClinicDB,mean,AACLIP,Z-M,P-AUROC,89.6,U
T3,ClinicDB,mean,AACLIP,Z-M,P-F1-max,54.1,U
T3,ClinicDB,mean,Bayes-PFL,Z-M,P-AUROC,89.6,U
T3,ClinicDB,mean,Bayes-PFL,Z-M,P-F1-max,51.7,U
T3,ClinicDB,mean,FAPrompt,Z-M,P-AUROC,83.2,U
T3,ClinicDB,mean,FAPrompt,Z-M,P-F1-max,43.4,U
T3,ClinicDB,mean,AnomalyVFM,Z-S,P-AUROC,92.0,R
T3,ClinicDB,mean,AnomalyVFM,Z-S,P-F1-max,57.6,R
T3,ColonDB,mean,SAA,Z-?,P-AUROC,71.8,U
T3,ColonDB,mean,SAA,Z-?,P-F1-max,31.5,U
T3,ColonDB,mean,WinCLIP,Z-?,P-AUROC,61.2,U
T3,ColonDB,mean,WinCLIP,Z-?,P-F1-max,19.6,U
T3,ColonDB,mean,AnomalyCLIP,Z-M,P-AUROC,81.9,U
T3,ColonDB,mean,AnomalyCLIP,Z-M,P-F1-max,37.5,U
T3,ColonDB,mean,AdaCLIP,Z-M+med,P-AUROC,90.4,U
T3,ColonDB,mean,AdaCLIP,Z-M+med,P-F1-max,58.2,U
T3,ColonDB,mean,AACLIP,Z-M,P-AUROC,84.1,U
T3,ColonDB,mean,AACLIP,Z-M,P-F1-max,38.1,U
T3,ColonDB,mean,Bayes-PFL,Z-M,P-AUROC,82.1,U
T3,ColonDB,mean,Bayes-PFL,Z-M,P-F1-max,39.2,U
T3,ColonDB,mean,FAPrompt,Z-M,P-AUROC,84.1,U
T3,ColonDB,mean,FAPrompt,Z-M,P-F1-max,38.8,U
T3,ColonDB,mean,AnomalyVFM,Z-S,P-AUROC,85.6,R
T3,ColonDB,mean,AnomalyVFM,Z-S,P-F1-max,42.8,R
T3,Kvasir,mean,SAA,Z-?,P-AUROC,86.2,U
T3,Kvasir,mean,SAA,Z-?,P-F1-max,65.9,U
T3,Kvasir,mean,WinCLIP,Z-?,P-AUROC,38.6,U
T3,Kvasir,mean,WinCLIP,Z-?,P-F1-max,27.0,U
T3,Kvasir,mean,AnomalyCLIP,Z-M,P-AUROC,79.0,U
T3,Kvasir,mean,AnomalyCLIP,Z-M,P-F1-max,46.2,U
T3,Kvasir,mean,AdaCLIP,Z-M+med,P-AUROC,95.0,U
T3,Kvasir,mean,AdaCLIP,Z-M+med,P-F1-max,77.1,U
T3,Kvasir,mean,AACLIP,Z-M,P-AUROC,87.3,U
T3,Kvasir,mean,AACLIP,Z-M,P-F1-max,57.3,U
T3,Kvasir,mean,Bayes-PFL,Z-M,P-AUROC,85.3,U
T3,Kvasir,mean,Bayes-PFL,Z-M,P-F1-max,54.8,U
T3,Kvasir,mean,FAPrompt,Z-M,P-AUROC,81.6,U
T3,Kvasir,mean,FAPrompt,Z-M,P-F1-max,48.8,U
T3,Kvasir,mean,AnomalyVFM,Z-S,P-AUROC,90.6,R
T3,Kvasir,mean,AnomalyVFM,Z-S,P-F1-max,63.2,R
T3,Endo,mean,SAA,Z-?,P-AUROC,79.4,U
T3,Endo,mean,SAA,Z-?,P-F1-max,51.6,U
T3,Endo,mean,WinCLIP,Z-?,P-AUROC,43.7,U
T3,Endo,mean,WinCLIP,Z-?,P-F1-max,25.3,U
T3,Endo,mean,AnomalyCLIP,Z-M,P-AUROC,84.2,U
T3,Endo,mean,AnomalyCLIP,Z-M,P-F1-max,50.3,U
T3,Endo,mean,AdaCLIP,Z-M+med,P-AUROC,96.6,U
T3,Endo,mean,AdaCLIP,Z-M+med,P-F1-max,80.1,U
T3,Endo,mean,AACLIP,Z-M,P-AUROC,90.2,U
T3,Endo,mean,AACLIP,Z-M,P-F1-max,59.7,U
T3,Endo,mean,Bayes-PFL,Z-M,P-AUROC,89.2,U
T3,Endo,mean,Bayes-PFL,Z-M,P-F1-max,57.9,U
T3,Endo,mean,FAPrompt,Z-M,P-AUROC,86.4,U
T3,Endo,mean,FAPrompt,Z-M,P-F1-max,52.7,U
T3,Endo,mean,AnomalyVFM,Z-S,P-AUROC,92.2,R
T3,Endo,mean,AnomalyVFM,Z-S,P-F1-max,64.4,R
T3,TN3K,mean,SAA,Z-?,P-AUROC,66.8,U
T3,TN3K,mean,SAA,Z-?,P-F1-max,32.6,U
T3,TN3K,mean,WinCLIP,Z-?,P-AUROC,67.2,U
T3,TN3K,mean,WinCLIP,Z-?,P-F1-max,30.0,U
T3,TN3K,mean,AnomalyCLIP,Z-M,P-AUROC,81.4,U
T3,TN3K,mean,AnomalyCLIP,Z-M,P-F1-max,47.8,U
T3,TN3K,mean,AdaCLIP,Z-M+med,P-AUROC,77.2,U
T3,TN3K,mean,AdaCLIP,Z-M+med,P-F1-max,41.9,U
T3,TN3K,mean,AACLIP,Z-M,P-AUROC,80.5,U
T3,TN3K,mean,AACLIP,Z-M,P-F1-max,43.0,U
T3,TN3K,mean,Bayes-PFL,Z-M,P-AUROC,85.4,U
T3,TN3K,mean,Bayes-PFL,Z-M,P-F1-max,42.4,U
T3,TN3K,mean,FAPrompt,Z-M,P-AUROC,84.4,U
T3,TN3K,mean,FAPrompt,Z-M,P-F1-max,49.2,U
T3,TN3K,mean,AnomalyVFM,Z-S,P-AUROC,89.0,R
T3,TN3K,mean,AnomalyVFM,Z-S,P-F1-max,55.6,R
T3,Medical-P6,mean,SAA,Z-?,P-AUROC,75.7,U
T3,Medical-P6,mean,SAA,Z-?,P-F1-max,47.5,U
T3,Medical-P6,mean,WinCLIP,Z-?,P-AUROC,61.4,U
T3,Medical-P6,mean,WinCLIP,Z-?,P-F1-max,32.8,U
T3,Medical-P6,mean,AnomalyCLIP,Z-M,P-AUROC,83.1,U
T3,Medical-P6,mean,AnomalyCLIP,Z-M,P-F1-max,49.3,U
T3,Medical-P6,mean,AdaCLIP,Z-M+med,P-AUROC,88.8,U
T3,Medical-P6,mean,AdaCLIP,Z-M+med,P-F1-max,64.5,U
T3,Medical-P6,mean,AACLIP,Z-M,P-AUROC,87.7,U
T3,Medical-P6,mean,AACLIP,Z-M,P-F1-max,55.4,U
T3,Medical-P6,mean,Bayes-PFL,Z-M,P-AUROC,87.3,U
T3,Medical-P6,mean,Bayes-PFL,Z-M,P-F1-max,53.8,U
T3,Medical-P6,mean,FAPrompt,Z-M,P-AUROC,85.0,U
T3,Medical-P6,mean,FAPrompt,Z-M,P-F1-max,50.8,U
T3,Medical-P6,mean,AnomalyVFM,Z-S,P-AUROC,90.0,R
T3,Medical-P6,mean,AnomalyVFM,Z-S,P-F1-max,59.7,R
T4,MVTec AD,mean,PatchCore,1N+?,I-AUROC,83.4,U
T4,MVTec AD,mean,PatchCore,2N+?,I-AUROC,86.3,U
T4,MVTec AD,mean,PatchCore,4N+?,I-AUROC,88.8,U
T4,VisA,mean,PatchCore,1N+?,I-AUROC,79.9,U
T4,VisA,mean,PatchCore,2N+?,I-AUROC,81.6,U
T4,VisA,mean,PatchCore,4N+?,I-AUROC,85.3,U
T4,MVTec AD,mean,WinCLIP+,1N+?,I-AUROC,93.1,U
T4,MVTec AD,mean,WinCLIP+,2N+?,I-AUROC,94.4,U
T4,MVTec AD,mean,WinCLIP+,4N+?,I-AUROC,95.2,U
T4,VisA,mean,WinCLIP+,1N+?,I-AUROC,83.8,U
T4,VisA,mean,WinCLIP+,2N+?,I-AUROC,84.6,U
T4,VisA,mean,WinCLIP+,4N+?,I-AUROC,87.3,U
T4,MVTec AD,mean,PromptAD,1N+?,I-AUROC,94.6,U
T4,MVTec AD,mean,PromptAD,2N+?,I-AUROC,95.7,U
T4,MVTec AD,mean,PromptAD,4N+?,I-AUROC,96.6,U
T4,VisA,mean,PromptAD,1N+?,I-AUROC,86.9,U
T4,VisA,mean,PromptAD,2N+?,I-AUROC,88.3,U
T4,VisA,mean,PromptAD,4N+?,I-AUROC,89.1,U
T4,MVTec AD,mean,INP-Former,1N+?,I-AUROC,96.1,U
T4,MVTec AD,mean,INP-Former,2N+?,I-AUROC,97.0,U
T4,MVTec AD,mean,INP-Former,4N+?,I-AUROC,97.6,U
T4,VisA,mean,INP-Former,1N+?,I-AUROC,91.4,U
T4,VisA,mean,INP-Former,2N+?,I-AUROC,94.6,U
T4,VisA,mean,INP-Former,4N+?,I-AUROC,96.4,U
T4,MVTec AD,mean,AnomalyVFM,1N+S,I-AUROC,97.2,50updates;R
T4,MVTec AD,mean,AnomalyVFM,2N+S,I-AUROC,97.9,50updates;R
T4,MVTec AD,mean,AnomalyVFM,4N+S,I-AUROC,98.2,50updates;R
T4,VisA,mean,AnomalyVFM,1N+S,I-AUROC,93.8,50updates;R
T4,VisA,mean,AnomalyVFM,2N+S,I-AUROC,94.2,50updates;R
T4,VisA,mean,AnomalyVFM,4N+S,I-AUROC,94.5,50updates;R
T5,Industrial9,mean,AnomalyVFM/FLUX>QWEN-Image,Z-S,dI-AUROC,-0.1,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>QWEN-Image,Z-S,dI-F1-max,+0.1,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>QWEN-Image,Z-S,dP-AUROC,-0.5,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>QWEN-Image,Z-S,dP-F1-max,-0.2,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>WAN,Z-S,dI-AUROC,-0.4,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>WAN,Z-S,dI-F1-max,-0.8,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>WAN,Z-S,dP-AUROC,-2.1,delta;R
T5,Industrial9,mean,AnomalyVFM/FLUX>WAN,Z-S,dP-F1-max,-1.0,delta;R
T5,Industrial9,mean,AnomalyVFM/No Filtering,Z-S,dI-AUROC,-3.8,delta;R
T5,Industrial9,mean,AnomalyVFM/No Filtering,Z-S,dI-F1-max,-2.7,delta;R
T5,Industrial9,mean,AnomalyVFM/No Filtering,Z-S,dP-AUROC,-14.6,delta;R
T5,Industrial9,mean,AnomalyVFM/No Filtering,Z-S,dP-F1-max,-18.7,delta;R
T5,Industrial9,mean,AnomalyVFM/No Foreground Selection,Z-S,dI-AUROC,-1.4,delta;R
T5,Industrial9,mean,AnomalyVFM/No Foreground Selection,Z-S,dI-F1-max,-0.8,delta;R
T5,Industrial9,mean,AnomalyVFM/No Foreground Selection,Z-S,dP-AUROC,-5.8,delta;R
T5,Industrial9,mean,AnomalyVFM/No Foreground Selection,Z-S,dP-F1-max,-12.3,delta;R
T5,Industrial9,mean,AnomalyVFM/No Confidence Loss,Z-S,dI-AUROC,-0.6,delta;R
T5,Industrial9,mean,AnomalyVFM/No Confidence Loss,Z-S,dI-F1-max,-0.1,delta;R
T5,Industrial9,mean,AnomalyVFM/No Confidence Loss,Z-S,dP-AUROC,-2.0,delta;R
T5,Industrial9,mean,AnomalyVFM/No Confidence Loss,Z-S,dP-F1-max,-6.3,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>AdaLN,Z-S,dI-AUROC,-0.7,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>AdaLN,Z-S,dI-F1-max,-1.0,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>AdaLN,Z-S,dP-AUROC,-2.9,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>AdaLN,Z-S,dP-F1-max,-1.9,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>VPT,Z-S,dI-AUROC,-1.0,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>VPT,Z-S,dI-F1-max,+1.2,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>VPT,Z-S,dP-AUROC,-0.5,delta;R
T5,Industrial9,mean,AnomalyVFM/LoRA>VPT,Z-S,dP-F1-max,+4.0,delta;R
T5,Industrial9,mean,AnomalyVFM,Z-S,I-AUROC,94.1,R
T5,Industrial9,mean,AnomalyVFM,Z-S,I-F1-max,87.6,R
T5,Industrial9,mean,AnomalyVFM,Z-S,P-AUROC,96.9,R
T5,Industrial9,mean,AnomalyVFM,Z-S,P-F1-max,44.3,R
T6,not-stated,mean,Bayes-PFL,zero-shot,Inference-ms,208.5,A100
T6,not-stated,mean,AdaCLIP,zero-shot,Inference-ms,82.4,A100
T6,not-stated,mean,AnomalyVFM,zero-shot,Inference-ms,20.5,A100
S1,Industrial9,mean,AACLIP,Z-X,I-AUROC,86.1,U
S1,Industrial9,mean,AACLIP,Z-X,I-F1-max,81.4,U
S1,Industrial9,mean,AACLIP,Z-X,P-AUROC,95.0,U
S1,Industrial9,mean,AACLIP,Z-X,P-F1-max,45.1,U
S1,Industrial9,mean,AACLIP,Z-S,I-AUROC,85.6,retrained;U
S1,Industrial9,mean,AACLIP,Z-S,dI-AUROC,-0.5,printed
S1,Industrial9,mean,AACLIP,Z-S,I-F1-max,81.1,retrained;U
S1,Industrial9,mean,AACLIP,Z-S,dI-F1-max,-0.3,printed
S1,Industrial9,mean,AACLIP,Z-S,P-AUROC,93.5,retrained;U
S1,Industrial9,mean,AACLIP,Z-S,dP-AUROC,-1.5,printed
S1,Industrial9,mean,AACLIP,Z-S,P-F1-max,44.2,retrained;U
S1,Industrial9,mean,AACLIP,Z-S,dP-F1-max,-0.9,printed
S1,Industrial9,mean,AnomalyCLIP,Z-X,I-AUROC,87.6,U
S1,Industrial9,mean,AnomalyCLIP,Z-X,I-F1-max,83.6,U
S1,Industrial9,mean,AnomalyCLIP,Z-X,P-AUROC,95.1,U
S1,Industrial9,mean,AnomalyCLIP,Z-X,P-F1-max,46.0,U
S1,Industrial9,mean,AnomalyCLIP,Z-S,I-AUROC,87.5,retrained;U
S1,Industrial9,mean,AnomalyCLIP,Z-S,dI-AUROC,-0.1,printed
S1,Industrial9,mean,AnomalyCLIP,Z-S,I-F1-max,82.5,retrained;U
S1,Industrial9,mean,AnomalyCLIP,Z-S,dI-F1-max,-1.1,printed
S1,Industrial9,mean,AnomalyCLIP,Z-S,P-AUROC,95.3,retrained;U
S1,Industrial9,mean,AnomalyCLIP,Z-S,dP-AUROC,0.3,printed
S1,Industrial9,mean,AnomalyCLIP,Z-S,P-F1-max,45.8,retrained;U
S1,Industrial9,mean,AnomalyCLIP,Z-S,dP-F1-max,-0.2,printed
S1,Industrial9,mean,FAPrompt,Z-X,I-AUROC,88.1,U
S1,Industrial9,mean,FAPrompt,Z-X,I-F1-max,84.1,U
S1,Industrial9,mean,FAPrompt,Z-X,P-AUROC,95.9,U
S1,Industrial9,mean,FAPrompt,Z-X,P-F1-max,46.6,U
S1,Industrial9,mean,FAPrompt,Z-S,I-AUROC,88.5,retrained;U
S1,Industrial9,mean,FAPrompt,Z-S,dI-AUROC,0.4,printed
S1,Industrial9,mean,FAPrompt,Z-S,I-F1-max,84.4,retrained;U
S1,Industrial9,mean,FAPrompt,Z-S,dI-F1-max,0.3,printed
S1,Industrial9,mean,FAPrompt,Z-S,P-AUROC,96.2,retrained;U
S1,Industrial9,mean,FAPrompt,Z-S,dP-AUROC,0.3,printed
S1,Industrial9,mean,FAPrompt,Z-S,P-F1-max,45.9,retrained;U
S1,Industrial9,mean,FAPrompt,Z-S,dP-F1-max,-0.7,printed
S1,Industrial9,mean,AdaCLIP,Z-X,I-AUROC,89.6,U
S1,Industrial9,mean,AdaCLIP,Z-X,I-F1-max,87.5,U
S1,Industrial9,mean,AdaCLIP,Z-X,P-AUROC,95.0,U
S1,Industrial9,mean,AdaCLIP,Z-X,P-F1-max,51.0,U
S1,Industrial9,mean,AdaCLIP,Z-S,I-AUROC,87.1,retrained;U
S1,Industrial9,mean,AdaCLIP,Z-S,dI-AUROC,-2.5,printed
S1,Industrial9,mean,AdaCLIP,Z-S,I-F1-max,84.9,retrained;U
S1,Industrial9,mean,AdaCLIP,Z-S,dI-F1-max,-2.6,printed
S1,Industrial9,mean,AdaCLIP,Z-S,P-AUROC,92.9,retrained;U
S1,Industrial9,mean,AdaCLIP,Z-S,dP-AUROC,-2.1,printed
S1,Industrial9,mean,AdaCLIP,Z-S,P-F1-max,47.9,retrained;U
S1,Industrial9,mean,AdaCLIP,Z-S,dP-F1-max,-3.1,printed
S1,Industrial9,mean,Bayes-PFL,Z-X,I-AUROC,90.8,U
S1,Industrial9,mean,Bayes-PFL,Z-X,I-F1-max,85.1,U
S1,Industrial9,mean,Bayes-PFL,Z-X,P-AUROC,96.0,U
S1,Industrial9,mean,Bayes-PFL,Z-X,P-F1-max,43.9,U
S1,Industrial9,mean,Bayes-PFL,Z-S,I-AUROC,91.2,retrained;U
S1,Industrial9,mean,Bayes-PFL,Z-S,dI-AUROC,0.4,printed
S1,Industrial9,mean,Bayes-PFL,Z-S,I-F1-max,85.6,retrained;U
S1,Industrial9,mean,Bayes-PFL,Z-S,dI-F1-max,0.5,printed
S1,Industrial9,mean,Bayes-PFL,Z-S,P-AUROC,96.1,retrained;U
S1,Industrial9,mean,Bayes-PFL,Z-S,dP-AUROC,0.1,printed
S1,Industrial9,mean,Bayes-PFL,Z-S,P-F1-max,43.8,retrained;U
S1,Industrial9,mean,Bayes-PFL,Z-S,dP-F1-max,-0.1,printed
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-B,Z-S,dI-AUROC,-1.8,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-B,Z-S,dI-F1-max,-1.9,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-B,Z-S,dP-AUROC,-1.2,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-B,Z-S,dP-F1-max,-2.5,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-H,Z-S,dI-AUROC,-0.6,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-H,Z-S,dI-F1-max,-0.4,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-H,Z-S,dP-AUROC,-0.8,delta;R
S3,Industrial9,mean,AnomalyVFM/ViT-L>ViT-H,Z-S,dP-F1-max,-2.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>32,Z-S,dI-AUROC,-0.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>32,Z-S,dI-F1-max,0.0,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>32,Z-S,dP-AUROC,-0.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>32,Z-S,dP-F1-max,+0.4,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>128,Z-S,dI-AUROC,0.0,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>128,Z-S,dI-F1-max,+0.1,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>128,Z-S,dP-AUROC,-0.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Rank 64>128,Z-S,dP-F1-max,-0.2,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: QKV and Proj,Z-S,dI-AUROC,-0.1,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: QKV and Proj,Z-S,dI-F1-max,+0.2,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: QKV and Proj,Z-S,dP-AUROC,-0.2,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: QKV and Proj,Z-S,dP-F1-max,-0.2,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Norm Layers,Z-S,dI-AUROC,-0.1,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Norm Layers,Z-S,dI-F1-max,-0.4,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Norm Layers,Z-S,dP-AUROC,-0.4,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Norm Layers,Z-S,dP-F1-max,-1.1,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Linear Layers,Z-S,dI-AUROC,-0.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Linear Layers,Z-S,dI-F1-max,-1.3,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Linear Layers,Z-S,dP-AUROC,-0.1,delta;R
S3,Industrial9,mean,AnomalyVFM/LoRA Positions: All Linear Layers,Z-S,dP-F1-max,-0.5,delta;R
S3,Industrial9,mean,AnomalyVFM,Z-S,I-AUROC,94.1,R
S3,Industrial9,mean,AnomalyVFM,Z-S,I-F1-max,87.6,R
S3,Industrial9,mean,AnomalyVFM,Z-S,P-AUROC,96.9,R
S3,Industrial9,mean,AnomalyVFM,Z-S,P-F1-max,44.3,R
```

```csv
dataset,role,split_or_subset,location,notes
AnomalyVFM synthetic dataset,auxiliary-train,default described as 10000 images; pair and retained-count semantics unspecified,Sections 3 and 5.2; Supplementary D and Table S2,FLUX generation; IS-Net foreground; DINOv2 masks/filtering; paper reports 100 objects and 204 anomalies
MVTec AD,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Zero-shot AnomalyVFM uses synthetic auxiliary data
VisA,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Zero-shot AnomalyVFM uses synthetic auxiliary data
BTAD,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Zero-shot AnomalyVFM uses synthetic auxiliary data
MPDD,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Zero-shot AnomalyVFM uses synthetic auxiliary data
Real-IAD,test,evaluation subset sizes and view handling unspecified,Section 5.1; Tables 1-2,Printed as RealIAD in Table 2
KSDD,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Also called Kolektor surface-defect dataset in cited source
KSDD2,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Zero-shot AnomalyVFM uses synthetic auxiliary data
DAGM,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Category-level results not supplied
DTD-Synthetic,test,evaluation subset sizes unspecified,Section 5.1; Tables 1-2,Printed as DTD in Table 2; distinct from merely using DTD textures
HeadCT,test,image-level evaluation; subset sizes unspecified,Section 5.1; Table 3,No medical detector adaptation reported for AnomalyVFM
BrainMRI,test,image-level evaluation; subset sizes unspecified,Section 5.1; Table 3,No medical detector adaptation reported for AnomalyVFM
BR35H,test,image-level evaluation; subset sizes unspecified,Section 5.1; Table 3,No medical detector adaptation reported for AnomalyVFM
ISIC,test,pixel-level evaluation; version and subset sizes unspecified,Section 5.1; Table 3,No medical detector adaptation reported for AnomalyVFM
ClinicDB,test,pixel-level evaluation; subset sizes unspecified,Section 5.1; Table 3,Current README calls this CVC-ClinicDB
ColonDB,test,pixel-level evaluation; subset sizes unspecified,Section 5.1; Table 3,Current README calls this CVC-ColonDB
Kvasir,test,pixel-level evaluation; subset sizes unspecified,Section 5.1; Table 3,Cites Kvasir-SEG
Endo,test,pixel-level evaluation; subset sizes unspecified,Section 5.1; Table 3,Cites EndoTect
TN3K,test,pixel-level evaluation; subset sizes unspecified,Section 5.1; Table 3,Thyroid nodule segmentation dataset
VisA,auxiliary-train,test split for conventional auxiliary-trained MVTec AD evaluations,Sections 5.1 and 5.3,Explicit Table 1 route; individual main-table baseline settings incomplete
MVTec AD,auxiliary-train,test split for conventional auxiliary-trained evaluations on other datasets,Sections 5.1 and 5.3,Explicit Table 1 route; avoid source-derived test contamination
Unspecified auxiliary medical datasets,auxiliary-train,AdaCLIP medical-comparison training,Table 3 caption,Dataset identities and splits not supplied here
MVTec AD,train,1 or 2 or 4 normal target samples; sampling and source split unspecified,Section 5.5; Table 4,AnomalyVFM receives 50 additional adaptation iterations
VisA,train,1 or 2 or 4 normal target samples; sampling and source split unspecified,Section 5.5; Table 4,AnomalyVFM receives 50 additional adaptation iterations
```

```csv
statement,location,kind
Generating the synthetic auxiliary dataset takes approximately one day on an A100,Section 6; Supplementary A,stated-limitation
Accurate adherence to an anomaly prompt remains unresolved for image generation,Section 3; Supplementary E,unsolved-case
Some normal-looking generations survive the filtering procedure,Supplementary B; Figure S1,unsolved-case
Synthetic anomaly-mask estimation can be improved,Supplementary B,future-work
Image filtering can be improved,Supplementary B,future-work
A trained AnomalyVFM might further filter generated data,Supplementary B,future-work
The amount and content of object tags can be improved,Supplementary B,future-work
Pretrained image generators failed to make sufficiently realistic medical training images in preliminary attempts,Supplementary A,stated-limitation
Fine-tuning a generator on auxiliary medical images may improve medical synthetic data,Supplementary A,future-work
Increase the vocabulary beyond the tested 100 object tags,Supplementary E,future-work
Further scaling beyond the tested 10000 images may improve performance,Supplementary E,future-work
More object tags and images might make ViT-H preferable,Supplementary E,future-work
Improve synthetic defect realism,Section 7,future-work
Improve labels resulting from the generation process,Section 7,future-work
Integrate monocular depth models such as Marigold for zero-shot RGB-D anomaly detection,Section 7,future-work
Use AnomalyVFM as a backbone for future few-shot models,Section 7,future-work
Use AnomalyVFM as a backbone for future full-shot models,Section 7,future-work
```

## Audit log
- Read the complete note, grade, inventory, supplied LaTeX and PDF text; inspected every specified figure/table image: PDF pages 1, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18 and 19. Applied READER_BRIEF §3c and §6, with the requested patch-only output.
- Items completed:
  - I008 → §2: prior head-only adaptation with unchanged internal representations.
  - I010 → §3: FLUX’s flow-matching characterization.
  - I029 → §3: shared mask/acceptance threshold.
  - I031 → §3: all specified Figure 2 object examples.
  - I049 → §8: remote control, cabbage, potato and onion failure examples.
  - I088 → §6: simple-decoder training with unchanged internal representations.
  - I093 → §2: few-shot adaptation without architecture changes.
  - I095 → §4: missing few-shot losses, trainable components, learning rate and synthetic-data mixing.
  - I096 → §4: missing matched backbone/resolution/compute conditions, incomplete per-method auxiliary exceptions and rerun/import provenance.
  - I097 → §2: SAA’s GroundingDINO/SAM combination and handcrafted prompts.
  - I161 → §5: medical mean comparison against medically trained AdaCLIP and strongest non-medically-trained comparator AACLIP.
  - I163 → §6: authors’ sharper-than-Bayes-PFL and successful-where-AdaCLIP-fails claims, limited to qualitative examples.
  - I181 → §6: whole-image foreground-mask control and authors’ background-learning explanation.
  - I188 → §6: authors’ VLM/diversity interpretation, qualified by the tested controls.
  - I197 → §6: unvalidated global-versus-local information-flow hypothesis.
  - I205 → §6: authors’ comparison of synthetic object diversity with MVTec AD.
  - I209 → §6: comparable training-set size as the reason for stopping image-count scaling.
  - I215 → §7: reuse across VFMs and shorter generation with fewer images.
  - I223 → §10: both MVTec AD and VisA checkpoints, including direct reuse of training images and derivatives.
  - I224 → §8: all missing deployment/calibration/field-validation evidence.
  - I226 → §4: missing category weighting and pooled-versus-per-image pixel aggregation.
  - I227 → §4: missing complete counts, version/subset manifests and Real-IAD view/group handling.
  - I228 → §4: missing evaluation interpolation, normalization, cropping/tiling and map postprocessing.
  - I229 → §4: missing F1-max threshold selection and deployment transfer.
  - I234 → §3: missing annotation checkpoint, feature layers, feature-map resolution and mask resizing.
  - I243 → §9: missing paper-linked code/checkpoint/dataset identifiers.
  - I245 → §9: all four README instruction categories, inspected without execution.
  - I247 → §9: RADIO filename and listing size; no weight download or testing.
  - I248 → §9: dataset archive filename and archive-specific size; MIT metadata and no download.
  - I250 → §9: paper/website licence distinction, without inferring code/weight licensing.
- Error corrected / over-claim softened: §3’s “independently sample” → uniform width/height sampling with independence explicitly unspecified; §3, Equation 2, p.3 provides uniform marginals only.
- Interpretive qualifications: VLM diversity and global/local information-flow explanations remain author interpretations; qualitative map superiority remains example-specific. Existing table/prose and vocabulary-count conflicts remain unresolved and preserved.
- Numerical handling: no existing table value or §15 numeric CSV record changed. The additional AACLIP comparison is explicitly reader arithmetic on Table 3, not an invented author-reported measurement.
- Patch validation: the merge script’s parsing/application functions were checked in memory; section targets and the unique FIND matched, and all existing CSV blocks remained unchanged.
- Inventory items rejected: none. I245, I247, I248 and I250 were checked against linked official external resources rather than attributed to the paper; current checks do not reconstruct a historical website snapshot.
- Not performed: installations, artifact downloads, model execution, benchmark reproduction, a fresh full-inventory re-grade, repository edits or git-state changes.
