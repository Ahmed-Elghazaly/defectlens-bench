# Dataset Research Ledger

**Audit date:** 2026-10-05  
**Scope:** industrial anomaly detection, multimodal reasoning, instruction data, and robustness benchmarks.

This Markdown version preserves the researched YAML content while making it easier to review. Where public sources do not provide a definitive fact, the corresponding field explicitly says so rather than guessing.

## Contents

- [MVTec AD](#mvtec-ad)
- [VisA](#visa)
- [MPDD](#mpdd)
- [BTAD](#btad)
- [DTD Synthetic](#dtd-synthetic)
- [DAGM 2007](#dagm-2007)
- [KSDD2](#ksdd2)
- [MVTec AD 2](#mvtec-ad-2)
- [MVTec LOCO AD](#mvtec-loco-ad)
- [GoodsAD](#goodsad)
- [Real-IAD](#real-iad)
- [Real-IAD D³](#real-iad-d3)
- [Kaputt](#kaputt)
- [MVTec 3D-AD (RGB)](#mvtec-3d-ad-rgb)
- [MIAD](#miad)
- [3CAD](#3cad)
- [CableInspect-AD](#cableinspect-ad)
- [WFDD](#wfdd)
- [Texture-AD](#texture-ad)
- [MANTA](#manta)
- [Defect Spectrum](#defect-spectrum)
- [Medical ×10](#medical-x10)
- [MMAD](#mmad)
- [MMAD-BBox](#mmad-bbox)
- [VisA-D&R](#visa-dandr)
- [Anomaly-Instruct-125K](#anomaly-instruct-125k)
- [MMR-AD](#mmr-ad)
- [Expert-AD](#expert-ad)
- [Chat-AD](#chat-ad)
- [RobustMAD](#robustmad)

## Overview

| Dataset | Kind | Categories | Images / Samples | Status |
|---|---|---|---|---|
| **MVTec AD** | perception (industrial) | 15 (10 objects, 5 textures) | 5,354 total (4,096 normal, 1,258 anomalous) | verified and refreshed 2026-10-05 |
| **VisA** | perception (industrial) | 12 | 10,821 total (9,621 normal / 1,200 anomalous) | verified and refreshed 2026-10-05 |
| **MPDD** | perception (industrial) | 6 | 1,346 total = 1,064 normal + 282 anomalous | verified and corrected 2026-10-05 |
| **BTAD** | perception (industrial) | 3 | 2,540 RGB samples in the released train/test benchmark (2,250 normal + 290 anomalous). The frequently quoted 2,830 figure appears to count the 290 ground-truth mask files in addition to RGB samples. | verified and corrected 2026-10-05; note the 2,540-vs-2,830 counting ambiguity |
| **DTD Synthetic** | perception (textures, synthetic defects) | 12 | 2,504 total = 1,200 normal train + 357 normal test + 947 anomalous test | verified counts/splits 2026-10-05; redistribution licence remains explicitly unresolved upstream |
| **DAGM 2007** | perception (textures, synthetic defects) | 10 texture classes | 16,100 total = 14,000 normal + 2,100 defective | verified statistics/split 2026-10-05; original licence wording remains non-canonical |
| **KSDD2** | perception (industrial surfaces) | 1 | 3,335 total = 2,979 normal + 356 defective | verified and completed 2026-10-05 |
| **MVTec AD 2** | perception (industrial, hard) | 8 scenarios | 8,004 stored images across train, validation, test_public, test_private and test_private_mixed; test_private_mixed depicts the same private scenes under altered illumination | verified and completed 2026-10-05 |
| **MVTec LOCO AD** | perception (logical + structural anomalies) | 5 | 3,644 total | verified and completed 2026-10-05 |
| **GoodsAD** | perception (retail goods) | 6 categories / 484 distinct goods | 6,124 total | verified statistics/access 2026-10-05; dataset-image licence explicitly unresolved |
| **Real-IAD** | perception (industrial, large, multi-view) | 30 | 151,050 total = 99,721 normal + 51,329 anomalous | verified and refreshed 2026-10-05 |
| **Real-IAD D³** | perception (RGB + pseudo-3D + point cloud) | 20 source categories; paper reports 69 fine-grained defect categories, while current release manifests expose 10 normalized defect-type labels | paper headline: 8,450 benchmark samples (5,000 normal / 3,450 anomalous). Current released manifests enumerate 10,938 entries, of which 10,874 have resolvable RGB captures after excluding 64 null image_path records. | verified 2026-10-05 with paper-vs-release counting discrepancy documented |
| **Kaputt** | perception (retail logistics damage) | 48,376 unique items; 10 material labels; 7 defect types | 238,421 images total; 100,267 annotated query images (29,316 defective) plus reference imagery | verified and completed 2026-10-05 |
| **MVTec 3D-AD (RGB)** | perception (RGB subset of paired RGB + 3D benchmark) | 10 | 4,147 paired samples = 2,656 train + 294 validation + 1,197 test | verified and completed 2026-10-05 |
| **MIAD** | perception (synthetic outdoor maintenance scenes) | 7 scenarios (6 represented in the project's MMR-AD subset) | 105,000 total = 87,500 normal + 17,500 anomalous | verified and completed 2026-10-05 |
| **3CAD** | perception (3C electronics parts) | 8 | 27,039 total | verified statistics 2026-10-05; licence unresolved; duplicate warning retained |
| **CableInspect-AD** | perception (power-line cables) | 3 cables / 7 defect types | 4,798 high-resolution images containing 6,023 annotated anomaly instances | verified and completed 2026-10-05 |
| **WFDD** | perception (woven fabrics) | 4 | 4,101 released image records; 3,942 byte-distinct images in an independent hash audit | verified and completed 2026-10-05; upstream split contamination documented |
| **Texture-AD** | perception (textures) | 39 subclasses = 15 cloth + 14 wafer + 10 metal (24 represented in the project's MMR-AD subset) | 43,555 in the audited benchmark release | verified and completed 2026-10-05; source-dependence caveat documented |
| **MANTA** | perception + visual-text (tiny objects, five-view) | 38 categories across 5 domains | paper: 137,338 multi-view object samples = 128,721 normal + 8,617 anomalous (equivalent to 686,690 single camera views). Audited downloadable release: 135,365 object montages; the 1,973-sample shortfall versus the paper is unresolved, while all 8,617 anomalous masks are present. | verified 2026-10-05; paper-vs-released-file count discrepancy and hosting-licence conflict explicitly documented |
| **Defect Spectrum** | re-annotation (refined masks + captions) | inherits categories from the four source datasets | 13,069 annotation/image rows in the public Hugging Face release | verified and completed 2026-10-05; annotation/code-vs-source-image licensing distinction documented |
| **Medical ×10** | perception (medical; 10 evaluation datasets) | 10 source datasets | 8,198 evaluation images in the AnomalyCLIP protocol: HeadCT 200; BrainMRI 253; Br35H 3,000; COVID-19 1,560; ISIC 379; CVC-ColonDB 380; CVC-ClinicDB 612; Kvasir 1,000; Endo 200; TN3K 614 | verified protocol/counts 2026-10-05; source-specific licensing must be tracked per medical dataset |
| **MMAD** | reasoning benchmark (industrial multimodal multiple-choice QA) | 8,366 source images: DS-MVTec 1,670 + MVTec AD 21 + MVTec LOCO-AD 1,566 + VisA 2,141 + GoodsAD 2,968 | 8,366 source images; masks are available for 5,074 anomalous images in the released benchmark | verified and refreshed 2026-10-05 |
| **MMAD-BBox** | reasoning benchmark extension (box localisation) | not publicly enumerated because the MMAD-BBox payload/manifests have not been released | not publicly released; no downloadable image/annotation manifest is available as of 2026-10-05 | verified unavailable 2026-10-05 |
| **VisA-D&R** | reasoning benchmark (descriptions + reasoning) | 10 | 1,761 = 761 normal + 1,000 anomalous | verified counts/purpose 2026-10-05; annotation-package licence remains unstated |
| **Anomaly-Instruct-125K** | instruction data (multimodal anomaly reasoning) | inherits categories from six source families; WebAD is broad web imagery rather than a fixed industrial class taxonomy | ~125k instruction samples, not necessarily ~125k unique underlying images; exact unique-image count is not published as a canonical statistic | verified construction 2026-10-05; aggregate redistribution rights remain mixed |
| **MMR-AD** | reasoning training data (image + normal reference + boxes + chain-of-thought) | 188 product categories; 395 anomaly types | 127,137 samples/images in the current Hugging Face dataset card | verified and refreshed 2026-10-05; supersedes the older 124,375 / 187-category snapshot in the original ledger |
| **Expert-AD** | reasoning training data | drawn from Real-IAD (30 source categories); exact represented category coverage cannot be independently verified because the data payload is absent | ~5,900 Q&A/sample pairs reported by the paper/project; payload is not downloadable for recounting | verified unavailable as a usable dataset 2026-10-05 |
| **Chat-AD** | instruction data | 327 categories reported by the AD-Copilot project/paper | 620k+ multimodal instruction samples reported; downloadable manifests are unavailable for independent recounting | verified unavailable 2026-10-05 |
| **RobustMAD** | reasoning robustness benchmark | 410 curated images covering 20 object types; 39 object-condition labels; 4 knowledge-robustness categories; 3 visual-quality conditions (original, motion blur, low light) | 410 curated source images, each evaluated in original and degraded visual conditions | verified and completed 2026-10-05 |

---

## MVTec AD

| Field | Details |
|---|---|
| **Kind** | perception (industrial) |
| **Content** | industrial objects and textures with real defects; canonical industrial visual anomaly-detection benchmark |
| **Categories** | 15 (10 objects, 5 textures) |
| **Images / Samples** | 5,354 total (4,096 normal, 1,258 anomalous) |
| **Annotations** | image-level normal/anomalous label; pixel-precise masks for all anomalous test images; anomaly subtype encoded by test folder |
| **Splits** | official: train 3,629 normal-only / test 1,725 = 467 normal + 1,258 anomalous |
| **Download Size** | ~4.9 GB compressed in common public distributions; the MVTec landing page does not currently publish a precise archive byte count |
| **Licence** | CC BY-NC-SA 4.0 (non-commercial) |
| **Access** | MVTec dataset page; download requires accepting the dataset terms/form |
| **Project Role** | main evaluation; auxiliary training when evaluating on other datasets (MVTec -> others) |
| **Leakage / Contamination Notes** | MMAD source (also via Defect Spectrum DS-MVTec); MMR-AD 'mvtec' subset is 97.8-100% identical to MMAD queries -> excluded from reasoner training (L1) |
| **Verification Status** | verified and refreshed 2026-10-05 |
| **Sources** | https://www.mvtec.com/research-teaching/datasets/mvtec-ad<br>https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD--A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.html |

---

## VisA

| Field | Details |
|---|---|
| **Kind** | perception (industrial) |
| **Content** | complex industrial objects including PCBs, multiple-instance scenes, macaroni, capsules and other objects |
| **Categories** | 12 |
| **Images / Samples** | 10,821 total (9,621 normal / 1,200 anomalous) |
| **Annotations** | image-level labels and pixel masks; anomaly subtype is available through the category/mask metadata used by the official repository |
| **Splits** | official 1cls protocol: train/normal 8,659; test/normal 962; test/anomaly 1,200 (test total 2,162) |
| **Download Size** | ~1.93 GB compressed for the public archive (about 1.80 GiB); extracted size is larger |
| **Licence** | CC BY 4.0 (commercial use permitted subject to attribution) |
| **Access** | AWS Open Data / official Spot-the-Difference repository |
| **Project Role** | main evaluation; auxiliary training (VisA -> MVTec); base of VisA-D&R |
| **Leakage / Contamination Notes** | MMAD source; VisA-D&R images forced into the MMAD final split (rule L6); MMR-AD 'visa' subset excluded (L1) |
| **Verification Status** | verified and refreshed 2026-10-05 |
| **Sources** | https://github.com/amazon-science/spot-diff<br>https://registry.opendata.aws/visa/ |

---

## MPDD

| Field | Details |
|---|---|
| **Kind** | perception (industrial) |
| **Content** | six metal-part categories with real manufacturing defects |
| **Categories** | 6 |
| **Images / Samples** | 1,346 total = 1,064 normal + 282 anomalous |
| **Annotations** | pixel-precise binary anomaly masks; anomaly subtype is represented by anomaly folders for most categories |
| **Splits** | standard release layout: train 888 normal-only; test/validation 458 = 176 normal + 282 anomalous |
| **Download Size** | ~1.8 GB for the commonly distributed public archive; upstream README does not state an authoritative compressed byte count |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | official MPDD GitHub/release links; also linked by AnomalyCLIP |
| **Project Role** | industrial evaluation suite |
| **Leakage / Contamination Notes** | excluded from MMR-AD reasoner training (STATE known facts) |
| **Verification Status** | verified and corrected 2026-10-05 |
| **Sources** | https://github.com/stepanje/MPDD<br>https://doi.org/10.3390/s22041462 |

---

## BTAD

| Field | Details |
|---|---|
| **Kind** | perception (industrial) |
| **Content** | RGB images of three industrial products captured from industrial image-acquisition systems; real body/surface defects |
| **Categories** | 3 |
| **Images / Samples** | 2,540 RGB samples in the released train/test benchmark (2,250 normal + 290 anomalous). The frequently quoted 2,830 figure appears to count the 290 ground-truth mask files in addition to RGB samples. |
| **Annotations** | pixel-precise masks for anomalous images; normal/anomalous image labels |
| **Splits** | train 1,799 normal-only / test 741; globally 2,250 normal + 290 anomalous |
| **Download Size** | not stated by the authors as a canonical archive size on the project repository |
| **Licence** | CC BY-SA (the author repository states CC-BY-SA; version is not specified there; secondary dataset documentation labels it CC BY-SA 4.0) |
| **Access** | author VT-ADL GitHub points to the BTAD download; public |
| **Project Role** | industrial evaluation suite |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified and corrected 2026-10-05; note the 2,540-vs-2,830 counting ambiguity |
| **Sources** | https://github.com/pankajmishra000/VT-ADL<br>https://datasetninja.com/btad |

---

## DTD Synthetic

| Field | Details |
|---|---|
| **Kind** | perception (textures, synthetic defects) |
| **Content** | 12 selected Describable Textures Dataset (DTD) texture classes with synthetically inserted anomalies |
| **Categories** | 12 |
| **Images / Samples** | 2,504 total = 1,200 normal train + 357 normal test + 947 anomalous test |
| **Annotations** | binary pixel masks for synthesized anomalies; class/defect organization follows the released DTD-Synthetic benchmark |
| **Splits** | train: 100 normal images per class (1,200 total); test: 357 normal + 947 anomalous (1,304 total) |
| **Download Size** | no authoritative archive size is published on the AnomalyCLIP/paper landing pages |
| **Licence** | no standalone DTD-Synthetic data licence found; underlying DTD images are third-party web images distributed for research use, so treat this derivative benchmark as research-only unless the authors clarify redistribution rights |
| **Access** | download link referenced by AnomalyCLIP / benchmark paper (Google Drive in public reproductions) |
| **Project Role** | industrial evaluation suite |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified counts/splits 2026-10-05; redistribution licence remains explicitly unresolved upstream |
| **Sources** | https://github.com/zqhang/AnomalyCLIP<br>https://www.robots.ox.ac.uk/~vgg/data/dtd/<br>https://openaccess.thecvf.com/content/WACV2023/html/Zhou_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_WACV_2023_paper.html |

---

## DAGM 2007

| Field | Details |
|---|---|
| **Kind** | perception (textures, synthetic defects) |
| **Content** | synthetically generated grayscale textured surfaces from the DAGM 2007 industrial optical-inspection competition |
| **Categories** | 10 texture classes |
| **Images / Samples** | 16,100 total = 14,000 normal + 2,100 defective |
| **Annotations** | weak defect-region ground truth supplied as elliptical region masks rather than pixel-precise defect contours; Defect Spectrum provides refined masks for DS-DAGM |
| **Splits** | official 50/50 classwise train/test: 8,050 train + 8,050 test; approximately 1,050 defective samples in each half |
| **Download Size** | original competition archive size is not clearly published on a maintained authoritative landing page; converted mirrors vary by encoding |
| **Licence** | original competition licensing is not clearly stated on a maintained canonical page; some modern normalized mirrors label the data CC BY 4.0, so redistribution should follow the original competition terms if available |
| **Access** | public DAGM 2007 mirrors / AnomalyCLIP links |
| **Project Role** | industrial evaluation suite |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified statistics/split 2026-10-05; original licence wording remains non-canonical |
| **Sources** | https://hci.iwr.uni-heidelberg.de/content/weakly-supervised-learning-industrial-optical-inspection<br>https://github.com/zqhang/AnomalyCLIP<br>https://github.com/EnVision-Research/Defect_Spectrum |

---

## KSDD2

| Field | Details |
|---|---|
| **Kind** | perception (industrial surfaces) |
| **Content** | KolektorSDD2 real surface-defect images; successor to the earlier KolektorSDD |
| **Categories** | 1 |
| **Images / Samples** | 3,335 total = 2,979 normal + 356 defective |
| **Annotations** | pixel-level segmentation masks and image-level defect labels |
| **Splits** | official: train 2,331 = 2,085 normal + 246 defective; test 1,004 = 894 normal + 110 defective |
| **Download Size** | ~812 MB in a public normalized distribution; the official ViCoS page does not expose a stable archive byte count in page metadata |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | public download from ViCoS |
| **Project Role** | industrial evaluation suite |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://www.vicos.si/resources/kolektorsdd2/ |

---

## MVTec AD 2

| Field | Details |
|---|---|
| **Kind** | perception (industrial, hard) |
| **Content** | eight high-resolution industrial scenarios with substantially more variability, including lighting shifts; successor benchmark to MVTec AD |
| **Categories** | 8 scenarios |
| **Images / Samples** | 8,004 stored images across train, validation, test_public, test_private and test_private_mixed; test_private_mixed depicts the same private scenes under altered illumination |
| **Annotations** | pixel-precise masks for anomalous test_public images; private-test labels/masks are hidden and evaluated server-side |
| **Splits** | train 2,528 normal-only; validation 302 normal-only; test_public 1,084 = 379 normal + 705 anomalous; test_private 2,045 = 748 normal + 1,297 anomalous; test_private_mixed 2,045 paired illumination variants of the private scenes |
| **Download Size** | ~30 GB class of download in current public distributions; official page does not expose a stable single-archive byte count |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | MVTec form/download; private evaluation via benchmark.mvtec.com |
| **Project Role** | hard final test; public leaderboard submission |
| **Leakage / Contamination Notes** | private test labels are never exposed; test_private and test_private_mixed are paired views of the same underlying scenes and must not be treated as independent evidence |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2<br>https://arxiv.org/abs/2503.21622 |

---

## MVTec LOCO AD

| Field | Details |
|---|---|
| **Kind** | perception (logical + structural anomalies) |
| **Content** | five object categories with structural defects and logical anomalies such as wrong count, placement or combination |
| **Categories** | 5 |
| **Images / Samples** | 3,644 total |
| **Annotations** | image labels plus pixel-level ground-truth regions for structural/logical anomalies |
| **Splits** | official: train 1,772 normal-only; validation 304 normal-only; test 1,568 = 575 normal + 993 anomalous |
| **Download Size** | ~5.7 GB in common public distributions; exact compressed size depends on the mirror/archive |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | MVTec dataset page/form |
| **Project Role** | reported (zero-shot methods are expected to be weak on logical anomalies); MMAD source |
| **Leakage / Contamination Notes** | MMAD source; MMR-AD 'mvtecloco' subset excluded (L1) |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad<br>https://arxiv.org/abs/2205.14852 |

---

## GoodsAD

| Field | Details |
|---|---|
| **Kind** | perception (retail goods) |
| **Content** | high-resolution supermarket goods from 484 individual product identities in six categories |
| **Categories** | 6 categories / 484 distinct goods |
| **Images / Samples** | 6,124 total |
| **Annotations** | image-level and pixel-level annotations for anomalies; per-category defect/anomaly types are supplied by the dataset |
| **Splits** | train 3,136 normal-only; test 2,988 = 1,328 normal + 1,660 defective |
| **Download Size** | ~12.3 GB across the six author-provided category archives (2.9 + 1.1 + 3.0 + 1.7 + 2.2 + 1.4 GB) |
| **Licence** | dataset-specific image licence is not stated in the README; the GitHub repository itself is GPL-3.0, which should not be assumed to override rights in the image data |
| **Access** | author GitHub with OneDrive and Baidu download links |
| **Project Role** | MMAD source (reasoning evaluation through MMAD) |
| **Leakage / Contamination Notes** | MMAD source; MMR-AD 'goodsad' subset excluded (L1) |
| **Verification Status** | verified statistics/access 2026-10-05; dataset-image licence explicitly unresolved |
| **Sources** | https://github.com/jianzhang96/GoodsAD<br>https://arxiv.org/abs/2307.04956 |

---

## Real-IAD

| Field | Details |
|---|---|
| **Kind** | perception (industrial, large, multi-view) |
| **Content** | real industrial parts photographed from five camera views (C1-C5) with large appearance and defect diversity |
| **Categories** | 30 |
| **Images / Samples** | 151,050 total = 99,721 normal + 51,329 anomalous |
| **Annotations** | image label; pixel/region mask annotations and defect category metadata for anomalous samples; eight high-level defect types are reported |
| **Splits** | published UAD protocol: train 36,465 normal-only; test 114,585 = 63,256 normal + 51,329 anomalous |
| **Download Size** | ~507 GB full-resolution raw release; ~53 GB for the commonly used 1024-pixel version |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | gated Hugging Face Real-IAD/Real-IAD; access is research-oriented and requires accepting repository conditions |
| **Project Role** | final-only generalisation for perception; reasoner training source through MMR-AD |
| **Leakage / Contamination Notes** | group by physical object/sample across all five views when creating any custom split; do not split correlated views of one object across train/eval |
| **Verification Status** | verified and refreshed 2026-10-05 |
| **Sources** | https://realiad4ad.github.io/<br>https://arxiv.org/abs/2403.12580<br>https://huggingface.co/datasets/Real-IAD/Real-IAD |

---

## Real-IAD D³

| Field | Details |
|---|---|
| **Kind** | perception (RGB + pseudo-3D + point cloud) |
| **Content** | 20 real industrial electronic/connector categories with co-registered RGB, photometric-stereo/pseudo-3D, XYZ height maps and point clouds; this project uses the 2D modalities only |
| **Categories** | 20 source categories; paper reports 69 fine-grained defect categories, while current release manifests expose 10 normalized defect-type labels |
| **Images / Samples** | paper headline: 8,450 benchmark samples (5,000 normal / 3,450 anomalous). Current released manifests enumerate 10,938 entries, of which 10,874 have resolvable RGB captures after excluding 64 null image_path records. |
| **Annotations** | 2D binary masks for defective RGB captures; aligned multimodal files; defect labels; sample/object identifiers; 3D voxel/point-cloud ground truth in the full release |
| **Splits** | current release manifests: train 4,000 / validation 2,424 / test 4,450; test is 1,000 normal + 3,450 anomalous. The paper's 8,450 headline corresponds to a different counting convention, so both figures are retained explicitly. |
| **Download Size** | 278 GB full gated upstream release; a 2D RGB + photometric-stereo normalized extraction is ~20.2 GB |
| **Licence** | CC BY-NC-SA 4.0; upstream describes the release as research-purpose only |
| **Access** | gated Hugging Face Real-IAD/Real-IAD_D3 plus project page |
| **Project Role** | reasoner training candidate (2D) |
| **Leakage / Contamination Notes** | group by physical sample_id when resplitting; keep plain Real-IAD and Real-IAD D3 families on one side of any strict publisher/family holdout |
| **Verification Status** | verified 2026-10-05 with paper-vs-release counting discrepancy documented |
| **Sources** | https://realiad4ad.github.io/Real-IAD_D3/<br>https://huggingface.co/datasets/Real-IAD/Real-IAD_D3<br>https://arxiv.org/abs/2504.14221<br>https://huggingface.co/datasets/AI4Manufacturing/211 |

---

## Kaputt

| Field | Details |
|---|---|
| **Kind** | perception (retail logistics damage) |
| **Content** | Amazon logistics/product-damage benchmark with query photographs and reference photographs of the same retail item |
| **Categories** | 48,376 unique items; 10 material labels; 7 defect types |
| **Images / Samples** | 238,421 images total; 100,267 annotated query images (29,316 defective) plus reference imagery |
| **Annotations** | query-level damage severity (no/minor/major), multi-label defect type, material/item metadata and segmentation information used by the benchmark; seven defect families include penetration, deformation, actuation, deconstruction, spillage, superficial damage and missing unit |
| **Splits** | official item-disjoint train/validation/test manifests; the public project/HF card does not expose stable aggregate row counts for each split without accepting the gated data |
| **Download Size** | ~328 GB on the gated Hugging Face release |
| **Licence** | CC BY-NC-ND 4.0 plus dataset-specific Amazon research terms; the repository terms restrict use to education/scientific computer-vision research and should be treated as controlling where they are more restrictive |
| **Access** | gated Hugging Face amazon/kaputt / project page; agreement to terms required |
| **Project Role** | optional domain-shift test (reported state of the art at most 57% AUROC) |
| **Leakage / Contamination Notes** | split by unique item identity; all query/reference images of one item must remain on the same side |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://www.kaputt-dataset.com<br>https://huggingface.co/datasets/amazon/kaputt<br>https://arxiv.org/abs/2510.05903 |

---

## MVTec 3D-AD (RGB)

| Field | Details |
|---|---|
| **Kind** | perception (RGB subset of paired RGB + 3D benchmark) |
| **Content** | bagel, cable_gland, carrot, cookie, dowel, foam, peach, potato, rope and tire; every sample has co-registered RGB and 3D data, but this project uses RGB |
| **Categories** | 10 |
| **Images / Samples** | 4,147 paired samples = 2,656 train + 294 validation + 1,197 test |
| **Annotations** | pixel-level anomaly masks for defective test samples plus 3D ground truth; approximately 4-5 defect types per category |
| **Splits** | train 2,656 normal-only; validation 294 normal-only; test 1,197 = 249 normal + 948 anomalous |
| **Download Size** | ~13 GB class for the full RGB+3D public release; no authoritative RGB-only archive is published separately |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | MVTec dataset page/form; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate |
| **Leakage / Contamination Notes** | also in Anomaly-Instruct-125k |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad<br>https://arxiv.org/abs/2112.09045 |

---

## MIAD

| Field | Details |
|---|---|
| **Kind** | perception (synthetic outdoor maintenance scenes) |
| **Content** | seven rendered maintenance-inspection scenarios: electrical insulator, metal welding, photovoltaic module, wind turbine, catenary dropper, nut-and-bolt and witness mark |
| **Categories** | 7 scenarios (6 represented in the project's MMR-AD subset) |
| **Images / Samples** | 105,000 total = 87,500 normal + 17,500 anomalous |
| **Annotations** | pixel-precise binary masks for all anomalous test images; 14 defect types across the seven scenarios |
| **Splits** | per scenario: 10,000 normal train + 5,000 test (2,500 normal + 2,500 anomalous); totals train 70,000 / test 35,000 |
| **Download Size** | no stable canonical archive byte count is stated on the maintained project page; mirrors vary |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | MIAD project page/public download; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://miad-2022.github.io/<br>https://arxiv.org/abs/2211.13968 |

---

## 3CAD

| Field | Details |
|---|---|
| **Kind** | perception (3C electronics parts) |
| **Content** | eight real 3C manufacturing part categories made from aluminium, copper and iron |
| **Categories** | 8 |
| **Images / Samples** | 27,039 total |
| **Annotations** | pixel-level masks; 47 defect types across the eight categories; images may contain multiple anomalous regions/types |
| **Splits** | train 10,493 normal-only; test 16,546 = 5,084 normal + 11,462 defective |
| **Download Size** | ~2.0 GB in current normalized/MMR-AD packaging; original author-hosted package size is not stated prominently in the README |
| **Licence** | no explicit dataset licence found in the upstream 3CAD README/repository metadata; obtain author clarification before redistribution or commercial use |
| **Access** | official GitHub and linked dataset download; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate |
| **Leakage / Contamination Notes** | no protected MMAD-source overlap recorded; independent file audit reports exact duplicate images crossing upstream train/test and some cross-category duplicates, so deduplicate/group identical hashes before any clean evaluation |
| **Verification Status** | verified statistics 2026-10-05; licence unresolved; duplicate warning retained |
| **Sources** | https://github.com/EnquanYang2022/3CAD<br>https://arxiv.org/abs/2502.05761<br>https://ojs.aaai.org/index.php/AAAI/article/view/32993 |

---

## CableInspect-AD

| Field | Details |
|---|---|
| **Kind** | perception (power-line cables) |
| **Content** | three operating power-line cable types with seven expert-created/curated realistic defect types and graded severities |
| **Categories** | 3 cables / 7 defect types |
| **Images / Samples** | 4,798 high-resolution images containing 6,023 annotated anomaly instances |
| **Annotations** | image-level anomaly labels, pixel masks, bounding boxes, defect type and severity grade |
| **Splits** | no single random train/test split is the benchmark protocol; authors use cable/position-aware cross-validation with nominal few-shot/many-shot reference images to reduce spatial correlation leakage |
| **Download Size** | ~13 GB in current MMR-AD packaging; author page provides the original images + COCO annotations but does not state a stable compressed byte count |
| **Licence** | CC BY-NC-SA 4.0 for the dataset |
| **Access** | public project-page data link; COCO annotations and preprocessing code are provided; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate (tier-2 overlap noted in PLAN) |
| **Leakage / Contamination Notes** | tier-2 overlap noted in PLAN §11.1; consecutive cable frames are highly correlated, so never form a random image-level train/test split across nearby positions |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://mila-iqia.github.io/cableinspect-ad/<br>https://github.com/mila-iqia/cableinspect-ad-code<br>https://arxiv.org/abs/2409.20353 |

---

## WFDD

| Field | Details |
|---|---|
| **Kind** | perception (woven fabrics) |
| **Content** | four woven-fabric categories from the WFDD release used by GLASS |
| **Categories** | 4 |
| **Images / Samples** | 4,101 released image records; 3,942 byte-distinct images in an independent hash audit |
| **Annotations** | pixel masks for defects; grey_cloth names defect subtypes (contaminated/flecked/line/string), while the other three categories use a generic defect folder |
| **Splits** | official release: train 3,657 normal; test 444 = 203 normal + 241 anomalous |
| **Download Size** | ~681 MB in a normalized read-only packaging; upstream archive encoding may differ |
| **Licence** | MIT (upstream WFDD release distributed with GLASS) |
| **Access** | GLASS/WFDD repository; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate |
| **Leakage / Contamination Notes** | independent SHA-256 audit reports 146 of 444 test images are byte-identical to train images upstream; deduplicate before evaluation or preserve the published split only with an explicit contamination caveat |
| **Verification Status** | verified and completed 2026-10-05; upstream split contamination documented |
| **Sources** | https://github.com/cqylunlun/GLASS<br>https://huggingface.co/datasets/AI4Manufacturing/213 |

---

## Texture-AD

| Field | Details |
|---|---|
| **Kind** | perception (textures) |
| **Content** | cloth, wafer and metal texture/product subclasses designed for industrial texture anomaly detection |
| **Categories** | 39 subclasses = 15 cloth + 14 wafer + 10 metal (24 represented in the project's MMR-AD subset) |
| **Images / Samples** | 43,555 in the audited benchmark release |
| **Annotations** | pixel masks for anomalous samples; audited release notes eight anomalous cloth images with missing upstream masks |
| **Splits** | train 28,973 normal-only; test 14,582 = 7,653 normal + 6,929 anomalous |
| **Download Size** | ~27.2 GB in the audited normalized release |
| **Licence** | Apache-2.0 on the public Texture-AD benchmark repository/card; downstream use should still respect any third-party source-image terms if present |
| **Access** | Texture-AD repository/Hugging Face release; also represented inside MMR-AD |
| **Project Role** | reasoner training candidate |
| **Leakage / Contamination Notes** | independent audit reports substantial source-image dependence in patch-derived wafer/metal samples; group by original source image rather than patch file when constructing a leakage-free split |
| **Verification Status** | verified and completed 2026-10-05; source-dependence caveat documented |
| **Sources** | https://arxiv.org/abs/2409.06367<br>https://huggingface.co/datasets/texture-ad/Texture-AD-Benchmark<br>https://huggingface.co/datasets/AI4Manufacturing/212 |

---

## MANTA

| Field | Details |
|---|---|
| **Kind** | perception + visual-text (tiny objects, five-view) |
| **Content** | tiny-object anomaly data spanning agriculture, medicine, electronics, mechanics and groceries; each object is captured from five viewpoints; also includes declarative anomaly knowledge and image-text MCQs |
| **Categories** | 38 categories across 5 domains |
| **Images / Samples** | paper: 137,338 multi-view object samples = 128,721 normal + 8,617 anomalous (equivalent to 686,690 single camera views). Audited downloadable release: 135,365 object montages; the 1,973-sample shortfall versus the paper is unresolved, while all 8,617 anomalous masks are present. |
| **Annotations** | pixel masks for 8,617 anomalous visual samples; five-view grouping; text component has 875 words of declarative knowledge and ~2,000 image-text multiple-choice questions with explanations |
| **Splits** | audited downloadable release: train 109,500 normal-only; test 25,865 = 17,248 normal + 8,617 anomalous. Paper reports 137,338 total objects, so freeze counts from the exact downloaded release before experiment registration. MANTA-Tiny is a separate reduced package and must not be mixed into full-release counts. |
| **Download Size** | ~117.8 GB across the five full visual-domain Figshare parts; MANTA-Tiny ~10.1 GB; the all-categories + tiny Baidu bundle is advertised as ~128 GB; a normalized full-resolution mirror is ~129 GB |
| **Licence** | official project page: CC BY-NC-SA 4.0 and explicitly non-commercial. Hosting metadata is inconsistent (Figshare has also shown CC BY 4.0; arXiv metadata may differ), so use the restrictive non-commercial interpretation unless the authors clarify. |
| **Access** | official project page with Figshare/Baidu links; represented in MMR-AD |
| **Project Role** | deferred by the owner (TASK-50) |
| **Leakage / Contamination Notes** | appears in Chat-AD; keep all five views of a physical object together when splitting; do not mix MANTA-Tiny counts with full MANTA |
| **Verification Status** | verified 2026-10-05; paper-vs-released-file count discrepancy and hosting-licence conflict explicitly documented |
| **Sources** | https://grainnet.github.io/MANTA<br>https://arxiv.org/abs/2412.04867<br>https://huggingface.co/datasets/AI4Manufacturing/209 |

---

## Defect Spectrum

| Field | Details |
|---|---|
| **Kind** | re-annotation (refined masks + captions) |
| **Content** | refined multi-class anomaly masks and language descriptions for four upstream datasets: DS-MVTec, Apple VISION, DAGM and Cotton |
| **Categories** | inherits categories from the four source datasets |
| **Images / Samples** | 13,069 annotation/image rows in the public Hugging Face release |
| **Annotations** | refined multi-class segmentation masks plus defect descriptions/captions; source-image labels remain inherited from each upstream dataset |
| **Splits** | inherits/follows source-dataset splits; this is a re-annotation layer rather than an independent acquisition split |
| **Download Size** | ~1.95 GB on the public Hugging Face release |
| **Licence** | mixed: Hugging Face metadata labels the dataset MIT while the GitHub code repository uses Apache-2.0; neither supersedes the licences of the underlying source images, which must be respected separately |
| **Access** | public Hugging Face DefectSpectrum/Defect_Spectrum and GitHub repository |
| **Project Role** | MMAD's MVTec questions use DS-MVTec; DS-DAGM masks optional |
| **Leakage / Contamination Notes** | DS-MVTec excluded from reasoner training (L1) |
| **Verification Status** | verified and completed 2026-10-05; annotation/code-vs-source-image licensing distinction documented |
| **Sources** | https://github.com/EnVision-Research/Defect_Spectrum<br>https://huggingface.co/datasets/DefectSpectrum/Defect_Spectrum |

---

## Medical ×10

| Field | Details |
|---|---|
| **Kind** | perception (medical; 10 evaluation datasets) |
| **Content** | AnomalyCLIP medical evaluation suite: HeadCT, BrainMRI, Br35H, COVID-19, ISIC, CVC-ColonDB, CVC-ClinicDB, Kvasir, Endo and TN3K |
| **Categories** | 10 source datasets |
| **Images / Samples** | 8,198 evaluation images in the AnomalyCLIP protocol: HeadCT 200; BrainMRI 253; Br35H 3,000; COVID-19 1,560; ISIC 379; CVC-ColonDB 380; CVC-ClinicDB 612; Kvasir 1,000; Endo 200; TN3K 614 |
| **Annotations** | first four classification datasets use image-level normal/anomalous labels; the six segmentation datasets supply lesion/target masks used as anomaly masks |
| **Splits** | AnomalyCLIP uses these as zero-shot evaluation subsets rather than one unified medical train/test corpus; each source's prepared evaluation list should be frozen separately |
| **Download Size** | no single canonical combined archive; the ten datasets are downloaded from separate upstream sources linked by AnomalyCLIP |
| **Licence** | various source-specific licences/terms; there is no unified licence for the ten-dataset bundle |
| **Access** | source links and preparation scripts in AnomalyCLIP README |
| **Project Role** | final-only generalisation, cheapest first; no clinical claims |
| **Leakage / Contamination Notes** | none recorded |
| **Verification Status** | verified protocol/counts 2026-10-05; source-specific licensing must be tracked per medical dataset |
| **Sources** | https://github.com/zqhang/AnomalyCLIP |

---

## MMAD

| Field | Details |
|---|---|
| **Kind** | reasoning benchmark (industrial multimodal multiple-choice QA) |
| **Content** | industrial anomaly questions spanning nine raw question types consolidated into seven benchmark subtasks |
| **Categories** | 8,366 source images: DS-MVTec 1,670 + MVTec AD 21 + MVTec LOCO-AD 1,566 + VisA 2,141 + GoodsAD 2,968 |
| **Images / Samples** | 8,366 source images; masks are available for 5,074 anomalous images in the released benchmark |
| **Annotations** | 39,672 released question rows in current metadata; older/alternate JSON snapshots may contain 39,670, so current Hugging Face metadata is treated as canonical |
| **Splits** | no official train split: MMAD is an evaluation benchmark. Project protocol uses a custom source-image-disjoint dev/final split; standard one-shot prompting uses random_templates[0]. |
| **Download Size** | ~28.4 GB on the current Hugging Face release |
| **Licence** | CC BY-NC-SA 4.0 |
| **Access** | public Hugging Face jiang-cc/MMAD; not gated |
| **Project Role** | reasoning development and final evaluation; never trained on |
| **Leakage / Contamination Notes** | never train the reasoner on MMAD images/questions; exclude direct source families MVTec/DS-MVTec, MVTec LOCO-AD, VisA and GoodsAD from reasoner training according to project rule L1 |
| **Verification Status** | verified and refreshed 2026-10-05 |
| **Sources** | https://arxiv.org/abs/2410.09453<br>https://huggingface.co/datasets/jiang-cc/MMAD<br>https://github.com/jam-cc/MMAD |

---

## MMAD-BBox

| Field | Details |
|---|---|
| **Kind** | reasoning benchmark extension (box localisation) |
| **Content** | announced MMAD extension for bounding-box localisation / BBox-Mask IoU evaluation |
| **Categories** | not publicly enumerated because the MMAD-BBox payload/manifests have not been released |
| **Images / Samples** | not publicly released; no downloadable image/annotation manifest is available as of 2026-10-05 |
| **Annotations** | announced bounding-box annotations; actual files are unavailable for independent verification |
| **Splits** | not published because the benchmark payload remains unreleased |
| **Download Size** | n/a while unreleased |
| **Licence** | MMAD-BBox-specific licence not announced; parent MMAD is CC BY-NC-SA 4.0 |
| **Access** | NOT RELEASED — project still marks it "Coming Soon" as of 2026-10-05 |
| **Project Role** | localisation benchmark once released; meanwhile a custom box protocol from MMAD masks |
| **Leakage / Contamination Notes** | same source-image leakage constraints as MMAD; until release, use only a custom box protocol derived from held-out MMAD masks |
| **Verification Status** | verified unavailable 2026-10-05 |
| **Sources** | https://github.com/jam-cc/AD-Copilot<br>https://github.com/jam-cc/MMAD |

---

## VisA-D&R

| Field | Details |
|---|---|
| **Kind** | reasoning benchmark (descriptions + reasoning) |
| **Content** | VisA-D&R: description-and-reasoning annotations for 10 VisA classes |
| **Categories** | 10 |
| **Images / Samples** | 1,761 = 761 normal + 1,000 anomalous |
| **Annotations** | free-form descriptions/reasoning text paired with VisA images |
| **Splits** | no independent training protocol is required for this project; treated as final-only evaluation. Upstream distribution is a benchmark annotation package rather than a new acquisition split. |
| **Download Size** | Google Drive package size is not stated on the Anomaly-OV project page |
| **Licence** | annotation-package licence is not stated on the project page; underlying VisA images are CC BY 4.0 and retain those terms |
| **Access** | Google Drive link from the Anomaly-OV project page |
| **Project Role** | final-only reasoning evaluation |
| **Leakage / Contamination Notes** | VisA images; forced into MMAD final split (L6) |
| **Verification Status** | verified counts/purpose 2026-10-05; annotation-package licence remains unstated |
| **Sources** | https://xujiacong.github.io/Anomaly-OV/<br>https://arxiv.org/abs/2405.18816 |

---

## Anomaly-Instruct-125K

| Field | Details |
|---|---|
| **Kind** | instruction data (multimodal anomaly reasoning) |
| **Content** | approximately 125k instruction-response samples assembled from MVTec AD, BMAD, Anomaly-ShapeNet, Real3D-AD, MVTec 3D-AD and WebAD; WebAD contributes ~72k web-collected images |
| **Categories** | inherits categories from six source families; WebAD is broad web imagery rather than a fixed industrial class taxonomy |
| **Images / Samples** | ~125k instruction samples, not necessarily ~125k unique underlying images; exact unique-image count is not published as a canonical statistic |
| **Annotations** | multimodal instruction/question and answer text generated/curated for anomaly understanding |
| **Splits** | training corpus organized by source JSON files; no public unified dev/test split is specified for Anomaly-Instruct-125K |
| **Download Size** | Google Drive package size is not stated on the Anomaly-OV project page |
| **Licence** | mixed/unclear at aggregate level: source datasets retain their own licences; WebAD was collected from web/Google image search and has no single clean redistribution licence, so it should be treated as high-risk for redistribution/commercial use |
| **Access** | Anomaly-OV Google Drive |
| **Project Role** | optional supplement; the MVTec, BMAD and WebAD parts are excluded |
| **Leakage / Contamination Notes** | mvtec_zero_shot.json excluded (L1) |
| **Verification Status** | verified construction 2026-10-05; aggregate redistribution rights remain mixed |
| **Sources** | https://xujiacong.github.io/Anomaly-OV/<br>https://arxiv.org/abs/2405.18816 |

---

## MMR-AD

| Field | Details |
|---|---|
| **Kind** | reasoning training data (image + normal reference + boxes + chain-of-thought) |
| **Content** | 14-source industrial anomaly-reasoning corpus pairing each inspected image with a normal reference and detailed reasoning |
| **Categories** | 188 product categories; 395 anomaly types |
| **Images / Samples** | 127,137 samples/images in the current Hugging Face dataset card |
| **Annotations** | 112,875 annotated anomalous regions (bounding boxes normalized to a short-edge=448 frame), anomaly labels, ~26M text tokens of chain-of-thought/reasoning, and a normal reference image per sample |
| **Splits** | organized by 14 source datasets and intended for configurable train/evaluation or unseen-category protocols; no single mandatory global train/test split is published |
| **Download Size** | ~139 GB total on the current Hugging Face release; ANNOS.zip contains compact bbox/text annotations while source-named zips contain original images |
| **Licence** | MIT for the MMR-AD release/annotations according to Hugging Face metadata; underlying source images retain their original licences, including non-commercial restrictions where applicable |
| **Access** | public Hugging Face xcyao00/MMR-AD; not gated at time of audit |
| **Project Role** | PRIMARY reasoner training source after exclusions |
| **Leakage / Contamination Notes** | subsets mvtec, visa, mvtecloco, goodsad excluded (97.8-100% identical to MMAD queries; L1); MPDD also excluded |
| **Verification Status** | verified and refreshed 2026-10-05; supersedes the older 124,375 / 187-category snapshot in the original ledger |
| **Sources** | https://arxiv.org/abs/2604.10971<br>https://huggingface.co/datasets/xcyao00/MMR-AD |

---

## Expert-AD

| Field | Details |
|---|---|
| **Kind** | reasoning training data |
| **Content** | paper-reported chain-of-thought anomaly Q&A derived from Real-IAD |
| **Categories** | drawn from Real-IAD (30 source categories); exact represented category coverage cannot be independently verified because the data payload is absent |
| **Images / Samples** | ~5,900 Q&A/sample pairs reported by the paper/project; payload is not downloadable for recounting |
| **Annotations** | chain-of-thought/reasoning Q&A; paper describes separate supervised/reinforcement-style reasoning subsets |
| **Splits** | paper reports roughly 2.9k PA-SFT + 3.0k SC-GRPO examples; no downloadable manifests are available to verify exact row identities |
| **Download Size** | effectively n/a for data: the Hugging Face repository contains metadata/README only, not the dataset payload |
| **Licence** | Hugging Face metadata/repository may advertise MIT for the release layer, but underlying Real-IAD images are CC BY-NC-SA 4.0 and no payload is present to verify the effective redistribution terms |
| **Access** | gated Hugging Face yanhui01/Expert-AD repository exists, but as of 2026-10-05 it exposes only README/.gitattributes and no usable dataset payload |
| **Project Role** | none |
| **Leakage / Contamination Notes** | n/a for this project while payload is unavailable; if released, direct Real-IAD overlap must be handled explicitly |
| **Verification Status** | verified unavailable as a usable dataset 2026-10-05 |
| **Sources** | https://huggingface.co/datasets/yanhui01/Expert-AD<br>https://github.com/Yanhui-Lee/IAD-R1<br>https://arxiv.org/abs/2508.09178 |

---

## Chat-AD

| Field | Details |
|---|---|
| **Kind** | instruction data |
| **Content** | AD-Copilot's announced Chat-AD instruction corpus built from Real-IAD, MPDD, VIADUCT, MANTA, 3CAD and two private datasets |
| **Categories** | 327 categories reported by the AD-Copilot project/paper |
| **Images / Samples** | 620k+ multimodal instruction samples reported; downloadable manifests are unavailable for independent recounting |
| **Annotations** | reported conversational/instruction data for anomaly captioning, visual QA/reasoning and localisation, produced by the AD-Copilot curation pipeline |
| **Splits** | not public because Chat-AD remains unreleased |
| **Download Size** | n/a while unreleased |
| **Licence** | not announced for the unreleased Chat-AD corpus; any future release will also inherit source-dataset image restrictions |
| **Access** | NOT RELEASED — AD-Copilot project still marks Chat-AD "Coming Soon" as of 2026-10-05 |
| **Project Role** | stretch, if released (AD-Copilot was trained on it) |
| **Leakage / Contamination Notes** | n/a while unreleased; if released, it has direct source overlap with Real-IAD, MPDD, MANTA and 3CAD and must be filtered against protected evaluation sources |
| **Verification Status** | verified unavailable 2026-10-05 |
| **Sources** | https://github.com/jam-cc/AD-Copilot<br>https://arxiv.org/abs/2603.13779 |

---

## RobustMAD

| Field | Details |
|---|---|
| **Kind** | reasoning robustness benchmark |
| **Content** | deployment-oriented robustness benchmark over MVTec AD and VisA with general object understanding, stand-alone anomaly detection, pairwise anomaly detection, unanswerable/ill-posed queries and visual degradation |
| **Categories** | 410 curated images covering 20 object types; 39 object-condition labels; 4 knowledge-robustness categories; 3 visual-quality conditions (original, motion blur, low light) |
| **Images / Samples** | 410 curated source images, each evaluated in original and degraded visual conditions |
| **Annotations** | 4,510 multiple-choice questions + 7,380 open-ended questions; the same question set is evaluated on original and perturbed images |
| **Splits** | evaluation-only benchmark; separate JSONs are provided for original and low-quality/perturbed versions rather than a training split |
| **Download Size** | ~16.9 MB for the annotation package on Hugging Face; source MVTec/VisA images are obtained under their own dataset terms rather than being treated as newly licensed RobustMAD imagery |
| **Licence** | RobustMAD annotations are CC BY 4.0 on the public release; underlying MVTec AD and VisA images retain their respective source licences |
| **Access** | public GitHub and Hugging Face release |
| **Project Role** | optional robustness check |
| **Leakage / Contamination Notes** | uses MVTec AD and VisA source images (protected MMAD-source families); it also acknowledges MMAD for domain-knowledge text, so keep it evaluation-only |
| **Verification Status** | verified and completed 2026-10-05 |
| **Sources** | https://robustmad.github.io/<br>https://github.com/en-research/RobustMAD<br>https://arxiv.org/abs/2607.16243 |
