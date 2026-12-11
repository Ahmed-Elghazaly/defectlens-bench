# PLAN — reproduce AnomalyVFM on Kaggle (v1.0, 2026-11-29)

Goal (owner, 2026-11-29): recreate AnomalyVFM (CVPR 2026) on Kaggle, faithfully, in the least time, as a side
project separate from DefectLens. Order (owner): **code first, then paper settings**. Backbones: RADIO fully
(evaluate + retrain); DINOv2, CLIP, SigLIP2 evaluated only. MVTec AD + VisA first; other datasets later.
Facts: `docs/KNOWLEDGE.md` (K§n). Decisions: `DECISIONS.md`.

## Principles (carried over from AdaptCLIP-Repro, which worked)
1. **Faithful first.** Official code at the pinned commit (K§2), untouched in `third_party/`; every change is a
   patch file with a header (what, why, proof that it does not move a number, or a name for the change if it does).
2. **Pass/fail rule written before each run** (`experiments/registry.yaml`).
3. **Self-gating notebooks:** each GPU notebook rehearses on a tiny subset, checks every output and equality gate,
   then continues into the full run in the same session; any failed check stops it with a clear message.
4. **Nothing computed twice, both T4s busy, CPU work in CPU notebooks** (no GPU quota). One job per T4.
5. **Every number has a run** (`ledgers/RUNS.csv` → `ledgers/RESULTS.csv`, with commits, lock hash, GPU, seed).
6. **Report gaps honestly**, per class.

## Work units (a unit starts when the ones before it are done; ★ = on the critical path)

### Phase 0 — Mac (no GPU)
| Unit | What | Done when |
|---|---|---|
| S1 ★ | Read this repo; recheck upstream commits/issues, HF revisions, the NVlabs/RADIO commit and the RADIO licence text (K§3.1) | Changes written into K with dates |
| S2 ★ | Submodules: `third_party/AnomalyVFM` @ `4da96b4`, `third_party/RADIO` @ the pinned NVlabs commit; a SHA-256 manifest of each tree (AdaptCLIP `upstream.py` pattern) | `git submodule status` shows both pins |
| S3 ★ | Environment: `pyproject.toml` + `uv.lock` (Python 3.10, official pins; drop the duplicate `opencv_python`; date limit 2026-04-21; `diffusers`/flux only if imported by train/test); hashed export `env/requirements.lock.txt`; check torch 2.10.0's Linux wheel and its CUDA build list sm_75 | Lock committed; K§4.1 updated |
| S4 ★ | Patches (each proven neutral or named): (a) dataset root from an env var; (b) `num_up_layers` and the L1 clip as CLI flags with the code defaults (needed for the paper config); (c) `--mean-kernel-size` typed int; (d) RADIO loaded from the local pinned clone (`source="local"`), weights pre-placed in the hub cache with SHA-256 check (same for DINOv2's `facebookresearch/dinov2` hub code and CLIP/SigLIP2's HF revisions, K§4.1); (e) train: micro-batch / accumulation split and optional gradient checkpointing (neutral, K§2.2), a log of every sample path served, final `model.pkl` + a checkpoint every 50 steps for resume; (f) test: full-precision per-class CSV + per-image scores + timing/memory JSON | Patches apply; Mac tests green |
| S5 ★ | Tools + tests on the Mac: zip range-reader (index → bytes, CRC check, retries, parallel); **sampler replay** (runs the patched train.py up to the DataLoader with a stub dataset that returns indices, torch 2.10.0, CPU) → exact sample lists for code config (6,400) and paper config (16,000); VisA 1cls re-organiser wrapper; results comparison against `results/*/result.csv` | `uv run pytest -q` green; tests include CRC failure, retry, list determinism (two replays identical) |
| S6 | Code bundle for Kaggle (AdaptCLIP `bundle.py` pattern: our repo + both pinned trees + MANIFEST + `.raw` suffix for compressed files) | Bundle builds from a clean commit |

### Phase 1 — CPU notebooks (no GPU quota)
| Unit | What | Done when |
|---|---|---|
| D1 ★ | Weights notebook: the 4 HF safetensors (revisions/hashes K§3.1), the RADIO base weights, the base backbones test.py builds before loading a `.pkl` (DINOv2 hub code + weights, CLIP and SigLIP2 HF repos at pinned revisions, K§4.1), and the Drive `.pkl` for RADIO (+ DINOv2, CLIP, SigLIP2), each SHA-256 recorded; build the venv and import every module (cv2/libGL check); compare HF vs Drive tensors; output ≤ 20 GB | `ledgers/DATA.csv` rows; any Drive failure reported, not hidden |
| D2 ★ | Sample notebook: run the sampler replay on Kaggle's CPU too (must equal the Mac list), then range-pull the code-config 6,400 files (+ their masks) with CRC checks into its output (~10.7 GB); measure download throughput | Lists identical Mac = Kaggle; all CRCs OK; throughput recorded |
| D3 | Test-data prep: VisA 1cls layout from the AdaptCLIP archives (hashes re-checked) → counts check; MVTec extraction check | Counts = 962/1,200 (VisA test) and 467/1,258 (MVTec test) |
The paper config's 16,000 files (~26.7 GB) exceed one notebook's 20 GB output: pull them inside the GPU session
into `/tmp` (≈2.5 TB scratch) with the same tool and CRC checks, using D2's measured throughput to budget it.

### Phase 2 — GPU session 1 (smoke + Step A)
| Unit | What | Done when |
|---|---|---|
| G1 ★ | Build the venv; print versions, `get_arch_list()`, driver; import every upstream module | Logged |
| G2 ★ | Eval rehearsal: RADIO Drive `.pkl` on 1 MVTec class with official test.py vs patched test.py → identical; HF safetensors on the same class (fp16 path) | Equality gate passes |
| G3 ★ | Train rehearsal: 4 steps, both configs, peak memory at batch 8 with and without gradient checkpointing (neutral) → use batch 8 + checkpointing if it fits; a micro-batch split only if not (named change: per-micro-batch dropout draws, K§2.2); resume from step 2 works; sample log equals the replay list prefix | Memory/time measured; gate passes |
| A1 ★ | Registry entry, then evaluate RADIO (Drive and HF), DINOv2, CLIP, SigLIP2 on MVTec AD + VisA (fp16, kernel 5); one checkpoint per T4 at a time | Per-class CSVs; compared with `results/<bb>/industrial/{mvtec_ad,visa}/result.csv` (Δ per class and mean) |

### Phase 3 — GPU session 2 (Step B, each run on both T4s) — DONE 2026-11-30 (sessions 2 and 3; REPORT B-C)
| Unit | What | Done when |
|---|---|---|
| B1 ★ | Registry entries (code config vs repo CSVs and vs the released checkpoint; paper config vs Table 2); split gate in-session: two one-GPU 4-step runs (GPU noise) vs the two-GPU split run (patch 0009, DECISIONS 2026-11-30) | Committed; gate passes |
| B2 ★ | Code config (`--model radio --image-size 768 --train-steps 200 --seed 12 --no-evaluate`, DoRA, 1 block, clip on) on the exact 6,400, then paper config (LoRA, 500 steps, 2 blocks, no clip; other settings as code) on its exact 16,000 (pulled to `/tmp` in the background); each run split over both T4s (fallback if the gate fails: one T4 each, at the same time); `--grad-checkpoint` (G3); checkpoints every 25 steps; training deadline 10.5 h. Served-sample logs checked against the replay lists | Both `model.pkl`, logs, timings |
| B3 ★ | Evaluate both on MVTec AD + VisA exactly as A1; report in `docs/REPORT.md` | RESULTS rows; gaps explained as hypotheses |

### Phase 4 — later (owner decides)
Done 2026-11-30 (owner's choice): BTAD, MPDD, KSDD, DTD-Synthetic (GPU session 4; REPORT C.4).
Done 2026-12-01 (owner's choice "Medical sets first"): the nine medical sets (GPU sessions 5 and 6; REPORT C.5); all
nine copies verified by the released checkpoint (ClinicDB and Kvasir on the whole sets from the owner's figshare
download, session 6). Remaining below.
Other 7 industrial datasets (MPDD, BTAD, KSDD, KSDD2, DAGM, DTD-Synthetic, Real-IAD last) for the paper's 9-set
average; medical sets; more training seeds; a mask-alignment audit of the released data (issue #2).

## Risks
| Risk | Effect | Mitigation |
|---|---|---|
| Training OOM on 16 GB at 768² | Run dies | Gradient checkpointing (neutral) in G3; micro-batch split only as a named fallback |
| torch 2.10.0 lacks sm_75 or Python 3.10 wheels missing | No environment | Check in S3 on the Mac (wheel tags) and G1; fall back only by an explicit, recorded decision |
| Unpinned hub RADIO changes | Silent drift | Local pinned clone (S4 d) |
| Replay list ≠ authors' sample (RNG order differs) | Not the exact sample | Served-sample log in every run; replay on Mac and Kaggle must agree; if the authors' order cannot be proven, say so |
| Drive downloads blocked | No `.pkl` | Owner downloads in a browser; HF weights still give Step A |
| bf16 on T4 in `hf_model.py` | Numbers differ | Evaluate through test.py's fp16 path |
| Queue waits / 12 h limit | Delay | Checkpoint every 50 steps + resume; pack sessions |
| No licence on the code | Legal | Private only; never publish their code |
