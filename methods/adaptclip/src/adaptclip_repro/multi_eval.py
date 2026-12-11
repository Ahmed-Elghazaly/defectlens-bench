"""Single-pass evaluation: every (shots, seed) setting of one checkpoint from ONE CLIP forward per test image.

Why: official test.py recomputes the frozen ViT-L features of every test image for each of the 10 settings of a
direction (0-shot seed 10; 1/2/4-shot seeds 10/20/30), although those features (and the visual and textual adapter
outputs) do not depend on the shot count or the seed. Here each batch goes through CLIP and the two adapters once;
only the prompt-query adapter and the fusion run per setting. Everything that can be is taken from the official
code (model loading, datasets, reference sampler, build_prompt_memory, prompt_association, fusion_fun, patched
Evaluator); the per-batch maths below is test.py lines 211-313, in the same order, so each setting's numbers are
meant to be bit-identical to its own test.py run. That equality is not assumed: the G2 rehearsal compares both on
the GPU before any full run (results.compare_runs).

Memory: test.py keeps all maps of the test set until the end; here a class is evaluated as soon as its last image
has been scored (test data are ordered class by class), so only one class's maps per setting are kept.

Outputs per setting, in <save_root>/<k>shot_seed<s>/, with the official names (<stem> = <dataset>_<s>seed_<k>shot_test):
<stem>_log.txt (official table), <stem>_prompts.txt (written by the official PromptDataset), and patch 0002's
<stem>_metrics_full.csv, <stem>_image_scores.csv, <stem>_run_info.json.
Run with cwd = a prepared upstream copy:  python -m adaptclip_repro.multi_eval --upstream . ...
"""

import argparse
import csv
import importlib.util
import json
import logging
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from tabulate import tabulate

from . import fullmetrics, protocol

# Defaults of test.py's argument parser (the official scripts do not override them).
EVAL_METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "P-AUPRO"]
# The six metrics the paper reports (Tables 9-14); P-AUPRO is not reported and is by far the slowest to compute.
PAPER_METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]
FUSION_TYPE = "average_mean"
SIGMA = 4
UNSUPPORTED = ("Real-IAD-Variety", "RealIAD", "bmad-medical")  # need views / map resizing: not implemented here


@dataclass
class Setting:
    """One (shots, seed) evaluation and everything it accumulates."""

    shots: int
    seed: int
    save_dir: Path
    memory: tuple | None = None  # (image memory, patch memory) from build_prompt_memory, on the CPU; None for 0-shot
    gpu_memory: dict = field(default_factory=dict)  # class -> (image, [patch layers]) on the GPU, batch classes only
    pr_masks: list = field(default_factory=list)  # current class only, in host memory
    pr_anomalys: list = field(default_factory=list)  # current class only
    image_rows: list = field(default_factory=list)  # whole test set (small: a few floats per image)
    class_results: dict = field(default_factory=dict)  # class name -> metric name -> value in [0, 1]
    metric_seconds: float = 0.0
    cpu_classes: list = field(default_factory=list)  # classes scored on the CPU (finish_class)
    full: dict = field(default_factory=dict)  # Phase 7: class -> ClassAccumulator of the open class(es), streamed
    full_results: dict = field(default_factory=dict)  # class name -> fullmetrics dict, values in [0, 1]
    maps: fullmetrics.MapWriter | None = None  # Phase 7: 256x256 float16 maps of this setting, if asked
    levels: tuple | None = None  # Phase 7: (image, pixel) levels of the shared metrics; None = not computed


def class_counts(cls_sequence: list[str]) -> Counter:
    """Images per class; raises unless each class's images are contiguous (needed to finish classes early)."""
    seen, previous = set(), None
    for cls in cls_sequence:
        if cls != previous:
            if cls in seen:
                raise ValueError(f"class {cls!r} appears in two separate runs of the test order")
            seen.add(cls)
            previous = cls
    return Counter(cls_sequence)


def official_table(obj_list: list[str], class_results: dict, eval_metrics: list[str]) -> dict:
    """The `msg` dict of test.py lines 338-354: per class x100, plus 'Avg' after the last class if >1 class."""
    msg = {}
    for idx, cls_name in enumerate(obj_list):
        metric_results = class_results[cls_name]
        msg["Name"] = msg.get("Name", [])
        msg["Name"].append(cls_name)
        avg_act = len(obj_list) > 1 and idx == len(obj_list) - 1
        if avg_act:
            msg["Name"].append("Avg")
        for metric in eval_metrics:
            metric_result = metric_results[metric] * 100
            msg[metric] = msg.get(metric, [])
            msg[metric].append(metric_result)
            if avg_act:
                msg[metric].append(sum(msg[metric]) / len(msg[metric]))
    return msg


def write_outputs(setting: Setting, dataset: str, msg: dict, eval_metrics: list[str], run_info: dict,
                  checkpoint: Path, official: bool = True) -> None:
    """Official log table + the three patch-0002 files, with the names test.py uses (official=False: only the
    image scores and the run record)."""
    stem = protocol.log_stem(dataset, setting.seed, setting.shots)
    if not official:
        with open(setting.save_dir / f"{stem}_image_scores.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(setting.image_rows[0].keys()))
            writer.writeheader()
            writer.writerows(setting.image_rows)
        (setting.save_dir / f"{stem}_run_info.json").write_text(json.dumps(run_info, indent=2))
        return
    log = logging.getLogger(f"adaptclip_repro.multi_eval.{setting.save_dir}")  # one logger per setting
    log.setLevel(logging.INFO)
    log.propagate = False
    handler = logging.FileHandler(setting.save_dir / f"{stem}_log.txt", mode="a")
    # same format as upstream tools/logger.py, so the authors' parse_results_log reads it unchanged
    handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s",
                                           datefmt="%y-%m-%d %H:%M:%S"))
    log.addHandler(handler)
    log.info("\n" + "loading model from: " + str(checkpoint))
    tab = tabulate(msg, headers="keys", tablefmt="pipe", floatfmt=".1f", numalign="center", stralign="center")
    log.info("\n" + tab)
    log.removeHandler(handler)
    handler.close()
    with open(setting.save_dir / f"{stem}_metrics_full.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name"] + list(eval_metrics))
        for row_idx, name in enumerate(msg["Name"]):
            writer.writerow([name] + [repr(float(msg[m][row_idx])) for m in eval_metrics])
    with open(setting.save_dir / f"{stem}_image_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(setting.image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(setting.image_rows)
    (setting.save_dir / f"{stem}_run_info.json").write_text(json.dumps(run_info, indent=2))


def load_upstream(upstream: Path):
    """Import the upstream modules from the prepared copy (patch 0001 is required: the evaluator is shared)."""
    record = upstream / "REPRO_PATCHES.txt"
    if not record.is_file() or "0001-evaluator-reset-metric-state.patch" not in record.read_text():
        raise RuntimeError(f"{upstream} is not a prepared copy with patch 0001 (python -m adaptclip_repro.upstream)")
    sys.path.insert(0, str(upstream))
    spec = importlib.util.spec_from_file_location("adaptclip_upstream_test", upstream / "test.py")
    upstream_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream_test)  # gives build_prompt_memory, prompt_association and its imports
    return upstream_test


def batch_memory(s: Setting, batch_classes: list[str], device: str) -> tuple[dict, dict]:
    """The setting's reference memory for this batch's classes only, on `device` (exact copies).

    All 9 few-shot settings' memories together take ~5 GB on the GPU for MVTec's 15 classes, which ran a T4 out
    of memory (run gpu1-v2); test.py holds one setting at a time. So memories live on the CPU and only the classes
    of the current batch (contiguous: one or two) are kept on the GPU.
    """
    needed = list(dict.fromkeys(batch_classes))
    for cls in list(s.gpu_memory):
        if cls not in needed:
            del s.gpu_memory[cls]
    for cls in needed:
        if cls not in s.gpu_memory:
            s.gpu_memory[cls] = (s.memory[0][cls].to(device), [t.to(device) for t in s.memory[1][cls]])
    return ({c: s.gpu_memory[c][0] for c in needed}, {c: s.gpu_memory[c][1] for c in needed})


def score_batch(items: dict, model, visual_learner, textual_learner, pq_learner, static_text_features,
                learned_text_features, settings: list[Setting], prompt_association, fusion_fun, device: str,
                DPAM_layer: int) -> tuple:
    """test.py lines 211-313 for one batch: CLIP and VA/TA once, then PQA + fusion for every setting.

    Returns (gt_mask int tensor, gt_anomaly int tensor, [(pixel maps, image scores) per setting]) and appends
    each setting's per-image rows (patch 0002 columns).
    """
    query_image = items["img"].to(device)
    current_batchsize = query_image.shape[0]
    cls_name = items["cls_name"]
    gt_anomaly = items["anomaly"].to(device)
    gt_mask = items["img_mask"][:, 0]
    gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
    gt_mask = gt_mask.to(device)

    with torch.no_grad():
        query_feats, query_patch_feats = model.encode_image(query_image, list(protocol.FEATURES_LIST),
                                                            DPAM_layer=DPAM_layer)
    # visual adapter (independent of shots and seed)
    global_vl_logit, local_vl_map = visual_learner(query_feats, query_patch_feats, static_text_features)
    local_vl_map = local_vl_map[:, 1].detach()
    global_vl_score = global_vl_logit.softmax(-1)
    global_vl_score = global_vl_score[:, 1].detach()
    # textual adapter (independent of shots and seed)
    global_tl_logit, local_tl_map = textual_learner.compute_global_local_score(query_feats, query_patch_feats,
                                                                               learned_text_features)
    local_tl_map = local_tl_map[:, 1].detach()
    global_tl_score = global_tl_logit.softmax(-1)
    global_tl_score = global_tl_score[:, 1].detach()

    outputs = []
    for s in settings:
        global_pq_score = None
        if s.shots > 0:
            image_memory, patch_memory = batch_memory(s, cls_name, device)
            prompt_feats, prompt_patch_feats = prompt_association(image_memory, patch_memory, cls_name)
            global_pq_logit, local_pq_map_list, align_score_list = pq_learner(query_feats, query_patch_feats,
                                                                              prompt_feats, prompt_patch_feats)
            local_pq_map_list = [x[:, 1].unsqueeze(1) for x in local_pq_map_list]
            local_pq_map = torch.concat(local_pq_map_list, dim=1).mean(dim=1).detach()
            align_score = fusion_fun(align_score_list, fusion_type="harmonic_mean")[:, 0]
            if isinstance(global_pq_logit, list):
                global_pq_score = [x.softmax(-1).unsqueeze(-1) for x in global_pq_logit]
                global_pq_score = torch.concat(global_pq_score, dim=-1).mean(dim=-1).detach()
                global_pq_score = global_pq_score[:, 1].detach()
            else:
                global_pq_score = global_pq_logit.softmax(-1)
                global_pq_score = global_pq_score[:, 1].detach()

            pixel_anomaly_map = fusion_fun([local_vl_map, local_tl_map, local_pq_map], fusion_type=FUSION_TYPE)
            pixel_anomaly_map = fusion_fun([pixel_anomaly_map, align_score], fusion_type="harmonic_mean")
            pixel_anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma=SIGMA))
                                             for i in pixel_anomaly_map.cpu()], dim=0)
            pixel_anomaly_map = pixel_anomaly_map.to(device)
            anomaly_map_max, _ = torch.max(pixel_anomaly_map.view(current_batchsize, -1), dim=1)
            image_anomaly_pred = fusion_fun([global_vl_score, global_tl_score, global_pq_score],
                                            fusion_type=FUSION_TYPE)
            image_anomaly_pred = fusion_fun([image_anomaly_pred, anomaly_map_max], fusion_type="harmonic_mean")
        else:
            pixel_anomaly_map = fusion_fun([local_vl_map, local_tl_map], fusion_type=FUSION_TYPE)
            pixel_anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma=SIGMA))
                                             for i in pixel_anomaly_map.cpu()], dim=0)
            pixel_anomaly_map = pixel_anomaly_map.to(device)
            anomaly_map_max, _ = torch.max(pixel_anomaly_map.view(current_batchsize, -1), dim=1)
            image_anomaly_pred = fusion_fun([global_vl_score, global_tl_score, anomaly_map_max],
                                            fusion_type=FUSION_TYPE)

        pixel_anomaly_map = torch.nan_to_num(pixel_anomaly_map, nan=0.0, posinf=0.0, neginf=0.0)
        image_anomaly_pred = torch.nan_to_num(image_anomaly_pred, nan=0.0, posinf=0.0, neginf=0.0)
        outputs.append((pixel_anomaly_map, image_anomaly_pred))
        for i in range(current_batchsize):  # patch 0002's per-image row
            s.image_rows.append({
                "img_path": items["img_path"][i], "cls_name": cls_name[i], "label": int(gt_anomaly[i]),
                "score": float(image_anomaly_pred[i]), "va_score": float(global_vl_score[i]),
                "ta_score": float(global_tl_score[i]),
                "pqa_score": float(global_pq_score[i]) if s.shots > 0 else "",
                "map_max": float(anomaly_map_max[i]),
            })
    return gt_mask.int(), gt_anomaly.int(), outputs


def finish_class(cls: str, gt_masks: list, gt_anomalys: list, settings: list[Setting], evaluator,
                 cpu_evaluator=None) -> None:
    """Evaluate one completed class for every setting, exactly on the tensors test.py would select, then free.

    A class with more than protocol.CPU_METRIC_PIXELS pixels is scored by `cpu_evaluator` (test.py's own cpu_eva
    path) because its pixel metrics do not fit a 15 GB T4; the class is recorded in each setting's cpu_classes.
    """
    for s in settings:  # Phase 7: the shared metrics were streamed batch by batch (collect)
        if cls in s.full:
            t0 = time.perf_counter()
            s.full_results[cls] = s.full.pop(cls).compute()
            s.metric_seconds += time.perf_counter() - t0
        if s.maps is not None:
            s.maps.close_class(cls)
    if evaluator is None:  # official metrics not asked (datasets without earlier results to match)
        for s in settings:  # drop the 1x1 placeholders collect filed
            s.pr_masks.clear()
            s.pr_anomalys.clear()
        return
    gt_px = torch.cat(gt_masks, dim=0)
    gt_sp = torch.cat(gt_anomalys, dim=0)
    if cpu_evaluator is not None and gt_px.numel() > protocol.CPU_METRIC_PIXELS:
        evaluator, gt_px, gt_sp = cpu_evaluator, gt_px.cpu(), gt_sp.cpu()
        for s in settings:
            s.cpu_classes.append(cls)
    names = np.array([cls] * gt_px.shape[0])
    for s in settings:
        t0 = time.perf_counter()
        # the maps wait in host memory (collect); only this setting's go to the masks' device, as test.py would
        # hold them for its one setting (an exact copy, so the metric values cannot change; G2 checks it)
        results = {"cls_names": names, "gt_masks": gt_px, "pr_masks": torch.cat(s.pr_masks, dim=0).to(gt_px.device),
                   "gt_anomalys": gt_sp, "pr_anomalys": torch.cat(s.pr_anomalys, dim=0).to(gt_sp.device)}
        s.class_results[cls] = evaluator.run(results, cls)
        del results  # free this setting's device copy before the next setting's is made
        s.pr_masks.clear()
        s.pr_anomalys.clear()
        s.metric_seconds += time.perf_counter() - t0


def collect(batch_classes: list[str], gt_mask, gt_anomaly, outputs: list, settings: list[Setting],
            counts: Counter, gt_masks: list, gt_anomalys: list, evaluator, keep_pixels: bool = True,
            cpu_evaluator=None, image_ids: list[str] | None = None) -> list[str]:
    """File a batch image by image into the current class; evaluate each class whose last image arrived.

    A batch of 8 can straddle two classes, so images are kept as single-image slices; concatenating them gives the
    same tensors, in the same order, as test.py's torch.cat over batches followed by its per-class selection.
    keep_pixels=False (no pixel metric asked, e.g. Br35H) keeps a 1x1 corner of each map and mask instead: image
    metrics never read them, and 10 settings x 3,000 maps of 518x518 would need 32 GB of host memory.
    evaluator=None (no official metrics) keeps no map at all: the shared metrics are streamed (stream).
    Returns the classes finished by this batch.
    """
    finished = []
    stream(batch_classes, gt_mask, gt_anomaly, outputs, settings, image_ids)
    for i, cls in enumerate(batch_classes):
        gt_masks.append(gt_mask[i:i + 1] if keep_pixels else gt_mask[i:i + 1, ..., :1, :1].clone())
        gt_anomalys.append(gt_anomaly[i:i + 1])
        for s, (pixel_map, image_pred) in zip(settings, outputs):
            # host copy: 10 settings x a large class of 518x518 maps did not fit a 15 GB T4 (gpu5-v1, BTAD 03)
            s.pr_masks.append((pixel_map[i:i + 1] if keep_pixels else pixel_map[i:i + 1, ..., :1, :1]).cpu())
            s.pr_anomalys.append(image_pred[i:i + 1])
        if len(gt_masks) == counts[cls]:  # classes are contiguous (class_counts checked it)
            finish_class(cls, gt_masks, gt_anomalys, settings, evaluator, cpu_evaluator)
            gt_masks.clear()
            gt_anomalys.clear()
            finished.append(cls)
    return finished


def stream(batch_classes: list[str], gt_mask, gt_anomaly, outputs: list, settings: list[Setting],
           image_ids: list[str] | None) -> None:
    """Feed each run of same-class images of a batch to every setting's shared-metric accumulator and map writer.

    Called before the per-image filing, so a class's accumulator is complete when collect finishes the class.
    """
    bounds = [0] + [i for i in range(1, len(batch_classes)) if batch_classes[i] != batch_classes[i - 1]]
    for a, b in zip(bounds, bounds[1:] + [len(batch_classes)]):
        cls = batch_classes[a]
        for s, (pixel_map, image_pred) in zip(settings, outputs):
            if s.levels is not None:
                if cls not in s.full:  # first images of this class (a batch can close one class, open the next)
                    s.full[cls] = fullmetrics.ClassAccumulator(pixel_map.device, *s.levels)
                image, pixel = s.levels
                s.full[cls].add(scores=image_pred[a:b] if image else None, labels=gt_anomaly[a:b] if image else None,
                                maps=pixel_map[a:b] if pixel else None, masks=gt_mask[a:b] if pixel else None)
            if s.maps is not None:
                s.maps.add(cls, image_ids[a:b], image_pred[a:b].cpu(), gt_anomaly[a:b].cpu(), pixel_map[a:b],
                           gt_mask[a:b])


def write_full(s: Setting, dataset: str, obj_list: list[str]) -> Path:
    """<stem>_fullmetrics.csv: the shared metrics per class and their macro mean ('mean'), fractions in [0, 1]."""
    names = list(fullmetrics.METRICS) + list(fullmetrics.PARITY_METRICS)
    names = [m for m in names if any(m in s.full_results[c] for c in obj_list)]
    path = s.save_dir / f"{protocol.log_stem(dataset, s.seed, s.shots)}_fullmetrics.csv"
    rows = [(c, s.full_results[c]) for c in obj_list] + [("mean", fullmetrics.dataset_mean(
        {c: s.full_results[c] for c in obj_list}))]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name"] + names)
        for name, r in rows:
            writer.writerow([name] + [repr(float(r.get(m, float("nan")))) for m in names])
    return path


def run(upstream: Path, dataset: str, data_path: Path, checkpoint: Path, runs: list[tuple[int, int]],
        save_root: Path, eval_metrics: list[str] = EVAL_METRICS, on_batch=None, official: bool = True,
        full: bool = True, map_runs: list[tuple[int, int]] = (), map_root: Path | None = None) -> None:
    """Evaluate `checkpoint` on `dataset` for every (shots, seed) in `runs` with one pass over the test set.

    on_batch(items, outputs, settings), if given, sees every scored batch (used by visualize.py to keep a few
    anomaly maps); it must not modify them. None (all evaluations) changes nothing.
    Phase 7: full=True also computes the shared 10 metrics (fullmetrics.py) at the levels eval_metrics implies;
    official=False skips the official Evaluator (new datasets: nothing to match); map_runs lists the (shots, seed)
    settings whose 256x256 float16 maps are written under map_root/<k>shot_seed<s>/.
    """
    if dataset in UNSUPPORTED:
        raise NotImplementedError(f"{dataset} needs camera views / map resizing; use official test.py")
    upstream_test = load_upstream(upstream)
    import adaptcliplib  # noqa: PLC0415  (only importable after load_upstream put the upstream copy on sys.path)
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun  # noqa: PLC0415
    from dataset import Dataset, PromptDataset  # noqa: PLC0415
    from tools import Evaluator, get_transform, setup_seed  # noqa: PLC0415

    settings = []
    for k, seed in runs:
        save_dir = save_root / f"{k}shot_seed{seed}"
        save_dir.mkdir(parents=True)  # must be new: PromptDataset appends to its prompt list
        settings.append(Setting(k, seed, save_dir))
    levels = (any(m.startswith("I-") for m in eval_metrics), any(m.startswith("P-") for m in eval_metrics))
    for s in settings:
        if full:
            s.levels = levels
        if (s.shots, s.seed) in set(map(tuple, map_runs)):
            if map_root is None:
                raise ValueError("map_runs given without map_root")
            s.maps = fullmetrics.MapWriter(map_root / f"{s.shots}shot_seed{s.seed}", {
                "dataset": dataset, "checkpoint": str(checkpoint), "shots": s.shots, "seed": s.seed,
                "engine": "adaptclip_repro.multi_eval", "native_map_size": protocol.IMAGE_SIZE,
                "fullmetrics_sha256": fullmetrics.sha256_of(Path(fullmetrics.__file__))})

    setup_seed(runs[0][1])  # as test.py; no random number is used after the checkpoint overwrites the init
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # model set-up of test.py lines 113-167 (ViT-L/14@336px branch)
    model, _ = adaptcliplib.load("ViT-L/14@336px", device=device)
    model.visual.DAPM_replace(DPAM_layer=20)
    patch_size, input_dim, DPAM_layer = 14, 768, 20
    preprocess, target_transform = get_transform(image_size=protocol.IMAGE_SIZE)
    test_data = Dataset(root=str(data_path), transform=preprocess, target_transform=target_transform,
                        dataset_name=dataset, k_shots=0, save_dir=str(save_root), mode="test", seed=runs[0][1])
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=protocol.BATCH_SIZE, shuffle=False,
                                                  num_workers=4)
    obj_list, view_list = test_data.obj_list, test_data.view_list
    counts = class_counts([d["cls_name"] for d in test_data.data_all])

    textual_learner = TextualAdapter(model.to("cpu"), protocol.IMAGE_SIZE, protocol.N_CTX)
    visual_learner = VisualAdapter(protocol.IMAGE_SIZE, patch_size, input_dim=input_dim,
                                   reduction=protocol.VL_REDUCTION)
    pq_learner = PQAdapter(protocol.IMAGE_SIZE, patch_size, context=True, input_dim=input_dim,
                           mid_dim=protocol.PQ_MID_DIM, layers_num=len(protocol.FEATURES_LIST))
    checkpoint_adapter = torch.load(str(checkpoint))
    textual_learner.load_state_dict(checkpoint_adapter["textual_learner"])
    visual_learner.load_state_dict(checkpoint_adapter["visual_learner"])
    pq_learner.load_state_dict(checkpoint_adapter["pq_learner"])
    for module in (model, textual_learner, visual_learner, pq_learner):
        module.to(device)
        module.eval()
    evaluator = Evaluator(device, metrics=eval_metrics, sample_level=False) if official else None
    cpu_evaluator = Evaluator("cpu", metrics=eval_metrics, sample_level=False) if official else None
    keep_pixels = official and any(m.startswith("P-") for m in eval_metrics)  # maps only for the official path
    textual_learner.prepare_static_text_feature(model)
    static_text_features = textual_learner.static_text_features
    learned_prompts, tokenized_prompts = textual_learner()
    learned_text_features = model.encode_text_learn(learned_prompts, tokenized_prompts).float()

    for s in settings:  # each setting's references, sampled and encoded exactly as in its own test.py run
        if s.shots > 0:
            prompt_data = PromptDataset(root=str(data_path), transform=preprocess, target_transform=target_transform,
                                        dataset_name=dataset, k_shots=s.shots, save_dir=str(s.save_dir),
                                        mode="test", seed=s.seed)
            prompt_dataloader = torch.utils.data.DataLoader(prompt_data, batch_size=protocol.BATCH_SIZE,
                                                            shuffle=False)
            image_memory, patch_memory = upstream_test.build_prompt_memory(
                model, prompt_dataloader, device, obj_list, view_list, list(protocol.FEATURES_LIST), DPAM_layer)
            # kept on the CPU (exact copy); batch_memory moves one or two classes to the GPU at a time
            s.memory = ({c: t.cpu() for c, t in image_memory.items()},
                        {c: [t.cpu() for t in layers] for c, layers in patch_memory.items()})
            del image_memory, patch_memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    gt_masks, gt_anomalys, done = [], [], []
    for items in test_dataloader:
        gt_mask, gt_anomaly, outputs = score_batch(items, model, visual_learner, textual_learner, pq_learner,
                                                   static_text_features, learned_text_features, settings,
                                                   upstream_test.prompt_association, fusion_fun, device, DPAM_layer)
        if on_batch is not None:
            on_batch(items, outputs, settings)
        done += collect(items["cls_name"], gt_mask, gt_anomaly, outputs, settings, counts, gt_masks, gt_anomalys,
                        evaluator, keep_pixels, cpu_evaluator, list(items["img_path"]))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pass_seconds = time.perf_counter() - t0
    if done != list(obj_list):
        raise RuntimeError(f"classes finished {done} differ from the test order {obj_list}")

    for s in settings:
        if full:
            write_full(s, dataset, obj_list)
        msg = official_table(obj_list, s.class_results, eval_metrics) if official else None
        run_info = {
            "engine": "single_pass", "n_images": len(s.image_rows), "n_classes": len(obj_list), "k_shots": s.shots,
            "seed": s.seed, "shared_forward_seconds": pass_seconds, "n_settings_sharing_forward": len(settings),
            "metric_seconds": s.metric_seconds, "cpu_metric_classes": s.cpu_classes, "pixel_maps_kept": keep_pixels,
            "official_metrics": official, "fullmetrics": full, "maps_written": s.maps is not None,
            "fullmetrics_sha256": fullmetrics.sha256_of(Path(fullmetrics.__file__)),
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "peak_gpu_mem_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "peak_gpu_mem_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
        }
        write_outputs(s, dataset, msg, eval_metrics if official else [], run_info, checkpoint, official)


def parse_runs(values: list[str]) -> list[tuple[int, int]]:
    """'1:10' -> (1, 10); duplicates refused (two settings must not share an output folder)."""
    runs = [tuple(int(x) for x in v.split(":")) for v in values]
    if len(set(runs)) != len(runs):
        raise ValueError(f"duplicate settings in {values}")
    return runs


def main() -> None:
    """CLI (called by the runner with cwd = the prepared upstream copy)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="shots:seed pairs, e.g. 0:10 1:10 1:20")
    parser.add_argument("--save-root", type=Path, required=True)
    parser.add_argument("--eval-metrics", nargs="+", default=EVAL_METRICS, help="default: test.py's list")
    parser.add_argument("--official", action=argparse.BooleanOptionalAction, default=True,
                        help="also run the official Evaluator (needed where earlier results must be matched)")
    parser.add_argument("--full", action=argparse.BooleanOptionalAction, default=True,
                        help="shared 10 metrics (fullmetrics.py) -> <stem>_fullmetrics.csv")
    parser.add_argument("--map-runs", nargs="*", default=[], help="shots:seed settings whose maps are saved")
    parser.add_argument("--map-root", type=Path)
    args = parser.parse_args()
    run(args.upstream.resolve(), args.dataset, args.data_path, args.checkpoint, parse_runs(args.runs),
        args.save_root, args.eval_metrics, official=args.official, full=args.full,
        map_runs=parse_runs(args.map_runs) if args.map_runs else [], map_root=args.map_root)


if __name__ == "__main__":
    main()
