"""Bounded asynchronous CPU PRO & per-category metric worker pool (Spec F13 & Sec. 3.3).

Constraints enforced:
  - Bounded inflight queue via threading.BoundedSemaphore (prevents unbounded RAM growth)
  - Safe explicit CPU-side copies of masks & anomaly maps before background submission
  - Immediate surfacing of any worker exception (never silently drops samples)
  - Exact sample-count & category-once verification in gather_all()
  - Preserves exact Class 1 official 200-grid PRO alongside Class 2 continuous AUPRO & Class 3 diagnostics
  - Python 3.11-3.13 compatible syntax only
"""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src_v2.unified_metrics import evaluate_category_full


def _category_metric_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker evaluating one category on safe CPU NumPy buffers."""
    res = evaluate_category_full(
        category=str(task["category"]),
        gt_labels=task["gt_labels"],
        pred_scores=task["pred_scores"],
        gt_masks=task.get("gt_masks"),
        anomaly_maps=task.get("anomaly_maps"),
        has_pixel_masks=bool(task["has_pixel_masks"]),
        amaps_f64=task.get("amaps_f64"),
        strict_native_adeval=bool(task.get("strict_native_adeval", False)),
        verify_official_pro_canary=bool(task.get("verify_official_pro_canary", False)),
    )
    res["head"] = str(task["head"])
    res["submission_seq"] = int(task["submission_seq"])
    return res


class BoundedAsyncCategoryEvaluator:
    """Run CPU category metrics (including 200-grid PRO & continuous AUPRO) off the GPU thread.

    Enforces bounded inflight RAM using a BoundedSemaphore acquired prior to making
    CPU copies and submitting each task, and released in a future done-callback.
    """

    def __init__(
        self,
        *,
        max_workers: int = 1,
        max_inflight: int = 1,
        executor_kind: str = "thread",
    ) -> None:
        if int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        if int(max_inflight) < 1:
            raise ValueError(f"max_inflight must be >= 1, got {max_inflight}")
        if executor_kind not in ("process", "thread"):
            raise ValueError(f"Unsupported executor_kind={executor_kind!r}; expected 'process' or 'thread'")

        self.max_workers = int(max_workers)
        self.max_inflight = int(max_inflight)
        self.executor_kind = executor_kind
        self._sem = threading.BoundedSemaphore(self.max_inflight)
        self._executor: Any = None
        self._futures: List[Tuple[str, str, int, Future]] = []
        self._seen_keys: set = set()
        self._seq_counter = 0

    def __enter__(self) -> "BoundedAsyncCategoryEvaluator":
        if self.executor_kind == "process":
            # Ensure spawned worker processes (Windows / Colab spawn) can resolve src_v2 imports
            pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cur_pp = os.environ.get("PYTHONPATH", "")
            parts = [p for p in cur_pp.split(os.pathsep) if p] if cur_pp else []
            if pkg_parent not in parts:
                os.environ["PYTHONPATH"] = pkg_parent + (os.pathsep + cur_pp if cur_pp else "")
            self._executor = ProcessPoolExecutor(max_workers=self.max_workers)
        else:
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=(exc_type is not None))
            self._executor = None

    def _poll_completed_failures(self) -> None:
        """Fail fast on any already-finished worker future before queuing further work."""
        for _, _, _, fut in self._futures:
            if fut.done():
                # Raises worker exception immediately if one occurred
                fut.result()

    def submit_category(
        self,
        *,
        head: str,
        category: str,
        gt_labels: Sequence[int],
        pred_scores: Sequence[float],
        gt_masks: Optional[np.ndarray] = None,
        anomaly_maps: Optional[np.ndarray] = None,
        has_pixel_masks: bool = True,
        amaps_f64: Optional[np.ndarray] = None,
        strict_native_adeval: bool = False,
        verify_official_pro_canary: bool = False,
    ) -> None:
        if self._executor is None:
            raise RuntimeError("BoundedAsyncCategoryEvaluator must be used as a context manager")

        key = (str(head), str(category))
        if key in self._seen_keys:
            raise ValueError(f"Duplicate category submission for {key}")
        self._seen_keys.add(key)

        self._poll_completed_failures()

        # Acquire bounded queue slot BEFORE allocating CPU copies so RAM stays strictly capped
        self._sem.acquire()
        released = False
        try:
            labels_copy = [int(x) for x in gt_labels]
            scores_copy = [float(x) for x in pred_scores]
            masks_copy: Optional[np.ndarray] = None
            amaps_copy: Optional[np.ndarray] = None
            f64_copy: Optional[np.ndarray] = None

            if has_pixel_masks and gt_masks is not None and anomaly_maps is not None:
                masks_copy = np.array(gt_masks, dtype=np.uint8, copy=True)
                amaps_copy = np.array(anomaly_maps, dtype=np.float32, copy=True)
                if amaps_f64 is not None:
                    f64_copy = np.array(amaps_f64, dtype=np.float64, copy=True)

            seq = self._seq_counter
            self._seq_counter += 1
            task: Dict[str, Any] = {
                "head": str(head),
                "category": str(category),
                "submission_seq": seq,
                "gt_labels": labels_copy,
                "pred_scores": scores_copy,
                "gt_masks": masks_copy,
                "anomaly_maps": amaps_copy,
                "has_pixel_masks": bool(has_pixel_masks),
                "amaps_f64": f64_copy,
                "strict_native_adeval": bool(strict_native_adeval),
                "verify_official_pro_canary": bool(verify_official_pro_canary),
            }

            fut = self._executor.submit(_category_metric_worker, task)
            fut.add_done_callback(lambda _f: self._sem.release())
            self._futures.append((str(head), str(category), len(labels_copy), fut))
        except Exception:
            if not released:
                self._sem.release()
                released = True
            raise

    def gather_all(
        self,
        expected_counts_by_head: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Await every submitted future, raise on first failure, and verify processed-once counts."""
        results_by_head: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for head, category, expected_n, fut in self._futures:
            res = fut.result()  # Re-raises any worker exception immediately
            if res.get("head") != head or res.get("category") != category:
                raise RuntimeError(f"Worker result mismatch: expected ({head}, {category}), got {res.get('head')}, {res.get('category')}")
            if int(res["n_images"]) != int(expected_n):
                raise RuntimeError(
                    f"Sample count mismatch for ({head}, {category}): processed {res['n_images']} != submitted {expected_n}"
                )
            head_map = results_by_head.setdefault(head, {})
            if category in head_map:
                raise RuntimeError(f"Duplicate category result for ({head}, {category})")
            head_map[category] = res

        if expected_counts_by_head is not None:
            for head, cat_counts in expected_counts_by_head.items():
                got_cats = results_by_head.get(head, {})
                missing = sorted(set(cat_counts.keys()) - set(got_cats.keys()))
                extra = sorted(set(got_cats.keys()) - set(cat_counts.keys()))
                if missing or extra:
                    raise RuntimeError(f"[{head}] Category completeness check failed: missing={missing}, extra={extra}")
                for cat, exp_n in cat_counts.items():
                    if int(got_cats[cat]["n_images"]) != int(exp_n):
                        raise RuntimeError(
                            f"[{head}/{cat}] Expected {exp_n} images, worker processed {got_cats[cat]['n_images']}"
                        )
        return results_by_head
