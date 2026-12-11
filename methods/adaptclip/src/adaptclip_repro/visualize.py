"""Example pictures: what a checkpoint's anomaly map looks like on a few test images (for the guide and the slides).

What: `capture` evaluates one checkpoint on a small subset with the single-pass engine (multi_eval.run, exactly the
evaluation code of the measured runs) and keeps each image's pixel anomaly map and image score per setting; `compose`
draws a grid: input image, the true defect outline (green), then one heat map per (checkpoint, setting) with the
image score written on it. Heat-map colours use a fixed scale, 0 (blue) to 1 (red), the same for every tile, so a
normal image stays blue instead of being stretched to look anomalous (the upstream visualiser stretches each image).
Why: pictures only; no number from these runs is reported (the subset is tiny). Runs on Kaggle (needs the model).
"""

import argparse
import json
from pathlib import Path

import numpy as np

TILE = 256  # pixels per grid cell
HEADER = 44


def capture_hook(store: dict):
    """on_batch callback for multi_eval.run: keep mask, label, class and every setting's map and score per image."""

    def on_batch(items, outputs, settings) -> None:
        masks = items["img_mask"][:, 0].cpu().numpy() > 0.5
        for i, path in enumerate(items["img_path"]):
            entry = store.setdefault(path, {"cls": items["cls_name"][i], "anomaly": int(items["anomaly"][i]),
                                            "mask": masks[i].astype(np.uint8), "maps": {}, "scores": {}})
            for s, (pixel_map, image_pred) in zip(settings, outputs):
                key = f"{s.shots}shot"
                entry["maps"][key] = pixel_map[i].detach().float().cpu().numpy().astype(np.float16)
                entry["scores"][key] = float(image_pred[i])

    return on_batch


def save_capture(store: dict, out: Path) -> None:
    """One .npz: paths, classes, labels, masks and per-setting maps/scores (images in store order)."""
    paths = list(store)
    keys = list(store[paths[0]]["maps"])
    arrays = {"paths": np.array(paths), "cls": np.array([store[p]["cls"] for p in paths]),
              "anomaly": np.array([store[p]["anomaly"] for p in paths]),
              "masks": np.stack([store[p]["mask"] for p in paths])}
    for k in keys:
        arrays[f"maps_{k}"] = np.stack([store[p]["maps"][k] for p in paths])
        arrays[f"scores_{k}"] = np.array([store[p]["scores"][k] for p in paths])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, settings=np.array(keys), **arrays)


def capture(upstream: Path, dataset: str, data_path: Path, checkpoint: Path, out: Path) -> None:
    """Evaluate on the subset (0-shot and 1-shot seed 10) and save the maps."""
    from . import multi_eval  # noqa: PLC0415  (imports torch/scipy; not needed for compose)

    store: dict = {}
    multi_eval.run(upstream, dataset, data_path, checkpoint, [(0, 10), (1, 10)], out.parent / f"eval_{out.stem}",
                   multi_eval.PAPER_METRICS, on_batch=capture_hook(store))
    save_capture(store, out)


def heat(image: np.ndarray, anomaly_map: np.ndarray) -> np.ndarray:
    """Half image, half JET colour map of the map clipped to [0, 1] (upstream apply_ad_scoremap with a fixed scale)."""
    import cv2  # noqa: PLC0415

    scaled = (np.clip(anomaly_map.astype(np.float32), 0, 1) * 255).astype(np.uint8)
    colour = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (0.5 * image + 0.5 * colour).astype(np.uint8)


def outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Image with the true defect region outlined in green (as the upstream visualiser)."""
    import cv2  # noqa: PLC0415

    out = image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.polylines(out, contours, isClosed=True, color=(0, 255, 0), thickness=3)
    return out


def label(tile: np.ndarray, text: str) -> np.ndarray:
    import cv2  # noqa: PLC0415

    out = tile.copy()
    cv2.rectangle(out, (0, TILE - 30), (TILE, TILE), (0, 0, 0), -1)
    cv2.putText(out, text, (6, TILE - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose(data_path: Path, captures: dict[str, Path], out: Path, paths: list[str] | None = None) -> list[str]:
    """Grid PNG: rows = images, columns = input | true defect | <label> <setting> ...; returns the rows' paths."""
    import cv2  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    loaded = {name: np.load(p) for name, p in captures.items()}
    first = next(iter(loaded.values()))
    rows_paths = list(first["paths"]) if paths is None else paths
    columns = ["input", "true defect"] + [f"{name} {k}" for name, c in loaded.items() for k in c["settings"]]
    rows = []
    for path in rows_paths:
        index = {name: list(c["paths"]).index(path) for name, c in loaded.items()}
        i0 = index[next(iter(loaded))]
        # the model's view: the image resized to a square (the transform resizes, no crop), drawn at TILE pixels
        image = np.asarray(Image.open(data_path / path).convert("RGB").resize((TILE, TILE), Image.BICUBIC))
        small = lambda a, how=cv2.INTER_AREA: cv2.resize(np.asarray(a, np.float32), (TILE, TILE), interpolation=how)  # noqa: E731
        cls, anomalous = str(first["cls"][i0]), bool(first["anomaly"][i0])
        tiles = [label(image, f"{cls} ({'defect' if anomalous else 'normal'})"),
                 outline(image, small(first["masks"][i0], cv2.INTER_NEAREST))]
        for name, c in loaded.items():
            for k in c["settings"]:
                j = index[name]
                tiles.append(label(heat(image, small(c[f"maps_{k}"][j])), f"score {c[f'scores_{k}'][j]:.2f}"))
        rows.append(np.hstack(tiles))
    header = np.full((HEADER, TILE * len(columns), 3), 255, np.uint8)
    for c, text in enumerate(columns):
        cv2.putText(header, text, (c * TILE + 6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([header, *rows])).save(out)
    return rows_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--upstream", type=Path, required=True)
    c.add_argument("--dataset", required=True)
    c.add_argument("--data-path", type=Path, required=True)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("compose")
    g.add_argument("--data-path", type=Path, required=True)
    g.add_argument("--capture", action="append", required=True, metavar="LABEL=NPZ")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--paths", nargs="+", help="rows to draw (default: every captured image)")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.upstream, args.dataset, args.data_path, args.checkpoint, args.out)
    else:
        captures = {v.split("=", 1)[0]: Path(v.split("=", 1)[1]) for v in args.capture}
        print(json.dumps(compose(args.data_path, captures, args.out, args.paths)))


if __name__ == "__main__":
    main()
