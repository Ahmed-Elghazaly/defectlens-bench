"""Two checks on the released checkpoints (D1, CPU): do the HF and Drive files hold the same tensors, and does
test.py's own loading code accept each file for the model it builds?

Why: the authors' results CSVs were made with one of the two releases (README: the Drive files "slightly changed"
when the HF ones were added, K§1.3); equal tensors would make the question moot. And Step A loads HF files into
test.py's hub-built model (patch 0007, DECISIONS S1): any name or shape mismatch must surface here, on CPU, not in
a GPU session. The load check runs test.py's main() unchanged up to its first `.cuda()` call, which comes right
after the three strict load_state_dict calls, so the exact official loading code is what is tested.
Usage (venv): python -m anomalyvfm_repro.weights_check compare <pkl> <safetensors> <out.json>
              python -m anomalyvfm_repro.weights_check load <patched tree> <checkpoint> <out.json> [-- test.py args]
              python -m anomalyvfm_repro.weights_check compare-pkl <a.pkl> <b.pkl> <out.json>
              python -m anomalyvfm_repro.weights_check reconcile <tree> <pkl> <reconciled.pkl> <out.json> <model> <size>
"""

import json
import sys
from pathlib import Path

import torch


class LoadedOK(Exception):
    """Raised at test.py's first .cuda() call: every load_state_dict before it succeeded."""


def compare(pkl: Path, st: Path) -> dict:
    """Tensor-by-tensor comparison of a Drive .pkl and an HF safetensors file of the same backbone."""
    from safetensors.torch import load_file

    a = torch.load(pkl, map_location="cpu", weights_only=True)  # as test.py loads it (weights_only default)
    b = load_file(str(st))
    flat_a = {f"{part[:-len('_state_dict')]}.{k}": v for part, sd in a.items() for k, v in sd.items()}
    only_a, only_b = sorted(set(flat_a) - set(b)), sorted(set(b) - set(flat_a))
    common = sorted(set(flat_a) & set(b))
    equal, shape_diff, value_diff, max_abs = 0, [], [], 0.0
    for k in common:
        x, y = flat_a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            shape_diff.append(f"{k}: {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}")
        elif torch.equal(x, y):
            equal += 1
        else:
            value_diff.append(k)
            if x.is_floating_point():
                max_abs = max(max_abs, (x.double() - y.double()).abs().max().item())
    return {"pkl_top_keys": sorted(a), "n_pkl": len(flat_a), "n_safetensors": len(b), "n_common": len(common),
            "only_pkl": only_a[:20], "only_safetensors": only_b[:20], "n_equal": equal,
            "n_shape_or_dtype_diff": len(shape_diff), "shape_or_dtype_diff": shape_diff[:20],
            "n_value_diff": len(value_diff), "value_diff_examples": value_diff[:20], "max_abs_diff": max_abs,
            "identical": not only_a and not only_b and not shape_diff and not value_diff}


def compare_pkls(a_path: Path, b_path: Path) -> dict:
    """Two train.py model.pkl files, tensor by tensor (G3: a resumed run against the uninterrupted one)."""
    a = torch.load(a_path, map_location="cpu", weights_only=True)
    b = torch.load(b_path, map_location="cpu", weights_only=True)
    flat_a = {f"{p}.{k}": v for p, sd in a.items() for k, v in sd.items()}
    flat_b = {f"{p}.{k}": v for p, sd in b.items() for k, v in sd.items()}
    if flat_a.keys() != flat_b.keys():
        return {"identical": False, "error": "different tensor names"}
    diffs = [k for k in flat_a if not torch.equal(flat_a[k], flat_b[k])]
    max_abs = max(((flat_a[k].double() - flat_b[k].double()).abs().max().item() for k in diffs
                   if flat_a[k].is_floating_point()), default=0.0)
    return {"identical": not diffs, "n": len(flat_a), "n_different": len(diffs), "max_abs_diff": max_abs,
            "different_examples": diffs[:10]}


def reconcile(tree: Path, pkl: Path, out: Path, model: str, image_size: int, rank: int = 64,
              peft: str = "dora", model_factory=None) -> dict:
    """Drop checkpoint tensors the pinned model does not have, only if each equals the frozen pretrained value.

    Why: the released DINOv2 Drive .pkl (2026-04-08) predates the 2026-04-20 PEFT-wrapper change; besides the
    current names it carries `attn.proj.weight` / `attn.proj.bias` duplicates (D1, A1 dry run) that the pinned
    code's strict load rejects. Every dropped tensor must be bit-equal to the base model's pretrained tensor of the
    same name (frozen by PEFT), and no model tensor may be missing, so the reconciled file defines exactly the same
    network. Named change "dinov2 checkpoint reconciled" (DECISIONS); test.py itself stays unchanged.
    """
    if pkl.suffix != ".pkl":
        raise ValueError(f"{pkl.name}: reconcile reads test.py's .pkl format only")
    sys.path.insert(0, str(tree))
    from models.model import BACKBONES, FeatureExtractor
    from peft_local.peft_func import PeftType

    factory = model_factory or FeatureExtractor
    net = factory(BACKBONES(model), image_size).model
    pretrained = {k: v.detach().clone() for k, v in net.state_dict().items()}  # before PEFT wraps any layer
    net.add_peft(rank, peft_type=PeftType(peft))
    wanted = net.state_dict()
    ckpt = torch.load(pkl, map_location="cpu", weights_only=True)
    sd = ckpt["model_state_dict"]
    missing = sorted(set(wanted) - set(sd))
    if missing:
        raise RuntimeError(f"checkpoint lacks {len(missing)} model tensors, e.g. {missing[:3]}: cannot reconcile")
    extra = sorted(set(sd) - set(wanted))
    not_frozen = [k for k in extra if k not in pretrained or pretrained[k].shape != sd[k].shape
                  or not torch.equal(pretrained[k], sd[k].cpu())]
    if not_frozen:
        raise RuntimeError(f"{len(not_frozen)} extra tensors differ from the pretrained weights, e.g. {not_frozen[:3]}")
    ckpt["model_state_dict"] = {k: v for k, v in sd.items() if k in wanted}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    return {"source": pkl.name, "out": out.name, "dropped": len(extra), "dropped_examples": extra[:4],
            "all_dropped_equal_pretrained": True, "kept": len(ckpt["model_state_dict"])}


def load_with_test_py(tree: Path, checkpoint: Path, test_argv: list[str], model_factory=None) -> dict:
    """Run tree/test.py main() with -p checkpoint until its first .cuda(); report success or the error."""
    sys.path.insert(0, str(tree))

    def stop(self, *a, **k):
        raise LoadedOK

    torch.nn.Module.cuda = stop
    import test as vfm_test  # the tree's test.py (first on sys.path), not the stdlib package

    if model_factory is not None:
        vfm_test.FeatureExtractor = model_factory
    saved, sys.argv = sys.argv, ["test.py", "-p", str(checkpoint), *test_argv]
    try:
        vfm_test.main(vfm_test.get_args())
    except LoadedOK:
        return {"checkpoint": checkpoint.name, "loaded": True}
    except Exception as e:  # noqa: BLE001  (the error text is the result of this check)
        return {"checkpoint": checkpoint.name, "loaded": False, "error": f"{type(e).__name__}: {str(e)[:2000]}"}
    finally:
        sys.argv = saved
    return {"checkpoint": checkpoint.name, "loaded": False, "error": "main() returned without reaching .cuda()"}


def main() -> None:
    cmd, *rest = sys.argv[1:]
    if cmd == "compare":
        pkl, st, out = map(Path, rest)
        result = compare(pkl, st)
    elif cmd == "compare-pkl":
        pa, pb, out = map(Path, rest)
        result = compare_pkls(pa, pb)
    elif cmd == "reconcile":
        tree, pkl, rec_out, out, model, size = rest
        result = reconcile(Path(tree), Path(pkl), Path(rec_out), model, int(size))
        out = Path(out)
    elif cmd == "load":
        tree, ckpt, out, *tail = rest
        tree, ckpt, out = Path(tree), Path(ckpt), Path(out)
        result = load_with_test_py(tree, ckpt, tail[1:] if tail[:1] == ["--"] else tail)
    else:
        raise SystemExit(__doc__)
    out.parent.mkdir(parents=True, exist_ok=True)  # D1 v1 stopped here: checks/ did not exist yet
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}))


if __name__ == "__main__":
    main()
