"""Checks and summaries a GPU notebook runs between its steps (always inside the locked venv).

- `gate`: the G2 rehearsal gate. (a) single-pass engine vs official test.py, every setting, byte for byte;
  (b) evaluator with patch 0001 vs without it. Writes gate.json; the notebook reads its verdict.
- `aggregate`: per direction and shot count, the authors' mean ± std (their own code, 1-decimal inputs) and our
  unrounded mean / sample std, from the per-setting folders the runner wrote.
- `resume-check`: G3, an uninterrupted 2-epoch training vs 1 epoch + resume: same keys and shapes, and the largest
  parameter difference (reported, not gated: GPU backward passes use non-deterministic atomics).
"""

import argparse
import json
import shutil
from pathlib import Path

from . import protocol
from .results import compare_runs, full_mean_std, official_mean_std


def setting_dir(root: Path, direction: str, shots: int, seed: int) -> Path:
    """Folder the runner writes for one setting."""
    return root / direction / f"{shots}shot_seed{seed}"


def gate(official: Path, single: Path, no0001: Path, direction: str, pairs: list[tuple[int, int]],
         no0001_pairs: list[tuple[int, int]]) -> dict:
    """Verdict of the G2 gate for one direction; empty problem lists mean identical outputs."""
    dataset = protocol.DIRECTIONS[direction].test
    single_pass = {f"{k}:{s}": compare_runs(setting_dir(official, direction, k, s),
                                           setting_dir(single, direction, k, s), dataset, k, s) for k, s in pairs}
    patch_0001 = {f"{k}:{s}": compare_runs(setting_dir(official, direction, k, s),
                                          setting_dir(no0001, direction, k, s), dataset, k, s)
                  for k, s in no0001_pairs}
    return {"direction": direction,
            "single_pass_identical": all(not p for p in single_pass.values()), "single_pass": single_pass,
            "patch_0001_identical": all(not p for p in patch_0001.values()), "patch_0001": patch_0001}


def aggregate(root: Path, direction: str, upstream: Path, out: Path, shots: list[int] | None = None) -> list[Path]:
    """Write <dataset>_<k>shot_mean_std.csv (authors' way) and ..._full.csv (unrounded) for k = 1, 2, 4.
    shots: only these shot counts were run (Phase 7 zero-shot-only sets: [0]; gpu9-v1 failed without it)."""
    dataset = protocol.DIRECTIONS[direction].test
    out.mkdir(parents=True, exist_ok=False)
    written = []
    for k, seeds in protocol.SHOT_SEEDS.items():
        if shots is not None and k not in shots:
            continue
        official = [setting_dir(root, direction, k, s) / f"{dataset}_{s}seed_{k}shot.csv" for s in seeds]
        full = [setting_dir(root, direction, k, s) / f"{protocol.log_stem(dataset, s, k)}_metrics_full.csv"
                for s in seeds]
        for f in official:  # the authors' aggregation reads one folder
            shutil.copyfile(f, out / f.name)
        if len(seeds) == 1:
            continue  # zero-shot: one seed, nothing to aggregate
        table = official_mean_std(upstream, [out / f.name for f in official])
        written.append(out / f"{dataset}_{k}shot_mean_std.csv")
        table.to_csv(written[-1], index=False)
        written.append(out / f"{dataset}_{k}shot_mean_std_full.csv")
        full_mean_std(full).to_csv(written[-1], index=False)
    return written


def resume_check(uninterrupted: Path, resumed: Path, epoch: int) -> dict:
    """Compare epoch_<epoch>.pth of the two training rehearsals."""
    import torch  # noqa: PLC0415  (venv only)

    a = torch.load(uninterrupted / f"epoch_{epoch}.pth")
    b = torch.load(resumed / f"epoch_{epoch}.pth")
    report = {"same_structure": True, "max_abs_diff": 0.0}
    for part in ("textual_learner", "visual_learner", "pq_learner"):
        if a[part].keys() != b[part].keys():
            report["same_structure"] = False
            continue
        for key, value in a[part].items():
            if value.shape != b[part][key].shape:
                report["same_structure"] = False
            elif value.is_floating_point():
                report["max_abs_diff"] = max(report["max_abs_diff"], (value - b[part][key]).abs().max().item())
    return report


def main() -> None:
    """CLI used by the GPU notebooks."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    for name in ("official", "single", "no0001", "out"):
        g.add_argument(f"--{name}", type=Path, required=True)
    g.add_argument("--direction", required=True, choices=sorted(protocol.DIRECTIONS))
    g.add_argument("--pairs", nargs="+", required=True)
    g.add_argument("--no0001-pairs", nargs="+", required=True)
    a = sub.add_parser("aggregate")
    for name in ("root", "upstream", "out"):
        a.add_argument(f"--{name}", type=Path, required=True)
    a.add_argument("--direction", required=True, choices=sorted(protocol.DIRECTIONS))
    a.add_argument("--shots", type=int, nargs="+", help="shot counts that were run (default: all)")
    r = sub.add_parser("resume-check")
    for name in ("uninterrupted", "resumed", "out"):
        r.add_argument(f"--{name}", type=Path, required=True)
    r.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()

    def pairs(values: list[str]) -> list[tuple[int, int]]:
        return [tuple(int(x) for x in v.split(":")) for v in values]

    if args.cmd == "gate":
        verdict = gate(args.official, args.single, args.no0001, args.direction, pairs(args.pairs),
                       pairs(args.no0001_pairs))
        args.out.write_text(json.dumps(verdict, indent=1))
        print(json.dumps({k: v for k, v in verdict.items() if k.endswith("identical")}))
    elif args.cmd == "aggregate":
        for path in aggregate(args.root, args.direction, args.upstream, args.out, args.shots):
            print("wrote", path)
    else:
        report = resume_check(args.uninterrupted, args.resumed, args.epoch)
        args.out.write_text(json.dumps(report, indent=1))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
