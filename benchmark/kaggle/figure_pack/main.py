"""Copy the photos of the thesis figures from the verified dataset copies (Kaggle, CPU only).

What: the test photos in PHOTOS (chosen by thesis/data/pick_examples.py; tests/benchmark/test_figure_pack.py checks that
the list equals thesis/data/examples.json) and, for the sets with references, the 4 standard-draw references of seed 10
(benchmark/draws.csv). Files are copied unchanged.
Outputs (/kaggle/working/figure_pack/): <dataset>__<class>/test/<name>, <dataset>__<class>/ref/<rank>_<name>,
PACK.json (id, file, SHA-256 of every photo).
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

PHOTOS = [('mvtec', 'hazelnut', '/hazelnut/test/cut/014.png'),
 ('mvtec', 'transistor', '/transistor/test/misplaced/002.png'),
 ('visa', 'pcb1', '/pcb1/test/bad/045.JPG'),
 ('mpdd', 'metal_plate', '/metal_plate/test/total_rust/007.png'),
 ('btad', '01', '/01/test/ko/0029.bmp'),
 ('liver_ct', 'liver_ct', 'test/ungood/img/4_452.png'),
 ('mpdd', 'bracket_black', '/bracket_black/test/hole/003.png'),
 ('btad', '03', '/03/test/ko/0011.bmp'),
 ('brainmri', 'brainmri', '/yes/Y39.jpg'),
 ('brainmri', 'brainmri', '/no/39 no.jpg'),
 ('brainmri', 'brainmri', '/no/14 no.jpg'),
 ('brainmri', 'brainmri', '/no/No11.jpg'),
 ('brainmri', 'brainmri', '/no/no 7.jpeg'),
 ('brainmri', 'brainmri', '/no/no 98.jpg'),
 ('brainmri', 'brainmri', '/no/no 2.jpg'),
 ('brainmri', 'brainmri', '/no/no 923.jpg'),
 ('brainmri', 'brainmri', '/no/21 no.jpg')]
OUT = Path("/kaggle/working")


def main() -> None:
    code = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json") if (p.parent / "defectlens_bench").is_dir()]
    vfm = [p.parent for p in Path("/kaggle/input").rglob("MANIFEST.json")
           if "anomalyvfm-repro-code-bundle" in p.read_text()]
    if len(code) != 1 or len(vfm) != 1:
        raise RuntimeError(f"expected one bundle each, found {code} and {vfm}")
    data = code[0] / "benchmark_data"
    sys.path[:0] = [str(code[0]), str(data), str(vfm[0] / "repo" / "src")]
    import kaggle_common as kc
    from anomalyvfm_repro import notebook

    prep = kc.setup(notebook.Status(OUT), extract_d1=True)
    kc.add_liver(prep, data)
    jobs = {(j["ds"], j["c"]): j for j in kc.build_jobs(kc.only(prep, {p[0] for p in PHOTOS}), data)}
    pack = []

    def take(kind: str, ds: str, c: str, name: str, src: Path, rank: int | None = None) -> None:
        file = f"{ds}__{c}/{kind}/" + (f"{rank}_" if rank is not None else "") + src.name
        dest = OUT / "figure_pack" / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        pack.append({"kind": kind, "dataset": ds, "class": c, "id": name, "rank": rank, "file": file,
                     "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})

    for ds, c, name in PHOTOS:
        job = jobs[(ds, c)]
        take("test", ds, c, name, Path(job["files"][job["ids"].index(name)]))
        for rank, p in enumerate(job["refs"].get("4_10", [])):
            take("ref", ds, c, p.rsplit("/", 1)[1], Path(p), rank)
    (OUT / "figure_pack" / "PACK.json").write_text(json.dumps(pack, indent=1))
    print(len(pack), "photos")


if __name__ == "__main__":
    main()
