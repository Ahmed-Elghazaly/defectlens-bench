"""Pre-fetch a Hugging Face model repo at a pinned revision into the HF cache and check its weight file's hash.

Why: patch 0008 makes CLIP and SigLIP2 load `AutoModel.from_pretrained(<repo>, revision=<pin>)`; fetching the same
revision first (small JSON/text files + the one weight file) lets us check the weight file's published LFS
SHA-256 before a GPU minute is spent, and from_pretrained then reads the cached files (K§3.1).
Usage (venv): python -m anomalyvfm_repro.hfcache <repo> <revision> <weight file> <sha256> <bytes>
"""

import hashlib
import json
import sys
from pathlib import Path


def prefetch(repo: str, revision: str, weight_file: str, sha256: str, nbytes: int) -> dict:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", weight_file]))
    path = root / weight_file
    size = path.stat().st_size
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if size != nbytes or digest.hexdigest() != sha256:
        raise RuntimeError(f"{repo}@{revision}/{weight_file}: {size} B sha256 {digest.hexdigest()}, "
                           f"expected {nbytes} B {sha256}")
    return {"repo": repo, "revision": revision, "file": weight_file, "bytes": size, "sha256": sha256,
            "snapshot": str(root)}


def main() -> None:
    repo, revision, weight_file, sha256, nbytes = sys.argv[1:]
    print(json.dumps(prefetch(repo, revision, weight_file, sha256, int(nbytes))))


if __name__ == "__main__":
    main()
