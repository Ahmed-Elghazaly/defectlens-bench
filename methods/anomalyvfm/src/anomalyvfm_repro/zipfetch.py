"""Pull single files out of the released 94 GB synthetic-data zip with HTTP range requests, each CRC-checked.

Why: one training run reads only 6,400 (code config) or 16,000 (paper config) of the 56,406 training images, so
downloading the whole zip is wasted time and disk (K§3.2, DECISIONS 2026-11-29). The zip's central directory was
read once into reference/synthetic_zip_index.csv (offset, sizes, method, CRC-32 of every entry). For one file we
read its 30-byte local header (whose name/extra lengths can differ from the central directory), skip name and
extra, inflate the raw deflate stream and check size and CRC-32 against the index. Downloads use a pinned dataset
revision, so the bytes cannot change under us. Failures are retried, then reported; nothing is skipped silently.
Rate limit (measured D2 v1, 2026-11-29): every request to huggingface.co/.../resolve/... counts against a
"resolvers" limit of 3,000 per 300 s (HF's `ratelimit-policy` header); ~12 range requests/s hit it (HTTP 429). So the
resolve URL is followed once and its signed CDN address (valid ~60 min, range-capable, no such limit) is reused by
all threads until 5 min before it expires (or a 403); a 429 waits for the server's Retry-After.
"""

import argparse
import csv
import os
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX = REPO_ROOT / "reference" / "synthetic_zip_index.csv"
# dataset revision 0187207a… = the release of 2026-04-20 (K§3.2); a range request here was checked on 2026-11-29
ZIP_URL = ("https://huggingface.co/datasets/MaticFuc/AnomalyVFM_Synthetic_Dataset/resolve/"
           "0187207aba275abc207f6edf9c1fa409851a07e2/dataset.zip")
ROOT = "synthetic_dataset_flux_filter_dinov3/"  # every entry's prefix; names below are relative to it
N_TRAINING = 56_406  # sorted glob train/*/*.png of the full data (K§2.1)
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")  # zip spec 4.3.7: the 30-byte local file header
LOCAL_SIG = 0x04034B50


class FetchError(RuntimeError):
    """A file could not be fetched and verified (after all retries)."""


@dataclass(frozen=True)
class Entry:
    name: str  # relative to ROOT
    offset: int  # local header offset in the zip
    csize: int
    usize: int
    method: int  # 0 stored, 8 deflate
    crc: int


def load_index(path: Path = INDEX) -> dict[str, Entry]:
    """name (relative to ROOT) -> Entry, for file entries only (folders have names ending in '/')."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            full = row["name"]
            if full.endswith("/"):
                continue
            if not full.startswith(ROOT) or row["flags"] != "0":
                raise ValueError(f"{path}: unexpected entry {full!r} (prefix or flags; K§3.2 says flags 0)")
            name = full[len(ROOT):]
            out[name] = Entry(name, int(row["local_header_offset"]), int(row["compressed_size"]),
                              int(row["uncompressed_size"]), int(row["method"]), int(row["crc32"], 16))
    return out


def training_names(index: dict[str, Entry]) -> list[str]:
    """The full sorted training list ('train/<ok|bad>/<file>.png'): what the official glob sees on the full data."""
    names = sorted(n for n in index if n.startswith("train/") and n.endswith(".png") and n.count("/") == 2)
    if len(names) != N_TRAINING:
        raise ValueError(f"expected {N_TRAINING} training images, index has {len(names)}")
    return names


def mask_name(train_name: str) -> str | None:
    """The mask a training sample needs: aux_dataset reads file.replace('train', 'ground_truth') for 'bad' only."""
    cls = train_name.split("/")[1]
    return train_name.replace("train", "ground_truth") if cls == "bad" else None


def files_for_samples(samples: list[str]) -> list[str]:
    """Every file a list of training samples needs: the images plus the masks of the defective ones."""
    out = []
    for s in samples:
        out.append(s)
        m = mask_name(s)
        if m is not None:
            out.append(m)
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # urllib then raises HTTPError for the 3xx, whose Location header we read


class Resolver:
    """The address range requests go to: the resolve URL's redirect target, cached until shortly before it expires."""

    def __init__(self, url: str, margin_s: float = 300.0, timeout: float = 60.0):
        self.url, self.margin_s, self.timeout = url, margin_s, timeout
        self._lock = threading.Lock()
        self._target: str | None = None
        self._expires = 0.0
        self.resolves = 0  # how many times the resolve URL was asked (each one counts against HF's limit)

    def get(self) -> str:
        with self._lock:
            if self._target is None or time.time() > self._expires - self.margin_s:
                self._resolve()
            return self._target

    def invalidate(self) -> None:
        with self._lock:
            self._target = None

    def _resolve(self) -> None:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        self.resolves += 1
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=self.timeout):
                self._target, self._expires = self.url, float("inf")  # no redirect: the URL serves the bytes
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            target = urllib.parse.urljoin(self.url, e.headers["Location"])
            q = urllib.parse.parse_qs(urllib.parse.urlparse(target).query)
            # signed CDN URLs carry their expiry (epoch seconds); without one, re-resolve after 10 min
            self._target, self._expires = target, float(q.get("Expires", [time.time() + 600])[0])


def _get_range(url: str, start: int, end: int, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # follows the HF redirect, keeping the Range header
        if resp.status != 206:
            raise FetchError(f"expected HTTP 206 for a range request, got {resp.status}")
        content_range = resp.headers.get("Content-Range", "")
        data = resp.read()
    # a range past the end of the file is cut at the last byte (RFC 9110 14.1.2); only that may be short
    at_eof = content_range.endswith(f"/{start + len(data)}") and content_range.startswith(f"bytes {start}-")
    if len(data) != end - start + 1 and not at_eof:
        raise FetchError(f"short read: asked {end - start + 1} bytes at {start}, got {len(data)}")
    return data


def decode(entry: Entry, blob: bytes) -> bytes | int:
    """File bytes from a blob starting at the local header, or the total blob length needed if it is too short."""
    if len(blob) < LOCAL_HEADER.size:
        return LOCAL_HEADER.size
    sig, _, _, method, _, _, _, _, _, name_len, extra_len = LOCAL_HEADER.unpack_from(blob)
    if sig != LOCAL_SIG:
        raise FetchError(f"{entry.name}: no local file header at offset {entry.offset}")
    if method != entry.method:
        raise FetchError(f"{entry.name}: local header method {method} != index {entry.method}")
    start = LOCAL_HEADER.size + name_len + extra_len
    if len(blob) < start + entry.csize:
        return start + entry.csize
    raw = blob[start:start + entry.csize]
    if entry.method == 8:
        inflater = zlib.decompressobj(-15)  # raw deflate stream, no zlib header
        data = inflater.decompress(raw) + inflater.flush()
    elif entry.method == 0:
        data = raw
    else:
        raise FetchError(f"{entry.name}: unsupported compression method {entry.method}")
    if len(data) != entry.usize or zlib.crc32(data) != entry.crc:
        raise FetchError(f"{entry.name}: size/CRC-32 mismatch (got {len(data)} B, crc {zlib.crc32(data):08x}, "
                         f"index {entry.usize} B, crc {entry.crc:08x})")
    return data


def fetch_entry(entry: Entry, url: "str | Resolver" = ZIP_URL, slack: int = 256, retries: int = 6,
                backoff: float = 2.0, timeout: float = 60.0) -> bytes:
    """Download and verify one file; usually one request (header + name + `slack` extra bytes + data)."""
    source = url if isinstance(url, Resolver) else Resolver(url, timeout=timeout)
    last: Exception | None = None
    for attempt in range(retries + 1):
        wait = backoff * 2**attempt
        try:
            target = source.get()
            want = LOCAL_HEADER.size + len(entry.name) + len(ROOT) + slack + entry.csize
            blob = _get_range(target, entry.offset, entry.offset + want - 1, timeout)
            out = decode(entry, blob)
            if isinstance(out, int):  # the extra field was longer than the slack: fetch the rest
                blob += _get_range(target, entry.offset + len(blob), entry.offset + out - 1, timeout)
                out = decode(entry, blob)
            if isinstance(out, int):
                raise FetchError(f"{entry.name}: blob still too short after a second request")
            return out
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 403:  # signed CDN URL expired or refused: resolve again
                source.invalidate()
            if e.code == 429:  # rate limited: wait at least as long as the server asks
                wait = max(wait, float(e.headers.get("Retry-After") or 0))
        except (FetchError, urllib.error.URLError, OSError, zlib.error) as e:
            last = e
        if attempt < retries:
            time.sleep(wait)
    raise FetchError(f"{entry.name}: failed after {retries + 1} attempts: {last}")


def _file_ok(path: Path, entry: Entry) -> bool:
    return path.is_file() and path.stat().st_size == entry.usize and zlib.crc32(path.read_bytes()) == entry.crc


def check_files(names: list[str], root: Path, index: dict[str, Entry], workers: int = 8) -> list[str]:
    """Names under `root` that are missing or differ from the zip index (size or CRC-32); [] when all are good."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(pool.map(lambda n: _file_ok(root / n, index[n]), names))
    return [n for n, good in zip(names, ok) if not good]


def pull(names: list[str], dest: Path, index: dict[str, Entry], url: str = ZIP_URL, workers: int = 16,
         **fetch_kwargs) -> dict:
    """Fetch `names` (relative) into dest/<name>; files already present with the right CRC are kept.

    Raises FetchError listing every file that failed (the others stay written and verified)."""
    missing = [n for n in names if n not in index]
    if missing:
        raise KeyError(f"{len(missing)} names are not in the zip index, e.g. {missing[0]!r}")
    t0 = time.perf_counter()
    stats = {"requested": len(names), "fetched": 0, "kept": 0, "bytes": 0, "failed": []}
    source = Resolver(url, timeout=fetch_kwargs.get("timeout", 60.0))  # one CDN address shared by all threads

    def one(name: str) -> tuple[str, int]:
        entry, path = index[name], dest / name
        if _file_ok(path, entry):
            return "kept", 0
        data = fetch_entry(entry, source, **fetch_kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written file under the real name
        return "fetched", len(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, n): n for n in names}
        for fut in as_completed(futures):
            try:
                kind, nbytes = fut.result()
                stats[kind] += 1
                stats["bytes"] += nbytes
            except FetchError as e:
                stats["failed"].append(f"{futures[fut]}: {e}")
    stats["seconds"] = time.perf_counter() - t0
    stats["resolves"] = source.resolves
    if stats["failed"]:
        raise FetchError(f"{len(stats['failed'])} of {len(names)} files failed:\n  " + "\n  ".join(stats["failed"]))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    fl = sub.add_parser("file-list", help="write the full sorted training list (for train.py --file-list)")
    fl.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pull", help="fetch the images (and masks) of a sample list")
    p.add_argument("--samples", type=Path, required=True, help="one training name per line (replay output)")
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    index = load_index()
    if args.cmd == "file-list":
        args.out.write_text("\n".join(training_names(index)) + "\n")
        print(f"{N_TRAINING} names written to {args.out}")
        return
    samples = [s for s in args.samples.read_text().splitlines() if s]
    stats = pull(files_for_samples(samples), args.dest, index, workers=args.workers)
    print({k: v for k, v in stats.items() if k != "failed"})


if __name__ == "__main__":
    main()
