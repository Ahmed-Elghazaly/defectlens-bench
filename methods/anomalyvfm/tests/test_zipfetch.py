"""Zip range-reader: exact bytes from a real zip over HTTP, CRC failures caught, retries, resume, parallel (S5)."""

import csv
import os
import re
import threading
import time
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from anomalyvfm_repro import zipfetch as zf

FAST = {"backoff": 0.0, "timeout": 5.0}  # no sleeping between retries in tests


class RangeServer(ThreadingHTTPServer):
    """Serves one file with Range support; `fail` = how many next requests get HTTP 500, `corrupt` = how many get
    one flipped byte in the middle (both thread-safe counters)."""

    def __init__(self, data: bytes):
        super().__init__(("127.0.0.1", 0), RangeHandler)
        self.data, self.fail, self.corrupt, self.requests = data, 0, 0, 0
        self.throttle, self.forbid, self.resolve_hits, self.expires = 0, 0, 0, None
        self.lock = threading.Lock()

    def take(self, attr: str) -> bool:
        with self.lock:
            self.requests += attr == "fail"  # counted once per request (take('fail') is called first)
            if getattr(self, attr) > 0:
                setattr(self, attr, getattr(self, attr) - 1)
                return True
            return False


class RangeHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (http.server API)
        srv: RangeServer = self.server
        if self.path.startswith("/resolve/"):  # like huggingface.co/.../resolve/...: redirect to a signed CDN URL
            with srv.lock:
                srv.resolve_hits += 1
            expires = srv.expires if srv.expires is not None else int(time.time()) + 3600
            self.send_response(302)
            self.send_header("Location", f"/cdn/dataset.zip?Expires={expires}&Signature=x")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if srv.take("throttle"):
            self.send_response(429)
            self.send_header("Retry-After", "7")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if srv.take("forbid"):
            self.send_error(403)
            return
        if srv.take("fail"):
            self.send_error(500)
            return
        m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if not m:
            self.send_error(400)
            return
        start, end = int(m[1]), min(int(m[2]), len(srv.data) - 1)
        body = bytearray(srv.data[start:end + 1])
        if srv.take("corrupt") and body:
            body[len(body) // 2] ^= 0xFF  # inside the compressed data, not the slack after it
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(srv.data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(bytes(body))

    def log_message(self, *args):
        pass


@pytest.fixture()
def served_zip(tmp_path):
    """A zip in the released layout (deflate, one stored entry, one entry with a 600-byte extra field), its index CSV
    in the reference format, and a local range server for it."""
    rng = np.random.default_rng(0)
    contents = {}
    path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo(zf.ROOT), b"")  # folder entry, like the release
        for i in range(6):
            for cls in ("ok", "bad"):
                name = f"train/{cls}/{i:05d}.png"
                contents[name] = rng.integers(0, 256, 3000 + i * 100, dtype=np.uint8).tobytes() + b"\0" * 2000
                z.writestr(zf.ROOT + name, contents[name])
            name = f"ground_truth/bad/{i:05d}.png"
            contents[name] = b"\0" * 900 + bytes([i])
            info = zipfile.ZipInfo(zf.ROOT + name)
            info.compress_type = zipfile.ZIP_STORED if i == 0 else zipfile.ZIP_DEFLATED
            if i == 1:
                info.extra = struct_extra(600)  # local extra longer than the default slack (256)
            z.writestr(info, contents[name])
    index_csv = tmp_path / "index.csv"
    with zipfile.ZipFile(path) as z, open(index_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "local_header_offset", "compressed_size", "uncompressed_size", "method", "crc32", "flags"])
        for info in z.infolist():
            w.writerow([info.filename, info.header_offset, info.compress_size, info.file_size, info.compress_type,
                        f"{info.CRC:08x}", info.flag_bits])
    server = RangeServer(path.read_bytes())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{server.server_port}/dataset.zip", "server": server,
           "index": zf.load_index(index_csv), "contents": contents}
    server.shutdown()


def struct_extra(n: int) -> bytes:
    """One zip extra-field record (header id 0xCAFE, an id no reader interprets) with an n-4 byte payload."""
    return (0xCAFE).to_bytes(2, "little") + (n - 4).to_bytes(2, "little") + b"x" * (n - 4)


def test_every_entry_comes_back_exactly(served_zip):
    for name, entry in served_zip["index"].items():
        assert zf.fetch_entry(entry, served_zip["url"], **FAST) == served_zip["contents"][name], name


def test_stored_entry_and_long_extra_field(served_zip):
    idx = served_zip["index"]
    assert idx["ground_truth/bad/00000.png"].method == 0
    srv = served_zip["server"]
    source = zf.Resolver(served_zip["url"])
    source.get()  # resolve first, so only range requests are counted below
    before = srv.requests
    assert zf.fetch_entry(idx["ground_truth/bad/00001.png"], source, **FAST) == served_zip["contents"][
        "ground_truth/bad/00001.png"]
    assert srv.requests - before == 2  # the 600-byte extra needed a second request


def test_last_entry_past_end_of_file(served_zip):
    """The slack can run past the end of a small zip: the server cuts the range at the last byte; that is fine."""
    idx = served_zip["index"]
    last = max(idx.values(), key=lambda e: e.offset)
    assert zf.fetch_entry(last, served_zip["url"], slack=10**6, **FAST) == served_zip["contents"][last.name]


def test_crc_failure_is_retried_then_succeeds(served_zip):
    served_zip["server"].corrupt = 2
    e = served_zip["index"]["train/ok/00003.png"]
    assert zf.fetch_entry(e, served_zip["url"], retries=2, **FAST) == served_zip["contents"][e.name]


def test_crc_failure_beyond_retries_raises(served_zip):
    served_zip["server"].corrupt = 10
    e = served_zip["index"]["train/ok/00003.png"]
    with pytest.raises(zf.FetchError, match="failed after 3 attempts.*CRC-32 mismatch"):
        zf.fetch_entry(e, served_zip["url"], retries=2, **FAST)


def test_http_errors_are_retried(served_zip):
    served_zip["server"].fail = 3
    e = served_zip["index"]["train/bad/00002.png"]
    assert zf.fetch_entry(e, served_zip["url"], retries=3, **FAST) == served_zip["contents"][e.name]


def test_wrong_offset_is_detected(served_zip):
    e = served_zip["index"]["train/bad/00002.png"]
    shifted = zf.Entry(e.name, e.offset + 1, e.csize, e.usize, e.method, e.crc)
    with pytest.raises(zf.FetchError, match="no local file header"):
        zf.fetch_entry(shifted, served_zip["url"], retries=0, **FAST)


def test_pull_parallel_resume_and_masks(served_zip, tmp_path):
    idx, url = served_zip["index"], served_zip["url"]
    samples = ["train/bad/00001.png", "train/ok/00004.png", "train/bad/00005.png"]
    names = zf.files_for_samples(samples)
    assert names == ["train/bad/00001.png", "ground_truth/bad/00001.png", "train/ok/00004.png",
                     "train/bad/00005.png", "ground_truth/bad/00005.png"]
    dest = tmp_path / "pulled"
    stats = zf.pull(names, dest, idx, url, workers=4, **FAST)
    assert (stats["fetched"], stats["kept"], stats["failed"]) == (5, 0, [])
    for n in names:
        assert (dest / n).read_bytes() == served_zip["contents"][n]
    assert not list(dest.rglob("*.part"))
    (dest / names[0]).write_bytes(b"truncated")  # a damaged file is fetched again, good ones are kept
    stats = zf.pull(names, dest, idx, url, workers=4, **FAST)
    assert (stats["fetched"], stats["kept"]) == (1, 4)
    assert (dest / names[0]).read_bytes() == served_zip["contents"][names[0]]


def test_pull_reports_every_failure(served_zip, tmp_path):
    served_zip["server"].fail = 10**6
    with pytest.raises(zf.FetchError, match="2 of 2 files failed"):
        zf.pull(["train/ok/00000.png", "train/ok/00001.png"], tmp_path / "d", served_zip["index"], served_zip["url"],
                workers=2, retries=1, **FAST)


def test_pull_rejects_unknown_names(served_zip, tmp_path):
    with pytest.raises(KeyError, match="not in the zip index"):
        zf.pull(["train/ok/99999.png"], tmp_path, served_zip["index"], served_zip["url"])


def test_mask_names_follow_aux_dataset():
    assert zf.mask_name("train/bad/01234.png") == "ground_truth/bad/01234.png"
    assert zf.mask_name("train/ok/01234.png") is None


def test_real_index_and_training_list():
    idx = zf.load_index()
    assert len(idx) == 84_615 - 6  # the release minus its 6 folder entries (K§3.2)
    names = zf.training_names(idx)
    assert len(names) == zf.N_TRAINING and names == sorted(names)
    assert sum(n.startswith("train/bad/") for n in names) == sum(n.startswith("train/ok/") for n in names) == 28_203
    assert all(zf.mask_name(n) in idx for n in names if "/bad/" in n)  # every defect has its mask in the zip
    assert {e.method for e in idx.values()} == {8}


@pytest.mark.skipif(os.environ.get("ANOMALYVFM_NETWORK_TESTS") != "1", reason="set ANOMALYVFM_NETWORK_TESTS=1")
def test_live_fetch_from_hugging_face():
    idx = zf.load_index()
    name = zf.training_names(idx)[0]
    data = zf.fetch_entry(idx[name], retries=1)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and zlib.crc32(data) == idx[name].crc


def test_resolve_once_then_ranges_go_to_the_cdn(served_zip, tmp_path):
    """D2 v1 hit HF's 3,000-per-300-s resolve limit: a whole pull must resolve once, not once per file."""
    srv, idx = served_zip["server"], served_zip["index"]
    url = served_zip["url"].replace("/dataset.zip", "/resolve/dataset.zip")
    names = sorted(idx)
    stats = zf.pull(names, tmp_path / "d", idx, url, workers=4, **FAST)
    assert stats["fetched"] == len(names) and stats["resolves"] == 1 and srv.resolve_hits == 1
    for n in names:
        assert (tmp_path / "d" / n).read_bytes() == served_zip["contents"][n]


def test_resolver_renews_before_expiry(served_zip):
    srv = served_zip["server"]
    srv.expires = int(time.time()) + 60  # inside the 300 s margin: every get() must resolve again
    r = zf.Resolver(served_zip["url"].replace("/dataset.zip", "/resolve/dataset.zip"))
    assert r.get().startswith(served_zip["url"].rsplit("/", 1)[0] + "/cdn/dataset.zip?Expires=")
    r.get()
    assert r.resolves == srv.resolve_hits == 2


def test_forbidden_cdn_url_is_resolved_again(served_zip):
    srv = served_zip["server"]
    srv.forbid = 1
    r = zf.Resolver(served_zip["url"].replace("/dataset.zip", "/resolve/dataset.zip"))
    e = served_zip["index"]["train/ok/00002.png"]
    assert zf.fetch_entry(e, r, retries=2, **FAST) == served_zip["contents"][e.name]
    assert r.resolves == 2


def test_rate_limit_waits_for_retry_after(served_zip, monkeypatch):
    waits = []
    monkeypatch.setattr(zf.time, "sleep", waits.append)
    served_zip["server"].throttle = 2
    e = served_zip["index"]["train/bad/00004.png"]
    assert zf.fetch_entry(e, served_zip["url"], retries=3, **FAST) == served_zip["contents"][e.name]
    assert waits == [7.0, 7.0]  # the server's Retry-After, not the (zero) test backoff


def test_check_files_finds_missing_and_damaged(served_zip, tmp_path):
    idx = served_zip["index"]
    names = ["train/ok/00001.png", "train/bad/00001.png", "ground_truth/bad/00001.png"]
    zf.pull(names, tmp_path, idx, served_zip["url"], workers=2, **FAST)
    assert zf.check_files(names, tmp_path, idx) == []
    (tmp_path / names[1]).write_bytes(b"x")
    (tmp_path / names[2]).unlink()
    assert zf.check_files(names, tmp_path, idx) == names[1:]
