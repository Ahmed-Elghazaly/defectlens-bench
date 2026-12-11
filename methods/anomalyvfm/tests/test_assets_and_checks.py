"""Weight downloads (sizes, hashes, Drive confirm page) and the D1 checkpoint checks, on local fakes (D1)."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from anomalyvfm_repro import assets, weights_check
from anomalyvfm_repro.upstream import REPO_ROOT, TREES, patch_files, prepare

HELPERS = Path(__file__).parent / "helpers"
FILE = b"weights" * 1000
CONFIRM_PAGE = ('<html><title>Google Drive - Virus scan warning</title><form id="download-form" '
                'action="{base}/download" method="get"><input type="hidden" name="id" value="{id}">'
                '<input type="hidden" name="export" value="download"><input type="hidden" name="confirm" value="t">'
                '<input type="hidden" name="uuid" value="u-1&amp;2"></form></html>')


class Server(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        url = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(url.query))
        if url.path == "/file":
            self._send(FILE, "application/octet-stream")
        elif url.path == "/html":
            self._send(b"<html>login</html>", "text/html")
        elif url.path == "/download" and q.get("confirm") == "t" and q.get("uuid") == "u-1&2":
            self._send(FILE, "application/octet-stream")
        elif url.path == "/download" and q.get("id") == "quota":
            self._send(b"<html>Too many users have viewed or downloaded this file</html>", "text/html")
        elif url.path == "/download":
            self._send(CONFIRM_PAGE.format(base=self.server.base, id=q["id"]).encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server(monkeypatch):
    srv = Server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(assets, "DRIVE", f"{srv.base}/download")
    yield srv
    srv.shutdown()


def asset(**kw) -> assets.Asset:
    base = {"key": "x", "dest": "d/x.bin", "nbytes": len(FILE), "sha256": hashlib.sha256(FILE).hexdigest()}
    return assets.Asset(**{**base, **kw})


FAST = {"tries": 1, "timeout": 5.0, "backoff": 0.0}


def test_http_download_checks_and_keeps(server, tmp_path):
    rec = assets.download(asset(url=f"{server.base}/file"), tmp_path, **FAST)
    assert rec["bytes"] == len(FILE) and not rec["kept"] and (tmp_path / "d/x.bin").read_bytes() == FILE
    assert assets.download(asset(url=f"{server.base}/file"), tmp_path, **FAST)["kept"]


@pytest.mark.parametrize("kw,msg", [({"nbytes": 5}, "bytes, expected"), ({"sha256": "0" * 64}, "SHA-256"),
                                    ({"url": "/html"}, "HTML page")])
def test_http_download_rejects(server, tmp_path, kw, msg):
    kw = {**kw, "url": server.base + kw.get("url", "/file")}
    with pytest.raises(assets.DownloadError, match=msg):
        assets.download(asset(**kw), tmp_path, **FAST)
    assert not list(tmp_path.rglob("*.part")) and not (tmp_path / "d/x.bin").exists()


def test_drive_confirm_flow(server, tmp_path):
    rec = assets.download(asset(drive_id="abc", sha256=None), tmp_path, **FAST)
    assert rec["sha256"] == hashlib.sha256(FILE).hexdigest() and rec["source"] == "drive:abc"
    assert not list(tmp_path.rglob("*.page"))


def test_drive_quota_page_is_an_error(server, tmp_path):
    with pytest.raises(assets.DownloadError, match="no download form"):
        assets.download(asset(drive_id="quota", sha256=None), tmp_path, **FAST)


def test_asset_table_matches_knowledge():
    k = (REPO_ROOT / "docs" / "KNOWLEDGE.md").read_text()
    for a in assets.ASSETS:
        assert f"{a.nbytes:,}" in k, a.key  # sizes as K§3.1 prints them
        if a.sha256:
            assert a.sha256 in k, a.key
        if a.drive_id:
            assert a.drive_id in k, a.key
    assert sum(a.nbytes for a in assets.ASSETS) < 19 * 2**30  # fits one notebook's output
    assert len({a.dest for a in assets.ASSETS}) == len(assets.ASSETS)
    assert not any(w in a.dest for a in assets.ASSETS for w in ("train", "test", "good", "bad"))
    for a in assets.BASE_ASSETS:
        assert f"{a.nbytes:,}" in k and a.url in k, a.key  # K§3.1 base-backbone table
    for repo, rev, _, sha, nbytes in assets.HF_BASES.values():
        assert repo in k and rev in k and sha in k and f"{nbytes:,}" in k, repo


# ---- checkpoint checks ----

def tiny_parts():
    sys.path.insert(0, str(HELPERS))
    from tiny_backbone import TinyBackbone

    spec = importlib.util.spec_from_file_location("vfm_decoder", TREES["AnomalyVFM"].checkout / "decoder.py")
    dec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dec)
    torch.manual_seed(0)
    model = TinyBackbone(32)
    model.add_peft()
    return {"model": model.state_dict(), "decoder": dec.SimpleDecoder(128, 1, 1).state_dict(),
            "predictor": dec.SimplePredictor(384).state_dict()}


def save_both(parts, d: Path, tweak=None):
    torch.save({f"{k}_state_dict": v for k, v in parts.items()}, d / "c.pkl")
    flat = {f"{k}.{n}": t.clone().contiguous() for k, sd in parts.items() for n, t in sd.items()}
    if tweak:
        tweak(flat)
    save_file(flat, d / "c.safetensors")
    return d / "c.pkl", d / "c.safetensors"


def test_compare_identical_and_different(tmp_path):
    parts = tiny_parts()
    pkl, st = save_both(parts, tmp_path)
    r = weights_check.compare(pkl, st)
    assert r["identical"] and r["n_equal"] == r["n_common"] == r["n_pkl"] == r["n_safetensors"]
    assert r["pkl_top_keys"] == ["decoder_state_dict", "model_state_dict", "predictor_state_dict"]

    def tweak(flat):
        flat["decoder.final.bias"] += 0.5
        flat["model.extra"] = torch.zeros(1)
    _, st2 = save_both(parts, tmp_path, tweak)
    r = weights_check.compare(pkl, st2)
    assert not r["identical"] and r["value_diff_examples"] == ["decoder.final.bias"]
    assert r["only_safetensors"] == ["model.extra"] and r["max_abs_diff"] == pytest.approx(0.5)


def test_compare_cli_creates_the_output_folder(tmp_path):
    """Regression (D1 v1 on Kaggle): the CLI must create the folder of its JSON output."""
    pkl, st = save_both(tiny_parts(), tmp_path)
    out = tmp_path / "not" / "yet" / "there.json"
    subprocess.run([sys.executable, "-m", "anomalyvfm_repro.weights_check", "compare", str(pkl), str(st), str(out)],
                   check=True, capture_output=True, text=True)
    assert json.loads(out.read_text())["identical"]


def test_load_with_test_py_accepts_matching_and_reports_mismatch(tmp_path, anomalyvfm_dir):
    tree = tmp_path / "AnomalyVFM"
    prepare(anomalyvfm_dir, tree, TREES["AnomalyVFM"].manifest, patch_files(TREES["AnomalyVFM"].patch_dir))
    parts = tiny_parts()
    pkl, st = save_both(parts, tmp_path)
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    _, st_bad = save_both(parts, renamed, lambda f: f.update({"model.embedx.weight": f.pop("model.embed.weight")}))

    def check(ckpt):
        out = tmp_path / "r.json"
        subprocess.run([sys.executable, "-W", "ignore", str(HELPERS / "run_load_tiny.py"), str(tree), str(ckpt),
                        str(out), "--image-size", "32"], cwd=tree, check=True, capture_output=True, text=True)
        return json.loads(out.read_text())

    assert check(pkl) == {"checkpoint": "c.pkl", "loaded": True}
    assert check(st) == {"checkpoint": "c.safetensors", "loaded": True}
    bad = check(st_bad)
    assert not bad["loaded"] and "embed.weight" in bad["error"]  # strict load names the missing key


def test_compare_pkls(tmp_path):
    parts = tiny_parts()
    a, _ = save_both(parts, tmp_path)
    other = tmp_path / "o"
    other.mkdir()
    parts["decoder"]["final.bias"] = parts["decoder"]["final.bias"] + 0.25
    b, _ = save_both(parts, other)
    assert weights_check.compare_pkls(a, a)["identical"]
    r = weights_check.compare_pkls(a, b)
    assert not r["identical"] and r["different_examples"] == ["decoder_state_dict.final.bias"]
    assert r["max_abs_diff"] == pytest.approx(0.25)


def reconcile_tiny(tmp_path, tree, model_sd, name):
    torch.save({"model_state_dict": model_sd, "decoder_state_dict": {}, "predictor_state_dict": {}},
               tmp_path / f"{name}.pkl")
    out = tmp_path / f"{name}.json"
    subprocess.run([sys.executable, "-W", "ignore", str(HELPERS / "run_reconcile_tiny.py"), str(tree),
                    str(tmp_path / f"{name}.pkl"), str(tmp_path / f"{name}_rec.pkl"), str(out)],
                   check=True, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_reconcile_drops_only_frozen_duplicates(tmp_path, anomalyvfm_dir):
    """The DINOv2 case (A1): a duplicate equal to the frozen pretrained tensor is dropped; anything else stops it."""
    tree = tmp_path / "AnomalyVFM"
    prepare(anomalyvfm_dir, tree, TREES["AnomalyVFM"].manifest, patch_files(TREES["AnomalyVFM"].patch_dir))
    sys.path.insert(0, str(HELPERS))
    from run_reconcile_tiny import WrapBackbone

    torch.manual_seed(0)  # the helper seeds the same way: identical pretrained values
    net = WrapBackbone(32)
    pretrained = {k: v.clone() for k, v in net.state_dict().items()}
    net.add_peft()
    current = net.state_dict()
    old_style = {**current, "proj.weight": pretrained["proj.weight"], "proj.bias": pretrained["proj.bias"]}
    good = reconcile_tiny(tmp_path, tree, old_style, "old")
    assert good["dropped"] == 2 and good["all_dropped_equal_pretrained"] and good["kept"] == len(current)
    rec = torch.load(tmp_path / "old_rec.pkl", weights_only=True)["model_state_dict"]
    assert set(rec) == set(current) and all(torch.equal(rec[k], current[k]) for k in current)
    changed = {**old_style, "proj.bias": pretrained["proj.bias"] + 1}  # a trained (not frozen) value: refuse
    assert "differ from the pretrained" in reconcile_tiny(tmp_path, tree, changed, "changed")["error"]
    lacking = {k: v for k, v in current.items() if k != "proj.scale"}
    assert "lacks 1 model tensors" in reconcile_tiny(tmp_path, tree, lacking, "lacking")["error"]
