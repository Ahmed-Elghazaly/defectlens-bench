"""The weight files this reproduction uses, with pinned sources, sizes and hashes, and the downloads that check them.

Why one table: every number below was read from the source on 2026-11-29 (K§3.1); a download is accepted only if
its size (and SHA-256, where the source publishes one) matches, so a changed or truncated file stops the run.
Google Drive files publish no hash: their SHA-256 is computed on download and recorded (ledgers/DATA.csv).
Drive serves large files through a virus-scan page whose form carries a one-time confirm token; we read the form
and follow it (as gdown does). Runs on Kaggle's own Python (stdlib only) as well as in the venv.
"""

import hashlib
import html
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF = "https://huggingface.co"
DRIVE = "https://drive.usercontent.google.com/download"


@dataclass(frozen=True)
class Asset:
    key: str
    dest: str  # path relative to the weights root
    nbytes: int
    sha256: str | None  # None: the source publishes none (Drive); computed and recorded instead
    url: str = ""  # http(s) source; empty for Drive files
    drive_id: str = ""


def _hf(repo: str, rev: str, file: str) -> str:
    return f"{HF}/{repo}/resolve/{rev}/{file}"


ASSETS = [
    Asset("hf_radio", "hf/anomalyvfm_radio/model.safetensors", 1_421_491_228,
          "50a219ba436ed656ad3c0405f9e81df8ad00b2e715c98be66d7e2edb62a83a37",
          _hf("MaticFuc/anomalyvfm_radio", "17654e763c8fae5ae1c44e2ec421a427783d6196", "model.safetensors")),
    Asset("hf_dinov2", "hf/anomalyvfm_dinov2/model.safetensors", 1_359_454_756,
          "8055083c1883a2753b858bf8656138ddc7016b5e3430ebfdb8b977a550fae53f",
          _hf("MaticFuc/anomalyvfm_dinov2", "c7698cefc6415ca43c93c3e924e02f6863c57e73", "model.safetensors")),
    Asset("hf_clip", "hf/anomalyvfm_clip/model.safetensors", 1_356_004_404,
          "fb275a935a95a8a9a4f7f570499ce3293227b8c26816cc883b47e66b9a8a3e75",
          _hf("MaticFuc/anomalyvfm_clip", "557839ccb972b5d4fc7982ef6d9e129b1d1e6913", "model.safetensors")),
    Asset("hf_siglip2", "hf/anomalyvfm_siglip2/model.safetensors", 1_891_817_428,
          "c2bec4960057acde36ab40616c037c314654a052e0d4ee4ea1334a8a3317cce3",
          _hf("MaticFuc/anomalyvfm_siglip2", "60e2eb33c5cc3b635a9c7f4778b068809a32451a", "model.safetensors")),
    # RADIO's hubconf reads it from $TORCH_HOME/hub/checkpoints/<basename of its URL> (K§3.1)
    Asset("radio_base", "torch_home/hub/checkpoints/radio-v2.5-l_half.pth.tar", 1_104_806_006,
          "50324e8cb086885126a896ad9ecbac46355cf0e4c1d8363763b01693a4618ff1",
          _hf("nvidia/RADIO", "10f0448935988a74dd59b4969ac520dbcd7db293", "radio-v2.5-l_half.pth.tar")),
    Asset("drive_radio", "drive/anomalyvfm_radio.pkl", 1_421_633_217, None, drive_id="1jkQH_SlrD4arflLk8jXPjG-ErbZ7kEfm"),
    Asset("drive_dinov2", "drive/anomalyvfm_dinov2.pkl", 1_359_562_843, None,
          drive_id="1KDd2iGY_IZ_CxNLKCLKxQ8LdpwtH_dFH"),
    Asset("drive_clip", "drive/anomalyvfm_clip.pkl", 1_356_156_781, None, drive_id="12tv3BktV6eKYqMV90pA9qNPA-Toe70mG"),
    Asset("drive_siglip2", "drive/anomalyvfm_siglip2.pkl", 1_891_992_621, None,
          drive_id="10LcEZ0wnJpk-sSFdxazQs9wHXegg0eep"),
]
BY_KEY = {a.key: a for a in ASSETS}

# Base backbones fetched inside the GPU session for the Step A evaluation of the other backbones (K§3.1,
# DECISIONS base-backbone pins). DINOv2's file has no published hash: computed and recorded. CLIP and SigLIP2 come
# through the HF cache at pinned revisions (hfcache.py checks their LFS SHA-256).
BASE_ASSETS = [
    Asset("dinov2_base", "torch_home/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth", 1_217_607_321, None,
          "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth"),
]
HF_BASES = {  # backbone -> (repo, revision, weight file, LFS SHA-256, bytes)
    "clip": ("openai/clip-vit-large-patch14-336", "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", "pytorch_model.bin",
             "c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801", 1_711_974_081),
    "siglip2": ("google/siglip2-so400m-patch16-naflex", "cc24074f717b612951c2dead130904ab9b65a81e",
                "model.safetensors", "11a61a2068800d5f4f35cb041c1fea25de86ce87725e4c97a9ed046d0b22c076",
                4_542_792_928),
}


class DownloadError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def drive_confirm_url(page: str) -> str:
    """The download URL in Drive's virus-scan page (form action + hidden inputs, incl. the confirm token)."""
    action = re.search(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"', page) or re.search(
        r'<form[^>]*action="([^"]+)"', page)
    fields = re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page)
    if not action or not any(k == "confirm" for k, _ in fields):
        raise DownloadError("Drive page has no download form (quota exceeded, access denied or page changed)")
    return html.unescape(action.group(1)) + "?" + urllib.parse.urlencode([(k, html.unescape(v)) for k, v in fields])


def _stream(url: str, dest: Path, timeout: float) -> tuple[int, str, str]:
    """Stream url to dest; return (bytes, sha256, content type)."""
    digest, n = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(dest, "wb") as f:
        ctype = resp.headers.get("Content-Type", "")
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            f.write(chunk)
            digest.update(chunk)
            n += len(chunk)
    return n, digest.hexdigest(), ctype


def download(asset: Asset, root: Path, tries: int = 3, timeout: float = 120.0, backoff: float = 5.0) -> dict:
    """Download one asset to root/asset.dest with checks; an existing file that passes the checks is kept."""
    dest = root / asset.dest
    if dest.is_file() and dest.stat().st_size == asset.nbytes:
        digest = sha256_file(dest)
        if asset.sha256 in (None, digest):
            return {"key": asset.key, "file": asset.dest, "bytes": asset.nbytes, "sha256": digest, "kept": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(tries):
        try:
            url = asset.url
            if asset.drive_id:
                page_path = dest.with_name(dest.name + ".page")
                _, _, ctype = _stream(f"{DRIVE}?id={asset.drive_id}&export=download", page_path, timeout)
                page = page_path.read_text(errors="replace")
                page_path.unlink()
                if "text/html" not in ctype:
                    raise DownloadError(f"Drive answered {ctype!r} instead of its confirm page")
                url = drive_confirm_url(page)
            t0 = time.time()
            n, digest, ctype = _stream(url, part, timeout)
            if "text/html" in ctype:
                raise DownloadError(f"{asset.key}: got an HTML page instead of the file")
            if n != asset.nbytes:
                raise DownloadError(f"{asset.key}: {n} bytes, expected {asset.nbytes}")
            if asset.sha256 is not None and digest != asset.sha256:
                raise DownloadError(f"{asset.key}: SHA-256 {digest} != published {asset.sha256}")
            part.rename(dest)
            return {"key": asset.key, "file": asset.dest, "bytes": n, "sha256": digest, "kept": False,
                    "seconds": round(time.time() - t0, 1), "source": asset.url or f"drive:{asset.drive_id}"}
        except (DownloadError, OSError) as e:  # OSError covers URLError, timeouts and resets
            last = e
            part.unlink(missing_ok=True)
            if attempt + 1 < tries:
                time.sleep(backoff * (attempt + 1))
    raise DownloadError(f"{asset.key}: failed after {tries} tries: {last}")
