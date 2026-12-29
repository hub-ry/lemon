from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import ipaddress
import socket
import urllib.parse
import io
import os
import tempfile
import threading
import urllib.request
import uuid
from pathlib import Path
from typing import Any

IMAGE_CACHE_SUBDIR = "depop-finder-image-cache"
MAX_IMAGE_PIXELS = 900_000
IMAGE_JPEG_QUALITY = 85
USER_AGENT = "Mozilla/5.0 personal-finder/1.0"

_IMAGE_MEMO_MAX = 256
_IMAGE_MEMO_LOCK = threading.Lock()
_IMAGE_MEMO: OrderedDict[tuple[str, str], tuple[str | None, str | None, str]] = OrderedDict()


def default_image_cache_dir(repo_root: Path | None = None) -> Path:
    override = (
        os.environ.get("PERSONAL_FINDER_IMAGE_CACHE_DIR")
        or os.environ.get("BENCHMARK_IMAGE_CACHE_DIR")
    )
    if override:
        return Path(override).expanduser()

    volumes = Path("/Volumes")
    if volumes.is_dir():
        try:
            candidates = sorted(
                p for p in volumes.iterdir()
                if p.is_dir() and p.name != "Macintosh HD"
            )
        except OSError:
            candidates = []
        named = [p for p in candidates if "sandisk" in p.name.lower()]
        named += [p for p in candidates if p.name.lower() == "extreme" and p not in named]
        for vol in named:
            target = vol / IMAGE_CACHE_SUBDIR
            probe = None
            try:
                target.mkdir(parents=True, exist_ok=True)
                probe = target / f".write_test.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
                probe.write_text("ok", encoding="utf-8")
                return target
            except OSError:
                continue
            finally:
                if probe is not None:
                    try:
                        probe.unlink(missing_ok=True)
                    except OSError:
                        pass

    root = repo_root or Path(__file__).resolve().parent.parent
    return root / ".cache" / "benchmark_images"


def cache_path_for_url(image_url: str, cache_dir: Path) -> Path:
    digest = hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{digest}.jpg"


_MAX_IMAGE_BYTES = 15 * 1024 * 1024


def _is_private_or_local_ip(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    return (not ip.is_global) or ip.is_multicast


def _validate_image_url(url: str, *, resolve_dns: bool = True) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Disallowed URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError(f"Disallowed host: {host!r}")
    if _is_private_or_local_ip(host):
        raise ValueError(f"Disallowed IP address: {host!r}")
    if not resolve_dns:
        return
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError:
        infos = []
    for _fam, _type, _proto, _canon, sockaddr in infos:
        if sockaddr and _is_private_or_local_ip(str(sockaddr[0])):
            raise ValueError(f"Host resolves to disallowed IP: {sockaddr[0]}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_image_url(resolved, resolve_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _is_valid_jpeg(raw: bytes) -> bool:
    if len(raw) < 4 or not raw.startswith(b"\xff\xd8\xff"):
        return False
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        return True
    except Exception:
        return False


def resize_to_jpeg(raw: bytes, max_pixels: int = MAX_IMAGE_PIXELS) -> tuple[bytes, tuple[int, int]]:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if w * h > max_pixels:
            scale = (max_pixels / float(w * h)) ** 0.5
            im = im.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.LANCZOS,
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=IMAGE_JPEG_QUALITY, optimize=True)
        return buf.getvalue(), im.size


def get_cached_image(
    image_url: str,
    *,
    cache_dir: Path | None = None,
    timeout: float = 15.0,
) -> tuple[str | None, str | None, str]:
    if not image_url:
        return None, None, "no_url"
    try:
        _validate_image_url(image_url, resolve_dns=False)
    except ValueError:
        return None, None, "failed: ValueError"

    resolved_dir = (cache_dir or default_image_cache_dir()).resolve()
    memo_key = (str(resolved_dir), image_url)
    with _IMAGE_MEMO_LOCK:
        cached = _IMAGE_MEMO.get(memo_key)
    if cached is not None:
        cached_path = cached[1]
        if cached_path and Path(cached_path).exists():
            with _IMAGE_MEMO_LOCK:
                if memo_key in _IMAGE_MEMO:
                    _IMAGE_MEMO.move_to_end(memo_key)
            return cached
        with _IMAGE_MEMO_LOCK:
            if _IMAGE_MEMO.get(memo_key) == cached:
                _IMAGE_MEMO.pop(memo_key, None)

    path = cache_path_for_url(image_url, resolved_dir)
    result: tuple[str | None, str | None, str]
    try:
        jpeg: bytes | None = None
        try:
            if path.exists() and path.stat().st_size > 0:
                candidate = path.read_bytes()
                if _is_valid_jpeg(candidate):
                    jpeg = candidate
                    status = "cached"
                else:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
        except FileNotFoundError:
            jpeg = None
        if jpeg is None:
            _validate_image_url(image_url, resolve_dns=True)
            req = urllib.request.Request(image_url, headers={"User-Agent": USER_AGENT})
            with _SAFE_OPENER.open(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype and not ctype.startswith("image/") and ctype != "application/octet-stream":
                    raise ValueError(f"Unexpected Content-Type: {ctype}")
                raw = resp.read(_MAX_IMAGE_BYTES + 1)
                if len(raw) > _MAX_IMAGE_BYTES:
                    raise ValueError("Image exceeds maximum allowed size")
            jpeg, _ = resize_to_jpeg(raw)
            resolved_dir.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=str(resolved_dir),
                    prefix=f"{path.stem}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    fh.write(jpeg)
                tmp_path.replace(path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            status = "downloaded"
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        result = (data_url, str(path), status)
    except Exception as exc:
        return None, None, f"failed: {type(exc).__name__}"

    memo_val = (result[0], result[1], "cached")
    with _IMAGE_MEMO_LOCK:
        _IMAGE_MEMO[memo_key] = memo_val
        _IMAGE_MEMO.move_to_end(memo_key)
        while len(_IMAGE_MEMO) > _IMAGE_MEMO_MAX:
            _IMAGE_MEMO.popitem(last=False)
    return result


def clear_image_memo() -> None:
    with _IMAGE_MEMO_LOCK:
        _IMAGE_MEMO.clear()


def warm_image_cache(
    items: list[dict[str, Any]],
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    resolved_dir = cache_dir or default_image_cache_dir()
    stats: dict[str, Any] = {
        "cache_dir": str(resolved_dir),
        "total": len(items),
        "cached": 0,
        "downloaded": 0,
        "failed": 0,
        "no_url": 0,
    }
    for item in items:
        _, _, status = get_cached_image(item.get("image_url") or "", cache_dir=resolved_dir)
        if status.startswith("failed"):
            stats["failed"] += 1
        elif status in stats:
            stats[status] += 1
    stats["loaded"] = stats["cached"] + stats["downloaded"]
    return stats
