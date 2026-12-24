"""Resolve a public Instagram URL with Soclip and safely download its MP4."""

import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import uuid
from contextlib import closing, contextmanager
from urllib.parse import urljoin, urlsplit

import requests

from backend.storage.saves import instagram_identity


API_URL = "https://api.soclip.dev/v1/media"
API_HOST = "api.soclip.dev"
CDN_DOMAINS = ("cdninstagram.com", "fbcdn.net")
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_API_BYTES = 1024 * 1024
MAX_REDIRECTS = 3
CHUNK_SIZE = 64 * 1024
API_TIMEOUT = 60
DOWNLOAD_TIMEOUT = 90
REDIRECTS = {301, 302, 303, 307, 308}
API_ERRORS = {
    400: "post_unavailable", 401: "invalid_credentials", 402: "credits_exhausted",
    403: "access_denied", 429: "rate_limit",
}


class SoclipError(RuntimeError):
    """A fixed reason code safe to surface in diagnostics."""


@contextmanager
def _stage(run, name, credits):
    started = time.monotonic()
    details = {"http_status": None, "size_bytes": None}
    reason = "unexpected_error"
    try:
        yield details
    except SoclipError as error:
        reason = str(error)
        raise
    except (TimeoutError, requests.Timeout, subprocess.TimeoutExpired):
        reason = "timeout"
        raise SoclipError(reason) from None
    except requests.ConnectionError as error:
        # requests can wrap a streaming read timeout in ConnectionError.
        reason = "timeout" if "timed out" in str(error).lower() else "io_error"
        raise SoclipError(reason) from None
    except (OSError, requests.RequestException, http.client.HTTPException):
        reason = "io_error"
        raise SoclipError(reason) from None
    else:
        reason = None
    finally:
        row = {
            "provider": "soclip", "download_id": run, "stage": name,
            "event": "success" if reason is None else "failure", "reason": reason,
            "duration_seconds": round(time.monotonic() - started, 3), **details, **credits,
        }
        print("reels_download " + json.dumps(row), file=sys.stderr, flush=True)


def _check_deadline(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SoclipError("timeout")
    return remaining


def _positive_int(value):
    return value if type(value) is int and value > 0 else 0


def _quality(media):
    width, height = (_positive_int(media.get(field)) for field in ("width", "height"))
    if width and height:
        return min(width, height), width * height
    for field in ("quality", "label"):
        value = media.get(field)
        if not isinstance(value, str):
            continue
        text = value.strip().lower()
        named = {"sd": 480, "hd": 720, "fhd": 1080, "full hd": 1080, "2k": 1440, "4k": 2160}
        pixels = re.search(r"\b([1-9]\d{2,3})p\b", text) or re.fullmatch(r"([1-9]\d{2,3})", text)
        resolution = int(pixels[1]) if pixels else named.get(text)
        if resolution:
            return min(resolution, width or height or resolution), 0
    return width or height, 0


def _select_video(data):
    medias = data.get("medias")
    if not isinstance(medias, list):
        raise SoclipError("invalid_response")
    videos = [
        item for item in medias
        if isinstance(item, dict) and item.get("type") in (None, "video")
        and isinstance(item.get("ext"), str) and item["ext"].lower() == "mp4"
        and isinstance(item.get("url"), str) and item["url"]
    ]
    if not videos:
        raise SoclipError("no_mp4_video")
    return max(videos, key=_quality)["url"]


def _resolve(url, api_key, details, credits):
    if not api_key:
        raise SoclipError("missing_api_key")
    deadline = time.monotonic() + API_TIMEOUT
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            API_URL, headers={"Authorization": f"Bearer {api_key}"},
            json={"url": url}, timeout=(5, API_TIMEOUT), allow_redirects=False, stream=True,
        ) as response:
            status = details["http_status"] = response.status_code
            body = bytearray()
            for block in response.iter_content(chunk_size=CHUNK_SIZE):
                _check_deadline(deadline)
                if len(body) + len(block) > MAX_API_BYTES:
                    if status == 200:
                        raise SoclipError("api_response_too_large")
                    break
                body.extend(block)
            try:
                payload = json.loads(body)
            except (ValueError, RecursionError):
                payload = None
            if isinstance(payload, dict):
                for field in credits:
                    value = payload.get(field)
                    if type(value) is int and value >= 0:
                        credits[field] = value
            if status != 200:
                fallback = "provider_unavailable" if 500 <= status <= 599 else "api_http_error"
                raise SoclipError(API_ERRORS.get(status, fallback))
            if not isinstance(payload, dict) or payload.get("success") is not True:
                raise SoclipError("invalid_response")
            data = payload.get("data")
            if not isinstance(data, dict):
                raise SoclipError("invalid_response")
            return _select_video(data), data


def _parse_media_url(url):
    if len(url) > 16_384 or any(ord(char) < 33 or ord(char) > 126 or char == "\\" for char in url):
        raise SoclipError("unsafe_media_url")
    try:
        target = urlsplit(url)
        host = target.hostname
        if (
            target.scheme != "https" or not host or target.netloc.lower() not in {host, f"{host}:443"}
            or target.fragment or "#" in url
        ):
            raise SoclipError("unsafe_media_url")
    except ValueError:
        raise SoclipError("unsafe_media_url") from None
    if host == API_HOST:
        if target.path != "/v1/dl":
            raise SoclipError("unsafe_media_url")
    elif not any(host == domain or host.endswith(f".{domain}") for domain in CDN_DOMAINS):
        raise SoclipError("unsafe_media_url")
    if not re.fullmatch(r"[a-z0-9]+(?:[a-z0-9.-]*[a-z0-9])?", host):
        raise SoclipError("unsafe_media_url")
    request_path = target.path or "/"
    if target.query:
        request_path += f"?{target.query}"
    return host, request_path


def _public_address(host):
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise SoclipError("media_dns_error") from None
    ips = [ipaddress.ip_address(row[4][0]) for row in addresses]
    if not ips or any(
        not ip.is_global or ip.is_multicast or ip.is_reserved
        or isinstance(ip, ipaddress.IPv6Address) and (
            ip not in ipaddress.ip_network("2000::/3") or ip.sixtofour or ip.teredo
        )
        for ip in ips
    ):
        raise SoclipError("unsafe_media_address")
    return str(next((ip for ip in ips if ip.version == 4), ips[0]))


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Use the verified address without resolving the hostname again."""

    def __init__(self, host, address, timeout):
        self.address = address
        self.tls = ssl.create_default_context()
        super().__init__(host, timeout=timeout, context=self.tls)

    def connect(self):
        raw = socket.create_connection((self.address, 443), self.timeout)
        try:
            self.sock = self.tls.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def _write_video(response, path, details, deadline):
    content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    content_encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
    if content_type not in {"", "video/mp4", "application/mp4", "application/octet-stream", "binary/octet-stream"}:
        raise SoclipError("unexpected_media_type")
    if content_encoding != "identity":
        raise SoclipError("unexpected_media_encoding")
    length = response.headers.get("Content-Length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise SoclipError("invalid_content_length")
        length = int(length)
        details["content_length"] = length
        if length > MAX_VIDEO_BYTES:
            raise SoclipError("video_too_large")
    details["size_bytes"] = 0
    with path.open("xb") as file:
        while True:
            _check_deadline(deadline)
            chunk = response.read1(CHUNK_SIZE)
            if not chunk:
                break
            details["size_bytes"] += len(chunk)
            if details["size_bytes"] > MAX_VIDEO_BYTES:
                raise SoclipError("video_too_large")
            file.write(chunk)
    if not details["size_bytes"] or length is not None and details["size_bytes"] != length:
        raise SoclipError("incomplete_video")


def _download(url, path, details):
    deadline = time.monotonic() + DOWNLOAD_TIMEOUT
    for redirect_number in range(MAX_REDIRECTS + 1):
        host, request_path = _parse_media_url(url)
        address = _public_address(host)
        timeout = min(15, _check_deadline(deadline))
        with closing(_PinnedHTTPSConnection(host, address, timeout)) as connection:
            connection.request("GET", request_path, headers={"Accept-Encoding": "identity"})
            with connection.getresponse() as response:
                details["http_status"] = response.status
                _check_deadline(deadline)
                if response.status not in REDIRECTS:
                    if response.status != 200:
                        raise SoclipError("media_http_error")
                    _write_video(response, path, details, deadline)
                    return
                if redirect_number == MAX_REDIRECTS:
                    raise SoclipError("too_many_redirects")
                location = response.headers.get("Location")
                if not location or any(ord(char) < 33 or ord(char) > 126 for char in location):
                    raise SoclipError("unsafe_media_redirect")
                try:
                    url = urljoin(url, location)
                except ValueError:
                    raise SoclipError("unsafe_media_redirect") from None


def _validate_video(path):
    with path.open("rb") as file:
        header = file.read(12)
        box_size = int.from_bytes(header[:4], "big")
        if len(header) < 12 or header[4:8] != b"ftyp" or not 16 <= box_size <= 1024:
            raise SoclipError("invalid_mp4")
        remaining = file.read(box_size - 12)
        brands = [header[8:12], *(remaining[i:i + 4] for i in range(4, len(remaining), 4))]
        if len(remaining) != box_size - 12 or not any(
            re.fullmatch(rb"iso[m2-9]|mp4[12]|avc1|M4V |dash|MSNV", brand) for brand in brands
        ):
            raise SoclipError("invalid_mp4")
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0",
            "-select_streams", "v", "-count_packets", "-show_entries",
            "stream=codec_type,width,height,nb_read_packets:format=duration", "-of", "json", "-i", str(path),
        ],
        capture_output=True, timeout=30, check=False,
    )
    try:
        if probe.returncode or probe.stderr:
            raise ValueError
        info = json.loads(probe.stdout)
        duration = float(info["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0 or not any(
            stream.get("codec_type") == "video" and _positive_int(stream.get("width"))
            and _positive_int(stream.get("height")) and str(stream.get("nb_read_packets", "")).isdigit()
            and int(stream["nb_read_packets"]) > 0
            for stream in info["streams"]
        ):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise SoclipError("invalid_mp4") from None


def download_soclip_reel(url, temp_dir):
    run = uuid.uuid4().hex
    credits = {"credits_used": None, "credits_remaining": None}
    with _stage(run, "resolve", credits) as details:
        try:
            _, canonical = instagram_identity(url)
        except ValueError:
            raise SoclipError("invalid_instagram_url") from None
        media_url, data = _resolve(canonical, os.environ.get("SOCLIP_API_KEY", "").strip(), details, credits)

    partial = temp_dir / "reel.mp4.part"
    path = temp_dir / "reel.mp4"
    try:
        with _stage(run, "download_mp4", credits) as details:
            _download(media_url, partial, details)
            _validate_video(partial)
            partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)

    title = data.get("title") if isinstance(data.get("title"), str) else None
    description = data.get("description") if isinstance(data.get("description"), str) else title
    return path, {
        "id": urlsplit(canonical).path.split("/")[2], "url": canonical,
        "title": title, "description": description,
        "uploader": data.get("author") if isinstance(data.get("author"), str) else None,
    }
