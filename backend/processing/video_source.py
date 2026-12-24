"""Source video download and duration probing shared by the analysis pipelines."""

import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import uuid
from urllib.error import HTTPError as UrllibHTTPError

import yt_dlp
from yt_dlp.networking.exceptions import HTTPError
from yt_dlp.version import __version__ as YT_DLP_VERSION

from backend.processing.soclip import download_soclip_reel


# Extractor errors can embed response bodies, signed URLs and credentials.
# Only fixed diagnostic phrases, type names and numeric HTTP statuses go to logs.
REASONS = (
    (r"redirected to the login page|webpage is locked behind the login page",
     "Instagram redirected the webpage to login", "auth_required"),
    (r"rate[ -]limit for accessing posts anonymously",
     "Instagram extractor reported an anonymous-access rate limit", "rate_limit"),
    (r"empty media response", "Instagram sent an empty media response", None),
    (r"only available for registered users who follow this account",
     "Instagram requires a signed-in follower", "auth_required"),
    (r"login required|log in to access|authentication required|restricted video|this video is private",
     "Instagram requires authorization for the content", "auth_required"),
    (r"account cookies are no longer valid",
     "Instagram rejected the authentication session", "auth_required"),
    (r"no csrf token set by instagram api", "Instagram API did not set a CSRF token", None),
    (r"instagram api is not granting access", "Instagram API did not grant access", "possible_block"),
    (r"no (?:impersonation target|impersonate target)|none of these impersonate targets are available|"
     r"impersonation.{0,80}(?:not available|not installed)",
     "yt-dlp has no available impersonation target", None),
    (r"requested format is not available|no video formats found|no formats found",
     "yt-dlp found no matching video format", None),
    (r"there is no video in this post", "Instagram reported no video in the post", None),
    (r"unable to extract lsd token", "Instagram extractor could not find the LSD token", None),
    (r"failed to parse json|unable to (?:parse|extract) (?:json|eqmc json)",
     "Instagram extractor could not read JSON metadata", None),
    (r"video info extraction failed", "Instagram video-info API request failed", None),
    (r"unable to download webpage", "Instagram webpage request failed", None),
    (r"unable to download (?:video|media) data", "Media transfer failed", None),
    (r"too many requests|rate[- ]limit(?:ed| exceeded)", "Request rate was limited", "rate_limit"),
    (r"name or service not known|temporary failure in name resolution|"
     r"nodename nor servname provided|getaddrinfo failed|could not resolve",
     "DNS resolution failed", "dns_failure"),
    (r"timed out|read timeout|connect timeout|timeout expired", "Network operation timed out", "timeout"),
    (r"access denied|request (?:was )?blocked|unavailable in your (?:country|region)|geo.restricted",
     "Access denied or restricted", "possible_block"),
)
HTTP_STATUS = re.compile(r"\bHTTP(?:\s+(?:Error|status(?:\s+code)?)|/\d(?:\.\d)?)\s*[:=]?\s*([1-5]\d\d)\b", re.I)
EXTRACTOR_STAGES = {
    "Setting up session": "session_setup",
    "Checking post accessibility": "accessibility_check",
    "Downloading video info": "video_info",
    "Downloading JSON metadata": "json_metadata",
    "Downloading webpage": "webpage",
}


def _error_chain(error):
    pending = [error]
    seen = set()
    while pending and len(seen) < 12:
        detail = pending.pop()
        if not isinstance(detail, BaseException) or id(detail) in seen:
            continue
        seen.add(id(detail))
        yield detail
        info = getattr(detail, "exc_info", None)
        if isinstance(info, tuple) and len(info) > 1:
            pending.append(info[1])
        pending.extend((detail.__context__, detail.__cause__, getattr(detail, "cause", None)))


class QuietDownloader:
    """Translate yt-dlp callbacks into bounded diagnostics without forwarding raw text."""

    def reset(self):
        self.stage = "initialization"
        self.warnings = {}
        self.errors = {}
        self.http_by_stage = {}

    def debug(self, message):
        match = re.match(r"^\[Instagram\] (?:[^\s:]{1,128}: )?([^\r\n]+)$", message, re.I)
        if match and match[1] in EXTRACTOR_STAGES:
            self.stage = EXTRACTOR_STAGES[match[1]]
        elif message.startswith("[info] ") and "format(s)" in message:
            self.stage = "media_download"
        elif message.startswith(("[download] Destination:", "[download] Got error:")):
            self.stage = "media_download"

    def progress(self, _event):
        self.stage = "media_download"

    def postprocess(self, _event):
        self.stage = "postprocessing"

    def observe_http(self, status):
        if type(status) is int and 100 <= status <= 599:
            self.http_by_stage[self.stage] = status

    @staticmethod
    def _observe(message, notes):
        for pattern, reason, signal in REASONS:
            if re.search(pattern, message, re.I):
                notes[reason] = signal
        for code in HTTP_STATUS.findall(message):
            notes[f"HTTP {code}"] = _http_signal(int(code))

    def warning(self, message):
        self._observe(message, self.warnings)

    def error(self, message):
        if "requested format is not available" in message.lower():
            self.stage = "format_selection"
        self._observe(message, self.errors)

    def failure(self, error):
        chain = list(_error_chain(error))
        statuses = []
        reasons = {}
        for detail in reversed(chain):
            if isinstance(detail, (HTTPError, UrllibHTTPError)):
                statuses.append(detail.status if isinstance(detail, HTTPError) else detail.code)
            if isinstance(detail, socket.gaierror):
                reasons["DNS resolution failed"] = "dns_failure"
            if isinstance(detail, TimeoutError):
                reasons["Network operation timed out"] = "timeout"
            if isinstance(detail, yt_dlp.utils.ExtractorError):
                self._observe(detail.orig_msg, reasons)
            else:
                self._observe(str(detail), reasons)
        reasons.update(self.errors)
        if self.stage == "media_file_check" and isinstance(error, FileNotFoundError):
            reasons["No downloaded video file was produced"] = None
        status = next((code for code in statuses if type(code) is int and 100 <= code <= 599), None)
        if status is None:
            status = next((int(reason[5:]) for reason in reasons if re.fullmatch(r"HTTP [1-5]\d\d", reason)), None)
        signals = set(reasons.values()) | set(self.warnings.values())
        signals.update(_http_signal(code) for code in (status, *self.http_by_stage.values()))
        return {
            "exception_type": type(error).__name__,
            "cause_types": list(dict.fromkeys(type(detail).__name__ for detail in chain[1:])),
            "http_status": status,
            "http_by_stage": self.http_by_stage,
            "reasons": list(reasons) or ["yt-dlp reported an unrecognized error"],
            "warnings": list(self.warnings),
            "signals": sorted(signal for signal in signals if signal),
        }


class _ObservedYoutubeDL(yt_dlp.YoutubeDL):
    def urlopen(self, request):
        diagnostics = self.params["logger"]
        try:
            response = super().urlopen(request)
        except HTTPError as error:
            diagnostics.observe_http(error.status)
            raise
        diagnostics.observe_http(response.status)
        return response


def _http_signal(status):
    return {
        401: "auth_required", 403: "possible_block", 408: "timeout",
        429: "rate_limit", 451: "possible_block", 504: "timeout",
    }.get(status)


def _log(event, run, attempt, stage, started, **details):
    row = {
        "event": event, "download_id": run, "yt_dlp_version": YT_DLP_VERSION,
        "extractor": "instagram", "attempt": attempt, "stage": stage,
        "duration_seconds": round(time.monotonic() - started, 3), **details,
    }
    print("reels_download " + json.dumps(row), file=sys.stderr, flush=True)


def download_reel(url, temp_dir, *, logger=None):
    provider = os.environ.get("ALIVE_REELS_DOWNLOADER", "ytdlp").strip().lower()
    if provider == "soclip":
        return download_soclip_reel(url, temp_dir)
    if provider != "ytdlp":
        raise ValueError("ALIVE_REELS_DOWNLOADER должен быть ytdlp или soclip")
    logger = logger if logger is not None else QuietDownloader()
    options = {
        "format": "b[ext=mp4]/b",
        "outtmpl": str(temp_dir / "reel.%(ext)s"),
        "noplaylist": True,
        "socket_timeout": 45,
        "sleep_interval_requests": 1,
        "logger": logger,
        "progress_hooks": [logger.progress],
        "postprocessor_hooks": [logger.postprocess],
    }

    run = uuid.uuid4().hex
    for attempt in (1, 2):
        started = time.monotonic()
        logger.reset()
        _log("start", run, attempt, logger.stage, started)
        try:
            with _ObservedYoutubeDL(options) as ydl:
                logger.stage = "extraction"
                info = ydl.extract_info(url, download=True)
            logger.stage = "media_file_check"
            video_files = [
                path for path in temp_dir.glob("reel.*")
                if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
            ]
            if not video_files:
                raise FileNotFoundError("Скачанное видео не найдено")
            metadata = {
                "id": info.get("id"),
                "url": info.get("webpage_url") or url,
                "title": info.get("title"),
                "description": info.get("description"),
                "uploader": info.get("uploader"),
            }
        except Exception as error:
            retry = attempt == 1 and isinstance(error, yt_dlp.utils.DownloadError) and (
                "timed out" in str(error).lower() or "empty media response" in str(error).lower()
            )
            _log("failure", run, attempt, logger.stage, started, retry=retry, **logger.failure(error))
            if not retry:
                raise
            time.sleep(20)
        else:
            _log("success", run, attempt, logger.stage, started)
            return video_files[0], metadata


def get_duration(video_path, *, quiet=False):
    result = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
        timeout=30,
        stderr=subprocess.DEVNULL if quiet else None,
    )

    duration = float(result.strip())

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Некорректная длительность видео")

    return duration
