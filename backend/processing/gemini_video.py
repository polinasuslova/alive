"""Shared stateless Gemini API client, video analysis, and telemetry."""

import base64
import json
import logging
import math
import re
import time
import uuid
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from backend.processing.analysis_contract import (
    ANALYSIS_SCHEMA_VERSION, GEMINI_PROMPT_VERSION, ReelAnalysis, gemini_prompt,
)


DEFAULT_MODEL = "gemini-3.5-flash-lite"
PIPELINE_VERSION = 1
API_VERSION = "v1beta"
TPM = 250_000
MODEL_LIMITS = {
    DEFAULT_MODEL: (15, 500),
    "gemini-3.8-flash": (5, 20),
    "gemini-4-hydrogen": (5, 20),
    "gemini-helium": (5, 20),
    "gemini-3.1-flash-lite": (15, 500),
}
STATIC_ONLY = "gemini-3.1-flash-lite"
INLINE_LIMIT = 14_000_000  # Allows for base64 expansion within a 20 MB request.
TOKEN_FIELDS = {
    "input": "total_input_tokens",
    "output": "total_output_tokens",
    "thinking": "total_thought_tokens",
    "tool_use": "total_tool_use_tokens",
    "cached": "total_cached_tokens",
    "total": "total_tokens",
}
PRICING = json.loads(Path(__file__).with_name("gemini_pricing.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class VideoSettings:
    model: str
    mode: str = "static"
    fps: float | None = None
    resolution: str | None = None

    def __post_init__(self):
        if self.model not in MODEL_LIMITS:
            raise ValueError("Неподдерживаемая модель")
        if self.mode not in {"static", "agentic", "auto"}:
            raise ValueError("Неподдерживаемый режим обработки")
        if self.model == STATIC_ONLY and self.mode != "static":
            raise ValueError("Gemini 3.1 Flash-Lite поддерживается только в режиме static")
        if self.fps is not None and (self.mode != "static" or self.fps not in {1, 2, 3}):
            raise ValueError("FPS 1, 2 или 3 можно задать только для static")
        if self.resolution not in {None, "low", "high"}:
            raise ValueError("Допустимое разрешение — low или high")
        if self.mode == "static":
            object.__setattr__(self, "fps", self.fps or 1.0)
            object.__setattr__(self, "resolution", self.resolution or "low")

    def video_part(self, media):
        part = {"type": "video", **media}
        part["processing"] = (
            {"type": "static", "fps": self.fps, "content_layers": ["frames", "audio"]}
            if self.mode == "static" else self.mode
        )
        if self.resolution is not None:
            part["resolution"] = self.resolution
        return part

    def input_reservation(self, duration, tpm):
        if self.mode != "static":
            return tpm
        # A local quota guard, not a substitute for provider token accounting.
        per_frame = 320 if self.resolution == "high" else 100
        return 8192 + math.ceil(duration * self.fps) * per_frame + math.ceil(duration) * 40


class ExperimentError(Exception):
    def __init__(self, reason, operation, status=None):
        self.reason = reason
        self.operation = operation
        self.status = status
        super().__init__(reason)

    def as_dict(self):
        return {"operation": self.operation, "reason": self.reason, "http_status": self.status}


def sanitized_error(error, operation):
    if isinstance(error, ExperimentError):
        return error
    code = getattr(error, "code", None)
    if type(code) is not int:
        response = getattr(error, "response", None)
        code = getattr(response, "status_code", None)
    if type(code) is not int:
        code = None
    reasons = {401: "invalid_credentials", 403: "access_denied", 404: "not_found",
               429: "quota_or_rate_limit", 503: "unavailable", 400: "invalid_request"}
    timeout = isinstance(error, TimeoutError) or "Timeout" in type(error).__name__
    return ExperimentError(reasons.get(code, "timeout" if timeout else "request_failed"), operation, code)


def rate_retry_delay(error):
    """Retry a 429 only when the server gives a bounded retry delay and no daily limit."""
    details = getattr(error, "details", None)
    if isinstance(details, dict):
        details = details.get("error", details)
        details = details.get("details", []) if isinstance(details, dict) else details
    if not isinstance(details, list):
        return None
    delay = None
    for item in details:
        if not isinstance(item, dict):
            continue
        if str(item.get("@type", "")).endswith("QuotaFailure"):
            for violation in item.get("violations") or []:
                if not isinstance(violation, dict):
                    continue
                quota = str(violation.get("quotaId", "")).lower()
                if "day" in quota or str(violation.get("quotaValue")) == "0":
                    return None
        if str(item.get("@type", "")).endswith("RetryInfo"):
            value = str(item.get("retryDelay", ""))
            if re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]+)?s", value):
                delay = float(value[:-1])
    return max(1.0, delay) if delay is not None and delay <= 60 else None


@dataclass
class CallStats:
    calls: Counter = field(default_factory=Counter)
    seconds: Counter = field(default_factory=Counter)
    retries: int = 0
    http_requests: int | None = None
    errors: list = field(default_factory=list)

    def as_dict(self):
        return {
            "sdk_calls": dict(self.calls),
            "api_calls": sum(self.calls.values()),
            "http_requests": self.http_requests,
            "seconds_by_operation": dict(self.seconds),
            "retries": self.retries,
            "errors": self.errors,
        }


@dataclass
class HttpCounter:
    requests: int = 0

    def observe(self, _request):
        self.requests += 1


def create_client(api_key, timeout, http_counter):
    from google import genai
    from google.genai import types

    for logger in ("google.genai", "httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(logger).setLevel(logging.CRITICAL)

    return genai.Client(
        api_key=api_key,
        vertexai=False,
        http_options=types.HttpOptions(
            api_version=API_VERSION, timeout=round(timeout * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
            client_args={"event_hooks": {"request": [http_counter.observe]}},
        ),
    )


class GeminiVideoAnalyzer:
    def __init__(
        self, client, *, max_requests=1, max_api_calls=60, retries=1, rpm=None, tpm=TPM,
        rpd=None, file_wait=100.0, http_counter=None, shared_quota=None, clock=time.monotonic, sleep=time.sleep,
    ):
        self.client = client
        self.max_requests = max_requests
        self.max_api_calls = max_api_calls
        self.retry_limit = retries
        self.rpm = rpm
        self.tpm = tpm
        self.rpd = rpd
        self.file_wait = file_wait
        self.http_counter = http_counter
        self.shared_quota = shared_quota
        self.clock = clock
        self.sleep = sleep
        self.api_calls = 0
        self.generation_calls = 0
        self.model_calls = Counter()
        self.windows = defaultdict(deque)
        self.cleanup_reserved = False

    def _reserve_generation(self, settings, duration):
        model = settings.model
        rpm, rpd = MODEL_LIMITS[model]
        if self.rpm is not None:
            rpm = min(rpm, self.rpm)
        if self.rpd is not None:
            rpd = min(rpd, self.rpd)
        if self.generation_calls >= self.max_requests:
            raise ExperimentError("request_budget_exhausted", "analysis")
        if self.model_calls[model] >= rpd:
            raise ExperimentError("local_daily_limit", "analysis")
        reservation = settings.input_reservation(duration, self.tpm)
        if reservation > self.tpm:
            raise ExperimentError("estimated_input_exceeds_tpm", "analysis")

        if self.shared_quota is not None:
            self.shared_quota.reserve(model, reservation, rpm=rpm, rpd=rpd, tpm=self.tpm)
            self.model_calls[model] += 1
            self.generation_calls += 1
            return None

        window = self.windows[model]
        while True:
            now = self.clock()
            while window and now - window[0][0] >= 60:
                window.popleft()
            if len(window) < rpm and sum(entry[1] for entry in window) + reservation <= self.tpm:
                break
            self.sleep(max(0.01, 60 - (now - window[0][0])))
        entry = [now, reservation]
        window.append(entry)
        self.model_calls[model] += 1
        self.generation_calls += 1
        return entry

    def call(self, operation, invoke, stats, *, settings=None, duration=None):
        for attempt in range(self.retry_limit + 1):
            reserved = int(self.cleanup_reserved and operation != "delete")
            if self.api_calls >= self.max_api_calls - reserved:
                raise ExperimentError("api_call_budget_exhausted", operation)
            entry = self._reserve_generation(settings, duration) if settings else None
            self.api_calls += 1
            if attempt:
                stats.retries += 1
            stats.calls[operation] += 1
            before = self.clock()
            http_before = self.http_counter.requests if self.http_counter else None
            try:
                result = invoke()
                if entry is not None:
                    usage = getattr(result, "usage", None)
                    counts = read_usage(usage)
                    if counts["input"] is not None and counts["tool_use"] is not None:
                        entry[1] = counts["input"] + counts["tool_use"]
                return result
            except Exception as error:
                safe = sanitized_error(error, operation)
                if entry is not None and safe.status in {429, 503}:
                    # No usage was returned; reserve a full window conservatively.
                    entry[1] = self.tpm
                delay = rate_retry_delay(error) if safe.status == 429 else None
                if safe.status == 429 and self.shared_quota is not None:
                    self.shared_quota.pause(settings.model if settings else DEFAULT_MODEL, max(60, delay or 0))
                    delay = None
                if safe.status == 503 or safe.reason == "timeout":
                    delay = 2 ** (attempt + 1)
                # Retrying upload after an ambiguous response could create another file.
                budget_available = self.api_calls < self.max_api_calls - reserved and (
                    settings is None or self.generation_calls < self.max_requests
                )
                if operation == "upload" or delay is None or attempt == self.retry_limit or not budget_available:
                    raise safe from None
                stats.errors.append(safe.as_dict())
            finally:
                stats.seconds[operation] += self.clock() - before
                if http_before is not None:
                    stats.http_requests = (stats.http_requests or 0) + self.http_counter.requests - http_before
            self.sleep(delay)

    @contextmanager
    def media(self, path, size, duration, mime_type, stats, *, use_files=False):
        if size <= INLINE_LIMIT and duration < 60 and not use_files:
            yield {"mime_type": mime_type, "data": base64.b64encode(path.read_bytes()).decode()}, "inline"
            return
        if size > 2_000_000_000:
            raise ExperimentError("file_too_large", "upload")
        if self.api_calls > self.max_api_calls - 3:
            raise ExperimentError("api_call_budget_exhausted", "upload")
        name = f"files/alive-{uuid.uuid4().hex}"
        self.cleanup_reserved = True
        try:
            file = self.call(
                "upload", lambda: self.client.files.upload(file=path, config={"name": name, "mime_type": mime_type}),
                stats,
            )
            if file.name and file.name != name:
                name = file.name
            deadline = self.clock() + self.file_wait
            while file.state == "PROCESSING":
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise ExperimentError("file_processing_timeout", "file_status")
                self.sleep(min(2, remaining))
                file = self.call("file_status", lambda: self.client.files.get(name=name), stats)
            if file.state != "ACTIVE" or not file.uri:
                raise ExperimentError("file_not_active", "upload")
            yield {"mime_type": mime_type, "uri": file.uri}, "files"
        finally:
            try:
                self.call("delete", lambda: self.client.files.delete(name=name), stats)
            except ExperimentError as error:
                if error.status != 404:
                    stats.errors.append({**error.as_dict(), "file_name": name})
            finally:
                self.cleanup_reserved = False

    def analyze(self, media, description, duration, settings, stats):
        response = self.call(
            "analysis",
            lambda: self.client.interactions.create(
                model=settings.model,
                input=[settings.video_part(media), {"type": "text", "text": gemini_prompt(description)}],
                response_format={
                    "type": "text", "mime_type": "application/json", "schema": ReelAnalysis.model_json_schema(),
                },
                store=False,
            ),
            stats, settings=settings, duration=duration,
        )
        analyzed_at = datetime.now(timezone.utc).isoformat()
        model = getattr(response, "model", None)
        model_version = getattr(response, "model_version", None)
        usage = read_usage(getattr(response, "usage", None))
        result = {
            "analysis": None,
            "analysis_metadata": {
                "schema_version": ANALYSIS_SCHEMA_VERSION,
                "pipeline_version": PIPELINE_VERSION,
                "prompt_version": GEMINI_PROMPT_VERSION,
                "provider": "gemini",
                "model": model_version or model,
                "reported_model": model,
                "analyzed_at": analyzed_at,
            },
            "usage": usage,
            "server_interaction_seconds": interaction_seconds(response),
            "tokens_per_video_second": usage["total"] / duration if usage["total"] is not None else None,
            "cost": estimate_cost(model or model_version, usage, analyzed_at[:10]),
        }
        try:
            if getattr(response, "status", None) not in {None, "completed"}:
                result["validation"] = "not_run"
                stats.errors.append(ExperimentError("interaction_incomplete", "analysis").as_dict())
            else:
                validated = ReelAnalysis.model_validate_json(response.output_text or "", strict=True)
                result["analysis"] = validated.model_dump()
                result["validation"] = "valid"
        except ValidationError:
            result["validation"] = "invalid_json_or_schema"
            stats.errors.append(ExperimentError("invalid_json_or_schema", "validation").as_dict())
        return result


def interaction_seconds(response):
    timestamps = []
    for field in ("created", "updated"):
        value = getattr(response, field, None)
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                return None
        if not isinstance(value, datetime) or value.utcoffset() is None:
            return None
        timestamps.append(value)
    elapsed = (timestamps[1] - timestamps[0]).total_seconds()
    return elapsed if elapsed >= 0 else None


def read_usage(usage):
    def number(value):
        return value if type(value) is int and value >= 0 else None

    counts = {key: number(getattr(usage, api_key, None)) for key, api_key in TOKEN_FIELDS.items()}
    for key, name in (("input", "input"), ("cached", "cached"), ("tool_use", "tool_use")):
        values = getattr(usage, f"{name}_tokens_by_modality", None)
        breakdown = Counter()
        if values:
            for item in values:
                count = number(getattr(item, "tokens", None))
                modality = getattr(item, "modality", None)
                if count is not None and isinstance(modality, str):
                    breakdown[modality.lower()] += count
        counts[f"{key}_by_modality"] = dict(breakdown)
    return counts


def estimate_cost(model, usage, on_date):
    model = model.removeprefix("models/") if isinstance(model, str) else None
    rate = next((
        row for row in PRICING["models"].get(model, [])
        if row.get("from", "") <= on_date <= row.get("through", "9999")
    ), None)
    result = {"usd": None, "tariff_verified_at": PRICING["verified_at"], "tariff_source": PRICING["source"]}
    if rate is None:
        return {**result, "reason": "unverified_model_rate"}
    if any(usage[key] is None for key in ("input", "cached", "output", "thinking", "tool_use")):
        return {**result, "reason": "missing_token_counts"}
    input_count, cached = usage["input"], usage["cached"]
    output = usage["output"] + usage["thinking"]
    tool = usage["tool_use"]
    if cached > input_count or usage["total"] not in {None, input_count + output + tool}:
        return {**result, "reason": "inconsistent_token_counts"}
    price = (input_count - cached + tool) * rate["input"] + cached * rate["cached_input"]
    if "audio_input" in rate:
        counts = {}
        for key, expected in (("input", input_count), ("cached", cached), ("tool_use", tool)):
            modalities = usage[f"{key}_by_modality"]
            if set(modalities) - {"text", "audio", "video", "image", "document"}:
                return {**result, "reason": f"unknown_{key}_modality"}
            if sum(modalities.values()) != expected:
                return {**result, "reason": f"missing_{key}_modality_breakdown"}
            counts[key] = modalities.get("audio", 0)
        if counts["cached"] > counts["input"]:
            return {**result, "reason": "inconsistent_audio_token_counts"}
        uncached_audio = counts["input"] - counts["cached"] + counts["tool_use"]
        price += uncached_audio * (rate["audio_input"] - rate["input"])
        price += counts["cached"] * (rate["cached_audio_input"] - rate["cached_input"])
    return {**result, "usd": round((price + output * rate["output"]) / 1_000_000, 10), "reason": None}
