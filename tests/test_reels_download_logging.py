import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import yt_dlp
from yt_dlp.networking.common import Response
from yt_dlp.networking.exceptions import HTTPError, TransportError
from yt_dlp.utils import DownloadError, ExtractorError
from yt_dlp.version import __version__

from backend.processing import video_source


URL = "https://www.instagram.com/reel/PrivateReel42/?igsh=signed_input"
PRIVATE = ("PrivateReel42", "signed_input", "signed_media", "auth_secret", "cookie_secret", "LSD_secret",
           "user-caption", "private-media.example")
SENSITIVE = (
    f"{URL}\nAuthorization: Bearer auth_secret\nCookie: sessionid=cookie_secret\n"
    "https://private-media.example/video?sig=signed_media\nuser-caption"
)


class DownloadLoggingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stderr = io.StringIO()
        self.stdout = io.StringIO()
        for redirect in (redirect_stderr(self.stderr), redirect_stdout(self.stdout)):
            self.enterContext(redirect)

    def rows(self):
        combined = self.stderr.getvalue() + self.stdout.getvalue()
        for item in PRIVATE:
            self.assertNotIn(item, combined)
        lines = combined.splitlines()
        self.assertTrue(all(line.startswith("reels_download ") for line in lines), combined)
        return [json.loads(line.removeprefix("reels_download ")) for line in lines]

    def fake_extract(self, handler):
        return patch.object(video_source._ObservedYoutubeDL, "extract_info", autospec=True, side_effect=handler)

    def test_real_extractor_reports_login_redirect_without_url_or_response_body(self):
        def fake_http(_ydl, request):
            path = urlsplit(request.url).path
            if "get_ruling_for_content" in path:
                body, url = b"{}", request.url
            elif path.startswith("/p/"):
                body, url = SENSITIVE.encode(), "https://www.instagram.com/accounts/login/?next=signed_media"
            else:
                body, url = b'["LSD",[],{"token":"LSD_secret"}]', request.url
            return Response(io.BytesIO(body), url, {"Set-Cookie": "sessionid=cookie_secret"}, status=200)

        with patch.object(yt_dlp.YoutubeDL, "urlopen", autospec=True, side_effect=fake_http), patch(
            "yt_dlp.extractor.instagram.InstagramIE._can_impersonate", False,
        ):
            with self.assertRaises(DownloadError):
                video_source.download_reel(URL, self.root)
        start, failure = self.rows()
        self.assertEqual(start["yt_dlp_version"], __version__)
        self.assertEqual(failure["stage"], "webpage")
        self.assertEqual(failure["exception_type"], "DownloadError")
        self.assertIn("ExtractorError", failure["cause_types"])
        self.assertEqual(failure["http_by_stage"]["webpage"], 200)
        self.assertIsNone(failure["http_status"])
        self.assertEqual(failure["signals"], ["auth_required", "rate_limit"])
        self.assertIn("Instagram redirected the webpage to login", failure["reasons"])

    def test_http_status_from_wrapped_error_is_numeric_and_reasons_are_safe(self):
        for status, signal in ((401, "auth_required"), (403, "possible_block"), (429, "rate_limit")):
            with self.subTest(status=status):
                def extract(ydl, *_args, **_kwargs):
                    diagnostics = ydl.params["logger"]
                    diagnostics.debug("[Instagram] PrivateReel42: Downloading webpage")
                    diagnostics.warning(f"No CSRF token set by Instagram API {SENSITIVE}")
                    diagnostics.error(SENSITIVE)
                    response = Response(io.BytesIO(), URL, {}, status=status, reason=SENSITIVE)
                    cause = HTTPError(response)
                    parser_error = ExtractorError("Unable to download webpage", cause=cause)
                    raise DownloadError(SENSITIVE, (ExtractorError, parser_error, None))

                with self.fake_extract(extract), patch.object(video_source.time, "sleep") as sleep:
                    with self.assertRaises(DownloadError):
                        video_source.download_reel(URL, self.root)
                    sleep.assert_not_called()
                failure = self.rows()[-1]
                self.assertEqual(failure["http_status"], status)
                self.assertEqual(failure["signals"], [signal])
                self.assertIn("HTTPError", failure["cause_types"])
                self.assertIn("Instagram API did not set a CSRF token", failure["warnings"])
                self.assertFalse(failure["retry"])

    def test_download_timeout_preserves_existing_retry_and_options(self):
        def extract(ydl, supplied_url, *, download):
            self.assertEqual(supplied_url, URL)
            self.assertTrue(download)
            self.assertEqual(ydl.params["format"], "b[ext=mp4]/b")
            self.assertEqual(ydl.params["socket_timeout"], 45)
            self.assertEqual(ydl.params["sleep_interval_requests"], 1)
            self.assertTrue(ydl.params["noplaylist"])
            ydl.params["progress_hooks"][0]({"filename": SENSITIVE})
            if not (self.root / "once").exists():
                (self.root / "once").touch()
                raise DownloadError(f"Network timed out: {SENSITIVE}") from TimeoutError(SENSITIVE)
            (self.root / "reel.mp4").write_bytes(b"fixture video")
            return {"title": "user-caption"}

        with self.fake_extract(extract), patch.object(video_source.time, "sleep") as sleep:
            path, metadata = video_source.download_reel(URL, self.root)
        sleep.assert_called_once_with(20)
        self.assertEqual(path, self.root / "reel.mp4")
        self.assertEqual(metadata["title"], "user-caption")
        first, failure, second, success = self.rows()
        self.assertEqual({row["download_id"] for row in (first, failure, second, success)}, {first["download_id"]})
        self.assertEqual((failure["attempt"], success["attempt"]), (1, 2))
        self.assertEqual(failure["stage"], "media_download")
        self.assertEqual(failure["signals"], ["timeout"])
        self.assertEqual(failure["cause_types"], ["TimeoutError"])
        self.assertGreaterEqual(failure["duration_seconds"], 0)
        self.assertTrue(failure["retry"])

    def test_dns_and_unknown_postprocessing_errors_do_not_echo_any_input(self):
        def dns(ydl, *_args, **_kwargs):
            ydl.params["logger"].debug("[Instagram] Setting up session")
            cause = TransportError(cause=socket.gaierror(SENSITIVE))
            raise DownloadError(SENSITIVE) from cause

        def postprocess(ydl, *_args, **_kwargs):
            ydl.params["postprocessor_hooks"][0]({"filename": SENSITIVE})
            raise ValueError(SENSITIVE)

        with self.fake_extract(dns):
            with self.assertRaises(DownloadError):
                video_source.download_reel(URL, self.root)
        with self.fake_extract(postprocess):
            with self.assertRaises(ValueError):
                video_source.download_reel(URL, self.root)
        _, dns_error, _, postprocessing_error = self.rows()
        self.assertEqual(dns_error["stage"], "session_setup")
        self.assertEqual(dns_error["signals"], ["dns_failure"])
        self.assertIsNone(dns_error["http_status"])
        self.assertEqual(postprocessing_error["stage"], "postprocessing")
        self.assertEqual(postprocessing_error["reasons"], ["yt-dlp reported an unrecognized error"])
