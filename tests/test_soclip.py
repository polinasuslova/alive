import io
import json
import os
import socket
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import requests

from backend.processing import process_reel as processing, soclip, video_source
from backend.storage.yandex_storage import JsonStore


URL = "https://www.instagram.com/reel/Fixture42/"
MEDIA = "https://api.soclip.dev/v1/dl?token=signed_secret"
CDN = "https://scontent.cdninstagram.com/video?signature=cdn_secret"
MP4 = bytes.fromhex("000000186674797069736f6d0000000069736f6d6d703432") + b"video fixture"
PROBE = {
    "format": {"duration": "1.0"},
    "streams": [{"codec_type": "video", "width": 64, "height": 64, "nb_read_packets": "1"}],
}
PINNED_CONNECTION = soclip._PinnedHTTPSConnection


def addresses(*ips):
    return [(None, None, None, "", (ip, 443)) for ip in ips]


class MediaResponse(io.BytesIO):
    def __init__(self, status=200, headers=None, body=MP4):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}


class SoclipTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.logs = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {
            "ALIVE_REELS_DOWNLOADER": "soclip", "SOCLIP_API_KEY": "test_secret_key",
            "ALIVE_VIDEO_ANALYZER": "gemini",
        }, clear=True))
        self.session = self.enterContext(patch.object(soclip.requests, "Session"))
        self.post = self.session.return_value.__enter__.return_value.post
        self.dns = self.enterContext(patch.object(soclip.socket, "getaddrinfo", return_value=addresses("8.8.8.8")))
        self.connection = self.enterContext(patch.object(soclip, "_PinnedHTTPSConnection"))
        self.ffprobe = self.enterContext(patch.object(soclip.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, stdout=json.dumps(PROBE).encode(), stderr=b"",
        )))
        self.enterContext(patch.object(video_source, "_ObservedYoutubeDL", side_effect=AssertionError("unexpected yt-dlp")))
        self.api_success()

    def api_reply(self, status, payload):
        response = MagicMock(status_code=status)
        response.__enter__.return_value = response
        response.iter_content.return_value = [json.dumps(payload).encode()]
        self.post.return_value = response

    def api_success(self, medias=None):
        self.api_reply(200, {
            "success": True, "credits_used": 2, "credits_remaining": 498,
            "data": {"medias": medias if medias is not None else [{"type": "video", "ext": "mp4", "url": MEDIA}],
                     "title": "private_caption", "author": "private_author"},
        })

    def media_connections(self, *responses):
        connections = [Mock(**{"getresponse.return_value": response}) for response in responses]
        self.connection.side_effect = connections
        return connections

    def fetch(self, url=URL):
        return video_source.download_reel(url, self.root)

    def rows(self):
        text = self.logs.getvalue()
        for secret in ("test_secret_key", "signed_secret", "cdn_secret", "private_caption", "private_author",
                       "Fixture42", "sensitive_value"):
            self.assertNotIn(secret, text)
        return [json.loads(line.removeprefix("reels_download ")) for line in text.splitlines()]

    def test_selects_best_mp4_and_downloads_redirect_without_credentials(self):
        self.api_success([
            {"type": "image", "ext": "mp4", "quality": "4k", "url": "https://unused.invalid/"},
            {"type": "video", "ext": "mp4", "quality": "sd", "url": "https://unused.invalid/"},
            {"ext": "mp4", "width": 1080, "height": 1920, "url": MEDIA},
            {"type": "video", "ext": "webm", "quality": "4k", "url": "https://unused.invalid/"},
            {"type": "video", "ext": "mp4", "quality": "hd", "url": "https://unused.invalid/"},
        ])
        first, second = self.media_connections(
            MediaResponse(302, {"Location": CDN}),
            MediaResponse(headers={"Content-Type": "video/mp4", "Content-Length": str(len(MP4))}),
        )
        path, metadata = self.fetch(URL + "?tracking=sensitive_value")
        self.assertEqual(path, self.root / "reel.mp4")
        self.assertEqual(path.read_bytes(), MP4)
        self.assertEqual(metadata["description"], "private_caption")
        self.assertIs(self.session.return_value.__enter__.return_value.trust_env, False)
        self.post.assert_called_once_with(
            soclip.API_URL, headers={"Authorization": "Bearer test_secret_key"}, json={"url": URL},
            timeout=(5, 60), allow_redirects=False, stream=True,
        )
        for connection, request in ((first, "/v1/dl?token=signed_secret"), (second, "/video?signature=cdn_secret")):
            connection.request.assert_called_once_with("GET", request, headers={"Accept-Encoding": "identity"})
            connection.close.assert_called_once()
        self.assertEqual([call.args[:2] for call in self.connection.call_args_list],
                         [("api.soclip.dev", "8.8.8.8"), ("scontent.cdninstagram.com", "8.8.8.8")])
        resolve, download = self.rows()
        self.assertEqual([row["stage"] for row in (resolve, download)], ["resolve", "download_mp4"])
        self.assertEqual(resolve["download_id"], download["download_id"])
        for row in (resolve, download):
            self.assertEqual((row["http_status"], row["credits_used"], row["credits_remaining"]), (200, 2, 498))
            self.assertGreaterEqual(row["duration_seconds"], 0)
        self.assertEqual(download["size_bytes"], len(MP4))
        self.assertIn("-protocol_whitelist", self.ffprobe.call_args.args[0])

    def test_reports_credit_exhaustion_and_transient_errors_without_repeating_post(self):
        for status, reason in ((402, "credits_exhausted"), (429, "rate_limit"), (503, "provider_unavailable"),
                               (307, "api_http_error")):
            with self.subTest(status=status):
                self.post.reset_mock()
                self.api_reply(status, {"success": False, "credits_remaining": 0, "error": "sensitive_value"})
                with self.assertRaisesRegex(soclip.SoclipError, reason):
                    self.fetch()
                self.post.assert_called_once()
                self.connection.assert_not_called()
                self.assertEqual(self.rows()[-1]["credits_remaining"], 0)
                self.assertEqual(self.rows()[-1]["reason"], reason)
        self.post.reset_mock(side_effect=True)
        self.post.side_effect = requests.ReadTimeout("sensitive_value")
        with self.assertRaisesRegex(soclip.SoclipError, "timeout"):
            self.fetch()
        self.post.assert_called_once()
        self.assertEqual(self.rows()[-1]["event"], "failure")

    def test_missing_key_and_missing_mp4_leave_no_file(self):
        with patch.dict(os.environ, {"SOCLIP_API_KEY": ""}):
            with self.assertRaisesRegex(soclip.SoclipError, "missing_api_key"):
                self.fetch()
        self.post.assert_not_called()
        self.api_success([{"type": "audio", "ext": "mp4", "url": MEDIA}])
        with self.assertRaisesRegex(soclip.SoclipError, "no_mp4_video"):
            self.fetch()
        self.connection.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_redirects_to_untrusted_hosts_or_ports_fail_before_dns_or_get(self):
        for target in (
            "https://localhost/", "https://api.soclip.dev.evil.invalid/v1/dl",
            "http://scontent.cdninstagram.com/video", "https://scontent.cdninstagram.com:8443/video",
            "https://account@scontent.cdninstagram.com/video", "/v1/media",
        ):
            with self.subTest(target=target):
                self.dns.reset_mock()
                self.connection.reset_mock()
                self.media_connections(MediaResponse(302, {"Location": target}))
                with self.assertRaisesRegex(soclip.SoclipError, "unsafe_media_url"):
                    self.fetch()
                self.dns.assert_called_once()
                self.connection.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_dns_must_return_only_public_addresses_at_every_hop(self):
        for private_ip in ("127.0.0.1", "10.1.1.1", "169.254.0.1", "::1", "::ffff:8.8.8.8", "224.1.1.1"):
            with self.subTest(private_ip=private_ip):
                self.connection.reset_mock()
                self.dns.side_effect = [addresses("8.8.8.8"), addresses("8.8.8.8", private_ip)]
                self.media_connections(MediaResponse(302, {"Location": "/v1/dl?token=cdn_secret"}))
                with self.assertRaisesRegex(soclip.SoclipError, "unsafe_media_address"):
                    self.fetch()
                self.connection.assert_called_once()
        self.assertEqual(self.rows()[-1]["reason"], "unsafe_media_address")

    def test_connection_pins_address_and_checks_tls_for_original_hostname(self):
        with patch.object(soclip.ssl, "create_default_context") as context, patch.object(
            soclip.socket, "create_connection",
        ) as connect:
            connection = PINNED_CONNECTION("scontent.cdninstagram.com", "8.8.8.8", 5)
            connection.connect()
            connection.close()
        connect.assert_called_once_with(("8.8.8.8", 443), 5)
        context.return_value.wrap_socket.assert_called_once_with(
            connect.return_value, server_hostname="scontent.cdninstagram.com",
        )

    def test_download_size_type_and_validation_failures_remove_partial_video(self):
        cases = (
            ({"Content-Type": "text/html"}, b"private_caption", "unexpected_media_type"),
            ({"Content-Length": "200"}, MP4, "video_too_large"),
            ({}, MP4 + b"x" * 100, "video_too_large"),
            ({"Content-Length": str(len(MP4) + 1)}, MP4, "incomplete_video"),
            ({}, b"invalid MP4", "invalid_mp4"),
        )
        with patch.object(soclip, "MAX_VIDEO_BYTES", 100):
            for headers, body, reason in cases:
                with self.subTest(reason=reason):
                    self.media_connections(MediaResponse(headers=headers, body=body))
                    with self.assertRaisesRegex(soclip.SoclipError, reason):
                        self.fetch()
                    self.assertEqual(list(self.root.iterdir()), [])
        self.ffprobe.return_value = subprocess.CompletedProcess([], 1, stderr=b"sensitive_value")
        self.media_connections(MediaResponse())
        with self.assertRaisesRegex(soclip.SoclipError, "invalid_mp4"):
            self.fetch()
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(self.rows()[-1]["reason"], "invalid_mp4")

    def test_media_timeout_drops_partial_and_redirect_loop_keeps_one_paid_call(self):
        response = MediaResponse()
        with patch.object(response, "read1", side_effect=[MP4, TimeoutError("sensitive_value")]):
            self.media_connections(response)
            with self.assertRaisesRegex(soclip.SoclipError, "timeout"):
                self.fetch()
        self.post.assert_called_once()
        self.assertEqual(self.rows()[-1]["size_bytes"], len(MP4))
        self.assertEqual(list(self.root.iterdir()), [])

        self.post.reset_mock()
        self.connection.reset_mock()
        self.media_connections(*(MediaResponse(302, {"Location": MEDIA}) for _ in range(soclip.MAX_REDIRECTS + 1)))
        with self.assertRaisesRegex(soclip.SoclipError, "too_many_redirects"):
            self.fetch()
        self.post.assert_called_once()
        self.assertEqual(self.connection.call_count, soclip.MAX_REDIRECTS + 1)
        self.ffprobe.assert_not_called()

    def test_global_deduplication_does_not_spend_credits_for_other_owners(self):
        self.media_connections(MediaResponse())
        store = JsonStore(local_root=self.root)
        analyzer = Mock(return_value={"analysis": {"title": "Fixture"}})
        with patch.object(processing, "_analyze_with_gemini", analyzer), patch.object(processing, "load_dotenv"):
            first = processing.process_reel(URL + "?igsh=one", user_id=101, store=store)
            again = processing.process_reel(URL + "?igsh=two", user_id=101, store=store)
            other = processing.process_reel(URL, user_id=202, store=store)
        self.assertEqual(first["analysis"], again["analysis"])
        self.assertEqual(first["analysis"], other["analysis"])
        self.assertEqual(again["url"], first["url"])
        analyzer.assert_called_once()
        self.post.assert_called_once()
