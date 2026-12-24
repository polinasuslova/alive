import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import DEFAULT, patch

from scripts import run_service

with patch("dotenv.load_dotenv"):
    from frontend import mini_app


FIXTURE_PROCESS = """
import json, os, signal, sys, tempfile, time
from pathlib import Path
from backend.storage.yandex_storage import JsonStore

name, behavior = sys.argv[1:]
root = JsonStore.from_env().local_root
def stop(*_):
    (root / f'{name}.stopped').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if behavior == 'ignore' else stop)
with tempfile.NamedTemporaryFile(delete=False) as pending:
    record = dict(root=str(root), dev_mode=os.environ['MINI_APP_DEV_MODE'], temp=pending.name)
staging = root / f'{name}.tmp'
staging.write_text(json.dumps(record))
staging.rename(root / f'{name}.ready')
if behavior == 'exit':
    while not (root / 'web.ready').exists():
        time.sleep(.025)
    sys.exit(0)
while True:
    time.sleep(.025)
"""


class HealthTests(unittest.TestCase):
    def test_health_is_public_and_does_not_open_storage(self):
        with patch.object(mini_app.JsonStore, "from_env", side_effect=AssertionError("health opened storage")):
            response = mini_app.app.test_client().get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"status": "ok"})


@unittest.skipUnless(os.name == "posix", "The production launcher uses POSIX signals")
class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.env = {
            "PATH": os.defpath, "GEMINI_API_KEY": "fixture",
            "TELEGRAM_BOT_TOKEN": "fixture", "MINI_APP_URL": "https://example.test",
            "ALIVE_DATA_DIR": str(self.root / "volume"), "MINI_APP_DEV_MODE": "1",
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        }

    def launch(self, *, real_web=False, bot="idle"):
        command = f"""
import os
import sys
from unittest.mock import patch
from scripts import run_service as service
fixture = {FIXTURE_PROCESS!r}
web = service.commands(int(os.environ.get('PORT', '8080')))['web'] if {real_web!r} else [
    sys.executable, '-c', fixture, 'web', 'idle']
commands = {{'web': web, 'telegram': [sys.executable, '-c', fixture, 'telegram', {bot!r}]}}
supervise = service.supervise
with patch.object(service, 'commands', return_value=commands), patch.object(
    service, 'supervise', side_effect=lambda spec, env: supervise(spec, env, shutdown_seconds=1)
):
    raise SystemExit(service.main())
"""
        child = subprocess.Popen(
            [sys.executable, "-c", command], env=self.env, cwd=run_service.ROOT,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )

        def cleanup():
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stderr.close()

        self.addCleanup(cleanup)
        return child

    def ready(self, name):
        marker = self.root / "volume" / f"{name}.ready"
        until = time.monotonic() + 8
        while not marker.exists() and time.monotonic() < until:
            time.sleep(.025)
        return json.loads(marker.read_text())

    def test_sigterm_stops_both_and_cleans_shared_temporary_directory(self):
        process = self.launch()
        web, bot = self.ready("web"), self.ready("telegram")
        self.assertEqual(web["root"], bot["root"])
        self.assertEqual(web["root"], str(self.root / "volume"))
        self.assertEqual((web["dev_mode"], bot["dev_mode"]), ("0", "0"))
        self.assertEqual(Path(web["temp"]).parent, Path(bot["temp"]).parent)
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(timeout=5), 0)
        for name in ("web", "telegram"):
            self.assertTrue((self.root / "volume" / f"{name}.stopped").is_file())
        self.assertFalse(Path(web["temp"]).parent.exists())

    def test_unexpected_zero_exit_stops_peer_and_fails_container(self):
        process = self.launch(bot="exit")
        self.assertEqual(process.wait(timeout=10), 1)
        self.assertTrue((self.root / "volume" / "web.stopped").is_file())
        self.assertIn("telegram exited unexpectedly (status 0)", process.stderr.read())

    def test_unresponsive_child_is_killed_after_grace_period(self):
        process = self.launch(bot="ignore")
        bot = self.ready("telegram")
        self.ready("web")
        process.terminate()
        self.assertEqual(process.wait(timeout=5), 0)
        self.assertIn("telegram did not stop in time", process.stderr.read())
        self.assertFalse(Path(bot["temp"]).parent.exists())

    def test_volume_bootstrap_drops_privileges_without_recursing(self):
        root = self.root / "volume"
        with patch.multiple(run_service.os, geteuid=lambda: 0, chown=DEFAULT,
                            setgroups=DEFAULT, setgid=DEFAULT, setuid=DEFAULT) as calls:
            run_service.prepare_data_dir(root)
        self.assertTrue(root.is_dir())
        calls["chown"].assert_called_once_with(root, run_service.APP_UID, run_service.APP_GID, follow_symlinks=False)
        calls["setgroups"].assert_called_once_with([])
        calls["setgid"].assert_called_once_with(run_service.APP_GID)
        calls["setuid"].assert_called_once_with(run_service.APP_UID)

    @unittest.skipUnless(importlib.util.find_spec("gunicorn"), "Gunicorn is not installed")
    def test_gunicorn_listens_on_port_with_mock_bot_and_dev_mode_off(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.env["PORT"] = str(sock.getsockname()[1])
        process = self.launch(real_web=True)
        self.ready("telegram")
        base = f"http://127.0.0.1:{self.env['PORT']}"
        until = time.monotonic() + 8
        while True:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as response:
                    self.assertEqual(json.load(response), {"status": "ok"})
                break
            except urllib.error.URLError:
                if time.monotonic() >= until or process.poll() is not None:
                    raise
                time.sleep(.05)
        with self.assertRaises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(f"{base}/api/session", timeout=2)
        self.assertEqual(denied.exception.code, 401)
        process.terminate()
        self.assertEqual(process.wait(timeout=5), 0)
