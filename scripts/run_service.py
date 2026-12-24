"""Run the Railway WSGI server and Telegram polling under one supervisor."""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
APP_UID = 10001
APP_GID = 10001
SHUTDOWN_SECONDS = 30


def commands(port):
    return {
        "web": [
            sys.executable, "-m", "gunicorn", "frontend.mini_app:app",
            "--bind", f"0.0.0.0:{port}", "--workers", "1", "--worker-class", "gthread", "--threads", "4",
            "--graceful-timeout", str(SHUTDOWN_SECONDS - 5), "--error-logfile", "-",
        ],
        "telegram": [sys.executable, "-m", "frontend.telegram_bot"],
    }


def settings(env):
    missing = [key for key in ("GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "MINI_APP_URL") if not env.get(key, "").strip()]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")
    try:
        port = int(env.get("PORT", "8080"))
        url = urlsplit(env["MINI_APP_URL"])
        if not 0 < port < 65536 or url.scheme != "https" or not url.hostname or url.username is not None:
            raise ValueError
    except ValueError:
        raise ValueError("Set PORT to a valid port and MINI_APP_URL to a public HTTPS URL.") from None
    root = Path(env.get("ALIVE_DATA_DIR") or env.get("RAILWAY_VOLUME_MOUNT_PATH") or ROOT / "results")
    if not root.is_absolute() or root == Path(root.anchor):
        raise ValueError("ALIVE_DATA_DIR must be an absolute path to a data directory.")
    return port, root


def prepare_data_dir(root):
    as_root = os.geteuid() == 0
    if as_root and (root.resolve() != root or root in (Path("/"), ROOT) or root in ROOT.parents):
        raise ValueError("Refusing to change ownership of this ALIVE_DATA_DIR.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if as_root:
        # Railway mounts the volume as root. Change only the data directory itself.
        os.chown(root, APP_UID, APP_GID, follow_symlinks=False)
        os.setgroups([])
        os.setgid(APP_GID)
        os.setuid(APP_UID)
    # Fail before starting either process if the volume is not writable by the runtime user.
    with tempfile.TemporaryFile(dir=root):
        pass


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def stop(children, timeout):
    for process in children.values():
        signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    for name, process in children.items():
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            print(f"{name} did not stop in time", file=sys.stderr)
    # Reclaim any subprocess left behind after its parent exited, including FFmpeg.
    for process in children.values():
        signal_group(process, signal.SIGKILL)
        process.wait()


def supervise(services, env, *, shutdown_seconds=SHUTDOWN_SECONDS):
    children = {}
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for name, command in services.items():
            if stopping:
                return 0
            children[name] = subprocess.Popen(command, env=env, cwd=ROOT, start_new_session=True)
        while not stopping:
            for name, process in children.items():
                status = process.poll()
                if status is not None:
                    if stopping:
                        return 0
                    print(f"{name} exited unexpectedly (status {status})", file=sys.stderr)
                    return 1
            time.sleep(0.1)
        return 0
    finally:
        try:
            stop(children, shutdown_seconds)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    env = os.environ.copy()
    try:
        port, root = settings(env)
        prepare_data_dir(root)
        with tempfile.TemporaryDirectory(prefix="alive-media-") as directory:
            env.update(ALIVE_DATA_DIR=str(root), MINI_APP_DEV_MODE="0", TMPDIR=directory, PYTHONUNBUFFERED="1",
                       HOME=str(root), XDG_CACHE_HOME=str(root / ".cache"))
            return supervise(commands(port), env)
    except ValueError as error:
        print(str(error), file=sys.stderr)
    except OSError as error:
        print(f"Alive startup failed ({type(error).__name__}). Check data directory permissions and dependencies.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
