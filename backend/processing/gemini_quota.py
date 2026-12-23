"""One persistent Gemini request budget shared by Flask and the bot on this host."""

import os
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

from backend.processing.gemini_video import DEFAULT_MODEL, ExperimentError


class SharedGeminiQuota:
    def __init__(self, path, *, clock=time.time, busy_timeout=15):
        self.path = path
        self.clock = clock
        self.busy_timeout = busy_timeout

    @contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=self.busy_timeout)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS requests (model TEXT, stamp REAL, tokens INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS pauses (model TEXT PRIMARY KEY, until REAL)")
            yield db

    def reserve(self, model, tokens, *, rpm, rpd, tpm):
        if model == DEFAULT_MODEL:
            rpm, rpd, tpm = (
                int(os.environ.get(f"ALIVE_FLASH_LITE_{key}", default))
                for key, default in (("RPM", rpm), ("RPD", rpd), ("TPM", tpm))
            )
            if min(rpm, rpd, tpm) < 1:
                raise ValueError("Лимиты Flash Lite должны быть положительными.")
        with self.transaction() as db:
            now = self.clock()
            midnight = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles")).replace(
                hour=0, minute=0, second=0, microsecond=0,
            ).timestamp()
            db.execute("DELETE FROM requests WHERE stamp < ?", (min(midnight, now - 60),))
            if db.execute("SELECT 1 FROM pauses WHERE model = ? AND until > ?", (model, now)).fetchone():
                raise ExperimentError("local_minute_limit", "analysis")
            daily = db.execute(
                "SELECT COUNT(*) FROM requests WHERE model = ? AND stamp >= ?", (model, midnight),
            ).fetchone()[0]
            if daily >= rpd:
                raise ExperimentError("local_daily_limit", "analysis")
            recent, used = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(tokens), 0) FROM requests WHERE model = ? AND stamp > ?",
                (model, now - 60),
            ).fetchone()
            if recent >= rpm or used + tokens > tpm:
                raise ExperimentError("local_minute_limit", "analysis")
            project_rpm, project_tpm, project_rpd = (
                int(os.environ.get(f"ALIVE_GEMINI_PROJECT_{unit}", "0")) for unit in ("RPM", "TPM", "RPD")
            )
            if project_rpm or project_tpm:
                count, total = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(tokens), 0) FROM requests WHERE stamp > ?", (now - 60,),
                ).fetchone()
                if (project_rpm and count >= project_rpm) or (project_tpm and total + tokens > project_tpm):
                    raise ExperimentError("local_project_limit", "analysis")
            if project_rpd and db.execute("SELECT COUNT(*) FROM requests WHERE stamp >= ?", (midnight,)).fetchone()[0] >= project_rpd:
                raise ExperimentError("local_project_limit", "analysis")
            db.execute("INSERT INTO requests VALUES (?, ?, ?)", (model, now, tokens))

    def pause(self, model, seconds):
        with self.transaction() as db:
            db.execute(
                """INSERT INTO pauses VALUES (?, ?)
                   ON CONFLICT(model) DO UPDATE SET until = MAX(until, excluded.until)""",
                (model, self.clock() + seconds),
            )
