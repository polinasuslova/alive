"""JSON objects on Yandex Disk or in the matching local directory tree."""

import json
import os
import tempfile
import time
from pathlib import Path, PurePosixPath

import requests
from dotenv import load_dotenv

from backend.storage.saves import load_user_saves


API_URL = "https://cloud-api.yandex.net/v1/disk"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
LOCAL_RESULTS_DIR = Path(os.environ.get("ALIVE_DATA_DIR") or ENV_FILE.parent / "results")


def _token() -> str | None:
    load_dotenv(ENV_FILE)
    return os.environ.get("YANDEX_DISK_TOKEN") or None


def _relative(path: str) -> PurePosixPath:
    if not path.startswith("app:/"):
        raise ValueError("Ожидается путь app:/")
    parts = path[5:].split("/")
    if any(part in {"", ".", ".."} or any(char in part for char in "\\:") for part in parts):
        raise ValueError("Некорректный путь к JSON")
    return PurePosixPath(*parts)


class JsonStore:
    def __init__(self, *, local_root: Path, token: str | None = None):
        self.local_root = local_root
        self.token = token

    @classmethod
    def from_env(cls):
        return cls(local_root=LOCAL_RESULTS_DIR, token=_token())

    def _request(self, method, endpoint, *, path, **params):
        return requests.request(
            method,
            f"{API_URL}/resources{endpoint}",
            headers={"Authorization": f"OAuth {self.token}"},
            params={"path": path, **params},
            timeout=30,
        )

    def read(self, path: str) -> dict | None:
        relative = _relative(path)
        if not self.token:
            try:
                return json.loads((self.local_root / relative).read_text(encoding="utf-8"))
            except FileNotFoundError:
                return None

        response = self._request("GET", "/download", path=path)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        delivery = requests.get(response.json()["href"], timeout=60)
        delivery.raise_for_status()
        return delivery.json()

    def _ensure_folder(self, path: str) -> None:
        response = self._request("PUT", "", path=path)
        if response.status_code == 201:
            return
        if response.status_code == 409:
            check = self._request("GET", "", path=path)
            check.raise_for_status()
            if check.json().get("type") == "dir":
                return
        response.raise_for_status()
        raise RuntimeError(f"Не удалось создать папку {path}")

    def create(self, path: str, data: dict) -> bool:
        """Publish a complete object once. Return False if it already exists."""
        return self._write(path, data, overwrite=False)

    def replace(self, path: str, data: dict) -> None:
        """Publish an update while the caller holds the lock for this path."""
        if not self._write(path, data, overwrite=True):
            raise RuntimeError("Конфликт при обновлении сохранения")

    def _write(self, path: str, data: dict, *, overwrite: bool) -> bool:
        relative = _relative(path)
        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        if not self.token:
            target = self.local_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as pending:
                temporary = Path(pending.name)
                try:
                    pending.write(payload)
                    pending.close()
                    if overwrite:
                        os.replace(temporary, target)
                    else:
                        os.link(temporary, target)
                except FileExistsError:
                    return False
                finally:
                    pending.close()
                    temporary.unlink(missing_ok=True)
            return True

        if not overwrite:
            for parent in reversed(relative.parents):
                if parent != PurePosixPath("."):
                    self._ensure_folder(f"app:/{parent.as_posix()}")

        response = self._request("GET", "/upload", path=path, overwrite="true" if overwrite else "false")
        if response.status_code == 409:
            return False
        response.raise_for_status()
        delivery = requests.put(
            response.json()["href"],
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        if delivery.status_code == 409:
            return False
        delivery.raise_for_status()
        if delivery.status_code == 201:
            return True
        if delivery.status_code == 202:
            # The uploader accepted the bytes, but the object may still be pending.
            for _ in range(5):
                if self.read(path) == data:
                    return True
                time.sleep(0.5)
        raise RuntimeError(f"Яндекс Диск не подтвердил запись {path}")

    def entries(self, folder: str, *, kind: str = "file") -> list[str]:
        relative = _relative(folder)
        if not self.token:
            directory = self.local_root / relative
            if not directory.exists():
                return []
            return sorted(
                item.name for item in directory.iterdir()
                if (item.is_dir() if kind == "dir" else item.is_file())
            )

        names = []
        limit = 100
        offset = 0
        while True:
            response = self._request("GET", "", path=folder, limit=limit, offset=offset)
            if response.status_code == 404:
                return names
            response.raise_for_status()
            items = response.json().get("_embedded", {}).get("items", [])
            names.extend(item["name"] for item in items if item.get("type") == kind)
            if len(items) < limit:
                return names
            offset += len(items)


def load_all_saves(user_id: str | int = "legacy") -> list[dict]:
    return load_user_saves(JsonStore.from_env(), user_id)
