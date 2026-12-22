
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://cloud-api.yandex.net/v1/disk"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
LOCAL_RESULTS_DIR = ENV_FILE.parent / "results"


def _safe_user_id(user_id: str | int) -> str:
    value = str(user_id)
    safe = "".join(char for char in value if char.isalnum() or char in "_- ")
    return safe.strip() or "legacy"


def _token() -> str | None:
    load_dotenv(ENV_FILE)
    return os.environ.get("YANDEX_DISK_TOKEN") or None


def _auth_headers() -> dict[str, str]:
    token = _token()
    if not token:
        raise RuntimeError("Укажите YANDEX_DISK_TOKEN в окружении или в .env.")
    return {"Authorization": f"OAuth {token}"}


def _save_locally(data: dict, remote_path: str, user_id: str | int) -> str:
    """Temporary test fallback until Yandex Disk credentials are configured."""
    # TODO: remove this fallback after YANDEX_DISK_TOKEN is configured.
    user_dir = LOCAL_RESULTS_DIR / _safe_user_id(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    local_path = user_dir / Path(remote_path).name
    local_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(local_path)


def ensure_folder(folder_path: str) -> None:
    response = requests.put(
        f"{API_URL}/resources",
        headers=_auth_headers(),
        params={"path": folder_path},
        timeout=30,
    )

    if response.status_code == 201:
        return

    if response.status_code == 409:
        check = requests.get(
            f"{API_URL}/resources",
            headers=_auth_headers(),
            params={"path": folder_path},
            timeout=30,
        )
        check.raise_for_status()

        if check.json().get("type") == "dir":
            return

    response.raise_for_status()

    raise RuntimeError(
        f"Не удалось создать папку: {folder_path}"
    )


def upload_json_to_yandex(
    data: dict,
    remote_path: str,
    *,
    user_id: str | int = "legacy",
) -> str:
    # TODO: remove local test mode and require Yandex Disk in production.
    if not _token():
        print("YANDEX_DISK_TOKEN не задан — сохраняем результат локально")
        return _save_locally(data, remote_path, user_id)

    ensure_folder("app:/saves")
    ensure_folder(f"app:/saves/{_safe_user_id(user_id)}")

    response = requests.get(
        f"{API_URL}/resources/upload",
        headers=_auth_headers(),
        params={
            "path": remote_path,
            "overwrite": "true",
        },
        timeout=30,
    )

    response.raise_for_status()
    upload_url = response.json()["href"]

    json_bytes = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    upload_response = requests.put(
        upload_url,
        data=json_bytes,
        headers={
            "Content-Type": "application/json"
        },
        timeout=120,
    )

    upload_response.raise_for_status()

    return remote_path


def download_json_from_yandex(remote_path: str) -> dict:
    response = requests.get(
        f"{API_URL}/resources/download",
        headers=_auth_headers(),
        params={"path": remote_path},
        timeout=30,
    )
    response.raise_for_status()

    download_url = response.json()["href"]

    file_response = requests.get(
        download_url,
        timeout=60,
    )
    file_response.raise_for_status()

    return file_response.json()


def load_all_saves(user_id: str | int = "legacy") -> list[dict]:
    # TODO: remove local test mode after Yandex Disk is configured.
    if not _token():
        return _load_local_saves(user_id)

    folder = f"app:/saves/{_safe_user_id(user_id)}"
    saves = []
    limit = 100
    offset = 0

    while True:
        response = requests.get(
            f"{API_URL}/resources",
            headers=_auth_headers(),
            params={
                "path": folder,
                "limit": limit,
                "offset": offset,
            },
            timeout=30,
        )

        # A new user's personal folder does not exist until the first save.
        if response.status_code == 404:
            return []

        response.raise_for_status()

        items = response.json().get(
            "_embedded", {}
        ).get("items", [])

        for item in items:
            name = item["name"]

            if (
                item.get("type") != "file"
                or not name.endswith(".json")
            ):
                continue

            remote_path = f"{folder}/{name}"

            save = download_json_from_yandex(
                remote_path
            )

            save["_save_id"] = name[:-5]
            saves.append(save)

        if len(items) < limit:
            break

        offset += len(items)

    return saves


def _load_local_saves(user_id: str | int = "legacy") -> list[dict]:
    user_dir = LOCAL_RESULTS_DIR / _safe_user_id(user_id)
    if not user_dir.exists():
        return []

    saves = []

    for path in sorted(user_dir.glob("*.json")):
        try:
            save = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Не удалось прочитать локальную сохранёнку {path}: {error}")
            continue

        save["_save_id"] = path.stem
        saves.append(save)

    return saves

