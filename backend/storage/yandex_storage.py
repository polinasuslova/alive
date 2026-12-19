
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://cloud-api.yandex.net/v1/disk"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def _auth_headers() -> dict[str, str]:
    load_dotenv(ENV_FILE)
    token = os.environ.get("YANDEX_DISK_TOKEN")
    if not token:
        raise RuntimeError("Укажите YANDEX_DISK_TOKEN в окружении или в .env.")
    return {"Authorization": f"OAuth {token}"}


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
) -> str:
    ensure_folder("app:/saves")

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


def load_all_saves() -> list[dict]:
    folder = "app:/saves"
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

