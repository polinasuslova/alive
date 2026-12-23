"""Run the production save pipeline against an isolated, temporary local store."""

import argparse
import tempfile
from pathlib import Path

from backend.processing.process_reel import VideoProcessingError, process_reel, process_uploaded_video
from backend.storage.yandex_storage import JsonStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reel")
    source.add_argument("--video", type=Path)
    parser.add_argument("--caption", default="")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="alive-pipeline-") as directory:
        store = JsonStore(local_root=Path(directory))
        try:
            if args.reel:
                result = process_reel(args.reel, user_id=1, store=store)
            else:
                result = process_uploaded_video(args.video, user_id=1, caption=args.caption, store=store)
        except VideoProcessingError as error:
            print(error)
            return 1
        meta = result["analysis_metadata"]
        print(f"Сохранено в тестовое хранилище: {result['_save_id']}")
        print(f"Провайдер: {meta['provider']}; модель: {meta['model']}; embedding: {result['analysis']['embedding']['model']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
