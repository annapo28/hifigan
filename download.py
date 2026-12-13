import argparse
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--path")
    args = parser.parse_args()

    url = args.url
    host = urlparse(url).hostname

    if host in {"disk.yandex.ru", "disk.360.yandex.ru"}:
        response = requests.get(
            "https://cloud-api.yandex.net/v1/disk/public/resources/download",
            params={"public_key": url, "path": args.path},
            timeout=30,
        )
        response.raise_for_status()
        url = response.json()["href"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with args.output.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)

    if args.extract is not None:
        with zipfile.ZipFile(args.output) as archive:
            archive.extractall(args.extract)


if __name__ == "__main__":
    main()
