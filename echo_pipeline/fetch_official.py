"""Download only paired CAMUS source images from the CREATIS public collection."""
import argparse
import gzip
from http.client import IncompleteRead
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/"
PARENT = "63fde55f73e9f004868fb7ac"


def get(path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(API + path, timeout=45) as response:
                return response.read()
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def fetch(folder, remote_id):
    folder.mkdir(parents=True, exist_ok=True)
    items = {v["name"]: v for v in json.loads(get("item?folderId=" + remote_id))}
    for view in ("2CH", "4CH"):
        file = folder / f"{folder.name}_{view}_half_sequence.nii.gz"
        entry = items[file.name]
        data = file.read_bytes() if file.exists() else get("item/" + entry["_id"] + "/download")
        if len(data) != entry["size"] or gzip.decompress(data)[344:348] != b"n+1\x00":
            raise ValueError("Unexpected CAMUS file " + file.name)
        if not file.exists():
            temp = file.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(file)
    print(folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=94)
    args = parser.parse_args()
    if not 10 <= args.count <= 500:
        parser.error("Choose 10 to 500 patients")
    folders = {f["name"]: f["_id"] for f in json.loads(
        get("folder?parentType=folder&parentId=" + PARENT + "&limit=500"))}
    with ThreadPoolExecutor(4) as pool:
        names = [f"patient{i:04d}" for i in range(1, args.count + 1)]
        tasks = [pool.submit(fetch, args.root / name, folders[name]) for name in names
                 if any(not (args.root / name / f"{name}_{v}_half_sequence.nii.gz").exists()
                        for v in ("2CH", "4CH"))]
        for task in tasks:
            task.result()
