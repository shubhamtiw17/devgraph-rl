"""Download the latest SWE-Refactor release from Zenodo and verify checksums.

Usage:
    uv run python scripts/download_swe_refactor.py            # -> data/swe_refactor/
    uv run python scripts/download_swe_refactor.py --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

RECORD_ID = "17196850"  # SWE-Refactor v1; the API resolves to the newest version
API = f"https://zenodo.org/api/records/{RECORD_ID}/versions/latest"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / total:6.1%}", end="", flush=True)
    print()
    tmp.rename(dest)


def extract(path: Path, out: Path) -> None:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            t.extractall(out, filter="data")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/swe_refactor")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rec = fetch_json(API)
    print(f"Record {rec['id']}  version={rec['metadata'].get('version')}  "
          f"published={rec['metadata'].get('publication_date')}")

    manifest = {"record_id": rec["id"], "version": rec["metadata"].get("version"),
                "doi": rec.get("doi"), "files": []}
    for f in rec["files"]:
        name, url = f["key"], f["links"]["self"]
        want = f.get("checksum", "").removeprefix("md5:")
        dest = out / name
        if dest.exists() and want and md5(dest) == want:
            print(f"  {name}: already downloaded")
        else:
            download(url, dest)
        got = md5(dest)
        if want and got != want:
            raise SystemExit(f"Checksum mismatch for {name}: {got} != {want}")
        extract(dest, out / "extracted")
        manifest["files"].append({"name": name, "md5": got, "bytes": dest.stat().st_size})

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done -> {out.resolve()}  (manifest.json written)")


if __name__ == "__main__":
    main()
