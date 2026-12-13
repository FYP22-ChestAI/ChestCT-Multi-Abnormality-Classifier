"""Inventory and fetch files of the restricted RAD-ChestCT Zenodo record (6406114).

The access token is read from ~/.config/zenodo/token (chmod 600) or $ZENODO_TOKEN.
It is never written to the repo, a log or the manifest.

    # 1. list every file of the record -> data/rad_chestct/manifest/zenodo_files.csv
    python scripts/rad_chestct/zenodo_fetch.py inventory

    # 2. fetch the metadata / label CSVs only (~83 MB)
    python scripts/rad_chestct/zenodo_fetch.py fetch --csv

    # 3. fetch volumes of one split prefix (trn / val / tst), a few at a time
    python scripts/rad_chestct/zenodo_fetch.py fetch --prefix tst --limit 20

Every download is checked against the record's md5 and size. A file already on disk
with the right checksum is skipped, so an interrupted fetch just resumes. Fetching
stops before free disk drops below --min-free-gb. The manifest's `status` column says
what is on disk: listed / downloaded / verified / failed / removed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

RECORD = "6406114"
API = f"https://zenodo.org/api/records/{RECORD}"
ROOT = Path("data/rad_chestct")
MANIFEST = ROOT / "manifest" / "zenodo_files.csv"
FIELDS = ["key", "size", "checksum", "url", "status"]


def token() -> str:
    tok = os.environ.get("ZENODO_TOKEN")
    if not tok:
        path = Path.home() / ".config" / "zenodo" / "token"
        tok = path.read_text().strip()
    return tok


def request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"})


def read_manifest() -> list[dict]:
    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r.setdefault("status", "listed")
        r["status"] = r["status"] or "listed"
    return rows


def write_manifest(rows: list[dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    tmp.replace(MANIFEST)


def inventory() -> None:
    with urllib.request.urlopen(request(API), timeout=120) as resp:
        record = json.load(resp)
    old = {r["key"]: r["status"] for r in read_manifest()} if MANIFEST.exists() else {}
    rows = [
        dict(key=f["key"], size=f["size"], checksum=f.get("checksum", ""),
             url=f["links"]["self"], status=old.get(f["key"], "listed"))
        for f in record["files"]
    ]
    write_manifest(rows)
    total = sum(int(r["size"]) for r in rows)
    print(f"{len(rows)} files, {total / 1e9:.1f} GB -> {MANIFEST}")


def dest(key: str) -> Path:
    return ROOT / ("metadata" if key.endswith(".csv") else "volumes") / key


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return "md5:" + h.hexdigest()


def fetch_one(row: dict) -> str:
    path = dest(row["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == int(row["size"]) and md5(path) == row["checksum"]:
        return "verified"
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(request(row["url"]), timeout=600) as resp, part.open("wb") as fh:
        shutil.copyfileobj(resp, fh, 1 << 22)
    if part.stat().st_size != int(row["size"]) or md5(part) != row["checksum"]:
        part.unlink()
        return "failed"
    part.replace(path)
    return "verified"


def fetch(args: argparse.Namespace) -> None:
    rows = read_manifest()
    keys = set(args.keys or [])
    if args.keys_file:
        keys |= {k.strip() for k in Path(args.keys_file).read_text().split() if k.strip()}

    def wanted(r: dict) -> bool:
        if args.csv:
            return r["key"].endswith(".csv")
        if keys:
            return r["key"] in keys
        return bool(args.prefix) and r["key"].startswith(args.prefix) and r["key"].endswith(".npz")

    todo = [r for r in rows if wanted(r) and r["status"] != "verified"]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} files to fetch ({sum(int(r['size']) for r in todo) / 1e9:.1f} GB), "
          f"{args.workers} parallel", flush=True)

    # Zenodo serves ~0.4 MB/s per connection, so several downloads run at once.
    # The free-disk check counts the bytes of downloads still in flight.
    def run(r: dict) -> dict:
        try:
            r["status"] = fetch_one(r)
        except Exception as exc:  # network errors: mark and move on, a rerun retries
            r["status"] = "failed"
            print(f"  {r['key']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return r

    done, pending, queue = 0, {}, list(todo)
    with ThreadPoolExecutor(args.workers) as pool:
        while queue or pending:
            while queue and len(pending) < args.workers:
                r = queue[0]
                in_flight = sum(int(p["size"]) for p in pending.values()) / 1e9
                free = shutil.disk_usage(ROOT).free / 1e9 - in_flight
                if free - int(r["size"]) / 1e9 < args.min_free_gb:
                    print(f"stop: {free:.1f} GB free, floor is {args.min_free_gb} GB", flush=True)
                    queue.clear()
                    break
                pending[pool.submit(run, queue.pop(0))] = r
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                r = pending.pop(fut)
                done += 1
                print(f"[{done}/{len(todo)}] {r['key']} {r['status']}", flush=True)
            write_manifest(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    f = sub.add_parser("fetch")
    f.add_argument("--csv", action="store_true", help="the 7 metadata / label CSVs")
    f.add_argument("--prefix", choices=["trn", "val", "tst"], help="volumes of one split")
    f.add_argument("--keys", nargs="*", help="exact file names")
    f.add_argument("--keys-file", help="text file with one file name per line")
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--min-free-gb", type=float, default=15.0)
    f.add_argument("--workers", type=int, default=8, help="parallel downloads")
    args = p.parse_args()
    if args.cmd == "inventory":
        inventory()
    else:
        fetch(args)


if __name__ == "__main__":
    main()
