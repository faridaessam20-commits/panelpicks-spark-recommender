"""Download the Goodreads *Comics & Graphic Novels* dataset (UCSD Book Graph).

Source: Mengting Wan & Julian McAuley, "Item Recommendation on Monotonic Behavior
Chains", RecSys 2018 - https://mengtingwan.github.io/data/goodreads

The UCSD server is slow per connection, so each file is fetched in parallel
byte ranges, re-assembled, and its size checked against Content-Length.

    python scripts/download_data.py            # all three files
    python scripts/download_data.py books      # only one
"""
from __future__ import annotations

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from panelpicks import config as C  # noqa: E402

CHUNK_WORKERS = 16


def _size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def _fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as exc:  # noqa: BLE001 - retry on any network error
            print(f"    retry {attempt + 1} for bytes {start}-{end}: {exc}")
    raise RuntimeError(f"could not download bytes {start}-{end} of {url}")


def download(name: str) -> Path:
    url, dest = C.DOWNLOAD_URLS[name], C.RAW_DIR / C.RAW_FILES[name]
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = _size(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"[ok] {dest.name} already complete ({total / 1e6:.0f} MB)")
        return dest
    n_chunks = max(1, min(64, total // (4 * 1024 * 1024)))
    step = -(-total // n_chunks)
    ranges = [(s, min(s + step, total) - 1) for s in range(0, total, step)]
    print(f"[..] {dest.name}: {total / 1e6:.0f} MB in {len(ranges)} parallel chunks")
    with ThreadPoolExecutor(CHUNK_WORKERS) as pool:
        parts = list(pool.map(lambda r: _fetch_range(url, *r), ranges))
    tmp = dest.with_suffix(".part")
    with open(tmp, "wb") as f:
        for p in parts:
            f.write(p)
    if tmp.stat().st_size != total:
        raise RuntimeError(f"size mismatch for {dest.name}")
    tmp.replace(dest)
    print(f"[ok] {dest.name}")
    return dest


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(C.RAW_FILES)):
        download(n)
