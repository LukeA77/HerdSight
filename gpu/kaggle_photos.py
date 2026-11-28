"""Fetch the cross-validation survey photos onto a Kaggle (or any Linux GPU) machine.

The photos come from their public record (Zenodo 11048412, CC BY 4.0), as in
gpu/runpod/job_fullscore.sh. The archive (16.6 GB) is unpacked while it downloads, so the disk
only ever holds the photos that are kept, and its MD5 is checked over the whole stream. Only the
farms asked for are written; the test farms (Other_farms) are never written or read.

Usage: python gpu/kaggle_photos.py --dest <storage root> --farms Derval Jalogny Mauron
Writes <dest>/datasets/raw/icaerus_grazing_cows_v2/unpacked/Cattle_drone_images/<farm>/...
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

URL = "https://zenodo.org/records/11048412/files/Cattle_drone_images_042024.zip?download=1"
ZIP_MD5 = "c18911fb11cb58741b9cfa16516ca8cd"
CV_FARMS = ("Derval", "Jalogny", "Mauron")
ROOT_DIR = "Cattle_drone_images"


def wanted(name: str, farms: tuple[str, ...]) -> bool:
    """Archive members kept: files directly under the root folder, and the asked-for farms."""
    parts = name.split("/")
    if not parts or parts[0] != ROOT_DIR or name.endswith("/"):
        return False
    return len(parts) == 2 or parts[1] in farms


def download(requests, md5, progress: dict):  # noqa: ANN001, ANN201
    """The archive as a stream of 1 MB chunks, adding each to the MD5 and the byte count."""
    with requests.get(URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        for c in r.iter_content(chunk_size=1 << 20):
            md5.update(c)
            progress["bytes"] += len(c)
            if progress["bytes"] % (1 << 30) < (1 << 20):
                rate = progress["bytes"] / max(time.time() - progress["t0"], 1) / 1e6
                print(f"  {progress['bytes'] / 1e9:.1f} GB at {rate:.0f} MB/s", flush=True)
            yield c


def fetch(dest: Path, farms: tuple[str, ...], attempts: int = 3) -> dict:
    bad = set(farms) - set(CV_FARMS)
    if bad:
        raise SystemExit(f"only cross-validation farms may be fetched, not {sorted(bad)}")
    try:
        import requests
        from stream_unzip import stream_unzip
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stream-unzip"], check=True)
        import requests
        from stream_unzip import stream_unzip

    out = dest / "datasets" / "raw" / "icaerus_grazing_cows_v2" / "unpacked"
    for attempt in range(1, attempts + 1):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        md5, progress, kept = hashlib.md5(), {"bytes": 0, "t0": time.time()}, 0
        try:
            stream = download(requests, md5, progress)
            for name_b, _size, member in stream_unzip(stream):
                name = name_b.decode("utf-8", "replace")
                if wanted(name, farms):
                    path = out / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("wb") as f:
                        for c in member:
                            f.write(c)
                    kept += 1
                else:
                    for _ in member:  # members must be read through to move the stream on
                        pass
        except Exception as e:  # noqa: BLE001  (network or archive error: try again)
            gb = progress["bytes"] / 1e9
            print(f"attempt {attempt} failed after {gb:.1f} GB: {e}", flush=True)
            continue
        if md5.hexdigest() != ZIP_MD5:
            print(f"attempt {attempt}: archive MD5 differs; trying again", flush=True)
            continue
        info = {
            "files_kept": kept,
            "farms": list(farms),
            "archive_gb": round(progress["bytes"] / 1e9, 2),
            "minutes": round((time.time() - progress["t0"]) / 60, 1),
            "md5": ZIP_MD5,
        }
        print("photos ready:", info, flush=True)
        return info
    raise SystemExit("photo download failed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--farms", nargs="+", default=list(CV_FARMS))
    args = ap.parse_args()
    fetch(args.dest, tuple(args.farms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
