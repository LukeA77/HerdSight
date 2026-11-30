"""Find and count cattle in one drone photo, on a CPU.

Usage:
  python -m herdsight.demo samples/pasture.jpg
  python -m herdsight.demo photo.jpg --weights model.onnx --out marked.jpg

The first run downloads the detector (D-FINE S, 42 MB ONNX) from this repository's releases and
checks its SHA-256. The photo is cut into 640 px tiles at full resolution, each tile is run through
the detector, and the marks are merged so that the overlap between tiles never counts an animal
twice: the same code the rest of the project uses. Prints the count and writes the photo with a box
on every animal found. Photos should look straight down, with cattle about 40 to 160 px long.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

from herdsight.detect.dfine_onnx import DfineOnnxTileDetector
from herdsight.detect.run_tiled import detect_full_image
from herdsight.detect.tiling import tile_grid

URL = "https://github.com/LukeA77/HerdSight/releases/download/weights-v1/herdsight_dfine_s_640.onnx"
SHA256 = "4039da9fd29c2ae2d4c985f6b52630ec0acff188b162e410b3d5b569825fb29a"
TILE, OVERLAP = 640, 192  # configs/baselines.yaml: dfine_tile_px, tile_overlap_px
THRESHOLD = 0.80  # fitted on the development farms (results/phase7/test_farm.json)
GREEN = (60, 200, 90)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_dir() -> Path:
    base = os.environ.get("HERDSIGHT_CACHE")
    return Path(base) if base else Path.home() / ".cache" / "herdsight"


def get_weights(url: str = URL, expected: str = SHA256) -> Path:
    """Path of the detector, downloaded once; a file that does not match its hash is refused."""
    path = cache_dir() / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}", flush=True)
        part = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, part)
        except urllib.error.URLError as e:
            raise SystemExit(
                f"could not download the weights ({e}). Give a local file with --weights."
            ) from e
        if sha256(part) != expected:
            part.unlink()
            raise SystemExit("the downloaded weights do not match their SHA-256; not used")
        os.replace(part, path)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photo", type=Path)
    ap.add_argument("--weights", type=Path, default=None, help="local ONNX file (no download)")
    ap.add_argument("--out", type=Path, default=None, help="marked photo (default: <photo>_marked)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args(argv)
    if not args.photo.exists():
        ap.error(f"no such photo: {args.photo}")
    img = Image.open(args.photo).convert("RGB")
    detector = DfineOnnxTileDetector(args.weights or get_weights(), args.threshold, size=TILE)
    t = time.perf_counter()
    boxes, scores = detect_full_image(img, detector, TILE, OVERLAP)
    seconds = time.perf_counter() - t
    d = ImageDraw.Draw(img)
    width = max(3, img.width // 700)
    for b in boxes:
        d.rectangle([float(v) for v in b], outline=GREEN, width=width)
    out = args.out or args.photo.with_name(f"{args.photo.stem}_marked.jpg")
    img.save(out, quality=88)
    n_tiles = len(tile_grid(img.width, img.height, TILE, OVERLAP))
    print(f"{len(boxes)} cattle found in {args.photo.name} ({img.width} x {img.height} px)")
    if len(scores):
        print(f"scores from {scores.min():.2f} to {scores.max():.2f}, threshold {args.threshold}")
    print(f"{n_tiles} tiles in {seconds:.1f} s; marked photo: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
