"""Why the detector fails on Derval: what its animals look like, and a test of the light.

Usage: python scripts/derval_study.py

Uses the detector trained without Derval (g6ref_Derval), at the threshold recorded in
results/phase2/g6_lofo.json. Derval is a development farm; nothing is tuned on it here.
1. Share of Derval's cattle found (IoU 0.5) by coat darkness, shade and touching, with the same
   splits on the other two farms (each scored by the model trained without it).
2. A test, fixed before it was run: brighten the shadows of every Derval photo that has cattle
   (contrast-limited histogram equalisation, CLAHE, clip 3, 8 x 8 regions, on the lightness only)
   and detect again with the same model and threshold. If shade were the main cause, the share
   found should rise by at least 0.10.
3. The same for enlarging: photos resized 1.5 times, because Derval's 100 m photos have small
   cattle.
Writes results/phase2/derval_study.json. Public data, not a field result.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

from herdsight.data.icaerus import default_root, iter_images
from herdsight.detect.dfine_onnx import DfineOnnxTileDetector
from herdsight.detect.run_tiled import detect_full_image
from herdsight.evaluate.upright_ap import iou_matrix
from herdsight.utils.config import REPO_ROOT, load_config
from herdsight.utils.paths import storage_path

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from derval_rootcause import box_stats  # noqa: E402
from phase7_failures_iou import match_pairs  # noqa: E402
from score_baseline import load_preds  # noqa: E402

FARMS = ("Derval", "Jalogny", "Mauron")
DARK_SHARE = 0.4  # an animal is dark when over 40% of its box is very dark (derval_rootcause)
SHADE = 90.0  # ground around the animal darker than this (grey level) counts as shade


def clahe(img: Image.Image) -> Image.Image:
    lab = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def larger(img: Image.Image) -> Image.Image:
    return img.resize((int(img.width * 1.5), int(img.height * 1.5)), Image.Resampling.BICUBIC)


def main() -> int:
    ev, base = load_config("evaluation"), load_config("baselines")
    iou_t = float(ev.require("iou_match_threshold"))
    tile, overlap = int(base.require("dfine_tile_px")), int(base.require("tile_overlap_px"))
    g6 = json.loads((REPO_ROOT / "results" / "phase2" / "g6_lofo.json").read_text())
    thr = {f: float(v) for f, v in g6["operating_thresholds_lofo"].items()}
    runs = storage_path("runs", "baselines")
    preds = {
        farm: {
            k: v
            for p in sorted((runs / f"dfine_g6ref_{farm}").glob("fold*.jsonl"))
            for k, v in load_preds(p).items()
        }
        for farm in FARMS
    }
    rows: dict[str, list] = {f: [] for f in FARMS}
    photos = []
    for s, problem in iter_images(default_root(), with_metadata=False):
        k = f"{s.farm}/{s.flight}/{s.path.name}"
        if s.farm not in FARMS or problem is not None or not len(s.boxes_xyxy):
            continue
        t = np.asarray(s.boxes_xyxy, float).reshape(-1, 4)
        b, sc = preds[s.farm][k]
        found = np.zeros(len(t), bool)
        found[match_pairs(b[sc >= thr[s.farm]], t, iou_t)[:, 1]] = True
        grey = cv2.imread(str(s.path), cv2.IMREAD_GRAYSCALE)
        m = iou_matrix(t, t)
        np.fill_diagonal(m, 0)
        for j, box in enumerate(t):
            _, ring, dark, _ = box_stats(grey, box)
            rows[s.farm].append((found[j], dark > DARK_SHARE, ring < SHADE, bool((m[j] > 0).any())))
        if s.farm == "Derval":
            photos.append((s.path, t))

    def share(r: np.ndarray, mask: np.ndarray) -> dict:
        return {
            "animals": int(mask.sum()),
            "found": round(float(r[mask, 0].mean()), 4) if mask.any() else None,
        }

    out: dict = {"note": "Development farms, public data, not a field result.", "by_look": {}}
    for farm, v in (
        ("Derval", rows["Derval"]),
        ("Jalogny and Mauron", rows["Jalogny"] + rows["Mauron"]),
    ):
        r = np.array(v, bool)
        f = {"dark coat": r[:, 1], "in shade": r[:, 2], "touching": r[:, 3]}
        n = sum(c.astype(int) for c in f.values())
        out["by_look"][farm] = {
            "all": share(r, np.ones(len(r), bool)),
            **{name: share(r, c) for name, c in f.items()},
            **{f"{name}: no": share(r, ~c) for name, c in f.items()},
            "none of the three": share(r, n == 0),
            "one of the three": share(r, n == 1),
            "two or three": share(r, n >= 2),
        }
    det = DfineOnnxTileDetector(
        storage_path("runs", "phase2") / "g6ref-3" / "g6ref_Derval" / "last.onnx",
        min_score=thr["Derval"],
        size=tile,
    )
    changes: dict[str, tuple[Callable | None, float]] = {
        "as taken": (None, 1.0),
        "shadows brightened": (clahe, 1.0),
        "enlarged 1.5 times": (larger, 1.5),
    }
    out["tests"] = {}
    for name, (fn, scale) in changes.items():
        tp = marks = n = 0
        for path, t in photos:
            img = Image.open(path).convert("RGB")
            b, _ = detect_full_image(fn(img) if fn else img, det, tile, overlap)
            tp += len(match_pairs(b / scale, t, iou_t))
            marks += len(b)
            n += len(t)
        out["tests"][name] = {
            "photos": len(photos),
            "animals": n,
            "found": round(tp / n, 4),
            "marks_correct": round(tp / max(marks, 1), 4),
        }
        print(name, out["tests"][name], flush=True)
    base_found = out["tests"]["as taken"]["found"]
    for row in out["tests"].values():
        row["change_in_found"] = round(row["found"] - base_found, 4)
    dest = REPO_ROOT / "results" / "phase2" / "derval_study.json"
    dest.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
