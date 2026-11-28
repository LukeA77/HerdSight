"""G15: combine prediction passes of the same models into one candidate (weighted box fusion).

Usage:
  python scripts/g15_fuse.py --set cv            # dfine_ref_{FF,MS,ALL} from dfine_ref + its passes
  python scripts/g15_fuse.py --set lofo          # dfine_g6ref_{FF,MS,ALL}_<farm>
  python scripts/g15_fuse.py --set lofo_s1       # dfine_g6ref_s1_{FF,MS,ALL}_<farm>

Reads the stored normal pass and the G15 passes (f = mirrored, x125, x15; gpu/kaggle_g15.py) under
$HERDSIGHT_STORAGE/runs/baselines/ and writes each fused candidate there in the same layout, so
scripts/phase2_compare.py and scripts/phase2_lofo.py read it unchanged. The candidates and the
fusion settings were fixed before any G15 result was seen (docs/plans/g15-crowded-cattle.md).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from herdsight.utils.paths import storage_path

IOU = 0.55
CANDIDATES = {"FF": ["", "f"], "MS": ["", "x15"], "ALL": ["", "f", "x125", "x15"]}
FARMS = ("Derval", "Jalogny", "Mauron")
FOLDS = ("fold0", "fold1", "fold2")


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def fuse(
    passes: list[tuple[np.ndarray, np.ndarray]], iou: float = IOU
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted box fusion of P passes. Boxes (any pass) overlapping a fused box by at least `iou`
    join it; the fused box is the score-weighted mean, and its score is the mean score times
    min(members, P) / P, so a box found by one pass of four keeps a quarter of its score."""
    n_pass = len(passes)
    boxes = np.concatenate([np.asarray(b, float).reshape(-1, 4) for b, _ in passes])
    scores = np.concatenate([np.asarray(s, float).reshape(-1) for _, s in passes])
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    fused: list[np.ndarray] = []  # current fused box of each cluster
    sums: list[np.ndarray] = []  # score-weighted box sums
    members: list[list[float]] = []
    for i in order:
        b, s = boxes[i], scores[i]
        if fused:
            ov = iou_one(b, np.array(fused))
            j = int(np.argmax(ov))
            if ov[j] >= iou:
                sums[j] += s * b
                members[j].append(s)
                fused[j] = sums[j] / sum(members[j])
                continue
        fused.append(b.copy())
        sums.append(s * b)
        members.append([s])
    out_s = np.array([np.mean(m) * min(len(m), n_pass) / n_pass for m in members])
    return np.array(fused), out_s


def load(run: str, fold: str) -> dict[str, dict]:
    path = storage_path("runs", "baselines", run) / f"{fold}.jsonl"
    if not path.exists():
        raise SystemExit(f"missing predictions: {path}")
    return {r["image"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def fuse_run(base: str, out_name, fold: str) -> dict[str, int]:  # noqa: ANN001
    """base: run name of the normal pass; out_name(candidate) -> output run name."""
    counts = {}
    passes_needed = sorted({p for ps in CANDIDATES.values() for p in ps})
    if not (storage_path("runs", "baselines", base) / f"{fold}.jsonl").exists():
        return counts  # this farm has no photos in this fold
    runs = {p: load(base if p == "" else out_name(p), fold) for p in passes_needed}
    images = sorted(runs[""])
    for p, r in runs.items():
        if set(r) != set(images):
            raise SystemExit(f"pass '{p or 'normal'}' of {base} {fold} covers different images")
    for cand, ps in CANDIDATES.items():
        dest = storage_path("runs", "baselines", out_name(cand), create=True) / f"{fold}.jsonl"
        with dest.open("w", encoding="utf-8") as f:
            for im in images:
                b, s = fuse(
                    [(np.array(runs[p][im]["boxes"]), np.array(runs[p][im]["scores"])) for p in ps]
                )
                rec = {
                    "image": im,
                    "boxes": [[round(v, 2) for v in x] for x in b.tolist()],
                    "scores": [round(v, 5) for v in s.tolist()],
                    "seconds": round(sum(runs[p][im]["seconds"] for p in ps), 2),
                }
                f.write(json.dumps(rec) + "\n")
        counts[cand] = len(images)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["cv", "lofo", "lofo_s1"], required=True)
    args = ap.parse_args(argv)
    done = {}
    if args.set == "cv":
        for fold in FOLDS:
            done[fold] = fuse_run("dfine_ref", lambda c: f"dfine_ref_{c}", fold)
    else:
        prefix = "dfine_g6ref" if args.set == "lofo" else "dfine_g6ref_s1"
        for farm in FARMS:
            for fold in FOLDS:
                key = f"{farm}/{fold}"
                done[key] = fuse_run(
                    f"{prefix}_{farm}", lambda c, farm=farm: f"{prefix}_{c}_{farm}", fold
                )
    print(json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
