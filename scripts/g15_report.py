"""G15: recall of crowded and of apart cattle, and time per photo, for each candidate.

Usage: python scripts/g15_report.py --out results/phase2/g15_crowding.json
       python scripts/g15_report.py --match iou --out results/phase2/g15_crowding_iou.json

A labelled animal is crowded when another labelled animal's centre is within its own body length
(box long side), the rule used for the Phase 7 misses (scripts/phase7_failures.py). Each detector's
operating threshold is fitted as in the comparisons: per fold on the other folds (official
cross-validation), or per farm on the other two farms (leave-one-farm-out). Reported for the plan's
judgement (docs/plans/g15-crowded-cattle.md); not part of the selection rule. Public data, not a
field result.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from herdsight.data.icaerus import default_root, iter_images
from herdsight.evaluate.centre_match import box_centres, match_hungarian, short_side
from herdsight.utils.config import REPO_ROOT, load_config
from herdsight.utils.paths import storage_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase7_failures_iou import match_pairs  # noqa: E402
from score_baseline import cross_fit, load_preds  # noqa: E402

FARMS = ("Derval", "Jalogny", "Mauron")
TAGS = ("", "_f", "_x125", "_x15", "_FF", "_MS", "_ALL")


def crowded_mask(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) < 2:
        return np.zeros(len(boxes), bool)
    c = box_centres(boxes)
    length = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    return (d < length[:, None]).any(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--match", choices=("centre", "iou"), default="centre", help="matching rule (iou: D-60)"
    )
    args = ap.parse_args(argv)
    ev = load_config("evaluation")
    kappa, sim = float(ev.require("centre_kappa")), float(ev.require("centre_match_similarity"))
    iou_t = float(ev.require("iou_match_threshold"))
    start, stop, step = ev.require("operating_threshold_grid")
    grid = np.round(np.arange(start, stop + 1e-9, step), 4)
    sp = json.loads((REPO_ROOT / "results" / "splits.json").read_text())["icaerus_v2"]
    folds = [f"fold{k}" for k in range(sp["n_folds"])]
    truth, fold_of, farm_of = {}, {}, {}
    for s, problem in iter_images(default_root(), with_metadata=False):
        fold = sp["flights"].get(f"{s.farm}/{s.flight}")
        if problem is None and s.labelled and fold in folds:
            k = f"{s.farm}/{s.flight}/{s.path.name}"
            truth[k], fold_of[k], farm_of[k] = s.boxes_xyxy, fold, s.farm
    crowd = {k: crowded_mask(b) for k, b in truth.items()}
    runs = storage_path("runs", "baselines")

    def score(preds: dict, groups: dict) -> dict | None:
        keys = sorted(k for k in truth if k in preds)
        if len(keys) < len(truth):
            return None
        fits = cross_fit(keys, groups, preds, truth, grid)
        hit = {"crowded": [0, 0], "apart": [0, 0]}
        for k in keys:
            keep = preds[k][1] >= fits[groups[k]]["threshold"]
            found = np.zeros(len(truth[k]), bool)
            if args.match == "iou":
                found[match_pairs(preds[k][0][keep], truth[k], iou_t)[:, 1]] = True
            else:
                m = match_hungarian(
                    box_centres(preds[k][0][keep]),
                    box_centres(truth[k]),
                    np.maximum(short_side(truth[k]), 1.0),
                    kappa,
                    sim,
                )
                found[m.pairs[:, 1]] = True
            for name, mask in (("crowded", crowd[k]), ("apart", ~crowd[k])):
                hit[name][0] += int(found[mask].sum())
                hit[name][1] += int(mask.sum())
        return {
            "thresholds": {g: f["threshold"] for g, f in fits.items()},
            **{f"{n}_recall": round(h[0] / max(h[1], 1), 4) for n, h in hit.items()},
            **{f"{n}_animals": h[1] for n, h in hit.items()},
        }

    def seconds(paths: list[Path]) -> float | None:
        s = [
            json.loads(line)["seconds"]
            for p in paths
            if p.exists()
            for line in p.read_text(encoding="utf-8").splitlines()
        ]
        return round(statistics.median(s), 2) if s else None

    out = {
        "note": __doc__.split("\n\n")[1].replace("\n", " "),
        "match": args.match,
        "cv": {},
        "lofo": {},
    }
    for tag in TAGS:
        name = f"dfine_ref{tag}"
        preds = {}
        for f in folds:
            preds |= load_preds(runs / name / f"{f}.jsonl")
        r = score(preds, fold_of)
        if r:
            r["median_seconds_per_photo"] = seconds([runs / name / f"{f}.jsonl" for f in folds])
            out["cv"][tag.strip("_") or "normal"] = r
        for prefix in ("dfine_g6ref", "dfine_g6ref_s1"):
            preds, paths = {}, []
            for farm in FARMS:
                for f in folds:
                    p = runs / f"{prefix}{tag}_{farm}" / f"{f}.jsonl"
                    part = load_preds(p)
                    preds |= {k: v for k, v in part.items() if farm_of.get(k) == farm}
                    paths.append(p)
            r = score(preds, farm_of)
            if r:
                r["median_seconds_per_photo"] = seconds(paths)
                out["lofo"][f"{prefix.removeprefix('dfine_')}/{tag.strip('_') or 'normal'}"] = r
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
