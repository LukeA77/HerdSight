"""Post-test analysis: the test-farm misses and wrong marks under IoU matching (D-60).

Usage: python scripts/phase7_failures_iou.py

Reads the stored home-base predictions of the single Phase 7 run
($HERDSIGHT_STORAGE/runs/phase7/home_base.jsonl) at the threshold recorded with it
(results/phase7/test_farm.json); nothing is predicted, tuned or scored again, and no target changes.
scripts/phase7_failures.py broke the same predictions down under the centre rule, where a box that
fits the animal but sits slightly off its labelled centre counts as a miss and a wrong mark. Here:
* each labelled animal is found (IoU match, one mark per animal; with or without passing the centre
  rule), below the cut-off (a box fits it but scored below the threshold; one box per animal), or
  not found. The scores of the below-cut-off boxes are summarised, because the detector emits many
  very low-scoring boxes;
* each wrong mark is a duplicate (overlaps a found animal), badly placed (overlaps a missed one) or
  away from any labelled animal, with the same overlaps as scripts/failure_review.py;
* both are broken down by crowding (another animal within one body length), photo edge, animals in
  the photo, size and flight, with the share found under both rules;
* each animal is also put on green or bare ground (mud, straw, concrete) by the colour of the ground
  around its box, with no labels from the detector (`green_share`). This split was chosen after
  looking at the errors, so it is exploratory; it is repeated at two other cut-offs. The same colour
  rule is applied to the cross-validation farms (dfine_ref, each fold's fitted threshold), to see
  how much bare ground the detector was trained on;
* the centre offsets of found animals are summarised per flight (a constant offset would point at
  the labels or the alignment rather than the detector);
* the crowding result is repeated at IoU 0.3 and 0.7, so nothing rests on the choice of 0.5.
Writes results/phase7/test_farm_failures_iou.json. Public data, not a field result.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from herdsight.data.icaerus import default_root, iter_images
from herdsight.data.splits import FlightStats
from herdsight.evaluate.centre_match import box_centres, match_hungarian, short_side
from herdsight.evaluate.upright_ap import iou_matrix
from herdsight.utils.config import REPO_ROOT, load_config
from herdsight.utils.paths import storage_path

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from failure_review import DUP_IOU, NEAR_IOU  # noqa: E402
from score_baseline import cross_fit, load_preds  # noqa: E402

EDGE_PX = 2  # as scripts/failure_review.py
SWEEP = (0.3, 0.5, 0.7)
GREEN_A = 124  # a pixel is green when its Lab a* is below this (128 is neutral)
GREEN_MIN = 0.5  # ground counts as green when at least this share of it is; SWEEP checks others
OUTCOMES = ("found", "found_centre_off", "below_cutoff", "not_found")


def match_pairs(pred: NDArray, true: NDArray, t: float) -> NDArray[np.int64]:
    """One-to-one IoU pairs (prediction index, truth index), best total overlap, IoU at least t."""
    m = iou_matrix(pred, true)
    if m.size == 0:
        return np.zeros((0, 2), np.int64)
    w = np.where(m >= t, m, 0.0)
    r, c = linear_sum_assignment(w, maximize=True)
    ok = w[r, c] >= t
    return np.column_stack([r[ok], c[ok]]).astype(np.int64)


def animal_outcomes(
    kept: NDArray, low: NDArray, low_score: NDArray, true: NDArray, centre_ok: NDArray, t: float
) -> tuple[list[str], NDArray, NDArray]:
    """Outcome of each animal, whether each kept mark matched, and the below-cut-off scores."""
    pairs = match_pairs(kept, true, t)
    hit = np.zeros(len(kept), bool)
    hit[pairs[:, 0]] = True
    out = ["not_found"] * len(true)
    found = np.zeros(len(true), bool)
    found[pairs[:, 1]] = True
    for j in np.nonzero(found)[0]:
        out[j] = "found" if centre_ok[j] else "found_centre_off"
    left = np.nonzero(~found)[0]
    score = np.full(len(true), np.nan)
    for i, j in match_pairs(low, true[left], t):
        out[left[j]] = "below_cutoff"
        score[left[j]] = low_score[i]
    return out, hit, score


def mark_kinds(kept: NDArray, hit: NDArray, true: NDArray, found: NDArray) -> list[str]:
    """Kind of each wrong mark, in order."""
    kinds = []
    m = iou_matrix(kept, true)
    dup = iou_matrix(kept, kept[hit])
    for i in np.nonzero(~hit)[0]:
        if dup.shape[1] and dup[i].max() >= DUP_IOU:
            kinds.append("duplicate")
        elif (~found).any() and m[i, ~found].max() >= NEAR_IOU:
            kinds.append("badly_placed")
        else:
            kinds.append("away_from_cattle")
    return kinds


def centre_found(kept: NDArray, true: NDArray, kappa: float, sim: float) -> tuple[NDArray, NDArray]:
    """Centre-rule flags for animals and marks (the matching used for the targets)."""
    f, h = np.zeros(len(true), bool), np.zeros(len(kept), bool)
    if len(true) and len(kept):
        m = match_hungarian(
            box_centres(kept), box_centres(true), np.maximum(short_side(true), 1.0), kappa, sim
        )
        f[m.pairs[:, 1]], h[m.pairs[:, 0]] = True, True
    return f, h


def crowded_mask(true: NDArray) -> NDArray:
    """Another labelled animal's centre within one body length (as scripts/phase7_failures.py)."""
    if len(true) < 2:
        return np.zeros(len(true), bool)
    c = box_centres(true)
    ln = np.maximum(true[:, 2] - true[:, 0], true[:, 3] - true[:, 1])
    d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    return (d < ln[:, None]).any(1)


def green_share(img: NDArray, true: NDArray) -> NDArray:
    """Share of green pixels in the ground around each animal (half a body length each side of its
    box, leaving out every labelled box)."""
    if not len(true):
        return np.zeros(0)
    a_star = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1]
    h, w = a_star.shape
    cow = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in true:
        cow[max(0, int(y0)) : int(y1) + 1, max(0, int(x0)) : int(x1) + 1] = True
    out = np.full(len(true), np.nan)
    for j, (x0, y0, x1, y1) in enumerate(true):
        r = max(x1 - x0, y1 - y0) / 2
        sl = np.s_[max(0, int(y0 - r)) : int(y1 + r), max(0, int(x0 - r)) : int(x1 + r)]
        px = a_star[sl][~cow[sl]]
        if len(px):
            out[j] = float((px < GREEN_A).mean())
    return out


def training_farms(iou_t: float) -> dict:
    """Green and bare ground on the cross-validation farms, share found under IoU (dfine_ref)."""
    ev = load_config("evaluation")
    start, stop, step = ev.require("operating_threshold_grid")
    grid = np.round(np.arange(start, stop + 1e-9, step), 4)
    sp = json.loads((REPO_ROOT / "results" / "splits.json").read_text())["icaerus_v2"]
    folds = [f"fold{k}" for k in range(sp["n_folds"])]
    preds: dict = {}
    for f in folds:
        preds |= load_preds(storage_path("runs", "baselines", "dfine_ref") / f"{f}.jsonl")
    truth, fold_of, path_of = {}, {}, {}
    for s, problem in iter_images(default_root(), with_metadata=False):
        k = f"{s.farm}/{s.flight}/{s.path.name}"
        fold = sp["flights"].get(f"{s.farm}/{s.flight}")
        if problem is None and s.labelled and fold in folds and k in preds:
            truth[k], fold_of[k] = np.asarray(s.boxes_xyxy, float).reshape(-1, 4), fold
            path_of[k] = s.path
    fits = cross_fit(sorted(truth), fold_of, preds, truth, grid)
    rows: list[tuple[str, float, bool]] = []
    for k, t in sorted(truth.items()):
        if not len(t):
            continue
        b, sc = preds[k]
        kept = b[sc >= fits[fold_of[k]]["threshold"]]
        f = np.zeros(len(t), bool)
        f[match_pairs(kept, t, iou_t)[:, 1]] = True
        g = green_share(cv2.imread(str(path_of[k])), t)
        rows += [(k.split("/")[0], float(x), bool(y)) for x, y in zip(g, f, strict=True)]
    farm = np.array([r[0] for r in rows])
    green = np.array([r[1] for r in rows]) >= GREEN_MIN
    found = np.array([r[2] for r in rows])
    out = {}
    for name in ["all", *sorted(set(farm.tolist()))]:
        m = np.ones(len(rows), bool) if name == "all" else farm == name
        out[name] = {
            g: {
                "animals": int((m & x).sum()),
                "found_iou": round(float(found[m & x].mean()), 4) if (m & x).any() else None,
            }
            for g, x in (("green", green), ("bare", ~green))
        }
    return out


def main() -> int:
    res = json.loads((REPO_ROOT / "results" / "phase7" / "test_farm.json").read_text())
    thr = float(res["calibration"]["home_base"]["threshold"])
    ev = load_config("evaluation")
    kappa, sim = float(ev.require("centre_kappa")), float(ev.require("centre_match_similarity"))
    iou_t = float(ev.require("iou_match_threshold"))
    preds = load_preds(storage_path("runs", "phase7") / "home_base.jsonl")
    animals: list[dict] = []
    marks: list[dict] = []
    offsets: dict[str, list] = {}
    sweep = {t: {True: [0, 0], False: [0, 0]} for t in SWEEP}
    photos: Counter = Counter()
    near_wrong, near_wrong_iou = 0, 0
    for s, problem in iter_images(default_root(), with_metadata=False):
        k = f"{s.farm}/{s.flight}/{s.path.name}"
        if s.farm != res["test_farm"] or problem is not None or k not in preds:
            continue
        photos[s.flight] += 1
        img = cv2.imread(str(s.path))
        h, w = img.shape[:2]
        t = np.asarray(s.boxes_xyxy, float).reshape(-1, 4)
        b, sc = preds[k]
        keep = sc >= thr
        kept = b[keep]
        c_ok, c_hit = centre_found(kept, t, kappa, sim)
        out, hit, low_score = animal_outcomes(kept, b[~keep], sc[~keep], t, c_ok, iou_t)
        found = np.array([o.startswith("found") for o in out], bool)
        cr = crowded_mask(t)
        green = green_share(img, t)
        ln = np.maximum(t[:, 2] - t[:, 0], t[:, 3] - t[:, 1])
        tc, kc = box_centres(t), box_centres(kept)
        edge = (t[:, :2] <= EDGE_PX).any(1) | (t[:, 2:] >= np.array([w, h]) - EDGE_PX).any(1)
        near = np.array([bool((np.hypot(*(tc - p).T) < ln).any()) for p in kc], bool)
        for j in range(len(t)):
            animals.append(
                {
                    "outcome": out[j],
                    "found": bool(found[j]),
                    "centre": bool(c_ok[j]),
                    "crowded": bool(cr[j]),
                    "green": float(green[j]),
                    "edge": bool(edge[j]),
                    "length": float(ln[j]),
                    "in_photo": len(t),
                    "flight": s.flight,
                    "group": FlightStats(s.farm, s.flight, 0, 0).group,
                    "low_score": float(low_score[j]),
                }
            )
        for i, kind in zip(np.nonzero(~hit)[0], mark_kinds(kept, hit, t, found), strict=True):
            marks.append(
                {
                    "kind": kind,
                    "near": bool(near[i]),
                    "flight": s.flight,
                    "image": k,
                    "box": [round(float(v), 1) for v in kept[i]],
                    "score": round(float(sc[keep][i]), 3),
                    "centre_hit": bool(c_hit[i]),
                    "edge": bool(
                        (kept[i, :2] <= EDGE_PX).any()
                        or (kept[i, 2:] >= np.array([w, h]) - EDGE_PX).any()
                    ),
                }
            )
        for i, j in match_pairs(kept, t, iou_t):
            offsets.setdefault(s.flight, []).append(
                (kc[i] - tc[j]) / max(float(short_side(t[j : j + 1])[0]), 1.0)
            )
        for th in SWEEP:
            f = np.zeros(len(t), bool)
            f[match_pairs(kept, t, th)[:, 1]] = True
            for c in (True, False):
                sweep[th][c][0] += int(f[cr == c].sum())
                sweep[th][c][1] += int((cr == c).sum())
        near_wrong += int((~c_hit & near).sum())
        near_wrong_iou += int((~c_hit & near & hit).sum())

    a = {key: np.array([r[key] for r in animals]) for key in animals[0]}
    gr = a["green"] >= GREEN_MIN
    cuts = np.quantile(a["length"], [1 / 3, 2 / 3])

    def share(mask: NDArray) -> dict:
        o = a["outcome"][mask]
        return {
            "animals": int(mask.sum()),
            "found_iou": round(float(a["found"][mask].mean()), 4) if mask.any() else None,
            "found_centre": round(float(a["centre"][mask].mean()), 4) if mask.any() else None,
            "outcomes": {k: int((o == k).sum()) for k in OUTCOMES},
        }

    def flight(f: str) -> dict:
        m = a["flight"] == f
        off = np.array(offsets.get(f, np.zeros((0, 2))))
        return {
            "photos": photos[f],
            "group": str(a["group"][m][0]),
            **share(m),
            "crowded": share(m & a["crowded"]),
            "apart": share(m & ~a["crowded"]),
            "green_ground": share(m & gr),
            "bare_ground": share(m & ~gr),
            "wrong_marks": sum(x["flight"] == f for x in marks),
            "centre_offset_over_short_side": {
                "mean_xy": [round(float(v), 3) for v in off.mean(0)],
                "median_distance": round(float(np.median(np.hypot(*off.T))), 3),
            }
            if len(off)
            else None,
        }

    low = a["low_score"][a["outcome"] == "below_cutoff"]
    out_d = {
        "note": (
            "Post-test analysis of the single Phase 7 run's stored predictions under IoU matching; "
            "nothing re-run, tuned or scored again, no target changed. Public data, not a field "
            "result."
        ),
        "threshold": thr,
        "iou": iou_t,
        "all": share(np.ones(len(animals), bool)),
        "centre_found_but_not_iou": int((a["centre"] & ~a["found"]).sum()),
        "by_crowding": {"crowded": share(a["crowded"]), "apart": share(~a["crowded"])},
        "by_ground": {
            "rule": f"green when at least {GREEN_MIN:.0%} of the ground around the animal has Lab "
            f"a* below {GREEN_A}; chosen after looking at the errors (exploratory)",
            "green": share(gr),
            "bare": share(~gr),
            "green_crowded": share(gr & a["crowded"]),
            "green_apart": share(gr & ~a["crowded"]),
            "bare_crowded": share(~gr & a["crowded"]),
            "bare_apart": share(~gr & ~a["crowded"]),
            "at_other_cut_offs": {
                str(c): {
                    "green_found_iou": share(a["green"] >= c)["found_iou"],
                    "bare_found_iou": share(a["green"] < c)["found_iou"],
                    "bare_animals": int((a["green"] < c).sum()),
                }
                for c in SWEEP
            },
            "cross_validation_farms": training_farms(iou_t),
        },
        "by_edge": {"edge": share(a["edge"]), "inside": share(~a["edge"])},
        "by_length_px": {
            "cut_points_px": [round(float(x), 1) for x in cuts],
            "small": share(a["length"] < cuts[0]),
            "middle": share((a["length"] >= cuts[0]) & (a["length"] < cuts[1])),
            "large": share(a["length"] >= cuts[1]),
        },
        "by_animals_in_photo": {
            "1-4": share(a["in_photo"] < 5),
            "5-19": share((a["in_photo"] >= 5) & (a["in_photo"] < 20)),
            "20+": share(a["in_photo"] >= 20),
        },
        "by_flight": {f: flight(f) for f in sorted(set(a["flight"].tolist()))},
        "crowding_at_other_iou": {
            str(th): {
                "crowded_found": round(v[True][0] / v[True][1], 4),
                "apart_found": round(v[False][0] / v[False][1], 4),
            }
            for th, v in sweep.items()
        },
        "below_cutoff_scores": {
            "n": int(low.size),
            "quartiles": [round(float(x), 3) for x in np.quantile(low, [0.25, 0.5, 0.75])],
            **{f"at_least_{v}": int((low >= v).sum()) for v in (0.5, 0.3, 0.1)},
        },
        "wrong_marks": {
            "total": len(marks),
            "by_kind": dict(Counter(m["kind"] for m in marks)),
            "within_a_body_length": sum(m["near"] for m in marks),
            "further_away": sum(not m["near"] for m in marks),
            "further_away_at_photo_edge": sum(not m["near"] and m["edge"] for m in marks),
            "centre_rule_accepts": sum(m["centre_hit"] for m in marks),
        },
        "centre_rule_wrong_marks": {
            "within_a_body_length": near_wrong,
            "of_those_an_iou_match": near_wrong_iou,
        },
        "away_marks": [
            {k: m[k] for k in ("image", "box", "score", "edge")} for m in marks if not m["near"]
        ],
    }
    dest = REPO_ROOT / "results" / "phase7" / "test_farm_failures_iou.json"
    dest.write_text(json.dumps(out_d, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out_d.items() if k != "away_marks"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
