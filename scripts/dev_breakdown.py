"""Breakdown of the development results for the README (D-61).

Usage: python scripts/dev_breakdown.py

Uses stored predictions and results only; nothing is trained, tuned or scored on the test farm.
* photos by number of cattle, development farms and test farm (results/data/icaerus_images.csv);
* count error per photo in those bands, cross-validation (dfine_ref, thresholds as recorded in
  results/phase2/g6_lofo.json);
* share found on the farms that were in training and on Derval, which has one survey day and so is
  never in training for the model that scores it (centre rule and IoU 0.5), official
  cross-validation and leave-one-farm-out (dfine_g6ref_<farm>);
* marks on photos with no cattle, per photo and added up over each flight;
* the flight count error of the 20 checked flights: 95% intervals (bootstrap over flights) for each
  method and for the paired difference between image alignment and the final method.
Writes results/phase2/dev_breakdown.json. Public data, not a field result.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from herdsight.data.icaerus import default_root, iter_images
from herdsight.utils.config import REPO_ROOT, load_config
from herdsight.utils.paths import storage_path

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase7_failures_iou import centre_found, match_pairs  # noqa: E402
from score_baseline import load_preds  # noqa: E402

RES = REPO_ROOT / "results"
BANDS = ("0", "1-4", "5-19", "20+")
FARMS = ("Derval", "Jalogny", "Mauron")


def band(n: int) -> str:
    return "0" if n == 0 else "1-4" if n < 5 else "5-19" if n < 20 else "20+"


def photos_by_band(test_farm: str) -> dict:
    out: dict = {"development": Counter(), "test": Counter()}
    with (RES / "data" / "icaerus_images.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r["problem"]:
                part = "test" if r["farm"] == test_farm else "development"
                out[part][band(int(r["n_boxes"] or 0))] += 1
    return {p: {b: c[b] for b in BANDS} for p, c in out.items()}


def flight_errors(n_boot: int, seed: int) -> dict:
    truth = json.loads((RES / "phase3" / "dfine_ref_s3_v20.json").read_text())["flights"]
    ranges = json.loads((RES / "phase3" / "ranges_real_dfine_ref.json").read_text())
    final = {f["flight"]: f for f in ranges["methods"]["greedy_fixed"]["flights"]}
    keys = sorted(k for k in truth if k in final)
    err = {
        m: np.array([abs(truth[k]["relative_error"][m]) for k in keys])
        for m in ("naive", "geotag", "registration")
    }
    err["final"] = np.array([abs(final[k]["count"] / final[k]["truth"] - 1) for k in keys])
    idx = np.random.default_rng(seed).integers(0, len(keys), (n_boot, len(keys)))

    def summary(v: np.ndarray) -> dict:
        lo, hi = np.quantile(v[idx].mean(1), [0.025, 0.975])
        return {"mean": round(float(v.mean()), 4), "ci95": [round(float(x), 4) for x in (lo, hi)]}

    return {
        "flights": len(keys),
        "resamples": n_boot,
        "methods": {m: summary(v) for m, v in err.items()},
        "final_minus_registration": summary(err["final"] - err["registration"]),
        "per_flight": {k: {"truth": final[k]["truth"], "counted": final[k]["count"]} for k in keys},
    }


def main() -> int:
    ev = load_config("evaluation")
    kappa, sim = float(ev.require("centre_kappa")), float(ev.require("centre_match_similarity"))
    iou_t = float(ev.require("iou_match_threshold"))
    sp = json.loads((RES / "splits.json").read_text())["icaerus_v2"]
    folds = [f"fold{k}" for k in range(sp["n_folds"])]
    g6 = json.loads((RES / "phase2" / "g6_lofo.json").read_text())
    thr_cv, thr_lofo = g6["operating_thresholds_reference"], g6["operating_thresholds_lofo"]
    truth, fold_of, farm_of, flight_of = {}, {}, {}, {}
    for s, problem in iter_images(default_root(), with_metadata=False):
        fold = sp["flights"].get(f"{s.farm}/{s.flight}")
        if problem is None and s.labelled and fold in folds:
            k = f"{s.farm}/{s.flight}/{s.path.name}"
            truth[k] = np.asarray(s.boxes_xyxy, float).reshape(-1, 4)
            fold_of[k], farm_of[k], flight_of[k] = fold, s.farm, f"{s.farm}/{s.flight}"
    runs = storage_path("runs", "baselines")
    cv: dict = {}
    for f in folds:
        cv |= load_preds(runs / "dfine_ref" / f"{f}.jsonl")
    lofo: dict = {}
    for farm in FARMS:
        for f in folds:
            part = load_preds(runs / f"dfine_g6ref_{farm}" / f"{f}.jsonl")
            lofo |= {k: v for k, v in part.items() if farm_of.get(k) == farm}
    out: dict = {
        "note": "Development results from stored predictions; public data, not field results.",
        "photos_by_cattle": photos_by_band(sp["test_farm"]),
    }
    for name, preds, thr in (
        ("cross_validation", cv, lambda k: thr_cv[fold_of[k]]),
        ("leave_one_farm_out", lofo, lambda k: thr_lofo[farm_of[k]]),
    ):
        if missing := [k for k in truth if k not in preds]:
            print(f"{name}: {len(missing)} photos without predictions", file=sys.stderr)
            return 1
        found: dict = defaultdict(lambda: [0, 0, 0])  # centre, IoU, animals
        errors: dict = defaultdict(list)
        empty: dict = defaultdict(lambda: [0, 0, 0])  # photos, photos with a mark, marks
        for k, t in truth.items():
            b, sc = preds[k]
            kept = b[sc >= thr(k)]
            errors[band(len(t))].append(abs(len(kept) - len(t)))
            if len(t):
                c, _ = centre_found(kept, t, kappa, sim)
                group = "Derval" if farm_of[k] == "Derval" else "other farms"
                for g in (group, "all"):
                    row = found[g]
                    row[0] += int(c.sum())
                    row[1] += len(match_pairs(kept, t, iou_t))
                    row[2] += len(t)
            else:
                e = empty[flight_of[k]]
                e[0] += 1
                e[1] += int(len(kept) > 0)
                e[2] += len(kept)
        flights = {
            f: {"empty_photos": v[0], "photos_with_marks": v[1], "marks": v[2]}
            for f, v in sorted(empty.items())
        }
        marks = np.array([v["marks"] for v in flights.values()])
        with_cattle = errors["1-4"] + errors["5-19"] + errors["20+"]
        everything = with_cattle + errors["0"]
        out[name] = {
            "found": {
                g: {
                    "centre": round(v[0] / v[2], 4),
                    "iou": round(v[1] / v[2], 4),
                    "animals": v[2],
                }
                for g, v in found.items()
            },
            "count_mae": {
                "all_photos": round(float(np.mean(everything)), 4),
                "photos_with_cattle": round(float(np.mean(with_cattle)), 4),
                **{b: round(float(np.mean(errors[b])), 4) for b in BANDS},
            },
            "empty_photos": {
                "photos": sum(v["empty_photos"] for v in flights.values()),
                "photos_with_marks": sum(v["photos_with_marks"] for v in flights.values()),
                "marks": int(marks.sum()),
                "marks_per_photo": round(
                    float(marks.sum() / sum(v["empty_photos"] for v in flights.values())), 4
                ),
                "flights": len(flights),
                "marks_per_flight_median": float(np.median(marks)),
                "marks_per_flight_max": int(marks.max()),
                "flights_with_none": int((marks == 0).sum()),
                "by_flight": flights,
            },
        }
    out["flight_count_error"] = flight_errors(5000, int(ev.require("bootstrap_seed")))
    dest = RES / "phase2" / "dev_breakdown.json"
    dest.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
