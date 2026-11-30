"""Figures and headline numbers for the README, drawn only from results/ and simulator outputs.

Usage:
  python scripts/make_readme_figures.py [--storage D:/HerdSight-storage]

Writes SVG charts and one thermal image to docs/figures/ and the numbers they show to
results/readme_numbers.json. The thermal image and the flight path come from simulator runs kept in
HERDSIGHT_STORAGE; if those are missing, those two figures are skipped. Every figure is labelled as
public data or simulation; none is a field result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import yaml

from herdsight.utils.config import REPO_ROOT, load_config

FIG = REPO_ROOT / "docs" / "figures"
RES = REPO_ROOT / "results"
INK, MUTED, GRID = "#1f2933", "#616e7c", "#d9dee3"
BLUE, ORANGE, GREEN, RED = "#2f6fb0", "#d9822b", "#3c8d5a", "#c0392b"
FONT = "font-family='Helvetica, Arial, sans-serif'"


def load(p: str) -> dict:
    return json.loads((RES / p).read_text())


def svg(w: int, h: int, body: list[str]) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
        f"viewBox='0 0 {w} {h}' {FONT}>\n<rect width='{w}' height='{h}' fill='white'/>\n"
        + "\n".join(body)
        + "\n</svg>\n"
    )


def text(
    x: float,
    y: float,
    s: str,
    size: int = 13,
    fill: str = INK,
    anchor: str = "start",
    weight: str = "normal",
) -> str:
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{fill}' "
        f"text-anchor='{anchor}' font-weight='{weight}'>{s}</text>"
    )


def bars(
    title: str,
    note: str,
    groups: list[str],
    series: dict[str, list[float]],
    colours: list[str],
    ymax: float,
    fmt: Callable[[float], str],
    path: str,
    target: tuple[float, str] | None = None,
    ylabel: str = "",
    target_label_below: bool = False,
) -> None:
    """Grouped vertical bars. groups: labels; series: {name: [value per group]}."""
    w, h, left, top, bottom = 720, 400, 70, 70, 80
    pw, ph = w - left - 30, h - top - bottom
    body = [text(left, 30, title, 17, weight="bold"), text(left, 50, note, 12, MUTED)]
    for i in range(6):
        v = ymax * i / 5
        y = top + ph - ph * v / ymax
        body.append(
            f"<line x1='{left}' x2='{left + pw}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>"
        )
        body.append(text(left - 8, y + 4, fmt(v), 11, MUTED, "end"))
    if ylabel:
        body.append(
            f"<text transform='translate(18,{top + ph / 2}) rotate(-90)' font-size='12' "
            f"fill='{MUTED}' text-anchor='middle'>{ylabel}</text>"
        )
    gw = pw / len(groups)
    n = len(series)
    bw = min(46, gw * 0.7 / n)
    for gi, g in enumerate(groups):
        x0 = left + gi * gw + (gw - n * bw) / 2
        for si, vals in enumerate(series.values()):
            v = vals[gi]
            bh = ph * min(v, ymax) / ymax
            x = x0 + si * bw
            body.append(
                f"<rect x='{x:.1f}' y='{top + ph - bh:.1f}' width='{bw - 4:.1f}' "
                f"height='{bh:.1f}' fill='{colours[si]}' rx='2'/>"
            )
            body.append(text(x + (bw - 4) / 2, top + ph - bh - 6, fmt(v), 11, INK, "middle"))
        body.append(text(left + gi * gw + gw / 2, top + ph + 20, g, 12, INK, "middle"))
    if target is not None:
        y = top + ph - ph * target[0] / ymax
        body.append(
            f"<line x1='{left}' x2='{left + pw}' y1='{y:.1f}' y2='{y:.1f}' stroke='{RED}' "
            "stroke-dasharray='6 4' stroke-width='1.5'/>"
        )
        if target_label_below:  # in the legend row, clear of the value labels
            body.append(text(left + pw, h - 20, f"- - {target[1]}", 12, RED, "end"))
        else:
            body.append(text(left + pw, y - 6, target[1], 11, RED, "end"))
    lx = left
    for si, name in enumerate(series):
        body.append(
            f"<rect x='{lx}' y='{h - 30}' width='12' height='12' fill='{colours[si]}' rx='2'/>"
        )
        body.append(text(lx + 18, h - 20, name, 12))
        lx += 30 + 7.5 * len(name)
    (FIG / path).write_text(svg(w, h, body), encoding="utf-8")


def detector_figure(nums: dict) -> None:
    d = load("phase2/dev_breakdown.json")
    cv, lofo = d["cross_validation"], d["leave_one_farm_out"]
    parts = [cv["found"]["other farms"], lofo["found"]["other farms"], lofo["found"]["Derval"]]
    nums["dev_found_known_farms"] = round(parts[0]["centre"], 3)
    nums["dev_found_same_farms_left_out"] = round(parts[1]["centre"], 3)
    nums["dev_found_derval_cv"] = round(cv["found"]["Derval"]["centre"], 3)
    nums["dev_found_derval_lofo"] = round(parts[2]["centre"], 3)
    nums["dev_found_derval_lofo_iou"] = round(parts[2]["iou"], 3)
    nums["detector_recall_known_farms"] = round(cv["found"]["all"]["centre"], 3)
    nums["detector_recall_unseen_farms"] = round(lofo["found"]["all"]["centre"], 3)
    bars(
        "Share of cattle found by the detector",
        "Development farms, predictions on photos not trained on. Public data, not a field result.",
        [
            "Jalogny and Mauron, trained on",
            "Jalogny and Mauron, left out",
            "Derval, left out",
        ],
        {"Centre rule": [x["centre"] for x in parts], "IoU 0.5": [x["iou"] for x in parts]},
        [ORANGE, BLUE],
        1.0,
        lambda v: f"{v:.0%}",
        "detector_recall.svg",
    )


def hbars(
    title: str,
    note: str,
    rows: list[tuple[str, float, tuple | list | None, str]],
    path: str,
    fmt: Callable[[float], str],
    xmax: float = 1.0,
    left: int = 250,
    legend: list[tuple[str, str]] | None = None,
) -> None:
    """Horizontal bars: (label, value, 95% range or None, colour)."""
    w, top, row = 720, 74, 38
    pw = w - left - 80
    h = top + row * len(rows) + (46 if legend else 30)
    body = [text(20, 28, title, 17, weight="bold"), text(20, 48, note, 12, MUTED)]
    for i in range(6):
        gx = left + pw * i / 5
        body.append(
            f"<line x1='{gx:.1f}' x2='{gx:.1f}' y1='{top - 6}' y2='{top + row * len(rows) - 6}' "
            f"stroke='{GRID}'/>"
        )
        body.append(text(gx, top + row * len(rows) + 10, fmt(xmax * i / 5), 11, MUTED, "middle"))
    for i, (label, v, ci, col) in enumerate(rows):
        y = top + i * row
        bw = pw * min(v, xmax) / xmax
        body.append(text(left - 12, y + 16, label, 12, INK, "end"))
        body.append(f"<rect x='{left}' y='{y}' width='{bw:.1f}' height='24' fill='{col}' rx='2'/>")
        end = bw
        if ci:
            a, b = (pw * min(c, xmax) / xmax for c in ci)
            body.append(
                f"<path d='M{left + a:.1f} {y + 12}H{left + b:.1f}' stroke='{INK}' "
                "stroke-width='1.5'/>"
            )
            end = max(bw, b)
        body.append(text(left + end + 8, y + 16, fmt(v), 12, INK, weight="bold"))
    lx = left
    for name, col in legend or []:
        body.append(f"<rect x='{lx}' y='{h - 22}' width='12' height='12' fill='{col}'/>")
        body.append(text(lx + 18, h - 12, name, 12))
        lx += 40 + int(6.8 * len(name))
    (FIG / path).write_text(svg(w, h, body), encoding="utf-8")


def model_figure(nums: dict) -> None:
    """The detectors tried, in the same cross-validation."""
    ref = load("phase2/g4_comparison.json")["point"]
    ap = {
        "D-FINE S (used)": ref["dfine_ref"]["centre_ap"],
        "D-FINE M (larger)": ref["dfine_g4m"]["centre_ap"],
        "D-FINE S, heavier augmentation": load("phase2/g2_comparison.json")["point"]["dfine_g2"][
            "centre_ap"
        ],
        "RTMDet-R (rotated boxes)": load("phase2/g7_comparison.json")["point"]["rtmdet_r"][
            "centre_ap"
        ],
    }
    for k, v in ap.items():
        key = k.split(" (")[0].lower().replace(" ", "_").replace(",", "").replace("-", "_")
        nums[f"model_ap_{key}"] = round(v, 3)
    hbars(
        "Detectors compared",
        "Centre AP, same three-fold cross-validation on 1,323 photos. Public data.",
        [(k, v, None, GREEN if "used" in k else BLUE) for k, v in ap.items()],
        "models_compared.svg",
        lambda v: f"{v:.2f}",
        xmax=0.75,
    )


def speed_figure(nums: dict) -> None:
    d = load("speed/cpu_speed.json")
    for name, m in d["models"].items():
        tag = "s" if "FINE S" in name else "n"
        nums[f"speed_{tag}_file_mb"] = m["file_mb"]
        nums[f"speed_{tag}_parameters_millions"] = m["parameters_millions"]
        nums[f"speed_{tag}_ms_per_tile"] = m["ms_per_tile"]["8"]
    nums["speed_photo_seconds"] = {k: v["seconds"] for k, v in d["whole_photo"].items()}
    nums["speed_photo_tiles"] = {k: v["tiles"] for k, v in d["whole_photo"].items()}
    v = d["int8"]["variants"]
    nums["int8"] = {
        k: {
            m: x[m]
            for m in (
                "file_mb",
                "ms_per_tile_8_threads",
                "recall",
                "precision_on_tiles_with_animals",
            )
        }
        for k, x in v.items()
    }
    nums["int8_precision_drop"] = round(
        v["fp32"]["precision_on_tiles_with_animals"]
        - v["int8_conv_matmul"]["precision_on_tiles_with_animals"],
        3,
    )
    nums["detector_threshold"] = load("phase7/test_farm.json")["calibration"]["home_base"][
        "threshold"
    ]
    nums["int8_size_saving"] = round(1 - v["int8_conv_matmul"]["file_mb"] / v["fp32"]["file_mb"], 2)
    names = {
        "fp32": "FP32",
        "int8_conv": "INT8 conv",
        "int8_conv_matmul": "INT8 conv + matmul",
        "int8_dynamic": "INT8 dynamic",
    }
    w, h, top = 720, 260, 92
    body = [
        text(20, 28, "INT8 against FP32 on a laptop CPU (D-FINE S)", 17, weight="bold"),
        text(
            20,
            48,
            "Cross-validation fold 0, threshold 0.80. Ryzen 7 5700U. Public data.",
            12,
            MUTED,
        ),
    ]
    panels = (
        ("Recall", "recall", 1.0, lambda q: f"{q:.0%}"),
        ("Milliseconds per tile", "ms_per_tile_8_threads", 340, lambda q: f"{q:.0f}"),
        ("File size (MB)", "file_mb", 48, lambda q: f"{q:.0f}"),
    )
    for pi, (title, key, top_v, fmt) in enumerate(panels):
        x0, pw = 160 + pi * 188, 150
        body.append(text(x0, 78, title, 12, INK, weight="bold"))
        for i, (k, label) in enumerate(names.items()):
            y = top + i * 36
            if pi == 0:
                body.append(text(x0 - 10, y + 16, label, 12, INK, "end"))
            bw = pw * v[k][key] / top_v * 0.78
            body.append(
                f"<rect x='{x0}' y='{y}' width='{bw:.1f}' height='22' "
                f"fill='{GREEN if k == 'fp32' else BLUE}' rx='2'/>"
            )
            body.append(text(x0 + bw + 6, y + 16, fmt(v[k][key]), 12, INK))
    (FIG / "int8.svg").write_text(svg(w, h, body), encoding="utf-8")


def derval_figure(nums: dict) -> None:
    d = load("phase2/derval_study.json")
    a, b = d["by_look"]["Derval"], d["by_look"]["Jalogny and Mauron"]
    nums["derval_study"] = {
        "tests": {k.replace(" ", "_"): v["found"] for k, v in d["tests"].items()},
        "changes": {k.replace(" ", "_"): v["change_in_found"] for k, v in d["tests"].items()},
        "derval": {k: v["found"] for k, v in a.items() if v["found"] is not None},
        "others": {k: v["found"] for k, v in b.items() if v["found"] is not None},
        "share_two_or_three": round(a["two or three"]["animals"] / a["all"]["animals"], 3),
        "share_two_or_three_others": round(b["two or three"]["animals"] / b["all"]["animals"], 3),
    }
    keys = ["none of the three", "one of the three", "two or three"]
    bars(
        "Derval: dark coat, shade and touching, counted together",
        "Share found (IoU 0.5) by models that never trained on the farm. Public data.",
        ["None of the three", "One", "Two or three"],
        {
            "Jalogny and Mauron": [b[k]["found"] or 0 for k in keys],
            "Derval": [a[k]["found"] or 0 for k in keys],
        },
        [BLUE, ORANGE],
        1.0,
        lambda v: f"{v:.0%}",
        "derval.svg",
    )


def annotation_numbers(nums: dict) -> None:
    """Counts of the manual labelling and review work, from the results files."""
    f = load("data/s3_truth.json")["flights"]
    sam = load("phase2/c6_sam_labels.json")["eye_check_result"]
    nums["annotation"] = {
        "link_questions": sum(v["tasks"] for v in f.values()),
        "link_flights": len(f),
        "relabelled_cows": load("data/kappa_fit.json")["n_answers"],
        "outline_checks": sam["n"],
        "outline_checks_good": sam["good"],
    }


def empty_photo_figure(nums: dict) -> None:
    """False marks on photos with no cattle, added up over each development flight."""
    d = load("phase2/dev_breakdown.json")
    cv, lofo = (d[k]["empty_photos"] for k in ("cross_validation", "leave_one_farm_out"))
    nums["dev_empty_marks_per_photo"] = round(cv["marks_per_photo"], 3)
    nums["dev_empty_marks_per_photo_unseen"] = round(lofo["marks_per_photo"], 3)
    nums["dev_empty_flight_max_unseen"] = lofo["marks_per_flight_max"]
    nums["dev_empty_flights_with_none_unseen"] = lofo["flights_with_none"]
    nums["dev_empty_photos"] = cv["photos"]
    w, h, left, top, pw, ph = 720, 330, 60, 76, 630, 190
    flights = sorted(
        lofo["by_flight"], key=lambda f: (f.split("/")[0], -lofo["by_flight"][f]["marks"])
    )
    ymax = 100
    body = [
        text(20, 28, "False marks on photos with no cattle, per flight", 17, weight="bold"),
        text(
            20,
            48,
            "Each pair of bars is one flight. Marks are before matching between photos. "
            "Public data.",
            12,
            MUTED,
        ),
    ]
    for v in range(0, ymax + 1, 20):
        y = top + ph - ph * v / ymax
        body.append(
            f"<line x1='{left}' x2='{left + pw}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>"
        )
        body.append(text(left - 8, y + 4, str(v), 11, MUTED, "end"))
    step = pw / len(flights)
    for i, f in enumerate(flights):
        for si, (part, col) in enumerate(((cv, BLUE), (lofo, ORANGE))):
            bh = ph * part["by_flight"][f]["marks"] / ymax
            body.append(
                f"<rect x='{left + i * step + 4 + si * 11:.1f}' y='{top + ph - bh:.1f}' "
                f"width='10' height='{bh:.1f}' fill='{col}'/>"
            )
    names = [f.split("/")[0] for f in flights]
    for farm in dict.fromkeys(names):
        a, n = names.index(farm), names.count(farm)
        x0, x1 = left + a * step + 4, left + (a + n) * step - 4
        body.append(
            f"<line x1='{x0:.1f}' x2='{x1:.1f}' y1='{top + ph + 8}' y2='{top + ph + 8}' "
            f"stroke='{MUTED}'/>"
        )
        body.append(text((x0 + x1) / 2, top + ph + 24, farm, 12, INK, "middle"))
    for lx, name, col in (
        (left, "Farm in training (Derval never is)", BLUE),
        (left + 250, "Farm left out of training", ORANGE),
    ):
        body.append(f"<rect x='{lx}' y='{h - 24}' width='12' height='12' fill='{col}'/>")
        body.append(text(lx + 18, h - 14, name, 12))
    (FIG / "empty_photo_marks.svg").write_text(svg(w, h, body), encoding="utf-8")


def photo_mix_figure(nums: dict) -> None:
    """Cattle per photo: the development farms against the test farm."""
    d = load("phase2/dev_breakdown.json")
    mix = d["photos_by_cattle"]
    bands = {"0": "None", "1-4": "1 to 4", "5-19": "5 to 19", "20+": "20 or more"}
    share = {p: [c[b] / sum(c.values()) for b in bands] for p, c in mix.items()}
    nums["dev_photos_empty"] = mix["development"]["0"]
    nums["dev_photos"] = sum(mix["development"].values())
    nums["dev_photos_empty_share"] = round(share["development"][0], 3)
    mae = d["cross_validation"]["count_mae"]
    nums["dev_count_mae_all"] = round(mae["all_photos"], 2)
    nums["dev_count_mae_with_cattle"] = round(mae["photos_with_cattle"], 2)
    bars(
        "Cattle in each photo: development farms against the test farm",
        "Share of photos. The count target and ranges were set on the development farms. "
        "Public data.",
        [f"{v}" for v in bands.values()],
        {
            f"Development ({nums['dev_photos']:,} photos)": share["development"],
            f"Test farm ({sum(mix['test'].values())} photos)": share["test"],
        },
        [BLUE, ORANGE],
        1.0,
        lambda v: f"{v:.0%}",
        "photo_mix.svg",
    )


def count_figure(nums: dict) -> None:
    v = load("phase3/dfine_ref_s3_v20.json")["verified"]
    o = load("phase3/oracle_s3_v20.json")["verified"]
    fe = load("phase2/dev_breakdown.json")["flight_count_error"]
    gr = load("phase3/grouping_real_dfine_ref.json")
    fin, fin_ora = (gr[k]["summary"]["greedy_fixed"] for k in ("dfine_ref", "labels"))
    nums["flight_count_error_current"] = round(v["registration_mean_abs_relative_error"], 3)
    nums["flight_count_error_perfect_detector"] = round(
        o["registration_mean_abs_relative_error"], 3
    )
    nums["flight_count_error_add_up"] = round(v["naive_mean_abs_relative_error"], 3)
    nums["flight_count_error_final_method"] = round(fin["mare"], 3)
    nums["flight_count_error_final_method_ci95"] = [round(x, 3) for x in fin["mare_ci95"]]
    nums["flight_count_error_final_method_perfect"] = round(fin_ora["mare"], 4)
    nums["flight_count_final_minus_alignment_ci95"] = fe["final_minus_registration"]["ci95"]
    sim = load("phase3/sim_test_dfine_ref.json")
    nums["flight_count_error_simulated_test"] = round(sim["summary"]["greedy_fixed"]["mare"], 3)
    nums["flight_count_simulated_test_flights"] = sim["flights"]
    b = load("phase3/blind_count.json")
    nums["blind_count_flights"] = len(b["flights"])
    nums["blind_count_mean_difference"] = round(b["mean_absolute_relative_difference"], 3)
    nums["blind_count_lower"] = sum(f["blind"] < f["verified"] for f in b["flights"])
    m = fe["methods"]
    groups = [
        ("Match by GPS tag", m["geotag"]["mean"], m["geotag"]["ci95"], BLUE),
        ("Match by image alignment", m["registration"]["mean"], m["registration"]["ci95"], BLUE),
        ("Final method", fin["mare"], fin["mare_ci95"], BLUE),
        ("Final method, perfect detections", fin_ora["mare"], fin_ora["mare_ci95"], GREEN),
    ]
    w, h, left, top, pw = 720, 280, 220, 84, 460

    def x(q: float) -> float:
        return left + pw * q / 0.8

    body = [
        text(20, 28, "Whole-flight count error, 20 hand-checked flights", 17, weight="bold"),
        text(
            20,
            48,
            "Mean error against the checked count, out of fold. Lines are 95% ranges over flights. "
            "Public data.",
            12,
            MUTED,
        ),
    ]
    for i in range(5):
        body.append(
            f"<line x1='{x(i / 5):.1f}' x2='{x(i / 5):.1f}' y1='{top}' y2='{top + 152}' "
            f"stroke='{GRID}'/>"
        )
        body.append(text(x(i / 5), top + 170, f"{i / 5:.0%}", 11, MUTED, "middle"))
    for i, (label, val, (lo, hi), col) in enumerate(groups):
        y = top + 8 + i * 36
        body.append(text(left - 12, y + 16, label, 12, INK, "end"))
        body.append(
            f"<rect x='{left}' y='{y}' width='{x(val) - left:.1f}' height='24' "
            f"fill='{col}' rx='2'/>"
        )
        body.append(
            f"<path d='M{x(lo):.1f} {y + 12}H{x(hi):.1f}M{x(lo):.1f} {y + 8}v8M{x(hi):.1f} "
            f"{y + 8}v8' stroke='{INK}' stroke-width='1.5' fill='none'/>"
        )
        body.append(text(x(hi) + 8, y + 16, f"{val:.0%}", 12, INK, weight="bold"))
    body.append(
        f"<line x1='{x(0.15):.1f}' x2='{x(0.15):.1f}' y1='{top - 4}' y2='{top + 152}' "
        f"stroke='{RED}' stroke-dasharray='6 4' stroke-width='1.5'/>"
    )
    body.append(text(x(0.15), top - 10, "target 15%", 11, RED, "middle"))
    (FIG / "flight_count_error.svg").write_text(svg(w, h, body), encoding="utf-8")
    flight_scatter(fe["per_flight"])


def flight_scatter(per_flight: dict) -> None:
    """Counted against checked total, one dot per flight."""
    w, h, left, top, size, vmax = 720, 400, 80, 70, 260, 200

    def xy(a: float, b: float) -> tuple[float, float]:
        return left + size * 1.9 * a / vmax, top + size - size * b / vmax

    body = [
        text(20, 28, "Counted against checked total, one dot per flight", 17, weight="bold"),
        text(
            20,
            48,
            "Shaded: within the 15% target. Final method, out of fold. Public data.",
            12,
            MUTED,
        ),
    ]
    (x0, y0), (x1, y1), (x2, y2) = xy(0, 0), xy(vmax, vmax * 0.85), xy(vmax / 1.15, vmax)
    xc, yc = xy(vmax, vmax)
    body.append(
        f"<polygon points='{x0:.1f},{y0:.1f} {x1:.1f},{y1:.1f} {xc:.1f},{yc:.1f} "
        f"{x2:.1f},{y2:.1f}' fill='{GREEN}' opacity='0.18'/>"
    )
    for v in range(0, vmax + 1, 50):
        gx, gy = xy(v, v)
        body.append(
            f"<line x1='{left}' x2='{xc:.1f}' y1='{gy:.1f}' y2='{gy:.1f}' stroke='{GRID}'/>"
        )
        body.append(text(left - 8, gy + 4, str(v), 11, MUTED, "end"))
        body.append(text(gx, top + size + 18, str(v), 11, MUTED, "middle"))
    body.append(
        f"<line x1='{x0:.1f}' x2='{xc:.1f}' y1='{y0:.1f}' y2='{yc:.1f}' stroke='{MUTED}' "
        "stroke-dasharray='4 4'/>"
    )
    cols = {"Jalogny": BLUE, "Mauron": ORANGE, "Derval": RED}
    for f, v in per_flight.items():
        px, py = xy(v["truth"], v["counted"])
        body.append(
            f"<circle cx='{px:.1f}' cy='{py:.1f}' r='6' fill='{cols[f.split('/')[0]]}' "
            "stroke='white' stroke-width='1.5'/>"
        )
    body.append(text(left + size * 0.95, top + size + 38, "Checked total", 12, MUTED, "middle"))
    body.append(
        f"<text transform='translate(28,{top + size / 2}) rotate(-90)' font-size='12' "
        f"fill='{MUTED}' text-anchor='middle'>Counted</text>"
    )
    for i, (name, col) in enumerate(cols.items()):
        y = top + 20 + i * 24
        body.append(f"<circle cx='{xc + 24:.1f}' cy='{y - 4}' r='6' fill='{col}'/>")
        body.append(text(xc + 38, y, name, 12))
    (FIG / "flight_counts.svg").write_text(svg(w, h, body), encoding="utf-8")


def onboarding_figure(nums: dict) -> None:
    """G13: detection on a farm's later survey days against the number of its own photos learned."""
    path = RES / "phase2" / "g13_onboarding.json"
    if not path.exists():
        print("no g13_onboarding.json; onboarding figure skipped")
        return
    farms = json.loads(path.read_text(encoding="utf-8"))["farms"]
    groups, found, correct = [], [], []
    for farm in sorted(farms):
        d = farms[farm]
        counts = (d.get("setup") or {}).get("counts", {})
        for k in sorted(int(x) for x in d["curve"]):
            v = d["curve"][str(k)]
            used = int(counts.get(f"k{k}", {}).get("photos", k)) if k else 0
            groups.append(f"{farm}: {used if used else 'none'}")
            found.append(v["centre_recall"])
            correct.append(v["centre_precision"])
            nums[f"onboarding_{farm.lower()}_{used}_photos_found"] = round(v["centre_recall"], 3)
            nums[f"onboarding_{farm.lower()}_{used}_photos_correct"] = round(
                v["centre_precision"], 3
            )
    bars(
        "Learning a new farm from its own photos",
        "Photos of the farm learned (none = not trained on this farm); scored on its later survey "
        "days. Public data, one draw.",
        groups,
        {"Share of cattle found": found, "Share of marks that were cattle": correct},
        [BLUE, GREEN],
        1.0,
        lambda v: f"{v:.0%}",
        "onboarding_curve.svg",
        target=(0.80, "agreed level 80%"),
        target_label_below=True,
    )


def test_farm_figure(nums: dict) -> None:
    """Phase 7: the final models scored once on the held-back farm, against the frozen targets."""
    path = RES / "phase7" / "test_farm.json"
    if not path.exists():
        print("no phase7/test_farm.json; test farm figure skipped")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    t = d["targets"]
    s2 = d["s1_s2"]
    nums["test_photos"] = d["n_photos"]
    nums["test_animals"] = d["n_animals"]
    nums["test_found"] = round(t["S1 centre-matched recall"]["result"], 3)
    nums["test_correct"] = round(t["S1 centre-matched precision"]["result"], 3)
    for key, src, name in (
        ("test_centre_ap", s2["centre_ap"], "ap_mean_ci95"),
        ("test_count_mae_per_photo", s2["counts"], "mae_ci95"),
        ("test_range_90_coverage", s2["intervals"]["0.90"], "coverage_ci95"),
        ("test_herds_found", d["s7"], "herd_recall_found_ci95"),
        ("test_herds_grouped", d["s7"], "herd_recall_grouped_ci95"),
    ):
        nums[f"{key}_ci95"] = [round(v, 3) for v in src[name]]
    nums["test_range_90_coverage_20plus"] = round(
        t["S2 90% range coverage, 20+ animals"]["result"], 3
    )
    nums["test_centre_ap"] = round(t["S1 centre AP"]["result"], 3)
    # the same predictions under the usual box-overlap rule (IoU >= 0.5), for comparison (D-3)
    cm, n = s2["centre_matched"], d["n_animals"]
    r3 = lambda v: [round(x, 3) for x in v]  # noqa: E731
    nums["test_found_ci95"] = r3(cm["recall_ci95"])
    nums["test_correct_ci95"] = r3(cm["precision_ci95"])
    nums["test_found_n"] = round(cm["recall"] * n)
    nums["test_marks_n"] = round(cm["recall"] * n / cm["precision"])
    nums["test_iou_found"] = round(s2["recall"], 3)
    nums["test_iou_found_ci95"] = r3(s2["recall_ci95"])
    nums["test_iou_correct"] = round(s2["precision"], 3)
    nums["test_iou_correct_ci95"] = r3(s2["precision_ci95"])
    nums["test_iou_found_n"] = round(s2["recall"] * n)
    nums["test_iou_more_found_n"] = nums["test_iou_found_n"] - nums["test_found_n"]
    nums["test_f1_centre"] = round(
        2 * cm["recall"] * cm["precision"] / (cm["recall"] + cm["precision"]), 2
    )
    nums["test_f1_iou"] = round(
        2 * s2["recall"] * s2["precision"] / (s2["recall"] + s2["precision"]), 2
    )
    nums["test_ap50"] = round(s2["upright_ap"]["ap50"], 3)
    nums["test_ap50_ci95"] = r3(s2["upright_ap"]["ap50_ci95"])
    kf = json.loads((RES / "data" / "kappa_fit.json").read_text(encoding="utf-8"))
    sim = float(load_config("evaluation").require("centre_match_similarity"))
    # centre rule cut, as a share of the animal's short side: kappa * sqrt(-2 ln(similarity))
    nums["centre_rule_cut"] = round(kf["kappa"] * (-2 * np.log(sim)) ** 0.5, 3)
    nums["relabel_offset_median"] = round(kf["normalised_distance_median"], 3)
    nums["relabel_offset_p90"] = round(kf["normalised_distance_p90"], 3)
    nums["relabel_cows"] = kf["n_answers"]
    nums["test_count_mae_per_photo"] = round(s2["counts"]["mae"], 2)
    nums["test_mean_animals_per_photo"] = round(d["n_animals"] / d["n_photos"], 1)
    nums["test_count_mean_signed_error"] = round(s2["counts"]["mean_signed_error"], 2)
    nums["test_relative_error_20plus"] = round(s2["by_band"][3]["relative_mae"], 3)
    nums["test_range_90_coverage"] = round(t["S2 90% range coverage"]["result"], 3)
    nums["test_herds_found"] = round(t["S7 herds found"]["result"], 3)
    nums["test_herds_grouped"] = round(t["S7 herds found as a group"]["result"], 3)
    nums["test_false_herd_alarms_per_photo"] = t["S7 false herd alarms per photo"]["result"]
    nums["test_targets_met"] = sum(bool(v["met"]) for v in t.values())
    nums["test_targets_total"] = len(t)
    cvh = RES / "baselines" / "dfine_onboard_1920_herds.json"
    if cvh.exists():  # the same onboard method in cross-validation, for comparison
        h = json.loads(cvh.read_text(encoding="utf-8"))
        nums["cv_onboard_herds_found"] = round(h["herd_recall_found"], 4)
        nums["cv_onboard_herds_grouped"] = round(h["herd_recall_grouped"], 4)
    fpath = RES / "phase7" / "test_farm_failures.json"
    if fpath.exists():
        fl = json.loads(fpath.read_text(encoding="utf-8"))
        nums["test_found_crowded"] = round(fl["by_crowding"]["crowded"]["found"], 3)
        nums["test_found_apart"] = round(fl["by_crowding"]["apart"]["found"], 3)
    rules_figure(nums)
    misses_figure(nums)


def rules_figure(nums: dict) -> None:
    """Recall and precision on the test farm under both matching rules, with 95% ranges."""
    w, h, left, top, pw = 720, 260, 110, 88, 570

    def x(v: float) -> float:
        return left + pw * v

    body = [
        text(20, 28, "Same marks, two matching rules", 17, weight="bold"),
        text(
            20,
            48,
            "Held-back test farm, scored once. Lines are 95% ranges (only three flight days). "
            "Public data.",
            12,
            MUTED,
        ),
    ]
    for i in range(6):
        v = i / 5
        body.append(
            f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='{top}' y2='{top + 120}' stroke='{GRID}'/>"
        )
        body.append(text(x(v), top + 136, f"{v:.0%}", 11, MUTED, "middle"))
    for gi, (label, centre, iou) in enumerate(
        (
            ("Recall", "test_found", "test_iou_found"),
            ("Precision", "test_correct", "test_iou_correct"),
        )
    ):
        y0 = top + 10 + gi * 58
        body.append(text(left - 12, y0 + 26, label, 13, INK, "end"))
        for si, (key, col) in enumerate(((centre, ORANGE), (iou, BLUE))):
            y, v, (lo, hi) = y0 + si * 22, nums[key], nums[f"{key}_ci95"]
            body.append(
                f"<rect x='{left}' y='{y}' width='{pw * v:.1f}' height='18' fill='{col}' rx='2'/>"
            )
            body.append(
                f"<line x1='{x(lo):.1f}' x2='{x(hi):.1f}' y1='{y + 9}' y2='{y + 9}' "
                f"stroke='{INK}' stroke-width='1.5'/>"
            )
            for e in (lo, hi):
                body.append(
                    f"<line x1='{x(e):.1f}' x2='{x(e):.1f}' y1='{y + 5}' y2='{y + 13}' "
                    f"stroke='{INK}' stroke-width='1.5'/>"
                )
            body.append(text(left + 8, y + 13.5, f"{v:.0%}", 12, "white", weight="bold"))
    body.append(
        f"<line x1='{x(0.8):.1f}' x2='{x(0.8):.1f}' y1='{top - 4}' y2='{top + 120}' "
        f"stroke='{RED}' stroke-dasharray='6 4' stroke-width='1.5'/>"
    )
    body.append(text(x(0.8), top - 10, "80% target (centre rule)", 11, RED, "middle"))
    for lx, name, col in ((left, "Centre rule", ORANGE), (left + 130, "IoU 0.5", BLUE)):
        body.append(f"<rect x='{lx}' y='{h - 24}' width='12' height='12' fill='{col}' rx='2'/>")
        body.append(text(lx + 18, h - 14, name, 12))
    (FIG / "test_farm_rules.svg").write_text(svg(w, h, body), encoding="utf-8")


def misses_figure(nums: dict) -> None:
    """Post-test analysis (D-60): found, found with the centre off, and missed, by ground."""
    path = RES / "phase7" / "test_farm_failures_iou.json"
    if not path.exists():
        print("no test_farm_failures_iou.json; misses figure skipped")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    g, wm, cw = d["by_ground"], d["wrong_marks"], d["centre_rule_wrong_marks"]
    nums["post_iou_found_grass"] = round(g["green"]["found_iou"], 3)
    nums["post_iou_found_off_grass"] = round(g["bare"]["found_iou"], 3)
    nums["post_iou_found_crowded"] = round(d["by_crowding"]["crowded"]["found_iou"], 3)
    nums["post_iou_found_apart"] = round(d["by_crowding"]["apart"]["found_iou"], 3)
    nums["post_iou_wrong_marks"] = wm["total"]
    nums["post_iou_wrong_marks_away"] = wm["further_away"]
    nums["post_centre_near_marks"] = cw["within_a_body_length"]
    nums["post_centre_near_marks_iou_match"] = cw["of_those_an_iou_match"]
    nums["post_cv_jalogny_off_grass_found"] = round(
        g["cross_validation_farms"]["Jalogny"]["bare"]["found_iou"], 3
    )
    rows = [
        ("On grass, apart", "green_apart"),
        ("On grass, crowded", "green_crowded"),
        ("Off grass, apart", "bare_apart"),
        ("Off grass, crowded", "bare_crowded"),
    ]
    w, h, left, top, pw = 720, 320, 160, 76, 540
    body = [
        text(20, 28, "Where the detector misses cattle on the test farm", 17, weight="bold"),
        text(
            20,
            48,
            "Off grass = mud, straw or yard. Crowded = another animal within one body length. "
            "Post-test analysis, public data.",
            12,
            MUTED,
        ),
    ]
    for ri, (label, key) in enumerate(rows):
        y = top + ri * 48 + (12 if ri > 1 else 0)
        o, n = g[key]["outcomes"], g[key]["animals"]
        body.append(text(left - 12, y + 14, label, 13, INK, "end"))
        body.append(text(left - 12, y + 29, f"{n} cattle", 11, MUTED, "end"))
        x0 = float(left)
        for k, col in (
            (o["found"], GREEN),
            (o["found_centre_off"], BLUE),
            (o["below_cutoff"] + o["not_found"], ORANGE),
        ):
            bw = pw * k / n
            body.append(
                f"<rect x='{x0:.1f}' y='{y}' width='{max(bw - 2, 0):.1f}' height='32' "
                f"fill='{col}'/>"
            )
            if bw > 32:
                body.append(
                    text(x0 + bw / 2, y + 21, f"{k / n:.0%}", 12, "white", "middle", "bold")
                )
            x0 += bw
    lx = left
    for name, col in (
        ("Found", GREEN),
        ("Found, centre off (IoU only)", BLUE),
        ("Missed", ORANGE),
    ):
        body.append(f"<rect x='{lx}' y='{h - 26}' width='12' height='12' fill='{col}'/>")
        body.append(text(lx + 18, h - 16, name, 12))
        lx += 46 + int(6.6 * len(name))
    (FIG / "test_farm_misses.svg").write_text(svg(w, h, body), encoding="utf-8")


def s4_test_numbers(nums: dict) -> None:
    """S4 on the held-out simulated farms, scored once with the final count error (D-56)."""
    path = RES / "phase4" / "s4_test.json"
    if not path.exists():
        return
    runs = {
        (r["error_model"], r["rule"]): r
        for r in json.loads(path.read_text(encoding="utf-8"))["runs"]
    }
    for model, tag in (("final_rho0.0", "final"), ("target_rho0.0", "s3_target")):
        r = runs[(model, "recount@0.9")]
        nums[f"s4_test_{tag}_false_alarms_per_100"] = round(r["false_alarms_per_100_surveys"], 2)
        nums[f"s4_test_{tag}_caught_5plus"] = round(r["k5_caught_share"], 3)
        if tag == "final":
            for key, src in (
                ("false_alarms_per_100", "false_alarms_per_100_surveys"),
                ("caught_5plus", "k5_caught_share"),
            ):
                nums[f"s4_test_final_{key}_ci95"] = [round(v, 3) for v in r[f"{src}_ci95"]]
    h = runs[("final_rho0.0", "history@0.95")]
    nums["s4_test_final_history95_false_alarms_per_100"] = round(
        h["false_alarms_per_100_surveys"], 2
    )
    nums["s4_test_final_history95_caught_5plus"] = round(h["k5_caught_share"], 3)


def camera_return_flights() -> list[dict]:
    """Every valid camera-return test flight: test, wind, landing distance, passed its rule."""
    out = []
    for path in sorted((RES / "phase5").glob("camera_return_test*_wind*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if "invalid" in d or d.get("valid") is False or "touchdown_distance_from_launch_m" not in d:
            continue
        test, wind = path.stem.removeprefix("camera_return_test").split("_wind")
        passed = d.get("passes_test4_rule", d.get("passes"))
        out.append(
            {
                "test": int(test),
                "wind": float(wind),
                "landed_m": float(d["touchdown_distance_from_launch_m"]),
                "passed": bool(passed),
                "blind_descent": bool(d.get("blind_descent")),
            }
        )
    return out


def gps_loss_figure(nums: dict) -> None:
    """Landing distance after GPS loss: blind descent against every valid camera-return flight."""
    blind = {
        0.0: load("phase5/gnss_loss_check.json"),
        5.0: load("phase5/gnss_loss_check_wind5.json"),
    }
    flights = camera_return_flights()
    nums["gps_loss_blind_landing_m"] = [
        round(blind[w]["touchdown_distance_from_launch_m"], 1) for w in (0.0, 5.0)
    ]
    nums["gps_loss_blind_wind10"] = "left the simulated ground"
    nums["camera_return_flights"] = len(flights)
    nums["camera_return_passed"] = sum(f["passed"] for f in flights)
    for f in flights:
        if f["test"] == max(x["test"] for x in flights):
            nums[f"camera_return_last_test_wind{f['wind']:g}_landed_m"] = round(f["landed_m"], 2)
            nums[f"camera_return_last_test_wind{f['wind']:g}_passed"] = f["passed"]
    winds = sorted({f["wind"] for f in flights} | set(blind))
    w, left, top, row_h = 720, 120, 80, 70
    h = top + row_h * len(winds) + 100
    pw = w - left - 40
    lo, hi = -2.0, 3.0  # log10 metres: 1 cm to 1 km

    def xpos(v: float) -> float:
        return left + pw * (np.log10(max(v, 0.01)) - lo) / (hi - lo)

    body = [
        text(30, 30, "Where the drone lands after losing GPS", 17, weight="bold"),
        text(
            30,
            50,
            "Every valid test flight. Distance from the launch point, log scale. "
            "Simulation (PX4 and Gazebo).",
            12,
            MUTED,
        ),
    ]
    axis_y = top + row_h * len(winds)
    for e in range(-2, 4):
        x = left + pw * (e - lo) / (hi - lo)
        body.append(
            f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{top - 10}' y2='{axis_y}' stroke='{GRID}'/>"
        )
        body.append(text(x, axis_y + 18, f"{10.0**e:g} m", 11, MUTED, "middle"))
    for i, wind in enumerate(winds):
        y = top + i * row_h + row_h / 2
        body.append(
            text(left - 12, y + 4, "calm" if wind == 0 else f"{wind:g} m/s wind", 12, INK, "end")
        )
        body.append(
            f"<line x1='{left}' x2='{left + pw}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>"
        )
        if wind in blind:
            x = xpos(blind[wind]["touchdown_distance_from_launch_m"])
            body.append(
                f"<path d='M{x:.1f},{y - 9:.1f} L{x + 9:.1f},{y:.1f} L{x:.1f},{y + 9:.1f} "
                f"L{x - 9:.1f},{y:.1f} Z' fill='{RED}'/>"
            )
        last_x = -100.0
        for f in sorted((f for f in flights if f["wind"] == wind), key=lambda f: f["landed_m"]):
            x = xpos(f["landed_m"])
            label_y = y + 22 if x - last_x < 16 else y - 12  # keep close labels apart
            last_x = x
            fill = GREEN if f["passed"] else "white"
            stroke = GREEN if f["passed"] else ORANGE
            body.append(
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='7' fill='{fill}' stroke='{stroke}' "
                "stroke-width='2.5' fill-opacity='0.85'/>"
            )
            body.append(text(x, label_y, str(f["test"]), 10, MUTED, "middle"))
    ly = h - 20
    body.append(
        f"<path d='M40,{ly - 9} L49,{ly} L40,{ly + 9} L31,{ly} Z' fill='{RED}'/>"
        + text(56, ly + 4, "blind descent (no camera return)", 12)
    )
    body.append(
        f"<circle cx='300' cy='{ly}' r='7' fill='{GREEN}'/>"
        + text(312, ly + 4, "camera return, passed its test", 12)
    )
    body.append(
        f"<circle cx='530' cy='{ly}' r='7' fill='white' stroke='{ORANGE}' stroke-width='2.5'/>"
        + text(542, ly + 4, "failed", 12)
    )
    body.append(
        text(
            w - 40,
            axis_y + 38,
            "Numbers by the dots are test rounds. In 10 m/s the blind descent left the ground.",
            11,
            MUTED,
            "end",
        )
    )
    (FIG / "gps_loss_landing.svg").write_text(svg(w, h, body), encoding="utf-8")


def flight_path_figure(storage: Path, nums: dict) -> None:
    p = storage / "runs/phase5_sitl/camera_return_test2_seed2_wind0/camera_return.csv"
    if not p.exists():
        print("skipped flight path (no run log)")
        return
    rows = list(csv.DictReader(p.open()))
    loss = next((i for i, r in enumerate(rows) if r["event"] not in ("keyframe", "check")), None)
    pts = [(float(r["true_e"]), float(r["true_n"])) for r in rows if r["true_e"]]
    est = [(float(r["est_e"]), float(r["est_n"])) for r in rows[loss or 0 :] if r["est_e"]]
    kfs = [(float(r["true_e"]), float(r["true_n"])) for r in rows if r["event"] == "keyframe"]
    allp = np.array(pts[loss or 0 :] + est)
    (e0, n0), (e1, n1) = allp.min(0) - 10, allp.max(0) + 10
    w, h, m = 720, 520, 50
    s = min((w - 2 * m) / (e1 - e0), (h - 2 * m - 30) / (n1 - n0))
    h = int((n1 - n0) * s + 2 * m + 60)  # fit the height to the path

    def xy(e: float, n: float) -> tuple[float, float]:
        return m + (e - e0) * s, h - m - (n - n0) * s

    def line(ps: list, col: str, width: float, dash: str = "") -> str:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(*q) for q in ps))
        da = f" stroke-dasharray='{dash}'" if dash else ""
        return f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='{width}'{da}/>"

    body = [
        text(m, 30, "Camera return home after GPS loss (calm air)", 17, weight="bold"),
        text(
            m,
            50,
            "True path from GPS loss to landing (green) and the camera-based position "
            "sent to the autopilot (blue). Simulation.",
            12,
            MUTED,
        ),
        line(pts[loss or 0 :], GREEN, 2.5),
        line(est, BLUE, 1.5, "5 3"),
    ]
    for e, n in kfs:
        if not (e0 <= e <= e1 and n0 <= n <= n1):
            continue
        x, y = xy(e, n)
        body.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3' fill='{ORANGE}' opacity='0.8'/>")
    x, y = xy(0, 0)
    body.append(
        f"<circle cx='{x:.1f}' cy='{y:.1f}' r='7' fill='none' stroke='{INK}' stroke-width='2'/>"
    )
    body.append(text(x, y + 24, "launch point", 12, INK, "middle"))
    sx, sy = w - m - 10 * s, h - 40  # 10 m scale bar
    body.append(
        f"<line x1='{sx:.1f}' x2='{w - m}' y1='{sy}' y2='{sy}' stroke='{INK}' stroke-width='2'/>"
    )
    body.append(text((sx + w - m) / 2, sy - 6, "10 m", 11, INK, "middle"))
    body.append(
        text(
            m,
            h - 14,
            "Orange dots: reference frames kept while GPS was good (those in view).",
            11,
            MUTED,
        )
    )
    (FIG / "camera_return_path.svg").write_text(svg(w, h, body), encoding="utf-8")
    nums["camera_return_keyframes_calm"] = len(kfs)


def thermal_figure(storage: Path, nums: dict) -> None:
    p = storage / "runs/phase5_sitl/thermal_count_test3/world30/frames/0001.png"
    if not p.exists():
        print("skipped thermal image (no frame)")
        return
    import importlib.util  # the counter's own realism step (ground patches, blur, noise)

    spec = importlib.util.spec_from_file_location(
        "thermal_count_study", REPO_ROOT / "scripts" / "thermal_count_study.py"
    )
    tcs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tcs)
    t = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float64) / 100.0
    px_m = 2 * 40.0 * np.tan(tcs.HFOV / 2) / tcs.W
    t = tcs.realism(t, np.random.default_rng(0), px_m)
    lo, hi = np.percentile(t, 1), np.percentile(t, 99.9)
    g = np.clip((t - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(FIG / "thermal_night_frame.png"), cv2.applyColorMap(g, cv2.COLORMAP_INFERNO))
    v3 = load("phase5/thermal_count_study_v3.json")
    nums["thermal_40m_ratio"] = round(v3["h40"]["ratio"], 3)
    nums["thermal_40m_mae"] = v3["h40"]["mae"]
    conf = load("phase5/thermal_count_confusers.json")
    nums["thermal_40m_ratio_warm_objects"] = round(conf["h40"]["ratio"], 3)
    nums["thermal_40m_overcount_warm_objects"] = round(conf["h40"]["ratio"] - 1, 3)


def mission_numbers(nums: dict) -> None:
    """Overnight simulated missions (S5 checks on many worlds)."""
    runs = [load(f"phase5/{p.name}") for p in sorted((RES / "phase5").glob("nightly_*.json"))]
    nums["s5_nightly_passed"] = sum(r["passed"] for r in runs)
    nums["s5_nightly_flown"] = sum(r["flown"] for r in runs)


START, END = "<!-- scorecard:start -->", "<!-- scorecard:end -->"


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def scorecard(nums: dict) -> str:
    """The targets fixed in Phase 1 (configs/specs.yaml) against the final system's results."""
    spec = {
        k: (v["value"] if isinstance(v, dict) and "value" in v else v)
        for k, v in yaml.safe_load((REPO_ROOT / "configs" / "specs.yaml").read_text()).items()
    }
    s4 = spec["s4_alert_targets"]
    s6 = RES / "phase6" / "s6_usability.json"
    s6_res = json.loads(s6.read_text(encoding="utf-8")) if s6.exists() else None
    lo, hi = spec["s2_interval_90_coverage_range"]
    n = nums
    c = lambda key: n.get(f"{key}_ci95")  # noqa: E731
    share = (1.0, pct)
    flights = "20 development flights"
    # target: (name, where, [(check, value, 95% range, lowest pass, highest pass, (axis, format))])
    # value None: not tested or not measured; a string: text result that counts as met
    targets: list[tuple[str, str, list[tuple]]] = [
        (
            "Find cattle in a photo",
            "held-back farm, scored once",
            [
                (
                    "Recall",
                    n["test_found"],
                    c("test_found"),
                    spec["s1_centre_matched_recall_min"],
                    None,
                    share,
                ),
                (
                    "Precision",
                    n["test_correct"],
                    c("test_correct"),
                    spec["s1_centre_matched_precision_min"],
                    None,
                    share,
                ),
                (
                    "Centre AP",
                    n["test_centre_ap"],
                    c("test_centre_ap"),
                    spec["s1_centre_ap_min"],
                    None,
                    (1.0, lambda v: f"{v:.2f}"),
                ),
            ],
        ),
        (
            "Count each photo, with a range",
            "held-back farm, scored once",
            [
                (
                    "Count error (animals)",
                    n["test_count_mae_per_photo"],
                    c("test_count_mae_per_photo"),
                    None,
                    spec["s2_count_mae_max"],
                    (7.0, lambda v: f"{v:.2g}"),
                ),
                (
                    "90% range coverage",
                    n["test_range_90_coverage"],
                    c("test_range_90_coverage"),
                    lo,
                    hi,
                    share,
                ),
                (
                    "Coverage, 20+ cattle",
                    n["test_range_90_coverage_20plus"],
                    None,
                    spec["s2_interval_90_coverage_20plus_min"],
                    None,
                    share,
                ),
            ],
        ),
        (
            "Count a whole flight",
            f"{flights}, out of fold",
            [
                (
                    "Count error",
                    n["flight_count_error_final_method"],
                    c("flight_count_error_final_method"),
                    None,
                    spec["s3_flight_error_max"],
                    (0.5, pct),
                ),
            ],
        ),
        (
            "Alert when animals are missing",
            "4,000 held-back simulated farms",
            [
                (
                    "False alarms per 100",
                    n["s4_test_final_false_alarms_per_100"],
                    c("s4_test_final_false_alarms_per_100"),
                    None,
                    s4["false_alarms_per_100_surveys_max"],
                    (3.0, lambda v: f"{v:.1f}"),
                ),
                (
                    "Losses of 5+ caught",
                    n["s4_test_final_caught_5plus"],
                    c("s4_test_final_caught_5plus"),
                    s4["losses_of_5_plus_caught_within_3_surveys_min"],
                    None,
                    share,
                ),
            ],
        ),
        (
            "Fly a full mission",
            "simulation, automated test",
            [
                (
                    "Runs end to end",
                    f"passes in CI; {n['s5_nightly_passed']} of {n['s5_nightly_flown']} "
                    "overnight runs passed",
                    None,
                    None,
                    None,
                    None,
                )
            ],
        ),
        (
            "Farmers can use the dashboard",
            f"{spec['s6_min_testers']} non-technical testers",
            [
                (
                    "Testers who pass",
                    s6_res["summary"] if s6_res and s6_res["passed"] == s6_res["testers"] else None,
                    None,
                    None,
                    None,
                    None,
                )
            ],
        ),
        (
            "Spot herds during the flight",
            "held-back farm, scored once",
            [
                (
                    "Herds found",
                    n["test_herds_found"],
                    c("test_herds_found"),
                    spec["s7_herd_recall_found_min"],
                    None,
                    share,
                ),
                (
                    "Kept as one group",
                    n["test_herds_grouped"],
                    c("test_herds_grouped"),
                    spec["s7_herd_recall_grouped_min"],
                    None,
                    share,
                ),
                (
                    "False alarms per photo",
                    n["test_false_herd_alarms_per_photo"],
                    None,
                    None,
                    spec["s7_false_herd_alarms_per_image_max"],
                    (0.2, lambda v: f"{v:.2g}"),
                ),
                ("Speed on the drone", None, None, None, None, None),
            ],
        ),
    ]

    def met(chk: tuple) -> bool | None:
        _, v, _, a, b, _ = chk
        if v is None or isinstance(v, str):
            return None if v is None else True
        return (a is None or v >= a) and (b is None or v <= b)

    scorecard_figure(targets, met)
    lines = ["| Target | Measured on | Checks met | |", "|---|---|---|---|"]
    all_checks: list[bool | None] = []
    n_met = 0
    for name, where, checks in targets:
        res = [met(k) for k in checks]
        all_checks += res
        untested = res.count(None)
        done = all(k is True for k in res)
        n_met += done
        status = "Met" if done else "Not yet tested" if untested == len(res) else "Not met"
        score = "-" if untested == len(res) else f"{res.count(True)} of {len(res)}"
        note = f" ({untested} not measured)" if 0 < untested < len(res) else ""
        lines.append(f"| {name} | {where} | {score}{note} | {status} |")
    nums["scorecard_met"], nums["scorecard_total"] = n_met, len(targets)
    nums["checks_met"], nums["checks_total"] = all_checks.count(True), len(all_checks)
    nums["checks_missed"], nums["checks_untested"] = all_checks.count(False), all_checks.count(None)
    return "\n".join(lines)


def scorecard_figure(targets: list, met: Callable) -> None:
    """Every check: the result with its 95% range against the pass zone."""
    w, left, pw, row, head = 860, 250, 380, 26, 30
    body = [
        text(20, 28, "Every target, check by check", 17, weight="bold"),
        text(
            20,
            48,
            "Green band: passes. Dot: result. Line: 95% range. Each bar starts at 0. "
            "Public data or simulation, not field results.",
            12,
            MUTED,
        ),
    ]
    y = 70.0
    for name, where, checks in targets:
        body.append(text(20, y + 16, name, 13, INK, weight="bold"))
        body.append(text(left, y + 16, where, 12, MUTED))
        y += head - 4
        for chk in checks:
            label, v, ci, a, b, axis = chk
            ok, mid = met(chk), y + row / 2 - 2
            body.append(text(left - 14, mid + 4, label, 12, INK, "end"))
            if axis is not None:
                top_, fmt = axis

                def x(q: float, top_: float = top_) -> float:
                    return left + pw * min(q, top_) / top_

                x0, x1 = x(a or 0.0), x(top_ if b is None else b)
                body.append(
                    f"<rect x='{left}' y='{mid - 7:.1f}' width='{pw}' height='14' fill='#eef1f4'/>"
                )
                body.append(
                    f"<rect x='{x0:.1f}' y='{mid - 7:.1f}' width='{max(x1 - x0, 2):.1f}' "
                    "height='14' fill='#b9dcc4'/>"
                )
                col = GREEN if ok else ORANGE
                if ci:
                    body.append(
                        f"<path d='M{x(ci[0]):.1f} {mid:.1f}H{x(ci[1]):.1f}' stroke='{INK}' "
                        "stroke-width='1.5'/>"
                    )
                body.append(
                    f"<circle cx='{x(v):.1f}' cy='{mid:.1f}' r='6' fill='{col}' "
                    "stroke='white' stroke-width='1.5'/>"
                )
                goal = (
                    f"{fmt(a)} to {fmt(b)}"
                    if a is not None and b is not None
                    else f"at least {fmt(a)}"
                    if a is not None
                    else f"at most {fmt(b)}"
                )
                body.append(text(left + pw + 14, mid + 4, fmt(v), 12, INK, weight="bold"))
                body.append(text(left + pw + 60, mid + 4, f"target {goal}", 12, MUTED))
            else:
                body.append(text(left, mid + 4, v or "not measured yet", 12, INK if v else MUTED))
            mark = {True: ("Met", GREEN), False: ("Missed", "#b3641a"), None: ("-", MUTED)}[ok]
            body.append(text(w - 20, mid + 4, mark[0], 12, mark[1], "end", "bold"))
            y += row
        y += 4
    (FIG / "scorecard.svg").write_text(svg(w, int(y + 14), body), encoding="utf-8")


def write_scorecard(readme: Path, table: str) -> None:
    text_ = readme.read_text(encoding="utf-8")
    if START not in text_ or END not in text_:
        print(f"{readme}: no scorecard markers; table not written")
        return
    head, rest = text_.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")
    print(f"scorecard written to {readme}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storage", type=Path, default=Path(os.environ.get("HERDSIGHT_STORAGE", ".")))
    ap.add_argument(
        "--readme",
        type=Path,
        default=REPO_ROOT / "docs" / "results.md",
        help="page that gets the scorecard table",
    )
    args = ap.parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    nums: dict = {"note": "Public-data and simulation results; none is a field result."}
    detector_figure(nums)
    empty_photo_figure(nums)
    photo_mix_figure(nums)
    count_figure(nums)
    model_figure(nums)
    speed_figure(nums)
    derval_figure(nums)
    annotation_numbers(nums)
    onboarding_figure(nums)
    test_farm_figure(nums)
    s4_test_numbers(nums)
    gps_loss_figure(nums)
    flight_path_figure(args.storage, nums)
    thermal_figure(args.storage, nums)
    mission_numbers(nums)
    photos = RES / "readme_photos.json"  # counts in the photos (make_readme_photos.py)
    if photos.exists():
        nums["photos"] = json.loads(photos.read_text(encoding="utf-8"))
    write_scorecard(args.readme, scorecard(nums))
    (RES / "readme_numbers.json").write_text(json.dumps(nums, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(nums, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
