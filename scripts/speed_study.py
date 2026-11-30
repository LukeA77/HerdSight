"""Model size, CPU speed and INT8 quantisation of the detectors.

Usage (needs the `speed` extra: onnx and onnxruntime): python scripts/speed_study.py

1. Size, parameters and CPU time per 640 px tile of the final models (D-FINE S for home base, N
   for the drone): median of 50 runs after 5 warm-up runs, at 1, 4 and 8 threads.
2. Time for one whole photo of each size in the data, with the same tiling as the pipeline.
3. INT8: the same model quantised with ONNX Runtime static quantisation (QDQ, per-channel weights,
   64 training tiles for calibration), once for the convolutions only and once for convolutions and
   matrix products, plus dynamic quantisation of the matrix products. Weights use 7 bits because
   this CPU has no VNNI instructions and 8-bit weights can overflow there; the first 8-bit result
   is kept in the output.
4. What INT8 costs in accuracy, on cross-validation fold 0 with the model trained on the other
   folds (ref_fold0): 400 tiles with animals and 400 empty tiles of fold 0, threshold 0.80,
   IoU 0.5. The test farm is not read.
Rule, fixed before the run: an INT8 model is worth using if recall and precision each fall by at
most 0.01 and it is at least 1.3 times as fast. Run it with nothing else running.
Writes results/speed/cpu_speed.json. Public data; a laptop, not the drone's computer.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from herdsight.detect.dfine_onnx import DfineOnnxTileDetector, preprocess
from herdsight.detect.run_tiled import detect_full_image
from herdsight.detect.tiling import tile_grid
from herdsight.evaluate.upright_ap import match_iou
from herdsight.utils.config import REPO_ROOT, load_config
from herdsight.utils.paths import storage_path

TILE, THRESHOLD, IOU = 640, 0.80, 0.5
WARMUP, RUNS, N_CALIB, N_EVAL = 5, 50, 64, 400
WORK = storage_path("runs", "speed", create=True)


def tiles_of(coco: Path, images: Path, want: str, n: int) -> list[tuple[Path, NDArray]]:
    """n tiles (seeded) with animals ("animals") or without ("empty"): path and boxes (xyxy)."""
    c = json.loads(coco.read_text())
    boxes: dict[int, list] = {}
    for a in c["annotations"]:
        x, y, w, h = a["bbox"]
        boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    ids = [i for i in c["images"] if (i["id"] in boxes) == (want == "animals")]
    pick = np.random.default_rng(0).permutation(len(ids))[:n]
    return [
        (
            images / ids[k]["file_name"],
            np.asarray(boxes.get(ids[k]["id"], []), float).reshape(-1, 4),
        )
        for k in sorted(pick)
    ]


def time_tile(onnx: Path, threads: int) -> float:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    s = ort.InferenceSession(str(onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, TILE, TILE), np.float32)
    feed = {"images": x, "orig_target_sizes": np.array([[TILE, TILE]], np.int64)}
    times = []
    for k in range(WARMUP + RUNS):
        t = time.perf_counter()
        s.run(None, feed)
        if k >= WARMUP:
            times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def n_params(onnx: Path) -> int:
    import onnx as ox

    return int(sum(np.prod(t.dims) for t in ox.load(str(onnx)).graph.initializer if t.dims))


def quantise(src: Path, calib: list[Path], kind: str) -> Path:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    dst = WORK / f"{src.parent.name}_{kind}.onnx"
    pre = WORK / f"{src.parent.name}_pre.onnx"
    if not pre.exists():
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    if kind == "int8_dynamic":
        quantize_dynamic(
            str(pre),
            str(dst),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
            reduce_range=True,
        )
        return dst

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(calib)

        def get_next(self) -> dict | None:
            p = next(self.it, None)
            if p is None:
                return None
            x, size = preprocess(Image.open(p), TILE)
            return {"images": x, "orig_target_sizes": size}

    ops = ["Conv"] if kind == "int8_conv" else ["Conv", "MatMul"]
    quantize_static(
        str(pre),
        str(dst),
        Reader(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=ops,
        per_channel=True,
        reduce_range=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        extra_options={"CalibMovingAverage": True},
    )
    return dst


def accuracy(onnx: Path, animals: list, empty: list) -> dict:
    det = DfineOnnxTileDetector(onnx, min_score=THRESHOLD, size=TILE)
    tp = marks = n = 0
    for p, t in animals:
        b, _ = det(Image.open(p))
        tp += match_iou(b, t, IOU)
        marks += len(b)
        n += len(t)
    false = sum(len(det(Image.open(p))[0]) for p, _ in empty)
    return {
        "recall": round(tp / n, 4),
        "precision_on_tiles_with_animals": round(tp / max(marks, 1), 4),
        "false_marks_per_empty_tile": round(false / len(empty), 4),
        "animals": n,
        "tiles_with_animals": len(animals),
        "empty_tiles": len(empty),
    }


def main() -> int:
    import onnxruntime as ort

    models = storage_path("runs", "phase7", "models")
    final = {
        "D-FINE S (home base)": models / "final_s" / "last.onnx",
        "D-FINE N (drone)": models / "final_n1920" / "last.onnx",
    }
    out: dict = {
        "note": "Laptop CPU, not the drone's computer. Public data.",
        "cpu": platform.processor(),
        "machine": "AMD Ryzen 7 5700U laptop, 16 GB, 8 cores",
        "onnxruntime": ort.__version__,
        "python": platform.python_version(),
        "models": {},
    }
    for name, p in final.items():
        out["models"][name] = {
            "file_mb": round(p.stat().st_size / 1e6, 1),
            "parameters_millions": round(n_params(p) / 1e6, 1),
            "ms_per_tile": {str(t): round(time_tile(p, t), 1) for t in (1, 4, 8)},
        }
        print(name, out["models"][name], flush=True)
    overlap = int(load_config("baselines").require("tile_overlap_px"))
    onboard = int(load_config("baselines").require("onboard_tile_overlap_px"))
    det = DfineOnnxTileDetector(final["D-FINE S (home base)"], min_score=THRESHOLD, size=TILE)
    out["whole_photo"] = {}
    for w, h in ((4000, 3000), (5280, 3956)):
        img = Image.fromarray(
            np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8, endpoint=True)
        )
        t = time.perf_counter()
        detect_full_image(img, det, TILE, overlap)
        out["whole_photo"][f"{w}x{h}"] = {
            "tiles": len(tile_grid(w, h, TILE, overlap)),
            "seconds": round(time.perf_counter() - t, 1),
        }
        out["whole_photo"][f"{w}x{h}"]["onboard_tiles_at_1920_px"] = len(
            tile_grid(1920, round(1920 * h / w), TILE, onboard)
        )
    print(out["whole_photo"], flush=True)

    pack = storage_path("processed", "herdsight_tiles_v1")
    images = pack / "images"
    src = storage_path("runs", "phase2") / "g2-3" / "ref_fold0" / "last.onnx"
    # fold 0's own tiles: the monitor set has its animal tiles; its empty tiles come from the
    # training sets of the other two folds' models, which train on fold 0
    calib = [p for p, _ in tiles_of(pack / "train_fold0.json", images, "animals", N_CALIB)]
    sp = json.loads((REPO_ROOT / "results" / "splits.json").read_text())["icaerus_v2"]["flights"]
    fold0 = {f.replace("/", "__") for f, k in sp.items() if k == "fold0"}
    in_train0 = {
        i["file_name"] for i in json.loads((pack / "train_fold0.json").read_text())["images"]
    }
    animals = tiles_of(pack / "monitor_fold0.json", images, "animals", N_EVAL)
    empties = sorted(
        {
            p
            for k in (1, 2)
            for p, _ in tiles_of(pack / f"train_fold{k}.json", images, "empty", 10**9)
            if "__".join(p.name.split("__")[:2]) in fold0 and p.name not in in_train0
        }
    )
    pick = np.random.default_rng(0).permutation(len(empties))[:N_EVAL]
    empty = [(empties[k], np.zeros((0, 4))) for k in sorted(pick)]
    assert animals and empty and not {p.name for p, _ in animals} & in_train0
    out["int8"] = {"model": "ref_fold0, scored on fold 0", "variants": {}}
    variants = {"fp32": src}
    for kind in ("int8_conv", "int8_conv_matmul", "int8_dynamic"):
        variants[kind] = quantise(src, calib, kind)
    for kind, p in variants.items():
        row = {
            "file_mb": round(p.stat().st_size / 1e6, 1),
            "ms_per_tile_8_threads": round(time_tile(p, 8), 1),
            **accuracy(p, animals, empty),
        }
        out["int8"]["variants"][kind] = row
        print(kind, row, flush=True)
    base = out["int8"]["variants"]["fp32"]
    for kind, row in out["int8"]["variants"].items():
        if kind != "fp32":
            row["speed_up"] = round(base["ms_per_tile_8_threads"] / row["ms_per_tile_8_threads"], 2)
            row["worth_using"] = bool(
                base["recall"] - row["recall"] <= 0.01
                and base["precision_on_tiles_with_animals"] - row["precision_on_tiles_with_animals"]
                <= 0.01
                and row["speed_up"] >= 1.3
            )
    out["int8"]["first_attempt_8_bit_weights"] = {
        "note": "First run, before reduce_range: 8-bit weights overflow on this CPU. Kept for the "
        "record; scored on 18 empty tiles only.",
        "int8_conv_recall": 0.428,
        "int8_conv_matmul_recall": 0.4372,
        "int8_dynamic_recall": 0.79,
    }
    dest = REPO_ROOT / "results" / "speed" / "cpu_speed.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
