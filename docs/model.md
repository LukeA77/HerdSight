# The detector

## Summary

| | Home base | On the drone (herd spotting) |
|---|---|---|
| Model | D-FINE S, HGNetv2 backbone | D-FINE N |
| Input | 640 px tiles cut from the photo at full resolution, 192 px overlap | 640 px tiles of the photo reduced to 1,920 px, 64 px overlap |
| Starting weights | COCO, from the D-FINE authors | COCO, from the D-FINE authors |
| Training tiles | 6,985 (7,233 cattle; one empty tile for each tile with cattle) | 2,824 |
| Schedule | 72 epochs, augmentation off for the last 6, batch 16 | the same |
| Optimiser | AdamW, learning rate scaled from the authors' by batch size, mixed precision | the same |
| Augmentation | photometric distortion, zoom-out, IoU crop, horizontal flip | the same |
| Checkpoint | the last one; none is selected on any test or validation set | the same |
| Trained on | one rented RTX 3090, 3.4 hours | the same GPU, 1.3 hours |
| Threshold | 0.8, set on cross-validation predictions | 0.64 |

Training runs on PyTorch. The final models are exported to ONNX and run with ONNX Runtime.

## Why D-FINE S

![Detectors compared](figures/models_compared.svg)

- **D-FINE M** is larger and not clearly better in the same cross-validation, so the smaller one is used.
- **Heavier augmentation** (pasting cattle into groups, darkening, shadows, blur, quarter turns) made no difference to
  centre AP, nor did a second recipe aimed at dark coats and tight groups on farms left out of training.
- **RTMDet-R**, a rotated-box detector, was far behind.
- **OWLv2** was tried without training as a floor, on a 10% sample of the photos.
- Longer training (220 epochs, the authors' schedule) was tried on a training-side hold-out and not adopted.

Model size matters because the photos are large: a 5280 × 3956 px photo is 108 tiles.

## What was written for this project

| From others | Written for this project |
|---|---|
| D-FINE: the network, losses, training loop and COCO weights (Apache-2.0, pinned commit) | Tiling at full resolution, and merging so the overlap never counts an animal twice (`python/herdsight/detect/`) |
| PyTorch, ONNX Runtime, OpenCV, NumPy, SciPy | Custom PyTorch augmentations that plug into D-FINE: copy-paste groups, coat darkening inside an animal's outline, outline pasting, shadows (`gpu/dfine_ops.py`) |
| Segment Anything, for outlines only | Training and scoring jobs, with resumable runs, hashes and a cost log (`gpu/`) |
| RTMDet-R and OWLv2, for comparison | Hard-negative mining with no leakage between folds (`scripts/mine_hard_negatives.py`) |
| | The evaluation: centre and IoU matching, average precision, bootstrap intervals, conformal count ranges (`python/herdsight/evaluate/`) |
| | Counting across photos: image alignment, same-animal scoring and joining (`python/herdsight/count/`) |

## Speed and size

Laptop CPU (Ryzen 7 5700U, 8 threads, ONNX Runtime). This is not the drone's computer.

| | File | Parameters | Time per 640 px tile |
|---|---|---|---|
| D-FINE S | 41.6 MB | 10.2 million | 255.4 ms |
| D-FINE N | 15.4 MB | 3.7 million | 119.4 ms |

A whole 4000 × 3000 px photo (63 tiles) takes 17.2 s with D-FINE S, and a 5280 × 3956 px photo (108 tiles) 28.7 s. That
is fine for counting at home base after a flight and far too slow to run on the drone, which is why the drone uses the
smaller model on a reduced photo.

![INT8 against FP32 on a laptop CPU](figures/int8.svg)

INT8 makes the file about 40% smaller and keeps the recall, but on this CPU it is slower, not faster, and precision falls
by about 0.025. I had set the rule beforehand: use it only if recall and precision each fall by at most 0.01 and it is at least 1.3 times as
fast. It fails, so the models stay FP32. The first attempt lost half the recall: this CPU has no VNNI instructions, and
8-bit weights overflow there unless the range is reduced to 7 bits. On hardware with VNNI, or an integrated accelerator,
the answer could be different. (`scripts/speed_study.py`, `results/speed/cpu_speed.json`)

## Licence

See `docs/licences.md`. The weights are for evaluation only.
