<div align="center">

# HerdSight

**Counting cattle from a drone, and warning the farmer when some may be missing.**

[![CI](https://github.com/LukeA77/HerdSight/actions/workflows/ci.yml/badge.svg)](https://github.com/LukeA77/HerdSight/actions/workflows/ci.yml)
[![Simulated mission](https://github.com/LukeA77/HerdSight/actions/workflows/sim-mission.yml/badge.svg)](https://github.com/LukeA77/HerdSight/actions/workflows/sim-mission.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Training data CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-inference-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![PX4 1.17](https://img.shields.io/badge/PX4-1.17-1F6FEB)

![Left: open pasture, 30 of 31 cattle found. Right: a farmyard, 1 of 13 found](docs/figures/hero.jpg)

</div>

I started this because of stock theft. Nobody counts a whole herd every day, so cattle can be gone for a while before anyone notices. HerdSight flies over a camp (a paddock), counts each animal once, and checks the total against the farm's records.

So far it has only run on public drone photos and in simulation. It hasn't flown on a real farm. It also fails in places, and I've put those on this page next to the parts that work.

<div align="center">

![15 seconds: a simulated survey, a drone photo and its marks, two photos counted once, and a farmyard where the detector fails](docs/figures/hero.gif)

<sub>Green is found, blue is found with the box slightly off centre, orange is missed, red is wrong. The counting example comes from the flight with the smallest error.</sub>

</div>

This README is a short overview. The drone, the counting and the alerts each have their own write-up, listed under [The rest of the project](#the-rest-of-the-project).

## Try it

```bash
git clone https://github.com/LukeA77/HerdSight.git && cd HerdSight
pip install -e ".[infer]"
python -m herdsight.demo samples/pasture.jpg
```

You don't need a GPU. It takes a few seconds on a laptop, plus a 42 MB model download the first time. Try `samples/farmyard.jpg` afterwards to watch it struggle.

## Results

![Scorecard: each check with its result, its 95% range and the band that passes](docs/figures/scorecard.svg)

I set the targets before the main work started and kept one farm back to score once at the end. It met one of the seven targets, and 2 of the 15 checks behind them. Most of the misses have the same cause: on a farm it hasn't seen before, the detector finds too few cattle. The [full results](docs/results.md) go through each one.

## The detector

| | |
|---|---|
| Model | D-FINE S, fine-tuned from COCO weights, run as ONNX |
| Input | 640 px tiles at full resolution, so small cattle keep their pixels |
| Training | PyTorch, 72 epochs, 6,985 tiles, 3.4 hours on one RTX 3090 |
| Augmentation | Photometric distortion, zoom-out, IoU crop, flip |
| Also tried | A larger D-FINE and heavier augmentation (no clear gain), rotated boxes (far worse) |
| Laptop CPU | 255 ms per tile, 17 to 29 s per photo |
| INT8 | 40% smaller with the same recall, but slower on this CPU and less precise, so I didn't use it |

![Recall and precision on the held-back farm, under the centre rule and under IoU 0.5](docs/figures/test_farm_rules.svg)

My targets use a stricter rule than usual. The centre of a mark has to land within 9% of the cow's width of the label, where most people would use IoU. The chart shows both. There's more in the [model notes](docs/model.md).

## Data and labelling

```mermaid
flowchart LR
    A["ICAERUS drone photos<br/>four farms"] --> D["Development<br/>3 farms, 1,323 photos<br/>3,392 cattle"]
    A --> T["Held back<br/>1 farm, 62 photos<br/>1,355 cattle"]
    D --> C["Cross-validation<br/>by farm and day"]
    D --> L["Leave one farm out"]
    C --> M["Threshold and<br/>count ranges"]
    M --> F["Scored once"]
    T --> F
```

Photos from one flight always stay on the same side of a split.

The dataset only came with upright boxes. For everything else I worked through a set of review pages by hand: 1,092 questions about whether two pictures show the same cow, 2,179 false alarms, 100 Segment Anything outlines, and 94 cows I labelled again without seeing the first answer. The [labelling notes](docs/annotation.md) explain each job.

![Four of the labelling and review pages](docs/figures/annotation_tools.jpg)

## Where it fails

![Six failures: tree shade, farmyard pens, a tight herd, a dark coat on dark ground, a roof vent and a pale stone](docs/figures/failures.jpg)

Farmyards are the worst. On the held-back farm the detector found 93% of the cattle standing on grass and 51% of those off it (IoU 0.5).

![Share of cattle found on and off grass, crowded and apart](docs/figures/test_farm_misses.svg)

Then there's Derval, a farm that scored far below the others. Dark coats, shade and touching cows all make a cow harder to find, and at Derval they tend to come together: 57% of its cattle have at least two of them, compared with 10% on the other farms. The cows with none of those problems are found almost as often as anywhere else.

![Share of cattle found on Derval and the other farms, by how many of the three problems each animal has](docs/figures/derval.svg)

I had the shadows brightened and the photos run again, in case it was only the light. It found fewer cows. Part of the gap at Derval is still unexplained.

## What I did, and what I learned

This project is my work. I directed it from start to finish: the idea, the targets, what to build next, and when to change direction. I kept questioning the results as they came in, and several of the biggest changes to the project came out of that. I used AI as a tool along the way, mainly to write the code, while the ideas and the direction stayed with me.

I also did the hands-on work described above. I went through all of the labelling and review, checked the true counts for 20 flights, and then counted five of them again blind. When the numbers for one pair of photos didn't agree, I settled it by checking the photos myself.

A few things I'd do differently:

- For a while I blamed most of the misses on crowding. It turned out that my own scoring rule was treating boxes that were slightly off centre as missed cows, and the bigger problem was the farmyard. I'd check the metric much earlier.
- I set the counting target on photos that were mostly empty. Then the test farm had about 22 cattle in every photo, and the target made little sense.
- My blind re-count of five flights came out 28% different from my first count. One person's labels aren't enough.

The detector's network and starting weights come from D-FINE. The [model notes](docs/model.md#what-was-written-for-this-project) list what was written for this project.

## The rest of the project

This page only covers the vision side, and briefly. A lot more has been built, especially around the drone, and it's written up separately:

| Read more | What's in it |
|---|---|
| [The drone](docs/drone.md) | Autonomous survey flights in simulation with ROS 2 and PX4: the mission node, and what happens if it crashes mid-flight |
| [Flying home without GPS](docs/drone.md#returning-home-after-gps-loss-simulation) | The camera recognises the ground it flew over and guides the drone back (it works, but not reliably yet) |
| [Counting at night](docs/drone.md#counting-at-night-with-a-thermal-camera-simulation) | A simulated thermal camera |
| [The farmer's dashboard](docs/drone.md#the-full-mission-and-the-farmers-dashboard) | The whole chain from flight to phone, as a prototype |
| [Counting a whole flight](docs/results.md#counting-a-whole-flight-public-data) | Counting each cow once when it appears in many photos |
| [Deciding when to alert](docs/results.md#deciding-when-to-alert-simulation) | Alert rules tested on 4,000 simulated farms |
| [Learning a new farm](docs/results.md#learning-a-new-farm-from-its-own-photos-public-data) | How much a farm's own photos help |
| [Longer clips](docs/demos.md) | The survey, and two photos counted step by step |
| [Limits](docs/limitations.md) | What it can't do, and what hasn't been tested |
| [65 decisions](docs/decisions.md) | Every choice, with the options and the evidence behind it |

Next I want training photos from farmyards and shade, a fresh farm to test on, and a second person to check the flight counts.

## Repository layout

| Folder | Contents |
|---|---|
| `python/herdsight/` | Detection, counting, evaluation, alerts, dashboard backend, demo |
| `gpu/` | Training and scoring jobs, custom augmentations |
| `scripts/` | Studies, review tools, figures |
| `core/` | C++ port of the geometry and linking (parity-tested, not used in the pipeline yet) |
| `ros2/`, `sim/` | Drone mission and simulation |
| `dashboard/` | Farmer dashboard prototype |
| `docs/`, `configs/`, `results/`, `tests/` | Records, settings, results written by scripts, tests |

## Development

```bash
python -m venv .venv                                       # Python 3.12 or later
.venv/bin/python -m pip install -r requirements-lock.txt   # Windows: .venv\Scripts\python
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/pytest
```

The C++ port builds on Linux with `scripts/build_core.sh`. Datasets and weights are kept outside the repository, and [docs/data.md](docs/data.md) says where they come from.

## Credits and licence

The photos are from ICAERUS grazing cows v2, Institut de l'Elevage, [10.5281/zenodo.11048412](https://doi.org/10.5281/zenodo.11048412) (CC BY 4.0), with marks drawn on. Simulated ground is IGN BD ORTHO (Etalab 2.0). The detector is D-FINE (Apache-2.0). Other models are listed in [docs/licences.md](docs/licences.md).

Copyright (c) 2026 Luke Andrew. All rights reserved. You're welcome to download and run it unmodified to evaluate it, non-commercially. See [LICENSE](LICENSE).
