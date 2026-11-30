"""The README's hero picture, 15-second clip, failure gallery and the demo's sample photos.

Usage: python scripts/make_readme_hero.py

hero.jpg      two close-ups of the held-back farm: one where the detector does well
              (photo_detections.jpg) and one where it does not (photo_farmyard.jpg).
hero.gif      15 seconds: the simulated survey, a drone photo and its marks, two photos counted
              once, and the farmyard.
failures.jpg  six kinds of failure, each chosen by a rule, from stored predictions.
samples/      two crops of held-back farm photos for `python -m herdsight.demo` (CC BY 4.0).
Public data, and simulation for the survey; not field results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from herdsight.data.icaerus import default_root, iter_images  # noqa: E402
from herdsight.utils.paths import storage_path  # noqa: E402
from phase7_failures_iou import crowded_mask, match_pairs  # noqa: E402
from score_baseline import load_preds  # noqa: E402

FIG = REPO_ROOT / "docs" / "figures"
SAMPLES = REPO_ROOT / "samples"
W, H, STRIP = 800, 450, 64
BG = (24, 28, 32)
FONT_DIRS = (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"))


def font(size: int) -> ImageFont.FreeTypeFont:
    for d in FONT_DIRS:
        for name in ("segoeuib.ttf", "DejaVuSans-Bold.ttf"):
            if (d / name).exists():
                return ImageFont.truetype(str(d / name), size)
    raise SystemExit("no font found")


def fit(img: Image.Image, w: int, h: int) -> Image.Image:
    """Resize to cover w x h and crop the middle."""
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def frame(pic: Image.Image, caption: str) -> Image.Image:
    out = Image.new("RGB", (W, H + STRIP), BG)
    out.paste(pic, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((20, H + 18), caption, font=font(21), fill=(255, 255, 255))
    return out


def detections() -> tuple[Image.Image, Image.Image, dict]:
    """The held-back farm close-up of photo_detections.jpg, plain and with its marks."""
    info = json.loads((REPO_ROOT / "results" / "readme_photos.json").read_text())["best"]
    marked = Image.open(FIG / "photo_detections.jpg").convert("RGB")
    marked = marked.crop((0, 0, marked.width, marked.height - 56))  # without the key strip
    key = info["image"]
    path = next(
        s.path
        for s, _ in iter_images(default_root(), with_metadata=False)
        if f"{s.farm}/{s.flight}/{s.path.name}" == key
    )
    full = cv2.imread(str(path))
    small = cv2.cvtColor(np.asarray(marked.resize((1800, 1012))), cv2.COLOR_RGB2BGR)
    # the close-up's place in the photo: the window the marks were cut from
    f = 0.25
    r = cv2.matchTemplate(
        cv2.resize(full, None, fx=f, fy=f),
        cv2.resize(small, None, fx=f, fy=f),
        cv2.TM_CCOEFF_NORMED,
    )
    _, _, _, (x, y) = cv2.minMaxLoc(r)
    x, y = int(x / f), int(y / f)
    plain = cv2.cvtColor(full[y : y + 1012, x : x + 1800], cv2.COLOR_BGR2RGB)
    return Image.fromarray(plain), marked, info


def gif_frames(path: Path, which: list[int]) -> list[Image.Image]:
    im = Image.open(path)
    fr = [f.copy().convert("RGB") for f in ImageSequence.Iterator(im)]
    return [fr[k].crop((0, 0, 800, 450)) for k in which]


def farmyard() -> Image.Image:
    """photo_farmyard.jpg without its key strip."""
    img = Image.open(FIG / "photo_farmyard.jpg").convert("RGB")
    return img.crop((0, 0, img.width, round(img.width * 9 / 16)))


def make_clip(plain: Image.Image, marked: Image.Image, info: dict) -> None:
    demos = json.loads((REPO_ROOT / "results" / "readme_demos.json").read_text())
    demo, c, y = demos["count"], info["best"]["close_up"], info["farmyard"]["close_up"]
    n = sum(1 for _ in ImageSequence.Iterator(Image.open(FIG / "demo_1_survey.gif")))
    picks = [round(k * (n - 2) / 11) for k in range(12)]
    survey = gif_frames(FIG / "demo_1_survey.gif", picks)
    both, lined, new = gif_frames(FIG / "demo_2_count.gif", [5, 10, 13])
    seq = [(frame(p, "The drone surveys a camp (simulation)"), 250) for p in survey]
    seq += [
        (frame(fit(plain, W, H), "A real photo of a farm the detector never trained on"), 1700),
        (
            frame(
                fit(marked, W, H),
                f"It finds {c['found']} of {c['animals']} cattle in this one",
            ),
            2300,
        ),
        (frame(both, "Two photos overlap, so many cows appear twice"), 1700),
        (frame(lined, f"{demo['lines']} are linked, so they are counted once"), 1700),
        (
            frame(new, f"It counts {demo['count']}; the checked count is {demo['checked_count']}"),
            2100,
        ),
        (
            frame(
                fit(farmyard(), W, H),
                f"Where it breaks: {y['found']} of {y['animals']} found in a farmyard pen",
            ),
            2500,
        ),
    ]
    frames = [f.quantize(128, dither=Image.Dither.NONE) for f, _ in seq]
    frames[0].save(
        FIG / "hero.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[d for _, d in seq],
        loop=0,
        optimize=True,
        disposal=1,
    )
    print("hero.gif", sum(d for _, d in seq) / 1000, "s", (FIG / "hero.gif").stat().st_size)


def label(img: np.ndarray, text: str, w: int = 460, h: int = 300) -> np.ndarray:
    pic = fit(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), w, h)
    out = Image.new("RGB", (w, h + 40), (250, 250, 250))
    out.paste(pic, (0, 0))
    ImageDraw.Draw(out).text((10, h + 8), text, font=font(17), fill=(30, 34, 40))
    return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


def darkest_missed() -> np.ndarray:
    """The darkest missed animal standing apart on the farms left out of training (not Derval)."""
    g6 = json.loads((REPO_ROOT / "results" / "phase2" / "g6_lofo.json").read_text())
    thr = g6["operating_thresholds_lofo"]
    best: tuple = (999.0, None, None)
    for farm in ("Jalogny", "Mauron"):
        preds: dict = {}
        for p in storage_path("runs", "baselines", f"dfine_g6ref_{farm}").glob("fold*.jsonl"):
            preds |= load_preds(p)
        for s, problem in iter_images(default_root(), with_metadata=False):
            if s.farm != farm or problem is not None or not len(s.boxes_xyxy):
                continue
            t = np.asarray(s.boxes_xyxy, float).reshape(-1, 4)
            b, sc = preds[f"{s.farm}/{s.flight}/{s.path.name}"]
            missed = np.ones(len(t), bool)
            missed[match_pairs(b[sc >= float(thr[farm])], t, 0.5)[:, 1]] = False
            missed &= ~crowded_mask(t)
            if not missed.any():
                continue
            grey = cv2.imread(str(s.path), cv2.IMREAD_GRAYSCALE)
            for j in np.nonzero(missed)[0]:
                x0, y0, x1, y1 = (int(v) for v in t[j])
                edge = min(x0, y0, grey.shape[1] - x1, grey.shape[0] - y1)
                v = float(np.median(grey[y0:y1, x0:x1])) if edge > 120 else 999.0
                if v < best[0]:
                    best = (v, s.path, t[j])
    img = cv2.imread(str(best[1]))
    x0, y0, x1, y1 = (int(v) for v in best[2])
    cx, cy, r = (x0 + x1) // 2, (y0 + y1) // 2, 150
    cv2.circle(img, (cx, cy), max(x1 - x0, y1 - y0) // 2 + 8, (40, 140, 240), 4)
    return img[max(0, cy - 100) : cy + 100, max(0, cx - r) : cx + r]


def gallery() -> None:
    derval = cv2.imread(str(FIG / "photo_derval.jpg"))
    h, w = derval.shape[:2]
    derval = derval[int(h * 0.36) : int(h * 0.87), int(w * 0.63) : int(w * 0.86)]
    yard = cv2.imread(str(FIG / "photo_farmyard.jpg"))[60:545, 330:760]
    crowd = cv2.imread(str(FIG / "photo_crowded.jpg"))[500:787, 1000:1400]
    wrong = cv2.imread(str(FIG / "photo_wrong_marks.jpg"))
    t = wrong.shape[1] // 4
    vent, stone = wrong[:t, :t], wrong[t : 2 * t, :t]
    tiles = [
        label(derval, "Tree shade and touching cows (Derval)"),
        label(yard, "Farmyard pens, on mud"),
        label(crowd, "Tight herd: some missed, some doubled"),
        label(darkest_missed(), "Dark coat on dark ground"),
        label(vent, "Not a cow: roof vent"),
        label(stone, "Not a cow: pale stone"),
    ]
    tiles = [
        cv2.copyMakeBorder(x, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in tiles
    ]
    out = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(FIG / "failures.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 84])


def samples() -> None:
    SAMPLES.mkdir(exist_ok=True)
    info = json.loads((REPO_ROOT / "results" / "readme_photos.json").read_text())
    paths = {
        f"{s.farm}/{s.flight}/{s.path.name}": (s.path, np.asarray(s.boxes_xyxy, float))
        for s, _ in iter_images(default_root(), with_metadata=False)
    }
    for tag, name in (("best", "pasture.jpg"), ("farmyard", "farmyard.jpg")):
        path, t = paths[info[tag]["image"]]
        img = Image.open(path).convert("RGB")
        cx, cy = np.median((t[:, :2] + t[:, 2:]) / 2, axis=0)
        x = int(np.clip(cx - 960, 0, img.width - 1920))
        y = int(np.clip(cy - 720, 0, img.height - 1440))
        img.crop((x, y, x + 1920, y + 1440)).save(SAMPLES / name, quality=88)
        print(name, (SAMPLES / name).stat().st_size)


def main() -> int:
    plain, marked, _ = detections()
    info = json.loads((REPO_ROOT / "results" / "readme_photos.json").read_text())
    hero = Image.new("RGB", (1400, 391 + 44), (255, 255, 255))
    d = ImageDraw.Draw(hero)
    for x, img, tag, text in (
        (0, marked, "best", "Open pasture"),
        (705, farmyard(), "farmyard", "Farmyard"),
    ):
        c = info[tag]["close_up"]
        hero.paste(fit(img, 695, 391), (x, 0))
        d.text(
            (x + 4, 400), f"{text}: {c['found']} of {c['animals']} found", font=font(22), fill=BG
        )
    hero.save(FIG / "hero.jpg", quality=86)
    make_clip(plain, marked, info)
    gallery()
    samples()
    return 0


if __name__ == "__main__":
    sys.exit(main())
