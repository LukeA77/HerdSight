import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "phase7_failures_iou", Path(__file__).parents[1] / "scripts" / "phase7_failures_iou.py"
)
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)

COW = np.array([[0.0, 0, 40, 20]])
NONE = np.zeros((0, 4))


def outcome(kept, low=NONE, low_score=(), true=COW, centre_ok=(False,)):
    return pf.animal_outcomes(kept, low, np.array(low_score), true, np.array(centre_ok), 0.5)


def test_box_off_centre_is_found_not_missed():
    out, hit, _ = outcome(np.array([[4.0, 0, 44, 20]]))
    assert out == ["found_centre_off"] and hit.tolist() == [True]


def test_one_box_over_two_animals_finds_only_one():
    two = np.array([[0.0, 0, 40, 20], [0, 20, 40, 40]])
    out, hit, _ = outcome(np.array([[0.0, 0, 40, 40]]), true=two, centre_ok=(False, False))
    assert sorted(out) == ["found_centre_off", "not_found"] and hit.sum() == 1


def test_low_scoring_box_is_below_cutoff_with_its_score():
    out, _, score = outcome(NONE, low=COW, low_score=[0.3])
    assert out == ["below_cutoff"] and np.isclose(score[0], 0.3)


def test_mark_kinds():
    true = np.array([[0.0, 0, 40, 20], [100, 0, 140, 20]])
    kept = np.array([[0.0, 0, 40, 20], [2, 0, 42, 20], [120, 0, 160, 20], [500, 500, 540, 520]])
    hit = np.array([True, False, False, False])
    kinds = pf.mark_kinds(kept, hit, true, np.array([True, False]))
    assert kinds == ["duplicate", "badly_placed", "away_from_cattle"]


def test_green_share_reads_the_ground_and_not_the_animal():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, :100] = (40, 160, 60)  # grass on the left (blue, green, red)
    img[:, 100:] = (50, 60, 75)  # mud on the right
    true = np.array([[40.0, 40, 60, 60], [140, 40, 160, 60]])
    img[40:60, 140:160] = (40, 160, 60)  # a green animal must not count as ground
    assert np.allclose(pf.green_share(img, true), [1.0, 0.0])
