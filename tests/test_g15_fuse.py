import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "g15_fuse", Path(__file__).parents[1] / "scripts" / "g15_fuse.py"
)
g15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g15)


def test_same_animal_in_two_passes_becomes_one_box_with_full_score():
    a = (np.array([[0, 0, 10, 10]]), np.array([0.9]))
    b = (np.array([[1, 0, 11, 10]]), np.array([0.7]))
    boxes, scores = g15.fuse([a, b])
    assert boxes.shape == (1, 4)
    assert np.isclose(scores[0], 0.8)
    assert np.allclose(boxes[0], [(0.9 * 0 + 0.7 * 1) / 1.6, 0, (0.9 * 10 + 0.7 * 11) / 1.6, 10])


def test_box_found_by_one_pass_of_four_keeps_a_quarter_of_its_score():
    empty = (np.zeros((0, 4)), np.zeros(0))
    one = (np.array([[50, 50, 60, 60]]), np.array([0.8]))
    boxes, scores = g15.fuse([one, empty, empty, empty])
    assert len(boxes) == 1 and np.isclose(scores[0], 0.2)


def test_touching_animals_stay_separate():
    two = (np.array([[0, 0, 10, 10], [10, 0, 20, 10]]), np.array([0.9, 0.8]))
    boxes, _ = g15.fuse([two, two])
    assert len(boxes) == 2


def test_no_boxes_at_all():
    empty = (np.zeros((0, 4)), np.zeros(0))
    boxes, scores = g15.fuse([empty, empty])
    assert boxes.shape == (0, 4) and scores.shape == (0,)
