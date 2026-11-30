"""The one-command demo: whole run with a stand-in detector, and the download checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from herdsight import demo


class OneCowPerTile:
    """Stands in for the ONNX detector: one box in the middle of every tile."""

    def __init__(self, *_: object, **__: object) -> None:
        pass

    def __call__(self, tile: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        x, y = tile.width / 2, tile.height / 2
        return np.array([[x - 20, y - 10, x + 20, y + 10]]), np.array([0.9])


def test_demo_marks_a_photo_and_prints_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(demo, "DfineOnnxTileDetector", OneCowPerTile)
    photo = tmp_path / "field.jpg"
    Image.new("RGB", (640, 640), (60, 120, 50)).save(photo)
    assert demo.main([str(photo), "--weights", "unused.onnx"]) == 0
    assert "1 cattle found in field.jpg" in capsys.readouterr().out
    assert (tmp_path / "field_marked.jpg").exists()


def test_download_with_the_wrong_hash_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERDSIGHT_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "source.onnx"
    source.write_bytes(b"not the model")
    with pytest.raises(SystemExit, match="SHA-256"):
        demo.get_weights(source.as_uri(), expected="0" * 64)


def test_a_matching_download_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setenv("HERDSIGHT_CACHE", str(cache))
    source = tmp_path / "model.onnx"
    source.write_bytes(b"model bytes")
    path = demo.get_weights(source.as_uri(), expected=demo.sha256(source))
    assert path.parent == cache and path.read_bytes() == b"model bytes"
