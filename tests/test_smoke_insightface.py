"""Unit tests for pipeline/test_insightface.py.

Run from the project root with:
    .venv/bin/python -m pytest tests/ -v

The smoke script was split into small single-purpose functions (read_image,
build_face_app, format_face) so each can be tested without running the real
~300 MB InsightFace model:
  - read_image      is tested against real tiny images written to a temp dir.
  - build_face_app  has its heavy FaceAnalysis dependency replaced with a fake
                    that just records how it was called ("monkeypatched").
  - format_face     is a pure function, tested with a plain stand-in object.

Naming note: the module under test is itself called test_insightface.py, so
this file is named test_smoke_insightface.py to avoid a name clash when pytest
imports both.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

# pipeline/ isn't on the import path by default; add it so the import below
# works. (Mirrors tests/test_fetch_sample_dataset.py.)
PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import test_insightface as mod  # noqa: E402  (import after sys.path tweak)


# --- read_image --------------------------------------------------------------
# tmp_path is a pytest fixture: a fresh empty temp dir, unique per test and
# cleaned up automatically. We never touch the real photos/ folder.

def test_read_image_returns_array_for_valid_image(tmp_path):
    """A real, decodable image should come back as a numpy array of the right
    shape (height, width, 3 colour channels)."""
    img_path = tmp_path / "valid.png"
    # A 4x6 black image: 4 rows, 6 cols, 3 channels.
    cv2.imwrite(str(img_path), np.zeros((4, 6, 3), dtype=np.uint8))

    out = mod.read_image(img_path)

    assert out is not None
    assert out.shape == (4, 6, 3)


def test_read_image_returns_none_when_missing(tmp_path, capsys):
    """A path that doesn't exist returns None and explains why on stderr."""
    out = mod.read_image(tmp_path / "does_not_exist.jpg")

    assert out is None
    assert "not found" in capsys.readouterr().err


def test_read_image_returns_none_for_corrupt_file(tmp_path, capsys):
    """A file that exists but isn't a real image returns None (decode failure)."""
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"this is not an image")

    out = mod.read_image(bad)

    assert out is None
    assert "could not decode" in capsys.readouterr().err


# --- build_face_app ----------------------------------------------------------
# We never want to construct the real model (slow, needs a ~300 MB download).
# So we swap mod.FaceAnalysis for a fake that records how it was called, then
# assert build_face_app passes the right arguments through.

class _FakeApp:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.prepare_kwargs = None

    def prepare(self, **kwargs):
        self.prepare_kwargs = kwargs


def test_build_face_app_uses_cpu_and_defaults(monkeypatch):
    monkeypatch.setattr(mod, "FaceAnalysis", _FakeApp)

    app = mod.build_face_app()

    # Constructed with the default model pack on the CPU provider.
    assert app.init_kwargs["name"] == mod.DEFAULT_MODEL
    assert app.init_kwargs["providers"] == [mod.CPU_PROVIDER]
    # prepare() called with the CPU ctx_id and the default detection size.
    assert app.prepare_kwargs["ctx_id"] == mod.CPU_CTX_ID
    assert app.prepare_kwargs["det_size"] == mod.DET_SIZE


def test_build_face_app_passes_overrides(monkeypatch):
    monkeypatch.setattr(mod, "FaceAnalysis", _FakeApp)

    app = mod.build_face_app(name="custom_pack", det_size=(320, 320))

    assert app.init_kwargs["name"] == "custom_pack"
    assert app.prepare_kwargs["det_size"] == (320, 320)


# --- format_face -------------------------------------------------------------
# A pure function: give it a face-like object, get a string back. We use a
# SimpleNamespace as a lightweight stand-in for a real InsightFace Face.

def _fake_face(sex="M", age=30):
    return SimpleNamespace(
        bbox=[10.9, 20.1, 110.5, 220.7],   # floats -> truncated to ints in output
        normed_embedding=SimpleNamespace(shape=(512,), dtype="float32"),
        det_score=0.98765,
        sex=sex,
        age=age,
    )


def test_format_face_includes_core_fields():
    text = mod.format_face(_fake_face(), index=1)

    assert "Face 1:" in text
    # bbox floats are truncated to ints.
    assert "(10, 20) -> (110, 220)" in text
    # det_score formatted to 4 decimal places.
    assert "0.9877" in text
    assert "shape=(512,)" in text
    assert "dtype=float32" in text


def test_format_face_includes_sex_and_age_when_present():
    text = mod.format_face(_fake_face(sex="F", age=42), index=2)
    assert "est. sex/age: F / 42" in text


def test_format_face_omits_sex_and_age_when_missing():
    """If sex/age weren't estimated, that line is left out entirely."""
    text = mod.format_face(_fake_face(sex=None, age=None), index=1)
    assert "est. sex/age" not in text
