"""Unit tests for pipeline/fetch_sample_dataset.py.

Run from the project root with:
    .venv/bin/python -m pytest tests/ -v

These tests exercise the small, single-purpose functions we split out of main()
(parse_args, count_jpegs, format_summary) plus the loop logic in fetch_synthetic.
None of them touch the network or download anything — anything slow or external
is replaced with a stand-in ("monkeypatched"), so the suite runs in milliseconds.
"""

import sys
from pathlib import Path

import pytest
import requests

# The module we want to test lives in pipeline/, which isn't on Python's import
# path by default. We add it here so `import fetch_sample_dataset` works. (A
# conftest.py could do this too, but doing it inline keeps everything in one file
# while you're learning.)
PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import fetch_sample_dataset as mod  # noqa: E402  (import after sys.path tweak)


# --- parse_args --------------------------------------------------------------
# parse_args turns a list of command-line strings into an object with attributes.

def test_parse_args_uses_defaults_when_no_flags():
    """With no flags passed, we should get the documented default values."""
    args = mod.parse_args([])  # empty list = "user typed no options"
    assert args.synthetic == 10
    assert args.people == 3
    assert args.per_person == 5


def test_parse_args_reads_overrides():
    """Values passed on the command line should override the defaults."""
    args = mod.parse_args(["--synthetic", "3", "--people", "2", "--per-person", "4"])
    assert args.synthetic == 3
    assert args.people == 2
    # Note the dashed flag "--per-person" becomes the attribute "per_person".
    assert args.per_person == 4


def test_parse_args_rejects_non_integer():
    """type=int means a non-number should be rejected, not silently accepted.

    argparse signals a bad value by calling sys.exit, which raises SystemExit;
    pytest.raises asserts that this is exactly what happens.
    """
    with pytest.raises(SystemExit):
        mod.parse_args(["--synthetic", "not-a-number"])


# --- count_jpegs -------------------------------------------------------------
# tmp_path is a pytest "fixture": a fresh empty temporary directory, unique to
# each test and cleaned up automatically. We never touch the real photos/ folder.

def test_count_jpegs_counts_jpg_and_jpeg(tmp_path):
    """Only .jpg and .jpeg files should be counted; other files ignored."""
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpeg").write_bytes(b"x")
    (tmp_path / "c.png").write_bytes(b"x")   # not a jpeg -> ignored
    (tmp_path / "notes.txt").write_bytes(b"x")  # not an image -> ignored
    assert mod.count_jpegs(tmp_path) == 2


def test_count_jpegs_empty_directory_is_zero(tmp_path):
    """An empty directory has zero jpegs."""
    assert mod.count_jpegs(tmp_path) == 0


# --- format_summary ----------------------------------------------------------
# A pure function: same inputs always give the same string, nothing else happens.

def test_format_summary_includes_all_counts():
    summary = mod.format_summary(n_syn=4, n_lfw=6, total=10)
    assert "4 synthetic" in summary
    assert "6 LFW" in summary
    assert "10 jpegs" in summary


# --- fetch_synthetic (the loop logic) ----------------------------------------
# We don't want a real download here. Because we earlier split the actual
# download into download_synthetic_face, we can REPLACE that one function with a
# fake and test the loop's skip/count/error behaviour on its own.

def test_fetch_synthetic_skips_existing_and_downloads_rest(tmp_path, monkeypatch):
    """Files that already exist are counted but NOT re-downloaded; missing ones
    are downloaded exactly once."""
    # Point the module at our temporary folder instead of the real photos/.
    monkeypatch.setattr(mod, "PHOTOS_DIR", tmp_path)
    # Don't actually sleep between "downloads" — keep the test instant.
    monkeypatch.setattr(mod.time, "sleep", lambda _seconds: None)

    # Pre-create the file for image #1 so it counts as "already exists".
    (tmp_path / "synthetic_01.jpg").write_bytes(b"already here")

    # Replace the real downloader with a fake that just records which files it
    # was asked to create, and writes a stub file so .stat() works afterwards.
    downloaded = []

    def fake_download(dest):
        downloaded.append(dest.name)
        dest.write_bytes(b"fake image bytes")

    monkeypatch.setattr(mod, "download_synthetic_face", fake_download)

    saved = mod.fetch_synthetic(3)

    # All 3 are accounted for (1 skipped + 2 downloaded).
    assert saved == 3
    # The pre-existing one was NOT downloaded again; only 02 and 03 were.
    assert downloaded == ["synthetic_02.jpg", "synthetic_03.jpg"]


def test_fetch_synthetic_does_not_count_failed_downloads(tmp_path, monkeypatch):
    """If a download raises, that image must not be counted as saved."""
    monkeypatch.setattr(mod, "PHOTOS_DIR", tmp_path)
    monkeypatch.setattr(mod.time, "sleep", lambda _seconds: None)

    def always_fails(dest):
        raise requests.RequestException("simulated network error")

    monkeypatch.setattr(mod, "download_synthetic_face", always_fails)

    saved = mod.fetch_synthetic(2)

    assert saved == 0  # both failed, nothing saved
