"""Unit tests for pipeline/ingest.py.

Run from the project root with:
    .venv/bin/python -m pytest tests/test_ingest.py -v

Each test builds real (tiny) images in tmp_path with Pillow and writes to a
throwaway database, so the real photos/, thumbs/, and data/faces.db are never
touched. Thumbnails are redirected into tmp_path via the thumbs_dir argument.
"""

import sys
from pathlib import Path

import pytest
from PIL import Image

PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import db       # noqa: E402
import ingest   # noqa: E402


# --- shared helpers ----------------------------------------------------------

def _make_image(path: Path, size=(64, 48), color=(123, 50, 200)) -> Path:
    """Write a simple solid-color image to `path` and return it."""
    Image.new("RGB", size, color).save(path)
    return path


@pytest.fixture
def conn(tmp_path):
    """A fresh database with the schema created, cleaned up afterwards."""
    connection = db.connect(tmp_path / "test.db")
    db.init_db(connection)
    yield connection
    connection.close()


# --- iter_image_files --------------------------------------------------------

def test_iter_image_files_finds_only_images_recursively(tmp_path):
    """Images (any subfolder) are found; non-images are ignored."""
    _make_image(tmp_path / "a.jpg")
    _make_image(tmp_path / "b.PNG")              # extension match is case-insensitive
    (tmp_path / "notes.txt").write_text("hi")    # not an image -> ignored
    nested = tmp_path / "sub"
    nested.mkdir()
    _make_image(nested / "c.jpeg")               # found via recursion

    found = {p.name for p in ingest.iter_image_files(tmp_path)}
    assert found == {"a.jpg", "b.PNG", "c.jpeg"}


# --- compute_file_hash -------------------------------------------------------

def test_identical_contents_hash_equal_different_contents_differ(tmp_path):
    same_a = tmp_path / "a.bin"
    same_b = tmp_path / "b.bin"
    different = tmp_path / "c.bin"
    same_a.write_bytes(b"identical bytes")
    same_b.write_bytes(b"identical bytes")
    different.write_bytes(b"other bytes")

    assert ingest.compute_file_hash(same_a) == ingest.compute_file_hash(same_b)
    assert ingest.compute_file_hash(same_a) != ingest.compute_file_hash(different)


# --- read_dimensions ---------------------------------------------------------

def test_read_dimensions_returns_width_then_height(tmp_path):
    img = _make_image(tmp_path / "x.jpg", size=(120, 90))
    assert ingest.read_dimensions(img) == (120, 90)


# --- EXIF date parsing -------------------------------------------------------

def test_exif_datetime_to_iso_converts_valid_string():
    assert ingest._exif_datetime_to_iso("2021:07:04 13:30:00") == "2021-07-04T13:30:00"


def test_exif_datetime_to_iso_returns_none_for_garbage():
    assert ingest._exif_datetime_to_iso("not a date") is None


def test_read_taken_at_is_none_when_no_exif(tmp_path):
    """A plain Pillow-created image has no EXIF date, so we expect None."""
    img = _make_image(tmp_path / "x.jpg")
    assert ingest.read_taken_at(img) is None


# --- make_thumbnail ----------------------------------------------------------

def test_make_thumbnail_shrinks_longest_side_and_keeps_ratio(tmp_path):
    src = _make_image(tmp_path / "big.jpg", size=(800, 400))
    dest = tmp_path / "thumb.jpg"

    ingest.make_thumbnail(src, dest)

    assert dest.is_file()
    with Image.open(dest) as thumb:
        w, h = thumb.size
    assert max(w, h) <= ingest.THUMB_MAX_PX   # longest side capped
    assert w == 2 * h                          # 800x400 ratio (2:1) preserved


# --- ingest_one (skip-if-already-ingested) -----------------------------------

def test_ingest_one_adds_then_skips_same_file(tmp_path, conn):
    # Send thumbnails into tmp_path instead of the real thumbs/ folder.
    thumbs = tmp_path / "thumbs"
    img = _make_image(tmp_path / "p.jpg", size=(100, 100))

    first = ingest.ingest_one(conn, img, thumbs)
    second = ingest.ingest_one(conn, img, thumbs)   # same content -> should be skipped

    assert first == ingest.RESULT_ADDED
    assert second == ingest.RESULT_SKIPPED
    assert db.count_photos(conn) == 1       # only inserted once

    row = db.get_photo_by_hash(conn, ingest.compute_file_hash(img))
    assert row["filename"] == "p.jpg"
    assert row["width"] == 100
    assert Path(row["thumb_path"]).is_file()   # thumbnail actually written


# --- ingest_folder ------------------------------------------------------------

def test_ingest_folder_counts_and_rerun_skips_everything(tmp_path, conn):
    thumbs = tmp_path / "thumbs"
    photos = tmp_path / "photos"
    photos.mkdir()
    _make_image(photos / "one.jpg", color=(10, 20, 30))
    _make_image(photos / "two.jpg", color=(200, 100, 50))
    (photos / "ignore.txt").write_text("not an image")

    added, skipped, failed = ingest.ingest_folder(conn, photos, thumbs)
    assert (added, skipped, failed) == (2, 0, 0)

    # Running again should add nothing and skip both.
    added2, skipped2, failed2 = ingest.ingest_folder(conn, photos, thumbs)
    assert (added2, skipped2, failed2) == (0, 2, 0)
    assert db.count_photos(conn) == 2


def test_ingest_folder_continues_past_a_corrupt_file(tmp_path, conn):
    thumbs = tmp_path / "thumbs"
    photos = tmp_path / "photos"
    photos.mkdir()
    _make_image(photos / "a_good.jpg", color=(10, 20, 30))
    (photos / "b_corrupt.jpg").write_bytes(b"this is not really a jpeg")
    _make_image(photos / "c_good.jpg", color=(200, 100, 50))   # sorts AFTER the bad one

    added, skipped, failed = ingest.ingest_folder(conn, photos, thumbs)

    assert (added, skipped, failed) == (2, 0, 1)
    assert db.count_photos(conn) == 2   # the file after the corrupt one was still ingested


def test_ingest_folder_logs_failure_as_error_and_success_as_info(tmp_path, conn, caplog):
    import logging
    photos = tmp_path / "photos"
    photos.mkdir()
    _make_image(photos / "good.jpg")
    (photos / "bad.jpg").write_bytes(b"not a jpeg")

    with caplog.at_level(logging.INFO, logger="ingest"):
        ingest.ingest_folder(conn, photos, tmp_path / "thumbs")

    by_level = {(r.levelname, r.getMessage()) for r in caplog.records}
    assert ("INFO", "added: good.jpg") in by_level
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "bad.jpg" in errors[0]
