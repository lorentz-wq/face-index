"""Unit tests for pipeline/detect_embed.py.

Run from the project root with:
    .venv/bin/python -m pytest tests/test_detect_embed.py -v

--- Why we use fake models in these tests ---
InsightFace downloads ~200 MB of weights on first use and takes several seconds
to initialise. A test that needs all that just to check "did we store the bbox
correctly?" would be unreasonably slow and require an internet connection.

Instead, we define _FakeModel and _FakeFace below: simple Python classes that
look like the real InsightFace objects but return hard-coded values. This is
called "mocking" — we test OUR code in isolation, not the model library.

The real model is tested indirectly when you actually run detect_embed.py on
real photos — that's your integration test (the "eyeball the crops" step in
the checkpoint).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Add pipeline/ to the import path so we can do "import db" and "import detect_embed"
# without installing them as packages.
PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import db              # noqa: E402 (import after sys.path tweak is intentional)
import detect_embed    # noqa: E402


# =============================================================================
# Test doubles (fake model + fake face)
# =============================================================================

class _FakeFace:
    """Mimics a single face object returned by InsightFace's model.get().

    The real face object has many more attributes (landmarks, pose, etc.), but
    detect_embed.py only reads .bbox, .embedding, and .det_score — so those are
    the only ones our fake needs to provide.
    """
    def __init__(self, bbox, det_score=0.99):
        # Use float32 to match what the real model returns.
        self.bbox = np.array(bbox, dtype=np.float32)
        # A real embedding is 512 meaningful floats; here they're all 1.0.
        # We don't care about the VALUES in these tests — just that the bytes
        # are stored and can be round-tripped back to an array of the right shape.
        self.embedding = np.ones(512, dtype=np.float32)
        self.det_score = det_score


class _FakeModel:
    """Mimics the InsightFace FaceAnalysis object (the return value of _load_model()).

    The only method detect_embed.py calls on the model is .get(img), so that's
    all we need to implement. It ignores the image and returns the faces we gave
    it at construction time.
    """
    def __init__(self, faces):
        self._faces = faces

    def get(self, img):   # img is ignored — we return whatever we were given
        return self._faces


# =============================================================================
# Shared fixtures
# =============================================================================

def _make_bgr_image(path: Path, size=(64, 48)) -> Path:
    """Write a solid-colour BGR image to `path` using OpenCV and return it.

    np.zeros creates an all-black image of shape (height, width, 3 channels).
    We set every pixel to (100, 150, 200) so it's a visible colour rather than
    pure black (makes it easier to spot if a crop is written incorrectly).
    """
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)  # shape: (height, width, channels)
    img[:] = (100, 150, 200)   # fill with a blue-ish colour (BGR order)
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def conn(tmp_path):
    """A throw-away database for each test — the real faces.db is never touched.

    tmp_path is a pytest built-in fixture that gives each test its own empty
    temporary directory, automatically deleted after the test finishes.
    """
    connection = db.connect(tmp_path / "test.db")
    db.init_db(connection)
    yield connection       # hand the connection to the test
    connection.close()     # clean up after the test, even if it raised an exception


# =============================================================================
# Tests for bbox_to_str
# =============================================================================

def test_bbox_to_str_converts_two_corners_to_xywh():
    """[x1, y1, x2, y2] → "x,y,w,h" where w = x2-x1 and h = y2-y1."""
    # bbox: top-left at (10, 20), bottom-right at (50, 80)
    # expected: x=10, y=20, width=40, height=60
    result = detect_embed._bbox_to_str([10.0, 20.0, 50.0, 80.0])
    assert result == "10,20,40,60"


def test_bbox_to_str_truncates_floats_to_int():
    """Float coordinates are truncated (not rounded) to int pixel positions."""
    result = detect_embed._bbox_to_str([10.9, 20.1, 50.7, 80.3])
    assert result == "10,20,40,60"   # 10.9→10, 20.1→20, 50.7-10.9=39.8→39... wait
    # Actually int(50.7) - int(10.9) = 50 - 10 = 40, and int(80.3) - int(20.1) = 80 - 20 = 60
    assert result == "10,20,40,60"


# =============================================================================
# Tests for save_face_crop
# =============================================================================

def test_save_face_crop_writes_a_jpeg(tmp_path):
    """A crop file should be created at the destination path."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    dest = tmp_path / "crop.jpg"
    detect_embed.save_face_crop(img, [10, 10, 50, 50], dest)
    assert dest.is_file()


def test_save_face_crop_correct_size(tmp_path):
    """The saved crop should have the dimensions implied by the bounding box."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    dest = tmp_path / "crop.jpg"
    # bbox: x1=10, y1=10, x2=50, y2=70 → expected crop size: 40 wide × 60 tall
    detect_embed.save_face_crop(img, [10, 10, 50, 70], dest)
    saved = cv2.imread(str(dest))
    # cv2 imread shape is (height, width, channels)
    assert saved.shape == (60, 40, 3)


def test_save_face_crop_clamps_when_bbox_exceeds_image(tmp_path):
    """A bbox that goes outside the image boundary should be clamped to the image size."""
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    dest = tmp_path / "crop.jpg"
    # bbox goes far outside the 50×50 image — without clamping, the result would be wrong
    detect_embed.save_face_crop(img, [-20, -20, 200, 200], dest)
    assert dest.is_file()
    saved = cv2.imread(str(dest))
    # After clamping to [0,50] on both axes, the crop should be the full 50×50 image
    assert saved.shape == (50, 50, 3)


def test_save_face_crop_creates_parent_directory(tmp_path):
    """The crops/ subdirectory should be created automatically if it doesn't exist."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    dest = tmp_path / "crops" / "subdir" / "crop.jpg"
    assert not dest.parent.exists()   # confirm it doesn't exist before the call
    detect_embed.save_face_crop(img, [0, 0, 20, 20], dest)
    assert dest.is_file()


# =============================================================================
# Tests for process_photo
# =============================================================================

def _insert_test_photo(conn, tmp_path, filename="test.jpg", file_hash="abc123"):
    """Helper: write a tiny image to disk and insert a photos row for it.

    Returns the photo's row id and the path to the image file.
    This mimics what ingest.py would have done before detect_embed.py runs.
    """
    img_path = _make_bgr_image(tmp_path / filename)
    photo_id = db.insert_photo(
        conn,
        path=str(img_path),
        filename=filename,
        width=64,
        height=48,
        taken_at=None,
        thumb_path=str(tmp_path / "thumb.jpg"),
        file_hash=file_hash,
    )
    return photo_id, img_path


def test_process_photo_inserts_one_face_row(tmp_path, conn):
    """When a model finds one face, one row should be inserted into the faces table."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    model = _FakeModel([_FakeFace([5, 5, 30, 35])])
    detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    assert db.count_faces(conn) == 1


def test_process_photo_stores_correct_bbox(tmp_path, conn):
    """The stored bbox string should reflect the face's bounding box."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    model = _FakeModel([_FakeFace([5, 5, 30, 35])])   # x=5,y=5 → x2=30,y2=35 → w=25,h=30
    detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    face_row = conn.execute("SELECT bbox FROM faces").fetchone()
    assert face_row["bbox"] == "5,5,25,30"


def test_process_photo_stores_embedding_of_correct_length(tmp_path, conn):
    """The stored embedding should round-trip back to a 512-element array."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    model = _FakeModel([_FakeFace([0, 0, 20, 20])])
    detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    face_row = conn.execute("SELECT embedding FROM faces").fetchone()
    embedding = db.embedding_from_bytes(face_row["embedding"])
    # InsightFace's buffalo_l produces 512-dimensional embeddings.
    assert embedding.shape == (512,)


def test_process_photo_writes_crop_file(tmp_path, conn):
    """A crop JPEG should be written to crops/ for each detected face."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    crops_dir = tmp_path / "crops"
    model = _FakeModel([_FakeFace([0, 0, 20, 20])])
    detect_embed.process_photo(conn, row, model, crops_dir)

    face_row = conn.execute("SELECT crop_path FROM faces").fetchone()
    assert Path(face_row["crop_path"]).is_file()


def test_process_photo_marks_photo_processed(tmp_path, conn):
    """After processing, processed_at should be set so re-runs skip this photo."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    # Before: processed_at is NULL (ingest sets it to NULL; detect_embed fills it in)
    assert row["processed_at"] is None

    model = _FakeModel([])   # zero faces found — we still expect the stamp
    detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    updated = conn.execute("SELECT processed_at FROM photos WHERE id = ?", (photo_id,)).fetchone()
    assert updated["processed_at"] is not None


def test_process_photo_handles_zero_faces(tmp_path, conn):
    """A photo with no faces detected should result in no face rows and still be stamped."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    model = _FakeModel([])   # model finds nothing
    count = detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    assert count == 0
    assert db.count_faces(conn) == 0
    # Photo should still be marked processed so we don't retry it on the next run.
    updated = conn.execute("SELECT processed_at FROM photos WHERE id = ?", (photo_id,)).fetchone()
    assert updated["processed_at"] is not None


def test_process_photo_handles_multiple_faces(tmp_path, conn):
    """Multiple faces in one photo should each get their own faces row and crop file."""
    photo_id, _ = _insert_test_photo(conn, tmp_path)
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    # Three faces in one photo
    model = _FakeModel([
        _FakeFace([0, 0, 20, 20], det_score=0.95),
        _FakeFace([25, 0, 45, 20], det_score=0.88),
        _FakeFace([50, 0, 64, 20], det_score=0.72),
    ])
    crops_dir = tmp_path / "crops"
    count = detect_embed.process_photo(conn, row, model, crops_dir)

    assert count == 3
    assert db.count_faces(conn) == 3
    # Each face should have its own crop file (named hash_0.jpg, hash_1.jpg, hash_2.jpg)
    crop_files = list(crops_dir.glob("*.jpg"))
    assert len(crop_files) == 3


def test_process_photo_skips_unreadable_image(tmp_path, conn):
    """If the image file is missing, process_photo should return 0 and still stamp processed_at."""
    # Insert a photo row that points to a file that DOESN'T EXIST on disk
    photo_id = db.insert_photo(
        conn,
        path=str(tmp_path / "ghost.jpg"),   # this file was never created
        filename="ghost.jpg",
        width=64,
        height=48,
        taken_at=None,
        thumb_path="",
        file_hash="ghost001",
    )
    row = conn.execute("SELECT * FROM photos WHERE id = ?", (photo_id,)).fetchone()

    model = _FakeModel([_FakeFace([0, 0, 10, 10])])
    count = detect_embed.process_photo(conn, row, model, tmp_path / "crops")

    # cv2.imread returns None for a missing file; we return 0 and move on
    assert count == 0
    assert db.count_faces(conn) == 0
    updated = conn.execute("SELECT processed_at FROM photos WHERE id = ?", (photo_id,)).fetchone()
    assert updated["processed_at"] is not None   # still stamped so we don't retry forever
