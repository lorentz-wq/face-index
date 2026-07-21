"""Unit tests for pipeline/db.py — the SQLite data layer.

Run from the project root with:
    .venv/bin/python -m pytest tests/test_db.py -v

Every test uses its own throwaway database inside tmp_path (a fresh temp folder
pytest gives us per test), so the real data/faces.db is never touched and tests
can't interfere with each other.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# pipeline/ isn't on the import path by default; add it so `import db` works.
PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import db  # noqa: E402  (import after sys.path tweak)


@pytest.fixture
def conn(tmp_path):
    """A ready-to-use connection to a fresh, empty database with the schema
    already created. A 'fixture' is just setup that pytest runs before any test
    that asks for it by name — here, every test that takes a `conn` argument."""
    connection = db.connect(tmp_path / "test.db")
    db.init_db(connection)
    yield connection          # hand the connection to the test...
    connection.close()        # ...then clean up after the test finishes.


# --- schema ------------------------------------------------------------------

def test_init_db_creates_all_three_tables(conn):
    """After init_db, the three tables from ARCHITECTURE.md should exist."""
    # sqlite_master is SQLite's built-in catalog of everything in the database.
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    names = {row["name"] for row in rows}
    assert {"photos", "faces", "persons"} <= names


# --- embedding round-trip ----------------------------------------------------

def test_embedding_survives_round_trip():
    """A 512-number embedding turned into bytes and back must come out identical
    in value, length, and number type."""
    original = np.arange(512, dtype=np.float32)        # [0, 1, 2, ..., 511]
    restored = db.embedding_from_bytes(db.embedding_to_bytes(original))
    assert restored.shape == (512,)
    assert restored.dtype == db.EMBEDDING_DTYPE
    assert np.array_equal(original, restored)


# --- photos ------------------------------------------------------------------

def _insert_sample_photo(conn, file_hash="abc123"):
    """Small helper so each photo test doesn't repeat the same long call."""
    return db.insert_photo(
        conn,
        path="/photos/x.jpg",
        filename="x.jpg",
        width=640,
        height=480,
        taken_at=None,
        thumb_path="/thumbs/x.jpg",
        file_hash=file_hash,
    )


def test_insert_photo_returns_id_and_is_findable_by_hash(conn):
    photo_id = _insert_sample_photo(conn, file_hash="hash-1")
    assert photo_id == 1                      # first row gets id 1

    row = db.get_photo_by_hash(conn, "hash-1")
    assert row is not None
    assert row["filename"] == "x.jpg"
    assert row["width"] == 640


def test_get_photo_by_hash_returns_none_when_absent(conn):
    """A hash we never inserted should come back as None (used to decide 'skip')."""
    assert db.get_photo_by_hash(conn, "never-seen") is None


def test_new_photo_starts_unprocessed_then_can_be_marked(conn):
    """A freshly ingested photo has no faces yet, so it shows up as unprocessed;
    after mark_photo_processed it should drop off that list (skip-if-processed)."""
    photo_id = _insert_sample_photo(conn)

    unprocessed = db.get_unprocessed_photos(conn)
    assert len(unprocessed) == 1
    assert unprocessed[0]["id"] == photo_id

    db.mark_photo_processed(conn, photo_id, when="2026-06-10T12:00:00")
    assert db.get_unprocessed_photos(conn) == []


# --- faces -------------------------------------------------------------------

def test_insert_face_stores_row_with_expected_defaults(conn):
    """A new face should default to is_valid=1, locked=0, and person_id NULL, and
    its embedding should reload to the original 512-vector."""
    photo_id = _insert_sample_photo(conn)
    emb = np.ones(512, dtype=np.float32)

    face_id = db.insert_face(
        conn,
        photo_id=photo_id,
        bbox="10,20,30,40",
        embedding=db.embedding_to_bytes(emb),
        crop_path="/crops/x_0.jpg",
        det_score=0.97,
    )

    row = conn.execute("SELECT * FROM faces WHERE id = ?", (face_id,)).fetchone()
    assert row["photo_id"] == photo_id
    assert row["person_id"] is None
    assert row["is_valid"] == 1
    assert row["locked"] == 0
    assert np.array_equal(db.embedding_from_bytes(row["embedding"]), emb)


# --- counts ------------------------------------------------------------------

def test_counts_reflect_inserts(conn):
    assert db.count_photos(conn) == 0
    assert db.count_faces(conn) == 0

    photo_id = _insert_sample_photo(conn)
    db.insert_face(
        conn,
        photo_id=photo_id,
        bbox="0,0,1,1",
        embedding=db.embedding_to_bytes(np.zeros(512, dtype=np.float32)),
        crop_path="/crops/x_0.jpg",
        det_score=0.5,
    )

    assert db.count_photos(conn) == 1
    assert db.count_faces(conn) == 1
