"""SQLite data layer for the face index.

Every other pipeline file (ingest.py, detect_embed.py, and later cluster.py)
talks to the database THROUGH this module instead of writing its own raw SQL.
That keeps all the schema knowledge — table names, column order, how an
embedding becomes bytes — in exactly one place. If the schema changes, this is
the only file that changes with it.

The schema mirrors ARCHITECTURE.md section 4: three tables (photos, faces,
persons), where each face links a photo to a person and carries its 512-number
embedding.

Run the tests with:
    .venv/bin/python -m pytest tests/test_db.py -v
"""

import sqlite3
from pathlib import Path

import numpy as np

# --- Where the database lives ------------------------------------------------
# Build the path relative to THIS file so it works no matter what folder you run
# from (the same trick PHOTOS_DIR uses in fetch_sample_dataset.py):
#   __file__         -> this db.py file
#   .resolve()       -> turn it into a full, absolute path
#   .parent.parent   -> go up two folders (pipeline/ -> project root)
#   / "data" / ...   -> into the data/ folder, then the database filename
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "faces.db"

# An embedding is 512 numbers. We always store AND reload it as this exact number
# type. If the two sides ever disagreed, the raw bytes would be misread — so we
# name the type once here and reuse this constant on both sides (no magic value).
EMBEDDING_DTYPE = np.float32

# The whole schema as one string. "IF NOT EXISTS" makes running it twice
# harmless: it only creates a table that isn't already there. Note the order —
# photos and persons come before faces, because a face REFERENCES both of them.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS photos (
    id            INTEGER PRIMARY KEY,
    path          TEXT NOT NULL,
    filename      TEXT NOT NULL,
    width         INTEGER,
    height        INTEGER,
    taken_at      TEXT,          -- from EXIF if available, else NULL
    thumb_path    TEXT,
    processed_at  TEXT,          -- set once faces have been extracted (NULL until then)
    file_hash     TEXT UNIQUE    -- same file content can only be ingested once
);

CREATE TABLE IF NOT EXISTS persons (
    id            INTEGER PRIMARY KEY,
    name          TEXT,          -- NULL until named ("Unknown N" in the UI)
    cover_face_id INTEGER,
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS faces (
    id         INTEGER PRIMARY KEY,
    photo_id   INTEGER NOT NULL REFERENCES photos(id),
    person_id  INTEGER REFERENCES persons(id),   -- NULL until clustered (Phase 2)
    bbox       TEXT,            -- "x,y,w,h"
    embedding  BLOB,            -- 512 floats as raw bytes (see embedding_to_bytes)
    crop_path  TEXT,
    det_score  REAL,            -- detector confidence
    is_valid   INTEGER NOT NULL DEFAULT 1,   -- 0 = flagged "not a face"
    locked     INTEGER NOT NULL DEFAULT 0    -- 1 = human-confirmed, never auto-moved
);
"""


# --- Connecting & creating the schema ----------------------------------------

def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a connection to the SQLite database file. Does ONE thing: connect."""
    # SQLite creates the .db file automatically on first connect, but the FOLDER
    # has to exist already. data/ is in the repo (git-ignored), so this is just a
    # safety net for a fresh clone.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    # Make rows readable by column name (row["filename"]) instead of by position
    # (row[1]) — clearer, and it won't break if columns are reordered later.
    conn.row_factory = sqlite3.Row
    # SQLite ignores foreign-key rules unless you switch them on per connection.
    # With this on, a face can't point at a photo_id that doesn't exist.
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the three tables if they don't exist. Does ONE thing: build schema."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()


# --- Embeddings <-> bytes ----------------------------------------------------
# SQLite has no "array of 512 floats" column type, so we store the embedding as a
# BLOB (a bag of raw bytes) and convert back and forth here. Keeping both halves
# side by side makes it obvious they must use the same EMBEDDING_DTYPE.

def embedding_to_bytes(vec) -> bytes:
    """Turn a 512-number embedding into raw bytes for a BLOB. Does ONE thing: serialize."""
    # Force the exact number type first, THEN take the bytes — same type in every
    # time means the same byte layout every time.
    return np.asarray(vec, dtype=EMBEDDING_DTYPE).tobytes()


def embedding_from_bytes(blob: bytes) -> np.ndarray:
    """Rebuild the embedding array from stored bytes. Does ONE thing: deserialize."""
    return np.frombuffer(blob, dtype=EMBEDDING_DTYPE)


# --- photos table helpers ----------------------------------------------------

def insert_photo(conn: sqlite3.Connection, *, path: str, filename: str,
                 width: int, height: int, taken_at, thumb_path: str,
                 file_hash: str) -> int:
    """Insert one photos row and return its new id. Does ONE thing: insert a photo.

    The `*` forces every field to be passed BY NAME at the call site
    (insert_photo(conn, width=..., height=...)). That prevents the classic bug of
    swapping two same-typed arguments like width and height by accident.

    processed_at is intentionally left NULL: a photo only counts as "processed"
    once detect_embed.py has pulled its faces out, which happens later.
    """
    cursor = conn.execute(
        """
        INSERT INTO photos (path, filename, width, height, taken_at, thumb_path, file_hash)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (path, filename, width, height, taken_at, thumb_path, file_hash),
    )
    conn.commit()
    return cursor.lastrowid


def get_photo_by_hash(conn: sqlite3.Connection, file_hash: str):
    """Return the photos row with this hash, or None. Does ONE thing: look up.

    ingest.py uses this to skip files it has already seen (the "don't redo work"
    requirement from Checkpoint 2).
    """
    cursor = conn.execute("SELECT * FROM photos WHERE file_hash = ?", (file_hash,))
    return cursor.fetchone()


def get_unprocessed_photos(conn: sqlite3.Connection):
    """Return photo rows still needing face detection. Does ONE thing: query.

    "Unprocessed" = processed_at IS NULL. detect_embed.py loops over these.
    """
    cursor = conn.execute("SELECT * FROM photos WHERE processed_at IS NULL")
    return cursor.fetchall()


def mark_photo_processed(conn: sqlite3.Connection, photo_id: int, when: str) -> None:
    """Stamp a photo as face-processed so re-runs skip it. Does ONE thing: update.

    `when` is passed in (rather than read from the clock here) so tests can pass a
    fixed value and stay deterministic.
    """
    conn.execute("UPDATE photos SET processed_at = ? WHERE id = ?", (when, photo_id))
    conn.commit()


# --- faces table helpers -----------------------------------------------------

def insert_face(conn: sqlite3.Connection, *, photo_id: int, bbox: str,
                embedding: bytes, crop_path: str, det_score: float) -> int:
    """Insert one faces row and return its new id. Does ONE thing: insert a face.

    person_id is left NULL (no person assigned until Phase 2 clustering). is_valid
    and locked fall back to their schema defaults (1 and 0).
    """
    cursor = conn.execute(
        """
        INSERT INTO faces (photo_id, bbox, embedding, crop_path, det_score)
        VALUES (?, ?, ?, ?, ?)
        """,
        (photo_id, bbox, embedding, crop_path, det_score),
    )
    conn.commit()
    return cursor.lastrowid


# --- persons table helpers (Phase 2: clustering) -----------------------------

def insert_person(conn: sqlite3.Connection, *, created_at: str) -> int:
    """Insert one persons row and return its new id. Does ONE thing: insert.

    name is left NULL on purpose — the schema comment says NULL means the UI
    shows "Unknown N". A person only gets a real name when a human types one
    in (Phase 4). cover_face_id is also NULL here; cluster.py sets it right
    after assigning faces, once it knows which face has the best det_score.
    """
    cursor = conn.execute("INSERT INTO persons (created_at) VALUES (?)", (created_at,))
    conn.commit()
    return cursor.lastrowid


def set_person_cover(conn: sqlite3.Connection, person_id: int, face_id: int) -> None:
    """Set which face thumbnail represents this person. Does ONE thing: update."""
    conn.execute("UPDATE persons SET cover_face_id = ? WHERE id = ?", (face_id, person_id))
    conn.commit()


# --- clustering helpers (Phase 2) --------------------------------------------

def get_clusterable_faces(conn: sqlite3.Connection):
    """Return the faces that clustering is ALLOWED to (re)assign.

    Three conditions, each tied to a rule from ARCHITECTURE.md:
      is_valid = 1           -- skip faces a human flagged as "not a face"
      locked   = 0           -- skip human-confirmed faces; corrections win
      embedding IS NOT NULL  -- can't cluster a face with no fingerprint
    """
    cursor = conn.execute(
        """
        SELECT id, embedding, det_score FROM faces
        WHERE is_valid = 1 AND locked = 0 AND embedding IS NOT NULL
        """
    )
    return cursor.fetchall()


def clear_unlocked_assignments(conn: sqlite3.Connection) -> None:
    """Un-assign every UNLOCKED face so clustering can start fresh.

    Re-running cluster.py must not layer new clusters on top of old ones; it
    wipes the previous automatic assignments and rebuilds them. The WHERE
    locked = 0 clause is what makes human corrections survive a re-cluster —
    locked faces keep their person_id no matter what.
    """
    conn.execute("UPDATE faces SET person_id = NULL WHERE locked = 0")
    conn.commit()


def delete_orphan_persons(conn: sqlite3.Connection) -> None:
    """Delete persons that no face points at anymore. Does ONE thing: clean up.

    After clear_unlocked_assignments(), persons from the previous clustering
    run may be left with zero faces. A person with no faces is meaningless in
    the UI, so we remove them. A person kept alive by even one locked face
    survives (the subquery finds them, so NOT IN keeps them).
    """
    conn.execute(
        """
        DELETE FROM persons
        WHERE id NOT IN (SELECT DISTINCT person_id FROM faces
                         WHERE person_id IS NOT NULL)
        """
    )
    conn.commit()


def assign_faces_to_person(conn: sqlite3.Connection, face_ids, person_id: int) -> None:
    """Point every face in face_ids at person_id. Does ONE thing: assign.

    executemany runs the same UPDATE once per face id — clearer and faster
    than a Python loop of individual execute() + commit() calls, and the
    single commit at the end makes the whole batch land together.
    """
    conn.executemany(
        "UPDATE faces SET person_id = ? WHERE id = ?",
        [(person_id, face_id) for face_id in face_ids],
    )
    conn.commit()


def get_person_face_files(conn: sqlite3.Connection):
    """Return (person_id, filename, det_score) for every assigned face.

    cluster.py's report uses this to show which source photos landed in each
    cluster — with the LFW sample set, filenames contain the person's real
    name, so this is how we eyeball clustering quality for Checkpoint 3.
    """
    cursor = conn.execute(
        """
        SELECT f.person_id, p.filename, f.det_score
        FROM faces f JOIN photos p ON f.photo_id = p.id
        WHERE f.person_id IS NOT NULL
        ORDER BY f.person_id, p.filename
        """
    )
    return cursor.fetchall()


# --- counts (handy for the Checkpoint 2 demo) --------------------------------

def count_photos(conn: sqlite3.Connection) -> int:
    """Return how many photos are recorded. Does ONE thing: count."""
    return conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]


def count_faces(conn: sqlite3.Connection) -> int:
    """Return how many faces are recorded. Does ONE thing: count."""
    return conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]


def count_persons(conn: sqlite3.Connection) -> int:
    """Return how many persons exist. Does ONE thing: count."""
    return conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
