"""Unit tests for pipeline/cluster.py — DBSCAN clustering into persons.

Run from the project root with:
    .venv/bin/python -m pytest tests/test_cluster.py -v

No real face model is involved: we build synthetic 512-number embeddings whose
geometry we control exactly. Vectors pointing along the SAME axis are "the same
person" (cosine distance ~0); vectors along DIFFERENT axes are "different
people" (cosine distance 1). That lets us predict precisely what DBSCAN should
do — which is the whole point of a unit test.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))

import cluster  # noqa: E402
import db       # noqa: E402


# --- synthetic embedding helpers ---------------------------------------------

def axis_embedding(axis: int, wobble: float = 0.0) -> np.ndarray:
    """A 512-d unit vector along `axis`, optionally nudged slightly.

    Two calls with the same axis and small wobbles produce vectors with tiny
    cosine distance (same person). Different axes are at 90 degrees — cosine
    distance 1.0 (definitely different people).
    """
    vec = np.zeros(512, dtype=np.float32)
    vec[axis] = 1.0
    if wobble:
        vec[(axis + 1) % 512] = wobble
    return vec


@pytest.fixture
def conn(tmp_path):
    """A fresh, empty database with the schema created (same as test_db.py)."""
    connection = db.connect(tmp_path / "test.db")
    db.init_db(connection)
    yield connection
    connection.close()


def _add_face(conn, embedding, det_score=0.9, file_hash=None):
    """Insert a photo + one face with the given embedding; return the face id."""
    # Each photo needs a unique file_hash (the column is UNIQUE), so derive one
    # from the current number of photos unless the test supplies its own.
    if file_hash is None:
        file_hash = f"hash-{db.count_photos(conn)}"
    photo_id = db.insert_photo(
        conn,
        path=f"/photos/{file_hash}.jpg",
        filename=f"{file_hash}.jpg",
        width=250,
        height=250,
        taken_at=None,
        thumb_path=f"/thumbs/{file_hash}.jpg",
        file_hash=file_hash,
    )
    return db.insert_face(
        conn,
        photo_id=photo_id,
        bbox="0,0,100,100",
        embedding=db.embedding_to_bytes(embedding),
        crop_path=f"/crops/{file_hash}_0.jpg",
        det_score=det_score,
    )


def _cluster_db(conn, eps=0.5, min_samples=2):
    """Run the full load -> normalize -> DBSCAN -> apply chain on the test DB."""
    face_ids, det_scores, matrix = cluster.load_faces(conn)
    labels = cluster.run_dbscan(cluster.normalize_embeddings(matrix), eps, min_samples)
    clusters = cluster.group_faces_by_label(face_ids, labels)
    return cluster.apply_clusters(conn, clusters, dict(zip(face_ids, det_scores)))


# --- normalize ---------------------------------------------------------------

def test_normalize_makes_every_row_unit_length():
    matrix = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
    normalized = cluster.normalize_embeddings(matrix)
    lengths = np.linalg.norm(normalized, axis=1)
    assert np.allclose(lengths, 1.0)


# --- DBSCAN ------------------------------------------------------------------

def test_dbscan_groups_same_axis_and_flags_outlier_as_noise():
    """Two tight pairs plus one lone vector: expect 2 clusters + 1 noise point."""
    matrix = cluster.normalize_embeddings(np.vstack([
        axis_embedding(0), axis_embedding(0, wobble=0.05),   # person A
        axis_embedding(1), axis_embedding(1, wobble=0.05),   # person B
        axis_embedding(2),                                    # stranger
    ]))
    labels = cluster.run_dbscan(matrix, eps=0.5, min_samples=2)

    assert labels[0] == labels[1]                  # pair A grouped
    assert labels[2] == labels[3]                  # pair B grouped
    assert labels[0] != labels[2]                  # A and B are different people
    assert labels[4] == cluster.NOISE_LABEL        # loner is noise


def test_group_faces_by_label_drops_noise():
    clusters = cluster.group_faces_by_label(
        face_ids=[10, 11, 12], labels=[0, 0, cluster.NOISE_LABEL]
    )
    assert clusters == {0: [10, 11]}


# --- end-to-end on a real (temp) database ------------------------------------

def test_clustering_creates_persons_and_assigns_faces(conn):
    a1 = _add_face(conn, axis_embedding(0))
    a2 = _add_face(conn, axis_embedding(0, wobble=0.05))
    b1 = _add_face(conn, axis_embedding(1))
    b2 = _add_face(conn, axis_embedding(1, wobble=0.05))
    loner = _add_face(conn, axis_embedding(2))

    n_persons = _cluster_db(conn)
    assert n_persons == 2
    assert db.count_persons(conn) == 2

    def person_of(face_id):
        return conn.execute(
            "SELECT person_id FROM faces WHERE id = ?", (face_id,)
        ).fetchone()["person_id"]

    assert person_of(a1) == person_of(a2)          # pair A share a person
    assert person_of(b1) == person_of(b2)          # pair B share a person
    assert person_of(a1) != person_of(b1)          # different persons
    assert person_of(loner) is None                # noise stays unassigned


def test_cover_face_is_highest_det_score(conn):
    _add_face(conn, axis_embedding(0), det_score=0.60)
    best = _add_face(conn, axis_embedding(0, wobble=0.05), det_score=0.95)
    _add_face(conn, axis_embedding(0, wobble=0.03), det_score=0.80)

    _cluster_db(conn)

    person = conn.execute("SELECT * FROM persons").fetchone()
    assert person["cover_face_id"] == best


def test_rerun_does_not_duplicate_persons(conn):
    _add_face(conn, axis_embedding(0))
    _add_face(conn, axis_embedding(0, wobble=0.05))

    _cluster_db(conn)
    _cluster_db(conn)   # second run must replace, not add

    assert db.count_persons(conn) == 1


def test_locked_face_survives_recluster_untouched(conn):
    """A human-corrected (locked) face keeps its person through a re-cluster —
    the 'corrections win' rule from ARCHITECTURE.md."""
    locked_face = _add_face(conn, axis_embedding(3))
    manual_person = db.insert_person(conn, created_at="2026-07-24T00:00:00")
    db.assign_faces_to_person(conn, [locked_face], manual_person)
    conn.execute("UPDATE faces SET locked = 1 WHERE id = ?", (locked_face,))
    conn.commit()

    # Unrelated faces that WILL form an automatic cluster.
    _add_face(conn, axis_embedding(0))
    _add_face(conn, axis_embedding(0, wobble=0.05))

    _cluster_db(conn)

    row = conn.execute(
        "SELECT person_id FROM faces WHERE id = ?", (locked_face,)
    ).fetchone()
    assert row["person_id"] == manual_person       # assignment untouched
    still_there = conn.execute(
        "SELECT id FROM persons WHERE id = ?", (manual_person,)
    ).fetchone()
    assert still_there is not None                 # person not garbage-collected


# --- human edits survive a re-cluster ----------------------------------------

def _person_of(conn, face_id):
    return conn.execute(
        "SELECT person_id FROM faces WHERE id = ?", (face_id,)
    ).fetchone()["person_id"]


def _add_pair(conn, axis):
    return [_add_face(conn, axis_embedding(axis, wobble=w)) for w in (0.0, 0.05)]


def test_name_survives_recluster_with_new_photos(conn):
    first = _add_pair(conn, 0)
    _cluster_db(conn)
    person = _person_of(conn, first[0])
    conn.execute("UPDATE persons SET name = 'Grandma' WHERE id = ?", (person,))
    conn.commit()

    new = _add_pair(conn, 0)
    _cluster_db(conn)

    assert {_person_of(conn, f) for f in first + new} == {person}
    assert conn.execute("SELECT name FROM persons").fetchone()["name"] == "Grandma"


def test_merge_survives_recluster(conn):
    a, b = _add_pair(conn, 0), _add_pair(conn, 1)
    _cluster_db(conn)
    keep, drop = _person_of(conn, a[0]), _person_of(conn, b[0])
    db.assign_faces_to_person(conn, b, keep)
    conn.execute("DELETE FROM persons WHERE id = ?", (drop,))
    conn.commit()

    _cluster_db(conn)

    assert {_person_of(conn, f) for f in a + b} == {keep}
    assert db.count_persons(conn) == 1


def test_locking_a_face_does_not_split_its_person(conn):
    faces = [_add_face(conn, axis_embedding(0, wobble=w)) for w in (0.0, 0.05, 0.02)]
    _cluster_db(conn)
    person = _person_of(conn, faces[0])
    conn.execute("UPDATE faces SET locked = 1 WHERE id = ?", (faces[1],))
    conn.commit()

    new = _add_face(conn, axis_embedding(0, wobble=0.03))
    _cluster_db(conn)

    assert {_person_of(conn, f) for f in faces + [new]} == {person}
    assert db.count_persons(conn) == 1


def test_failure_midway_changes_nothing(conn, monkeypatch):
    _add_pair(conn, 0)
    _add_pair(conn, 1)
    real_insert = db.insert_person
    calls = []

    def fail_on_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real_insert(*args, **kwargs)

    monkeypatch.setattr(db, "insert_person", fail_on_second)
    with pytest.raises(RuntimeError):
        _cluster_db(conn)

    assert db.count_persons(conn) == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL"
    ).fetchone()[0] == 0


def test_clustering_an_empty_database_is_a_no_op(conn):
    assert _cluster_db(conn) == 0


def test_reset_undoes_merges_but_keeps_locked_faces(conn):
    a, b = _add_pair(conn, 0), _add_pair(conn, 1)
    locked = _add_face(conn, axis_embedding(5))
    _cluster_db(conn)
    keep, drop = _person_of(conn, a[0]), _person_of(conn, b[0])
    db.assign_faces_to_person(conn, b, keep)
    conn.execute("DELETE FROM persons WHERE id = ?", (drop,))
    manual = db.insert_person(conn, created_at="2026-12-26T00:00:00")
    conn.execute("UPDATE persons SET name = 'Viktor' WHERE id = ?", (manual,))
    db.assign_faces_to_person(conn, [locked], manual)
    conn.execute("UPDATE faces SET locked = 1 WHERE id = ?", (locked,))
    conn.commit()

    face_ids, det_scores, matrix = cluster.load_faces(conn)
    labels = cluster.run_dbscan(cluster.normalize_embeddings(matrix), 0.5, 2)
    clusters = cluster.group_faces_by_label(face_ids, labels)
    cluster.apply_clusters(conn, clusters, dict(zip(face_ids, det_scores)), reset=True)

    assert _person_of(conn, a[0]) != _person_of(conn, b[0])   # merge is gone
    assert _person_of(conn, locked) == manual                 # lock held
    name = conn.execute("SELECT name FROM persons WHERE id = ?", (manual,)).fetchone()
    assert name["name"] == "Viktor"
    assert db.count_persons(conn) == 3


# --- the steps inside apply_clusters, one at a time --------------------------

def test_similarity_is_high_for_alike_faces_and_zero_for_unrelated():
    def row(vec):
        return {"embedding": db.embedding_to_bytes(vec)}

    same = cluster._similarity(row(axis_embedding(0)), row(axis_embedding(0) * 3))
    different = cluster._similarity(row(axis_embedding(0)), row(axis_embedding(1)))
    assert same == pytest.approx(1.0)
    assert different == pytest.approx(0.0)


def test_create_person_assigns_faces_and_picks_sharpest_cover(conn):
    faces = _add_pair(conn, 0)

    cluster.create_person(conn, faces, {faces[0]: 0.5, faces[1]: 0.9})

    person = conn.execute("SELECT * FROM persons").fetchone()
    assert person["cover_face_id"] == faces[1]
    assert {_person_of(conn, f) for f in faces} == {person["id"]}


def test_join_existing_persons_picks_the_most_similar_face(conn):
    grandma = _add_face(conn, axis_embedding(0))
    viktor = _add_face(conn, axis_embedding(1))
    new = _add_face(conn, axis_embedding(1, wobble=0.05))
    cluster.create_person(conn, [grandma], {grandma: 0.9})
    cluster.create_person(conn, [viktor], {viktor: 0.9})
    rows = {row["id"]: row for row in db.get_clusterable_faces(conn)}

    cluster.join_existing_persons(conn, [new], [grandma, viktor], rows)

    assert _person_of(conn, new) == _person_of(conn, viktor)


def test_reset_assignments_keeps_only_locked_faces_and_their_persons(conn):
    loose, locked = _add_face(conn, axis_embedding(0)), _add_face(conn, axis_embedding(1))
    cluster.create_person(conn, [loose], {loose: 0.9})
    cluster.create_person(conn, [locked], {locked: 0.9})
    kept = _person_of(conn, locked)
    conn.execute("UPDATE faces SET locked = 1 WHERE id = ?", (locked,))

    cluster.reset_assignments(conn)

    assert _person_of(conn, loose) is None
    assert _person_of(conn, locked) == kept
    assert db.count_persons(conn) == 1
