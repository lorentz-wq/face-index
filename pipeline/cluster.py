"""Cluster face embeddings into people (Phase 2).

detect_embed.py left us with a faces table where every face has a 512-number
embedding but person_id is NULL — the database knows about faces, but not yet
about people. This script fills that gap: it groups faces whose embeddings are
close together, creates one persons row per group, and points each face at its
person.

--- How does grouping work? ---
We use DBSCAN, a clustering algorithm with two properties that fit this problem:

  1. You DON'T tell it how many clusters to find. k-means needs "find me k
     groups" up front — but we have no idea how many people are in a photo
     library. DBSCAN discovers the number of groups on its own.

  2. It has a built-in notion of "noise". A face that isn't close to any
     other face (a stranger in the background, a blurry side-profile) simply
     gets label -1 instead of being forced into the nearest group. Forcing it
     in is exactly how wrong people end up in your albums.

DBSCAN works by saying: a face belongs to a cluster if it has at least
MIN_SAMPLES neighbors within distance EPS. Chains of such neighborhoods grow
into clusters; everything left over is noise.

--- The tuning knob: EPS ---
EPS is the maximum cosine distance at which two faces count as "the same
person". This is THE trade-off of the whole project:

  - EPS too big  -> different people get merged into one cluster (false merge)
  - EPS too small -> one person shatters into many clusters   (false split)

There is no perfect value — Checkpoint 3 is about measuring where our value
lands and documenting the trade-off. Use --eps to experiment, and --dry-run
to preview results without writing anything to the database.

--- Why normalize first? ---
Cosine distance compares the DIRECTION of two vectors, ignoring their length.
Scaling every embedding to length 1 ("L2 normalization") makes that explicit:
after normalizing, faces differ only in direction, which is where InsightFace
encodes identity. (Length mostly reflects image quality, not who the person is.)

Usage:
    python pipeline/cluster.py                # cluster with defaults
    python pipeline/cluster.py --eps 0.45     # experiment with the threshold
    python pipeline/cluster.py --dry-run      # preview only, no DB writes
    python pipeline/cluster.py --reset --eps 0.45   # regroup from scratch

Run the tests with:
    .venv/bin/python -m pytest tests/test_cluster.py -v
"""

import argparse
import sys
from datetime import datetime, timezone

import numpy as np
from sklearn.cluster import DBSCAN

import db

# --- Tunable settings --------------------------------------------------------

# Maximum cosine distance between two faces for them to count as neighbors.
# 0.5 is a sensible starting point for InsightFace buffalo_l embeddings —
# Checkpoint 3 will tune this against the labeled LFW sample set.
DEFAULT_EPS = 0.5

# A face needs at least this many neighbors (itself included) to seed a
# cluster. 2 means "a person exists once two of their faces look alike" —
# the smallest value that still filters out one-off strangers.
DEFAULT_MIN_SAMPLES = 2

# DBSCAN's label for "this point belongs to no cluster".
NOISE_LABEL = -1


# =============================================================================
# Step 1 — Load embeddings from the database
# =============================================================================

def load_faces(conn):
    """Return (face_ids, det_scores, embedding_matrix) for clusterable faces.

    Unpacks the rows from db.get_clusterable_faces() into three parallel
    structures: a list of face ids, a list of detector scores (used later to
    pick cover faces), and one big NumPy matrix with one embedding per row.
    Row i of the matrix belongs to face_ids[i] — the ORDER is the link between
    them, which is why all three come from a single loop over the same rows.

    np.vstack stacks the individual 512-number arrays into an (n_faces, 512)
    matrix — the shape scikit-learn expects.
    """
    rows = db.get_clusterable_faces(conn)
    face_ids = []
    det_scores = []
    embeddings = []
    for row in rows:
        face_ids.append(row["id"])
        det_scores.append(row["det_score"])
        embeddings.append(db.embedding_from_bytes(row["embedding"]))

    if not embeddings:
        # No faces to cluster — return an empty (0, 0) matrix rather than
        # crashing in vstack. Callers check for this and exit early.
        return face_ids, det_scores, np.empty((0, 0))
    return face_ids, det_scores, np.vstack(embeddings)


# =============================================================================
# Step 2 — Normalize
# =============================================================================

def normalize_embeddings(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (L2 normalization).

    np.linalg.norm(..., axis=1) computes each row's length. keepdims=True
    keeps the result as a column so the division broadcasts row-by-row:
    every number in row i gets divided by row i's length.
    """
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / lengths


# =============================================================================
# Step 3 — Run DBSCAN
# =============================================================================

def run_dbscan(matrix: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Cluster the embedding matrix; return one integer label per row.

    Faces with the same label belong to the same cluster (person). Label -1
    (NOISE_LABEL) means "no cluster" — see the module docstring.

    fit_predict is fit() and "give me the labels" in one call. metric="cosine"
    tells DBSCAN to measure distance by angle, matching how the embeddings
    were designed to be compared.
    """
    if len(matrix) == 0:   # DBSCAN rejects empty input
        return np.empty(0, dtype=int)
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    return clustering.fit_predict(matrix)


def group_faces_by_label(face_ids, labels):
    """Turn parallel (face_ids, labels) lists into {label: [face_id, ...]}.

    Noise faces (label -1) are EXCLUDED from the result — they stay
    unassigned (person_id NULL) rather than becoming fake people. zip()
    walks both lists in step, which works because load_faces() guaranteed
    they line up.
    """
    clusters = {}
    for face_id, label in zip(face_ids, labels):
        if label == NOISE_LABEL:
            continue
        clusters.setdefault(label, []).append(face_id)
    return clusters


# =============================================================================
# Step 4 — Write persons back to the database
# =============================================================================

def reset_assignments(conn) -> None:
    """Throw away every unlocked assignment (used by --reset)."""
    db.clear_unlocked_assignments(conn)
    db.delete_orphan_persons(conn)


def create_person(conn, face_ids, face_scores) -> None:
    """Make a new person from face_ids, with the sharpest face as cover."""
    person_id = db.insert_person(conn, created_at=datetime.now(timezone.utc).isoformat())
    db.assign_faces_to_person(conn, face_ids, person_id)
    cover = max(face_ids, key=lambda fid: face_scores[fid])
    db.set_person_cover(conn, person_id, cover)


def join_existing_persons(conn, unassigned, assigned, rows) -> None:
    """Give each unassigned face the person of the most similar assigned face."""
    for face_id in unassigned:
        nearest = max(assigned, key=lambda other: _similarity(rows[face_id], rows[other]))
        db.assign_faces_to_person(conn, [face_id], rows[nearest]["person_id"])


def apply_clusters(conn, clusters, face_scores, reset: bool = False) -> int:
    """Save the clusters to the database. Returns the number of NEW persons.

    face_scores maps face_id -> det_score, used to pick cover faces.

    A face that already has a person never moves, which keeps names, merges and
    hand corrections. reset=True first discards every unlocked assignment.

    Everything happens in one transaction: if anything fails, nothing changes.
    """
    new_persons = 0

    with conn:   # commits on success, rolls back on any exception
        if reset:
            reset_assignments(conn)

        rows = {row["id"]: row for row in db.get_clusterable_faces(conn)}

        for label in sorted(clusters):      # sorted -> deterministic person order
            face_ids = clusters[label]
            assigned = [f for f in face_ids if rows[f]["person_id"] is not None]
            unassigned = [f for f in face_ids if rows[f]["person_id"] is None]

            if assigned:
                join_existing_persons(conn, unassigned, assigned, rows)
            else:
                create_person(conn, unassigned, face_scores)
                new_persons += 1

    return new_persons


def _similarity(row_a, row_b) -> float:
    """Cosine similarity of two face rows (higher = more alike)."""
    a, b = normalize_embeddings(np.vstack([
        db.embedding_from_bytes(row_a["embedding"]),
        db.embedding_from_bytes(row_b["embedding"]),
    ]))
    return float(a @ b)


# =============================================================================
# Step 5 — Report (the Checkpoint 3 artifact)
# =============================================================================

def print_report(conn) -> None:
    """Print every person with their face count and source filenames.

    With the LFW sample set the filenames literally contain the person's name
    (lfw_Al_Gore_0002.jpg), so this report makes clustering mistakes visible
    at a glance: a cluster mixing two names is a false merge; one name spread
    across several clusters is a false split.
    """
    rows = db.get_person_face_files(conn)

    by_person = {}
    for row in rows:
        by_person.setdefault(row["person_id"], []).append(row["filename"])

    print(f"\n--- Cluster report: {len(by_person)} persons ---")
    for person_id, filenames in by_person.items():
        print(f"\nPerson {person_id} ({len(filenames)} faces):")
        for name in filenames:
            print(f"    {name}")


# =============================================================================
# Command-line interface
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cluster face embeddings into persons")
    ap.add_argument("--eps", type=float, default=DEFAULT_EPS,
                    help=f"max cosine distance between neighbors (default: {DEFAULT_EPS})")
    ap.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES,
                    help=f"min neighbors to form a cluster (default: {DEFAULT_MIN_SAMPLES})")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would happen without writing to the database")
    ap.add_argument("--reset", action="store_true",
                    help="regroup all unlocked faces from scratch (loses merges, and names "
                         "of persons with no locked face)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    conn = db.connect()
    db.init_db(conn)

    face_ids, det_scores, matrix = load_faces(conn)
    if not face_ids:
        print("No clusterable faces found — run detect_embed.py first.")
        conn.close()
        return 1

    print(f"Clustering {len(face_ids)} faces (eps={args.eps}, min_samples={args.min_samples})")
    labels = run_dbscan(normalize_embeddings(matrix), args.eps, args.min_samples)
    clusters = group_faces_by_label(face_ids, labels)
    noise = sum(1 for label in labels if label == NOISE_LABEL)

    print(f"Found {len(clusters)} clusters; {noise} faces left as noise (unassigned)")

    if args.dry_run:
        # Preview only: report cluster sizes and stop before touching the DB.
        for label in sorted(clusters):
            print(f"  cluster {label}: {len(clusters[label])} faces")
        print("\nDry run — database not modified.")
        conn.close()
        return 0

    # face_id -> det_score lookup for choosing cover faces.
    face_scores = dict(zip(face_ids, det_scores))
    n_persons = apply_clusters(conn, clusters, face_scores, reset=args.reset)
    print(f"Added {n_persons} new persons.")

    print_report(conn)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
