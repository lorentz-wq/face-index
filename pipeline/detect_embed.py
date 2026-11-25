"""Detect faces and compute embeddings for ingested photos (Phase 1, step 2).

ingest.py catalogued what photos exist and wrote them to the photos table.
This script picks up from there: for every photo where processed_at IS NULL,
it finds all the faces in the image, saves a tight crop of each face, and
stores the face's location (bounding box), embedding, and confidence score.
When it finishes a photo it stamps processed_at so re-runs skip it — the
same "don't redo work" rule that ingest.py uses.

--- What is an embedding? ---
An embedding is a list of numbers (here, 512 of them) that represents a face
in a way a computer can reason about. The key property: two photos of the SAME
person produce embeddings that are close together in 512-dimensional space, and
two photos of DIFFERENT people produce embeddings that are far apart.

"Close" and "far" are measured with cosine distance (Phase 2 / cluster.py will
use this). For now, we just compute and store the numbers — clustering comes later.

--- Why InsightFace? ---
InsightFace's buffalo_l model does two things in one pass:
  1. Detects faces (finds bounding boxes).
  2. Computes a 512-number embedding for each face.
It's accurate, runs on CPU with no GPU required, and the weights download once
and are cached locally — no data ever leaves your machine.

--- Why OpenCV here (not Pillow)? ---
InsightFace expects images as NumPy arrays in BGR (Blue-Green-Red) channel order.
cv2.imread() gives you exactly that. Pillow loads images in RGB order, so using
Pillow here would require an extra conversion step and it's easy to forget.
ingest.py uses Pillow because EXIF data and thumbnail generation are Pillow's
strengths; this file uses OpenCV because pixel manipulation is OpenCV's strength.

Usage:
    python pipeline/detect_embed.py

Run the tests with:
    .venv/bin/python -m pytest tests/test_detect_embed.py -v
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2   # OpenCV — image loading and saving as NumPy arrays

import db
from logging_setup import add_log_level_argument, configure_logging

logger = logging.getLogger(__name__)

# --- Folders -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# crops/ stores a small cropped image of each face we detect.
# It's gitignored — personal face images must never be committed.
CROPS_DIR = PROJECT_ROOT / "crops"

# --- Model settings ----------------------------------------------------------
# buffalo_l is InsightFace's best general-purpose model. It produces 512-d
# embeddings and runs the detector and embedder in a single forward pass.
INSIGHTFACE_MODEL = "buffalo_l"

# det_size is the resolution the detector internally resizes images to before
# looking for faces. 640×640 is the recommended default — it catches most faces
# at reasonable speed. Larger values (e.g. 1280×1280) find more tiny/distant
# faces but are significantly slower.
DET_SIZE = (640, 640)


# =============================================================================
# Model loading
# =============================================================================

def _load_model():
    """Load and warm up the InsightFace face-analysis model.

    Why is the import INSIDE the function?
    Importing insightface is slow: it checks for model weights and initialises
    the ONNX runtime. If the import were at the top of the file, every test
    that imports detect_embed would pay that cost — even tests that never call
    this function. Putting the import here means it only happens when we
    actually need the model.

    prepare() downloads the model weights on the very first run (a one-time
    ~200 MB download) and caches them. Every subsequent run reads from the
    cache and is fast. ctx_id=0 just means "first device"; on CPU that's always
    device 0.
    """
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=DET_SIZE)
    return app


# =============================================================================
# Helper: bounding box format conversion
# =============================================================================

def _bbox_to_str(bbox) -> str:
    """Convert InsightFace's [x1, y1, x2, y2] bbox to the stored "x,y,w,h" string.

    A bounding box describes the rectangle around a detected face. There are two
    common ways to store a rectangle:
      - Two corners: (x1, y1) = top-left, (x2, y2) = bottom-right  ← what InsightFace gives us
      - Corner + size: (x, y) = top-left, (w, h) = width and height ← what we store in the DB

    We convert between them here because "corner + size" is slightly more
    intuitive to work with when cropping (crop = image[y:y+h, x:x+w]).

    int() is needed because InsightFace returns floats (the model works with
    floating-point coordinates internally), but pixel positions must be integers.
    """
    x1, y1, x2, y2 = (int(v) for v in bbox)
    return f"{x1},{y1},{x2 - x1},{y2 - y1}"   # "x,y,width,height"


# =============================================================================
# Helper: crop and save a face from an image
# =============================================================================

def save_face_crop(img_bgr, bbox, dest: Path) -> Path:
    """Crop one face out of img_bgr and write it as a JPEG to dest. Returns dest.

    img_bgr is a NumPy array (height × width × 3 channels) in BGR order —
    the format cv2.imread() gives you. Array slicing in NumPy uses
    [rows, columns] = [y:y+h, x:x+w], which is the reverse of the usual (x, y)
    convention — keep this in mind when reading the slice below.

    Why clamp to image bounds?
    InsightFace sometimes returns a bounding box that goes a pixel or two outside
    the actual image (especially for faces near the edge). NumPy array slicing
    past the end is silent — it just gives you fewer pixels — so without clamping
    you'd get a slightly-off crop with no error message. Clamping makes it correct.

    mkdir(parents=True, exist_ok=True) creates crops/ if it doesn't exist yet.
    """
    x1, y1, x2, y2 = (int(v) for v in bbox)
    img_h, img_w = img_bgr.shape[:2]   # shape is (height, width, channels) — note order

    # Clamp: keep coordinates inside [0, width) and [0, height)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)

    # NumPy array slice: [start_row:end_row, start_col:end_col]
    # Rows = y direction, columns = x direction.
    crop = img_bgr[y1:y2, x1:x2]

    # An empty crop (box entirely outside the image, or zero width/height after
    # clamping) can't be written: cv2.imwrite would return False without raising.
    if crop.size == 0:
        raise ValueError(
            f"Cannot save face crop to {dest}: bounding box {list(bbox)} has no "
            f"pixels inside the {img_w}x{img_h} image after clamping."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop)   # cv2 needs a plain string, not a Path object
    return dest


# =============================================================================
# Detection (no database access below this point)
# =============================================================================

@dataclass
class DetectedFace:
    """One face found in an image, converted to the form the faces table stores.

    Carrying these four fields as a single object is what lets _detect_faces()
    hand its results to process_photo() without either function needing to know
    the other's internals — _detect_faces() never touches `conn`, and
    process_photo() never touches `model` or pixels.
    """
    bbox: str
    embedding: bytes
    crop_path: str
    det_score: float


def _detect_faces(img_bgr, model, crops_dir: Path, file_hash: str) -> list[DetectedFace]:
    """Find every face in img_bgr, save its crop, and return the results.

    This is the detection half of what used to be process_photo(): it knows
    about the model and pixels but nothing about the database. The faces that
    model.get() returns each have:
      .bbox       — [x1, y1, x2, y2] bounding box (floats)
      .embedding  — NumPy array of 512 floats (the face's numeric fingerprint)
      .det_score  — confidence that this is really a face (0.0 to 1.0)
    """
    # `faces` is a list of face objects — one per face found in the image.
    # An empty list means no faces were detected (a landscape photo, for example).
    faces = model.get(img_bgr)

    detected = []
    for i, face in enumerate(faces):
        # We name each crop file "{hash}_{index}.jpg" where index is 0, 1, 2…
        # Using the content hash (not the filename) means:
        #   - Two different filenames for the same photo → same crop name (no duplicates).
        #   - The name contains no spaces or special characters (safe on any OS).
        crop_dest = crops_dir / f"{file_hash}_{i}.jpg"
        save_face_crop(img_bgr, face.bbox, crop_dest)

        # embedding_to_bytes() serialises the 512 floats to raw bytes so SQLite
        # can store them as a BLOB. embedding_from_bytes() reverses this in Phase 2.
        detected.append(DetectedFace(
            bbox=_bbox_to_str(face.bbox),
            embedding=db.embedding_to_bytes(face.embedding),
            crop_path=str(crop_dest),
            det_score=float(face.det_score),
        ))
    return detected


# =============================================================================
# Per-photo processing (reads the image, detects, then writes to the database)
# =============================================================================

def process_photo(conn, row, model, crops_dir: Path) -> int:
    """Detect and store all faces in one photo. Returns the number of faces found.

    `row` is a sqlite3.Row — think of it like a dict of column names to values.
    We read row["path"] to find the image file on disk, and row["file_hash"] to
    build unique filenames for the face crops.

    `model` is passed in rather than created here so that unit tests can inject
    a fake model (see tests/test_detect_embed.py). Tests should never have to
    download 200 MB of model weights just to check that we store a bbox correctly.
    This design pattern is called "dependency injection."
    """
    path = Path(row["path"])
    img = cv2.imread(str(path))   # returns a NumPy array, or None if the file can't be read

    if img is None:
        # The file was recorded by ingest but is now missing or unreadable.
        # We still stamp processed_at so we don't retry on every future run —
        # a missing file won't fix itself, and we want to keep moving.
        logger.warning("could not read %s, skipping", path.name)
        db.mark_photo_processed(conn, row["id"], _now())
        return 0

    detected_faces = _detect_faces(img, model, crops_dir, row["file_hash"])

    for face in detected_faces:
        db.insert_face(
            conn,
            photo_id=row["id"],
            bbox=face.bbox,
            embedding=face.embedding,
            crop_path=face.crop_path,
            det_score=face.det_score,
        )

    # Mark this photo as done so re-runs skip it.
    db.mark_photo_processed(conn, row["id"], _now())
    return len(detected_faces)


def _now() -> str:
    """Return the current time in UTC as an ISO 8601 string, e.g. "2024-06-11T14:23:00+00:00".

    We always record times in UTC (timezone.utc) rather than local time so that
    the database is unambiguous regardless of which timezone the machine is in.
    """
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# Pipeline driver (loops over all unprocessed photos)
# =============================================================================

def run_pipeline(conn, crops_dir: Path = CROPS_DIR) -> tuple[int, int]:
    """Process all photos that haven't been face-detected yet.
    Returns (photos_processed, total_faces_found).

    We fetch the to-do list BEFORE loading the model. If there's nothing to do
    (all photos already processed), we return immediately — no point downloading
    or warming up a 200 MB model if there's no work for it.
    """
    rows = db.get_unprocessed_photos(conn)
    if not rows:
        return 0, 0   # nothing to do — exit fast, no model load needed

    # Only load InsightFace now that we know there's actual work to do.
    model = _load_model()

    photos_done = 0
    faces_found = 0
    for row in rows:
        n = process_photo(conn, row, model, crops_dir)
        logger.info("%s: %d face(s)", row["filename"], n)
        photos_done += 1
        faces_found += n

    return photos_done, faces_found


# =============================================================================
# Entry point
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line flags (only --log-level for now)."""
    ap = argparse.ArgumentParser(description="Detect faces and store embeddings")
    add_log_level_argument(ap)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """Connect to the database, run detection, log a summary."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    conn = db.connect()
    db.init_db(conn)   # safe to call even if tables already exist

    photos_done, faces_found = run_pipeline(conn)
    total = db.count_faces(conn)
    logger.info(
        "Done. %d photos processed, %d faces found. faces table now holds %d rows.",
        photos_done, faces_found, total,
    )

    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
