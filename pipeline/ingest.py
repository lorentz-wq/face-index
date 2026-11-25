"""Ingest photos into the face-index database (Phase 1, step 1).

What "ingest" means here: walk a folder of images and, for each one we haven't
seen before, record a row in the photos table — its path, size, EXIF date,
a content hash, and a generated thumbnail. It does NOT look for faces; that is
detect_embed.py's job. Ingest is purely "catalogue what photos exist."

Why Pillow (not OpenCV) in this file: we need EXIF dates and thumbnails, and
OpenCV discards EXIF when it loads an image. detect_embed.py uses OpenCV instead
because the face model wants raw pixels, which is OpenCV's specialty.

The "don't redo work" rule (Checkpoint 2): every file is identified by a hash of
its CONTENTS (explained below). If that hash is already in the database, we skip
the file — so re-running ingest on the same folder adds nothing new.

Usage:
    python pipeline/ingest.py                 # scans the default photos/ folder
    python pipeline/ingest.py --photos-dir /some/other/folder

Run the tests with:
    .venv/bin/python -m pytest tests/test_ingest.py -v
"""

import argparse
import hashlib
import logging
import sys
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image

import db
from logging_setup import add_log_level_argument, configure_logging

logger = logging.getLogger(__name__)

# --- Folders -----------------------------------------------------------------
# Path(__file__) gives us the path to THIS script file itself, wherever it lives.
# .resolve() turns it into a full absolute path (no ".." or symlinks).
# .parent is the folder containing the file (pipeline/), and .parent again is
# the project root (face-index/).
# This means the script finds the right folders no matter what directory you
# run it from — you don't have to be in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = PROJECT_ROOT / "photos"   # where we read source images from
THUMBS_DIR = PROJECT_ROOT / "thumbs"   # where we write generated thumbnails

# --- Tunable settings --------------------------------------------------------
# These are named constants rather than "magic numbers" scattered in the code.
# If you want to change them, there's one obvious place to look.

# Only files with these extensions are treated as images. We store them
# lower-cased and compare lower-cased so that ".JPG" and ".jpg" both match.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}

# When we create a thumbnail, we shrink the image so its LONGEST side is at
# most this many pixels, keeping the original aspect ratio intact.
THUMB_MAX_PX = 256

# All thumbnails are saved in JPEG format regardless of the source format.
THUMB_SUFFIX = ".jpg"

# When hashing a file we read it in chunks of this size (64 KB) rather than
# loading the whole file into RAM at once. A 20 MB photo would fit in RAM
# easily, but reading in chunks is a good habit that scales to arbitrarily
# large files without needing to change the code.
HASH_CHUNK_BYTES = 65536

# ingest_one() reports what it did with one of these two string values.
# Storing them as named constants means callers compare against RESULT_ADDED
# rather than the string "added" — if you ever rename it, Python will tell
# you every place that uses it, instead of silently missing a raw string.
RESULT_ADDED = "added"
RESULT_SKIPPED = "skipped"

# EXIF is metadata that cameras and phones embed inside JPEG files — things
# like when the photo was taken, the GPS location, the camera model, etc.
# "DateTimeOriginal" is the exact moment the shutter fired (best choice).
# "DateTime" is a fallback that some cameras write instead.
# EXIF encodes dates as "YYYY:MM:DD HH:MM:SS" — note the colons in the date
# part, which is unusual. We'll convert it to the standard ISO 8601 format.
EXIF_DATETIME_ORIGINAL = ExifTags.Base.DateTimeOriginal
EXIF_DATETIME = ExifTags.Base.DateTime
EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


# =============================================================================
# Step 1 — Find image files
# =============================================================================

def iter_image_files(folder: Path):
    """Yield every image file under `folder` (recursively), in sorted order.

    "yield" makes this a *generator* — it returns one path at a time instead
    of building a list of all paths in memory first. For a folder with tens of
    thousands of images that matters; for a small test set it's just good habit.

    rglob("*") means "match every file, at any depth of subdirectory." Without
    the "r" (rglob vs glob), it would only look one level deep.

    sorted() makes the order predictable: the same folder always produces the
    same sequence, so re-runs behave identically and tests are deterministic.
    """
    for path in sorted(folder.rglob("*")):
        # path.is_file() filters out directories (rglob returns both).
        # path.suffix is the file extension including the dot: ".jpg", ".png", etc.
        # .lower() so ".JPG" matches the same as ".jpg".
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


# =============================================================================
# Step 2 — Identify each file by its content (not its name)
# =============================================================================

def compute_file_hash(path: Path) -> str:
    """Return a SHA-256 hex digest of the file's CONTENTS.

    A hash (or "digest") is a short fixed-length fingerprint computed from the
    file's bytes. SHA-256 produces a 64-character hex string. Two files with
    identical bytes always produce the same hash; changing even one byte
    produces a completely different hash.

    We use the CONTENT hash (not the filename) to identify photos because:
      - The same photo might be in two folders with different names.
      - A file might be renamed without its content changing.
    The hash catches both cases correctly.

    Why read in chunks? A photo might be 20 MB. Reading the whole thing into
    a single variable would use 20 MB of RAM just for hashing. Reading 64 KB
    at a time keeps memory usage flat no matter how big the file is.

    iter(callable, sentinel) is a Python trick: it calls the lambda repeatedly
    until it returns the sentinel value (b"" = empty bytes = end of file).
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as f:   # "rb" = read binary (no text decoding)
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            hasher.update(chunk)   # feed the next 64 KB into the running hash
    return hasher.hexdigest()      # turn the final hash into a hex string


# =============================================================================
# Step 3 — Read image metadata (size and capture date)
# =============================================================================

def read_dimensions(path: Path):
    """Return an image's (width, height) in pixels.

    Pillow's Image.size property gives (width, height) — width first.
    We use a `with` block so the image file is closed automatically when
    we're done, even if an exception occurs.
    """
    with Image.open(path) as img:
        return img.size   # Pillow gives (width, height) — that's the order we store


def _exif_datetime_to_iso(raw: str):
    """Convert an EXIF date string ("2021:07:04 13:30:00") to ISO 8601 ("2021-07-04T13:30:00").

    Returns None if the string doesn't match the expected format. We use a
    leading underscore in the name to signal that this is a private helper —
    it's only meant to be called from read_taken_at(), not from outside.

    strptime (string-parse-time) interprets a string according to a format
    code. strftime would go the other direction (format a datetime as a string).
    isoformat() produces the standard "T"-separated format that SQLite, most
    APIs, and humans all understand.
    """
    try:
        parsed = datetime.strptime(raw, EXIF_DATETIME_FORMAT)
    except (ValueError, TypeError):
        # ValueError: the string didn't match the format.
        # TypeError: raw was None or some other non-string type.
        return None
    return parsed.isoformat()   # "2021-07-04T13:30:00"


def read_taken_at(path: Path):
    """Return when the photo was taken (ISO 8601 string) from EXIF, or None.

    Many images — web downloads, screenshots, images processed by other tools —
    have no EXIF date at all. That's fine and expected; None just means we
    don't know when it was taken. That's why the taken_at column is nullable.

    EXIF data has two "levels": a top-level dictionary and a nested sub-IFD
    (Image File Directory) for extended data. DateTimeOriginal lives in the
    sub-IFD; DateTime lives at the top level. We check both.
    """
    with Image.open(path) as img:
        exif = img.getexif()   # returns an Exif object (like a dict of tag -> value)

    # get_ifd() returns the nested sub-dictionary for extended Exif data.
    # If there's no sub-IFD at all, get_ifd returns an empty dict, and
    # .get() on an empty dict safely returns None — no crash.
    exif_sub = exif.get_ifd(ExifTags.IFD.Exif)
    raw = exif_sub.get(EXIF_DATETIME_ORIGINAL) or exif.get(EXIF_DATETIME)
    if not raw:
        return None
    return _exif_datetime_to_iso(raw)


# =============================================================================
# Step 4 — Generate a thumbnail
# =============================================================================

def make_thumbnail(src: Path, dest: Path) -> Path:
    """Write a shrunk-down copy of `src` to `dest` and return dest.

    Why do we need thumbnails at all? The web app will display a grid of
    hundreds of photos. Sending a 5 MB original for each would be painfully
    slow. A 256-pixel thumbnail is a few KB — fast enough to load a grid.

    Pillow's thumbnail() method resizes the image IN PLACE, keeping the
    original aspect ratio, so a 1600x900 image becomes 256x144 (longest
    side = 256, ratio preserved). It never upscales — if the image is already
    smaller than THUMB_MAX_PX it stays the same size.

    convert("RGB") is needed because PNG images can have an alpha (transparency)
    channel (RGBA). JPEG doesn't support transparency, so saving an RGBA image
    as JPEG would fail. Converting to RGB first drops the alpha channel safely.

    mkdir(parents=True, exist_ok=True) creates the thumbs/ folder and any
    parent folders if they don't exist yet, and does nothing if they already do.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")                     # drop alpha if present
        img.thumbnail((THUMB_MAX_PX, THUMB_MAX_PX))  # shrink longest side to 256px
        img.save(dest)
    return dest


# =============================================================================
# Step 5 — Ingest one photo (combines all the steps above)
# =============================================================================

def ingest_one(conn, path: Path, thumbs_dir: Path = THUMBS_DIR) -> str:
    """Ingest a single photo; return RESULT_ADDED or RESULT_SKIPPED.

    thumbs_dir is where the thumbnail is written (default: thumbs/). Passing it
    in, rather than reading the module constant inside, lets tests and other
    callers redirect output without monkeypatching.

    This is the coordinator function: it calls each helper above in order and
    decides whether to do any work at all. If the photo is already in the
    database (same content hash), it returns RESULT_SKIPPED immediately without
    touching the filesystem or database.

    Why check the hash FIRST before reading dimensions or making a thumbnail?
    Because skipping is cheap (one DB lookup) and the other steps are expensive
    (opening the image, writing a file). We want to avoid all that work when
    we've already processed this photo.
    """
    file_hash = compute_file_hash(path)

    # If a row with this hash already exists, we've seen this file before.
    # Return early — nothing to do.
    if db.get_photo_by_hash(conn, file_hash) is not None:
        return RESULT_SKIPPED

    # New photo: read its metadata, generate a thumbnail, and write the DB row.
    width, height = read_dimensions(path)
    taken_at = read_taken_at(path)   # might be None — that's fine

    # Name the thumbnail after the content hash, not the original filename.
    # This means two photos with the same content always map to the same
    # thumbnail file (no duplicates), and the name is safe for any filesystem
    # (no spaces, special chars, etc.).
    thumb_path = thumbs_dir / f"{file_hash}{THUMB_SUFFIX}"
    make_thumbnail(path, thumb_path)

    # str(path) and str(thumb_path) convert Path objects to plain strings
    # because SQLite stores TEXT, not Python Path objects.
    db.insert_photo(
        conn,
        path=str(path),
        filename=path.name,   # just the filename, e.g. "IMG_4521.jpg"
        width=width,
        height=height,
        taken_at=taken_at,
        thumb_path=str(thumb_path),
        file_hash=file_hash,
    )
    return RESULT_ADDED


# =============================================================================
# Step 6 — Loop over a whole folder
# =============================================================================

def ingest_folder(conn, folder: Path = PHOTOS_DIR, thumbs_dir: Path = THUMBS_DIR):
    """Ingest every image under `folder`; return (added, skipped, failed) counts.

    This is just a loop that calls ingest_one() for each file and tallies
    the results. The real work happens in ingest_one() and its helpers.

    One unreadable file (corrupt, truncated, wrong format despite its extension)
    must not abort the whole run, so each file is wrapped in try/except. A failed
    file is reported and counted, and the loop moves on to the next one.
    """
    added = 0
    skipped = 0
    failed = 0
    for path in iter_image_files(folder):
        try:
            result = ingest_one(conn, path, thumbs_dir)
        except Exception as exc:   # deliberately broad: any per-file problem, keep going
            failed += 1
            logger.error("could not ingest %s (%s: %s)", path.name, type(exc).__name__, exc)
            logger.debug("traceback for %s", path.name, exc_info=True)   # only shown at DEBUG
            continue
        if result == RESULT_ADDED:
            added += 1
            logger.info("added: %s", path.name)
        else:
            skipped += 1
            logger.info("skip (exists): %s", path.name)
    return added, skipped, failed


# =============================================================================
# Command-line interface
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line flags and return a settings object.

    argparse is Python's standard library for parsing command-line arguments.
    It automatically generates a --help message and validates types.
    argv=None means "use sys.argv" in production; tests can pass a custom list.
    """
    ap = argparse.ArgumentParser(description="Catalogue photos into the face-index database")
    ap.add_argument(
        "--photos-dir",
        type=Path,         # argparse calls Path() on the string the user types
        default=PHOTOS_DIR,
        help="folder of images to scan (default: photos/)",
    )
    add_log_level_argument(ap)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """Entry point: connect to the DB, run ingest, print a summary.

    Returns an integer exit code (0 = success) so the OS can detect failures.
    sys.exit() at the bottom passes this value to the shell.
    """
    args = parse_args(argv)
    configure_logging(args.log_level)

    conn = db.connect()
    db.init_db(conn)   # creates the tables if they don't exist yet

    logger.info("Ingesting photos from %s", args.photos_dir)
    added, skipped, failed = ingest_folder(conn, args.photos_dir)
    total = db.count_photos(conn)
    logger.info(
        "Done. %d added, %d skipped, %d failed. photos table now holds %d rows.",
        added, skipped, failed, total,
    )

    conn.close()
    return 1 if failed else 0   # 0 = success; 1 = at least one file could not be ingested


if __name__ == "__main__":
    # __name__ is "__main__" only when this file is run directly (not imported).
    # This lets other files import ingest.py without triggering main().
    sys.exit(main())
