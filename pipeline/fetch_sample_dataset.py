"""Phase 0 helper: assemble a small sample dataset into photos/.

Pulls two kinds of test images:

  1. Synthetic faces from thispersondoesnotexist.com — unique GAN-generated
     people, visually diverse, no real-person/consent concerns. Good for a quick
     Phase 1 detection smoke test (one face per identity).

  2. LFW (Labeled Faces in the Wild) via scikit-learn — real public figures with
     MULTIPLE photos per person. This gives the "same person, several shots"
     structure that Phase 2 clustering needs to be evaluated against.

Usage:
    python pipeline/fetch_sample_dataset.py
    python pipeline/fetch_sample_dataset.py --synthetic 10 --people 3 --per-person 5

Images land in photos/ (git-ignored). Re-running skips files that already exist.
"""

# --- Imports -----------------------------------------------------------------
# These first four come with Python itself (the "standard library"), so there's
# nothing to install.
import argparse   # parses command-line options like --synthetic 10
import shutil     # high-level file operations; we use it to copy files
import sys        # access to the interpreter: exit codes, stderr, etc.
import time       # we use time.sleep() to pause between downloads
from pathlib import Path  # an object-oriented way to build/inspect file paths

# These two are third-party packages (installed via pip / requirements.txt).
import cv2        # OpenCV: reads, edits, and writes images
import requests   # makes HTTP requests (i.e. downloads things from the web)

# --- Module-level constants --------------------------------------------------
# These are defined once, in ALL_CAPS by convention to signal "don't change me
# at runtime." Because they live at the top level of the file, every function
# below can read them directly.

# Where downloaded images should go. We build the path relative to THIS file so
# the script works no matter what folder you run it from:
#   __file__                -> path to this .py file
#   .resolve()              -> turn it into a full, absolute path
#   .parent.parent          -> go up two folders (pipeline/ -> project root)
#   / "photos"              -> the "/" operator joins a path segment onto it
PHOTOS_DIR = Path(__file__).resolve().parent.parent / "photos"

# The website that generates a brand-new fake face on each visit.
TPDNE_URL = "https://thispersondoesnotexist.com/"

# Sent with our web request. A "User-Agent" identifies who's making the request;
# some sites reject requests that don't look like a normal browser, so we set one.
HEADERS = {"User-Agent": "Mozilla/5.0 (face-index sample fetcher; local testing)"}


def download_synthetic_face(dest: Path) -> None:
    """Download a SINGLE synthetic face and write it to `dest`.

    This is the "do the download" half: one network request, pad the image so
    RetinaFace can detect it, and save. It does not know about counters, skip
    logic, or rate limiting — that is the caller's job. Raises
    requests.RequestException if the download fails so the caller can handle it.
    """
    # Ask the website for an image. `timeout=30` means "give up after 30 seconds"
    # so the script can't hang forever on a slow connection. `resp` holds the
    # server's reply, including the raw image bytes in `resp.content`.
    resp = requests.get(TPDNE_URL, headers=HEADERS, timeout=30)
    # If the server returned an error status (like 404 or 500), turn it into an
    # exception. We let it bubble up rather than handling it here — see the
    # function docstring for why.
    resp.raise_for_status()

    # thispersondoesnotexist crops faces so tightly they fill the whole
    # frame, which RetinaFace tends to MISS (it expects a face to be a
    # fraction of the image). Pad with a margin so the face occupies a
    # realistic share of the frame and detects reliably.

    # OpenCV reads images from disk, not from raw bytes in memory, so we first
    # write the downloaded bytes to a temporary file. `.with_suffix()` swaps the
    # extension, turning "synthetic_01.jpg" into "synthetic_01.raw.jpg".
    tmp = dest.with_suffix(".raw.jpg")
    tmp.write_bytes(resp.content)
    img = cv2.imread(str(tmp))  # load the temp file into an image (a grid of pixels)
    tmp.unlink()                # delete the temp file now that it's loaded

    # cv2.imread returns None if it couldn't decode the file (e.g. the download
    # wasn't a valid image). So we only pad when we actually got an image.
    if img is not None:
        # img.shape is (height, width, color_channels). [:2] takes height & width,
        # and we pad by half the larger side so the face shrinks to a sensible
        # fraction of the frame. "//" is integer division (no decimals).
        pad = max(img.shape[:2]) // 2
        # Add `pad` pixels of border on all four sides. BORDER_REPLICATE fills the
        # new border by stretching the edge pixels outward, which looks natural.
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                 cv2.BORDER_REPLICATE)
        cv2.imwrite(str(dest), img)  # write the padded image to its final path
    else:
        # Couldn't decode it as an image — just save the original bytes as-is so
        # we at least keep the file rather than losing the download.
        dest.write_bytes(resp.content)  # fallback: save unpadded


def fetch_synthetic(count: int) -> int:
    """Orchestrate fetching `count` synthetic faces. Returns how many were saved.

    This is the "loop logic" half: it decides what to skip, delegates each
    actual download to download_synthetic_face, tallies the count, reports
    progress, and rate-limits between requests. It does no downloading itself.
    """
    saved = 0  # running tally of how many images we have on disk

    # range(1, count + 1) gives us the numbers 1, 2, ..., count (the upper bound
    # is exclusive, which is why we add 1). `i` is the current image number.
    for i in range(1, count + 1):
        # Build the destination filename. f"...{i:02d}..." formats the number
        # with a leading zero (1 -> "01", 2 -> "02") so files sort nicely.
        dest = PHOTOS_DIR / f"synthetic_{i:02d}.jpg"

        # If we already downloaded this one on a previous run, don't re-download.
        # `continue` jumps straight to the next loop iteration.
        if dest.exists():
            print(f"  skip (exists): {dest.name}")
            saved += 1
            continue

        # try/except lets the loop survive a failed download. If
        # download_synthetic_face raises a RequestException, we print the error
        # and carry on to the next image instead of crashing the whole script.
        try:
            download_synthetic_face(dest)
            # dest.stat().st_size is the file size in bytes; // 1024 converts to KB.
            print(f"  saved: {dest.name}  ({dest.stat().st_size // 1024} KB)")
            saved += 1
        except requests.RequestException as e:
            # file=sys.stderr sends this to the "error stream" so it's visible
            # even if normal output is redirected elsewhere.
            print(f"  FAILED {dest.name}: {e}", file=sys.stderr)

        # The site serves a fresh face per request; pause so we don't hammer it
        # and to avoid getting the same cached image twice.
        time.sleep(1.5)

    return saved  # hand the final count back to whoever called us


def fetch_lfw(num_people: int, per_person: int) -> int:
    """Download LFW via sklearn, then copy real JPEGs for a few well-represented
    people into photos/. Returns how many images were copied."""
    # This import lives INSIDE the function (not at the top) on purpose: sklearn
    # is heavy and only needed here. If you only fetch synthetic faces, you never
    # pay the cost of loading it.
    from sklearn.datasets import fetch_lfw_people

    print("  fetching LFW via scikit-learn (first run downloads ~200 MB)...")
    # Triggers the download and caches raw funneled JPEGs on disk. We only use the
    # return value to find which people are well represented.
    # - min_faces_per_person: ignore people with fewer than `per_person` photos
    # - color=True: keep the color images (not grayscale)
    # - resize=1.0: keep the original size
    data = fetch_lfw_people(min_faces_per_person=per_person, color=True, resize=1.0)
    names = data.target_names  # the list of people's names that qualified

    # sklearn stores the original color JPEGs here, one folder per person.
    # Path.home() is your home directory (e.g. /Users/yourname).
    lfw_root = Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled"
    # Defensive check: if the folder isn't where we expect, bail out early
    # rather than failing in a confusing way later.
    if not lfw_root.is_dir():
        print(f"  ERROR: expected LFW images at {lfw_root}", file=sys.stderr)
        return 0

    copied = 0       # total images copied
    people_used = 0  # how many distinct people we've taken photos from
    for name in names:
        # Stop once we've gathered enough people. `break` exits the loop entirely
        # (unlike `continue`, which only skips to the next iteration).
        if people_used >= num_people:
            break

        # Folder names use underscores instead of spaces ("Tony Blair" ->
        # "Tony_Blair"), so we translate the name before building the path.
        person_dir = lfw_root / name.replace(" ", "_")
        # glob("*.jpg") finds every .jpg in that folder; sorted() makes the order
        # predictable so repeated runs pick the same photos.
        jpgs = sorted(person_dir.glob("*.jpg"))
        # Skip this person if they don't have enough photos for our needs.
        if len(jpgs) < per_person:
            continue

        people_used += 1
        # jpgs[:per_person] is a "slice": just the first `per_person` photos.
        for src in jpgs[:per_person]:
            # Prefix with "lfw_" so these don't collide with synthetic_*.jpg names.
            dest = PHOTOS_DIR / f"lfw_{src.name}"
            if dest.exists():
                print(f"  skip (exists): {dest.name}")
                copied += 1
                continue
            # copy2 copies the file AND preserves metadata like timestamps.
            shutil.copy2(src, dest)
            print(f"  copied: {dest.name}")
            copied += 1

    print(f"  used {people_used} known people from LFW")
    return copied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and parse the command-line options. Does ONE thing: turn a list of
    text arguments into a tidy object with .synthetic, .people, .per_person.

    `argv` defaults to None, which makes argparse read the real command line.
    Tests can pass their own list (e.g. ["--synthetic", "3"]) instead, which is
    why this is its own function rather than buried inside main().
    """
    # argparse turns command-line text like "--synthetic 10" into Python values.
    ap = argparse.ArgumentParser(description="Assemble a small sample dataset in photos/")
    # Each add_argument defines one option. type=int converts the text to a
    # number; default=... is used when the user doesn't pass the option.
    ap.add_argument("--synthetic", type=int, default=10, help="number of synthetic faces")
    ap.add_argument("--people", type=int, default=3, help="number of known LFW people")
    ap.add_argument("--per-person", type=int, default=5, help="photos per LFW person")
    # If argv is None, parse_args() reads sys.argv (the real terminal input).
    return ap.parse_args(argv)


def count_jpegs(directory: Path) -> int:
    """Count the .jpg/.jpeg files in `directory`. Does ONE thing: count.

    The "*.jp*g" pattern matches both "jpg" and "jpeg". glob() returns a lazy
    iterator, so we wrap it in list() before taking its length.
    """
    return len(list(directory.glob("*.jp*g")))


def format_summary(n_syn: int, n_lfw: int, total: int) -> str:
    """Build the final one-line summary string. Does ONE thing: format text.

    Keeping this separate from the print() call means a test can check the
    wording without having to capture what gets printed to the screen.
    """
    return (f"Done. {n_syn} synthetic + {n_lfw} LFW images. "
            f"photos/ now holds {total} jpegs.")


def main(argv: list[str] | None = None) -> int:
    """Entry point: orchestrate the steps. Each step lives in its own function
    above; main() just wires them together in order."""
    args = parse_args(argv)

    # Create the photos/ folder if it isn't there. exist_ok=True means "don't
    # complain if it already exists."
    PHOTOS_DIR.mkdir(exist_ok=True)

    # This is a "conditional expression": call fetch_synthetic only if the user
    # asked for a positive number, otherwise use 0. Saves us an if/else block.
    print(f"Synthetic faces -> {PHOTOS_DIR}")
    n_syn = fetch_synthetic(args.synthetic) if args.synthetic > 0 else 0

    print(f"\nLFW known people -> {PHOTOS_DIR}")  # "\n" prints a blank line first
    n_lfw = fetch_lfw(args.people, args.per_person) if args.people > 0 else 0

    total = count_jpegs(PHOTOS_DIR)
    print(f"\n{format_summary(n_syn, n_lfw, total)}")
    return 0  # 0 is the conventional "success" exit code for a program


# When you run "python fetch_sample_dataset.py", Python sets the special variable
# __name__ to "__main__", so this block runs. If this file were instead imported
# from another script, __name__ would be the module name and this would NOT run —
# a common Python pattern for "only execute when run directly."
if __name__ == "__main__":
    # sys.exit() ends the program and reports main()'s return value as the exit
    # code to the operating system.
    sys.exit(main())
