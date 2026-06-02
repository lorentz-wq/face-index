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

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import requests

PHOTOS_DIR = Path(__file__).resolve().parent.parent / "photos"
TPDNE_URL = "https://thispersondoesnotexist.com/"
HEADERS = {"User-Agent": "Mozilla/5.0 (face-index sample fetcher; local testing)"}


def fetch_synthetic(count: int) -> int:
    """Download `count` unique synthetic faces. Returns how many were saved."""
    saved = 0
    for i in range(1, count + 1):
        dest = PHOTOS_DIR / f"synthetic_{i:02d}.jpg"
        if dest.exists():
            print(f"  skip (exists): {dest.name}")
            saved += 1
            continue
        try:
            resp = requests.get(TPDNE_URL, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            # thispersondoesnotexist crops faces so tightly they fill the whole
            # frame, which RetinaFace tends to MISS (it expects a face to be a
            # fraction of the image). Pad with a margin so the face occupies a
            # realistic share of the frame and detects reliably.
            tmp = dest.with_suffix(".raw.jpg")
            tmp.write_bytes(resp.content)
            img = cv2.imread(str(tmp))
            tmp.unlink()
            if img is not None:
                pad = max(img.shape[:2]) // 2
                img = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                         cv2.BORDER_REPLICATE)
                cv2.imwrite(str(dest), img)
            else:
                dest.write_bytes(resp.content)  # fallback: save unpadded
            print(f"  saved: {dest.name}  ({dest.stat().st_size // 1024} KB)")
            saved += 1
        except requests.RequestException as e:
            print(f"  FAILED {dest.name}: {e}", file=sys.stderr)
        # The site serves a fresh face per request; pause so we don't hammer it
        # and to avoid getting the same cached image twice.
        time.sleep(1.5)
    return saved


def fetch_lfw(num_people: int, per_person: int) -> int:
    """Download LFW via sklearn, then copy real JPEGs for a few well-represented
    people into photos/. Returns how many images were copied."""
    from sklearn.datasets import fetch_lfw_people

    print("  fetching LFW via scikit-learn (first run downloads ~200 MB)...")
    # Triggers the download and caches raw funneled JPEGs on disk. We only use the
    # return value to find which people are well represented.
    data = fetch_lfw_people(min_faces_per_person=per_person, color=True, resize=1.0)
    names = data.target_names

    # sklearn stores the original color JPEGs here, one folder per person.
    lfw_root = Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled"
    if not lfw_root.is_dir():
        print(f"  ERROR: expected LFW images at {lfw_root}", file=sys.stderr)
        return 0

    copied = 0
    people_used = 0
    for name in names:
        if people_used >= num_people:
            break
        person_dir = lfw_root / name.replace(" ", "_")
        jpgs = sorted(person_dir.glob("*.jpg"))
        if len(jpgs) < per_person:
            continue
        people_used += 1
        for src in jpgs[:per_person]:
            dest = PHOTOS_DIR / f"lfw_{src.name}"
            if dest.exists():
                print(f"  skip (exists): {dest.name}")
                copied += 1
                continue
            shutil.copy2(src, dest)
            print(f"  copied: {dest.name}")
            copied += 1
    print(f"  used {people_used} known people from LFW")
    return copied


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble a small sample dataset in photos/")
    ap.add_argument("--synthetic", type=int, default=10, help="number of synthetic faces")
    ap.add_argument("--people", type=int, default=3, help="number of known LFW people")
    ap.add_argument("--per-person", type=int, default=5, help="photos per LFW person")
    args = ap.parse_args()

    PHOTOS_DIR.mkdir(exist_ok=True)

    print(f"Synthetic faces -> {PHOTOS_DIR}")
    n_syn = fetch_synthetic(args.synthetic) if args.synthetic > 0 else 0

    print(f"\nLFW known people -> {PHOTOS_DIR}")
    n_lfw = fetch_lfw(args.people, args.per_person) if args.people > 0 else 0

    total = len(list(PHOTOS_DIR.glob("*.jp*g")))
    print(f"\nDone. {n_syn} synthetic + {n_lfw} LFW images. photos/ now holds {total} jpegs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
