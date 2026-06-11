"""Phase 0 smoke test: run InsightFace (CPU) on a single image.

Usage:
    python pipeline/test_insightface.py photos/Vik.jpeg

Proves the full detection + embedding stack works end to end. On first run
InsightFace auto-downloads the default 'buffalo_l' model pack (~300 MB) into
~/.insightface/models, so the first invocation needs network access.

The work is split into small single-purpose functions so each piece can be
unit-tested on its own (see tests/test_insightface.py):
    read_image      - locate + decode an image file
    build_face_app  - construct and prepare the InsightFace model
    format_face     - turn one detected face into printable text
main() just wires these together and handles process exit codes.
"""

import sys
from pathlib import Path

import cv2
from insightface.app import FaceAnalysis

# Defaults pulled out as constants so they're easy to see and to override in
# tests. CPU-only ("buffalo_l" pack) keeps things stable on Apple Silicon.
DEFAULT_MODEL = "buffalo_l"
DET_SIZE = (640, 640)

# InsightFace/ONNX runtime settings. The provider picks the compute backend;
# ctx_id=-1 is the magic value that means "use the CPU" (>=0 would select a GPU).
CPU_PROVIDER = "CPUExecutionProvider"
CPU_CTX_ID = -1

# Process exit codes, named so main()'s returns read clearly and callers (and
# tests) don't have to memorise what each bare number means.
EXIT_OK = 0            # ran fine, at least one face found
EXIT_IMAGE_ERROR = 1   # image missing or couldn't be decoded
EXIT_NO_FACES = 2      # image loaded but no faces detected
EXIT_USAGE_ERROR = 64  # wrong command-line invocation (sysexits.h convention)

USAGE = "Usage: python pipeline/test_insightface.py <image_path>"


def read_image(path: Path):
    """Locate and decode an image file.

    Returns the decoded image as a numpy array (BGR, which is exactly what
    InsightFace expects), or None if the file is missing or can't be decoded.
    The specific reason is printed to stderr so the caller only has to check
    for None.
    """
    if not path.is_file():
        print(f"ERROR: image not found: {path}", file=sys.stderr)
        return None

    img = cv2.imread(str(path))
    if img is None:
        print(f"ERROR: could not decode image (unsupported/corrupt?): {path}", file=sys.stderr)
        return None

    return img


def build_face_app(name: str = DEFAULT_MODEL, det_size=DET_SIZE):
    """Construct and prepare an InsightFace FaceAnalysis app (CPU only)."""
    app = FaceAnalysis(name=name, providers=[CPU_PROVIDER])
    app.prepare(ctx_id=CPU_CTX_ID, det_size=det_size)
    return app


def format_face(face, index: int) -> str:
    """Render one detected face as a human-readable, multi-line string.

    Pure function: it only reads attributes off `face` and returns text, so it
    can be tested with a plain stand-in object — no model required.
    """
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    emb = face.normed_embedding
    lines = [
        f"  Face {index}:",
        f"    bbox        : ({x1}, {y1}) -> ({x2}, {y2})",
        f"    det_score   : {face.det_score:.4f}",
        f"    embedding   : shape={emb.shape}, dtype={emb.dtype}",
    ]
    if face.sex is not None and face.age is not None:
        lines.append(f"    est. sex/age: {face.sex} / {face.age}")
    return "\n".join(lines)


def main(image_path: str) -> int:
    path = Path(image_path)
    img = read_image(path)
    if img is None:
        return EXIT_IMAGE_ERROR

    h, w = img.shape[:2]
    print(f"Loaded {path.name}  ({w}x{h})")

    app = build_face_app()

    faces = app.get(img)
    print(f"\nDetected {len(faces)} face(s)\n")

    for i, face in enumerate(faces, start=1):
        print(format_face(face, i))

    if not faces:
        print("  (no faces found — try another image or check the crop)")
        return EXIT_NO_FACES

    return EXIT_OK


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(USAGE, file=sys.stderr)
        sys.exit(EXIT_USAGE_ERROR)
    sys.exit(main(sys.argv[1]))
