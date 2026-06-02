"""Phase 0 smoke test: run InsightFace (CPU) on a single image.

Usage:
    python pipeline/test_insightface.py photos/Vik.jpeg

Proves the full detection + embedding stack works end to end. On first run
InsightFace auto-downloads the default 'buffalo_l' model pack (~300 MB) into
~/.insightface/models, so the first invocation needs network access.
"""

import sys
from pathlib import Path

import cv2
from insightface.app import FaceAnalysis


def main(image_path: str) -> int:
    path = Path(image_path)
    if not path.is_file():
        print(f"ERROR: image not found: {path}", file=sys.stderr)
        return 1

    # cv2 reads as BGR, which is exactly what InsightFace expects.
    img = cv2.imread(str(path))
    if img is None:
        print(f"ERROR: could not decode image (unsupported/corrupt?): {path}", file=sys.stderr)
        return 1

    h, w = img.shape[:2]
    print(f"Loaded {path.name}  ({w}x{h})")

    # CPU-only for stability on Apple Silicon.
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    faces = app.get(img)
    print(f"\nDetected {len(faces)} face(s)\n")

    for i, face in enumerate(faces, start=1):
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        emb = face.normed_embedding
        print(f"  Face {i}:")
        print(f"    bbox        : ({x1}, {y1}) -> ({x2}, {y2})")
        print(f"    det_score   : {face.det_score:.4f}")
        print(f"    embedding   : shape={emb.shape}, dtype={emb.dtype}")
        if face.sex is not None and face.age is not None:
            print(f"    est. sex/age: {face.sex} / {face.age}")

    if not faces:
        print("  (no faces found — try another image or check the crop)")
        return 2

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python pipeline/test_insightface.py <image_path>", file=sys.stderr)
        sys.exit(64)
    sys.exit(main(sys.argv[1]))
