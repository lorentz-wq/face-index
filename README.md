# Face Index & Photo Browser

A local-first tool that scans a personal photo collection, finds every face,
groups faces that belong to the same person, and lets you browse people and the
photos they appear in — then rename people, merge duplicate groups, and correct
faces that were grouped wrong.

It has two parts:

- **A processing pipeline (CLI)** — ingests photos, detects faces, computes a 512-d
  embedding ("fingerprint") per face, and clusters those embeddings into people.
  Results live in a local SQLite database.
- **A web app** — a browsable gallery of people; click a person to see their photos;
  tools to rename, merge, and re-assign faces.

> **Privacy is a first-class requirement.** Everything runs locally. Photos, face
> crops, thumbnails, and the database are **never** committed to git or sent to any
> third-party service. See [Privacy](#privacy) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Tech stack

| Layer | Choice |
|---|---|
| Pipeline + backend | Python 3.11 |
| Face detection + embeddings | InsightFace (`buffalo_l`, ONNX runtime, CPU) |
| Image handling | Pillow |
| Numerics / clustering | NumPy + scikit-learn (DBSCAN, cosine distance) |
| Database | SQLite |
| Backend API | FastAPI + Uvicorn |
| Frontend | React + Vite + Tailwind CSS |
| Testing | pytest (backend), Vitest (frontend) |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the data model, clustering plan, edit
operations, and privacy rules.

## Requirements

- **Python 3.11** (newer versions may lack prebuilt wheels for `onnxruntime` /
  `insightface`). On macOS: `brew install python@3.11`.
- ~300 MB of disk + a network connection on first run (InsightFace downloads the
  `buffalo_l` model pack once into `~/.insightface/models`).

## Setup (from a clean clone)

```bash
# 1. Clone and enter the project
git clone <your-repo-url> face-index
cd face-index

# 2. Create a virtual environment with Python 3.11
python3.11 -m venv .venv
#   (on macOS with Homebrew, the explicit path also works:
#    /opt/homebrew/opt/python@3.11/bin/python3.11 -m venv .venv)

# 3. Activate it
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows (PowerShell)

# 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Verify the install

Run InsightFace on a single image to confirm the detection + embedding stack works
end to end. It prints the number of faces found and, for each, the bounding box,
detector confidence, and the 512-d embedding shape:

```bash
python pipeline/test_insightface.py photos/Vik.jpeg
```

Expected output (abridged):

```
Loaded Vik.jpeg  (768x1024)
Detected 1 face(s)
  Face 1:
    bbox        : (214, 210) -> (557, 654)
    det_score   : 0.8292
    embedding   : shape=(512,), dtype=float32
```

> The first run downloads the `buffalo_l` model pack (~300 MB); later runs are instant.

## Assemble a sample dataset (optional)

To populate `photos/` with test images — diverse synthetic faces plus a few known
people with multiple photos each (useful for clustering later):

```bash
python pipeline/fetch_sample_dataset.py                       # defaults
python pipeline/fetch_sample_dataset.py --synthetic 10 --people 3 --per-person 5
```

Images land in `photos/`, which is git-ignored.

## Project layout

```
face-index/
  README.md
  ARCHITECTURE.md         # design doc: schema, clustering, edits, privacy
  requirements.txt
  .gitignore              # ignores photos/, crops/, thumbs/, *.db, .env
  pipeline/
    test_insightface.py   # Phase 0 smoke test (detect + embed one image)
    fetch_sample_dataset.py
    ingest.py             # (Phase 1) scan folder -> photos table + thumbnails
    detect_embed.py       # (Phase 1) detect faces -> faces table + embeddings
    cluster.py            # (Phase 2) embeddings -> persons
    db.py                 # (Phase 1) schema + helpers
  api/                    # (Phase 3) FastAPI app
  web/                    # (Phase 3) React + Vite app
  tests/
  data/                   # git-ignored: source photos, db, crops (never committed)
```

Files and directories marked with a phase are planned, not yet implemented.

## Privacy

- **Local-first.** All processing and storage stay on your machine until an explicit,
  optional deploy step.
- **`.gitignore` before data.** `photos/`, `crops/`, `thumbs/`, `*.db`, and `.env` are
  ignored from the first commit. Spot-check with `git status` and `git log --stat`.
- **No secrets in code.** Any keys live in `.env`, never committed.
- **No third-party face APIs.** Models run locally; weights download once, inference
  is offline.

## Project status

**Phase 0 (setup & design) complete:** environment, dependencies, InsightFace verified
on a test image, architecture doc, hardened `.gitignore`, and a sample dataset.
Phases 1–5 (pipeline, clustering, web app, editing, deploy) are described in
[`ARCHITECTURE.md`](ARCHITECTURE.md).
