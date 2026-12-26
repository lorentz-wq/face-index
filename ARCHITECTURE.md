# Architecture — Face Index & Photo Browser

This is the design doc for the project: what we're building, the tech stack, the
data model, how faces become "people," the two edit operations that have to be
correct, and the privacy rules. It is the Checkpoint 1 artifact and the reference
Claude Code should read before generating code.

> Status: Phase 0 complete — Python 3.11 env + InsightFace verified end-to-end on a
> test image (1 face, 512-d `float32` embedding). See "Verified setup" at the bottom.

---

## 1. What we're building

A local tool that scans a personal photo collection, finds every face, works out
which faces belong to the same person, and lets you browse people and the photos
they appear in — then rename people, merge duplicate groups, and fix faces that
were grouped wrong (or aren't faces at all).

Two parts:

1. **Processing pipeline (CLI)** — ingests photos, detects faces, computes a numeric
   "fingerprint" (embedding) per face, and clusters those fingerprints into people.
   Results live in a local SQLite database.
2. **Web app** — a browsable gallery of people; click a person to see their photos;
   tools to rename, merge, and re-assign faces.

**Privacy is a first-class requirement.** Everything runs locally. No photos, face
crops, or the database are ever committed to git or sent to a third party. Cloud
deployment is an explicit, optional final step (Phase 5) behind a password.

---

## 2. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Pipeline + backend language | **Python 3.11** | Best vision/ML ecosystem; one language for pipeline and API. |
| Face detection + embeddings | **InsightFace** (`buffalo_l`, ONNX runtime, **CPU**) | Modern, accurate **512-d** embeddings; runs on CPU. Fallback: `face_recognition` (dlib, 128-d) if install is painful. |
| Image handling | **Pillow** | Thumbnails, cropping, EXIF dates. |
| Numerics / clustering | **NumPy + scikit-learn** | DBSCAN / Agglomerative clustering, cosine distance. |
| Nearest-neighbor (scale) | **hnswlib** (optional, Phase 5) | Fast "find similar faces" once the library is large. |
| Database | **SQLite** | Zero-config, single file, ideal for local-first. |
| Backend API | **FastAPI + Uvicorn** | Auto docs at `/docs`, type hints, async. |
| Frontend | **React + Vite + Tailwind CSS** | Fast dev loop, component model, utility styling. |
| Testing | **pytest** (backend), **Vitest** (frontend) | Standard and well-documented. |
| Packaging / deploy | **Docker + Fly.io** (optional) | Volume-backed SQLite + persistent image storage. |
| Source control | **GitHub**, feature branches + PRs | PR per phase = checkpoint review surface. |

**Local-first by design.** Photos are synced to a local folder (Google Drive
desktop app or `rclone`) and the pipeline points at local files. Model weights
download once; all inference is offline. A direct Drive API integration (read-only)
is a Phase 5 stretch goal, not an early dependency.

---

## 3. System architecture

```
                        PROCESSING PIPELINE (CLI, Python)
   photos on disk ──► ingest.py ──► detect_embed.py ──► cluster.py
                          │              │                  │
                          ▼              ▼                  ▼
                    photos table    faces table        persons table
                    + thumbnails    + crops + 512-d        (people)
                                      embeddings
                                       │
                                       ▼
                              ┌──────────────────┐
                              │  SQLite (1 file) │
                              └──────────────────┘
                                       ▲
                        WEB APP        │  HTTP (REST)
   React (browser) ──────────────► FastAPI ──► SQLite
        │                              │
        └── <img src> for thumbs/crops served by FastAPI static routes
```

- The **pipeline** is offline batch work: scan → detect → embed → cluster.
- The **API** is a thin, typed REST layer over SQLite; it also serves thumbnail and
  crop images via static routes so the browser can `<img src>` them directly.
- The **frontend** is a single-page React app that only talks to the API.

---

## 4. Data model (SQLite)

Three tables. Faces link a photo to a person and carry the embedding.

```
photos
  id            INTEGER PK
  path          TEXT     -- local path (or drive_id later)
  filename      TEXT
  width, height INTEGER
  taken_at      TEXT     -- from EXIF if available
  thumb_path    TEXT     -- generated thumbnail
  processed_at  TEXT
  file_hash     TEXT     -- dedupe + skip-if-unchanged

faces
  id            INTEGER PK
  photo_id      INTEGER FK -> photos.id
  person_id     INTEGER FK -> persons.id   -- nullable until clustered
  bbox          TEXT     -- x, y, w, h
  embedding     BLOB     -- 512 floats (numpy .tobytes())
  crop_path     TEXT     -- cropped face thumbnail
  det_score     REAL     -- detector confidence
  is_valid      INTEGER  -- 0 = flagged "not a face" / ignore
  locked        INTEGER  -- 1 = human-confirmed, never auto-reassigned

persons
  id            INTEGER PK
  name          TEXT     -- nullable; "Unknown 7" until named
  cover_face_id INTEGER FK -> faces.id
  created_at    TEXT
```

Key field semantics that the rest of the design leans on:

- **`faces.embedding`** is a 512-float NumPy vector stored as raw bytes
  (`ndarray.tobytes()`); reload with `np.frombuffer(..., dtype=np.float32)`.
- **`faces.is_valid = 0`** marks "not actually a face" — excluded from clustering
  and from the UI.
- **`faces.locked = 1`** marks a human-confirmed assignment that re-clustering must
  never move. This is how manual corrections survive.
- **`persons.name = NULL`** until named; displayed as "Unknown N".

---

## 5. From faces to people (clustering)

1. Collect all **valid** embeddings (`is_valid = 1`) into a NumPy array.
2. Normalize, then cluster with **DBSCAN (cosine metric)**. DBSCAN needs no preset
   number of people and labels outliers as "noise" (singletons) — a good fit for
   real photo collections where many faces appear only once.
   **AgglomerativeClustering** with a distance threshold is the alternative to compare.
3. The **`eps` / distance threshold** is the tuning knob:
   - too loose → different people merged into one group (false merge);
   - too tight → one person split across many groups (false split).
   Tune against a small hand-labeled set of known people; document the chosen value
   and its trade-off here in Phase 2.
4. **Re-clustering must respect human edits.** A face that already has a person
   keeps it, so names, merges and corrections survive. Assigned faces (locked ones
   included) still go into DBSCAN as anchors: a new face joins the person of the
   most similar assigned face in its cluster. The whole run is one transaction.
   The trade-off: a new `eps` doesn't regroup existing faces. Use `--reset` for
   that, which discards merges and any names not backed by a locked face.

Clustering accuracy is *expected* to be imperfect — that's exactly why the edit
tools below exist. We tune, we don't chase perfection.

### Checkpoint 3 findings: `eps` tuning (Phase 2)

Tuned against the LFW sample set: 24 known people (5 photos each = 120 faces,
ground truth given by the LFW filenames themselves) plus 31 independently
generated synthetic faces and a handful of incidental background faces caught in
the LFW photos (170 faces total from 151 photos).

| `eps` | Clusters found | Faces left as noise | Result |
|---|---|---|---|
| 0.4 | 26 | 56 | **Too tight.** Cluster sizes include several 4s and 2s instead of a clean 5 per person — since every real person's true group size is 5, this means known people are fragmenting into smaller pieces (false splits). |
| **0.5 (chosen default)** | **24** | **50** | **Clean.** All 24 known people land in exactly one 5-face cluster each, confirmed by name in the full report — zero false merges, zero false splits. |
| 0.6 | 26 | 46 | **Starting to loosen.** No cluster exceeds 5 faces, so known people stay intact, but previously-unrelated "noise" faces begin pairing into spurious 2-face clusters — an early signal that pushing `eps` further would start merging different people together. |

(0.4 and 0.6 were checked with `--dry-run`, which reports cluster sizes only, not
names — the split/merge calls at those settings are inferred from sizes deviating
from the known 5-per-person baseline established at 0.5, not from re-confirming
names at each setting.)

**Why the noise faces are noise, not a bug:** `min_samples=2` means a face needs
at least one close match elsewhere in the set to form a cluster. The 31 synthetic
faces are each generated independently, so none resembles another. The ~19 extra
noise faces tied to LFW filenames are incidental second faces caught in the
background of those photos — each appears only once in this dataset, so they
correctly have no partner to cluster with. Spot-checked by opening the crop
images directly (e.g. `lfw_Amelie_Mauresmo_0005.jpg` produced 1 correctly-matched
face plus 3 distinct noise faces from the same frame).

**Trade-off, in short:** tightening `eps` below 0.5 starts splitting real people
apart; loosening it above 0.6 starts pulling unrelated faces together. 0.5 sits at
the point where both failure modes are minimized on this dataset, so it's kept as
the default. This sample set is small and LFW-sourced, so `eps` should be
re-validated once run against a real photo library, which will have different
lighting/angle/camera variance than these controlled portrait photos.

---

## 6. The two edit operations (design these carefully)

These are where data corruption hides, so they get explicit, transactional designs
and tests (Checkpoint 5).

### Merge person B into person A
Both groups are really the same person.
1. In **one transaction**: reassign every `faces.person_id = B` to `A`.
2. Keep/choose A's `cover_face_id`.
3. Delete person B.

If the transaction fails partway, it rolls back entirely — no face is left pointing
at a deleted person, and no half-merge state persists. (Optionally log merges to
make them reversible — a stretch goal.)

### Correct a face
A face was grouped with the wrong person, or isn't a face.
- **Wrong person** → set `faces.person_id` to the correct person (existing or a new
  one) **and** set `locked = 1` so re-clustering won't move it again.
- **Not a face** → set `is_valid = 0`; it drops out of clustering and the UI.
- **New person from a face** → create a `persons` row, assign the face to it, lock it.

The invariant tying §5 and §6 together: **`locked` faces are immovable by the
clusterer.** That's the contract that makes manual fixes durable.

---

## 7. Request flow (web app)

```
React (browser) ──HTTP──> FastAPI ──> SQLite
     │                        │
     └── <img src> for thumbnails/crops served by FastAPI static routes
```

Read path (Phase 3): `GET /persons` (grid with cover thumb + count) →
`GET /persons/{id}/photos` (that person's photos). Edit path (Phase 4): endpoints
for rename / merge / reassign-face / flag-not-a-face / new-person-from-face, each
mapping to the operations in §6. API is self-documenting at `/docs`.

---

## 8. Repository layout

```
face-index/
  README.md
  ARCHITECTURE.md         # this file — Checkpoint 1 artifact
  .gitignore              # MUST ignore photos/, *.db, .env, crops/, thumbs/
  pipeline/
    ingest.py             # scan folder -> photos table + thumbnails
    detect_embed.py       # detect faces -> faces table + crops + embeddings
    cluster.py            # embeddings -> persons
    db.py                 # schema + helpers
  api/
    main.py               # FastAPI app
    routes/               # persons, faces, photos endpoints
  web/                    # React + Vite app
  tests/
  data/                   # gitignored: source photos, db, crops (never committed)
```

---

## 9. Privacy & data-leak guardrails (non-negotiable)

- **Local-first.** All processing and storage on-machine until the final optional deploy.
- **.gitignore before data.** `photos/`, `crops/`, `thumbs/`, `*.db`, and `.env` are
  git-ignored from commit #1. Spot-check with `git status` and `git log --stat`.
- **No secrets in code.** Any keys (e.g. Drive API later) live in `.env`, never committed.
- **No third-party face APIs.** Models run locally; weights download once, inference
  is offline.
- **If deploying to Fly.io:** require a login/password, keep it private (not publicly
  indexable), store data on a Fly volume, treat it as personal data.
- **Drive access (if added):** read-only scope only.

---

## 10. Verified setup (Phase 0)

- **Python 3.11.15** (Homebrew), virtual env at `.venv/` (git-ignored).
- Installed: `insightface 1.0.1`, `onnxruntime 1.26.0`, `numpy`, `opencv-python`,
  `Pillow`. CPU inference only (`CPUExecutionProvider`) for stability on Apple Silicon.
- Model pack `buffalo_l` (~300 MB) cached once in `~/.insightface/models`.
- Smoke test (`pipeline/test_insightface.py <image>`): detects faces and prints, per
  face, the bbox, detector score, and a **`(512,)` float32 embedding** — confirming
  the detect→embed path end-to-end.
- Versions to be frozen into `requirements.txt` to keep the working setup reproducible.
