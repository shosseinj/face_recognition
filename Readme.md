# Face recognition API and vector search

The [vision service](Face_ai/main.py) processes images. The [backend](backend/app/main.py) exposes the [API routes](backend/app/api.py). Qdrant holds vectors for similarity search, while Alembic manages the relational schema.

For a local test, start with an isolated database and a new vector collection. The [synthetic detection generator](generate_fake_detections.py) is a starting point for checking the API independently of camera capture. Review its target configuration before writing any records.

## Development Services

Qdrant can be started locally with Docker and the API can be run with Uvicorn. Exact model paths, collection names, thresholds, and deployment parameters should be configured for the target environment rather than hard-coded into application code.

## Scope

The project explores end-to-end integration of face detection/recognition, embedding search, API services, and persistent metadata. It is primarily an engineering prototype and should not be treated as a biometric benchmark implementation.

## Privacy and Data Handling

Face images, embeddings, identity metadata, and application databases are sensitive biometric data. Public repositories should contain only synthetic or explicitly shareable examples. Local Qdrant storage and application database files should be excluded from version control for a public research portfolio.

## Installation

Create a Python environment and install the recorded dependencies. Run Qdrant separately before starting the API:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
docker run --name face-qdrant -p 7000:6333 -p 7001:6334 qdrant/qdrant
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

The included `Dockerfile` is an alternative for environments with the required GPU runtime.

## Running a local experiment

The primary API is under `backend/app/`; database migrations use Alembic; `Face_ai/` contains face-processing code. Configure model paths and a new, private database before use. Do not run experiments against the committed SQLite or Qdrant data until its provenance and consent status have been verified.
