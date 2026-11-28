# DocuMind

DocuMind is a full-stack Retrieval-Augmented Generation (RAG) application for asking questions about uploaded documents. It extracts PDF, DOCX, and TXT content, preserves PDF page metadata, creates overlapping text chunks, embeds them locally, and stores them in persistent ChromaDB. Questions retrieve relevant passages and use Gemini to produce answers with source citations.


## Features

- Upload PDF, DOCX, and TXT files (20 MB maximum by default).
- Extract text from PDF pages, Word paragraphs/tables, and plain text.
- Split text into overlapping chunks and retain source metadata.
- Generate normalized embeddings using Sentence Transformers.
- Persist embeddings and chunk metadata in ChromaDB with cosine-distance search.
- Ask questions with Gemini using retrieved passages as context.
- Return citations with filename, PDF page where available, passage, similarity, and distance.
- List documents and their indexed chunk counts; delete a document or reset the knowledge base.
- Ask for an uploaded-document inventory and document summaries.
- Responsive React/TypeScript interface for document management and chat.

## Architecture

```mermaid
flowchart LR
    Browser["React + TypeScript UI"] -->|REST / multipart| API["FastAPI API"]
    API --> Loader["PDF / DOCX / TXT extraction"]
    Loader --> Splitter["Recursive character chunking"]
    Splitter --> Embed["Sentence Transformers embeddings"]
    Embed --> Chroma["Persistent ChromaDB"]
    API --> Uploads["Original-file storage"]
    Browser -->|Question| API
    API --> Retrieve["Filtered top-k vector retrieval"]
    Retrieve --> Chroma
    Retrieve --> Gemini["Gemini answer generation"]
    Gemini --> API
    API -->|Answer + citations| Browser
```

### Request flows

**Ingestion**

1. The frontend submits multipart files to `POST /api/v1/documents/upload`.
2. The API validates the filename, extension, size, and readable content.
3. Loaders extract text; each PDF page remains a separate source document.
4. The chunker splits text and carries source, document ID, page, and upload metadata into each chunk.
5. Sentence Transformers creates normalized vectors.
6. ChromaDB stores chunk text, vectors, and scalar metadata. The original upload is stored under a generated document ID.
7. The API returns per-file success or failure results.

**Question answering**

1. The frontend posts a question to `POST /api/v1/chat`.
2. The query is embedded and searched against ChromaDB using cosine distance; optional `document_id`, `top_k`, and minimum-similarity controls are supported.
3. Gemini receives the retrieved passages with source labels and grounding instructions.
4. The API returns the generated answer and citations. If retrieval supplies no context, the generator abstains.

## Technology stack

| Area | Technology |
|---|---|
| Backend API | Python 3.12+, FastAPI, Uvicorn, Pydantic Settings |
| Parsing | pypdf, python-docx |
| Chunking | LangChain text splitters |
| Embeddings | ChromaDB's CPU ONNX implementation of `all-MiniLM-L6-v2` (384 dimensions) |
| Vector store | ChromaDB persistent local storage, cosine distance |
| Generation | Gemini via `langchain-google-genai` |
| Frontend | React, TypeScript, Vite, lucide-react |
| Tests | pytest, FastAPI TestClient/httpx |

## Repository layout

```text
.python-version       Python runtime pin for deployment
backend/
  app/
    api/                 FastAPI health, documents, and chat endpoints
    core/                Environment-backed settings
    schemas/             Pydantic request/response models
    services/            Loading, chunking, embedding, retrieval, RAG, ChromaDB
    utils/               Upload validation
  tests/                 Backend unit and API tests
  requirements.txt
  .env.example
frontend/
  src/
    components/          Sidebar, topbar, overview, documents, chat
    hooks/               Document and chat state/API workflows
    lib/api.ts           Typed API client
    App.tsx
```

## Requirements

- Python 3.12 (the backend uses Python 3.10+ type syntax; Python 3.12 is the tested/project target).
- Node.js compatible with the installed Vite version (Node 20.19+ or 22.12+ recommended for Vite 8).
- npm.
- A Gemini API key for generated answers.
- Enough disk space for the embedding model, uploaded files, and persistent ChromaDB data.

## Local development

Run the backend and frontend in separate terminals from the repository root.

### 1. Configure the backend

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` locally and set `GEMINI_API_KEY`. The example file lists supported settings.

Key settings:

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini credential; required for generation | empty |
| `GEMINI_MODEL` | Gemini model name accepted by your API account | `gemini-3.5-flash-lite` in Python settings; `.env.example` overrides it |
| `GEMINI_TEMPERATURE` | Generation temperature | `0.2` |
| `GEMINI_MAX_OUTPUT_TOKENS` | Maximum answer size | `2048` |
| `CHROMA_PERSIST_DIRECTORY` | Persistent ChromaDB directory | `./chroma_db` |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection | `documind_documents` |
| `UPLOAD_DIRECTORY` | Original uploaded files | `./uploads` |
| `MAX_UPLOAD_SIZE_MB` | Maximum size per file | `20` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Character chunking configuration | `1000` / `200` |
| `RAG_TOP_K` | Default number of retrieval results | `5` |
| `RAG_MIN_SIMILARITY` | Default minimum cosine similarity | `0.25` |
| `FRONTEND_URL` | Allowed browser origin for CORS | `http://localhost:5173` |
| `DEBUG` | FastAPI debug mode | `True` |

Start the API from the `backend` directory:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The first embedding request downloads ChromaDB's ONNX model if it is not cached. It uses the same all-MiniLM-L6-v2 model and 384-dimensional vectors as the previous Sentence Transformers implementation. API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs).

### 2. Configure and run the frontend

```bash
cd frontend
npm ci
```

The API client defaults to `http://localhost:8000/api/v1`. To override it, create `frontend/.env.local`:

```dotenv
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

Then run:

```bash
npm run dev
```

Open the Vite URL shown in the terminal (normally [http://localhost:5173](http://localhost:5173)). `VITE_*` values are public browser configuration; never put API keys in frontend environment variables.

## API overview

All endpoints are under `/api/v1`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Basic API liveness |
| `GET` | `/ready` | Storage readiness details and indexed chunk count |
| `POST` | `/documents/upload` | Upload one or more PDF/DOCX/TXT files |
| `GET` | `/documents` | List indexed documents and metadata |
| `DELETE` | `/documents/{document_id}` | Delete one document and its chunks |
| `DELETE` | `/documents` | Delete all indexed chunks and uploaded files |
| `POST` | `/chat` | Ask a question against the knowledge base |

Example chat request:

```json
{
  "question": "What experience does the resume describe?",
  "document_id": null,
  "top_k": 5,
  "min_similarity": 0.25
}
```

Document-specific retrieval can be requested with `document_id`. Chat responses include the answer, retrieved chunk count, and source objects with filename, page (for PDFs), passage content, similarity, and distance. Interactive request/response schemas are in FastAPI's `/docs`.

## Tests and checks

Backend tests (run from `backend/` with the Python 3.12 virtual environment activated):

```bash
pytest
```

Frontend production build/type check:

```bash
cd frontend
npm ci
npm run build
```

Frontend lint:

```bash
npm run lint
```

## Data, privacy, and operations

- The backend stores originals in `UPLOAD_DIRECTORY` and vectors/metadata in `CHROMA_PERSIST_DIRECTORY`. Back up both together.
- The default paths are relative to the backend process working directory. Use explicit absolute paths in deployments.
- Deleting the knowledge base removes all files in the configured uploads directory and resets the configured Chroma collection. Do not point these settings at directories containing unrelated data.
- The project has no user authentication or per-user data isolation. Do not expose a public deployment for confidential documents without adding authentication, authorization, quotas, and appropriate storage controls.
- Uploaded documents are used as model context when a chat question is answered. Avoid uploading sensitive content unless your policies permit it.
- Only the configured `FRONTEND_URL` is allowed by the current CORS setup.
- Local ChromaDB is a single-instance storage approach; this deployment design is not horizontally scalable without moving to a managed/shared vector store and coordinated file storage.

## Limitations and future work

- Search quality depends on extraction quality, chunk size/overlap, the embedding model, and the retrieval threshold.
- Scanned/image-only PDFs are not OCR'd and may be rejected when no text can be extracted.
- Gemini and embedding model availability/networking affect application behavior.
- There is no authentication, user/workspace boundary, or usage billing layer.
- For larger multi-user deployments, consider object storage for originals, a managed vector database, background ingestion jobs, auth, and automated RAG evaluation.
