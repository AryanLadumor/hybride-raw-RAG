# Hybrid RAG — Python & FastAPI

Upload a collection of text documents and ask questions across them. This local web application combines semantic vector search with keyword search, then generates answers from retrieved evidence with source references. BM25 and Reciprocal Rank Fusion (RRF) are implemented from scratch, without LangChain or LlamaIndex.

## Architecture

```mermaid
flowchart TD
    A[Upload TXT documents] --> B[Validate and chunk text]
    B --> C[Ollama document embeddings]
    C --> D[(Qdrant Cloud)]
    B --> S[(SQLite inverted index)]
    Q[User question] --> E[Ollama query embedding]
    E --> F[Dense retrieval]
    D --> F
    Q --> G[BM25 sparse retrieval]
    S --> G
    F --> H[Reciprocal Rank Fusion]
    G --> H
    H --> I[Build context from top 3 chunks]
    I --> J[Gemini answer generation]
    J --> K[Answer and source references]
```

### Technology stack

- **Backend:** Python 3.13.9, FastAPI, Pydantic Settings, HTTPX
- **Embeddings:** Ollama, nomic-embed-text:latest (768 dimensions)
- **Vector database:** Qdrant Cloud, cosine similarity
- **Sparse retrieval:** SQLite inverted index and custom BM25 scoring
- **Hybrid retrieval:** Custom Reciprocal Rank Fusion (RRF)
- **LLM:** Google Gemini, official Google Gen AI Python SDK
- **Frontend:** HTML, CSS and JavaScript served by FastAPI

## Getting started

Ollama and the FastAPI application run locally. Qdrant Cloud and Gemini require internet access and your own credentials.

### 1. Clone the repository and install dependencies

Install [Python 3.13](https://www.python.org/downloads/) if needed. On Windows PowerShell:

```powershell
git clone https://github.com/AryanLadumor/hybride-raw-RAG.git
cd hybride-raw-RAG
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, use `python3.13 -m venv .venv` and `source .venv/bin/activate`, then install the same requirements.

### 2. Install and configure Ollama

1. Download Ollama from [ollama.com/download](https://ollama.com/download) and install it.
2. Start the Ollama application. If the server is not already running, open another terminal and run `ollama serve`.
3. Download the embedding model:

```bash
ollama pull nomic-embed-text:latest
ollama list
```

Leave Ollama running at http://localhost:11434 while indexing and querying. It is used only for embeddings; Gemini generates the answers.

### 3. Configure Qdrant Cloud and Gemini

- Create a cluster at [Qdrant Cloud](https://cloud.qdrant.io/). Copy its HTTPS endpoint and create an API key with read/write access.
- Obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The default generation model is gemini-3.5-flash-lite; ensure your key can access it.
- Copy the template:

```powershell
Copy-Item .env.example .env
```

On macOS/Linux, use `cp .env.example .env`. Open .env and fill in your own Qdrant host, Qdrant API key and Gemini API key. Keep the default embedding model and dimensions unless you intend to rebuild the indexes.

Never commit .env. It is excluded from Git.

### 4. Start the application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000). No sample data needs to be indexed first.

### 5. Upload documents and ask questions

1. Select multiple UTF-8 or UTF-16 TXT files, or drag them onto the upload area.
2. Wait for the indexing progress to finish. Each file is embedded in batches, stored in Qdrant, and added to the persistent local BM25 index.
3. Ask a question. The app retrieves relevant chunks with dense and sparse search, fuses the ranks with RRF, and sends only the selected reference passages to Gemini.
4. Expand the source passages to inspect the evidence and fused scores.

Documents remain indexed after restarting the server. A new local workspace gets an isolated Qdrant collection; the SQLite file stores document metadata, chunk text and term frequencies. The frontend lists documents with pagination.

You can repeatedly upload additional files. The current per-file limit is 10 MB, and the API accepts at most 20 files per request (the browser sends them one at a time). Duplicate filenames are rejected; rename a file if you want to add a different version. Long paragraphs are split into bounded chunks.

**Privacy:** The frontend and SQLite index run locally, but uploaded passages and vectors are stored in Qdrant Cloud, and retrieved passages are sent to Gemini. Only upload content you are authorized to share with these services. Local data is excluded from Git.

## REST API

Swagger documentation: [http://localhost:8000/docs](http://localhost:8000/docs).

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Local document workspace |
| GET | /health | Embedding configuration |
| GET | /documents | Paginated uploaded document list |
| POST | /documents | Multipart TXT file upload (field: files) |
| POST | /query | Generate an answer from uploaded documents |

Example query:

```json
{
  "question": "What do my uploaded documents say about project planning?",
  "scope": "uploads"
}
```

The response contains an answer and sources. Every source contains a nested payload with text, filePath and paragraphIndex (sequential chunk number for uploaded files), plus the fused RRF score.

### Original sample corpus (optional)

The original three sample documents are preserved separately for the learning workflow. To index and query them:

```bash
python -m app.indexing.index
python -m app.querying.query "Who founded SpaceX?" --samples
```

The default command queries uploaded documents instead:

```bash
python -m app.querying.query --check-model
python -m app.querying.query "What is the main topic of my documents?"
```

### Tests

```bash
python -m unittest -v test_bm25 test_rrf test_query test_api test_uploads
```

Automated tests use mock embeddings/Gemini and an in-memory Qdrant instance for uploaded-document integration. Actual external service connectivity requires your own credentials.

## Project structure

```text
app/
  main.py               # FastAPI entry point
  config.py             # Environment configuration
  schemas.py            # API request/response validation
  indexing/             # Sample indexing and upload indexing
    upload_corpus.py    # SQLite document store and inverted BM25 index
    upload_document.py  # File validation, chunking and batched embeddings
  querying/             # Retrieval, RRF, context and Gemini generation
    retrieval/          # Dense and sparse retrieval
  shared/               # Ollama embeddings and Qdrant client
  routers/              # Query and upload endpoints
  static/               # Browser interface
docs/                   # Optional sample corpus
data/                   # Generated local SQLite index (Git ignored)
```

## Scope and limitations

The project is a local single-user application. It uses an incremental persisted inverted index rather than re-tokenizing every uploaded file on every query. It is not benchmarked for millions or billions of documents. Very large collections would require background ingestion jobs, distributed indexing, resource monitoring, and further evaluation. Retrieved source text should always be checked against generated answers.
