---
title: Hybrid RAG
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
base_path: /demo
---

# Hybrid RAG — Python / FastAPI

Custom hybrid retrieval using Ollama `nomic-embed-text`, Qdrant Cloud, BM25 and Reciprocal Rank Fusion, with Gemini for grounded responses. The browser demo displays answers and retrieved source passages. BM25 and RRF are implemented from scratch.

## Run locally

Configure these private environment variables in `.env` (never commit it): `QDRANT_HOST`, `QDRANT_API_KEY`, `GEMINI_API_KEY`. The model defaults to `gemini-3.5-flash-lite` and collection to `people_nomic_v15_python`.

```powershell
ollama pull nomic-embed-text:latest
python -m pip install -r requirements-deploy.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000/demo or `/docs` for the API. Index documents with `python -m app.indexing.index` if the collection has not already been populated.

## Temporary public demo

Set `$env:PUBLIC_DEMO='true'` before starting Uvicorn. Run `cloudflared tunnel --url http://localhost:8000` in a separate terminal. The resulting HTTPS URL works only while your local server, Ollama and tunnel remain running; it is not permanent hosting. Public demo mode adds a basic process-local request quota (5/minute and 40/24 hours).

## Persistent cloud deployment (Docker Space)

Create a public Docker Space on Hugging Face and upload the contents of this repository, using a write token or the web UI. In the Space Settings, configure `QDRANT_HOST`, `QDRANT_API_KEY`, and `GEMINI_API_KEY` as runtime secrets. The default collection must already be indexed using the same Ollama embedding model. The Dockerfile runs Ollama and FastAPI together, downloading the embedding model on startup. The Space may sleep on free hardware and cold starts may take time. The Docker image has not been verified by a full cloud build yet.

## Tests

```powershell
python -m unittest -v test_bm25 test_rrf test_query test_api
python -m app.querying.query "Who founded SpaceX?"
```
