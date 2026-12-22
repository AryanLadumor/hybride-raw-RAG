#!/bin/sh
set -eu

# Start Ollama on loopback so only the FastAPI service is public.
ollama serve &
ollama_pid=$!
trap 'kill "$ollama_pid" 2>/dev/null || true' EXIT

attempts=0
until ollama list >/dev/null 2>&1; do
    attempts=$((attempts + 1))
    if [ "$attempts" -ge 60 ]; then
        echo "Ollama did not start"
        exit 1
    fi
    sleep 1
done

# Pull the same embedding model used to index the Qdrant collection.
ollama pull "${EMBEDDING_MODEL:-nomic-embed-text:latest}"
python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7860}"
