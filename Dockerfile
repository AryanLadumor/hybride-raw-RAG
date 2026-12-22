FROM ollama/ollama:latest AS ollama
FROM python:3.13.9-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libopenblas0 libgomp1 libvulkan1 && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=http://127.0.0.1:11434 \
    OLLAMA_MODELS=/home/user/.ollama/models \
    PUBLIC_DEMO=true \
    PORT=7860

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY --chown=user:user app ./app
COPY --chown=user:user docs ./docs
COPY --chown=user:user start.sh ./start.sh
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh
USER user
EXPOSE 7860
CMD ["/bin/sh", "start.sh"]
