# Image for the public demo: memory store, no database, no language model.
FROM python:3.12-slim

RUN useradd -m -u 1000 user

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
# Editable install: the settings resolve the data and config directories
# relative to the package, which only works from a checkout.
RUN pip install --no-cache-dir -e .

COPY config ./config

# Hetionet is downloaded here rather than committed, so the repo stays text-only.
RUN python -m biograph.cli build-dataset

RUN chown -R user:user /app
USER user

ENV PYTHONUNBUFFERED=1 \
    BIOGRAPH_STORE=memory \
    BIOGRAPH_LLM=extractive \
    BIOGRAPH_EMBEDDER=hashing

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,httpx,sys; port=os.environ.get('PORT','7860'); sys.exit(0 if httpx.get(f'http://localhost:{port}/api/health').status_code==200 else 1)"

# Shell form on purpose: Spaces fixes the port at 7860, Render and Railway
# inject $PORT. This works on all of them.
CMD ["sh", "-c", "uvicorn biograph.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
