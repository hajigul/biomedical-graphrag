# Image for the public demo: memory store, no database, no language model.
# Port 7860 is what Hugging Face Spaces expects; other hosts usually read $PORT.
FROM python:3.12-slim

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user

WORKDIR /app

# Dependencies first, so later layers do not invalidate this one.
COPY pyproject.toml README.md ./
COPY src ./src
# Installed in editable mode on purpose: the settings resolve the data and
# config directories relative to the package, which only works from a checkout.
RUN pip install --no-cache-dir -e .

COPY config ./config

# Hetionet is downloaded here rather than committed, because the Hub rejects
# binary files in plain git and the dataset is derived data anyway. This also
# keeps the repository text-only.
RUN python -m biograph.cli build-dataset

# Everything the app may write to at runtime has to belong to the runtime user.
RUN chown -R user:user /app
USER user

ENV PYTHONUNBUFFERED=1 \
    BIOGRAPH_STORE=memory \
    BIOGRAPH_LLM=extractive \
    BIOGRAPH_EMBEDDER=hashing

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:7860/api/health').status_code==200 else 1)"

CMD ["uvicorn", "biograph.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
