# Putting the demo online

The service needs a Python process and about 400 MB of RAM. It does **not**
need Neo4j, a GPU or an API key, because the default configuration uses the
in-memory store and the extractive generator. That is what makes a free host
viable.

## Recommended: Hugging Face Spaces

Free, no credit card, gives a public URL, and it is a normal place for research
demos to live — which matters if the link is going on a CV.

1. Create a Space at <https://huggingface.co/new-space>: pick **Docker** →
   **Blank**, and make it public.
2. Clone it and copy the project in:

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<space-name>
   cd <space-name>
   # copy everything except the virtualenv and raw downloads
   rsync -av --exclude .venv --exclude data/raw --exclude .git \
         ~/Documents/New_project/Project_1/ .
   ```

3. The prepared dataset is listed in `.gitignore`, so add it deliberately:

   ```bash
   git add -f data/processed/nodes.tsv.gz data/processed/edges.tsv.gz
   ```

   It is about 1 MB, well inside normal git limits. The alternative is to
   uncomment the `build-dataset` line in the `Dockerfile` and let the image
   download Hetionet at build time.

4. Add the Space header to the top of `README.md` (Spaces reads this):

   ```yaml
   ---
   title: Biomedical GraphRAG
   emoji: 🧬
   colorFrom: indigo
   colorTo: purple
   sdk: docker
   app_port: 7860
   pinned: false
   license: mit
   ---
   ```

5. Push:

   ```bash
   git add -A && git commit -m "Biomedical GraphRAG demo" && git push
   ```

The build takes a few minutes. Your URL will be
`https://huggingface.co/spaces/<your-username>/<space-name>`.

## Alternatives

| Host | Free tier | Notes |
|---|---|---|
| **Hugging Face Spaces** | Yes, 16 GB RAM | Best fit for a research demo; sleeps when idle |
| **Render** | Yes, 512 MB | Reads `$PORT`; change the `CMD` to use it |
| **Fly.io** | Small free allowance | Good if you later want Neo4j alongside |
| **Railway** | Trial credit | Simplest Docker deploy, but not free long-term |

For Render or Railway, change the last line of the `Dockerfile` to:

```dockerfile
CMD ["sh", "-c", "uvicorn biograph.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
```

## Running the container locally first

Always check the image before pushing it:

```bash
docker build -t biograph .
docker run --rm -p 7860:7860 biograph
# open http://localhost:7860
```

## If you later want Neo4j in the cloud

Neo4j AuraDB has a free tier. Create an instance, then set these as secrets on
the host (never commit them):

```
BIOGRAPH_STORE=neo4j
BIOGRAPH_NEO4J_URI=neo4j+s://<id>.databases.neo4j.io
BIOGRAPH_NEO4J_USER=neo4j
BIOGRAPH_NEO4J_PASSWORD=<password>
```

Note the `neo4j+s://` scheme: Aura requires an encrypted connection. Load the
graph once from your laptop with `biograph ingest --no-pubmed` pointed at the
same credentials.

Only do this if you want the demo to *show* Neo4j. The answers are identical
either way, and the memory store is faster and free.
