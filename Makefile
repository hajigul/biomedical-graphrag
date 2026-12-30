# Biomedical GraphRAG - common tasks.
# Run `make` with no target to see this list.

PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help setup data ingest ingest-offline run ask test test-all lint format \
        eval neo4j-up neo4j-down neo4j-logs smoke clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

setup: $(BIN)/python ## Create the virtualenv and install the package
	$(BIN)/pip install -e ".[dev]"
	@test -f .env || cp .env.example .env
	@echo "Ready. Next: make data"

setup-embed: setup ## Also install real sentence embeddings (large download)
	$(BIN)/pip install -e ".[embed]"

data: ## Download Hetionet and build the working subgraph
	$(BIN)/biograph build-dataset

ingest: ## Load the graph and fetch PubMed abstracts
	$(BIN)/biograph ingest

ingest-offline: ## Load the graph without touching the network
	$(BIN)/biograph ingest --no-pubmed

run: ## Start the web service on http://127.0.0.1:8000
	$(BIN)/biograph serve

ask: ## Ask one question: make ask Q="which drugs treat asthma?"
	@$(BIN)/biograph ask "$(Q)"

stats: ## Show what is in the store
	$(BIN)/biograph stats

test: ## Run the test suite (skips the Neo4j tests)
	$(BIN)/pytest -q

test-all: ## Run everything, including the Neo4j integration tests
	$(BIN)/pytest -q -m "neo4j or not neo4j"

lint: ## Check style and types
	$(BIN)/ruff check src tests
	$(BIN)/mypy src/biograph || true

format: ## Apply formatting fixes
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

eval: ## Run the evaluation suite and write reports/eval.json
	$(BIN)/biograph eval

neo4j-up: ## Start Neo4j in Docker
	docker compose up -d
	@echo "Waiting for Neo4j to accept connections..."
	@until docker compose exec -T neo4j cypher-shell -u neo4j \
	  -p "$${BIOGRAPH_NEO4J_PASSWORD:-biograph-local-dev}" "RETURN 1" >/dev/null 2>&1; \
	  do sleep 3; done
	@echo "Neo4j is up: http://localhost:7474"

neo4j-down: ## Stop Neo4j and delete its data
	docker compose down -v

neo4j-logs: ## Follow the Neo4j logs
	docker compose logs -f neo4j

smoke: ## End-to-end check against a real Neo4j
	./scripts/smoke_neo4j.sh

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
