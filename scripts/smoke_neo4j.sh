#!/usr/bin/env bash
# End-to-end check of the Neo4j path: schema, load, traverse, retrieve, answer.
# Run after `make neo4j-up`.  Exits non-zero on the first failure.
set -euo pipefail

BIN="${BIN:-.venv/bin}"
export BIOGRAPH_STORE=neo4j
export BIOGRAPH_NEO4J_PASSWORD="${BIOGRAPH_NEO4J_PASSWORD:-biograph-local-dev}"

step() { printf '\n\033[36m==> %s\033[0m\n' "$1"; }

step "Checking the prepared dataset"
if [ ! -f data/processed/nodes.tsv.gz ]; then
  echo "No dataset yet. Run: make data" >&2
  exit 1
fi

step "Loading the graph into Neo4j (this takes a few minutes the first time)"
"$BIN/biograph" ingest --no-pubmed

step "Store contents"
"$BIN/biograph" stats

step "Asking a question that needs a two-hop traversal"
"$BIN/biograph" ask "Which approved drugs target genes in the TCA Cycle pathway?" --no-evidence

step "Asking a question that must be refused"
"$BIN/biograph" ask "Which drugs treat Zyzzlebork syndrome?" --no-evidence

step "Running the Neo4j integration tests"
"$BIN/pytest" -q -m neo4j

step "Running the evaluation suite against Neo4j"
"$BIN/biograph" eval --out reports/eval-neo4j.json --questions 40

printf '\n\033[32mSmoke test passed.\033[0m\n'
