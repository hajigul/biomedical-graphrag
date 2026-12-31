# Biomedical GraphRAG

[![CI](https://github.com/hajigul/biomedical-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/hajigul/biomedical-graphrag/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)
[![Types: mypy](https://img.shields.io/badge/types-mypy-1F5082)](https://mypy-lang.org/)
[![Tests](https://img.shields.io/badge/tests-69%20passing-success)](tests)
[![Graph: Hetionet](https://img.shields.io/badge/graph-Hetionet%20v1.0-8A63D2)](https://het.io/)

<p align="center">
  <img src="docs/figures/fig4_social_card.png" alt="Biomedical GraphRAG: answers that cite their evidence, and refuse when they cannot" width="100%">
</p>

Ask a biomedical question in plain English and get an answer where **every claim
carries a citation to a specific graph edge or a specific paper** — plus an audit
that tells you when the answer strayed from its evidence.

```
$ biograph ask "Which approved drugs target genes in the TCA Cycle pathway?"

The knowledge graph records 1 compound that binds a gene in TCA Cycle: Valproic
Acid [G1]. The strongest link is Valproic Acid -BINDS-> OGDH -PARTICIPATES_IN->
TCA Cycle [G1] (binds 1 gene(s) in this pathway). Note: Hetionet does not record
regulatory approval, so 'approved' is read as 'has a recorded treats or
palliates indication'.

intent=compounds_for_pathway generator=extractive 1 ms
citations valid 100% | grounded sentences 100%

 ref  | kind  | detail
 [G1] | graph | Valproic Acid -BINDS-> OGDH -PARTICIPATES_IN-> TCA Cycle
```

Questions like this normally mean cross-referencing several databases by hand,
which is slow, hard to repeat and easy to get wrong. This service answers them
from one graph, in milliseconds, and shows its working.

---

## Contents

- [See it work](#see-it-work)
- [What makes this different](#what-makes-this-different)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Using Neo4j](#using-neo4j)
- [The literature layer](#the-literature-layer)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Development](#development)
- [Limitations](#limitations)
- [Data, licensing and citation](#data-licensing-and-citation)

---

## See it work

The same engine drives a web interface. Here is one interaction, in two steps.

**1. Ask a question that carries a constraint.**

<p align="center">
  <img src="docs/images/walkthrough-1-constrained.png" alt="The answer names one compound, Valproic Acid, and adds a note explaining that Hetionet records no regulatory approval" width="100%">
</p>

The word *approved* has no direct counterpart in Hetionet, so the planner
substitutes the closest thing the graph does record — a compound with a `TREATS`
or `PALLIATES` indication — narrows four candidates to one, and then **states
the substitution it made** rather than leaving you to guess. Three nodes, two
edges: a single path, every element of it citable.

**2. Click a node to widen the question.**

<p align="center">
  <img src="docs/images/walkthrough-2-expanded.png" alt="After clicking the TCA Cycle node, all four compounds that bind a gene in the pathway appear, nine nodes and eight edges" width="100%">
</p>

Clicking **TCA Cycle** asks a fresh question about that node, without the
approval filter, and all four compounds appear — each through the gene it binds.
Green is the resolved anchor; the badges are the audit, computed after the
answer was written, not asserted by it.

---

## What makes this different

Most GraphRAG demos stop at "it returned something". The three things this
project does instead:

**1. Every answer is audited against its own evidence.**
After an answer is written, `audit_answer` checks that each citation marker
resolves to retrieved evidence, counts sentences with no citation at all, and
flags any drug, gene, pathway or disease the answer named that was *not* in the
evidence. The score is returned by the API and shown in the UI, so a bad answer
looks bad instead of looking confident.

<p align="center">
  <img src="docs/figures/fig3_audit.png" alt="How the audit works: markers in the answer resolve to a graph edge and a PubMed abstract, and three checks run over the result" width="100%">
</p>

**2. It refuses questions it cannot ground.**
Fuzzy matching will always find *something*: "the Flobbernaut Signalling
pathway" shares the word *signalling* with hundreds of real pathways. The
planner detects words that appear nowhere in the graph's vocabulary and
abstains instead of answering about the wrong pathway. On the evaluation set
this is correct 100% of the time.

**3. It runs with no database, no model and no API key.**
The default configuration answers questions from a pure-Python store, so a
fresh clone works in two minutes and CI needs no services. Switching to Neo4j
and a local LLM is two lines in `.env`, and the same test suite covers both.

---

## Quickstart

Requires Python 3.10+. Nothing else.

```bash
make setup           # virtualenv + dependencies + .env
make data            # download Hetionet, build the subgraph (~1 min)
make ingest-offline  # load the graph, skip PubMed
make run             # http://127.0.0.1:8000
```

Or from the command line:

```bash
.venv/bin/biograph ask "Which drugs treat breast cancer?"
.venv/bin/biograph ask "What genes participate in the Apoptosis pathway?"
.venv/bin/biograph ask "Which pathways are affected by Acetylsalicylic acid?"
.venv/bin/biograph stats
```

`make help` lists every target.

### The working dataset

`make data` downloads Hetionet v1.0 and reduces it to the slice these questions
need:

| | |
|---|---|
| Nodes | 16,039 (12,257 genes, 1,822 pathways, 1,481 compounds, 345 pharmacologic classes, 134 diseases) |
| Edges | 150,598 |
| Edge types | BINDS, UPREGULATES, DOWNREGULATES, TREATS, PALLIATES, ASSOCIATES, PARTICIPATES_IN, INCLUDES |
| On disk | under 1 MB compressed |

Hetionet itself has 47,031 nodes and 2.25 M edges across 24 edge types; most of
it (anatomy, gene ontology, side effects) is irrelevant to these questions and
only slows the graph down. `biograph build-dataset --full` keeps everything.

---

## How it works

```mermaid
flowchart TD
    Q["Question<br/>Which approved drugs target genes in the TCA Cycle?"]
    P["Planner<br/>target kind → Compound<br/>anchor → Pathway::WP78<br/>out-of-vocabulary check"]
    ABS["Abstain<br/>refuses rather than answering<br/>about the nearest fuzzy match"]
    G["Graph traversal<br/>templated, bounded<br/>Compound → BINDS → Gene<br/>→ PARTICIPATES_IN → Pathway"]
    D["Document retrieval<br/>vector · full text · entity mention<br/>fused by reciprocal rank"]
    A["Answer + audit<br/>extractive, or a local LLM via Ollama<br/>every marker resolved · stray entities flagged"]
    OUT["Cited answer<br/>+ audit scores"]

    Q --> P
    P -- "term absent from the graph" --> ABS
    P -- "intent = compounds_for_pathway" --> G
    P --> D
    G -- "G1 G2 G3 …" --> A
    D -- "P1 P2 P3 …" --> A
    A --> OUT

    style ABS fill:#3d2a12,stroke:#d29922,color:#e6edf3
    style A fill:#12301c,stroke:#3fb950,color:#e6edf3
    style OUT fill:#0d2818,stroke:#3fb950,color:#e6edf3
```

The two retrieval channels run independently and are fused, so an answer can be
supported by the graph, by the literature, or by both — and the audit can tell
you which.

### Why templated traversal rather than text-to-Cypher

A model that writes Cypher can emit an unbounded query, hallucinate a
relationship type, or quietly return the wrong thing. The six traversal
templates here are bounded, reviewable and fast, and when a question fits none
of them the planner says so rather than guessing. The cost is coverage, and the
evaluation measures exactly that: intent routing is correct on 99% of generated
questions, and anything unrecognised falls back to a plain neighbourhood query.

### The three document channels

Scores from embeddings, Lucene and entity-mention counts are on completely
different scales, so they are combined with reciprocal rank fusion rather than
by averaging. A paper found by two channels outranks one found by a single
channel even if its raw score was lower.

---

## Using Neo4j

The memory store is the default; Neo4j is the production path.

```bash
make neo4j-up                    # starts Neo4j 5.26 in Docker
# in .env, set:  BIOGRAPH_STORE=neo4j
make ingest-offline              # creates schema + loads 150k edges
make smoke                       # full end-to-end check
```

The loader creates uniqueness constraints, property indexes, two full-text
indexes and a native vector index. It uses plain Cypher only — **no APOC and no
GDS** — so `docker compose up` is the entire setup. Writes are batched through
`UNWIND`.

Both stores implement the same `GraphStore` interface, and
`tests/test_neo4j.py::test_traversal_matches_the_memory_store` asserts the two
return the same answers, so the no-database mode cannot silently drift from the
real one.

Neo4j browser: <http://localhost:7474> (user `neo4j`, password from `.env`).

---

## The literature layer

```bash
make ingest          # fetch PubMed abstracts and index them
```

For the best-connected pathways and diseases, this fetches abstracts through
NCBI E-utilities, links each one to graph nodes by entity resolution, embeds it,
and stores it alongside the graph. Answers can then cite papers `[P1]` as well
as edges `[G1]`.

PubMed records are **not** redistributed with this project; they are fetched on
your machine. Set `BIOGRAPH_PUBMED_EMAIL` (NCBI asks for a contact address) and
optionally `BIOGRAPH_PUBMED_API_KEY`, which raises the rate limit from 3 to 10
requests per second.

### Entity resolution

Three layers, cheapest first: exact match on a normalised surface form, then a
curated alias table, then fuzzy matching with token blocking. The alias table
exists because no string metric gets from "cyclooxygenase 1" to the symbol
*PTGS1* — the similarity between those two strings is below 0.5. Edit
`config/aliases.tsv` to extend it; a production deployment would generate it
from HGNC, MeSH or UMLS.

---

## Evaluation

```bash
make eval            # writes reports/eval.json
```

<p align="center">
  <img src="docs/figures/fig2_evaluation.png" alt="Evaluation over 120 generated questions: citation validity 1.00, correct abstention 1.00, intent routing 0.99, entity linking 0.97, precision@25 0.89, recall@25 0.74" width="100%">
</p>

Gold answers are computed from the raw edge lists by set logic that is
**independent of the store's traversal code**, so a bug in a Cypher query shows
up as a failure rather than being confirmed. Questions are generated from the
graph in several phrasings per entity, plus deliberately unanswerable ones.

Every figure above is regenerated from these numbers by `python docs/figures/make_figures.py`.

Results, 120 questions, memory store, hashing embedder, extractive generator:

| category | n | anchor | intent | R@25 | P@25 | abstain | citations | mean ms |
|---|---|---|---|---|---|---|---|---|
| overall | 120 | 0.97 | 0.99 | 0.74 | 0.89 | 1.00 | 1.00 | 4 |
| direct | 49 | 0.98 | 1.00 | 0.71 | 0.91 | 1.00 | 1.00 | 3 |
| paraphrase | 67 | 0.96 | 0.99 | 0.77 | 0.87 | 1.00 | 1.00 | 3 |
| unanswerable | 4 | – | – | – | – | 1.00 | 1.00 | 33 |

Grounded sentences: **1.00**. Entities named but absent from the evidence: **0**. p95 latency: **~7 ms**.

**What these numbers mean**

- *anchor* — entity linking picked the right node. The 3% of misses are nearly
  all pathways with near-duplicate names, such as the several "Synthesis of bile
  acids and bile salts" variants.
- *intent* — the planner chose the right traversal.
- *R@k / P@k* — against the graph's own answer set. Mean gold-set size is 59,
  so recall at k=25 is capped by construction; raise `top_k_graph` to trade
  precision for recall.
- *abstain* — refused the unanswerable questions, and only those.
- *citations* — every marker in every answer resolved to retrieved evidence.

**What they do not mean**

This measures question understanding, entity linking, intent routing and
retrieval. It treats Hetionet as ground truth, so it says nothing about whether
the underlying biology is right. The extractive generator cannot hallucinate by
construction; switch `BIOGRAPH_LLM=ollama` and re-run to see what a real model
does to the groundedness and stray-entity columns — that comparison is the
point of having both.

---

## Configuration

Everything is set in `.env` (copy from `.env.example`) or the environment.

| Variable | Default | Notes |
|---|---|---|
| `BIOGRAPH_STORE` | `memory` | `memory` or `neo4j` |
| `BIOGRAPH_LLM` | `extractive` | `extractive` (no model) or `ollama` |
| `BIOGRAPH_OLLAMA_MODEL` | `llama3.2:3b` | Falls back to extractive if not pulled |
| `BIOGRAPH_EMBEDDER` | `hashing` | `hashing` (tests) or `sentence-transformers` |
| `BIOGRAPH_TOP_K_GRAPH` | `50` | Graph results per question |
| `BIOGRAPH_TOP_K_DOCUMENTS` | `8` | Papers per question after fusion |
| `BIOGRAPH_PUBMED_EMAIL` | – | Requested by NCBI |

The `hashing` embedder is a bag-of-words hash, **not** a semantic model. It
exists so tests and CI never download anything. For real retrieval:

```bash
make setup-embed     # installs sentence-transformers
# .env: BIOGRAPH_EMBEDDER=sentence-transformers
```

On Apple Silicon the model runs on the MPS backend automatically.

---

## Development

```bash
make test        # 64 tests, no services needed
make test-all    # adds the Neo4j integration tests
make lint        # ruff + mypy
make eval
```

CI runs the suite on Python 3.10 and 3.12, plus a job with a real Neo4j service
container for the integration tests.

Test coverage is 69% overall. The uncovered parts are deliberately the ones that
need live infrastructure — `neo4j_store` (33%) and the Ollama client — and those
are covered by `pytest -m neo4j` and `make smoke` against a running server.

```
src/biograph/
  config.py          settings
  models.py          domain objects (Node, Edge, Document, EvidenceItem, Answer)
  pipeline.py        wiring + ingestion
  cli.py             biograph <command>
  data/              Hetionet download and subsetting; PubMed client
  graph/             schema, GraphStore interface, Neo4j and memory stores
  extract/           entity resolution, LLM wrapper
  retrieve/          embeddings, question planner, hybrid retrieval
  answer/            answer composition and the citation audit
  eval/              gold set generation and metrics
  api/               FastAPI service and web UI
```

---

## Limitations

Stated plainly, because a system that hides these is not useful:

- **"Approved" is an approximation.** Hetionet's TSV export does not record
  regulatory approval, so a question about approved drugs is answered as "has a
  recorded *treats* or *palliates* indication", and the answer says so.
- **Six question templates.** Anything else falls back to a one-hop
  neighbourhood. Coverage is a measured number, not a claim.
- **The alias table is a seed.** Around twenty entries, enough to show the
  mechanism. Real synonym coverage needs HGNC/MeSH/UMLS.
- **Hetionet v1.0 is from 2017.** Nothing discovered since is in it.
- **Near-duplicate pathway names** are the main source of linking errors.
- **Not a clinical tool.** This is a research and engineering demonstration. No
  output should be used for diagnosis or treatment.

---

## Data, licensing and citation

The code is MIT licensed.

**Hetionet** is downloaded at setup time rather than redistributed here. Its
original content is released as CC0, but it integrates many upstream resources
that carry their own licences, so check those before reusing the data.

> Himmelstein DS, Lizee A, Hessler C, et al. *Systematic integration of
> biomedical knowledge prioritizes drugs for repurposing.* eLife 2017;6:e26726.
> <https://doi.org/10.7554/eLife.26726> — <https://github.com/hetio/hetionet>

**PubMed** abstracts are fetched from NCBI E-utilities on your machine and are
not included in this repository.
