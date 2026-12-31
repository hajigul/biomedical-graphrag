"""Wiring: build every service from settings, and run the ingestion pipeline.

One place decides which store, embedder and language model are in play, so the
CLI, the API and the evaluation harness all behave identically.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from biograph.answer.generate import AnswerBuilder
from biograph.config import PROJECT_ROOT, Settings, get_settings
from biograph.data.hetionet import load_subgraph
from biograph.extract.llm import build_llm
from biograph.extract.resolve import EntityIndex, load_aliases
from biograph.graph.memory_store import MemoryStore
from biograph.graph.store import GraphStore
from biograph.models import Document, Edge, Node
from biograph.retrieve.embed import build_embedder
from biograph.retrieve.hybrid import HybridRetriever

log = logging.getLogger(__name__)

ALIAS_PATH = PROJECT_ROOT / "config" / "aliases.tsv"
DOCUMENTS_FILE = "documents.jsonl"


@dataclass
class Services:
    """Everything a request needs, built once per process."""

    settings: Settings
    store: GraphStore
    index: EntityIndex
    retriever: HybridRetriever
    builder: AnswerBuilder
    nodes: dict[str, Node]

    def close(self) -> None:
        self.store.close()


# --------------------------------------------------------------------------
def read_documents(path: Path) -> tuple[list[Document], dict[str, list[float]]]:
    """Read documents.jsonl, separating the cached embeddings."""
    documents: list[Document] = []
    embeddings: dict[str, list[float]] = {}
    if not path.exists():
        return documents, embeddings
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            embedding = payload.pop("embedding", None)
            document = Document(**payload)
            documents.append(document)
            if embedding:
                embeddings[document.id] = embedding
    return documents, embeddings


def write_documents(path: Path, documents: list[Document],
                    embeddings: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            payload = document.model_dump()
            payload["embedding"] = embeddings.get(document.id)
            handle.write(json.dumps(payload) + "\n")


def build_store(settings: Settings, nodes: dict[str, Node],
                edges: list[Edge]) -> GraphStore:
    """Create the configured store, loading the subgraph for the memory one."""
    if settings.store == "neo4j":
        from biograph.graph.neo4j_store import Neo4jStore

        neo4j_store = Neo4jStore.from_settings(settings)
        neo4j_store.verify()
        log.info("connected to Neo4j at %s", settings.neo4j_uri)
        return neo4j_store

    store = MemoryStore()
    store.upsert_nodes(list(nodes.values()))
    store.upsert_edges(edges)
    documents, embeddings = read_documents(settings.processed_dir / DOCUMENTS_FILE)
    if documents:
        store.upsert_documents(documents, embeddings)
        log.info("loaded %d documents from disk", len(documents))
    return store


def build_services(settings: Settings | None = None) -> Services:
    """Assemble the whole stack."""
    settings = settings or get_settings()
    settings.ensure_dirs()

    nodes, edges = load_subgraph(settings.processed_dir)
    store = build_store(settings, nodes, edges)
    index = EntityIndex(list(nodes.values()), load_aliases(ALIAS_PATH))
    embedder = build_embedder(settings)
    llm = build_llm(settings)
    retriever = HybridRetriever(store, index, embedder, settings)
    builder = AnswerBuilder(llm, index)
    log.info("services ready: store=%s embedder=%s llm=%s",
             settings.store, embedder.name, llm.name)
    return Services(settings, store, index, retriever, builder, nodes)


# --------------------------------------------------------------------------
def ingest_literature(settings: Settings, nodes: dict[str, Node], store: GraphStore,
                      entity_limit: int = 40, per_entity: int = 10,
                      kinds: tuple[str, ...] = ("Pathway", "Disease")) -> int:
    """Fetch PubMed abstracts for the best-connected entities and index them.

    Entities are chosen by degree so the literature layer covers the parts of
    the graph that questions actually reach.
    """
    from biograph.data.pubmed import PubMedClient, build_queries

    index = EntityIndex(list(nodes.values()), load_aliases(ALIAS_PATH))
    embedder = build_embedder(settings)
    client = PubMedClient(email=settings.pubmed_email, api_key=settings.pubmed_api_key)

    chosen = [n for n in nodes.values() if n.kind in kinds][:entity_limit]
    queries = build_queries([node.name for node in chosen])

    seen: dict[str, Document] = {}
    for node, query in zip(chosen, queries, strict=True):
        try:
            pmids = client.search(query, retmax=per_entity)
            for document in client.fetch(pmids):
                seen.setdefault(document.id, document)
        except Exception as error:  # noqa: BLE001 - one bad query must not stop ingestion
            log.warning("PubMed query failed for %s: %s", node.name, error)

    documents = list(seen.values())
    if not documents:
        log.warning("no abstracts fetched; check network access and BIOGRAPH_PUBMED_EMAIL")
        return 0

    # Entity resolution: link every abstract to the graph nodes it names.
    for document in documents:
        mentions = index.find_mentions(f"{document.title}. {document.text}")
        document.mentions = sorted({mention.node_id for mention in mentions})

    vectors = embedder.encode([f"{d.title}\n{d.text}" for d in documents])
    embeddings = {document.id: vector for document, vector in zip(documents, vectors, strict=True)}

    write_documents(settings.processed_dir / DOCUMENTS_FILE, documents, embeddings)
    store.upsert_documents(documents, embeddings)
    linked = sum(len(d.mentions) for d in documents)
    log.info("indexed %d abstracts with %d entity links", len(documents), linked)
    return len(documents)


def push_to_neo4j(settings: Settings, nodes: dict[str, Node], edges: list[Edge]) -> None:
    """Create the schema and load the subgraph and documents into Neo4j."""
    from biograph.graph.neo4j_store import Neo4jStore

    store = Neo4jStore.from_settings(settings)
    store.verify()
    store.setup_schema()
    log.info("loading %d nodes", len(nodes))
    store.upsert_nodes(list(nodes.values()))
    log.info("loading %d edges", len(edges))
    store.upsert_edges(edges)
    documents, embeddings = read_documents(settings.processed_dir / DOCUMENTS_FILE)
    if documents:
        log.info("loading %d documents", len(documents))
        store.upsert_documents(documents, embeddings)
    stats = store.stats()
    log.info("Neo4j now holds %d nodes, %d edges, %d documents",
             stats.nodes, stats.edges, stats.documents)
    store.close()
