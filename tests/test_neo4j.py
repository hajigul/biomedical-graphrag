"""Integration tests against a real Neo4j.

Skipped unless one is reachable, so `pytest` stays green on a laptop with
nothing running.  Start one with `docker compose up -d` and run:

    BIOGRAPH_NEO4J_PASSWORD=biograph-local-dev pytest -m neo4j
"""

from __future__ import annotations

import os

import pytest

from biograph.config import Settings

pytestmark = pytest.mark.neo4j


def _store_or_skip(settings: Settings):
    pytest.importorskip("neo4j")
    from biograph.graph.neo4j_store import Neo4jStore

    store = Neo4jStore.from_settings(settings)
    try:
        store.verify()
    except Exception as error:  # noqa: BLE001
        store.close()
        pytest.skip(f"no Neo4j at {settings.neo4j_uri}: {error}")
    return store


@pytest.fixture
def neo4j_store(nodes, edges):
    settings = Settings(
        neo4j_uri=os.getenv("BIOGRAPH_NEO4J_URI", "bolt://localhost:7687"),
        neo4j_password=os.getenv("BIOGRAPH_NEO4J_PASSWORD", "biograph-local-dev"),
        neo4j_database=os.getenv("BIOGRAPH_NEO4J_DATABASE", "neo4j"),
    )
    store = _store_or_skip(settings)
    store.clear()
    store.setup_schema()
    store.upsert_nodes(list(nodes.values()))
    store.upsert_edges(edges)
    yield store
    store.clear()
    store.close()


def test_schema_and_counts(neo4j_store):
    stats = neo4j_store.stats()
    assert stats.nodes == 10
    assert stats.edges == 11


def test_fulltext_entity_search(neo4j_store):
    matches = neo4j_store.search_entities("TCA Cycle", kinds=["Pathway"])
    assert matches and matches[0][0].id == "Pathway::PW02"


def test_traversal_matches_the_memory_store(neo4j_store, store):
    """The two stores must answer the same question the same way."""
    from_neo4j = {hit.nodes[0].name
                  for hit in neo4j_store.compounds_for_pathway("Pathway::PW01")}
    from_memory = {hit.nodes[0].name
                   for hit in store.compounds_for_pathway("Pathway::PW01")}
    assert from_neo4j == from_memory


def test_require_indication_filter(neo4j_store):
    everything = neo4j_store.compounds_for_pathway("Pathway::PW01")
    indicated = neo4j_store.compounds_for_pathway("Pathway::PW01", require_indication=True)
    assert len(indicated) <= len(everything)


def test_disease_queries(neo4j_store):
    hits = neo4j_store.compounds_for_disease("Disease::DOID:1")
    assert hits and hits[0].reason == "a direct, recorded indication"
    assert neo4j_store.genes_for_disease("Disease::DOID:1")


def test_documents_and_vector_search(neo4j_store):
    from biograph.retrieve.embed import HashingEmbedder
    from tests.conftest import DOCUMENTS

    embedder = HashingEmbedder(384)
    vectors = embedder.encode([f"{d.title} {d.text}" for d in DOCUMENTS])
    neo4j_store.upsert_documents(DOCUMENTS,
                                 {d.id: v for d, v in zip(DOCUMENTS, vectors, strict=True)})
    assert neo4j_store.stats().documents == 2
    assert neo4j_store.documents_mentioning(["Gene::5742"])
    assert neo4j_store.fulltext_documents("arthritis")
    assert neo4j_store.vector_search(embedder.encode(["aspirin PTGS1"])[0], k=2)
