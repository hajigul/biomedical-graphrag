"""The storage interface every retrieval path is written against.

Two implementations satisfy it:

* `MemoryStore`  - pure Python, no server, used by the tests, by CI and by the
  default `BIOGRAPH_STORE=memory` mode so a fresh clone answers questions at once.
* `Neo4jStore`   - the production path, with native full-text and vector indexes.

Keeping both behind one interface is what makes the evaluation harness able to
compare retrieval strategies without caring where the graph lives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from biograph.models import Document, Edge, Node


@dataclass
class GraphHit:
    """One retrieved fact: a path of nodes joined by edges."""

    nodes: list[Node]
    edges: list[Edge]
    score: float = 1.0
    reason: str = ""

    @property
    def node_ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    def render(self) -> str:
        """Readable one-line rendering, e.g. "aspirin -BINDS-> PTGS1 -PARTICIPATES_IN-> ..."."""
        if not self.nodes:
            return ""
        parts = [self.nodes[0].name]
        for edge, node in zip(self.edges, self.nodes[1:], strict=False):
            parts.append(f"-{edge.rel_type}->")
            parts.append(node.name)
        return " ".join(parts)


@dataclass
class ScoredDocument:
    document: Document
    score: float
    channel: str = ""  # "vector", "fulltext" or "mention"


@dataclass
class StoreStats:
    nodes: int = 0
    edges: int = 0
    documents: int = 0
    nodes_by_kind: dict[str, int] = field(default_factory=dict)
    edges_by_type: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class GraphStore(Protocol):
    """Everything the retrieval and answering layers need from storage."""

    # --- writing ---
    def setup_schema(self) -> None: ...
    def upsert_nodes(self, nodes: list[Node]) -> int: ...
    def upsert_edges(self, edges: list[Edge]) -> int: ...
    def upsert_documents(self, documents: list[Document],
                         embeddings: dict[str, list[float]] | None = None) -> int: ...
    def clear(self) -> None: ...

    # --- reading ---
    def stats(self) -> StoreStats: ...
    def get_node(self, node_id: str) -> Node | None: ...
    def search_entities(self, text: str, kinds: list[str] | None = None,
                        limit: int = 10) -> list[tuple[Node, float]]: ...
    def neighbors(self, node_id: str, rel_types: list[str] | None = None,
                  limit: int = 50) -> list[GraphHit]: ...
    def compounds_for_pathway(self, pathway_id: str, limit: int = 50,
                              require_indication: bool = False) -> list[GraphHit]: ...
    def genes_for_pathway(self, pathway_id: str, limit: int = 100) -> list[GraphHit]: ...
    def pathways_for_compound(self, compound_id: str, limit: int = 50) -> list[GraphHit]: ...
    def pathways_for_gene(self, gene_id: str, limit: int = 50) -> list[GraphHit]: ...
    def compounds_for_disease(self, disease_id: str, limit: int = 50) -> list[GraphHit]: ...
    def genes_for_disease(self, disease_id: str, limit: int = 100) -> list[GraphHit]: ...
    def vector_search(self, embedding: list[float], k: int = 8) -> list[ScoredDocument]: ...
    def fulltext_documents(self, query: str, k: int = 8) -> list[ScoredDocument]: ...
    def documents_mentioning(self, node_ids: list[str], k: int = 8) -> list[ScoredDocument]: ...
    def close(self) -> None: ...
