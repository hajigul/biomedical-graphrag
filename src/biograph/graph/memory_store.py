"""In-memory graph store: no server, deterministic, used by tests and CI.

It holds the whole working subgraph (about 16k nodes and 150k edges) in plain
dictionaries, which costs roughly 150 MB of RAM and loads in a couple of seconds.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from rapidfuzz import fuzz, process

from biograph.graph.store import GraphHit, ScoredDocument, StoreStats
from biograph.models import Document, Edge, Node

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class MemoryStore:
    """A dictionary-backed implementation of the `GraphStore` interface."""

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._documents: dict[str, Document] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._out: dict[str, list[Edge]] = defaultdict(list)
        self._in: dict[str, list[Edge]] = defaultdict(list)
        self._edge_count = 0
        self._mentions: dict[str, set[str]] = defaultdict(set)  # node id -> document ids
        self._doc_tokens: dict[str, set[str]] = {}

    # ------------------------------------------------------------------ write
    def setup_schema(self) -> None:  # nothing to do without a server
        return None

    def upsert_nodes(self, nodes: list[Node]) -> int:
        for node in nodes:
            self._nodes[node.id] = node
        return len(nodes)

    def upsert_edges(self, edges: list[Edge]) -> int:
        for edge in edges:
            self._out[edge.source].append(edge)
            self._in[edge.target].append(edge)
            self._edge_count += 1
        return len(edges)

    def upsert_documents(self, documents: list[Document],
                         embeddings: dict[str, list[float]] | None = None) -> int:
        embeddings = embeddings or {}
        for doc in documents:
            self._documents[doc.id] = doc
            self._doc_tokens[doc.id] = set(_tokens(f"{doc.title} {doc.text}"))
            for node_id in doc.mentions:
                self._mentions[node_id].add(doc.id)
            if doc.id in embeddings:
                self._embeddings[doc.id] = embeddings[doc.id]
        return len(documents)

    def clear(self) -> None:
        self.__init__()  # type: ignore[misc]

    # ------------------------------------------------------------------- read
    def stats(self) -> StoreStats:
        by_kind: dict[str, int] = defaultdict(int)
        for node in self._nodes.values():
            by_kind[node.kind] += 1
        by_type: dict[str, int] = defaultdict(int)
        for edges in self._out.values():
            for edge in edges:
                by_type[edge.rel_type] += 1
        return StoreStats(len(self._nodes), self._edge_count, len(self._documents),
                          dict(by_kind), dict(by_type))

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def search_entities(self, text: str, kinds: list[str] | None = None,
                        limit: int = 10) -> list[tuple[Node, float]]:
        """Exact name match first, then fuzzy matching over the remaining names."""
        candidates = [n for n in self._nodes.values() if not kinds or n.kind in kinds]
        if not candidates:
            return []

        needle = text.strip().lower()
        exact = [(n, 1.0) for n in candidates if n.name.lower() == needle]
        if exact:
            return exact[:limit]

        names = [n.name for n in candidates]
        matches = process.extract(text, names, scorer=fuzz.WRatio, limit=limit)
        return [(candidates[index], score / 100.0) for _, score, index in matches]

    def _edges_of(self, node_id: str, rel_type: str, outgoing: bool) -> list[Edge]:
        source = self._out if outgoing else self._in
        return [e for e in source.get(node_id, []) if e.rel_type == rel_type]

    def neighbors(self, node_id: str, rel_types: list[str] | None = None,
                  limit: int = 50) -> list[GraphHit]:
        start = self._nodes.get(node_id)
        if start is None:
            return []
        hits: list[GraphHit] = []
        for edge in self._out.get(node_id, []) + self._in.get(node_id, []):
            if rel_types and edge.rel_type not in rel_types:
                continue
            other_id = edge.target if edge.source == node_id else edge.source
            other = self._nodes.get(other_id)
            if other is None:
                continue
            ordered = [start, other] if edge.source == node_id else [other, start]
            hits.append(GraphHit(nodes=ordered, edges=[edge], reason="1-hop neighbour"))
            if len(hits) >= limit:
                break
        return hits

    # --- templated multi-hop queries -------------------------------------
    def compounds_for_pathway(self, pathway_id: str, limit: int = 50,
                              require_indication: bool = False) -> list[GraphHit]:
        """Compound -BINDS-> Gene -PARTICIPATES_IN-> Pathway, ranked by gene coverage."""
        pathway = self._nodes.get(pathway_id)
        if pathway is None:
            return []

        gene_ids = [e.source for e in self._edges_of(pathway_id, "PARTICIPATES_IN", outgoing=False)]
        by_compound: dict[str, list[tuple[Edge, str]]] = defaultdict(list)
        for gene_id in gene_ids:
            for edge in self._edges_of(gene_id, "BINDS", outgoing=False):
                by_compound[edge.source].append((edge, gene_id))

        hits: list[GraphHit] = []
        for compound_id, bindings in by_compound.items():
            compound = self._nodes.get(compound_id)
            if compound is None:
                continue
            if require_indication and not (
                self._edges_of(compound_id, "TREATS", outgoing=True)
                or self._edges_of(compound_id, "PALLIATES", outgoing=True)
            ):
                continue
            binding_edge, gene_id = bindings[0]
            gene = self._nodes.get(gene_id)
            if gene is None:
                continue
            participates = next(
                (e for e in self._edges_of(gene_id, "PARTICIPATES_IN", outgoing=True)
                 if e.target == pathway_id), None)
            if participates is None:
                continue
            hits.append(GraphHit(
                nodes=[compound, gene, pathway],
                edges=[binding_edge, participates],
                score=float(len(bindings)),
                reason=f"binds {len(bindings)} gene(s) in this pathway",
            ))

        hits.sort(key=lambda h: (-h.score, h.nodes[0].name))
        return hits[:limit]

    def genes_for_pathway(self, pathway_id: str, limit: int = 100) -> list[GraphHit]:
        pathway = self._nodes.get(pathway_id)
        if pathway is None:
            return []
        hits = []
        for edge in self._edges_of(pathway_id, "PARTICIPATES_IN", outgoing=False):
            gene = self._nodes.get(edge.source)
            if gene is not None:
                hits.append(GraphHit(nodes=[gene, pathway], edges=[edge]))
        hits.sort(key=lambda h: h.nodes[0].name)
        return hits[:limit]

    def pathways_for_compound(self, compound_id: str, limit: int = 50) -> list[GraphHit]:
        compound = self._nodes.get(compound_id)
        if compound is None:
            return []
        hits: list[GraphHit] = []
        seen: set[str] = set()
        for binding in self._edges_of(compound_id, "BINDS", outgoing=True):
            gene = self._nodes.get(binding.target)
            if gene is None:
                continue
            for participates in self._edges_of(binding.target, "PARTICIPATES_IN", outgoing=True):
                if participates.target in seen:
                    continue
                pathway = self._nodes.get(participates.target)
                if pathway is None:
                    continue
                seen.add(participates.target)
                hits.append(GraphHit(nodes=[compound, gene, pathway],
                                     edges=[binding, participates]))
                if len(hits) >= limit:
                    return hits
        return hits

    def pathways_for_gene(self, gene_id: str, limit: int = 50) -> list[GraphHit]:
        gene = self._nodes.get(gene_id)
        if gene is None:
            return []
        hits = []
        for edge in self._edges_of(gene_id, "PARTICIPATES_IN", outgoing=True):
            pathway = self._nodes.get(edge.target)
            if pathway is not None:
                hits.append(GraphHit(nodes=[gene, pathway], edges=[edge]))
        hits.sort(key=lambda h: h.nodes[1].name)
        return hits[:limit]

    def compounds_for_disease(self, disease_id: str, limit: int = 50) -> list[GraphHit]:
        """Direct indications first, then compounds binding a disease-associated gene."""
        disease = self._nodes.get(disease_id)
        if disease is None:
            return []
        hits: list[GraphHit] = []
        for rel in ("TREATS", "PALLIATES"):
            for edge in self._edges_of(disease_id, rel, outgoing=False):
                compound = self._nodes.get(edge.source)
                if compound is not None:
                    hits.append(GraphHit(nodes=[compound, disease], edges=[edge],
                                         score=2.0, reason="a direct, recorded indication"))
        for assoc in self._edges_of(disease_id, "ASSOCIATES", outgoing=True):
            gene = self._nodes.get(assoc.target)
            if gene is None:
                continue
            for binding in self._edges_of(assoc.target, "BINDS", outgoing=False):
                compound = self._nodes.get(binding.source)
                if compound is None:
                    continue
                hits.append(GraphHit(nodes=[compound, gene, disease],
                                     edges=[binding, assoc], score=1.0,
                                     reason="binds a gene associated with this disease"))
                if len(hits) >= limit * 3:
                    break
        hits.sort(key=lambda h: -h.score)
        return hits[:limit]

    def genes_for_disease(self, disease_id: str, limit: int = 100) -> list[GraphHit]:
        disease = self._nodes.get(disease_id)
        if disease is None:
            return []
        hits = []
        for edge in self._edges_of(disease_id, "ASSOCIATES", outgoing=True):
            gene = self._nodes.get(edge.target)
            if gene is not None:
                hits.append(GraphHit(nodes=[disease, gene], edges=[edge]))
        return hits[:limit]

    # --- document retrieval ----------------------------------------------
    def vector_search(self, embedding: list[float], k: int = 8) -> list[ScoredDocument]:
        if not self._embeddings:
            return []
        norm = math.sqrt(sum(v * v for v in embedding)) or 1.0
        scored: list[tuple[float, str]] = []
        for doc_id, vector in self._embeddings.items():
            if len(vector) != len(embedding):
                continue  # built by a different embedder; skip it
            dot = sum(a * b for a, b in zip(embedding, vector, strict=True))
            other = math.sqrt(sum(v * v for v in vector)) or 1.0
            scored.append((dot / (norm * other), doc_id))
        scored.sort(reverse=True)
        return [ScoredDocument(self._documents[doc_id], score, "vector")
                for score, doc_id in scored[:k]]

    def fulltext_documents(self, query: str, k: int = 8) -> list[ScoredDocument]:
        """Plain token overlap, which stands in for Neo4j's Lucene index."""
        terms = set(_tokens(query))
        if not terms:
            return []
        scored = []
        for doc_id, tokens in self._doc_tokens.items():
            overlap = len(terms & tokens)
            if overlap:
                scored.append((overlap / len(terms), doc_id))
        scored.sort(reverse=True)
        return [ScoredDocument(self._documents[doc_id], score, "fulltext")
                for score, doc_id in scored[:k]]

    def documents_mentioning(self, node_ids: list[str], k: int = 8) -> list[ScoredDocument]:
        counts: dict[str, int] = defaultdict(int)
        for node_id in node_ids:
            for doc_id in self._mentions.get(node_id, ()):
                counts[doc_id] += 1
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:k]
        return [ScoredDocument(self._documents[doc_id], float(count), "mention")
                for doc_id, count in ranked]

    def close(self) -> None:
        return None
