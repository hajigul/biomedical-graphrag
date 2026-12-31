"""Hybrid retrieval: templated graph traversal fused with three document channels.

Documents are ranked by reciprocal rank fusion over

* **vector**   - embedding similarity to the question,
* **full text** - Lucene (Neo4j) or token overlap (memory store),
* **mention**  - documents that name an entity on the retrieved graph paths.

RRF is used rather than score averaging because the three channels produce
scores on incomparable scales.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from biograph.extract.resolve import EntityIndex
from biograph.graph.store import GraphHit, GraphStore, ScoredDocument
from biograph.models import EvidenceItem, RetrievalResult
from biograph.retrieve.embed import Embedder
from biograph.retrieve.planner import Plan, plan_question

log = logging.getLogger(__name__)


def answer_node(hit: GraphHit, anchor_ids: set[str], target_kind: str | None) -> str:
    """The node on a retrieved path that the question was asking for.

    A path such as Compound -BINDS-> Gene -PARTICIPATES_IN-> Pathway answers a
    different question depending on which end the user started from, so the
    answer is whichever node is not the anchor and matches the kind asked for.
    """
    candidates = [node for node in hit.nodes if node.id not in anchor_ids]
    if not candidates:
        return hit.nodes[0].name if hit.nodes else ""
    if target_kind:
        matching = [node for node in candidates if node.kind == target_kind]
        if matching:
            return matching[0].name
    return candidates[-1].name


def reciprocal_rank_fusion(
    channels: dict[str, list[ScoredDocument]], k: int = 60
) -> list[tuple[ScoredDocument, float, list[str]]]:
    """Fuse ranked lists. Returns (document, fused score, channels that found it)."""
    fused: dict[str, float] = defaultdict(float)
    sources: dict[str, list[str]] = defaultdict(list)
    best: dict[str, ScoredDocument] = {}

    for channel, results in channels.items():
        for rank, scored in enumerate(results, start=1):
            doc_id = scored.document.id
            fused[doc_id] += 1.0 / (k + rank)
            sources[doc_id].append(channel)
            best.setdefault(doc_id, scored)

    ordered = sorted(fused.items(), key=lambda kv: -kv[1])
    return [(best[doc_id], score, sources[doc_id]) for doc_id, score in ordered]


class HybridRetriever:
    """Plans a question, runs the matching traversal, and gathers literature."""

    def __init__(self, store: GraphStore, index: EntityIndex, embedder: Embedder,
                 settings: Any) -> None:
        self.store = store
        self.index = index
        self.embedder = embedder
        self.settings = settings

    # ------------------------------------------------------------------
    def _graph_hits(self, plan: Plan) -> list[GraphHit]:
        anchor = plan.anchor
        if anchor is None:
            return []
        limit = self.settings.top_k_graph
        if plan.intent == "compounds_for_pathway":
            return self.store.compounds_for_pathway(
                anchor.id, limit=limit, require_indication=plan.require_indication)
        if plan.intent == "genes_for_pathway":
            return self.store.genes_for_pathway(anchor.id, limit=limit)
        if plan.intent == "pathways_for_compound":
            return self.store.pathways_for_compound(anchor.id, limit=limit)
        if plan.intent == "pathways_for_gene":
            return self.store.pathways_for_gene(anchor.id, limit=limit)
        if plan.intent == "compounds_for_disease":
            return self.store.compounds_for_disease(anchor.id, limit=limit)
        if plan.intent == "genes_for_disease":
            return self.store.genes_for_disease(anchor.id, limit=limit)
        if plan.intent == "neighborhood":
            return self.store.neighbors(anchor.id, limit=limit)
        return []

    def _documents(
        self, question: str, node_ids: list[str]
    ) -> list[tuple[ScoredDocument, float, list[str]]]:
        k = self.settings.top_k_documents
        channels: dict[str, list[ScoredDocument]] = {}

        try:
            embedding = self.embedder.encode([question])[0]
            channels["vector"] = self.store.vector_search(embedding, k=k * 2)
        except Exception as error:  # noqa: BLE001 - retrieval must survive one bad channel
            log.warning("vector channel failed: %s", error)

        try:
            channels["fulltext"] = self.store.fulltext_documents(question, k=k * 2)
        except Exception as error:  # noqa: BLE001
            log.warning("full-text channel failed: %s", error)

        if node_ids:
            try:
                channels["mention"] = self.store.documents_mentioning(node_ids, k=k * 2)
            except Exception as error:  # noqa: BLE001
                log.warning("mention channel failed: %s", error)

        if not channels:
            return []
        return reciprocal_rank_fusion(channels, k=self.settings.rrf_k)[:k]

    # ------------------------------------------------------------------
    def retrieve(self, question: str) -> RetrievalResult:
        plan = plan_question(question, self.index)
        result = RetrievalResult(question=question, intent=plan.intent,
                                 target_kind=plan.target_kind,
                                 anchors=plan.anchors, notes=list(plan.notes))

        hits = self._graph_hits(plan)
        anchor_ids = {node.id for node in plan.anchors}
        evidence: list[EvidenceItem] = []
        for position, hit in enumerate(hits, start=1):
            evidence.append(EvidenceItem(
                marker=f"G{position}",
                kind="graph",
                text=hit.render(),
                reason=hit.reason,
                answer_entity=answer_node(hit, anchor_ids, plan.target_kind),
                score=hit.score,
                node_ids=hit.node_ids,
                nodes=hit.nodes,
                edges=hit.edges,
                edge=hit.edges[0] if hit.edges else None,
                path=hit.node_ids,
            ))

        mentioned = {node_id for hit in hits for node_id in hit.node_ids}
        mentioned.update(node.id for node in plan.anchors)

        for position, (scored, score, sources) in enumerate(
                self._documents(question, sorted(mentioned)), start=1):
            document = scored.document
            evidence.append(EvidenceItem(
                marker=f"P{position}",
                kind="literature",
                text=f"{document.title} ({document.journal} {document.year}, "
                     f"PMID {document.pmid}) [{'+'.join(sources)}]",
                channels=list(sources),
                score=score,
                node_ids=list(document.mentions),
                document=document,
            ))

        result.evidence = evidence
        result.graph_hits = len(hits)
        result.document_hits = len(evidence) - len(hits)
        if not evidence:
            result.notes.append("No evidence found for this question.")
        return result
