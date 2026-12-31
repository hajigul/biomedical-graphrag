"""Compose an answer from retrieved evidence, then check it against that evidence.

Two generators share one contract: every claim carries a citation marker that
resolves to a retrieved graph edge `[G1]` or paper `[P1]`.

* **extractive** builds the sentence structure itself from the evidence, so it
  cannot hallucinate; it is the baseline the evaluation compares against.
* **ollama** asks a local model to write the prose, then `audit_answer` verifies
  every marker and flags any entity the model named that is not in the evidence.

The audit is the point of the project: a GraphRAG answer is only worth more than
a vector-RAG answer if you can show which edge each claim came from.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from biograph.extract.llm import LLM
from biograph.extract.resolve import EntityIndex
from biograph.models import Answer, CitationAudit, EvidenceItem, RetrievalResult

log = logging.getLogger(__name__)

MARKER = re.compile(r"\[([GP]\d+)\]")
SENTENCE = re.compile(r"(?<=[.!?])\s+")

SYSTEM_PROMPT = (
    "You are a careful biomedical research assistant. "
    "You answer only from the evidence given to you."
)

ANSWER_PROMPT = """Answer the question using only the evidence below.

Rules:
1. Every factual sentence must end with a citation marker such as [G1] or [P2].
2. Use only markers that appear in the evidence. Never invent one.
3. Never name a drug, gene, pathway or disease that is not in the evidence.
4. If the evidence does not answer the question, say so in one sentence.
5. Be concise: at most {max_sentences} sentences. Do not add a preamble.

Question: {question}

Evidence:
{evidence}

Answer:"""

ABSTAIN_MESSAGE = (
    "I could not find anything in the knowledge graph or the indexed literature "
    "that answers this question. {detail}"
)


def format_evidence(evidence: list[EvidenceItem], limit: int = 25) -> str:
    """Render evidence as a numbered block for the prompt."""
    lines = []
    for item in evidence[:limit]:
        if item.kind == "graph":
            suffix = f"  ({item.reason})" if item.reason else ""
            lines.append(f"[{item.marker}] GRAPH: {item.text}{suffix}")
        else:
            document = item.document
            snippet = (document.text[:400] + "...") if document and len(document.text) > 400 else (
                document.text if document else "")
            lines.append(f"[{item.marker}] PAPER: {item.text}\n        {snippet}")
    return "\n".join(lines)


def audit_answer(text: str, result: RetrievalResult,
                 index: EntityIndex | None = None) -> CitationAudit:
    """Check an answer against the evidence it was supposed to use."""
    valid_markers = set(result.by_marker())
    used = MARKER.findall(text)
    seen: list[str] = []
    for marker in used:
        if marker not in seen:
            seen.append(marker)

    # Sentences that merely explain how the question was interpreted are
    # metadata, not claims, so they are excluded from the grounding ratio.
    sentences = [s for s in SENTENCE.split(text.strip())
                 if s.strip() and not s.strip().startswith(("Note:", "Warning:"))]
    with_citation = sum(1 for sentence in sentences if MARKER.search(sentence))

    unsupported: list[str] = []
    if index is not None:
        allowed = {node_id for item in result.evidence for node_id in item.node_ids}
        allowed.update(node.id for node in result.anchors)
        for mention in index.find_mentions(text):
            if mention.node_id not in allowed and mention.surface not in unsupported:
                unsupported.append(mention.surface)

    return CitationAudit(
        markers_used=seen,
        markers_valid=[m for m in seen if m in valid_markers],
        markers_invalid=[m for m in seen if m not in valid_markers],
        sentences_total=len(sentences),
        sentences_with_citation=with_citation,
        unsupported_entities=unsupported,
    )


#: (singular, plural) wording for each intent, so the answer agrees in number.
RELATION_NOUNS: dict[str, tuple[str, str]] = {
    "compounds_for_pathway": ("compound that binds a gene in",
                              "compounds that bind a gene in"),
    "compounds_for_disease": ("compound recorded against",
                              "compounds recorded against"),
    "genes_for_pathway": ("gene that participates in", "genes that participate in"),
    "genes_for_disease": ("gene associated with", "genes associated with"),
    "pathways_for_compound": ("pathway reached through the targets of",
                              "pathways reached through the targets of"),
    "pathways_for_gene": ("pathway involving", "pathways involving"),
    "neighborhood": ("entity directly connected to", "entities directly connected to"),
}


def _answer_entity(item: EvidenceItem, target_kind: str | None) -> str:
    """The entity in a graph path that the question was asking for.

    Computed during retrieval, where the node kinds are known. The fallback
    only applies to evidence built before that field existed.
    """
    if item.answer_entity:
        return item.answer_entity
    if item.edge is None or not item.path:
        return item.text
    return item.text.split(" -")[0].strip()


class AnswerBuilder:
    """Turns a `RetrievalResult` into a cited `Answer`."""

    def __init__(self, llm: LLM, index: EntityIndex | None = None,
                 max_sentences: int = 6, max_listed: int = 10) -> None:
        self.llm = llm
        self.index = index
        self.max_sentences = max_sentences
        self.max_listed = max_listed

    # ------------------------------------------------------------------
    def build(self, result: RetrievalResult) -> Answer:
        started = time.perf_counter()

        if not result.evidence:
            detail = " ".join(result.notes) if result.notes else ""
            return Answer(
                question=result.question,
                answer=ABSTAIN_MESSAGE.format(detail=detail).strip(),
                intent=result.intent,
                anchors=result.anchors,
                evidence=[],
                abstained=True,
                generator=self.llm.name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        if getattr(self.llm, "generative", False):
            text = self._generated(result)
            if not text:
                log.warning("the model returned nothing; using the extractive answer")
                text = self._extractive(result)
        else:
            text = self._extractive(result)

        audit = audit_answer(text, result, self.index)
        if audit.markers_invalid:
            text += (
                f"\n\nWarning: this answer cited "
                f"{', '.join('[' + m + ']' for m in audit.markers_invalid)}, "
                "which is not in the retrieved evidence. Treat it with caution."
            )

        return Answer(
            question=result.question,
            answer=text,
            intent=result.intent,
            anchors=result.anchors,
            evidence=result.evidence,
            audit=audit,
            generator=self.llm.name,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    # ------------------------------------------------------------------
    def _extractive(self, result: RetrievalResult) -> str:
        """Compose the answer directly from the evidence.

        The count and the list are kept in one sentence so that the claim and
        its citations never become separated.
        """
        graph_items = [item for item in result.evidence if item.kind == "graph"]
        paper_items = [item for item in result.evidence if item.kind == "literature"]
        anchor = result.anchors[0].name if result.anchors else "the query"

        lines: list[str] = []
        if graph_items:
            listed = graph_items[:self.max_listed]
            named = ", ".join(
                f"{_answer_entity(item, result.target_kind)} {item.citation}"
                for item in listed)
            singular, plural = RELATION_NOUNS.get(
                result.intent, ("entity related to", "entities related to"))
            count = len(graph_items)
            noun = singular if count == 1 else plural
            more = f", the first {len(listed)} being" if count > len(listed) else ""
            lines.append(
                f"The knowledge graph records {count} {noun} {anchor}{more}: {named}."
            )
            top = graph_items[0]
            if top.reason:
                lines.append(f"The strongest link is {top.text} {top.citation} "
                             f"({top.reason}).")

        if paper_items:
            # Only the mention channel establishes that an abstract names these
            # entities. Vector and full-text hits are lexical or embedding
            # neighbours, so claiming they "mention" the entities would be an
            # unsupported claim - precisely what this system exists to avoid.
            naming = [item for item in paper_items if "mention" in item.channels]
            if naming:
                count = len(naming)
                noun = "abstract mentions" if count == 1 else "abstracts mention"
                citations = " ".join(item.citation for item in naming[:3])
                lines.append(
                    f"{count} indexed {noun} these entities, "
                    f"the closest being {citations}."
                )
            else:
                citations = " ".join(item.citation for item in paper_items[:3])
                lines.append(
                    f"No indexed abstract names these entities; {citations} are "
                    f"the nearest by text similarity and may not be relevant."
                )

        for note in result.notes:
            lines.append(f"Note: {note}")
        return " ".join(lines)

    def _generated(self, result: RetrievalResult) -> str:
        prompt = ANSWER_PROMPT.format(
            question=result.question,
            evidence=format_evidence(result.evidence),
            max_sentences=self.max_sentences,
        )
        try:
            return self.llm.complete(prompt, system=SYSTEM_PROMPT, temperature=0.0).strip()
        except Exception as error:  # noqa: BLE001 - never fail the request on the model
            log.error("generation failed: %s", error)
            return ""


def build_answer_pipeline(store: Any, index: EntityIndex, embedder: Any,
                          llm: LLM, settings: Any) -> tuple[Any, AnswerBuilder]:
    """Convenience wiring used by the CLI, the API and the evaluation harness."""
    from biograph.retrieve.hybrid import HybridRetriever

    return HybridRetriever(store, index, embedder, settings), AnswerBuilder(llm, index)
