"""Domain models shared by every layer of the service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

EvidenceKind = Literal["graph", "literature"]


class Node(BaseModel):
    """A node of the knowledge graph."""

    id: str  # Hetionet-style identifier, e.g. "Compound::DB00945"
    name: str
    kind: str  # "Compound", "Gene", "Pathway", "Disease", "PharmacologicClass"

    @property
    def local_id(self) -> str:
        """The identifier without its type prefix, e.g. "DB00945"."""
        return self.id.split("::", 1)[-1]


class Edge(BaseModel):
    """A directed, typed edge of the knowledge graph."""

    source: str
    target: str
    rel_type: str  # e.g. "BINDS"
    metaedge: str  # Hetionet abbreviation, e.g. "CbG"
    source_db: str = "Hetionet v1.0"


class Document(BaseModel):
    """A literature record (one PubMed abstract, or one chunk of one)."""

    id: str  # e.g. "PMID:12345678#0"
    pmid: str
    title: str
    text: str
    journal: str = ""
    year: str = ""
    mentions: list[str] = Field(default_factory=list)  # node ids found in the text


class EvidenceItem(BaseModel):
    """One piece of retrieved evidence, carrying the citation marker used in answers."""

    marker: str  # "G1" for a graph fact, "P1" for a paper
    kind: EvidenceKind
    text: str  # human-readable rendering, e.g. "aspirin BINDS PTGS1"
    reason: str = ""  # why this was retrieved, e.g. "binds 3 genes in this pathway"
    channels: list[str] = Field(default_factory=list)  # which retrievers found it
    answer_entity: str = ""  # the node on the path the question actually asked for
    score: float = 0.0
    node_ids: list[str] = Field(default_factory=list)
    nodes: list[Node] = Field(default_factory=list)  # the whole path, for drawing
    edges: list[Edge] = Field(default_factory=list)
    edge: Edge | None = None  # the first edge, kept for convenience
    document: Document | None = None
    path: list[str] = Field(default_factory=list)  # node ids along a multi-hop path

    @computed_field  # type: ignore[prop-decorator]
    @property
    def citation(self) -> str:
        return f"[{self.marker}]"


class RetrievalResult(BaseModel):
    """Everything the retriever found for one question."""

    question: str
    intent: str
    target_kind: str | None = None
    anchors: list[Node] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    graph_hits: int = 0
    document_hits: int = 0
    notes: list[str] = Field(default_factory=list)

    def by_marker(self) -> dict[str, EvidenceItem]:
        return {item.marker: item for item in self.evidence}


class CitationAudit(BaseModel):
    """Result of checking an answer against the evidence that was given to the model."""

    markers_used: list[str] = Field(default_factory=list)
    markers_valid: list[str] = Field(default_factory=list)
    markers_invalid: list[str] = Field(default_factory=list)
    sentences_total: int = 0
    sentences_with_citation: int = 0
    unsupported_entities: list[str] = Field(default_factory=list)

    # mypy cannot model a decorator on top of @property; pydantic documents
    # this suppression for computed fields.
    @computed_field  # type: ignore[prop-decorator]  # serialised for the API and UI
    @property
    def citation_validity(self) -> float:
        if not self.markers_used:
            return 1.0
        return len(self.markers_valid) / len(self.markers_used)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def grounded_fraction(self) -> float:
        if self.sentences_total == 0:
            return 1.0
        return self.sentences_with_citation / self.sentences_total


class Answer(BaseModel):
    """The final, user-facing answer."""

    question: str
    answer: str
    intent: str
    anchors: list[Node] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    audit: CitationAudit = Field(default_factory=CitationAudit)
    abstained: bool = False
    elapsed_ms: int = 0
    generator: str = "extractive"
