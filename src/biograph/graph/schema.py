"""The slice of Hetionet this service uses, and how it maps onto the graph store.

Hetionet v1.0 has 47,031 nodes and 2,250,197 edges across 24 edge types.  Loading
all of it onto a laptop is wasteful when the questions we answer only concern
drugs, genes, pathways and diseases, so we keep eight edge types and the five
node types they connect.  `scripts/build_dataset.py --full` keeps everything.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Hetionet node kinds we keep, mapped to the label used in the graph store.
NODE_KINDS: dict[str, str] = {
    "Compound": "Compound",
    "Gene": "Gene",
    "Pathway": "Pathway",
    "Disease": "Disease",
    "Pharmacologic Class": "PharmacologicClass",
}


@dataclass(frozen=True)
class MetaEdge:
    """One Hetionet edge type."""

    abbrev: str  # Hetionet abbreviation, e.g. "CbG"
    rel_type: str  # relationship type in the graph store, e.g. "BINDS"
    source_kind: str
    target_kind: str
    description: str

    @property
    def label(self) -> str:
        """Human-readable form used when rendering evidence."""
        return self.rel_type.replace("_", " ").lower()


METAEDGES: tuple[MetaEdge, ...] = (
    MetaEdge("CbG", "BINDS", "Compound", "Gene", "compound binds gene product"),
    MetaEdge("CuG", "UPREGULATES", "Compound", "Gene", "compound upregulates gene"),
    MetaEdge("CdG", "DOWNREGULATES", "Compound", "Gene", "compound downregulates gene"),
    MetaEdge("CtD", "TREATS", "Compound", "Disease", "compound treats disease"),
    MetaEdge("CpD", "PALLIATES", "Compound", "Disease", "compound palliates disease"),
    MetaEdge("DaG", "ASSOCIATES", "Disease", "Gene", "disease associates with gene"),
    MetaEdge("GpPW", "PARTICIPATES_IN", "Gene", "Pathway", "gene participates in pathway"),
    MetaEdge("PCiC", "INCLUDES", "Pharmacologic Class", "Compound", "class includes compound"),
)

METAEDGE_BY_ABBREV: dict[str, MetaEdge] = {m.abbrev: m for m in METAEDGES}
REL_TYPE_BY_ABBREV: dict[str, str] = {m.abbrev: m.rel_type for m in METAEDGES}

#: Relationship type used to link a literature document to a graph node.
MENTIONS = "MENTIONS"

# --------------------------------------------------------------------------
# Cypher DDL.  Kept deliberately plain so it runs on any Neo4j 5.x, with no
# plugins (no APOC, no GDS).
# --------------------------------------------------------------------------

#: Every entity carries the shared label :Entity plus its specific kind label,
#: so lookups by id use one index while traversals stay type-specific.
ENTITY_LABEL = "Entity"
DOCUMENT_LABEL = "Document"

CONSTRAINTS: tuple[str, ...] = (
    f"CREATE CONSTRAINT entity_id IF NOT EXISTS "
    f"FOR (n:{ENTITY_LABEL}) REQUIRE n.id IS UNIQUE",
    f"CREATE CONSTRAINT document_id IF NOT EXISTS "
    f"FOR (d:{DOCUMENT_LABEL}) REQUIRE d.id IS UNIQUE",
)

INDEXES: tuple[str, ...] = (
    f"CREATE INDEX entity_name IF NOT EXISTS FOR (n:{ENTITY_LABEL}) ON (n.name)",
    f"CREATE INDEX entity_kind IF NOT EXISTS FOR (n:{ENTITY_LABEL}) ON (n.kind)",
    f"CREATE INDEX document_pmid IF NOT EXISTS FOR (d:{DOCUMENT_LABEL}) ON (d.pmid)",
)

FULLTEXT_NODE_INDEX = "entityNames"
FULLTEXT_DOC_INDEX = "documentText"
VECTOR_DOC_INDEX = "documentEmbedding"

FULLTEXT_INDEXES: tuple[str, ...] = (
    f"CREATE FULLTEXT INDEX {FULLTEXT_NODE_INDEX} IF NOT EXISTS "
    f"FOR (n:{ENTITY_LABEL}) ON EACH [n.name]",
    f"CREATE FULLTEXT INDEX {FULLTEXT_DOC_INDEX} IF NOT EXISTS "
    f"FOR (d:{DOCUMENT_LABEL}) ON EACH [d.title, d.text]",
)


def vector_index_statement(dim: int) -> str:
    """Neo4j 5.13+ native vector index over document embeddings."""
    return (
        f"CREATE VECTOR INDEX {VECTOR_DOC_INDEX} IF NOT EXISTS "
        f"FOR (d:{DOCUMENT_LABEL}) ON (d.embedding) "
        "OPTIONS {indexConfig: {"
        f"`vector.dimensions`: {dim}, "
        "`vector.similarity_function`: 'cosine'}}"
    )


def label_for(kind: str) -> str:
    """Graph-store label for a Hetionet node kind."""
    return NODE_KINDS.get(kind, kind.replace(" ", ""))
