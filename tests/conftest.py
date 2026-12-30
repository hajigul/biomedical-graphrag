"""Shared fixtures.

The graph used here is a hand-built miniature with the same shape as Hetionet,
not a sample of the real data: it keeps the tests fast, offline and readable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:  # allow `pytest` without installing the package
    sys.path.insert(0, str(SRC))

from biograph.data.hetionet import write_subgraph  # noqa: E402
from biograph.extract.resolve import EntityIndex  # noqa: E402
from biograph.graph.memory_store import MemoryStore  # noqa: E402
from biograph.models import Document, Edge, Node  # noqa: E402

NODES = [
    Node(id="Compound::DB00945", name="Acetylsalicylic acid", kind="Compound"),
    Node(id="Compound::DB01050", name="Ibuprofen", kind="Compound"),
    Node(id="Compound::DB00316", name="Acetaminophen", kind="Compound"),
    Node(id="Gene::5742", name="PTGS1", kind="Gene"),
    Node(id="Gene::5743", name="PTGS2", kind="Gene"),
    Node(id="Gene::7124", name="TNF", kind="Gene"),
    Node(id="Pathway::PW01", name="Arachidonic acid metabolism", kind="Pathway"),
    Node(id="Pathway::PW02", name="TCA Cycle", kind="Pathway"),
    Node(id="Disease::DOID:1", name="rheumatoid arthritis", kind="Disease"),
    Node(id="PharmacologicClass::N01", name="Anti-inflammatory Agents",
         kind="PharmacologicClass"),
]

EDGES = [
    Edge(source="Compound::DB00945", target="Gene::5742", rel_type="BINDS", metaedge="CbG"),
    Edge(source="Compound::DB00945", target="Gene::5743", rel_type="BINDS", metaedge="CbG"),
    Edge(source="Compound::DB01050", target="Gene::5742", rel_type="BINDS", metaedge="CbG"),
    Edge(source="Compound::DB00316", target="Gene::7124", rel_type="BINDS", metaedge="CbG"),
    Edge(source="Gene::5742", target="Pathway::PW01", rel_type="PARTICIPATES_IN", metaedge="GpPW"),
    Edge(source="Gene::5743", target="Pathway::PW01", rel_type="PARTICIPATES_IN", metaedge="GpPW"),
    Edge(source="Gene::7124", target="Pathway::PW02", rel_type="PARTICIPATES_IN", metaedge="GpPW"),
    Edge(source="Compound::DB00945", target="Disease::DOID:1",
         rel_type="TREATS", metaedge="CtD"),
    Edge(source="Compound::DB01050", target="Disease::DOID:1",
         rel_type="PALLIATES", metaedge="CpD"),
    Edge(source="Disease::DOID:1", target="Gene::7124",
         rel_type="ASSOCIATES", metaedge="DaG"),
    Edge(source="PharmacologicClass::N01", target="Compound::DB00945",
         rel_type="INCLUDES", metaedge="PCiC"),
]

DOCUMENTS = [
    Document(id="PMID:1#0", pmid="1", title="Aspirin and PTGS1 inhibition",
             text="Acetylsalicylic acid irreversibly inhibits PTGS1 in platelets.",
             journal="J Test", year="2001", mentions=["Compound::DB00945", "Gene::5742"]),
    Document(id="PMID:2#0", pmid="2", title="TNF in arthritis",
             text="TNF drives inflammation in rheumatoid arthritis.",
             journal="J Test", year="2002",
             mentions=["Gene::7124", "Disease::DOID:1"]),
]


@pytest.fixture
def nodes() -> dict[str, Node]:
    return {node.id: node for node in NODES}


@pytest.fixture
def edges() -> list[Edge]:
    return list(EDGES)


@pytest.fixture
def store(nodes, edges) -> MemoryStore:
    store = MemoryStore()
    store.upsert_nodes(list(nodes.values()))
    store.upsert_edges(edges)
    store.upsert_documents(DOCUMENTS, {})
    return store


@pytest.fixture
def index(nodes) -> EntityIndex:
    aliases = {"Gene::5742": ["cyclooxygenase 1", "COX-1"],
               "Compound::DB00945": ["aspirin"]}
    return EntityIndex(list(nodes.values()), aliases)


@pytest.fixture
def dataset_dir(tmp_path, nodes, edges) -> Path:
    """A data directory laid out the way the pipeline expects."""
    processed = tmp_path / "processed"
    write_subgraph(nodes, edges, processed)
    (tmp_path / "raw").mkdir(exist_ok=True)
    return tmp_path
