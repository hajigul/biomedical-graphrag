from biograph.config import Settings
from biograph.graph.store import ScoredDocument
from biograph.models import Document
from biograph.retrieve.embed import HashingEmbedder
from biograph.retrieve.hybrid import HybridRetriever, reciprocal_rank_fusion


def _doc(doc_id: str) -> ScoredDocument:
    return ScoredDocument(Document(id=doc_id, pmid=doc_id, title=doc_id, text=doc_id), 1.0)


def test_rrf_rewards_documents_found_by_several_channels():
    fused = reciprocal_rank_fusion({
        "vector": [_doc("a"), _doc("b")],
        "fulltext": [_doc("b"), _doc("c")],
    }, k=60)
    ranked = [scored.document.id for scored, _, _ in fused]
    assert ranked[0] == "b"  # second in both lists, but present in both
    assert set(ranked) == {"a", "b", "c"}


def test_rrf_reports_which_channels_found_each_document():
    fused = reciprocal_rank_fusion({"vector": [_doc("a")], "mention": [_doc("a")]})
    assert sorted(fused[0][2]) == ["mention", "vector"]


def test_rrf_handles_no_channels():
    assert reciprocal_rank_fusion({}) == []


def _retriever(store, index):
    return HybridRetriever(store, index, HashingEmbedder(64), Settings())


def test_retrieve_returns_graph_and_literature_evidence(store, index):
    result = _retriever(store, index).retrieve(
        "Which drugs target genes in the Arachidonic acid metabolism pathway?")
    assert result.intent == "compounds_for_pathway"
    assert result.graph_hits >= 2
    markers = [item.marker for item in result.evidence]
    assert markers[0] == "G1"
    assert any(marker.startswith("P") for marker in markers)


def test_markers_are_unique(store, index):
    result = _retriever(store, index).retrieve("Which drugs treat rheumatoid arthritis?")
    markers = [item.marker for item in result.evidence]
    assert len(markers) == len(set(markers))


def test_unanswerable_question_yields_no_evidence(store, index):
    result = _retriever(store, index).retrieve("Which drugs treat Flobbernaut disease?")
    assert result.evidence == []
    assert result.intent == "unresolved"
