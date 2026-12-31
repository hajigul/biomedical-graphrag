

def test_similarity_only_abstracts_are_not_described_as_mentions() -> None:
    """An abstract found by embedding similarity does not "mention" anything.

    This was a real defect: the answer claimed every retrieved abstract
    mentioned the entities, including ones the vector channel alone returned.
    """
    from biograph.answer.generate import AnswerBuilder
    from biograph.extract.llm import ExtractiveLLM
    from biograph.models import Document, EvidenceItem, RetrievalResult

    def paper(marker: str, channels: list[str]) -> EvidenceItem:
        return EvidenceItem(
            marker=marker, kind="literature", channels=channels,
            text=f"Title {marker}",
            document=Document(id=f"PMID:{marker}#0", pmid=marker,
                              title=f"Title {marker}", text="body"),
        )

    builder = AnswerBuilder(llm=ExtractiveLLM(), index=None)

    only_similar = RetrievalResult(
        question="q", intent="compounds_for_pathway",
        evidence=[paper("P1", ["vector"]), paper("P2", ["vector", "fulltext"])])
    text = builder.build(only_similar).answer
    assert "mention these entities" not in text
    assert "nearest by text similarity" in text

    with_mentions = RetrievalResult(
        question="q", intent="compounds_for_pathway",
        evidence=[paper("P1", ["vector"]), paper("P2", ["mention", "fulltext"])])
    text = builder.build(with_mentions).answer
    assert "1 indexed abstract mentions these entities" in text
    assert "[P2]" in text and "[P1]" not in text
