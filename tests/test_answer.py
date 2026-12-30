from biograph.answer.generate import AnswerBuilder, audit_answer, format_evidence
from biograph.config import Settings
from biograph.extract.llm import ExtractiveLLM
from biograph.retrieve.embed import HashingEmbedder
from biograph.retrieve.hybrid import HybridRetriever


def _pipeline(store, index):
    retriever = HybridRetriever(store, index, HashingEmbedder(64), Settings())
    return retriever, AnswerBuilder(ExtractiveLLM(), index)


def test_extractive_answer_cites_every_entity_it_names(store, index):
    retriever, builder = _pipeline(store, index)
    answer = builder.build(retriever.retrieve("Which drugs treat rheumatoid arthritis?"))
    assert not answer.abstained
    assert "Acetylsalicylic acid [G" in answer.answer
    assert answer.audit.grounded_fraction == 1.0
    assert answer.audit.citation_validity == 1.0
    assert answer.audit.markers_invalid == []
    assert answer.audit.unsupported_entities == []


def test_service_abstains_rather_than_guessing(store, index):
    retriever, builder = _pipeline(store, index)
    answer = builder.build(retriever.retrieve("Which drugs treat Flobbernaut disease?"))
    assert answer.abstained
    assert "could not find" in answer.answer.lower()


def test_audit_catches_an_invented_citation(store, index):
    retriever, _ = _pipeline(store, index)
    result = retriever.retrieve("Which drugs treat rheumatoid arthritis?")
    audit = audit_answer("Aspirin works [G1]. Imatinib also works [G99].", result, index)
    assert audit.markers_invalid == ["G99"]
    assert audit.citation_validity == 0.5


def test_audit_catches_an_entity_that_is_not_in_the_evidence(store, index):
    retriever, _ = _pipeline(store, index)
    result = retriever.retrieve("Which drugs target genes in the TCA Cycle pathway?")
    audit = audit_answer("Ibuprofen is the answer [G1].", result, index)
    assert "Ibuprofen" in audit.unsupported_entities


def test_audit_measures_uncited_sentences(store, index):
    retriever, _ = _pipeline(store, index)
    result = retriever.retrieve("Which drugs treat rheumatoid arthritis?")
    audit = audit_answer("First claim [G1]. Second claim with no citation.", result, index)
    assert audit.sentences_total == 2
    assert audit.grounded_fraction == 0.5


def test_a_bad_citation_is_surfaced_to_the_reader(store, index):
    class Inventing(ExtractiveLLM):
        name = "test-inventing"
        generative = True

        def complete(self, prompt, system="", temperature=0.0):
            return "Everything is fine [G99]."

    retriever = HybridRetriever(store, index, HashingEmbedder(64), Settings())
    builder = AnswerBuilder(Inventing(), index)
    answer = builder.build(retriever.retrieve("Which drugs treat rheumatoid arthritis?"))
    assert "Warning" in answer.answer and "G99" in answer.answer


def test_evidence_block_labels_sources(store, index):
    retriever, _ = _pipeline(store, index)
    result = retriever.retrieve("Which drugs treat rheumatoid arthritis?")
    block = format_evidence(result.evidence)
    assert "[G1] GRAPH:" in block


def test_notes_do_not_count_against_groundedness(store, index):
    retriever, _ = _pipeline(store, index)
    result = retriever.retrieve("Which drugs treat rheumatoid arthritis?")
    audit = audit_answer("A claim [G1]. Note: something about the data.", result, index)
    assert audit.sentences_total == 1
    assert audit.grounded_fraction == 1.0


def test_singular_phrasing_when_there_is_one_result(store, index):
    retriever, builder = _pipeline(store, index)
    answer = builder.build(retriever.retrieve(
        "Which drugs target genes in the TCA Cycle pathway?"))
    assert "records 1 compound that binds a gene in" in answer.answer


def test_answer_names_the_entity_that_was_asked_for(store, index):
    """Regression: a path has two ends, and the answer must name the right one.

    "Which pathways are affected by aspirin?" walks
    Compound -BINDS-> Gene -PARTICIPATES_IN-> Pathway, the same path as
    "which drugs act on this pathway?". Taking the first node of the path
    always named the compound, so the pathway questions listed the drug
    repeatedly instead of the pathways.
    """
    retriever, builder = _pipeline(store, index)
    cases = {
        "Which pathways are affected by Acetylsalicylic acid?":
            ("Arachidonic acid metabolism", "Acetylsalicylic acid"),
        "Which genes are associated with rheumatoid arthritis?":
            ("TNF", "rheumatoid arthritis"),
        "Which drugs treat rheumatoid arthritis?":
            ("Acetylsalicylic acid", "rheumatoid arthritis"),
        "What genes participate in the Arachidonic acid metabolism pathway?":
            ("PTGS1", "Arachidonic acid metabolism"),
    }
    for question, (expected, not_expected) in cases.items():
        answer = builder.build(retriever.retrieve(question))
        # Only the first sentence lists the answers; later sentences legitimately
        # render whole paths, which include the anchor.
        first_sentence = answer.answer.split(". ", 1)[0]
        listed = first_sentence.split(": ", 1)[1]
        assert expected in listed, f"{question!r} should list {expected!r}"
        assert f"{not_expected} [G" not in listed, (
            f"{question!r} listed the anchor {not_expected!r} as the answer")
