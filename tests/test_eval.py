from biograph.eval.goldset import EdgeSets, build_goldset
from biograph.eval.run_eval import summarize


def test_edge_sets_compute_expected_answers_independently(nodes, edges):
    sets = EdgeSets(edges)
    genes = sets.genes_in_pathway("Pathway::PW01")
    assert genes == {"Gene::5742", "Gene::5743"}
    assert sets.compounds_binding(genes) == {"Compound::DB00945", "Compound::DB01050"}
    assert sets.compounds_for_disease("Disease::DOID:1") == {
        "Compound::DB00945", "Compound::DB01050"}
    assert sets.pathways_for_compound("Compound::DB00945") == {"Pathway::PW01"}


def test_goldset_includes_unanswerable_questions(nodes, edges):
    questions = build_goldset(nodes, edges, n_questions=40, min_answers=1)
    categories = {question.category for question in questions}
    assert "unanswerable" in categories
    assert any(not question.answerable for question in questions)


def test_goldset_is_deterministic_for_a_seed(nodes, edges):
    first = build_goldset(nodes, edges, n_questions=20, seed=3, min_answers=1)
    second = build_goldset(nodes, edges, n_questions=20, seed=3, min_answers=1)
    assert [q.question for q in first] == [q.question for q in second]


def test_goldset_skips_thinly_connected_entities(nodes, edges):
    questions = build_goldset(nodes, edges, n_questions=40, min_answers=99)
    assert all(question.category == "unanswerable" for question in questions)


def test_summary_handles_missing_metrics():
    records = [{
        "category": "unanswerable", "answerable": False, "anchor_correct": False,
        "intent_correct": False, "recall_at_k": None, "precision_at_k": None,
        "abstention_correct": True, "citation_validity": 1.0, "grounded_fraction": 1.0,
        "unsupported_entities": 0, "latency_ms": 5.0, "gold_count": 0,
    }]
    summary = summarize(records)
    assert summary["overall"]["recall_at_k"] is None
    assert summary["overall"]["abstention_accuracy"] == 1.0


def test_end_to_end_evaluation_on_the_fixture_graph(dataset_dir, monkeypatch):
    from biograph.config import get_settings
    from biograph.eval.run_eval import evaluate, render_report
    from biograph.pipeline import build_services

    monkeypatch.setenv("BIOGRAPH_DATA_DIR", str(dataset_dir))
    monkeypatch.setenv("BIOGRAPH_STORE", "memory")
    get_settings.cache_clear()
    services = build_services()
    try:
        report = evaluate(services, n_questions=12, seed=1)
        assert report["summary"]["overall"]["n"] > 0
        assert report["summary"]["overall"]["citation_validity"] == 1.0
        assert "category" in render_report(report)
    finally:
        services.close()
        get_settings.cache_clear()
