def test_stats_counts_everything(store):
    stats = store.stats()
    assert stats.nodes == 10
    assert stats.edges == 11
    assert stats.documents == 2
    assert stats.nodes_by_kind["Compound"] == 3


def test_compounds_for_pathway_ranks_by_gene_coverage(store):
    hits = store.compounds_for_pathway("Pathway::PW01")
    names = [hit.nodes[0].name for hit in hits]
    assert names[0] == "Acetylsalicylic acid"  # binds two genes in this pathway
    assert hits[0].score == 2.0
    assert "Acetaminophen" not in names  # its target is in the other pathway


def test_require_indication_filters_compounds(store):
    everything = store.compounds_for_pathway("Pathway::PW02")
    indicated = store.compounds_for_pathway("Pathway::PW02", require_indication=True)
    assert len(indicated) < len(everything)


def test_compounds_for_disease_puts_direct_indications_first(store):
    hits = store.compounds_for_disease("Disease::DOID:1")
    assert hits[0].reason == "a direct, recorded indication"
    assert {hit.nodes[0].name for hit in hits[:2]} == {"Acetylsalicylic acid", "Ibuprofen"}


def test_paths_are_well_formed(store):
    for hit in store.compounds_for_pathway("Pathway::PW01"):
        assert len(hit.nodes) == len(hit.edges) + 1
        for edge, left, right in zip(hit.edges, hit.nodes, hit.nodes[1:], strict=False):
            assert {edge.source, edge.target} == {left.id, right.id}


def test_unknown_node_returns_nothing(store):
    assert store.compounds_for_pathway("Pathway::NOPE") == []
    assert store.get_node("Pathway::NOPE") is None


def test_documents_mentioning(store):
    found = store.documents_mentioning(["Gene::5742"])
    assert [doc.document.pmid for doc in found] == ["1"]


def test_fulltext_matches_on_shared_tokens(store):
    found = store.fulltext_documents("TNF inflammation arthritis")
    assert found and found[0].document.pmid == "2"
