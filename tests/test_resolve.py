from biograph.extract.resolve import EntityIndex, normalize, similarity, unknown_tokens


def test_normalize_strips_accents_and_case():
    assert normalize("  Oestradiol-17\u03b2  ") == "oestradiol-17\u03b2"
    assert normalize("CAFÉ  au   lait") == "cafe au lait"


def test_exact_match_beats_everything(index):
    matches = index.resolve("TCA Cycle", kinds=["Pathway"])
    assert matches[0][0].name == "TCA Cycle"
    assert matches[0][1] == 1.0


def test_alias_resolves_symbol_from_long_name(index):
    # Pure string similarity cannot bridge this gap; the alias table must.
    assert similarity("cyclooxygenase 1", "PTGS1") < 0.5
    matches = index.resolve("cyclooxygenase 1", kinds=["Gene"])
    assert matches[0][0].id == "Gene::5742"


def test_fuzzy_match_tolerates_extra_words(index):
    matches = index.resolve("arachidonic acid metabolism pathway", kinds=["Pathway"])
    assert matches[0][0].id == "Pathway::PW01"


def test_kind_filter_is_respected(index):
    assert index.resolve("PTGS1", kinds=["Compound"], min_score=0.9) == []


def test_find_mentions_prefers_the_longest_span(index):
    text = "Acetylsalicylic acid inhibits PTGS1 in Arachidonic acid metabolism."
    found = {m.surface for m in index.find_mentions(text)}
    assert "Arachidonic acid metabolism" in found
    assert "Acetylsalicylic acid" in found
    assert "PTGS1" in found


def test_unknown_tokens_flags_out_of_vocabulary_words(index):
    # "metabolism" is in the fixture's vocabulary; "flobbernaut" is not.
    assert unknown_tokens("Flobbernaut metabolism", index.vocabulary) == ["flobbernaut"]
    assert unknown_tokens("PTGS1 metabolism", index.vocabulary) == []


def test_blocking_shrinks_the_candidate_set(nodes):
    index = EntityIndex(list(nodes.values()))
    assert len(index.candidates("PTGS1")) < len(nodes)
