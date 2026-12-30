from biograph.retrieve.planner import candidate_phrases, detect_target_kind, plan_question


def test_detect_target_kind_uses_the_first_cue():
    assert detect_target_kind("Which drugs target genes in X?") == "Compound"
    assert detect_target_kind("What genes are in pathway X?") == "Gene"
    assert detect_target_kind("no cue here") is None


def test_candidate_phrases_puts_the_object_first():
    phrases = candidate_phrases("Which drugs target genes in the TCA Cycle pathway?")
    assert "the TCA Cycle pathway" in phrases[0] or "TCA Cycle pathway" in phrases[0]


def test_each_intent_routes_correctly(index):
    cases = [
        ("Which drugs target genes in the TCA Cycle pathway?",
         "compounds_for_pathway", "Pathway::PW02"),
        ("What genes participate in the Arachidonic acid metabolism pathway?",
         "genes_for_pathway", "Pathway::PW01"),
        ("Which drugs treat rheumatoid arthritis?",
         "compounds_for_disease", "Disease::DOID:1"),
        ("Which genes are associated with rheumatoid arthritis?",
         "genes_for_disease", "Disease::DOID:1"),
        ("Which pathways are affected by Acetylsalicylic acid?",
         "pathways_for_compound", "Compound::DB00945"),
    ]
    for question, intent, anchor_id in cases:
        plan = plan_question(question, index)
        assert plan.intent == intent, question
        assert plan.anchor is not None and plan.anchor.id == anchor_id, question


def test_approved_is_read_as_having_an_indication(index):
    plan = plan_question("Which approved drugs treat rheumatoid arthritis?", index)
    assert plan.require_indication
    assert any("regulatory approval" in note for note in plan.notes)


def test_nonsense_entity_is_not_forced_onto_a_real_node(index):
    plan = plan_question("Which drugs target genes in the Flobbernaut pathway?", index)
    assert plan.intent == "unresolved"
    assert plan.anchor is None


def test_unknown_question_abstains(index):
    assert plan_question("What is the airspeed of a swallow?", index).intent == "unresolved"
