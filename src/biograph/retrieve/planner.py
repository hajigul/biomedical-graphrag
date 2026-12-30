"""Turn a natural-language question into a retrieval plan.

The plan is deliberately explicit rather than a free-form text-to-Cypher step.
Templated traversals are checkable, they cannot emit an unbounded query, and
when the question does not fit a template the planner says so instead of
guessing.  The cost is coverage, which the evaluation harness measures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from biograph.extract.resolve import EntityIndex, normalize, unknown_tokens
from biograph.models import Node

#: Words that say which kind of thing the question is asking *for*.
TARGET_CUES: dict[str, tuple[str, ...]] = {
    "Compound": ("drug", "drugs", "compound", "compounds", "medication", "medications",
                 "therapy", "therapies", "treatment", "treatments", "inhibitor", "inhibitors"),
    "Gene": ("gene", "genes", "target", "targets", "protein", "proteins", "enzyme", "enzymes"),
    "Pathway": ("pathway", "pathways", "process", "processes"),
    "Disease": ("disease", "diseases", "disorder", "disorders", "condition", "conditions",
                "indication", "indications"),
}

#: Words that hint at the kind of the entity the question is *about*.
ANCHOR_HINTS: dict[str, tuple[str, ...]] = {
    "Pathway": ("pathway", "process", "cascade", "cycle", "signaling", "signalling"),
    "Disease": ("disease", "disorder", "syndrome", "cancer", "carcinoma"),
    "Compound": ("drug", "compound"),
    "Gene": ("gene", "protein", "enzyme", "receptor"),
}

INDICATION_CUES = ("approved", "licensed", "indicated", "on the market", "marketed")

#: (target kind, anchor kind) -> intent name
INTENTS: dict[tuple[str, str], str] = {
    ("Compound", "Pathway"): "compounds_for_pathway",
    ("Gene", "Pathway"): "genes_for_pathway",
    ("Pathway", "Compound"): "pathways_for_compound",
    ("Compound", "Disease"): "compounds_for_disease",
    ("Gene", "Disease"): "genes_for_disease",
    ("Pathway", "Gene"): "pathways_for_gene",
}

_PHRASE_SPLIT = re.compile(
    r"\b(?:in|for|of|with|against|on|that|which|within|from|related to|involved in)\b",
    re.IGNORECASE,
)
_QUESTION_NOISE = re.compile(
    r"^\s*(what|which|who|list|show|tell me|give me|find|are|is|the|me|all|any)\b[\s,]*",
    re.IGNORECASE,
)


@dataclass
class Plan:
    """What the retriever should do for one question."""

    question: str
    intent: str
    anchors: list[Node] = field(default_factory=list)
    target_kind: str | None = None
    require_indication: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def anchor(self) -> Node | None:
        return self.anchors[0] if self.anchors else None


def detect_target_kind(question: str) -> str | None:
    """Which kind of entity the question asks for, by first cue word in the text."""
    lowered = question.lower()
    best: tuple[int, str] | None = None
    for kind, cues in TARGET_CUES.items():
        for cue in cues:
            match = re.search(rf"\b{re.escape(cue)}\b", lowered)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), kind)
    return best[1] if best else None


def candidate_phrases(question: str) -> list[str]:
    """Phrases that might name the entity the question is about, best first."""
    cleaned = question.strip().rstrip("?").strip()
    phrases: list[str] = []

    # Text after a preposition is usually the entity: "...drugs target genes IN <pathway>".
    pieces = _PHRASE_SPLIT.split(cleaned)
    for piece in reversed(pieces[1:]):
        piece = _QUESTION_NOISE.sub("", piece).strip(" ,.;:")
        if len(piece) >= 3:
            phrases.append(piece)

    stripped = _QUESTION_NOISE.sub("", cleaned).strip()
    if stripped and stripped not in phrases:
        phrases.append(stripped)
    if cleaned not in phrases:
        phrases.append(cleaned)
    return phrases


def anchor_kind_preference(question: str, target_kind: str | None) -> list[str]:
    """Node kinds to try when resolving the anchor, most likely first."""
    lowered = question.lower()
    scored: list[tuple[int, str]] = []
    for kind, hints in ANCHOR_HINTS.items():
        if kind == target_kind:
            continue  # the question asks for this kind, so it is not the anchor
        score = sum(1 for hint in hints if re.search(rf"\b{re.escape(hint)}\b", lowered))
        if score:
            scored.append((-score, kind))
    scored.sort()
    preferred = [kind for _, kind in scored]
    for kind in ("Pathway", "Disease", "Compound", "Gene"):
        if kind not in preferred and kind != target_kind:
            preferred.append(kind)
    return preferred


def plan_question(question: str, index: EntityIndex, min_score: float = 0.62) -> Plan:
    """Build a retrieval plan: what is being asked, and about which entity."""
    target_kind = detect_target_kind(question)
    notes: list[str] = []
    require_indication = any(cue in question.lower() for cue in INDICATION_CUES)
    if require_indication:
        notes.append(
            "Hetionet does not record regulatory approval, so 'approved' is read as "
            "'has a recorded treats or palliates indication'."
        )

    kinds = anchor_kind_preference(question, target_kind)

    # 1. Exact mentions anywhere in the question.
    mentions = [m for m in index.find_mentions(question) if m.node_id in index.nodes]
    anchors = [index.nodes[m.node_id] for m in mentions
               if index.nodes[m.node_id].kind != target_kind]
    anchors.sort(key=lambda node: kinds.index(node.kind) if node.kind in kinds else 99)

    # 2. Otherwise resolve the most promising phrase, trying kinds in order.
    if not anchors:
        best: tuple[float, Node] | None = None
        for phrase in candidate_phrases(question):
            for kind in kinds:
                for node, score in index.resolve(phrase, kinds=[kind], limit=1,
                                                 min_score=min_score):
                    if best is None or score > best[0]:
                        best = (score, node)
            if best and best[0] >= 0.95:
                break
        if best:
            anchors = [best[1]]
            if best[0] < 0.85:
                notes.append(
                    f"Matched '{anchors[0].name}' with low confidence ({best[0]:.2f}); "
                    "the question may name something not in the graph."
                )

    # A confident match can still be spurious if the question contains a word
    # that exists nowhere in the graph's vocabulary.
    if anchors:
        strays = unknown_tokens(question, index.vocabulary)
        matched_exactly = any(
            normalize(anchors[0].name) in normalize(question) for _ in (0,)
        )
        if strays and not matched_exactly:
            return Plan(
                question, "unresolved", [], target_kind, require_indication,
                notes + [
                    "The question contains term(s) that appear nowhere in the graph "
                    f"({', '.join(strays[:3])}), so no reliable match was possible."
                ],
            )

    if not anchors:
        return Plan(question, "unresolved", [], target_kind, require_indication,
                    notes + ["No entity in the graph matched this question."])

    intent = INTENTS.get((target_kind or "", anchors[0].kind), "neighborhood")
    if intent == "neighborhood":
        notes.append(
            f"No template covers '{target_kind or 'unspecified'} about "
            f"{anchors[0].kind}'; falling back to the direct neighbourhood."
        )
    return Plan(question, intent, anchors, target_kind, require_indication, notes)
