"""Build gold questions straight from the graph.

The expected answers are computed here from the raw edge lists, with set logic
that is deliberately *independent* of the store's traversal code.  If a store
query is wrong, the evaluation sees it rather than agreeing with it.

What this measures: question understanding, entity linking, intent routing and
retrieval.  What it does not measure: whether Hetionet itself is right.  The
graph is treated as ground truth, which is stated in the README too.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from biograph.models import Edge, Node


@dataclass
class GoldQuestion:
    """One evaluation item."""

    question: str
    expected_intent: str
    expected_anchor_id: str | None
    gold_ids: set[str] = field(default_factory=set)
    answerable: bool = True
    category: str = "direct"  # "direct", "paraphrase" or "unanswerable"


class EdgeSets:
    """Adjacency built once, used to compute every expected answer."""

    def __init__(self, edges: list[Edge]) -> None:
        self.out: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.inc: dict[tuple[str, str], set[str]] = defaultdict(set)
        for edge in edges:
            self.out[(edge.source, edge.rel_type)].add(edge.target)
            self.inc[(edge.target, edge.rel_type)].add(edge.source)

    def genes_in_pathway(self, pathway_id: str) -> set[str]:
        return self.inc[(pathway_id, "PARTICIPATES_IN")]

    def compounds_binding(self, gene_ids: set[str]) -> set[str]:
        found: set[str] = set()
        for gene_id in gene_ids:
            found |= self.inc[(gene_id, "BINDS")]
        return found

    def compounds_for_disease(self, disease_id: str) -> set[str]:
        return self.inc[(disease_id, "TREATS")] | self.inc[(disease_id, "PALLIATES")]

    def genes_for_disease(self, disease_id: str) -> set[str]:
        return self.out[(disease_id, "ASSOCIATES")]

    def pathways_for_compound(self, compound_id: str) -> set[str]:
        found: set[str] = set()
        for gene_id in self.out[(compound_id, "BINDS")]:
            found |= self.out[(gene_id, "PARTICIPATES_IN")]
        return found


#: Surface forms used to check that wording does not change the routing.
PARAPHRASES: dict[str, tuple[str, ...]] = {
    "compounds_for_pathway": (
        "Which drugs target genes in the {name} pathway?",
        "List compounds binding proteins involved in {name}.",
        "What medications act on targets in the {name} pathway?",
    ),
    "genes_for_pathway": (
        "What genes participate in the {name} pathway?",
        "Which proteins are part of {name}?",
    ),
    "compounds_for_disease": (
        "Which drugs treat {name}?",
        "What medications are used for {name}?",
    ),
    "genes_for_disease": (
        "Which genes are associated with {name}?",
        "What proteins are linked to {name}?",
    ),
    "pathways_for_compound": (
        "Which pathways are affected by {name}?",
        "What processes does the drug {name} act on?",
    ),
}

UNANSWERABLE = (
    "Which drugs target genes in the Flobbernaut Signalling pathway?",
    "What genes are associated with Zyzzlebork syndrome?",
    "Which compounds treat Quantum Toe Disorder?",
    "What is the airspeed velocity of an unladen swallow?",
    "Who won the 2018 football world cup?",
)


def build_goldset(nodes: dict[str, Node], edges: list[Edge], n_questions: int = 60,
                  seed: int = 7, min_answers: int = 3) -> list[GoldQuestion]:
    """Sample entities with enough connections and template questions about them."""
    rng = random.Random(seed)
    sets = EdgeSets(edges)
    by_kind: dict[str, list[Node]] = defaultdict(list)
    for node in nodes.values():
        by_kind[node.kind].append(node)
    for kind in by_kind:
        by_kind[kind].sort(key=lambda n: n.id)

    builders = [
        ("compounds_for_pathway", "Pathway",
         lambda nid: sets.compounds_binding(sets.genes_in_pathway(nid))),
        ("genes_for_pathway", "Pathway", sets.genes_in_pathway),
        ("compounds_for_disease", "Disease", sets.compounds_for_disease),
        ("genes_for_disease", "Disease", sets.genes_for_disease),
        ("pathways_for_compound", "Compound", sets.pathways_for_compound),
    ]

    questions: list[GoldQuestion] = []
    per_intent = max(1, (n_questions - len(UNANSWERABLE)) // len(builders))

    for intent, kind, gold_fn in builders:
        pool = by_kind.get(kind, [])
        rng.shuffle(pool)
        taken = 0
        for node in pool:
            if taken >= per_intent:
                break
            gold = gold_fn(node.id)
            if len(gold) < min_answers:
                continue
            templates = PARAPHRASES[intent]
            for position, template in enumerate(templates):
                questions.append(GoldQuestion(
                    question=template.format(name=node.name),
                    expected_intent=intent,
                    expected_anchor_id=node.id,
                    gold_ids=set(gold),
                    category="direct" if position == 0 else "paraphrase",
                ))
            taken += 1

    for text in UNANSWERABLE:
        questions.append(GoldQuestion(text, "unresolved", None, set(), False, "unanswerable"))

    rng.shuffle(questions)
    return questions[:n_questions] if n_questions < len(questions) else questions
