"""Entity resolution: turn a phrase, or a sentence, into graph node identifiers.

Three layers, cheapest first:

1. **Exact match** on a normalised surface form (covers most pathway names).
2. **Alias match** against a curated synonym table, because no amount of string
   similarity gets from "cyclooxygenase 1" to the symbol *PTGS1*.
3. **Fuzzy match** with token blocking, for typos and word-order differences.

A production deployment would swap layer 2 for full synonym sets from HGNC,
MeSH or UMLS, and layer 3 for a probabilistic linker such as Splink; the
interface here is the same either way.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz, utils

from biograph.models import Node

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
#: Tokens too generic to be worth blocking on.
_STOP = {
    "the", "of", "and", "in", "to", "a", "an", "by", "via", "for", "with", "on",
    "disease", "syndrome", "pathway", "metabolism", "signaling", "acid", "cell",
}
MIN_MENTION_CHARS = 4


def normalize(text: str) -> str:
    """Lower-case, strip accents and collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.lower().split())


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def similarity(query: str, candidate: str) -> float:
    """Composite string similarity in [0, 1].

    Blends three rapidfuzz scorers because no single one behaves well across
    both short gene symbols and long pathway names:

    * `token_set_ratio`  - tolerates extra words ("... and nicotinamide ...")
    * `token_sort_ratio` - tolerates word order, punishes missing words
    * `partial_ratio`    - rewards substring hits ("TCA cycle" in a longer name)
    """
    a, b = utils.default_process(query), utils.default_process(candidate)
    return (
        0.45 * fuzz.token_set_ratio(a, b)
        + 0.35 * fuzz.token_sort_ratio(a, b)
        + 0.20 * fuzz.partial_ratio(a, b)
    ) / 100.0


@dataclass
class Mention:
    """A span of text linked to a graph node."""

    node_id: str
    surface: str
    start: int
    end: int
    score: float


class EntityIndex:
    """Dictionary-based linker over the node names plus an alias table."""

    def __init__(self, nodes: list[Node], aliases: dict[str, list[str]] | None = None) -> None:
        self.nodes: dict[str, Node] = {n.id: n for n in nodes}
        self._exact: dict[str, list[str]] = defaultdict(list)
        self._blocks: dict[str, set[str]] = defaultdict(set)
        self.vocabulary: set[str] = set()
        self._max_ngram = 1

        for node in nodes:
            self._add_surface(node.name, node.id)
        for node_id, alias_list in (aliases or {}).items():
            for alias in alias_list:
                self._add_surface(alias, node_id)

    def _add_surface(self, surface: str, node_id: str) -> None:
        key = normalize(surface)
        if not key:
            return
        if node_id not in self._exact[key]:
            self._exact[key].append(node_id)
        word_count = len(key.split())
        self._max_ngram = max(self._max_ngram, min(word_count, 8))
        for token in tokens(surface):
            self.vocabulary.add(token)
            if token not in _STOP:
                self._blocks[token].add(node_id)

    # ------------------------------------------------------------------
    def candidates(self, query: str, kinds: list[str] | None = None) -> list[str]:
        """Node ids that share at least one informative token with the query.

        This is the blocking step: it turns a 16k-way comparison into a few
        dozen, which is what keeps resolution fast as the graph grows.
        """
        found: set[str] = set()
        for token in tokens(query):
            if token not in _STOP:
                found |= self._blocks.get(token, set())
        if not found:  # every token was a stop word; fall back to the full set
            found = set(self.nodes)
        if kinds:
            found = {nid for nid in found if self.nodes[nid].kind in kinds}
        return list(found)

    def resolve(self, query: str, kinds: list[str] | None = None, limit: int = 5,
                min_score: float = 0.55) -> list[tuple[Node, float]]:
        """Best matching nodes for a free-text phrase, highest score first."""
        key = normalize(query)
        exact = [nid for nid in self._exact.get(key, [])
                 if not kinds or self.nodes[nid].kind in kinds]
        if exact:
            return [(self.nodes[nid], 1.0) for nid in exact[:limit]]

        scored = [
            (self.nodes[nid], similarity(query, self.nodes[nid].name))
            for nid in self.candidates(query, kinds)
        ]
        scored = [(node, score) for node, score in scored if score >= min_score]
        scored.sort(key=lambda pair: (-pair[1], pair[0].name))
        return scored[:limit]

    def find_mentions(self, text: str, kinds: list[str] | None = None) -> list[Mention]:
        """Find every graph entity named in a block of text.

        Walks n-gram windows longest-first so that "citric acid cycle" wins over
        "citric acid", and keeps non-overlapping spans only.
        """
        words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]
        taken: list[tuple[int, int]] = []
        mentions: list[Mention] = []

        for size in range(min(self._max_ngram, len(words)), 0, -1):
            for index in range(len(words) - size + 1):
                start, end = words[index][1], words[index + size - 1][2]
                if any(start < t_end and t_start < end for t_start, t_end in taken):
                    continue
                phrase = text[start:end]
                if len(phrase) < MIN_MENTION_CHARS:
                    continue
                node_ids = self._exact.get(normalize(phrase), [])
                if kinds:
                    node_ids = [nid for nid in node_ids if self.nodes[nid].kind in kinds]
                if not node_ids:
                    continue
                taken.append((start, end))
                mentions.append(Mention(node_ids[0], phrase, start, end, 1.0))

        mentions.sort(key=lambda m: m.start)
        return mentions


def unknown_tokens(text: str, vocabulary: set[str], min_length: int = 5) -> list[str]:
    """Content-like words in `text` that appear in no entity name.

    A question about the "Flobbernaut Signalling pathway" shares the generic word
    *signalling* with hundreds of real pathways, so string similarity alone will
    always find something.  An out-of-vocabulary word of reasonable length is a
    much stronger signal that the question names something the graph has never
    heard of, and that abstaining is the right answer.
    """
    return [
        token for token in tokens(text)
        if len(token) >= min_length and not token.isdigit() and token not in vocabulary
    ]


def load_aliases(path: Path | None) -> dict[str, list[str]]:
    """Read `node_id<TAB>alias` rows; missing file means no aliases."""
    if path is None or not path.exists():
        return {}
    aliases: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#") or len(row) < 2:
                continue
            aliases[row[0].strip()].append(row[1].strip())
    return dict(aliases)
