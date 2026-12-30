"""Run the gold questions and report where the system actually fails.

Reported per category (direct, paraphrase, unanswerable):

* **anchor accuracy** - did entity linking pick the right node?
* **intent accuracy** - did the planner choose the right traversal?
* **recall@k / precision@k** - of the entities the graph says are correct, how
  many came back, and how much of what came back belongs?
* **abstention** - on an unanswerable question, did the service refuse?
* **citation validity / groundedness** - from the answer audit.
* **latency** - end to end, in milliseconds.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from typing import Any

from biograph.eval.goldset import build_goldset
from biograph.models import RetrievalResult


def retrieved_entity_ids(result: RetrievalResult, gold_ids: set[str]) -> list[str]:
    """Node ids the answer is really offering, in rank order.

    A graph hit is a path, so the "answer entity" is whichever node on the path
    is not the anchor.  Ranking is preserved so recall@k means something.
    """
    anchor_ids = {node.id for node in result.anchors}
    ordered: list[str] = []
    for item in result.evidence:
        if item.kind != "graph":
            continue
        for node_id in item.path:
            if node_id not in anchor_ids and node_id not in ordered:
                ordered.append(node_id)
    # Keep candidates of the same kind as the gold answers when we can tell.
    if gold_ids:
        prefixes = {gid.split("::", 1)[0] for gid in gold_ids}
        filtered = [nid for nid in ordered if nid.split("::", 1)[0] in prefixes]
        if filtered:
            return filtered
    return ordered


def evaluate(services: Any, n_questions: int = 60, seed: int = 7,
             k: int = 25) -> dict[str, Any]:
    """Run every gold question and collect per-item records plus a summary."""
    from biograph.data.hetionet import load_subgraph

    nodes, edges = load_subgraph(services.settings.processed_dir)
    questions = build_goldset(nodes, edges, n_questions=n_questions, seed=seed)

    records: list[dict[str, Any]] = []
    for gold in questions:
        started = time.perf_counter()
        result = services.retriever.retrieve(gold.question)
        answer = services.builder.build(result)
        elapsed_ms = (time.perf_counter() - started) * 1000

        predicted = retrieved_entity_ids(result, gold.gold_ids)[:k]
        hits = set(predicted) & gold.gold_ids
        anchor_id = result.anchors[0].id if result.anchors else None

        records.append({
            "question": gold.question,
            "category": gold.category,
            "answerable": gold.answerable,
            "expected_intent": gold.expected_intent,
            "predicted_intent": result.intent,
            "intent_correct": result.intent == gold.expected_intent,
            "expected_anchor": gold.expected_anchor_id,
            "predicted_anchor": anchor_id,
            "anchor_correct": anchor_id == gold.expected_anchor_id,
            "gold_count": len(gold.gold_ids),
            "retrieved_count": len(predicted),
            "hits": len(hits),
            "recall_at_k": len(hits) / len(gold.gold_ids) if gold.gold_ids else None,
            "precision_at_k": len(hits) / len(predicted) if predicted else None,
            "abstained": answer.abstained,
            "abstention_correct": answer.abstained == (not gold.answerable),
            "citation_validity": answer.audit.citation_validity,
            "grounded_fraction": answer.audit.grounded_fraction,
            "unsupported_entities": len(answer.audit.unsupported_entities),
            "latency_ms": round(elapsed_ms, 1),
        })

    return {
        "config": {
            "store": services.settings.store,
            "embedder": services.retriever.embedder.name,
            "generator": services.builder.llm.name,
            "questions": len(records),
            "k": k,
            "seed": seed,
        },
        "summary": summarize(records),
        "records": records,
    }


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.fmean(clean), 4) if clean else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate overall and per category."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups["overall"].append(record)
        groups[record["category"]].append(record)

    summary: dict[str, Any] = {}
    for name, rows in groups.items():
        answerable = [r for r in rows if r["answerable"]]
        summary[name] = {
            "n": len(rows),
            "anchor_accuracy": _mean([float(r["anchor_correct"]) for r in answerable]),
            "intent_accuracy": _mean([float(r["intent_correct"]) for r in answerable]),
            "recall_at_k": _mean([r["recall_at_k"] for r in answerable]),
            "precision_at_k": _mean([r["precision_at_k"] for r in answerable]),
            "abstention_accuracy": _mean([float(r["abstention_correct"]) for r in rows]),
            "citation_validity": _mean([r["citation_validity"] for r in rows]),
            "grounded_fraction": _mean([r["grounded_fraction"] for r in rows]),
            "unsupported_entities_total": sum(r["unsupported_entities"] for r in rows),
            "gold_size_mean": _mean([float(r["gold_count"]) for r in answerable]),
            "latency_ms_mean": _mean([r["latency_ms"] for r in rows]),
            "latency_ms_p95": round(
                sorted(r["latency_ms"] for r in rows)[max(0, int(len(rows) * 0.95) - 1)], 1
            ) if rows else None,
        }
    return summary


def render_report(report: dict[str, Any]) -> str:
    """Plain-text table, so it reads the same in a terminal and in a log."""
    config = report["config"]
    lines = [
        "",
        f"store={config['store']}  embedder={config['embedder']}  "
        f"generator={config['generator']}  n={config['questions']}  k={config['k']}",
        "",
        f"{'category':<14}{'n':>4}{'anchor':>9}{'intent':>8}{'R@k':>8}"
        f"{'P@k':>8}{'abstain':>9}{'cites':>8}{'ms':>8}",
        "-" * 75,
    ]

    def fmt(value: float | None) -> str:
        return "   -  " if value is None else f"{value:6.2f}"

    for name in ("overall", "direct", "paraphrase", "unanswerable"):
        row = report["summary"].get(name)
        if not row:
            continue
        lines.append(
            f"{name:<14}{row['n']:>4}{fmt(row['anchor_accuracy']):>9}"
            f"{fmt(row['intent_accuracy']):>8}{fmt(row['recall_at_k']):>8}"
            f"{fmt(row['precision_at_k']):>8}{fmt(row['abstention_accuracy']):>9}"
            f"{fmt(row['citation_validity']):>8}"
            f"{(row['latency_ms_mean'] or 0):>8.0f}"
        )

    overall = report["summary"]["overall"]
    lines += [
        "-" * 75,
        f"entities named but not in the evidence: {overall['unsupported_entities_total']}",
        f"mean gold-answer set size: {overall['gold_size_mean']} "
        f"(recall@{config['k']} is capped when this exceeds k)",
        f"p95 latency: {overall['latency_ms_p95']} ms",
    ]
    return "\n".join(lines)
