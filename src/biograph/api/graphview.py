"""Turn an answer into a node-link payload, and render it as a standalone page.

Shared by the FastAPI web UI and the Streamlit app so both draw the same graph
from the same code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from biograph.models import Answer

TEMPLATE = Path(__file__).resolve().parent / "web" / "graph_component.html"
MAX_PATHS = 40  # keeps the picture readable


def graph_payload(answer: Answer, max_paths: int = MAX_PATHS) -> dict[str, Any]:
    """Collapse the retrieved paths into unique nodes and edges."""
    anchor_ids = {node.id for node in answer.anchors}
    nodes: dict[str, dict[str, Any]] = {}
    links: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    paths = [item for item in answer.evidence if item.kind == "graph" and item.nodes]
    for item in paths[:max_paths]:
        for node in item.nodes:
            nodes.setdefault(node.id, {
                "id": node.id, "name": node.name, "kind": node.kind,
                "anchor": node.id in anchor_ids, "degree": 0,
            })
        for edge in item.edges:
            key = (edge.source, edge.rel_type, edge.target)
            if key in seen or edge.source not in nodes or edge.target not in nodes:
                continue
            seen.add(key)
            links.append({"source": edge.source, "target": edge.target,
                          "type": edge.rel_type})
            nodes[edge.source]["degree"] += 1
            nodes[edge.target]["degree"] += 1

    return {
        "nodes": list(nodes.values()),
        "links": links,
        "truncated": len(paths) > max_paths,
    }


def render_graph_html(payload: dict[str, Any], height: int = 420) -> str:
    """Fill the standalone template, for embedding in an iframe."""
    template = TEMPLATE.read_text(encoding="utf-8")
    return (template
            .replace("__GRAPH_DATA__", json.dumps(payload))
            .replace("__HEIGHT__", str(height)))
