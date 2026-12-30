"""FastAPI service: ask questions, inspect entities, check health.

Services are built once at startup, because loading the subgraph and the entity
index takes a couple of seconds and must not happen per request.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from biograph import __version__
from biograph.models import Answer

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"
_state: dict[str, Any] = {}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Which approved drugs target genes in the TCA Cycle pathway?"])


class HealthResponse(BaseModel):
    status: str
    version: str
    store: str
    embedder: str
    generator: str
    nodes: int
    edges: int
    documents: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    from biograph.pipeline import build_services

    log.info("building services")
    _state["services"] = build_services()
    try:
        yield
    finally:
        _state["services"].close()
        _state.clear()


app = FastAPI(
    title="Biomedical GraphRAG",
    version=__version__,
    summary="Cited answers over a biomedical knowledge graph and the literature.",
    lifespan=lifespan,
)


def services() -> Any:
    if "services" not in _state:  # pragma: no cover - only before startup
        raise HTTPException(503, "service is still starting")
    return _state["services"]


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    current = services()
    stats = current.store.stats()
    return HealthResponse(
        status="ok",
        version=__version__,
        store=current.settings.store,
        embedder=current.retriever.embedder.name,
        generator=current.builder.llm.name,
        nodes=stats.nodes,
        edges=stats.edges,
        documents=stats.documents,
    )


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    current = services()
    store_stats = current.store.stats()
    return {
        "nodes": store_stats.nodes,
        "edges": store_stats.edges,
        "documents": store_stats.documents,
        "nodes_by_kind": store_stats.nodes_by_kind,
        "edges_by_type": store_stats.edges_by_type,
    }


@app.post("/api/ask", response_model=Answer)
def ask(request: AskRequest) -> Answer:
    current = services()
    result = current.retriever.retrieve(request.question)
    return current.builder.build(result)


@app.get("/api/entity/search")
def search_entity(
    q: str = Query(..., min_length=2),
    kind: str | None = Query(None, description="Compound, Gene, Pathway, Disease..."),
    limit: int = Query(10, ge=1, le=50),
) -> list[dict[str, Any]]:
    current = services()
    kinds = [kind] if kind else None
    return [
        {"id": node.id, "name": node.name, "kind": node.kind, "score": round(score, 3)}
        for node, score in current.index.resolve(q, kinds=kinds, limit=limit, min_score=0.4)
    ]


@app.get("/api/entity/{node_id:path}/neighbors")
def neighbors(node_id: str, limit: int = Query(25, ge=1, le=200)) -> dict[str, Any]:
    current = services()
    node = current.store.get_node(node_id)
    if node is None:
        raise HTTPException(404, f"no entity with id {node_id!r}")
    hits = current.store.neighbors(node_id, limit=limit)
    return {
        "node": node.model_dump(),
        "neighbors": [
            {"path": hit.render(), "nodes": [n.model_dump() for n in hit.nodes],
             "rel_type": hit.edges[0].rel_type if hit.edges else None}
            for hit in hits
        ],
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
