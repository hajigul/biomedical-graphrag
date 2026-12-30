"""Neo4j implementation of `GraphStore` - the production path.

Plain Cypher only: no APOC and no GDS, so `docker compose up` is the whole
setup.  Writes go through `UNWIND` batches, reads through the native full-text
and vector indexes.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from neo4j import Driver, GraphDatabase

from biograph.graph.schema import (
    CONSTRAINTS,
    FULLTEXT_DOC_INDEX,
    FULLTEXT_INDEXES,
    FULLTEXT_NODE_INDEX,
    INDEXES,
    METAEDGE_BY_ABBREV,
    VECTOR_DOC_INDEX,
    label_for,
    vector_index_statement,
)
from biograph.graph.store import GraphHit, ScoredDocument, StoreStats
from biograph.models import Document, Edge, Node

log = logging.getLogger(__name__)

BATCH = 5_000
_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


def escape_lucene(text: str) -> str:
    """Escape a user string so it is a safe Lucene term query."""
    return _LUCENE_SPECIAL.sub(r"\\\1", text).strip()


class Neo4jStore:
    """Graph store backed by a Neo4j 5.x server."""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j",
                 embed_dim: int = 384) -> None:
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database
        self._embed_dim = embed_dim

    @classmethod
    def from_settings(cls, settings: Any) -> Neo4jStore:
        return cls(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                   settings.neo4j_database, settings.embed_dim)

    def _run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session(database=self._database) as session:
            return [record.data() for record in session.run(query, **params)]

    def verify(self) -> None:
        """Raise immediately if the server is unreachable or credentials are wrong."""
        self._driver.verify_connectivity()

    # ------------------------------------------------------------------ write
    def setup_schema(self) -> None:
        for statement in (*CONSTRAINTS, *INDEXES, *FULLTEXT_INDEXES):
            self._run(statement)
        self._run(vector_index_statement(self._embed_dim))
        log.info("schema ready (constraints, indexes, full-text, vector)")

    def upsert_nodes(self, nodes: list[Node]) -> int:
        by_kind: dict[str, list[dict[str, str]]] = defaultdict(list)
        for node in nodes:
            by_kind[label_for(node.kind)].append(
                {"id": node.id, "name": node.name, "kind": node.kind})

        total = 0
        for label, rows in by_kind.items():
            # The label is one of our own schema constants, never user input.
            query = (
                "UNWIND $rows AS row "
                f"MERGE (n:Entity {{id: row.id}}) "
                f"SET n:{label}, n.name = row.name, n.kind = row.kind"
            )
            for start in range(0, len(rows), BATCH):
                self._run(query, rows=rows[start:start + BATCH])
            total += len(rows)
        return total

    def upsert_edges(self, edges: list[Edge]) -> int:
        by_meta: dict[str, list[dict[str, str]]] = defaultdict(list)
        for edge in edges:
            by_meta[edge.metaedge].append(
                {"source": edge.source, "target": edge.target, "source_db": edge.source_db})

        total = 0
        for abbrev, rows in by_meta.items():
            meta = METAEDGE_BY_ABBREV[abbrev]
            source_label = label_for(meta.source_kind)
            target_label = label_for(meta.target_kind)
            query = (
                "UNWIND $rows AS row "
                f"MATCH (s:{source_label} {{id: row.source}}) "
                f"MATCH (t:{target_label} {{id: row.target}}) "
                f"MERGE (s)-[r:{meta.rel_type}]->(t) "
                f"SET r.metaedge = '{abbrev}', r.source_db = row.source_db"
            )
            for start in range(0, len(rows), BATCH):
                self._run(query, rows=rows[start:start + BATCH])
            total += len(rows)
        return total

    def upsert_documents(self, documents: list[Document],
                         embeddings: dict[str, list[float]] | None = None) -> int:
        embeddings = embeddings or {}
        rows = [{
            "id": doc.id, "pmid": doc.pmid, "title": doc.title, "text": doc.text,
            "journal": doc.journal, "year": doc.year,
            "mentions": doc.mentions,
            "embedding": embeddings.get(doc.id),
        } for doc in documents]

        write_doc = (
            "UNWIND $rows AS row "
            "MERGE (d:Document {id: row.id}) "
            "SET d.pmid = row.pmid, d.title = row.title, d.text = row.text, "
            "    d.journal = row.journal, d.year = row.year "
            "WITH d, row WHERE row.embedding IS NOT NULL "
            "CALL db.create.setNodeVectorProperty(d, 'embedding', row.embedding) "
            "RETURN count(*)"
        )
        link_mentions = (
            "UNWIND $rows AS row "
            "MATCH (d:Document {id: row.id}) "
            "UNWIND row.mentions AS node_id "
            "MATCH (n:Entity {id: node_id}) "
            "MERGE (d)-[:MENTIONS]->(n)"
        )

        for start in range(0, len(rows), BATCH):
            chunk = rows[start:start + BATCH]
            try:
                self._run(write_doc, rows=chunk)
            except Exception:  # pragma: no cover - older servers lack the procedure
                log.warning("vector property procedure unavailable; storing as a plain list")
                self._run(
                    "UNWIND $rows AS row MERGE (d:Document {id: row.id}) "
                    "SET d.pmid = row.pmid, d.title = row.title, d.text = row.text, "
                    "    d.journal = row.journal, d.year = row.year, "
                    "    d.embedding = row.embedding", rows=chunk)
            if any(row["mentions"] for row in chunk):
                self._run(link_mentions, rows=chunk)
        return len(rows)

    def clear(self) -> None:
        """Delete all data, in batches, so a big graph does not blow the heap."""
        while True:
            deleted = self._run(
                "MATCH (n) WITH n LIMIT 50000 DETACH DELETE n RETURN count(*) AS deleted"
            )
            if not deleted or deleted[0]["deleted"] == 0:
                break

    # ------------------------------------------------------------------- read
    def stats(self) -> StoreStats:
        totals = self._run(
            "MATCH (n:Entity) WITH count(n) AS nodes "
            "MATCH ()-[r]->() WHERE type(r) <> 'MENTIONS' WITH nodes, count(r) AS edges "
            "MATCH (d:Document) RETURN nodes, edges, count(d) AS documents"
        )
        by_kind = self._run(
            "MATCH (n:Entity) RETURN n.kind AS kind, count(*) AS count")
        by_type = self._run(
            "MATCH ()-[r]->() WHERE type(r) <> 'MENTIONS' "
            "RETURN type(r) AS rel_type, count(*) AS count")
        head = totals[0] if totals else {"nodes": 0, "edges": 0, "documents": 0}
        return StoreStats(
            nodes=head["nodes"], edges=head["edges"], documents=head["documents"],
            nodes_by_kind={r["kind"]: r["count"] for r in by_kind},
            edges_by_type={r["rel_type"]: r["count"] for r in by_type},
        )

    def get_node(self, node_id: str) -> Node | None:
        rows = self._run(
            "MATCH (n:Entity {id: $id}) RETURN n.id AS id, n.name AS name, n.kind AS kind",
            id=node_id)
        return Node(**rows[0]) if rows else None

    def search_entities(self, text: str, kinds: list[str] | None = None,
                        limit: int = 10) -> list[tuple[Node, float]]:
        query = escape_lucene(text)
        if not query:
            return []
        rows = self._run(
            f"CALL db.index.fulltext.queryNodes('{FULLTEXT_NODE_INDEX}', $q, "
            "{limit: $limit}) YIELD node, score "
            "WHERE $kinds IS NULL OR node.kind IN $kinds "
            "RETURN node.id AS id, node.name AS name, node.kind AS kind, score",
            q=query, limit=limit * 4, kinds=kinds)
        top = max((row["score"] for row in rows), default=1.0) or 1.0
        return [(Node(id=r["id"], name=r["name"], kind=r["kind"]), r["score"] / top)
                for r in rows[:limit]]

    # --- helpers to rebuild typed objects from records --------------------
    @staticmethod
    def _node(record: dict[str, Any]) -> Node:
        return Node(id=record["id"], name=record["name"], kind=record["kind"])

    @staticmethod
    def _edge(source: str, target: str, rel_type: str, metaedge: str) -> Edge:
        return Edge(source=source, target=target, rel_type=rel_type, metaedge=metaedge)

    def neighbors(self, node_id: str, rel_types: list[str] | None = None,
                  limit: int = 50) -> list[GraphHit]:
        rows = self._run(
            "MATCH (n:Entity {id: $id})-[r]-(m:Entity) "
            "WHERE ($types IS NULL OR type(r) IN $types) AND type(r) <> 'MENTIONS' "
            "RETURN n.id AS n_id, n.name AS n_name, n.kind AS n_kind, "
            "       m.id AS m_id, m.name AS m_name, m.kind AS m_kind, "
            "       type(r) AS rel_type, r.metaedge AS metaedge, "
            "       startNode(r).id AS start_id "
            "LIMIT $limit",
            id=node_id, types=rel_types, limit=limit)
        hits = []
        for row in rows:
            start = self._node({"id": row["n_id"], "name": row["n_name"], "kind": row["n_kind"]})
            other = self._node({"id": row["m_id"], "name": row["m_name"], "kind": row["m_kind"]})
            ordered = [start, other] if row["start_id"] == node_id else [other, start]
            edge = self._edge(ordered[0].id, ordered[1].id, row["rel_type"],
                              row["metaedge"] or "")
            hits.append(GraphHit(nodes=ordered, edges=[edge], reason="1-hop neighbour"))
        return hits

    def compounds_for_pathway(self, pathway_id: str, limit: int = 50,
                              require_indication: bool = False) -> list[GraphHit]:
        indication_clause = (
            "WHERE EXISTS { (c)-[:TREATS|PALLIATES]->(:Disease) } " if require_indication else ""
        )
        rows = self._run(
            "MATCH (c:Compound)-[b:BINDS]->(g:Gene)-[p:PARTICIPATES_IN]->"
            "(pw:Pathway {id: $pathway_id}) "
            f"{indication_clause}"
            "WITH c, pw, count(DISTINCT g) AS gene_count, "
            "     collect({gid: g.id, gname: g.name})[0] AS gene "
            "RETURN c.id AS c_id, c.name AS c_name, "
            "       gene.gid AS g_id, gene.gname AS g_name, "
            "       pw.id AS pw_id, pw.name AS pw_name, gene_count "
            "ORDER BY gene_count DESC, c.name ASC LIMIT $limit",
            pathway_id=pathway_id, limit=limit)
        hits = []
        for row in rows:
            compound = Node(id=row["c_id"], name=row["c_name"], kind="Compound")
            gene = Node(id=row["g_id"], name=row["g_name"], kind="Gene")
            pathway = Node(id=row["pw_id"], name=row["pw_name"], kind="Pathway")
            hits.append(GraphHit(
                nodes=[compound, gene, pathway],
                edges=[self._edge(compound.id, gene.id, "BINDS", "CbG"),
                       self._edge(gene.id, pathway.id, "PARTICIPATES_IN", "GpPW")],
                score=float(row["gene_count"]),
                reason=f"binds {row['gene_count']} gene(s) in this pathway",
            ))
        return hits

    def genes_for_pathway(self, pathway_id: str, limit: int = 100) -> list[GraphHit]:
        rows = self._run(
            "MATCH (g:Gene)-[:PARTICIPATES_IN]->(pw:Pathway {id: $pathway_id}) "
            "RETURN g.id AS g_id, g.name AS g_name, pw.id AS pw_id, pw.name AS pw_name "
            "ORDER BY g.name LIMIT $limit", pathway_id=pathway_id, limit=limit)
        return [GraphHit(
            nodes=[Node(id=r["g_id"], name=r["g_name"], kind="Gene"),
                   Node(id=r["pw_id"], name=r["pw_name"], kind="Pathway")],
            edges=[self._edge(r["g_id"], r["pw_id"], "PARTICIPATES_IN", "GpPW")],
        ) for r in rows]

    def pathways_for_compound(self, compound_id: str, limit: int = 50) -> list[GraphHit]:
        rows = self._run(
            "MATCH (c:Compound {id: $compound_id})-[:BINDS]->(g:Gene)"
            "-[:PARTICIPATES_IN]->(pw:Pathway) "
            "WITH c, pw, collect({gid: g.id, gname: g.name})[0] AS gene, count(DISTINCT g) AS n "
            "RETURN c.id AS c_id, c.name AS c_name, gene.gid AS g_id, gene.gname AS g_name, "
            "       pw.id AS pw_id, pw.name AS pw_name, n "
            "ORDER BY n DESC, pw.name LIMIT $limit", compound_id=compound_id, limit=limit)
        return [GraphHit(
            nodes=[Node(id=r["c_id"], name=r["c_name"], kind="Compound"),
                   Node(id=r["g_id"], name=r["g_name"], kind="Gene"),
                   Node(id=r["pw_id"], name=r["pw_name"], kind="Pathway")],
            edges=[self._edge(r["c_id"], r["g_id"], "BINDS", "CbG"),
                   self._edge(r["g_id"], r["pw_id"], "PARTICIPATES_IN", "GpPW")],
            score=float(r["n"]),
        ) for r in rows]

    def pathways_for_gene(self, gene_id: str, limit: int = 50) -> list[GraphHit]:
        rows = self._run(
            "MATCH (g:Gene {id: $gene_id})-[:PARTICIPATES_IN]->(pw:Pathway) "
            "RETURN g.id AS g_id, g.name AS g_name, pw.id AS pw_id, pw.name AS pw_name "
            "ORDER BY pw.name LIMIT $limit", gene_id=gene_id, limit=limit)
        return [GraphHit(
            nodes=[Node(id=r["g_id"], name=r["g_name"], kind="Gene"),
                   Node(id=r["pw_id"], name=r["pw_name"], kind="Pathway")],
            edges=[self._edge(r["g_id"], r["pw_id"], "PARTICIPATES_IN", "GpPW")],
        ) for r in rows]

    def compounds_for_disease(self, disease_id: str, limit: int = 50) -> list[GraphHit]:
        direct = self._run(
            "MATCH (c:Compound)-[r:TREATS|PALLIATES]->(d:Disease {id: $disease_id}) "
            "RETURN c.id AS c_id, c.name AS c_name, d.id AS d_id, d.name AS d_name, "
            "       type(r) AS rel_type, r.metaedge AS metaedge LIMIT $limit",
            disease_id=disease_id, limit=limit)
        hits = [GraphHit(
            nodes=[Node(id=r["c_id"], name=r["c_name"], kind="Compound"),
                   Node(id=r["d_id"], name=r["d_name"], kind="Disease")],
            edges=[self._edge(r["c_id"], r["d_id"], r["rel_type"], r["metaedge"] or "")],
            score=2.0, reason="a direct, recorded indication",
        ) for r in direct]

        remaining = max(limit - len(hits), 0)
        if remaining:
            indirect = self._run(
                "MATCH (c:Compound)-[:BINDS]->(g:Gene)<-[:ASSOCIATES]-"
                "(d:Disease {id: $disease_id}) "
                "RETURN c.id AS c_id, c.name AS c_name, g.id AS g_id, g.name AS g_name, "
                "       d.id AS d_id, d.name AS d_name LIMIT $limit",
                disease_id=disease_id, limit=remaining)
            hits += [GraphHit(
                nodes=[Node(id=r["c_id"], name=r["c_name"], kind="Compound"),
                       Node(id=r["g_id"], name=r["g_name"], kind="Gene"),
                       Node(id=r["d_id"], name=r["d_name"], kind="Disease")],
                edges=[self._edge(r["c_id"], r["g_id"], "BINDS", "CbG"),
                       self._edge(r["d_id"], r["g_id"], "ASSOCIATES", "DaG")],
                score=1.0, reason="binds a gene associated with this disease",
            ) for r in indirect]
        return hits[:limit]

    def genes_for_disease(self, disease_id: str, limit: int = 100) -> list[GraphHit]:
        rows = self._run(
            "MATCH (d:Disease {id: $disease_id})-[:ASSOCIATES]->(g:Gene) "
            "RETURN d.id AS d_id, d.name AS d_name, g.id AS g_id, g.name AS g_name "
            "ORDER BY g.name LIMIT $limit", disease_id=disease_id, limit=limit)
        return [GraphHit(
            nodes=[Node(id=r["d_id"], name=r["d_name"], kind="Disease"),
                   Node(id=r["g_id"], name=r["g_name"], kind="Gene")],
            edges=[self._edge(r["d_id"], r["g_id"], "ASSOCIATES", "DaG")],
        ) for r in rows]

    # --- documents --------------------------------------------------------
    @staticmethod
    def _document(row: dict[str, Any]) -> Document:
        return Document(id=row["id"], pmid=row["pmid"], title=row["title"],
                        text=row["text"], journal=row.get("journal") or "",
                        year=row.get("year") or "")

    def vector_search(self, embedding: list[float], k: int = 8) -> list[ScoredDocument]:
        rows = self._run(
            f"CALL db.index.vector.queryNodes('{VECTOR_DOC_INDEX}', $k, $embedding) "
            "YIELD node, score "
            "RETURN node.id AS id, node.pmid AS pmid, node.title AS title, "
            "       node.text AS text, node.journal AS journal, node.year AS year, score",
            k=k, embedding=embedding)
        return [ScoredDocument(self._document(r), r["score"], "vector") for r in rows]

    def fulltext_documents(self, query: str, k: int = 8) -> list[ScoredDocument]:
        escaped = escape_lucene(query)
        if not escaped:
            return []
        rows = self._run(
            f"CALL db.index.fulltext.queryNodes('{FULLTEXT_DOC_INDEX}', $q, "
            "{limit: $k}) YIELD node, score "
            "RETURN node.id AS id, node.pmid AS pmid, node.title AS title, "
            "       node.text AS text, node.journal AS journal, node.year AS year, score",
            q=escaped, k=k)
        return [ScoredDocument(self._document(r), r["score"], "fulltext") for r in rows]

    def documents_mentioning(self, node_ids: list[str], k: int = 8) -> list[ScoredDocument]:
        rows = self._run(
            "UNWIND $node_ids AS node_id "
            "MATCH (d:Document)-[:MENTIONS]->(n:Entity {id: node_id}) "
            "WITH d, count(*) AS hits "
            "RETURN d.id AS id, d.pmid AS pmid, d.title AS title, d.text AS text, "
            "       d.journal AS journal, d.year AS year, hits "
            "ORDER BY hits DESC LIMIT $k", node_ids=node_ids, k=k)
        return [ScoredDocument(self._document(r), float(r["hits"]), "mention") for r in rows]

    def close(self) -> None:
        self._driver.close()
