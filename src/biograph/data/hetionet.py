"""Download Hetionet v1.0 and reduce it to the subgraph this service needs.

Hetionet is released CC0, but it integrates many upstream resources that carry
their own licences, so this project downloads the data instead of redistributing
it.  See the licensing note in the README.

Source: https://github.com/hetio/hetionet
Paper:  Himmelstein et al., eLife 2017, https://doi.org/10.7554/eLife.26726
"""

from __future__ import annotations

import csv
import gzip
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

from biograph.graph.schema import METAEDGE_BY_ABBREV, NODE_KINDS
from biograph.models import Edge, Node

log = logging.getLogger(__name__)

# Large files in the Hetionet repository are stored with Git LFS; the media host
# serves their real content, while the plain raw host returns a pointer file.
NODES_URL = (
    "https://raw.githubusercontent.com/hetio/hetionet/main/"
    "hetnet/tsv/hetionet-v1.0-nodes.tsv"
)
EDGES_URL = (
    "https://media.githubusercontent.com/media/hetio/hetionet/main/"
    "hetnet/tsv/hetionet-v1.0-edges.sif.gz"
)

NODES_FILE = "hetionet-v1.0-nodes.tsv"
EDGES_FILE = "hetionet-v1.0-edges.sif.gz"


@dataclass
class SubgraphStats:
    nodes: int
    edges: int
    nodes_by_kind: dict[str, int]
    edges_by_type: dict[str, int]

    def render(self) -> str:
        lines = [f"nodes: {self.nodes:,}", f"edges: {self.edges:,}", "", "nodes by kind:"]
        lines += [f"  {k:<20} {v:>8,}" for k, v in sorted(self.nodes_by_kind.items())]
        lines += ["", "edges by type:"]
        lines += [f"  {k:<20} {v:>8,}" for k, v in sorted(self.edges_by_type.items())]
        return "\n".join(lines)


def download(raw_dir: Path, force: bool = False, timeout: float = 300.0) -> tuple[Path, Path]:
    """Fetch the two Hetionet TSV files into `raw_dir`, skipping files already there."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    nodes_path, edges_path = raw_dir / NODES_FILE, raw_dir / EDGES_FILE

    for path, url in ((nodes_path, NODES_URL), (edges_path, EDGES_URL)):
        if path.exists() and path.stat().st_size > 0 and not force:
            log.info("already present: %s", path.name)
            continue
        log.info("downloading %s", url)
        with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as response:
            response.raise_for_status()
            with path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1 << 20):
                    handle.write(chunk)
        log.info("wrote %s (%.1f MB)", path.name, path.stat().st_size / 1e6)

    _assert_not_lfs_pointer(edges_path)
    return nodes_path, edges_path


def _assert_not_lfs_pointer(path: Path) -> None:
    """Fail loudly rather than confusingly if Git LFS served a pointer file."""
    with path.open("rb") as handle:
        head = handle.read(64)
    if head.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the real file. "
            "Delete it and re-run the download; the media.githubusercontent.com "
            "host serves the real content."
        )


def read_nodes(path: Path, kinds: set[str] | None = None) -> dict[str, Node]:
    """Read the node table, optionally keeping only the given Hetionet kinds."""
    nodes: dict[str, Node] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            kind = row["kind"]
            if kinds is not None and kind not in kinds:
                continue
            nodes[row["id"]] = Node(id=row["id"], name=row["name"], kind=NODE_KINDS.get(kind, kind))
    return nodes


def read_edges(path: Path, metaedges: set[str] | None = None) -> list[tuple[str, str, str]]:
    """Read the gzipped SIF edge table as (source, metaedge, target) triples."""
    edges: list[tuple[str, str, str]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or header[:1] != ["source"]:
            raise RuntimeError(f"unexpected header in {path}: {header!r}")
        for source, metaedge, target in reader:
            if metaedges is not None and metaedge not in metaedges:
                continue
            edges.append((source, metaedge, target))
    return edges


def build_subgraph(
    nodes_path: Path,
    edges_path: Path,
    keep_metaedges: set[str] | None = None,
) -> tuple[dict[str, Node], list[Edge], SubgraphStats]:
    """Reduce Hetionet to the drug/gene/pathway/disease subgraph.

    Only nodes that take part in at least one kept edge survive, which removes
    about half the node table.
    """
    keep_metaedges = keep_metaedges or set(METAEDGE_BY_ABBREV)
    all_nodes = read_nodes(nodes_path, kinds=set(NODE_KINDS))
    raw_edges = read_edges(edges_path, metaedges=keep_metaedges)

    edges: list[Edge] = []
    used: set[str] = set()
    for source, abbrev, target in raw_edges:
        if source not in all_nodes or target not in all_nodes:
            continue  # edge touches a node kind we dropped
        meta = METAEDGE_BY_ABBREV[abbrev]
        edges.append(
            Edge(source=source, target=target, rel_type=meta.rel_type, metaedge=abbrev)
        )
        used.update((source, target))

    nodes = {node_id: all_nodes[node_id] for node_id in used}

    nodes_by_kind: dict[str, int] = {}
    for node in nodes.values():
        nodes_by_kind[node.kind] = nodes_by_kind.get(node.kind, 0) + 1
    edges_by_type: dict[str, int] = {}
    for edge in edges:
        edges_by_type[edge.rel_type] = edges_by_type.get(edge.rel_type, 0) + 1

    stats = SubgraphStats(len(nodes), len(edges), nodes_by_kind, edges_by_type)
    return nodes, edges, stats


def write_subgraph(nodes: dict[str, Node], edges: list[Edge], out_dir: Path) -> tuple[Path, Path]:
    """Write the subgraph as two gzipped TSVs that the loaders read."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_out, edges_out = out_dir / "nodes.tsv.gz", out_dir / "edges.tsv.gz"

    with gzip.open(nodes_out, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "name", "kind"])
        for node in sorted(nodes.values(), key=lambda n: n.id):
            writer.writerow([node.id, node.name, node.kind])

    with gzip.open(edges_out, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["source", "rel_type", "target", "metaedge"])
        for edge in edges:
            writer.writerow([edge.source, edge.rel_type, edge.target, edge.metaedge])

    return nodes_out, edges_out


def load_subgraph(processed_dir: Path) -> tuple[dict[str, Node], list[Edge]]:
    """Read back what `write_subgraph` produced."""
    nodes_path, edges_path = processed_dir / "nodes.tsv.gz", processed_dir / "edges.tsv.gz"
    if not nodes_path.exists() or not edges_path.exists():
        raise FileNotFoundError(
            f"no prepared dataset in {processed_dir}. Run: biograph build-dataset"
        )

    nodes: dict[str, Node] = {}
    with gzip.open(nodes_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            nodes[row["id"]] = Node(**row)

    edges: list[Edge] = []
    with gzip.open(edges_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            edges.append(Edge(**row))

    return nodes, edges
