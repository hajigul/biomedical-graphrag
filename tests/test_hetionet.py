import csv
import gzip

from biograph.data.hetionet import build_subgraph, load_subgraph, read_nodes, write_subgraph

NODE_ROWS = [
    ("Compound::DB1", "Aspirin", "Compound"),
    ("Gene::1", "PTGS1", "Gene"),
    ("Pathway::P1", "Arachidonic acid metabolism", "Pathway"),
    ("Anatomy::UBERON:1", "nose", "Anatomy"),  # a kind we drop
]
EDGE_ROWS = [
    ("Compound::DB1", "CbG", "Gene::1"),
    ("Gene::1", "GpPW", "Pathway::P1"),
    ("Anatomy::UBERON:1", "AeG", "Gene::1"),  # an edge type we drop
]


def _write_raw(tmp_path):
    nodes_path = tmp_path / "nodes.tsv"
    with nodes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["id", "name", "kind"])
        writer.writerows(NODE_ROWS)

    edges_path = tmp_path / "edges.sif.gz"
    with gzip.open(edges_path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source", "metaedge", "target"])
        writer.writerows(EDGE_ROWS)
    return nodes_path, edges_path


def test_unused_node_kinds_are_dropped(tmp_path):
    nodes_path, _ = _write_raw(tmp_path)
    assert "Anatomy::UBERON:1" not in read_nodes(nodes_path, kinds={"Compound", "Gene"})


def test_subgraph_keeps_only_connected_nodes(tmp_path):
    nodes_path, edges_path = _write_raw(tmp_path)
    nodes, edges, stats = build_subgraph(nodes_path, edges_path)
    assert stats.edges == 2  # the anatomy edge is excluded
    assert set(nodes) == {"Compound::DB1", "Gene::1", "Pathway::P1"}
    assert stats.edges_by_type == {"BINDS": 1, "PARTICIPATES_IN": 1}


def test_write_then_load_round_trips(tmp_path):
    nodes_path, edges_path = _write_raw(tmp_path)
    nodes, edges, _ = build_subgraph(nodes_path, edges_path)
    write_subgraph(nodes, edges, tmp_path / "processed")
    loaded_nodes, loaded_edges = load_subgraph(tmp_path / "processed")
    assert loaded_nodes == nodes
    assert loaded_edges == edges


def test_a_missing_dataset_says_how_to_build_it(tmp_path):
    try:
        load_subgraph(tmp_path / "nothing")
    except FileNotFoundError as error:
        assert "build-dataset" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected FileNotFoundError")
