import pytest
from fastapi.testclient import TestClient

from biograph.config import get_settings


@pytest.fixture
def client(dataset_dir, monkeypatch):
    """A test client backed by the fixture dataset rather than the real one."""
    monkeypatch.setenv("BIOGRAPH_DATA_DIR", str(dataset_dir))
    monkeypatch.setenv("BIOGRAPH_STORE", "memory")
    monkeypatch.setenv("BIOGRAPH_LLM", "extractive")
    monkeypatch.setenv("BIOGRAPH_EMBEDDER", "hashing")
    get_settings.cache_clear()
    with TestClient(__import__("biograph.api.main", fromlist=["app"]).app) as test_client:
        yield test_client
    get_settings.cache_clear()


def test_health_reports_what_is_loaded(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["store"] == "memory"
    assert body["nodes"] == 10


def test_stats_breaks_down_by_kind(client):
    body = client.get("/api/stats").json()
    assert body["nodes_by_kind"]["Compound"] == 3
    assert body["edges_by_type"]["BINDS"] == 4


def test_ask_returns_a_cited_answer(client):
    body = client.post("/api/ask",
                       json={"question": "Which drugs treat rheumatoid arthritis?"}).json()
    assert body["intent"] == "compounds_for_disease"
    assert body["abstained"] is False
    assert body["evidence"][0]["marker"] == "G1"
    assert body["audit"]["citation_validity"] == 1.0


def test_ask_abstains_on_an_unknown_entity(client):
    body = client.post("/api/ask",
                       json={"question": "Which drugs treat Flobbernaut disease?"}).json()
    assert body["abstained"] is True
    assert body["evidence"] == []


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/api/ask", json={}).status_code == 422


def test_entity_search(client):
    results = client.get("/api/entity/search",
                         params={"q": "PTGS1", "kind": "Gene"}).json()
    assert results[0]["id"] == "Gene::5742"


def test_neighbors_of_a_known_entity(client):
    body = client.get("/api/entity/Compound::DB00945/neighbors").json()
    assert body["node"]["name"] == "Acetylsalicylic acid"
    assert len(body["neighbors"]) >= 3


def test_neighbors_of_an_unknown_entity_is_404(client):
    assert client.get("/api/entity/Gene::999999/neighbors").status_code == 404


def test_ui_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Biomedical GraphRAG" in response.text


def test_answer_carries_the_structure_the_ui_draws(client):
    """The web UI builds its node-link diagram straight from this payload."""
    body = client.post("/api/ask",
                       json={"question": "Which pathways are affected by "
                                         "Acetylsalicylic acid?"}).json()
    assert [n["name"] for n in body["anchors"]] == ["Acetylsalicylic acid"]

    graph_items = [e for e in body["evidence"] if e["kind"] == "graph"]
    assert graph_items, "expected at least one graph path"
    for item in graph_items:
        # A drawable path: n nodes joined by n-1 edges, each carrying its kind.
        assert len(item["nodes"]) == len(item["edges"]) + 1
        assert all(n["kind"] for n in item["nodes"])
        assert item["answer_entity"]
        ids = [n["id"] for n in item["nodes"]]
        for edge in item["edges"]:
            assert edge["source"] in ids and edge["target"] in ids


def test_abstained_answer_has_nothing_to_draw(client):
    body = client.post("/api/ask",
                       json={"question": "Which drugs treat Flobbernaut disease?"}).json()
    assert body["abstained"] is True
    assert body["evidence"] == []
    assert body["anchors"] == []
