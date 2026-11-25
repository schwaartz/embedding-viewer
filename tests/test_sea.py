"""Fast tests: no model download, a tiny synthetic sea and a stub embedder."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from embedding_viewer import server
from embedding_viewer.build import label_schools, layout_3d
from embedding_viewer.data import document, parse_list, persona_name, sample_personas

HOBBIES = ["cycling", "jazz", "cooking", "chess", "hiking", "painting"]


def fake_record(i: int) -> dict:
    hobby = HOBBIES[i % len(HOBBIES)]
    return {
        "uuid": f"u{i}", "professional_persona": f"Works with {hobby} people.",
        "sports_persona": f"Enjoys {hobby}.", "arts_persona": "", "persona": f"Person{i} Test is a fan of {hobby}.",
        "hobbies_and_interests": f"All about {hobby}.", "hobbies_and_interests_list": json.dumps([hobby]),
        "skills_and_expertise_list": json.dumps(["listening"]), "sex": "Female" if i % 2 else "Male",
        "age": 20 + i % 60, "marital_status": "Married", "household_type": "Couple", "education_level": "Tertiary",
        "occupation": "Clerk", "industry": "Retail", "municipality": "Gent", "region": "Flanders",
    }


def test_persona_name():
    assert persona_name({"persona": "Ilse Sebrechts is a highly disciplined consultant."}) == "Ilse Sebrechts"
    assert persona_name({"persona": "Jan De Smet, a retired baker, ..."}) == "Jan De Smet"
    assert persona_name({"persona": ""}) == "Anonymous"


def test_document_matches_merge_fields_format():
    doc = document({"uuid": "x", "row": 3, "persona": "A", "age": 5, "arts_persona": ""})
    assert doc == "[persona] A\n[age] 5"


def test_parse_list():
    assert parse_list('["a", "b"]') == ["a", "b"]
    assert parse_list("not json") == []
    assert parse_list(None) == []


def test_sample_personas_is_deterministic(tmp_path):
    rows = [fake_record(i) for i in range(50)]
    path = tmp_path / "p.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=7)
    a = sample_personas(path, 10, seed=1)
    b = sample_personas(path, 10, seed=1)
    assert [r["uuid"] for r in a] == [r["uuid"] for r in b]
    assert len({r["uuid"] for r in a}) == 10
    assert all(r["uuid"] == f"u{r['row']}" for r in a)


def test_layout_and_labels():
    rng = np.random.default_rng(0)
    records = [fake_record(i) for i in range(120)]
    vectors = rng.normal(size=(120, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    coords = layout_3d(vectors, "pca")
    assert coords.shape == (120, 3)
    labels = np.array([i % len(HOBBIES) for i in range(120)])
    schools = label_schools(records, labels, len(HOBBIES))
    assert HOBBIES[0] in schools[0]["keywords"]


class StubEmbedder:
    """Maps any text to a deterministic unit vector."""

    def queries(self, texts):
        out = []
        for t in texts:
            v = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=8)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


@pytest.fixture
def client(tmp_path, monkeypatch):
    sea = tmp_path / "seas" / "tiny"
    sea.mkdir(parents=True)
    n = 30
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(n, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(sea / "embeddings.npy", vectors.astype(np.float16))
    records = [fake_record(i) for i in range(n)]
    (sea / "personas.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    fish = [{"id": i, "uuid": r["uuid"], "name": persona_name(r), "p": [float(i), 0.0, 0.0], "school": 0,
             "tagline": r["persona"], "age": r["age"]} for i, r in enumerate(records)]
    (sea / "fish.json").write_text(json.dumps(fish))
    manifest = {"model": {"name": "stub"}, "split": "en_BE", "count": n, "schools": [{"id": 0, "name": "all"}]}
    (sea / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(server.Sea, "embedder", property(lambda self: StubEmbedder()))
    return TestClient(server.create_app(tmp_path / "seas"))


def test_api(client):
    assert client.get("/api/seas").json()[0]["name"] == "tiny"
    assert len(client.get("/api/sea/tiny").json()["fish"]) == 30
    p = client.get("/api/sea/tiny/persona/3").json()
    assert p["lists"]["hobbies_and_interests_list"] == [HOBBIES[3]]
    assert all(h["id"] != 3 for h in p["neighbors"])
    r = client.post("/api/sea/tiny/search", json={"text": "jazz", "k": 5}).json()
    assert len(r["hits"]) == 5 and len(r["position"]) == 3
    scores = [h["score"] for h in r["hits"]]
    assert scores == sorted(scores, reverse=True)
    r = client.post("/api/sea/tiny/blend", json={"a": 1, "b": 2}).json()
    assert {1, 2}.isdisjoint(h["id"] for h in r["hits"])
    r = client.post("/api/sea/tiny/nudge", json={"id": 1, "text": "more jazz"}).json()
    assert all(h["id"] != 1 for h in r["hits"])
    r = client.post("/api/sea/tiny/current", json={"positive": "a", "negative": "b"}).json()
    assert len(r["scores"]) == 30 and max(map(abs, r["scores"])) <= 1
    c = client.get("/api/sea/tiny/curiosities").json()
    assert c["lonely"] and c["twins"]
    assert client.get("/api/sea/tiny/persona/99").status_code == 404
    assert client.get("/api/sea/nope").status_code == 404
    assert client.get("/").status_code == 200
