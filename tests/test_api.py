from fastapi.testclient import TestClient

from medrag import api
from medrag.components import Components
from medrag.config import Settings


def test_ask_endpoint(
    tmp_path, chunks, embedder, fake_reranker, fake_generator, dense_index, bm25_index
):
    settings = Settings(data_dir=tmp_path)
    comp = Components(settings, embedder, fake_reranker, dense_index, bm25_index)
    api.init_state(comp, fake_generator)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["ready"] is True
        r = client.post("/ask", json={"question": "What is the target blood pressure?"})
        assert r.status_code == 200
        body = r.json()
        assert body["found"] is True
        assert body["citations"][0]["page"] in (12, 15)
        assert client.post("/ask", json={"question": "hi", "pipeline": "naive"}).status_code == 422
        assert (
            client.post("/ask", json={"question": "Target?", "pipeline": "other"}).status_code
            == 422
        )
