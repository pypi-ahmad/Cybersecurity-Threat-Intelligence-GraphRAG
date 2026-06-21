from __future__ import annotations

from src.pinecone_retriever import PineconeRetriever


class _FakeIndex:
    def __init__(self) -> None:
        self.last_query_kwargs = {}

    def query(self, **kwargs):
        self.last_query_kwargs = kwargs
        return {
            "matches": [
                {
                    "id": "chunk-1",
                    "score": 0.9,
                    "metadata": {"text": "sample", "entity_type": "CVE"},
                }
            ]
        }



def test_query_accepts_where_alias_and_forwards_filter() -> None:
    retriever = PineconeRetriever.__new__(PineconeRetriever)
    retriever.namespace = "threat-intel"
    retriever._index = _FakeIndex()

    hits = retriever.query(query_embedding=[0.1, 0.2], n_results=3, where={"entity_type": "CVE"})

    assert len(hits) == 1
    assert hits[0]["id"] == "chunk-1"
    assert hits[0]["text"] == "sample"

    assert retriever._index.last_query_kwargs["filter"] == {"entity_type": "CVE"}
    assert retriever._index.last_query_kwargs["namespace"] == "threat-intel"
