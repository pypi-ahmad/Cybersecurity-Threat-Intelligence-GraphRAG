from __future__ import annotations

from src.hybrid_dense_sparse_pipeline import HybridDenseSparseRetriever


class _DummyEmbedder:
    def __enter__(self) -> "_DummyEmbedder":
        return self

    def __exit__(self, *args) -> None:
        return None

    @staticmethod
    def embed_query(query: str) -> list[float]:
        if "cve" in query.lower():
            return [1.0, 0.0]
        return [0.0, 1.0]


class _DummyVectorStore:
    @staticmethod
    def query(query_embedding=None, n_results: int = 10, where=None, **kwargs):
        return [
            {
                "id": "attack-pattern--001::chunk::0",
                "text": "Technique T1566 linked to phishing and CVE-2024-12345.",
                "score": 0.95,
                "metadata": {
                    "stix_id": "attack-pattern--001",
                    "entity_type": "Technique",
                    "name": "Phishing",
                },
            },
            {
                "id": "intrusion-set--001::chunk::0",
                "text": "APT actor uses phishing campaigns.",
                "score": 0.81,
                "metadata": {
                    "stix_id": "intrusion-set--001",
                    "entity_type": "Threat Actor",
                    "name": "APT Example",
                },
            },
        ][:n_results]


class _DummyGraph:
    @staticmethod
    def local_subgraph(seed_ids, depth: int = 2):
        return {
            "nodes": [
                {"id": "attack-pattern--001", "name": "Phishing", "entity_type": "Technique"},
                {"id": "intrusion-set--001", "name": "APT Example", "entity_type": "Threat Actor"},
            ],
            "edges": [
                {"source": "intrusion-set--001", "target": "attack-pattern--001", "relationship": "uses"},
            ],
        }

    @staticmethod
    def community_summaries():
        return [
            {
                "community_id": 1,
                "size": 12,
                "summary_text": "Community with APT, phishing, and CVE indicators.",
                "entity_distribution": {"Threat Actor": 3, "Technique": 4},
                "relationship_distribution": {"uses": 6},
            }
        ]


def test_hybrid_local_retrieval_fuses_dense_and_sparse(monkeypatch) -> None:
    monkeypatch.setattr("src.hybrid_dense_sparse_pipeline.OllamaEmbedder", lambda: _DummyEmbedder())

    retriever = HybridDenseSparseRetriever(
        vector_store=_DummyVectorStore(),
        graph=_DummyGraph(),
        fusion_mode="rrf",
    )

    retriever.index_sparse_records(
        [
            {
                "id": "attack-pattern--001::chunk::0",
                "text": "Technique T1566 linked to phishing and CVE-2024-12345.",
                "metadata": {"stix_id": "attack-pattern--001", "entity_type": "Technique", "name": "Phishing"},
            },
            {
                "id": "intrusion-set--001::chunk::0",
                "text": "APT Example uses phishing campaigns and exploitation.",
                "metadata": {"stix_id": "intrusion-set--001", "entity_type": "Threat Actor", "name": "APT Example"},
            },
        ]
    )

    bundle = retriever.search_local("Which CVE is linked to phishing technique?", top_k=5, graph_hops=2)

    assert bundle.strategy == "local"
    assert len(bundle.dense_hits) > 0
    assert len(bundle.sparse_hits) > 0
    assert len(bundle.fused_hits) > 0
    assert len(bundle.graph_context["nodes"]) > 0
    assert any(hit.metadata.get("stix_id") == "attack-pattern--001" for hit in bundle.fused_hits)


def test_hybrid_global_uses_community_summaries() -> None:
    retriever = HybridDenseSparseRetriever(
        vector_store=_DummyVectorStore(),
        graph=_DummyGraph(),
        fusion_mode="rrf",
    )
    bundle = retriever.search_global("Summarize APT campaign context", top_communities=2)

    assert bundle.strategy == "global"
    assert len(bundle.global_context) == 1
    assert bundle.global_context[0]["community_id"] == 1
