"""Offline tests for embedding, storage, and search behaviour.

These tests use a deterministic fake embedding client, so they run
entirely offline without any Gemini API key. Live API tests are kept in a
separate section and are skipped unless ``GEMINI_API_KEY`` is set.
"""
from __future__ import annotations

import pytest

from conftest import FakeEmbeddingClient, LIVE_API_KEY, fake_embed
from database.chroma_store import ChromaStore
from services.answer_service import AnswerService
from services.embedding_service import EmbeddingError, EmbeddingService
from services.search_service import SearchService
from utils.text_processing import make_policy_text


# ===========================================================================
# Embedding service
# ===========================================================================
class TestEmbeddingService:
    def _service(self, client=None, expected_dim=None):
        return EmbeddingService(
            api_key="AIza" + "a" * 40,
            model="models/text-embedding-004",
            client=client,
            expected_dim=expected_dim,
        )

    def test_embed_text_returns_vector(self, fake_embedding_client):
        service = self._service(fake_embedding_client)
        vector = service.embed_text("refund policy")
        assert isinstance(vector, list)
        assert len(vector) > 0
        assert all(isinstance(v, float) for v in vector)

    def test_embed_texts_batch(self, fake_embedding_client):
        service = self._service(fake_embedding_client)
        vectors = service.embed_texts(["alpha", "beta", "gamma"])
        assert len(vectors) == 3
        for v in vectors:
            assert isinstance(v, list)

    def test_caching_avoids_regeneration(self, fake_embedding_client):
        """Repeated embedding of the same text should reuse the cache."""
        calls = {"n": 0}

        class CountingClient(FakeEmbeddingClient):
            def embed_content(self, text):
                calls["n"] += 1
                return super().embed_content(text)

        service = self._service(CountingClient())
        service.embed_text("same text")
        service.embed_text("same text")
        service.embed_texts(["same text", "other"])
        # Only two distinct texts were ever embedded.
        assert calls["n"] == 2
        assert service.cache_size == 2

    def test_clear_cache(self, fake_embedding_client):
        service = self._service(fake_embedding_client)
        service.embed_text("hello")
        service.clear_cache()
        assert service.cache_size == 0

    def test_empty_text_raises(self, fake_embedding_client):
        service = self._service(fake_embedding_client)
        with pytest.raises(EmbeddingError):
            service.embed_text("")
        with pytest.raises(EmbeddingError):
            service.embed_text("   ")

    def test_missing_api_key_raises(self):
        service = EmbeddingService(api_key="", client=None)
        with pytest.raises(EmbeddingError):
            service.embed_text("hello")

    def test_invalid_response_count_raises(self):
        """A response with the wrong number of vectors must be rejected."""

        class BadCountClient:
            def embed_content(self, text):
                return [fake_embed("only one")]  # always 1 regardless

        service = self._service(BadCountClient())
        with pytest.raises(EmbeddingError):
            service.embed_texts(["a", "b", "c"])  # expects 3, gets 1

    def test_invalid_vector_values_raise(self):
        """Non-numeric values inside a vector must be rejected."""

        class BadValuesClient:
            def embed_content(self, text):
                return [[{"not": "numbers"}]] if isinstance(text, list) else [
                    {"not": "numbers"}
                ]

        service = self._service(BadValuesClient())
        with pytest.raises(EmbeddingError):
            service.embed_text("hello")

    def test_wrong_dimension_rejected(self):
        class WrongDimClient:
            def embed_content(self, text):
                return [[0.1, 0.2, 0.3]] if isinstance(text, list) else [
                    [0.1, 0.2, 0.3]
                ]

        service = self._service(WrongDimClient(), expected_dim=8)
        with pytest.raises(EmbeddingError):
            service.embed_text("hello")

    def test_api_exception_wrapped(self):
        class ExplodingClient:
            def embed_content(self, text):
                raise RuntimeError("boom - rate limit")

        service = self._service(ExplodingClient())
        with pytest.raises(EmbeddingError):
            service.embed_text("hello")


# ===========================================================================
# ChromaDB store
# ===========================================================================
class TestChromaStore:
    def test_empty_collection(self, chroma_store):
        assert chroma_store.is_empty() is True
        assert chroma_store.count() == 0
        assert chroma_store.query([0.1] * 8) == []

    def test_add_policy(self, chroma_store):
        policy = {
            "policy_id": "REF-001", "title": "Refund", "category": "Refunds",
            "content": "Refund within 30 days.", "last_updated": "2025-01-01",
        }
        ok = chroma_store.add_policy(policy, [0.1] * 16, "Refund within 30 days.")
        assert ok is True
        assert chroma_store.count() == 1

    def test_duplicate_prevention(self, chroma_store):
        """Adding the same policy_id twice must not duplicate the record."""
        policy = {
            "policy_id": "REF-001", "title": "Refund", "category": "Refunds",
            "content": "Refund within 30 days.", "last_updated": "2025-01-01",
        }
        chroma_store.add_policy(policy, [0.1] * 16, "text")
        chroma_store.add_policy(policy, [0.2] * 16, "different text")
        assert chroma_store.count() == 1

    def test_add_policy_rejects_bad_embedding(self, chroma_store):
        policy = {
            "policy_id": "REF-001", "title": "Refund", "category": "Refunds",
            "content": "x", "last_updated": "2025-01-01",
        }
        assert chroma_store.add_policy(policy, [], "text") is False
        assert chroma_store.add_policy(policy, [0.1] * 16, "") is False

    def test_get_policy_by_id(self, indexed_store):
        policy = indexed_store.get_policy("REF-001")
        assert policy is not None
        assert policy["policy_id"] == "REF-001"
        assert policy["title"] == "Refund Policy Overview"

    def test_get_policy_missing(self, indexed_store):
        assert indexed_store.get_policy("NOPE-999") is None

    def test_delete_policy(self, indexed_store):
        assert indexed_store.delete_policy("REF-001") is True
        assert indexed_store.count() == 2
        assert indexed_store.get_policy("REF-001") is None
        assert indexed_store.delete_policy("REF-001") is False

    def test_query_returns_similarity(self, indexed_store):
        query_vec = fake_embed("refund delivery refund")
        results = indexed_store.query(query_vec, n_results=3)
        assert len(results) > 0
        assert "similarity" in results[0]
        assert 0.0 <= results[0]["similarity"] <= 1.0

    def test_rebuild_from_policies(self, chroma_store, sample_policies,
                                   fake_embedding_client):
        assert chroma_store.count() == 0
        count = chroma_store.rebuild_from_policies(
            sample_policies,
            lambda text: fake_embedding_client.embed_content(text),
        )
        assert count == len(sample_policies)
        assert chroma_store.count() == len(sample_policies)

    def test_rebuild_clears_old_data(self, indexed_store, sample_policies,
                                     fake_embedding_client):
        # Add a stale policy, then rebuild - it should be gone.
        stale = {
            "policy_id": "OLD-1", "title": "Old", "category": "Old",
            "content": "old", "last_updated": "2020-01-01",
        }
        indexed_store.add_policy(stale, [0.5] * 16, "old")
        assert indexed_store.count() == 4
        indexed_store.rebuild_from_policies(
            sample_policies,
            lambda text: fake_embedding_client.embed_content(text),
        )
        assert indexed_store.count() == 3
        assert indexed_store.get_policy("OLD-1") is None


# ===========================================================================
# Search service
# ===========================================================================
class TestSearchService:
    def _service(self, store, client):
        embed_service = EmbeddingService(
            api_key="AIza" + "a" * 40, client=client
        )
        return SearchService(embed_service, store)

    def test_semantic_search_returns_ranked_results(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        results = service.semantic_search("refund delivery time", n_results=3)
        assert len(results) > 0
        # Results are sorted by similarity descending.
        sims = [r["similarity"] for r in results]
        assert sims == sorted(sims, reverse=True)
        assert results[0]["match_type"] == "semantic"

    def test_semantic_search_empty_query(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        assert service.semantic_search("") == []

    def test_semantic_search_empty_index(self, chroma_store):
        service = self._service(chroma_store, FakeEmbeddingClient())
        assert service.semantic_search("refund") == []

    def test_exact_keyword_search(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        results = service.exact_keyword_search("refund", n_results=5)
        assert len(results) > 0
        assert all("refund" in (r.get("matched_terms") or [])
                   for r in results)
        assert results[0]["match_type"] == "exact"

    def test_exact_keyword_search_no_match(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        assert service.exact_keyword_search("zzzznotaword") == []

    def test_exact_search_distinct_from_semantic(self, indexed_store):
        """Semantic can match without the exact words; exact cannot."""
        service = self._service(indexed_store, FakeEmbeddingClient())
        exact = service.exact_keyword_search("parcel lost", n_results=5)
        assert len(exact) > 0
        # Every exact result literally mentions a query word.
        for r in exact:
            assert set(r["matched_terms"])

    def test_lookup_by_id(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        result = service.lookup_by_id("RET-001")
        assert result is not None
        assert result["policy_id"] == "RET-001"
        assert result["match_type"] == "id"

    def test_lookup_by_id_missing(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        assert service.lookup_by_id("NOPE") is None

    def test_unified_search_by_id(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        results = service.search("anything", n_results=1, mode="semantic",
                                 policy_id="REF-001")
        assert len(results) == 1
        assert results[0]["policy_id"] == "REF-001"

    def test_similarity_ranking_order(self, indexed_store):
        service = self._service(indexed_store, FakeEmbeddingClient())
        results = service.semantic_search("return refund parcel", n_results=3)
        sims = [r["similarity"] for r in results]
        assert sims == sorted(sims, reverse=True)


# ===========================================================================
# Answer service
# ===========================================================================
class TestAnswerService:
    def test_generate_answer_with_fake_client(self, fake_generation_client):
        service = AnswerService(
            api_key="AIza" + "a" * 40, client=fake_generation_client
        )
        results = [{"policy_id": "REF-001", "title": "Refund",
                    "category": "Refunds", "content": "Refund in 30 days."}]
        answer = service.generate_answer("How long are refunds?", results)
        assert answer["used_evidence"] is True
        assert "FAKE_ANSWER" in answer["answer"]
        assert answer["sources"][0]["policy_id"] == "REF-001"

    def test_generate_answer_no_results(self, fake_generation_client):
        service = AnswerService(
            api_key="AIza" + "a" * 40, client=fake_generation_client
        )
        answer = service.generate_answer("anything", [])
        assert answer["used_evidence"] is False
        assert "could not find" in answer["answer"].lower()

    def test_missing_key_raises(self):
        service = AnswerService(api_key="", client=None)
        with pytest.raises(Exception):
            service.generate_answer(
                "q", [{"policy_id": "X", "title": "t",
                       "category": "c", "content": "c"}]
            )


# ===========================================================================
# Application startup
# ===========================================================================
class TestApplicationStartup:
    def test_app_module_imports(self):
        """Importing app.py must not fail (startup sanity check)."""
        import app  # noqa: F401

    def test_load_policies_returns_list(self):
        from app import load_policies
        policies = load_policies()
        assert isinstance(policies, list)
        assert len(policies) >= 20


# ===========================================================================
# Live API tests (skipped without a real GEMINI_API_KEY)
# ===========================================================================
@pytest.mark.skipif(not LIVE_API_KEY,
                    reason="GEMINI_API_KEY not set - live tests skipped")
class TestLiveApi:
    def test_live_embedding(self):
        service = EmbeddingService(
            api_key=LIVE_API_KEY, model="models/text-embedding-004"
        )
        vector = service.embed_text("How long do refunds take?")
        assert len(vector) > 0
        assert len(vector) == 768  # text-embedding-004 is 768-dim

    def test_live_embedding_dimension(self):
        service = EmbeddingService(
            api_key=LIVE_API_KEY, model="models/text-embedding-004"
        )
        vectors = service.embed_texts(["refund", "return", "warranty"])
        assert len(vectors) == 3
        dims = {len(v) for v in vectors}
        assert len(dims) == 1

    def test_live_answer_generation(self):
        from services.answer_service import AnswerService
        service = AnswerService(
            api_key=LIVE_API_KEY, model="gemini-1.5-flash"
        )
        results = [
            {
                "policy_id": "REF-003",
                "title": "Refund Processing Time",
                "category": "Refunds",
                "content": "Refunds are approved within 2 business days and "
                           "appear in 5 to 10 business days.",
            }
        ]
        answer = service.generate_answer(
            "How long do refunds take?", results
        )
        assert answer["used_evidence"] is True
        assert answer["answer"]
