"""Shared pytest fixtures for PolicyFinder offline tests.

These fixtures let the entire test suite run **without** any Gemini API
key. A deterministic fake embedding client produces reproducible vectors
so that similarity ranking and indexing can be tested offline.

Tests that genuinely call the Gemini API are separated into the live
tests (see the ``GEMINI_LIVE`` skip marker) and only run when a real
``GEMINI_API_KEY`` is present.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

# Make the repository root importable when running pytest from anywhere.
import sys
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EMBED_DIM = 16


def fake_embed(text: str) -> list:
    """Deterministic, vocabulary-based embedding vector.

    Each word is hashed into one of ``EMBED_DIM`` buckets and increments
    that bucket. The result is normalised so that documents sharing words
    have higher cosine similarity - enough to test ranking logic offline.
    """
    vector = [0.0] * EMBED_DIM
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        idx = digest[0] % EMBED_DIM
        vector[idx] += 1.0
    norm = sum(v * v for v in vector) ** 0.5
    if norm > 0:
        vector = [v / norm for v in vector]
    return vector


class FakeEmbeddingClient:
    """In-memory stand-in for the Gemini embedding model."""

    def embed_content(self, text):
        if isinstance(text, list):
            return [fake_embed(t) for t in text]
        return fake_embed(text)

    def embed_content_batch(self, texts):
        return [fake_embed(t) for t in texts]


class FakeGenerationClient:
    """Deterministic stand-in for the Gemini generation model."""

    def generate_content(self, prompt):
        text = "FAKE_ANSWER: based on evidence. (REF-001)"

        class _Response:
            pass

        response = _Response()
        response.text = text
        return response


@pytest.fixture
def fake_embedding_client():
    return FakeEmbeddingClient()


@pytest.fixture
def fake_generation_client():
    return FakeGenerationClient()


@pytest.fixture
def sample_policies():
    """A small list of fictional policies for indexing tests."""
    return [
        {
            "policy_id": "REF-001",
            "title": "Refund Policy Overview",
            "category": "Refunds",
            "content": "Refunds are issued within 30 days of delivery to "
                       "the original payment method.",
            "last_updated": "2025-03-12",
        },
        {
            "policy_id": "RET-001",
            "title": "Return Policy",
            "category": "Returns",
            "content": "You may return unused items within 30 days of "
                       "delivery using a prepaid label.",
            "last_updated": "2025-03-20",
        },
        {
            "policy_id": "LST-001",
            "title": "Lost Parcel Policy",
            "category": "Lost parcels",
            "content": "If a tracked parcel is lost, we reship or refund "
                       "the order after a carrier investigation.",
            "last_updated": "2025-04-15",
        },
    ]


@pytest.fixture
def chroma_store(tmp_path):
    """A ChromaStore backed by a temporary on-disk directory."""
    from database.chroma_store import ChromaStore
    return ChromaStore(
        persist_dir=str(tmp_path / "chroma_db"),
        collection_name="policies_test",
    )


@pytest.fixture
def indexed_store(chroma_store, sample_policies, fake_embedding_client):
    """A ChromaStore with the sample policies already embedded and indexed."""
    from utils.text_processing import make_policy_text
    embed_service = None  # we embed directly via the fake client
    for policy in sample_policies:
        text = make_policy_text(policy)
        embedding = fake_embedding_client.embed_content(text)
        chroma_store.add_policy(policy, embedding, text)
    return chroma_store


# ---------------------------------------------------------------------------
# Live API tests: only run when a real key is present.
# ---------------------------------------------------------------------------
LIVE_API_KEY = None
try:  # pragma: no cover - environment dependent
    import os
    LIVE_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
except Exception:  # pragma: no cover
    LIVE_API_KEY = None

requires_live_api = pytest.mark.skipif(
    not LIVE_API_KEY,
    reason="GEMINI_API_KEY not set - live API tests skipped",
)
