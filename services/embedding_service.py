"""Embedding service for PolicyFinder.

This module is the single place where we turn text into numbers using a
Google Gemini embedding model. Embeddings are the foundation of semantic
search: each piece of text (a policy, or a user's question) is converted
into a list of floats. Texts that mean similar things end up with similar
numbers, so we can compare them mathematically.

Design goals
------------
* **One source of truth**: every embedding in the database is produced by
  this service using the same model, which guarantees the vectors are
  comparable.
* **Caching**: embedding a policy repeatedly is wasteful, so results are
  cached by exact text. This avoids regenerating embeddings unnecessarily.
* **Validation**: every response from the API is checked (shape, length,
  dimensions) before it is returned. Bad responses raise, they do not
  silently corrupt the vector index.
* **Error handling**: API failures, bad keys, and rate limits are
  converted into clear, catchable exceptions.
* **Testable**: the API client can be injected, so offline unit tests can
  run without any credentials.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Protocol


class EmbeddingError(Exception):
    """Raised when embedding generation fails or returns invalid data."""


class EmbeddingClient(Protocol):
    """Minimal interface the embedding service depends on.

    The real implementation talks to Google Gemini. Tests can inject any
    object that satisfies this protocol (a fake/mock client).
    """

    def embed_content(self, text: str) -> object:  # pragma: no cover - protocol
        ...

    def embed_content_batch(self, texts: List[str]) -> object:  # pragma: no cover
        ...


class EmbeddingService:
    """Generates embedding vectors for policy text and user queries.

    Parameters
    ----------
    api_key:
        Google Gemini API key. Kept in memory only, never logged.
    model:
        Gemini embedding model name, e.g. "models/text-embedding-004".
    client:
        Optional pre-built client. When omitted, the service builds a
        Google Gemini client from ``api_key``.
    expected_dim:
        Optional expected vector length. If provided, vectors that do not
        match are rejected.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "models/text-embedding-004",
        client: Optional[EmbeddingClient] = None,
        expected_dim: Optional[int] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.expected_dim = expected_dim
        self._client = client
        self._cache: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------
    # Client management
    # ------------------------------------------------------------------
    def _get_client(self):
        """Return the Gemini client, building it once on first use."""
        if self._client is not None:
            return self._client

        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise EmbeddingError(
                "The 'google-generativeai' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        if not self.api_key or not self.api_key.strip():
            raise EmbeddingError(
                "No Gemini API key provided. Add GEMINI_API_KEY to your "
                "environment or configure it in the sidebar."
            )

        # Configure the key on the module-level client.
        genai.configure(api_key=self.api_key.strip())
        model = genai.GenerativeModel(self.model)
        self._client = model
        return model

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def embed_text(self, text: str) -> List[float]:
        """Return the embedding vector for a single string."""
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Cannot embed empty or non-string text.")

        if text in self._cache:
            return self._cache[text]

        vector = self._embed_with_api([text])[0]
        self._cache[text] = vector
        return vector

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        """Return embedding vectors for many strings at once.

        Strings that are already cached are reused, so re-indexing a
        collection never re-embeds unchanged policies.
        """
        items = list(texts)
        if not items:
            return []

        cache = self._cache
        pending: List[int] = []
        pending_texts: List[str] = []
        result: List[Optional[List[float]]] = [None] * len(items)

        for i, text in enumerate(items):
            if text in cache:
                result[i] = cache[text]
            else:
                pending.append(i)
                pending_texts.append(text)

        if pending_texts:
            fetched = self._embed_with_api(pending_texts)
            for idx, vec in zip(pending, fetched):
                result[idx] = vec
                cache[items[idx]] = vec

        return result  # type: ignore[return-value]

    def _embed_with_api(self, texts: List[str]) -> List[List[float]]:
        """Call the API and validate the raw response."""
        client = self._get_client()
        try:
            raw = self._call_api(client, texts)
        except EmbeddingError:
            raise
        except Exception as exc:  # catches API errors, rate limits, etc.
            raise EmbeddingError(
                f"Gemini embedding request failed: {exc}"
            ) from exc

        return self._validate_response(raw, expected_count=len(texts))

    def _call_api(self, client, texts: List[str]) -> object:
        """Issue the actual API call.

        Supports both batch and single-item calls by delegating to the
        appropriate client method. The Gemini embedding API accepts a list
        and returns a list of embeddings.
        """
        # google-generativeai returns a list of embeddings for a list of
        # texts when using embed_content with multiple inputs.
        try:
            return client.embed_content(texts)
        except (TypeError, ValueError, AttributeError):
            # Fallback for clients that only implement single-text calls.
            results = []
            for text in texts:
                single = client.embed_content(text)
                results.append(single)
            return results

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _validate_response(self, raw, expected_count: int) -> List[List[float]]:
        """Validate the shape/dimensions of an embedding response."""
        if raw is None:
            raise EmbeddingError("Embedding API returned an empty response.")

        embeddings = self._normalise_payload(raw)

        if len(embeddings) != expected_count:
            raise EmbeddingError(
                f"Embedding response mismatch: expected {expected_count} "
                f"vectors, received {len(embeddings)}."
            )

        vectors: List[List[float]] = []
        for i, item in enumerate(embeddings):
            vec = self._coerce_vector(item, index=i)
            if self.expected_dim is not None and len(vec) != self.expected_dim:
                raise EmbeddingError(
                    f"Embedding #{i} has length {len(vec)}, but the model "
                    f"is expected to produce {self.expected_dim}-dimensional "
                    "vectors."
                )
            vectors.append(vec)

        return vectors

    @staticmethod
    def _normalise_payload(raw) -> List:
        """Accept either a bare list of vectors or a Gemini response object."""
        if isinstance(raw, list):
            return raw
        # Gemini embedding responses may be objects/dicts.
        if isinstance(raw, dict):
            for key in ("embeddings", "data", "embedding"):
                if key in raw:
                    value = raw[key]
                    if isinstance(value, list):
                        return value
                    return [value]
            return []
        if hasattr(raw, "embeddings"):
            return list(raw.embeddings)
        if hasattr(raw, "embedding"):
            return [raw.embedding]
        # A single vector (list of floats) is not a list of vectors.
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (int, float)):
            return [raw]
        return []

    @staticmethod
    def _coerce_vector(item, index: int) -> List[float]:
        """Extract a list of floats from a single embedding entry."""
        if isinstance(item, dict):
            for key in ("embedding", "value", "vector"):
                if key in item:
                    item = item[key]
                    break
            else:
                raise EmbeddingError(f"Embedding #{index} is missing values.")
        elif item is None:
            raise EmbeddingError(f"Embedding #{index} is None.")

        if not isinstance(item, (list, tuple)):
            raise EmbeddingError(
                f"Embedding #{index} is not a list of numbers."
            )
        try:
            vector = [float(x) for x in item]
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                f"Embedding #{index} contains non-numeric values."
            ) from exc

        if not vector:
            raise EmbeddingError(f"Embedding #{index} is empty.")
        return vector

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def cache_size(self) -> int:
        """Number of texts currently cached."""
        return len(self._cache)

    def clear_cache(self) -> None:
        """Drop all cached embeddings (useful when the model changes)."""
        self._cache.clear()
