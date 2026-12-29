"""Search service for PolicyFinder.

This module ties together the embedding service and the ChromaDB store to
provide two complementary ways of finding policies:

* **Semantic search** - embed the user's question and find the policies
  whose embeddings are closest in meaning. This is the primary,
  "understands what you mean" mode.
* **Exact keyword search** - match words literally, as a complement for
  when the user knows the exact term or wants to confirm a specific word
  appears.

It also supports **policy-ID lookup** to jump straight to a known policy.

The service is deliberately free of Streamlit code so it can be unit
tested and reused.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from utils.text_processing import keyword_tokens, tokenize


class SearchService:
    """Coordinates semantic and exact search over policies.

    Parameters
    ----------
    embedding_service:
        Used to embed queries. Must have ``embed_text``.
    chroma_store:
        The ChromaDB wrapper. Must have ``query`` and ``get_policy``.
    """

    def __init__(self, embedding_service, chroma_store) -> None:
        self.embedding_service = embedding_service
        self.chroma_store = chroma_store

    # ------------------------------------------------------------------
    # Semantic search
    # ------------------------------------------------------------------
    def semantic_search(
        self, query: str, n_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Return the most semantically similar policies to ``query``.

        Each returned dict contains the policy metadata, the stored text,
        and a ``similarity`` score between 0 and 1 (higher = more
        similar). If the index is empty or nothing matches, an empty list
        is returned.
        """
        if not query or not query.strip():
            return []

        embedding = self.embedding_service.embed_text(query)
        results = self.chroma_store.query(embedding, n_results=n_results)

        # Attach the query so callers know which question produced these.
        for result in results:
            result["query"] = query
            result["match_type"] = "semantic"
        return results

    # ------------------------------------------------------------------
    # Exact keyword search
    # ------------------------------------------------------------------
    def exact_keyword_search(
        self, query: str, n_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Find policies that literally contain the query words.

        Matching is token-based and case-insensitive. A policy scores by
        how many of the query's meaningful words it contains. This is
        intentionally different from semantic search: it only returns
        policies that actually contain the words, whereas semantic search
        can return policies that use different words with the same meaning.
        """
        if not query or not query.strip():
            return []

        query_tokens = set(keyword_tokens(query))
        if not query_tokens:
            return []

        # We iterate over stored policies using the store's id list plus
        # metadata. Fall back to empty if nothing is stored.
        all_policies = self._iter_policies()

        scored: List[Dict[str, Any]] = []
        for policy in all_policies:
            haystack = " ".join(
                [
                    str(policy.get("title", "")),
                    str(policy.get("category", "")),
                    str(policy.get("content", "")),
                    str(policy.get("text", "")),
                ]
            )
            policy_tokens = set(tokenize(haystack))
            overlap = query_tokens & policy_tokens
            if not overlap:
                continue

            # Score by fraction of query words matched (0..1).
            score = len(overlap) / len(query_tokens)
            scored.append(
                {
                    "policy_id": str(policy.get("policy_id", "")),
                    "title": str(policy.get("title", "")),
                    "category": str(policy.get("category", "")),
                    "content": str(policy.get("content", "")),
                    "last_updated": str(policy.get("last_updated", "")),
                    "text": str(policy.get("text", "")),
                    "similarity": score,
                    "matched_terms": sorted(overlap),
                    "match_type": "exact",
                }
            )

        scored.sort(key=lambda r: r["similarity"], reverse=True)
        return scored[:n_results]

    def _iter_policies(self) -> List[Dict[str, Any]]:
        """Return all policies currently in the store."""
        ids = self.chroma_store.list_policy_ids()
        policies: List[Dict[str, Any]] = []
        for pid in ids:
            policy = self.chroma_store.get_policy(pid)
            if policy:
                policies.append(policy)
        return policies

    # ------------------------------------------------------------------
    # Policy-ID lookup
    # ------------------------------------------------------------------
    def lookup_by_id(self, policy_id: str) -> Optional[Dict[str, Any]]:
        """Return a single policy by its policy ID, or None."""
        if not policy_id or not policy_id.strip():
            return None
        policy = self.chroma_store.get_policy(policy_id.strip())
        if not policy:
            return None
        policy["match_type"] = "id"
        policy["similarity"] = 1.0
        policy["query"] = policy_id
        return policy

    # ------------------------------------------------------------------
    # Combined entry point
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        n_results: int = 5,
        mode: str = "semantic",
        policy_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Unified search dispatch.

        If ``policy_id`` is given, do a direct lookup. Otherwise run the
        requested ``mode`` ("semantic" or "exact").
        """
        if policy_id:
            result = self.lookup_by_id(policy_id)
            return [result] if result else []
        if mode == "exact":
            return self.exact_keyword_search(query, n_results=n_results)
        return self.semantic_search(query, n_results=n_results)
