"""ChromaDB vector store for PolicyFinder.

This module owns *all* interaction with ChromaDB. The rest of the app
never talks to ChromaDB directly, which keeps storage concerns in one
place and makes the code easier to understand and test.

What we store
-------------
* **Embeddings** - the vector produced by the embedding service.
* **Original policy text** - the full searchable text.
* **Policy metadata** - policy_id, title, category, content, date.
* **Document identifiers** - a ChromaDB "id", which we set to the policy_id
  so lookups and deletions are simple and duplicates are prevented.

Important notes
---------------
* ChromaDB uses the same embedding model for both indexing and searching.
  We pass pre-computed embeddings (from ``EmbeddingService``) rather than
  letting ChromaDB embed internally, so the vectors are always comparable.
* ChromaDB's local on-disk persistence is **not** guaranteed to survive
  Streamlit Community Cloud restarts. We therefore expose ``rebuild`` so
  the index can be recreated from ``data/policies.json`` at any time.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional


class ChromaStore:
    """Wraps a ChromaDB persistent client and collection.

    Parameters
    ----------
    persist_dir:
        Where ChromaDB writes its files. Defaults to ``./chroma_db``.
    collection_name:
        Name of the ChromaDB collection.
    """

    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "policies",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    # ------------------------------------------------------------------
    # Connection / collection management
    # ------------------------------------------------------------------
    def _get_client(self):
        if self._client is None:
            try:
                import chromadb
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise RuntimeError(
                    "The 'chromadb' package is not installed. "
                    "Run: pip install -r requirements.txt"
                ) from exc
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def get_or_create_collection(self):
        """Return the collection, creating it if needed.

        Empty-collection handling: ChromaDB raises if we query an
        entirely empty collection, so we expose ``is_empty`` to let the
        app check first.
        """
        if self._collection is not None:
            return self._collection
        client = self._get_client()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection

    def is_empty(self) -> bool:
        """True when the collection exists but holds no documents."""
        try:
            collection = self.get_or_create_collection()
            return int(collection.count()) == 0
        except Exception:
            return True

    def count(self) -> int:
        """Return the number of documents stored."""
        try:
            return int(self.get_or_create_collection().count())
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------
    @staticmethod
    def _document_id(policy: Dict[str, Any]) -> str:
        return str(policy.get("policy_id") or policy.get("id") or "")

    @staticmethod
    def _to_metadata(policy: Dict[str, Any]) -> Dict[str, Any]:
        """ChromaDB metadata must be scalars (str/int/float/bool)."""
        return {
            "policy_id": str(policy.get("policy_id", "")),
            "title": str(policy.get("title", "")),
            "category": str(policy.get("category", "")),
            "content": str(policy.get("content", "")),
            "last_updated": str(policy.get("last_updated", "")),
        }

    def add_policy(
        self,
        policy: Dict[str, Any],
        embedding: List[float],
        text: str,
    ) -> bool:
        """Insert one policy.

        Returns ``True`` if the document was added, ``False`` if it was
        skipped (duplicate id, missing embedding, or invalid input).

        Duplicate prevention relies on the document id equalling the
        policy_id: ChromaDB will not create a second record with the same
        id, so re-adding a policy is a no-op rather than a duplicate.
        """
        pid = self._document_id(policy)
        if not pid:
            return False
        if not isinstance(embedding, list) or not embedding:
            return False
        if not text or not str(text).strip():
            return False

        collection = self.get_or_create_collection()
        collection.upsert(
            ids=[pid],
            embeddings=[embedding],
            documents=[text],
            metadatas=[self._to_metadata(policy)],
        )
        return True

    def add_policies(
        self,
        policies: List[Dict[str, Any]],
        embeddings: List[List[float]],
        texts: List[str],
    ) -> int:
        """Insert many policies. Returns the number actually added."""
        if len(policies) != len(embeddings) or len(policies) != len(texts):
            raise ValueError(
                "policies, embeddings and texts must have the same length."
            )
        added = 0
        for policy, embedding, text in zip(policies, embeddings, texts):
            if self.add_policy(policy, embedding, text):
                added += 1
        return added

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def query(
        self,
        embedding: List[float],
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        """Return the most similar policies to a query embedding.

        Each result includes ``policy_id``, ``similarity`` (higher is
        more similar), ``text``, and metadata.

        If the collection is empty we return an empty list rather than
        crashing, so the app can show a helpful message.
        """
        if self.is_empty():
            return []

        collection = self.get_or_create_collection()
        n = max(1, int(n_results))

        try:
            result = collection.query(
                query_embeddings=[embedding],
                n_results=min(n, self.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []

        documents = result.get("documents") or [[]]
        metadatas = result.get("metadatas") or [[]]
        distances = result.get("distances") or [[]]

        return self._format_results(
            documents[0], metadatas[0], distances[0]
        )

    @staticmethod
    def _format_results(
        documents: List, metadatas: List, distances: List
    ) -> List[Dict[str, Any]]:
        """Convert raw ChromaDB query output into clean dicts.

        ChromaDB returns *distances* (smaller = more similar). We convert
        them to *similarity* scores in [0, 1] using 1 - distance, which is
        intuitive for users and comparable across results.
        """
        results: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            meta = meta or {}
            distance = float(dist)
            similarity = max(0.0, 1.0 - distance)
            results.append(
                {
                    "policy_id": str(meta.get("policy_id", "")),
                    "title": str(meta.get("title", "")),
                    "category": str(meta.get("category", "")),
                    "content": str(meta.get("content", "")),
                    "last_updated": str(meta.get("last_updated", "")),
                    "text": doc,
                    "similarity": similarity,
                    "distance": distance,
                }
            )
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Lookup / delete / rebuild
    # ------------------------------------------------------------------
    def get_policy(self, policy_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single policy by id, or None if not found."""
        try:
            collection = self.get_or_create_collection()
            result = collection.get(
                ids=[policy_id],
                include=["documents", "metadatas"],
            )
        except Exception:
            return None

        ids = result.get("ids") or []
        if not ids:
            return None
        documents = result.get("documents") or [None]
        metadatas = result.get("metadatas") or [None]

        meta = metadatas[0] or {}
        return {
            "policy_id": str(meta.get("policy_id", policy_id)),
            "title": str(meta.get("title", "")),
            "category": str(meta.get("category", "")),
            "content": str(meta.get("content", "")),
            "last_updated": str(meta.get("last_updated", "")),
            "text": documents[0] or "",
        }

    def delete_policy(self, policy_id: str) -> bool:
        """Delete a policy by id. Returns True if something was deleted."""
        if not policy_id:
            return False
        try:
            collection = self.get_or_create_collection()
            existing = collection.get(ids=[policy_id])
            if not existing.get("ids"):
                return False
            collection.delete(ids=[policy_id])
            return True
        except Exception:
            return False

    def list_policy_ids(self) -> List[str]:
        """Return all stored policy ids."""
        try:
            collection = self.get_or_create_collection()
            result = collection.get(include=[])
            return list(result.get("ids") or [])
        except Exception:
            return []

    def clear(self) -> None:
        """Remove every document from the collection."""
        try:
            collection = self.get_or_create_collection()
            collection.delete(ids=self.list_policy_ids())
        except Exception:
            pass

    def rebuild_from_policies(
        self,
        policies: List[Dict[str, Any]],
        embed_fn,
    ) -> int:
        """Rebuild the whole index from a list of policy dicts.

        ``embed_fn(policy_text) -> List[float]`` is an injected callable
        (the embedding service's ``embed_text``). We clear the old index
        and re-insert everything so the index is guaranteed to match the
        source dataset and the current embedding model.

        Returns the number of policies indexed.
        """
        self.clear()
        if not policies:
            return 0

        from utils.text_processing import make_policy_text

        added = 0
        for policy in policies:
            text = make_policy_text(policy)
            embedding = embed_fn(text)
            if self.add_policy(policy, embedding, text):
                added += 1
        return added

    def reset_persisted_data(self) -> None:
        """Delete the on-disk ChromaDB directory (for a clean rebuild)."""
        if self.persist_dir.exists():
            shutil.rmtree(self.persist_dir, ignore_errors=True)
        self._client = None
        self._collection = None
