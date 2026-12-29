"""PolicyFinder - an AI-powered policy search assistant.

This is the Streamlit entry point. It wires together:

* the policy dataset (``data/policies.json``),
* the embedding service (Google Gemini embeddings),
* the ChromaDB vector store (``database/chroma_store.py``),
* the search service (semantic + exact + policy-ID),
* the answer service (Gemini grounded answers).

Run it with::

    streamlit run app.py

NOTE: All policies in this app are fictional demonstration data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from database.chroma_store import ChromaStore
from services.answer_service import AnswerService, AnswerError
from services.embedding_service import EmbeddingError, EmbeddingService
from services.search_service import SearchService
from utils.text_processing import excerpt, make_policy_text
from utils.validation import is_valid_api_key

# Load environment variables from a local .env file (never committed).
load_dotenv()

DATA_FILE = Path(__file__).parent / "data" / "policies.json"
DEFAULT_EMBEDDING_MODEL = "models/text-embedding-004"
DEFAULT_GENERATION_MODEL = "gemini-1.5-flash"

SUGGESTED_QUESTIONS = [
    "Can I return a damaged product?",
    "How long do refunds take?",
    "What happens if my parcel is lost?",
    "Can I cancel an order after it has been dispatched?",
    "What is the replacement policy for damaged items?",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_policies() -> List[Dict[str, Any]]:
    """Load and validate the policy dataset from the JSON file."""
    if not DATA_FILE.exists():
        st.error(f"Policy data file not found: {DATA_FILE}")
        return []
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    policies = raw.get("policies", []) if isinstance(raw, dict) else []
    valid = []
    for policy in policies:
        if all(policy.get(k) for k in
               ("policy_id", "title", "category", "content", "last_updated")):
            valid.append(policy)
    return valid


# ---------------------------------------------------------------------------
# Service factories (cached so the index and embeddings persist in-session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_chroma_store() -> ChromaStore:
    """A single ChromaStore instance for the session."""
    return ChromaStore(
        persist_dir=str(Path(__file__).parent / "chroma_db"),
        collection_name="policies",
    )


def get_embedding_service(api_key: str) -> EmbeddingService:
    """Build an embedding service bound to the given key."""
    model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return EmbeddingService(api_key=api_key, model=model)


def get_answer_service(api_key: str) -> AnswerService:
    """Build an answer service bound to the given key."""
    model = os.getenv("GEMINI_GENERATION_MODEL", DEFAULT_GENERATION_MODEL)
    return AnswerService(api_key=api_key, model=model)


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------
def build_index(api_key: str) -> int:
    """Rebuild the vector index from the dataset. Returns count indexed."""
    policies = load_policies()
    if not policies:
        return 0
    embed_service = get_embedding_service(api_key)
    store = get_chroma_store()
    count = store.rebuild_from_policies(
        policies, embed_service.embed_text
    )
    return count


def ensure_index(api_key: str) -> bool:
    """Build the index automatically only if it is currently empty."""
    store = get_chroma_store()
    if store.count() > 0:
        return True
    build_index(api_key)
    return store.count() > 0


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(api_key_default: str) -> Dict[str, Any]:
    """Render the sidebar and return user settings."""
    st.sidebar.title("📄 PolicyFinder")
    st.sidebar.caption(
        "Ask natural-language questions about company policies and get "
        "grounded answers backed by retrieved policy text."
    )
    st.sidebar.markdown(
        "_All policies shown are **fictional demonstration data**._"
    )

    st.sidebar.divider()

    # --- API key configuration ---
    st.sidebar.subheader("API configuration")
    api_key = st.sidebar.text_input(
        "Gemini API key",
        value=api_key_default,
        type="password",
        help="Stored only in your browser session. Never saved to disk.",
    )
    if api_key and not is_valid_api_key(api_key):
        st.sidebar.warning("The API key looks invalid.")

    embedding_model = os.getenv(
        "GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
    )
    st.sidebar.caption(f"Embedding model: `{embedding_model}`")

    # --- Search settings ---
    st.sidebar.subheader("Search settings")
    n_results = st.sidebar.slider(
        "Number of results", min_value=1, max_value=10, value=5
    )
    mode = st.sidebar.radio(
        "Search mode",
        options=["Semantic", "Exact keyword"],
        index=0,
        help=(
            "Semantic finds policies by meaning; "
            "Exact keyword matches words literally."
        ),
    )

    # --- Policy ID lookup ---
    st.sidebar.subheader("Policy ID lookup")
    policy_id = st.sidebar.text_input(
        "Policy ID", placeholder="e.g. REF-001", max_chars=20
    )

    # --- Index management ---
    st.sidebar.divider()
    st.sidebar.subheader("Vector index")
    if st.sidebar.button("Rebuild index from dataset", use_container_width=True):
        if not api_key:
            st.sidebar.error("Add a valid API key first.")
        else:
            with st.sidebar.spinner("Rebuilding..."):
                count = build_index(api_key)
            st.sidebar.success(f"Index rebuilt: {count} policies.")

    # --- History ---
    st.sidebar.divider()
    st.sidebar.subheader("Search history")
    if st.session_state.get("history"):
        for i, entry in enumerate(st.session_state["history"], 1):
            st.sidebar.caption(f"{i}. {entry}")
        if st.sidebar.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.sidebar.caption("No searches yet.")

    return {
        "api_key": api_key.strip(),
        "n_results": n_results,
        "mode": "exact" if mode == "Exact keyword" else "semantic",
        "policy_id": policy_id.strip(),
    }


# ---------------------------------------------------------------------------
# Result / answer rendering
# ---------------------------------------------------------------------------
def render_results(results: List[Dict[str, Any]]) -> None:
    """Display retrieved policies with similarity scores and excerpts."""
    if not results:
        st.info("No policies matched your search.")
        return

    st.subheader(f"Matched policies ({len(results)})")
    for r in results:
        similarity = float(r.get("similarity", 0.0))
        score_pct = round(similarity * 100)
        badge = r.get("match_type", "")
        header = f"**[{r.get('policy_id', '?')}] {r.get('title', '')}**"
        if badge:
            header += f"  · `{badge}`"
        header += f"  · similarity {score_pct}%"
        with st.expander(header, expanded=False):
            st.markdown(
                f"**Category:** {r.get('category', '')}  ·  "
                f"**Updated:** {r.get('last_updated', '')}"
            )
            st.markdown(
                f"**Excerpt:**\n\n{excerpt(r.get('text', r.get('content', '')))}"
            )
            terms = r.get("matched_terms")
            if terms:
                st.caption(f"Matched terms: {', '.join(terms)}")


def render_answer(question: str, results: List[Dict[str, Any]],
                  api_key: str) -> None:
    """Render the AI-generated answer and its sources."""
    st.divider()
    st.subheader("AI-generated answer")

    if not results:
        st.info("No retrieved evidence, so no answer can be generated.")
        return

    if not api_key:
        st.warning(
            "Add a Gemini API key in the sidebar to generate an answer."
        )
        return

    answer_service = get_answer_service(api_key)
    with st.spinner("Generating answer from retrieved policies..."):
        try:
            answer = answer_service.generate_answer(question, results)
        except AnswerError as exc:
            st.error(f"Answer generation failed: {exc}")
            return
        except EmbeddingError as exc:  # pragma: no cover
            st.error(f"API error: {exc}")
            return

    st.markdown(answer["answer"])

    if answer.get("sources"):
        st.markdown("**Sources**")
        for src in answer["sources"]:
            st.markdown(
                f"- `{src.get('policy_id', '')}` — "
                f"{src.get('title', '')} "
                f"({src.get('category', '')})"
            )


def add_to_history(question: str) -> None:
    history = st.session_state.setdefault("history", [])
    if question not in history:
        history.append(question)
        history.reverse()
        st.session_state["history"] = history[:20]


def run_search(
    question: str, api_key: str, n_results: int, mode: str, policy_id: str
) -> None:
    """Execute a search end-to-end and render results + AI answer."""
    store = get_chroma_store()

    if not question.strip() and not policy_id:
        st.warning("Enter a question or a policy ID to search.")
        return

    if not api_key:
        st.error("A Gemini API key is required to search.")
        return

    # Ensure the index exists before searching.
    try:
        ensure_index(api_key)
    except EmbeddingError as exc:
        st.error(f"Could not build the index: {exc}")
        return

    try:
        embed_service = get_embedding_service(api_key)
        search_service = SearchService(embed_service, store)
        results = search_service.search(
            question, n_results=n_results, mode=mode, policy_id=policy_id
        )
    except EmbeddingError as exc:
        st.error(f"Search failed: {exc}")
        return

    query_text = question.strip() or policy_id
    if policy_id and not results:
        st.error(f"No policy found with ID '{policy_id}'.")
        return

    add_to_history(query_text)
    st.divider()
    render_results(results)
    render_answer(query_text, results, api_key)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PolicyFinder",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    api_key_default = os.getenv("GEMINI_API_KEY", "")
    settings = render_sidebar(api_key_default)
    api_key = settings["api_key"]
    n_results = settings["n_results"]
    mode = settings["mode"]
    policy_id = settings["policy_id"]

    # Header
    st.title("📄 PolicyFinder")
    st.markdown(
        "AI-powered policy search. Type a question in plain language and "
        "PolicyFinder finds the most relevant policies using **semantic "
        "similarity** (meaning, not just keywords), then writes a concise "
        "answer grounded in the retrieved text."
    )
    st.caption(
        "⚠️ All policies in this app are fictional demonstration data."
    )

    # API key status
    if not api_key:
        st.warning(
            "No Gemini API key set. Add one in the sidebar (or set the "
            "`GEMINI_API_KEY` environment variable) to enable embeddings, "
            "semantic search and AI answers."
        )
    elif not is_valid_api_key(api_key):
        st.warning("The configured Gemini API key does not look valid.")

    # Index status
    store = get_chroma_store()
    index_count = store.count()
    if index_count > 0:
        st.caption(f"Vector index ready: {index_count} policies indexed.")
    else:
        st.info(
            "The vector index is empty. Add an API key and click "
            "**Rebuild index from dataset** in the sidebar to index the "
            "sample policies."
        )

    st.divider()

    # Search input
    st.subheader("Ask a question")
    question = st.text_input(
        "Your question", key="question_input",
        placeholder="e.g. How long do refunds take?",
    )

    if st.button("Search", type="primary", use_container_width=True):
        run_search(question, api_key, n_results, mode, policy_id)

    # Suggested questions
    st.markdown("**Try a suggested question:**")
    for q in SUGGESTED_QUESTIONS:
        if st.button(q, key=f"suggest_{q}"):
            st.session_state["question_input"] = q
            run_search(q, api_key, n_results, mode, policy_id)


if __name__ == "__main__":
    main()
