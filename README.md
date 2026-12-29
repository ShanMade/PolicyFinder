# 📄 PolicyFinder

**PolicyFinder** is an AI-powered policy search assistant. You ask a question
in plain English, and PolicyFinder finds the most relevant company policies
using **semantic similarity** (meaning, not just keywords) and then writes a
concise answer grounded entirely in the retrieved policy text.

> ⚠️ **All policies in this project are fictional demonstration data.** They
> were created for illustration only and do not represent any real company,
> product, or legal obligation.

---
## Live preview

**URL:** [https://parcel-pilot.streamlit.app/](https://parcel-pilot.streamlit.app/)

---
## ✨ Features

- **Natural-language search** — ask questions like *"Can I return a damaged
  product?"* or *"How long do refunds take?"* and get relevant policies.
- **Semantic similarity search** — uses Gemini embeddings to match by
  *meaning*, so it finds a policy even when your wording differs.
- **Exact keyword search** — a complementary literal-word matcher for when
  you want to confirm a specific term.
- **Policy-ID lookup** — jump straight to a known policy (e.g. `REF-001`).
- **AI-generated answers** — Gemini writes a short answer using *only* the
  retrieved policies, with cited policy IDs. It never invents rules.
- **Similarity scores** — every result shows a score so you can judge
  relevance yourself.
- **Configurable result count** — choose how many policies to retrieve.
- **Search history** — keeps a record of your recent questions.
- **Rebuildable index** — the vector index is rebuilt from
  `data/policies.json`, so it works reliably on Streamlit Community Cloud.

---

## 🧱 Technologies

| Technology | Purpose |
|---|---|
| **Python 3.12+** | Application language (all logic is Python). |
| **Streamlit** | The web UI. |
| **Google Gemini API** | Embedding generation and AI answer generation. |
| **ChromaDB** | Vector database that stores and searches policy embeddings. |
| **NumPy** | Numerical work (vector math / similarity). |
| **Pandas** | Structured handling of policy data. |
| **python-dotenv** | Loading the API key from a `.env` file. |
| **GitHub** | Source control. |
| **Streamlit Community Cloud** | Free deployment target. |

---

## 🧠 What are embeddings?

An **embedding** is a way of representing text as a list of numbers (a vector).
Instead of storing the raw words, a model reads the text and produces a fixed
length list of floats, for example:

```
"How long do refunds take?"  ->  [0.02, -0.13, 0.41, ..., 0.07]   (768 numbers)
```

The key idea is that **texts with similar meanings get similar numbers**. If
two sentences talk about refunds, their vectors point in roughly the same
direction in a high-dimensional space. If they talk about completely different
things, their vectors point in different directions.

Because text is now just numbers, a computer can compare them with simple
math. The most common measure is **cosine similarity**: it looks at the angle
between two vectors. An angle close to 0° means the vectors are very similar
(score close to 1), and an angle close to 90° means they are unrelated
(score close to 0).

PolicyFinder uses the Gemini embedding model **`text-embedding-004`** (768
dimensions) to turn both the policies *and* your questions into vectors.

---

## 🔍 How semantic search works

1. **Receive** a natural-language question.
2. **Embed** the question into a vector using the same Gemini embedding model
   used for the policies (so the vectors are comparable).
3. **Search** the stored policy vectors in ChromaDB for the nearest neighbours
   using cosine distance.
4. **Retrieve** the most relevant policies (configurable number).
5. **Score** each result and compute a similarity score (`1 − distance`).
6. **Display** the relevant excerpts, source names, and scores.

The crucial point: semantic search matches on **meaning**. A question like
*"When do I get my money back?"* can match a policy titled
*"Refund Processing Time"* even though the exact phrase "money back" never
appears. That is the difference from keyword search.

### Exact search vs. semantic search

| | Exact keyword search | Semantic search |
|---|---|---|
| **Matches** | Literal words | Meaning |
| **Finds** | Only policies containing the exact words | Policies about the same topic, using different words |
| **Best for** | Confirming a specific term exists | Asking questions in natural language |
| **Example** | Search "parcel" → only policies containing "parcel" | Search "my package never arrived" → finds the lost-parcel policy |

PolicyFinder offers **both**. Semantic is the default; you can switch to
Exact keyword in the sidebar. They are complementary, not competing.

---

## 🗄️ How ChromaDB works

[ChromaDB](https://www.trychroma.com/) is an open-source vector database. It
stores data as **documents** with:

- **embeddings** — the numeric vector produced by the embedding service,
- **documents** — the original policy text,
- **metadata** — structured fields (policy_id, title, category, content,
  last_updated),
- **ids** — unique identifiers, which we set to the `policy_id`.

PolicyFinder uses the **same embedding model for both indexing and searching**.
We compute embeddings ourselves with `EmbeddingService` and pass them to
ChromaDB, so every vector in the index is comparable and the dimensions always
match. ChromaDB then performs fast approximate nearest-neighbour search
(using HNSW with cosine distance).

The `database/chroma_store.py` module handles:

- collection creation and loading,
- document insertion,
- **duplicate prevention** (the document id equals the policy_id, so
  re-adding a policy is a no-op),
- policy search,
- adding new policies,
- deleting policies,
- rebuilding the whole index,
- empty-collection handling.

### Persistence limitations ⚠️

ChromaDB's local on-disk storage (the `chroma_db/` folder) is **not guaranteed
to survive Streamlit Community Cloud restarts** — cloud instances are
ephemeral. PolicyFinder is designed for this:

- The app checks the index and **rebuilds it from `data/policies.json`** on
  demand (click **"Rebuild index from dataset"** in the sidebar, or it builds
  automatically the first time you search if the index is empty).
- Never assume local ChromaDB persistence is permanent. The JSON dataset is
  the source of truth.
- No paid infrastructure is required.

---

## 🧭 Retrieval workflow

```
Your question
     │
     ▼
EmbeddingService.embed_text(question)   ──► Gemini API ──► question vector
     │
     ▼
ChromaStore.query(question_vector, n)   ──► ChromaDB nearest-neighbour search
     │
     ▼
Top-N policies + similarity scores
     │
     ▼
AnswerService.generate_answer(question, retrieved_policies)
     │
     ▼
AI answer (grounded in retrieved text) + cited policy IDs
```

## 🤖 How AI answers use retrieved evidence

After retrieval, `AnswerService` sends the question **plus only the retrieved
policy excerpts** to Gemini with a strict system prompt:

- Answer **only** using the provided evidence.
- **Do not** use outside knowledge or invent rules.
- Cite the policy IDs that support the answer.
- If the evidence is insufficient, **say so explicitly** rather than guessing.

The original retrieved excerpts remain visible in the UI, separate from the
AI-generated explanation, so you can always verify the answer against the
source. The AI does not answer policy questions using unsupported assumptions
or general knowledge.

---

## 📁 Project structure

```
PolicyFinder/
  app.py                         # Streamlit UI entry point
  streamlit_app.py               # Deployment entry point (delegates to app.py)
  requirements.txt               # Python dependencies
  .env.example                   # Template for the API key
  .gitignore                     # Ignores .env, chroma_db/, venv, etc.
  README.md                      # This file
  .streamlit/
    config.toml                  # Streamlit theme & server settings
  data/
    policies.json                # 24 fictional policy documents (source of truth)
  services/
    __init__.py
    embedding_service.py         # Gemini embeddings + caching + validation
    search_service.py            # Semantic + exact + ID search
    answer_service.py            # Grounded AI answer generation
  database/
    __init__.py
    chroma_store.py              # All ChromaDB operations
  utils/
    __init__.py
    text_processing.py           # Text cleaning, tokenisation, excerpts
    validation.py                # Policy + API key validation
  tests/
    test_search.py               # Embedding, storage, search, answer tests
    test_policy_data.py          # Dataset + validation tests
  conftest.py                    # Offline test fixtures (fake embedding client)
```

---

## 🚀 Local installation

### 1. Prerequisites

- **Python 3.12+** (3.11 also works).
- A **Google Gemini API key** from
  [AI Studio](https://aistudio.google.com/app/apikey).

### 2. Clone and set up

```bash
git clone https://github.com/<your-username>/PolicyFinder.git
cd PolicyFinder

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure the API key

```bash
cp .env.example .env
# then edit .env and add your key:
# GEMINI_API_KEY=AIza...your-key...
```

> 🔒 Your key is loaded from the environment and is **never logged, printed,
> or committed**. The sidebar also lets you paste a key directly (password-
> masked); it is used only in memory for the session.

### 4. Run the app

```bash
streamlit run app.py
# or, using the deployment entry point (identical app):
streamlit run streamlit_app.py
```

Open the printed local URL in your browser. On first run, the index is empty —
click **"Rebuild index from dataset"** in the sidebar to embed and index the
sample policies (this makes a small number of embedding API calls).

---

## 🔑 API configuration

- **Where to set the key:** the `GEMINI_API_KEY` environment variable (via
  `.env`) **or** the sidebar input. The sidebar input takes priority for the
  current session.
- **Password masking:** the sidebar input uses `type="password"` so the key
  is hidden as you type.
- **Never hardcode keys** and **never commit `.env`** — it is listed in
  `.gitignore`.
- **Streamlit Community Cloud secrets:** set `GEMINI_API_KEY` as a Secret in
  the app's settings. `python-dotenv` loads it automatically; `load_dotenv()`
  does not override an already-present environment variable, so the Secret
  wins.
- **Error handling:** missing or invalid keys, rate limits, and malformed
  API responses are caught and shown as clear messages. Embedding responses
  are validated (count and dimensions) before being stored.

### What text is sent to Gemini?

- **Embedding requests:** the policy text (title + category + content
  combined) when indexing, and your question when searching. Only the text
  is sent; the API key identifies your account, it is not part of the
  content.
- **Generation requests:** your question plus the retrieved policy excerpts.
  No other data is sent.

---

## 🐙 GitHub setup

1. Create a new (empty) repository on GitHub.
2. Initialise Git and push:

   ```bash
   git init
   git add .
   git commit -m "Initial commit: PolicyFinder"
   git branch -M main
   git remote add origin https://github.com/<your-username>/PolicyFinder.git
   git push -u origin main
   ```

3. Confirm `.env` and `chroma_db/` are **not** being tracked:

   ```bash
   git status
   git ls-files | grep -E "^(.env|chroma_db/)"   # should print nothing
   ```

---

## ☁️ Streamlit Community Cloud deployment

The project ships with **`streamlit_app.py`**, the conventional entry-point
file that Streamlit Community Cloud looks for. It simply delegates to
`app.py`, so all application logic stays in one place and deployment needs no
extra configuration.

1. **Push** the repo to GitHub (see above).
2. Go to **[Streamlit Community Cloud](https://cloud.streamlit.io/)** and click
   **New app**.
3. Connect your GitHub repository. The platform will auto-detect
   **`streamlit_app.py`** as the entry-point file (or select it manually) on
   the `main` branch.
4. **Set the secret:** in the app's **Secrets** settings, add:

   ```
   GEMINI_API_KEY=AIza...your-key...
   ```

5. **Deploy.** Streamlit will run `streamlit run app.py`.

**Deployment notes:**

- Because the cloud instance is ephemeral, **do not rely on local ChromaDB
  persistence**. PolicyFinder rebuilds the index from `data/policies.json`
  automatically (on first search, or via the **"Rebuild index from dataset"**
  button).
- The rebuild makes a handful of embedding API calls; Gemini's free tier is
  sufficient for a 24-policy demo dataset.
- **No paid infrastructure** is required.

---

## 🧪 Tests

Tests are split into **offline unit tests** (no credentials) and **live API
tests** (skipped unless `GEMINI_API_KEY` is set).

```bash
# Run the offline suite
python -m pytest tests/ -q

# Run everything including live API tests (requires a real key)
GEMINI_API_KEY=AIza... python -m pytest tests/ -q
```

Covered checks:

- policy loading and dataset integrity,
- embedding generation, caching, and response validation,
- vector insertion, duplicate prevention,
- semantic search and similarity ranking,
- exact keyword search,
- policy-ID lookup,
- empty search results,
- missing / invalid API keys,
- invalid API responses,
- index rebuilding,
- answer generation (with a fake client),
- application startup / module import.

> The **live** tests (`TestLiveApi`) make real Gemini requests and are only
> run when a valid `GEMINI_API_KEY` is present. No live API success is
> claimed without an actual key and real requests.

---

## ⚠️ Known limitations

- **Fictional data** — all policies are invented for demonstration.
- **Ephemeral storage** — ChromaDB on Streamlit Community Cloud may not
  persist across restarts; the index must be rebuilt from the JSON dataset.
- **API dependency** — search and answers require a working Gemini API key and
  incur API usage; rate limits can temporarily block requests.
- **Embedding cache is in-memory** — cached embeddings are cleared when the
  process restarts (re-indexing re-embeds, which is expected).
- **`google-generativeai` deprecation** — Google has begun deprecating the
  `google-generativeai` package in favour of `google-genai`. The code is
  structured so the client is injectable; switching to the newer SDK is a
  contained change in `embedding_service.py` and `answer_service.py`.
- **Small dataset** — the 24 sample policies keep the demo light; real usage
  would scale to hundreds or thousands.

---

## 🔭 Future improvements

- Migrate from `google-generativeai` to the newer `google-genai` SDK.
- Add an admin UI to add/edit/delete policies through the interface.
- Persist embeddings alongside the JSON so rebuilds are faster.
- Add a hybrid search mode (semantic + keyword combined with re-ranking).
- Add loading indicators and streaming answers for better UX.
- Support multiple embedding models with automatic dimension handling.
- Add unit tests for more edge cases and CI workflows on GitHub.

---

## 📄 License

Provided as a demonstration project. The fictional policies do not constitute
any real policy or legal advice.
