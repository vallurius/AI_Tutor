# EduMind AI — Adaptive Learning Tutor (Phases 1–3)

**EduMind AI** is a local-first, privacy-conscious Adaptive Learning Tutor built with Python, Streamlit, SQLite, local `sentence-transformers` embeddings, local RapidOCR, ChromaDB, SymPy, Plotly, LangChain, and Groq.

- **Phase 1**: Multi-student profile management, guided onboarding, local PDF/DOCX/TXT/image upload & extraction (plus local RapidOCR), SHA-256 deduplication, student-isolated Study Material Library, and Student Dashboard.
- **Phase 2**: Local document chunking & `sentence-transformers/all-MiniLM-L6-v2` embeddings, persistent ChromaDB vector storage with strict student isolation, reusable RAG retrieval, consent-gated Groq AI Curriculum Analysis with Pydantic validation & batch checkpointing, interactive Plotly Learning Roadmap, and Curriculum Review/Editing.
- **Phase 3**: Curriculum-grounded **Diagnostic Assessment & Practice Quiz** engine with RAG question generation, Pydantic + SymPy validation, programmatic Plotly math/inequality/number-line graphs, distraction-free single-question UI with pause/resume & persistence, deterministic SymPy + rubric hybrid grading, batched mistake analysis, preliminary topic mastery scoring (3+ independent questions minimum), visual Results Dashboard, Review My Mistakes, prioritized prerequisite-first recommendations, Assessment History comparison, and extended Developer Diagnostics.

---

## Python & Dependency Compatibility

- **Python**: **3.9.6+** (or **Python 3.10–3.12**, recommended)
- **SQLite requirement (ChromaDB)**: ChromaDB requires `sqlite3 >= 3.35.0`.
  - Check your Python's SQLite version:
    ```bash
    python3 -c "import sqlite3; print(sqlite3.sqlite_version)"
    ```
  - On macOS x86_64, older Homebrew Python 3.9.1 bundles SQLite `3.34.0`, whereas macOS system `/usr/bin/python3` (Python 3.9.6) bundles SQLite `3.43.2`. Using `/usr/bin/python3` or upgrading to Python 3.10+ avoids ChromaDB SQLite errors.
- **Prebuilt Wheel Pins**: `requirements.txt` pins `numpy>=1.24.0,<2.0.0` (required for PyTorch 2.2.2 compatibility on macOS x86_64) and `bcrypt>=4.0.0,<5.0.0` (avoids needing a Rust compiler for ChromaDB dependencies).

---

## Project Structure

```text
.
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── database/
│   ├── __init__.py
│   └── db_manager.py              # SQLite + non-destructive Phase 2 migrations
├── models/
│   ├── __init__.py
│   └── curriculum_models.py       # Pydantic v2 schemas & stable IDs
├── prompts/
│   ├── __init__.py
│   └── curriculum_prompts.py      # Prompt-injection-resistant curriculum prompts
├── services/
│   ├── __init__.py
│   ├── student_service.py
│   ├── document_processor.py
│   ├── document_service.py
│   ├── llm_service.py             # Reusable Groq + LangChain + cache + backoff
│   ├── chunking_service.py        # LangChain RecursiveCharacterTextSplitter
│   ├── embedding_service.py       # Local all-MiniLM-L6-v2 batched embeddings
│   ├── vector_store_service.py    # Persistent ChromaDB with student isolation
│   ├── indexing_service.py        # Orchestrates chunk -> embed -> ChromaDB
│   ├── retrieval_service.py       # Student-isolated RAG retrieval + citations
│   └── curriculum_service.py      # Batched AI curriculum analysis & edit preservation
├── views/
│   ├── ui_components.py
│   ├── onboarding.py
│   ├── dashboard.py
│   ├── student_profile.py
│   ├── upload_materials.py
│   ├── material_library.py
│   ├── processing_status.py       # Guided Index Materials & Analyze Curriculum hub
│   ├── curriculum_dashboard.py    # Summary metrics, Plotly roadmap, unit/topic explorer
│   ├── curriculum_review.py       # Manual editing, reordering, syllabus exclusions
│   └── developer_tools.py         # Collapsible developer-only RAG inspector
├── utils/
│   ├── validators.py
│   └── file_utils.py
├── assets/
│   └── styles.css
├── storage/
│   ├── uploads/
│   ├── extracted/
│   └── vector_db/                 # Persistent ChromaDB directory
└── tests/
```

---

## Environment Configuration

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Required / configurable variables:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | Primary LLM provider (`groq` or `openai`; Groq remains default when configured) |
| `LLM_ENABLE_OPENAI_FALLBACK` | `false` | Set `true` to automatically fall back to OpenAI when Groq hits rate limits |
| `LLM_DAILY_SPEND_LIMIT_USD` | `0.50` | Hard daily estimated spend limit enforced before live API calls |
| `LLM_MAX_OUTPUT_TOKENS` | `2048` | Maximum output tokens per LLM completion |
| `GROQ_API_KEY` | *(optional if using OpenAI)* | Groq API key loaded from `.env` (never shown in UI/logs) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Configurable Groq LLM model (e.g., `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| `OPENAI_API_KEY` | *(optional if using Groq)* | OpenAI API key loaded from `.env` (never shown in UI/logs) |
| `OPENAI_MODEL` | `gpt-5.4-mini` | Configurable OpenAI LLM model |
| `GROQ_TEMPERATURE` | `0.1` | Low temperature for structured curriculum accuracy |
| `GROQ_TIMEOUT_SECONDS` | `45` | Request timeout per Groq call |
| `GROQ_MAX_RETRIES` | `3` | Bounded exponential backoff retries on transient/rate-limit errors |
| `GROQ_MAX_REQUESTS_PER_ANALYSIS` | `12` | Request budget cap per curriculum analysis run |
| `GROQ_MAX_INPUT_CHARS_PER_BATCH` | `14000` | Character budget per analysis batch |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local HuggingFace embedding model (no paid API) |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for local embedding generation |
| `CHUNK_SIZE` | `1000` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `VECTOR_DB_PATH` | `storage/vector_db` | Persistent ChromaDB directory |
| `DATABASE_PATH` | `storage/edumind.db` | Local SQLite database file |
| `QUESTION_BATCH_SIZE` | `5` | Questions generated per Groq batch |
| `NUMERICAL_TOLERANCE` | `0.001` | Relative/absolute tolerance for SymPy numerical grading |
| `MASTERY_MIN_QUESTIONS` | `3` | Minimum independent questions per topic before assigning mastery band |

---

## Installation & Running

1. **Create and activate a virtual environment** (using Python with SQLite >= 3.35.0):

   ```bash
   /usr/bin/python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Launch EduMind AI**:

   ```bash
   streamlit run app.py
   ```

4. **Run the automated test suite** (uses mocked LLM responses & fast offline test embeddings — consumes zero Groq API quota):

   ```bash
   pytest -v
   ```

---

## Guided Workflow (Phase 2)

`Student Profile → Upload Materials → Index Materials → Analyze Curriculum → Review Curriculum → Diagnostic Assessment (Coming Soon — Phase 3)`

- **Local Embeddings First**: Clicking **Index Materials** chunks documents and computes `all-MiniLM-L6-v2` embeddings locally into `storage/vector_db/`.
- **Explicit Consent Before Groq**: A parent or authorized user must explicitly grant consent before study material excerpts are sent to Groq. Student names and school names are never sent to the LLM.
- **No Auto-LLM Calls on Rerender**: Groq API calls only execute when the user explicitly clicks **Generate / Update / Retry / Regenerate Curriculum**.
- **Developer RAG Inspector**: Collapsed by default under **Developer Tools** in the sidebar to inspect chunks, citations, scores, and student isolation without cluttering the student dashboard.
