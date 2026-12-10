# EduMind AI — Adaptive Learning Tutor (Phase 1)

**EduMind AI** is a local-first, student-friendly Adaptive Learning Tutor built with Python, Streamlit, and SQLite.  
Phase 1 establishes multi-student profile management, guided onboarding, local curriculum material ingestion with page-preserving text extraction, a student-isolated Study Material Library, and a personalized Student Dashboard — designed cleanly for future Groq, RAG, and LangGraph phases.

---

## Features Implemented in Phase 1

- **Multi-Student Profile Management**: Create, select, edit, and delete profiles for multiple students (Grade 1–12), including subjects, optional school & curriculum, learning preferences, preferred difficulty level, daily study & break durations, and learning goals.
- **Guided 5-Step Onboarding**: Step-by-step setup with progress stepper, validation, Next/Back controls, review screen, and automatic navigation to the dashboard. Returning students can jump straight to their dashboard without repeating onboarding.
- **Study Material Upload & Processing**:
  - Supports **PDF, DOCX, TXT, PNG, JPG, JPEG**.
  - Extracts text locally via **PyMuPDF** (PDF), **python-docx** (DOCX paragraphs & tables), and UTF-8/fallback text decoding (TXT), preserving page numbers wherever possible.
  - Detects duplicate uploads per student via **SHA-256 content hashing**.
  - Handles corrupted and password-protected files gracefully without exposing technical stack traces.
  - Automatically identifies **scanned PDFs and images** requiring OCR, preserves the original file, and marks them as `Pending OCR`.
  - Saves structured page-level JSON payloads in `storage/extracted/` ready for future chunking, embeddings, and RAG.
- **Student-Isolated Study Material Library**: Search by filename, filter by subject, unit/chapter, material type, and processing status; preview extracted text page-by-page; edit metadata; download original files safely; and delete with confirmation.
- **Personalized Student Dashboard**: Welcome banner, summary cards, per-subject material cards, quick navigation, and a clearly labeled **Coming Soon** roadmap for Phases 2–4.
- **Privacy & Security First**: All data stays local in SQLite (`storage/edumind.db`) and isolated per-student storage directories. No unnecessary personal details (no DOB, address, or contact info) and zero external AI calls in Phase 1.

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
│   └── db_manager.py
├── services/
│   ├── __init__.py
│   ├── student_service.py
│   ├── document_service.py
│   └── document_processor.py
├── views/
│   ├── __init__.py
│   ├── ui_components.py
│   ├── onboarding.py
│   ├── dashboard.py
│   ├── student_profile.py
│   ├── upload_materials.py
│   └── material_library.py
├── utils/
│   ├── __init__.py
│   ├── validators.py
│   └── file_utils.py
├── assets/
│   └── styles.css
├── storage/
│   ├── uploads/
│   └── extracted/
└── tests/
    ├── test_student_service.py
    ├── test_validators_and_files.py
    ├── test_document_processor.py
    └── test_document_service_and_db.py
```

---

## Requirements

- Python **3.9 or higher**
- `pip` (or `uv`)

---

## Installation & Setup

1. **Create and activate a virtual environment** (recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   # .venv\Scripts\activate    # Windows
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Optional environment configuration**:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` if you want to customize storage paths or `MAX_UPLOAD_SIZE_MB`.

---

## Running the Application

Start EduMind AI with Streamlit:

```bash
streamlit run app.py
```

The SQLite database (`storage/edumind.db`) and storage directories (`storage/uploads/`, `storage/extracted/`) are initialized automatically on first launch.

---

## Running Tests

Run the unit test suite with `pytest`:

```bash
pytest -v
```

---

## Future Roadmap (Not Implemented in Phase 1)

- **Phase 2**: OCR pipeline for scanned PDFs/images, chunking & embeddings, vector indexing, AI Curriculum Analysis, Diagnostic Assessment.
- **Phase 3**: Groq-powered RAG AI Tutor and Adaptive Practice.
- **Phase 4**: LangGraph multi-agent Exam Preparation and Progress Tracking analytics.
