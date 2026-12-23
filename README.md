# AI PDF Question Answering System

A full-stack **AI PDF Question Answering System** that lets users upload PDF documents, extract page-numbered text, index semantic embeddings in **FAISS**, and ask questions in a modern, responsive **ChatGPT-style** web interface.

Built with a **Flask REST API** backend, **PyMuPDF**, **FAISS**, **Google Gemini / OpenAI**, and a **React + Vite** frontend.

---

## Features

- **Multi-page PDF Upload & Validation** — Extracts text page by page with **PyMuPDF**, tracks exact page numbers, flags blank/scanned pages, and safely rejects empty, corrupted, non-PDF, and password-protected files.
- **Smart Text Chunking** — Cleans extra spaces, blank lines, and broken hyphenations, then splits text into overlapping word-safe chunks while preserving page references (`text_processor.py`).
- **Semantic Embeddings + Caching** — Converts PDF chunks and user questions into compatible numeric vectors with **Google Gemini** (`gemini-embedding-001`) or **OpenAI** (`text-embedding-3-small`), with strict input/vector validation and thread-safe LRU caching (`embeddings.py`).
- **FAISS Similarity Search** — Stores L2-normalized vectors in `faiss.IndexFlatIP` for fast cosine similarity retrieval, with automatic BM25 keyword fallback when no API key is configured (`vector_store.py`).
- **Dual Answering Modes** (`ai_assistant.py`):
  - **PDF-Only Mode** *(default)* — Answers strictly from the uploaded PDF with inline `[1]` citations and source page numbers, and clearly says when the PDF lacks the requested information.
  - **AI Knowledge Mode** — Reads question papers / MCQs from your PDF and solves or explains them in simple English using AI general knowledge, always clearly labeled with **`AI-generated answer — not verified from the uploaded PDF.`**
- **Responsive ChatGPT-style UI** — Drag-and-drop upload, extracted-text preview modal, copy-answer button, chat history, provider selector, and mobile-ready layout verified from `345px` to desktop (`frontend/`).
- **API Key Security** — Keys live exclusively in `.env` (excluded from Git via `.gitignore`), are sent only in HTTP headers (never in URLs), and are automatically redacted from error messages.
- **Additional Included Interfaces** — Also preserves optional Streamlit (`app.py`) and FastAPI (`app/`) interfaces without breaking the Flask + React stack.

---

## Technologies Used

| Layer | Technologies |
|-------|-------------|
| **Frontend** | React 18, Vite 6, HTML5, CSS3, JavaScript (ES Modules) |
| **Backend API** | Python 3.10+, Flask, Flask-CORS |
| **PDF Processing** | PyMuPDF (`pymupdf`), `pypdf` |
| **Embeddings & Vector Search** | FAISS (`faiss-cpu`), NumPy, BM25 keyword fallback |
| **AI Providers** | Google Gemini API (`gemini-flash-lite-latest`, `gemini-embedding-001`), OpenAI API (optional) |
| **Testing & Tooling** | `unittest`, `httpx`, `python-dotenv`, Vite Build |

---

## Screenshots

### Desktop View
![Desktop View](docs/screenshots/desktop.png)

### Mobile View (375px)
<img src="docs/screenshots/mobile.png" alt="Mobile View" width="320" />

---

## Project Structure

```text
api.py                 # Flask REST API (default port 5001)
ai_assistant.py        # Dual-mode Q&A (PDF-Only & AI Knowledge), error handling, key redaction
vector_store.py        # FAISS cosine similarity search + BM25 fallback
embeddings.py          # Gemini/OpenAI embeddings, validation, and LRU cache
text_processor.py      # Text cleaning & overlapping chunking with page metadata
pdf_reader.py          # PyMuPDF page-by-page extraction & safe validation
app.py                 # Optional Streamlit UI reusing the same modules
requirements.txt       # Python dependencies
.env.example           # Safe template for environment variables
.gitignore             # Excludes .env, .venv/, node_modules/, dist/, data/
frontend/              # React + Vite web application
  package.json
  vite.config.js       # Proxies /api/* requests to Flask at http://127.0.0.1:5001
  index.html
  src/
    api.js             # Frontend API client helpers
    App.jsx            # Chat UI, PDF upload, mode selector, citations
    styles.css         # Responsive desktop & mobile styling
    main.jsx
test_embeddings.py     # Unit tests for embeddings.py
test_vector_store.py   # Unit tests for vector_store.py (FAISS + API compatibility)
test_ai_assistant.py   # Unit tests for ai_assistant.py (both modes + error handling)
docs/screenshots/      # Demo screenshots
```

---

## Installation Steps

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** (includes `npm`)
- A **Google Gemini API key** (or OpenAI API key) — optional for keyword mode, required for semantic search and AI-generated answers.

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd "AI-PDF Question answering system"
```

### 2. Install Python Backend Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install React Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## Environment Variable Setup

Copy `.env.example` to `.env` in the project root folder:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your API key:

```env
LLM_PROVIDER=auto
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-flash-lite-latest
GEMINI_EMBED_MODEL=gemini-embedding-001
FLASK_PORT=5001
FLASK_DEBUG=0
```

> **Security:** Never commit `.env` or share your API key. `.gitignore` excludes `.env` and `.env.*` (while keeping `.env.example` safe to commit).

---

## How to Run (Flask + React)

Open **two terminal windows**:

### Terminal 1 — Start the Flask Backend
```powershell
.\.venv\Scripts\python.exe api.py
```
The Flask REST API starts at **http://127.0.0.1:5001**.

### Terminal 2 — Start the React + Vite Frontend
```powershell
cd frontend
npm run dev
```
Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` requests to Flask on port `5001`.

### Optional: Run the Streamlit App
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Optional: Run the FastAPI App
```powershell
.\run.ps1
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Backend status, active AI provider, and document/chunk counts |
| `GET` | `/api/documents` | List uploaded PDFs |
| `GET` | `/api/documents/<id>` | Get extracted page-numbered text for a PDF |
| `POST` | `/api/upload` | Upload and index one or more PDF files |
| `DELETE` | `/api/documents/<id>` | Delete a PDF and remove its chunks from FAISS |
| `POST` | `/api/ask` | Ask a question (`mode`: `"pdf_only"` or `"ai_knowledge"`, optional `provider`, `top_k`) |
| `GET` | `/api/messages` | Fetch chat history |
| `POST` | `/api/clear` | Clear all uploaded PDFs and chat history |

---

## Running Tests & Production Build

Run all backend unit tests (offline, mocked HTTP — no API key consumed):
```powershell
.\.venv\Scripts\python.exe -m unittest test_embeddings test_vector_store test_ai_assistant -v
```

Build the React frontend for production:
```powershell
cd frontend
npm run build
```

---

## Publishing Safely to GitHub

1. Initialize Git (if not already initialized): `git init`
2. Verify `.env` is ignored: `git check-ignore -v .env`
3. Check staged files before committing: `git status`
4. Confirm `.env`, `.venv/`, `frontend/node_modules/`, and `data/` do **not** appear in `git status`.
5. Commit and push only after reviewing:
   ```bash
   git add .
   git commit -m "Initial release: AI PDF Question Answering System"
   git remote add origin <your-github-repo-url>
   git push -u origin main
   ```

---

## Notes & Troubleshooting

- **In-memory storage (Flask):** Uploaded PDFs, FAISS vectors, and chat history reset when Flask restarts.
- **Scanned PDFs:** Image-only PDFs display a helpful OCR warning because PyMuPDF extracts embedded text only.
- **Port conflict:** If port `5001` is busy, change `FLASK_PORT` in `.env` and update `target` in `frontend/vite.config.js`.
- **Gemini `503` / timeout:** Temporary high demand can affect specific Flash models; `gemini-flash-lite-latest` or `gemini-3.5-flash-lite` are reliable defaults.
