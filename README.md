# AI PDF Question Answering System

**Live Demo (Frontend on Vercel):** https://ai-pdf-question-answering-system.vercel.app  
**Live Backend API (FastAPI on Render):** https://ai-pdf-question-answering-system.onrender.com/api/health

A production-ready, full-stack **AI PDF Question Answering System** featuring a sleek **Midnight Dark Slate & Crisp Silver** React interface, a **FastAPI** backend, **PyMuPDF** page-numbered extraction, **Gemini Embeddings**, **FAISS** cosine similarity search, and **SQLite** persistence for both uploaded PDFs and saved study chat sessions.

---

## Architecture

```text
React + Vite Frontend (frontend/)
  │  Dev:  http://localhost:5173  (Vite proxies /api/* -> 127.0.0.1:8000)
  │  Prod: Vercel (VITE_API_URL -> Render backend URL)
  ▼
FastAPI Backend (app/main.py, port 8000 via run.ps1)
  ├── pdf_reader.py       → PyMuPDF extraction, page numbering, invalid/scanned/encrypted checks
  ├── text_processor.py   → Cleaning + word-safe overlapping chunks with page metadata
  ├── embeddings.py       → Gemini / OpenAI embeddings, LRU cache, dimension checks, key redaction
  ├── vector_store.py     → FAISS IndexFlatIP cosine search + doc_ids filter + BM25 fallback
  ├── ai_assistant.py     → Dual modes (PDF-Only & AI Knowledge), retry on 503/timeout, concise answers
  ├── document_store.py   → SQLite + disk PDFs + persisted FAISS index (survives restarts)
  └── chat_history.py     → SQLite multi-session study chat history (survives restarts)
```

---

## Features

- **Multi-Page PDF Upload & Validation** — Real-time upload progress bar, page-by-page extraction with **PyMuPDF**, blank/scanned page warnings, and safe rejection of empty, corrupted, non-PDF, and password-protected files.
- **Per-PDF Targeting** — Select one PDF, multiple PDFs, or **All PDFs** using sidebar checkboxes or the `Asking in:` dropdown. Every message shows which PDF(s) were used.
- **Semantic Embeddings & FAISS Search** — Generates compatible vector embeddings via **Gemini Embedding API** (`gemini-embedding-001`), caches vectors, and runs fast cosine similarity search in `faiss.IndexFlatIP` with automatic BM25 keyword fallback.
- **Two Smart Answering Modes**:
  - **PDF-Only Mode** *(default)* — Answers concisely and strictly from uploaded PDFs with inline `[1, p. 2]` citations and refuses to invent facts when information is missing.
  - **AI Knowledge Mode** — Checks the PDF **first** (quoting relevant facts or exam questions with page numbers), then solves MCQs or adds general knowledge clearly labeled **`AI-generated answer — not verified from the uploaded PDF.`** Also answers directly when no PDF is uploaded.
- **Persistent Storage Across Restarts** — Uploaded PDFs (`data/uploads/`), extracted text/chunks/vectors (`data/documents.db`), FAISS index (`data/faiss.index`), and saved study chat sessions (`data/chat_history.db`) all reload automatically on startup.
- **Warm Editorial "Paper & Ink" Responsive UI** — Clean typography (`Fraunces` + `Plus Jakarta Sans`), architectural mesh backdrop, slide-out mobile drawer, copy-answer button, and extracted-text preview modal—verified from `345px` to `1366px`.
- **API Key Security** — Keys stay strictly in `.env` (excluded from Git via `.gitignore`), travel only in HTTP headers, and are automatically redacted from error messages.

---

## Technologies Used

| Layer | Technologies |
|-------|--------------|
| **Frontend** | React 18, Vite 6, HTML5, CSS3, JavaScript (ES Modules) |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| **PDF Extraction** | PyMuPDF (`pymupdf`) |
| **Text Processing** | Pure Python cleaning & overlapping chunker |
| **Embeddings & AI** | Google Gemini API (`gemini-embedding-001`, `gemini-flash-lite-latest`), optional OpenAI |
| **Vector Database** | FAISS (`faiss-cpu`), NumPy, BM25 keyword fallback |
| **Persistence** | SQLite (`documents.db`, `chat_history.db`) + local disk (`uploads/`, `faiss.index`) |
| **Deployment** | Render (FastAPI backend), Vercel (React frontend) |

---

## Screenshots

### Desktop View
![Desktop View](docs/screenshots/desktop.png)

### Mobile View (375px)
<img src="docs/screenshots/mobile.png" alt="Mobile View" width="320" />

---

## Project Structure

```text
app/
  main.py              # Unified FastAPI backend (port 8000, CORS, all REST endpoints)
  config.py            # Settings loader (preserved)
pdf_reader.py          # PyMuPDF page-by-page extraction & validation
text_processor.py      # Text cleaning & overlapping chunking with page metadata
embeddings.py          # Gemini/OpenAI embedding client, LRU cache & key redaction
vector_store.py        # FAISS cosine similarity search + doc_ids filter + BM25 fallback
ai_assistant.py        # Dual-mode Q&A (PDF-Only & AI Knowledge), retries, concise answers
document_store.py      # SQLite + disk PDF & FAISS index persistence
chat_history.py        # SQLite multi-session chat history
run.ps1                # Starts FastAPI backend on http://127.0.0.1:8000
render.yaml            # Render deployment blueprint (backend)
Procfile               # Process start command for cloud hosts
requirements.txt       # Python dependencies
.env.example           # Backend environment template
.gitignore             # Excludes .env, .venv/, node_modules/, dist/, data/, *.db, *.index
frontend/
  package.json
  vite.config.js       # Proxies /api/* -> http://127.0.0.1:8000 during local dev
  vercel.json          # SPA rewrite config for Vercel deployment
  .env.example         # Frontend VITE_API_URL template
  index.html
  src/
    api.js             # API client (supports VITE_API_URL + XHR upload progress)
    App.jsx            # Paper & Ink React UI
    styles.css         # Responsive editorial styles & animations
    main.jsx
test_embeddings.py     # Unit tests for embeddings.py
test_vector_store.py   # Unit tests for vector_store.py (FAISS + doc_ids filter)
test_ai_assistant.py   # Unit tests for ai_assistant.py (dual modes + error handling)
test_fastapi_app.py    # End-to-end tests for FastAPI backend + persistence + CORS
```

*(Legacy/alternative entrypoints `api.py` (Flask), `app.py` (Streamlit), and `static/` are preserved without deletion.)*

---

## Local Installation & Running

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** (includes `npm`)
- A **Google Gemini API key** (from [Google AI Studio](https://aistudio.google.com/apikey))

### 1. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Add your key inside `.env`:
```env
LLM_PROVIDER=auto
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_CHAT_MODEL=gemini-flash-lite-latest
GEMINI_EMBED_MODEL=gemini-embedding-001
ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

### 2. Start the FastAPI Backend (Terminal 1)
```powershell
.\run.ps1
```
Backend runs locally at `http://127.0.0.1:8000` (interactive API docs at `http://127.0.0.1:8000/docs`).

### 3. Start the React Frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:5173` (or `http://localhost:5173`) in your browser.

> **Note:** These are **local-only** addresses — they only work on your own computer while both terminals are running, never as public links from GitHub. See the [Deployment Guide (Render + Vercel)](#deployment-guide-render--vercel) below to get public `https://` URLs.

---

## Running Tests & Production Build

```powershell
# Backend unit + FastAPI E2E tests (offline, mocked HTTP)
.\.venv\Scripts\python.exe -m unittest test_embeddings test_vector_store test_ai_assistant test_fastapi_app -v

# Frontend production build
cd frontend
npm run build
```

---

## Deployment Guide (Render + Vercel)

> **Why localhost links don't work on GitHub:** GitHub only hosts source code. `http://localhost:5173` and `http://127.0.0.1:8000` only work on a local machine running the servers. Deploy below to get a public URL!

### 1. Deploy FastAPI Backend on **Render**
1. Push your repository to GitHub (confirm `.env` is **not** committed via `git check-ignore -v .env`).
2. Go to [render.com](https://render.com) → **New** → **Blueprint** (or **Web Service**) and connect your GitHub repo.
3. Render reads `render.yaml` automatically:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check:** `/api/health`
4. Add environment variables in the Render dashboard (**never** in Git):
   - `GEMINI_API_KEY` = your real Gemini API key
   - `ALLOWED_ORIGINS` = `https://your-app.vercel.app` (update after deploying Vercel)
5. Live backend URL: `https://ai-pdf-question-answering-system.onrender.com` (health check: `https://ai-pdf-question-answering-system.onrender.com/api/health`).

### 2. Deploy React Frontend on **Vercel**
1. Go to [vercel.com](https://vercel.com) → **Add New Project** → import the same GitHub repo.
2. Set **Root Directory** to `frontend` (Framework Preset: **Vite**).
3. Add Environment Variable:
   - `VITE_API_URL` = `https://ai-pdf-question-answering-system.onrender.com`
4. Click **Deploy**.
5. Copy your live Vercel URL and add it to `ALLOWED_ORIGINS` on Render, then redeploy Render once.

### Persistent Storage Limitations in the Cloud
- **Local computer:** SQLite databases (`data/documents.db`, `data/chat_history.db`), uploaded PDFs (`data/uploads/`), and `data/faiss.index` persist permanently on disk across restarts.
- **Render Free Tier:** Uses an **ephemeral filesystem**—uploaded PDFs, FAISS files, and SQLite databases reset whenever the free service restarts, redeploys, or spins down from inactivity.
- **Production upgrade options:** Attach a **Render Persistent Disk** mounted at `/opt/render/project/src/data` (paid starter plan), or migrate SQLite → **PostgreSQL (`pgvector`)** / **Supabase** and PDF files → **S3 / Cloudflare R2**.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check, active provider, FAISS status, doc/chunk/session counts |
| `GET` | `/api/documents` | List uploaded PDFs |
| `GET` | `/api/documents/{id}` | Retrieve extracted page-numbered text |
| `GET` | `/api/documents/{id}/file` | Stream stored PDF inline |
| `POST` | `/api/upload` | Upload & index one or more PDFs |
| `DELETE` | `/api/documents/{id}` | Delete a PDF, chunks, and refresh FAISS index |
| `GET` | `/api/sessions` | List saved chat sessions |
| `POST` | `/api/sessions` | Create a new study chat session |
| `GET` | `/api/sessions/{id}` | Load a saved session's messages |
| `DELETE` | `/api/sessions/{id}` | Delete a saved chat session |
| `GET` | `/api/messages` | Fetch messages for active or requested session |
| `POST` | `/api/ask` | Ask a question (`mode`, `provider`, `top_k`, `doc_ids`, `session_id`) |
| `POST` | `/api/clear` | Clear active PDFs, FAISS index, and active session messages |
