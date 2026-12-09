# AI-Powered Customer Support Chatbot Using NLP and Generative AI

A full-stack, production-style AI Customer Support Chatbot built with **Python**, **FastAPI**, **Streamlit**, **NLTK**, **spaCy**, **Scikit-learn**, **Sentence Transformers**, **FAISS**, **SQLAlchemy** (SQLite / PostgreSQL), and **Plotly**.

> **Sample Knowledge Base Notice:** The documents in `data/knowledge_base/` belong to **NovaMart**, a fictional demo e-commerce store created for demonstrating this system. They are **sample policies** and not actual binding business policies.

---

## Key Capabilities (All 9 Modules)

1. **Customer Chat Interface (`frontend/app.py`)**: Modern chat UI with suggested quick questions, chat bubbles, timestamps, loading spinners, source citation expanders, conversation history switcher, and new/clear chat controls.
2. **NLP Text Processing (`src/preprocessing.py`)**: HTML/URL cleaning, contraction expansion, negation preservation, NLTK sentence/word tokenization, spaCy (`en_core_web_sm`) lemmatization & entity extraction, keyword extraction, and word + character-ngram TF-IDF vectorization.
3. **Intent Classification (`src/intent_classifier.py`)**: Trains and compares Logistic Regression, Multinomial Naive Bayes, and Calibrated LinearSVC across 10 customer support intents (`greeting`, `order_tracking`, `refund_request`, `product_information`, `payment_issues`, `delivery_issues`, `account_support`, `complaint`, `cancellation`, `general_questions`).
4. **RAG & Document Ingestion (`src/document_loader.py`, `src/rag_pipeline.py`)**: Validates and extracts `.pdf`, `.txt`, and `.docx` files, splits text into overlapping chunks, encodes with `sentence-transformers/all-MiniLM-L6-v2`, indexes in FAISS (`IndexFlatIP`), and generates grounded answers via OpenAI-compatible API (or deterministic local extractive mode when no API key is configured). Refuses out-of-scope queries instead of hallucinating.
5. **Conversation Memory (`src/chatbot.py`, `src/database.py`)**: Persists users, conversations, and messages, passes bounded conversation history to the generator, and lets customers switch or start new threads.
6. **Human Agent Escalation (`src/ticket_management.py`)**: Detects unresolved queries, complaints, or explicit requests for human support; collects a structured support request; generates a unique ticket ID (`TKT-YYYYMMDD-XXXXXX`); stores it in the database; and displays status (`open`, `in_progress`, `resolved`, `closed`) without pretending an external live agent was contacted.
7. **Database Management (`src/database.py`)**: SQLAlchemy ORM schema with primary keys, foreign keys, indexes, relationships, and CRUD helpers across 6 tables: `users`, `conversations`, `messages`, `knowledge_documents`, `support_tickets`, and `feedback`. Supports SQLite locally and PostgreSQL in production.
8. **Admin Analytics Dashboard (`frontend/admin_dashboard.py`)**: Passcode-gated portal featuring KPI cards, interactive Plotly charts (intent distribution, daily/monthly usage, feedback CSAT, ticket breakdowns), FAQ & unresolved query tables, ticket status management, live document upload, and model evaluation metrics + confusion matrix.
9. **Customer Feedback**: Inline positive (`👍`) and negative (`👎`) feedback buttons with optional comments saved per assistant message and analyzed in CSAT metrics.

---

## Project Architecture

```text
ai-customer-support-chatbot/
├── backend/
│   ├── __init__.py
│   └── main.py                  # FastAPI REST API + slowapi rate limiting
├── data/
│   ├── intents.json             # 500 labeled utterances across 10 intents
│   └── knowledge_base/          # Sample NovaMart company/policy documents
├── embeddings/                  # Persisted FAISS vector index & metadata
├── frontend/
│   ├── __init__.py
│   ├── api_client.py            # FastAPI HTTP client (with embedded engine fallback)
│   ├── app.py                   # Streamlit Customer Chat + Navigation
│   └── admin_dashboard.py       # Streamlit + Plotly Admin Dashboard
├── models/                      # Saved joblib model, evaluation JSONs & confusion matrix PNG
├── scripts/
│   └── evaluate_system.py       # Real model training, evaluation & RAG benchmark
├── src/
│   ├── __init__.py
│   ├── chatbot.py               # End-to-end orchestrator
│   ├── config.py                # Environment-based configuration
│   ├── database.py              # SQLAlchemy schema, indexes & analytics queries
│   ├── document_loader.py       # Secure PDF/TXT/DOCX validation & chunking
│   ├── intent_classifier.py     # TF-IDF + LR / NB / Calibrated LinearSVC trainer
│   ├── preprocessing.py         # NLTK + spaCy NLP pipeline
│   ├── rag_pipeline.py          # SentenceTransformer + FAISS + OpenAI/extractive RAG
│   └── ticket_management.py     # Escalation rules & ticket CRUD
├── tests/
│   └── test_chatbot_suite.py    # Unit & FastAPI integration test suite
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── README.md
```

---

## Observed Model & RAG Evaluation Results

All metrics below were measured directly by running `python scripts/evaluate_system.py` on the `data/intents.json` dataset (500 total samples: 400 train / 100 stratified test across 10 classes) and the 12-query RAG benchmark (`models/evaluation_report.json` and `models/rag_evaluation_report.json`).

### Intent Classification (5-Fold CV + Stratified 20% Test Split)

| Model | 5-Fold CV F1 (Macro) | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test F1 (Macro) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (Calibrated LinearSVC)** *(Best)* | `0.8316 ± 0.0271` | `0.8800` | `0.8947` | `0.8800` | `0.8833` |
| Logistic Regression | `0.8338 ± 0.0278` | `0.8700` | `0.8847` | `0.8700` | `0.8735` |
| Multinomial Naive Bayes | `0.7658 ± 0.0419` | `0.8600` | `0.8766` | `0.8600` | `0.8593` |

![Intent Classification Confusion Matrix](models/confusion_matrix.png)

### RAG & End-to-End Benchmark (Local Extractive Mode, FAISS + `all-MiniLM-L6-v2`)

- **Indexed Chunks:** `32` chunks across 5 sample knowledge documents
- **Retrieval Hit@4 (10 in-domain queries):** `1.0000` (10/10)
- **Grounding & Out-of-Scope Refusal Accuracy (12 queries):** `1.0000` (12/12)
- **Mean End-to-End Latency:** `95.17 ms` (`p95 = 139.82 ms`)

---

## Running Locally

### 1. Create a Python 3.11 Virtual Environment & Install Dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
python -m spacy download en_core_web_sm
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` to set:
- `OPENAI_API_KEY` (optional — if omitted, the chatbot runs in grounded local extractive RAG mode using FAISS + `all-MiniLM-L6-v2`)
- `ADMIN_PASSCODE` (default in `.env.example`: `admin123` — change before deploying)
- `ADMIN_API_KEY` (protects admin mutation endpoints when changed from the placeholder)
- `DATABASE_URL` (defaults to `sqlite:///./data/support_chatbot.db`; set a PostgreSQL URL for production)

### 3. Train, Evaluate & Run Tests

```powershell
python scripts/evaluate_system.py
pytest -v
```

### 4. Start the FastAPI Backend and Streamlit Frontend

Terminal 1 (FastAPI backend on port `8000`):

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit Customer Chat & Admin Portal on port `8501`):

```powershell
streamlit run frontend/app.py --server.port 8501
```

You can also run the Admin Dashboard standalone if preferred:

```powershell
streamlit run frontend/admin_dashboard.py --server.port 8502
```

---

## Security Highlights

- API keys (`OPENAI_API_KEY`, `ADMIN_API_KEY`) and `ADMIN_PASSCODE` are loaded from environment variables and never hardcoded in frontend source files.
- Uploaded knowledge base files are sanitized against path traversal, restricted by extension (`.pdf`, `.txt`, `.docx`), size-capped (`MAX_UPLOAD_SIZE_MB`), and verified by file signature.
- Chat and ticket endpoints apply `slowapi` rate limiting and Pydantic input validation.

---

## Deployment Guide

### Option A: Docker Compose (Backend + Frontend)

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, DATABASE_URL (PostgreSQL), ADMIN_PASSCODE, ADMIN_API_KEY
docker compose up --build -d
```

### Option B: Separate Cloud Hosting (Render + Streamlit Community Cloud)

1. **Push to GitHub**:
   ```bash
   git add .
   git commit -m "Initial commit: AI Customer Support Chatbot"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. **Backend on Render**: Connect the GitHub repo using `render.yaml`, provision a managed PostgreSQL instance (`DATABASE_URL`), and configure `OPENAI_API_KEY`, `ADMIN_API_KEY`, and `ADMIN_PASSCODE` in Render Environment Variables.
3. **Frontend on Streamlit Community Cloud**:
   - Point Streamlit Cloud to `frontend/app.py`.
   - Set `BACKEND_URL` in Streamlit Secrets/Environment to your Render FastAPI URL (or omit/set `FORCE_LOCAL_ENGINE=true` to run the embedded Python engine directly inside Streamlit Cloud).
   - Set `ADMIN_PASSCODE` and `OPENAI_API_KEY` (if using embedded mode) in Streamlit Secrets.
