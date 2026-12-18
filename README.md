# Employee Knowledge Assistant

A Retrieval-Augmented Generation (RAG) chat app that answers employee questions from your company documents (policies, FAQs, etc.) with citations.

# Demo Recording


https://github.com/user-attachments/assets/288d2c18-bec4-47d3-a9bf-2d511742fb3c


## Features
- **Hybrid search**: ChromaDB vector search + BM25 keyword search, merged with Reciprocal Rank Fusion (RRF)
- **LLM reranking** of candidates, with a relevance threshold to filter out irrelevant results
- **Conversational memory**: follow-up questions are condensed into standalone queries
- **Grounded answers with source citations**
- **Streamlit chat UI** with saved chat history

## Prerequisites
- Python 3.10+ (developed on 3.11)
- An OpenAI API key

## Setup

1. **Create and activate a virtual environment**
   ```bash
   cd CAPSTONE-PROJECT
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**: create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your-openai-api-key
   # Optional overrides
   LLM_MODEL=gpt-4o-mini
   EMBED_MODEL=text-embedding-3-small
   ```
   > Never commit `.env` or hard-code API keys in source files.

4. **Add documents**: place `.pdf`, `.txt`, or `.md` files in `documents/` (sample company docs are included).

5. **Ingest documents** (load, chunk, embed, store in ChromaDB)
   ```bash
   python3 ingest.py
   ```

6. **Run the app**
   ```bash
   streamlit run app.py
   ```
   Open the URL shown in the terminal (usually http://localhost:8501).

## Usage
- Type a question, e.g. *"How many days of annual leave do I get?"*
- Ask follow-ups, e.g. *"What about sick leave?"*; memory resolves the context.
- Check the sources shown with each answer to see which documents were used.
- If nothing relevant is found, the assistant says it cannot answer from the documents.

### Updating documents
Add, edit, or remove files in `documents/`, then re-run `python3 ingest.py`.

## Project Structure
| File / Folder | Purpose |
|---|---|
| `app.py` | Streamlit chat UI |
| `assistant.py` | Memory (question condensing), grounded prompt, sources |
| `retrieval.py` | Vector + BM25, RRF, rerank |
| `ingest.py` | Load, chunk, embed, store documents |
| `history_store.py` | Persists chat history to `chat_history/` |
| `openai_client.py` | OpenAI client helper |
| `config.py` | Paths, models, and tuning parameters |
| `documents/` | Source knowledge base |
| `chroma_db/` | Generated vector store |

## Configuration
Tunable in `config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 150 | Chunking parameters |
| `CANDIDATES_K` | 10 | Candidates per retriever |
| `FINAL_K` | 4 | Chunks kept after reranking |
| `MIN_RERANK_SCORE` | 3.0 | Minimum relevance (0-10) |
| `MEMORY_TURNS` | 6 | Conversation turns remembered |

## Troubleshooting
- **Authentication / API key error**: check `OPENAI_API_KEY` in `.env`.
- **Empty or outdated answers**: re-run `python3 ingest.py`.
- **Module not found**: activate the venv and re-run `pip install -r requirements.txt`.
- **Reset the index**: delete `chroma_db/` and re-ingest.
