"""Load documents -> chunk -> embed -> store in ChromaDB.  Run: python ingest.py"""
import chromadb
from pypdf import PdfReader

import config
import openai_client


def load_documents(folder=config.DOCS_DIR):
    """Return list of (text, source_filename) from PDF/TXT/MD files."""
    items = []
    for path in sorted(folder.iterdir()):
        ext = path.suffix.lower()
        if ext not in config.SUPPORTED_EXT:
            continue
        if ext == ".pdf":
            text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            items.append((text, path.name))
    return items


def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Paragraph-aware splitter with overlap."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # hard-split oversized paragraphs
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            chunks.append(cur)
            cur = (cur[-overlap:] + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def ingest():
    docs = load_documents()
    if not docs:
        raise RuntimeError(f"No supported documents found in {config.DOCS_DIR}")
    texts, metas, ids = [], [], []
    for text, source in docs:
        for i, chunk in enumerate(chunk_text(text)):
            texts.append(chunk)
            metas.append({"source": source, "chunk": i})
            ids.append(f"{source}-{i}")
    embeddings = openai_client.embed(texts)

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    # HNSW vector index to use cosine distance
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=ids, documents=texts, metadatas=metas, embeddings=embeddings)
    print(f"Ingested {len(docs)} documents into {len(texts)} chunks.")
    return len(docs), len(texts)


if __name__ == "__main__":
    ingest()
