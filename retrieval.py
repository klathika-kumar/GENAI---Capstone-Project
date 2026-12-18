"""Hybrid (vector + BM25) retrieval with reciprocal rank fusion and LLM reranking."""
import re

import chromadb
from rank_bm25 import BM25Okapi

import config
import openai_client


def _tok(s):
    return re.findall(r"\w+", s.lower())


class HybridRetriever:
    def __init__(self):
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = client.get_collection(config.COLLECTION)
        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.bm25 = BM25Okapi([_tok(d) for d in self.docs])

    def _rerank_score(self, query, passage):
        """LLM relevance score 0-10 for (query, passage)."""
        prompt = (
            "Rate how well the passage answers the question on a scale of 0 to 10. "
            "Reply with only the number.\n\n"
            f"Question: {query}\n\nPassage:\n{passage[:1500]}"
        )
        try:
            m = re.search(r"\d+(\.\d+)?", openai_client.chat([{"role": "user", "content": prompt}]))
            return min(10.0, float(m.group())) if m else 0.0
        except Exception:
            return 0.0

    def vector_search(self, query, k=config.CANDIDATES_K):
        emb = openai_client.embed([query])
        res = self.col.query(query_embeddings=emb, n_results=min(k, len(self.ids)))
        #Pairs up the first ID with the first distance, the second ID with the second distance, and so on.
        print("vector search:", list(zip(res["ids"][0], [round(d, 4) for d in res["distances"][0]])))
        return res["ids"][0]

    def keyword_search(self, query, k=config.CANDIDATES_K):
        scores = self.bm25.get_scores(_tok(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        print("keyword search:", [(self.ids[i], round(float(scores[i]), 4)) for i in order])
        return [self.ids[i] for i in order if scores[i] > 0]

    def hybrid_search(self, query):
        """Reciprocal Rank Fusion of vector and BM25 rankings."""
        fused = {}
        for ranking in (self.vector_search(query), self.keyword_search(query)):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        return sorted(fused, key=fused.get, reverse=True)

    def retrieve(self, query, k=config.FINAL_K):
        """Query -> hybrid candidates -> rerank -> final context."""
        cands = self.hybrid_search(query)[:8]  # cap rerank cost
        if not cands:
            return []
        index = {cid: i for i, cid in enumerate(self.ids)}
        scores = [self._rerank_score(query, self.docs[index[c]]) for c in cands]
        ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)[:k]
        return [
            {
                "text": self.docs[index[c]],
                "source": self.metas[index[c]]["source"],
                "score": float(s),
            }
            for c, s in ranked
            if s >= config.MIN_RERANK_SCORE
        ]
