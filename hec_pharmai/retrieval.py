"""GTE-finetuned + BM25 weighted RRF, then cross-encoder reranking."""
import math
from .index_runtime import Embeddings, open_index
from .lazy_bm25 import LazyBM25Retriever

def weighted_rrf(doc_lists, weights=(0.6, 0.4), constant=60):
    scores = {}; documents = {}
    for docs, weight in zip(doc_lists, weights):
        for rank, doc in enumerate(docs, 1):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + weight / (rank + constant)
            documents.setdefault(key, doc)
    return sorted(documents.values(), key=lambda doc: scores[doc.page_content], reverse=True)


class HybridRetriever:
    def __init__(self, cfg, verify_assets=False):
        from sentence_transformers import CrossEncoder
        self.collection = open_index(cfg, verify_assets)
        self.encoding = Embeddings(cfg)
        self.bm25 = LazyBM25Retriever(cfg["bm25_database"], k=40, cache_dir=cfg["bm25_cache"])
        self.reranker = CrossEncoder(cfg["reranker_model"], device=self.encoding.encoder.device, local_files_only=True)

    def retrieve(self, query, top_k=20):
        import torch
        from langchain_core.documents import Document
        raw = self.collection.query(query_embeddings=self.encoding.encode([query], query=True),
                                    n_results=40, include=["documents", "metadatas", "distances"])
        dense = [Document(id=ident, page_content=text, metadata=md or {}) for ident, text, md in
                 zip(raw["ids"][0], raw["documents"][0], raw["metadatas"][0])]
        fused = weighted_rrf([dense, self.bm25.retrieve(query)])
        if not fused:
            return []
        with torch.inference_mode():
            scores = [float(x) for x in self.reranker.predict([[query, d.page_content] for d in fused], show_progress_bar=False)]
        if len(scores) != len(fused) or not all(math.isfinite(x) for x in scores):
            raise ValueError("Invalid reranker scores")
        return [d for d, _ in sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)[:top_k]]

    def close(self):
        try:
            self.reranker.model.to("cpu")
        finally:
            self.encoding.close()
