"""Core inference pipeline for HEC-PharmAI."""
import copy
import json
import os
import random

class HECPharmAI:
    def __init__(self, cfg, verify_assets=False):
        import numpy as np
        import torch
        from .platform import EnhancedRAGForm
        from .patch import apply_prompt_patch
        from .retrieval import HybridRetriever
        key, url = os.getenv("HEC_API_KEY"), os.getenv("HEC_API_BASE_URL")
        if not key or not url:
            raise ValueError("Set HEC_API_KEY and HEC_API_BASE_URL")
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = False
        apply_prompt_patch(EnhancedRAGForm)
        retriever = HybridRetriever(cfg, verify_assets=verify_assets)
        try:
            self.rag = EnhancedRAGForm(retriever, cfg["data_dir"], key, url, cfg["generation_model"])
        except BaseException:
            retriever.close()
            raise

    def stream(self, question):
        from .runtime import build_request_rag_session
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a nonempty string")
        session = build_request_rag_session(self.rag)
        iterator = session.ask(copy.deepcopy([{"role": "user", "content": question}]), False)
        try:
            for raw in iterator:
                event = json.loads(raw) if isinstance(raw, str) else raw
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        yield content
        finally:
            iterator.close()

    def ask(self, question):
        return "".join(self.stream(question))

    def close(self):
        self.rag.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
