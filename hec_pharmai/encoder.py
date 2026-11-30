"""GTE-finetuned dense encoding, preserving tokenization, CLS pooling and FP32 normalization."""
import gc
import sys
from .model_helpers import model_files, validate_encoding

def token_ids(tokenizer, texts, encoding):
    return tokenizer(texts, add_special_tokens=True, truncation=True,
                     max_length=encoding["max_length"], padding=False)["input_ids"]

class Encoder:
    def __init__(self, model_path, encoding, device="cuda", dtype="float32", batch_size=8, tokenizer_path=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        validate_encoding(encoding)
        model_path, _ = model_files(model_path, encoding["family"])
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; request a GPU node or explicitly use --device cpu")
        if device == "cpu" and dtype == "float16":
            raise ValueError("Use float32 on CPU")
        self.torch, self.encoding, self.batch_size, self.device = torch, encoding, batch_size, device
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path or model_path), local_files_only=True, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "right"
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=encoding["family"] == "gte",
                                              torch_dtype=getattr(torch, dtype)).to(device).eval()
        self.model.config.use_cache = False

    def encode(self, texts, query=False):
        import numpy as np
        torch = self.torch
        prefix = self.encoding["query_prefix"] if query else ""
        result = []
        for start in range(0, len(texts), self.batch_size):
            ids = token_ids(self.tokenizer, [prefix + text for text in texts[start:start + self.batch_size]], self.encoding)
            if any(not row for row in ids):
                raise ValueError("Empty tokenized input")
            features = [{"input_ids": row, "attention_mask": [1] * len(row)} for row in ids]
            tokens = self.tokenizer.pad(features, padding=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**tokens, return_dict=True).last_hidden_state
                pooled = hidden[:, 0]
                result.append(torch.nn.functional.normalize(pooled.float(), p=2, dim=1).cpu().numpy())
            if start == 0 or start + self.batch_size >= len(texts) or (start // self.batch_size) % 50 == 0:
                print(f"{'queries' if query else 'documents'}: {min(start + self.batch_size, len(texts))}/{len(texts)}", file=sys.stderr, flush=True)
        return np.concatenate(result)

    def close(self):
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

