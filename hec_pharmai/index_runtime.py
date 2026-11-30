"""Load the existing GTE-finetuned index and enforce its encoding contract."""
import os
from pathlib import Path
from .model_helpers import read_json, sha256, model_fingerprint

def prepare_text(text, mode='raw'):
    # Match LangChain HuggingFaceEmbeddings then ST Transformer.tokenize.
    # Only transform encoder input; store and return the original text verbatim.
    return text.replace('\n', ' ').strip() if mode == 'langchain_st' else text


def check_index_settings(collection, settings):
    actual = collection.configuration.get('hnsw') or {}
    for key, expected in settings.items():
        if key not in actual or actual[key] != expected:
            observed = repr(actual[key]) if key in actual else '<not exposed by Chroma>'
            raise ValueError(
                f'Index mismatch: {key}; expected={expected!r}, actual={observed}; '
                f'returned HNSW fields={sorted(actual)}. '
                'Do not bypass this check; verify configuration and use a new index path.')


def require_match(actual, expected):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f'Index mismatch: {key}; use matching model/corpus or build a new index')


class Embeddings:
    def __init__(self, cfg, device=None, batch_size=None):
        import torch
        from .encoder import Encoder
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        chosen = device or cfg.get('device', 'auto')
        if chosen == 'auto':
            chosen = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.cfg = cfg
        self.encoder = Encoder(cfg['model_path'], cfg['encoding'], chosen, 'float32', batch_size or cfg.get('batch_size', 8))

    def encode(self, texts, query=False):
        import numpy as np
        vectors = self.encoder.encode([prepare_text(t, self.cfg.get('text_preprocessing','raw')) for t in texts], query=query)
        if vectors.shape != (len(texts), self.cfg['dimension']) or not np.isfinite(vectors).all():
            raise ValueError('Invalid vector shape or nonfinite output')
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError('Vectors must have unit norm')
        return vectors.tolist()

    def close(self):
        self.encoder.close()


def open_index(cfg, verify_assets=False):
    import chromadb
    from chromadb.config import Settings
    folder = Path(cfg["index_path"])
    if not (folder / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Missing Chroma database: {folder}")
    manifest = read_json(folder / "embedding_manifest.json")
    if not manifest.get("complete") or manifest.get("limited"):
        raise ValueError("A complete GTE-finetuned index is required")
    expected = {k: cfg[k] for k in ("encoding", "dtype", "dimension", "text_preprocessing", "index_settings", "corpus_sha256", "document_count")}
    expected.update(profile="GTE-finetuned", collection_name=cfg["collection"], distance="l2")
    require_match(manifest, expected)
    if verify_assets:
        require_match(manifest, {"model_sha256": model_fingerprint(cfg["model_path"], "gte"),
                                 "corpus_sha256": sha256(Path(cfg["bm25_database"]) / "corpus.jsonl")})
    client = chromadb.PersistentClient(path=str(folder), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(cfg["collection"], embedding_function=None)
    check_index_settings(collection, cfg["index_settings"])
    if verify_assets and collection.count() != cfg["document_count"]:
        raise ValueError("Index row count does not match the manifest")
    return collection
