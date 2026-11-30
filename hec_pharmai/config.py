"""Configuration and file checks that do not load models or call an API."""
import json
from pathlib import Path
from .model_helpers import validate_encoding

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("model_path", "index_path", "bm25_database", "bm25_cache", "data_dir", "reranker_model")

def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for key in PATH_KEYS:
        value = Path(cfg[key]).expanduser()
        cfg[key] = str((ROOT / value).resolve() if not value.is_absolute() else value.resolve())
    validate_encoding(cfg["encoding"])
    if cfg["dtype"] != "float32" or cfg["dimension"] != 768 or cfg["generation_model"] != "DeepSeek-v4-flash":
        raise ValueError("Configuration does not match the HEC-PharmAI inference settings")
    if type(cfg["batch_size"]) is not int or cfg["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    return cfg

def missing_assets(cfg):
    required = []
    for key, names in {
        "model_path": ["config.json", "configuration.py", "modeling.py", "tokenizer_config.json"],
        "index_path": ["chroma.sqlite3", "embedding_manifest.json"],
        "bm25_database": ["corpus.jsonl", "params.index.json", "vocab.index.json", "data.csc.index.npy", "indices.csc.index.npy", "indptr.csc.index.npy"],
        "data_dir": ["API_SMILES.pkl", "API_structure_db.txt"],
        "reranker_model": ["config.json", "tokenizer_config.json"],
    }.items():
        required.extend(Path(cfg[key]) / name for name in names)
    missing = [str(p) for p in required if not p.is_file()]
    for key in ("model_path", "reranker_model"):
        folder = Path(cfg[key])
        if not list(folder.glob("model*.safetensors")) and not list(folder.glob("pytorch_model*.bin")):
            missing.append(str(folder / "<model weights>"))
    return missing
