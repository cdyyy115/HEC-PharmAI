"""GTE model-file validation and reproducible asset fingerprints."""
import hashlib
import json
from pathlib import Path

def validate_encoding(encoding):
    expected = {"family": "gte", "pooling": "cls", "normalize": True,
                "add_special_tokens": True, "max_length": 8192, "query_prefix": "", "suffix": ""}
    if encoding != expected:
        raise ValueError("HEC-PharmAI requires fine-tuned GTE encoding with 8192 tokens, CLS pooling and normalization")
    return encoding

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def model_files(path, family):
    path = Path(path).resolve()
    config = read_json(path / 'config.json')
    expected = 'new'
    if config.get('model_type') != expected:
        raise ValueError(f"Expected {expected}, found {config.get('model_type')} at {path}")
    for key, reference in (('AutoConfig', 'configuration.NewConfig'), ('AutoModel', 'modeling.NewModel')):
        if config.get('auto_map', {}).get(key) != reference:
            raise ValueError('GTE requires the prepared offline model with local auto_map references')
    for filename in ('configuration.py', 'modeling.py'):
        if not (path / filename).is_file():
            raise ValueError(f'Missing GTE offline code: {filename}')
    if (path / 'adapter_config.json').exists():
        raise ValueError('This pipeline expects full model weights, not a LoRA adapter')
    weights = sorted(path.glob('model*.safetensors')) or sorted(path.glob('pytorch_model*.bin'))
    if not weights:
        raise ValueError(f'No Hugging Face model weights at {path}')
    for index_name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        if (path / index_name).exists():
            for shard in set(read_json(path / index_name)['weight_map'].values()):
                if not (path / shard).is_file():
                    raise ValueError(f'Missing model shard: {shard}')
    return (path, weights)

def model_fingerprint(path, family, tokenizer_path=None):
    path, weights = model_files(path, family)
    files = {'weights/' + p.name: sha256(p) for p in weights}
    files['config'] = sha256(path / 'config.json')
    for p in sorted(path.glob('*.py')):
        files['code/' + p.name] = sha256(p)
    tokenizer_path = Path(tokenizer_path or path)
    for pattern in ('*token*', '*.model', 'vocab.*', 'merges.txt', 'added_tokens.json', 'special_tokens_map.json'):
        for p in sorted(tokenizer_path.glob(pattern)):
            if p.is_file():
                files['tokenizer/' + p.name] = sha256(p)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
