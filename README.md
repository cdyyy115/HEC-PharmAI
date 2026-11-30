# HEC-PharmAI

HEC-PharmAI is a platform for pharmaceutical formulation question answering. It combines a domain-fine-tuned GTE model, hybrid retrieval, and a large language model to generate answers with source citations.

This repository contains the core backend implementation accompanying the research. To use the question-answering service, please access the **HEC-PharmAI platform**.

## Method

Query processing → GTE dense retrieval and BM25 keyword retrieval → Weighted reciprocal rank fusion (RRF) → Reranking → Evidence-based answer generation with citations.

## Code Overview

Paths below are relative to the repository root. Grouped filenames share the same directory.

| File or directory | Description |
| --- | --- |
| `hec_pharmai/pipeline.py` | Core question-answering pipeline |
| `hec_pharmai/encoder.py` | Fine-tuned GTE encoder |
| `hec_pharmai/retrieval.py`, `lazy_bm25.py` | Hybrid retrieval and reranking |
| `hec_pharmai/platform.py`, `patch.py` | Query processing, prompts, and citation generation |
| `hec_pharmai/index_runtime.py`, `model_helpers.py`, `runtime.py` | Model loading, index validation, and request handling |
| `configs/` | Example configuration |
| `run.py`, `examples/` | Local inference entry point and example questions |

## Scope

This repository provides the core inference code. The platform interface, model weights, knowledge base, index files, and evaluation code are not included. The complete question-answering service is available through the HEC-PharmAI platform.

## License

Copyright (c) 2026 Sunshine Lake Pharma Co. Ltd.

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) for the noncommercial purposes permitted by its terms. Third-party dependencies remain subject to their respective licenses.
