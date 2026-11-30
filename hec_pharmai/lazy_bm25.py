"""Memory-efficient access to the persisted BM25S index and corpus.

The stock LangChain BM25SRetriever materializes every JSONL record as a Python
dict and then as a Document.  This corpus has more than three million records,
so that representation consumes roughly 25 GiB of anonymous memory.  This
adapter memory-maps the numeric BM25 index and reads only the winning corpus
records by byte offset.
"""

from __future__ import annotations

from array import array
import json
import logging
import os
from pathlib import Path
from typing import List

import numpy as np
from bm25s import BM25, tokenize as bm25s_tokenize
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


class LazyBM25Retriever:
    def __init__(self, index_path: str, *, k: int = 40, cache_dir: str) -> None:
        self.index_path = Path(index_path)
        self.corpus_path = self.index_path / "corpus.jsonl"
        self.k = k

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        self.offset_path = cache_path / "corpus.offsets.npy"
        self.metadata_path = cache_path / "corpus.offsets.meta.json"

        # mmap=True keeps the large sparse index reclaimable by the cgroup
        # instead of copying it into anonymous process memory.
        self.vectorizer = BM25.load(str(self.index_path), mmap=True)
        self.offsets = self._load_or_build_offsets()

    def _source_metadata(self) -> dict:
        stat = self.corpus_path.stat()
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def _cache_is_current(self) -> bool:
        if not self.offset_path.is_file() or not self.metadata_path.is_file():
            return False
        try:
            with self.metadata_path.open("r", encoding="utf-8") as handle:
                return json.load(handle) == self._source_metadata()
        except (OSError, ValueError, TypeError):
            return False

    def _load_or_build_offsets(self) -> np.ndarray:
        if not self._cache_is_current():
            self._build_offsets()
        offsets = np.load(self.offset_path, mmap_mode="r", allow_pickle=False)
        if offsets.dtype != np.uint64 or offsets.ndim != 1:
            raise ValueError(f"Invalid BM25 corpus offset index: {self.offset_path}")
        return offsets

    def _build_offsets(self) -> None:
        logger.info("Building BM25 corpus offset index at %s", self.offset_path)
        offsets = array("Q")
        with self.corpus_path.open("rb") as corpus:
            while True:
                offset = corpus.tell()
                line = corpus.readline()
                if not line:
                    break
                offsets.append(offset)

        pid = os.getpid()
        temporary_offsets = self.offset_path.with_name(
            f".{self.offset_path.name}.{pid}.tmp"
        )
        temporary_metadata = self.metadata_path.with_name(
            f".{self.metadata_path.name}.{pid}.tmp"
        )
        try:
            with temporary_offsets.open("wb") as handle:
                np.save(handle, np.frombuffer(offsets, dtype=np.uint64), allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            with temporary_metadata.open("w", encoding="utf-8") as handle:
                json.dump(self._source_metadata(), handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_offsets, self.offset_path)
            os.replace(temporary_metadata, self.metadata_path)
        finally:
            temporary_offsets.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)

        logger.info("Indexed %d BM25 corpus records", len(offsets))

    def _read_documents(self, document_ids: np.ndarray) -> List[Document]:
        documents: List[Document] = []
        with self.corpus_path.open("rb") as corpus:
            for raw_id in document_ids:
                document_id = int(raw_id)
                if document_id < 0 or document_id >= len(self.offsets):
                    logger.warning("Ignoring out-of-range BM25 document id %d", document_id)
                    continue
                corpus.seek(int(self.offsets[document_id]))
                record = json.loads(corpus.readline())
                documents.append(
                    Document(
                        page_content=record["text"],
                        metadata=record.get("metadata") or {},
                    )
                )
        return documents

    def retrieve(self, query: str) -> List[Document]:
        processed_query = bm25s_tokenize(
            query,
            return_ids=False,
            show_progress=False,
        )
        result = self.vectorizer.retrieve(
            processed_query,
            k=min(self.k, len(self.offsets)),
            show_progress=False,
        )
        return self._read_documents(result.documents[0])
