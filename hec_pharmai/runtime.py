import copy
import os
import threading
import time
from typing import Any, Optional
GPU_GATE = threading.BoundedSemaphore(max(1, int(os.getenv("PHARMAI_GPU_CONCURRENCY", "1"))))
DEEPSEEK_GATE = threading.BoundedSemaphore(max(1, int(os.getenv("PHARMAI_DEEPSEEK_CONCURRENCY", "10"))))

class _GateLease:
    """Blocking, idempotent lease used from synchronous worker threads."""

    def __init__(self, gate: threading.BoundedSemaphore):
        self._gate = gate
        self._state_lock = threading.Lock()
        self._released = False
        self._gate.acquire()

    def release(self):
        with self._state_lock:
            if self._released:
                return
            self._released = True
            self._gate.release()


class _GatedStream:
    """Hold an upstream slot until a streaming response is consumed or closed."""

    def __init__(self, stream: Any, lease: _GateLease):
        self._stream = stream
        self._iterator = iter(stream)
        self._lease = lease
        self._close_lock = threading.Lock()
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            close = getattr(self._stream, "close", None)
            if callable(close):
                close()
        except Exception:
            # Closing a cancelled network stream must never strand a slot or
            # replace an otherwise valid completion with a cleanup error.
            pass
        finally:
            self._lease.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


class _GatedCompletions:
    def __init__(self, completions: Any):
        self._completions = completions

    def create(self, *args, **kwargs):
        model_name = kwargs.get("model", "")
        if str(model_name).startswith("deepseek-v4"):
            # DeepSeek V4 enables thinking by default.  Apply the documented
            # Chat Completions parameter consistently to translation, rewrite,
            # and final-answer calls.
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["thinking"] = {"type": "disabled"}
            kwargs["extra_body"] = extra_body

        lease = _GateLease(DEEPSEEK_GATE)
        try:
            response = self._completions.create(*args, **kwargs)
        except BaseException:
            lease.release()
            raise

        if kwargs.get("stream"):
            try:
                return _GatedStream(response, lease)
            except BaseException:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                lease.release()
                raise
        lease.release()
        return response

    def __getattr__(self, name: str):
        return getattr(self._completions, name)


class _GatedChat:
    def __init__(self, chat: Any):
        self._chat = chat
        self.completions = _GatedCompletions(chat.completions)

    def __getattr__(self, name: str):
        return getattr(self._chat, name)


class _GatedClient:
    def __init__(self, client: Any):
        self._client = client
        self.chat = _GatedChat(client.chat)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


class _GpuSerializedRetriever:
    def __init__(self, retriever: Any, timings: Optional[dict] = None):
        self._retriever = retriever
        self._timings = timings

    def retrieve(self, *args, **kwargs):
        if self._timings is None:
            with GPU_GATE:
                return self._retriever.retrieve(*args, **kwargs)

        wait_started = time.perf_counter()
        GPU_GATE.acquire()
        acquired_at = time.perf_counter()
        self._timings["gpu_queue_seconds"] = (
            self._timings.get("gpu_queue_seconds", 0.0)
            + acquired_at
            - wait_started
        )
        try:
            return self._retriever.retrieve(*args, **kwargs)
        finally:
            self._timings["retrieval_seconds"] = (
                self._timings.get("retrieval_seconds", 0.0)
                + time.perf_counter()
                - acquired_at
            )
            GPU_GATE.release()

    def __getattr__(self, name: str):
        return getattr(self._retriever, name)


def build_request_rag_session(
    base_rag: Any,
    *,
    collect_timings: bool = False,
) -> Any:
    """Create cheap request-local state while sharing loaded models and clients."""
    session = copy.copy(base_rag)
    session._pharmai_timings = (
        {
            "translation_seconds": 0.0,
            "gpu_queue_seconds": 0.0,
            "retrieval_seconds": 0.0,
        }
        if collect_timings
        else None
    )
    session.model = _GatedClient(base_rag.model)
    session.retriever = _GpuSerializedRetriever(
        base_rag.retriever,
        session._pharmai_timings,
    )

    # These fields are mutated by prepare_query/generate_prompt/security hooks.
    # Resetting them on the shallow copy prevents references or context from one
    # concurrent request leaking into another while large model objects remain
    # shared rather than duplicated in GPU memory.
    # The Pharm/PROTAC generate_prompt implementations distinguish "no
    # structure match" with hasattr(), so an explicit None is not equivalent
    # to an absent request field.  Remove any value inherited from the base.
    if hasattr(session, "structured_API_ctx"):
        del session.structured_API_ctx
    session.doc_previous_id_source = {}
    session.doc_previous_id_type = {}
    session.context_str = ""
    session.citations = []
    session._security_block_refs = False
    session._security_suspicious_context = False
    return session

