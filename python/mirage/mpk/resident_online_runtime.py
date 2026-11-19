"""Use native MPK's pinned rings with the resident slot runtime.

Only admission validation and bounded-session shutdown are different. Ring
publication, completion draining, token reads and output-row acknowledgements
remain in OnlinePinnedRuntime. A completed row belongs to its caller until
release_request(); the GPU cannot reuse its slot before that acknowledgement.
"""

import math
import threading
import time
from types import SimpleNamespace

import torch

from .online_pinned_runtime import OnlinePinnedRuntime


class ResidentOnlineRuntime(OnlinePinnedRuntime):
    """Host adapter for a compiled resident ``online_pinned`` PersistentKernel.

    ``max_requests`` is compiled into the kernel, rather than a count of rows
    that must exist at launch. Requests may arrive after any idle period. The
    finite limit preserves the current worker/completion ring capacity proof.
    """

    def __init__(self, persistent_kernel, *, vocab_size: int):
        pk = persistent_kernel
        if (pk.mode != "online_pinned" or pk.task_graph_mode != "resident_data"
                or not pk._is_compiled or pk._resident_online_max_requests <= 0):
            raise ValueError("Compile resident online_pinned with resident_online_max_requests first")
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        self.max_requests = pk._resident_online_max_requests
        self.vocab_size = vocab_size
        self._admission_lock = threading.RLock()
        self._accepted_ids = set()
        self._unreleased_ids = set()
        self._accepting = True

        # Native OnlinePinnedRuntime expects an MPK object. Its transport only
        # needs these attributes, not MPK's model loader or global KV layout.
        facade = SimpleNamespace(
            metadata=SimpleNamespace(mode="online_pinned"),
            persistent_kernel=pk,
            tokens=pk.meta_tensors["tokens"],
            pinned_ring_capacity=pk.pinned_ring_capacity,
            total_num_requests=pk.total_num_requests,
            **{key: value for key, value in pk.meta_tensors.items()
               if key.startswith("pinned_")},
        )
        super().__init__(facade)

    @property
    def accepted_count(self) -> int:
        """Requests accepted this session, including CPU-queued requests."""
        with self._admission_lock:
            return len(self._accepted_ids)

    def submit(self, rid: int, token_ids: torch.Tensor, initial_step: int = 0) -> bool:
        """Validate before consuming a request credit or publishing a ring entry.

        As in the native helper, False means accepted into the CPU waiting
        queue. It does not mean rejected. Invalid/duplicate/over-budget calls
        raise without consuming capacity. Token IDs are never truncated.
        """
        with self._admission_lock:
            if not self._accepting:
                raise RuntimeError("This online session is closing; new submissions are disabled")
            if type(rid) is not int or not 0 <= rid <= 0x7fffffff:
                raise ValueError("rid must be a nonnegative int32 request ID")
            if rid in self._accepted_ids:
                raise ValueError(f"Request ID {rid} was already accepted in this session")
            if len(self._accepted_ids) >= self.max_requests:
                raise RuntimeError(f"Online session request budget ({self.max_requests}) exhausted")
            if type(initial_step) is not int or initial_step != 0:
                raise ValueError("Resident online serving prefills complete prompts; initial_step must be 0")
            if (not isinstance(token_ids, torch.Tensor) or token_ids.dtype != torch.int64
                    or token_ids.ndim != 1 or not 1 <= token_ids.numel() <= 63):
                raise ValueError("A prompt must be a 1D int64 tensor with 1..63 tokens")
            # HTTP/tokenizer callers already supply CPU IDs. Use our independent
            # copy stream for CUDA callers so validation never waits on the
            # default stream containing the persistent kernel.
            if token_ids.is_cuda:
                with torch.cuda.stream(self._write_stream):
                    prompt = token_ids.to(device="cpu")
            else:
                prompt = token_ids.detach().clone()
            if bool(((prompt < 0) | (prompt >= self.vocab_size)).any().item()):
                raise ValueError("Prompt contains a token outside the model vocabulary")
            published = super().submit(rid, prompt, initial_step=0)
            self._accepted_ids.add(rid)
            self._unreleased_ids.add(rid)
            return published

    def release_request(self, rid: int) -> bool:
        with self._admission_lock:
            released = super().release_request(rid)
            if released:
                self._unreleased_ids.discard(rid)
            return released

    def abandon_request(self, rid: int) -> None:
        with self._admission_lock:
            super().abandon_request(rid)
            # Native draining will acknowledge the output if it arrives later.
            self._unreleased_ids.discard(rid)

    def reset(self) -> None:
        """Reset only after the previous GPU invocation and drainer have stopped."""
        with self._admission_lock:
            super().reset()
            self._accepted_ids.clear()
            self._unreleased_ids.clear()
            self._accepting = True

    def request_shutdown(self, timeout: float = 30.0) -> None:
        """Stop submission, publish accepted CPU-queued prompts, then signal GPU.

        Keep reading/releasing accepted results while closing: their slots stay
        owned until the usual release_request() acknowledgement. The drainer
        must remain running until the GPU has consumed all queued work and
        exited. Normal callers consume/release all results before close. A
        timeout reports a likely held output row and leaves the GPU running;
        callers can release it and retry without dropping queued prompts.
        """
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Shutdown timeout must be finite and nonnegative")
        with self._admission_lock:
            self._accepting = False
        deadline = time.monotonic() + timeout
        while True:
            self._raise_drain_error()
            self.flush_waiting()
            # A native flusher pops a request before copying/publishing it, but
            # retains _ring_lock throughout. Checking only waiting_count could
            # otherwise publish shutdown before that last accepted request.
            # Preserve the native producer's lock order: ring, then waiting.
            with self._ring_lock:
                with self._waiting_lock:
                    remaining = len(self._waiting)
                if remaining == 0:
                    super().request_shutdown()
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{remaining} accepted requests are still queued on the CPU; "
                    "read/release completed requests, then retry shutdown. "
                    "The GPU shutdown flag was not published.")
            time.sleep(0.001)

    def shutdown(self, timeout: float = 30.0) -> None:
        """Wait for exit only after callers released or abandoned every request.

        request_shutdown() can run while another thread consumes results. This
        convenience method blocks in wait(), so it cannot also be that reader.
        Refuse that deadlock even when all pending requests already fit in the
        GPU-facing ring and the CPU waiting deque happens to be empty.
        """
        with self._admission_lock:
            self._accepting = False
            if self._unreleased_ids:
                raise RuntimeError(
                    f"{len(self._unreleased_ids)} accepted requests still need an output "
                    "read/release or abandon before shutdown(). To keep draining on "
                    "another thread, use request_shutdown(), then wait and stop.")
        self.request_shutdown(timeout=timeout)
        self._mpk.persistent_kernel.wait()
        self.stop()
