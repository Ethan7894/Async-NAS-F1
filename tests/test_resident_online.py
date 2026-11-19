"""CPU checks for the admission boundary; GPU transport is tested separately.

Loading this small package directly avoids importing the Mirage compiler or
initializing CUDA on a login node. The native transport itself is unchanged.
"""

import collections
import importlib
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

import torch


PACKAGE = "_resident_online_test_package"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "python/mirage/mpk")]
sys.modules[PACKAGE] = package
module = importlib.import_module(f"{PACKAGE}.resident_online_runtime")
ResidentOnlineRuntime = module.ResidentOnlineRuntime
OnlinePinnedRuntime = module.OnlinePinnedRuntime


def admission_runtime(limit=3):
    """Skip only the CUDA transport constructor for these host-policy tests."""
    runtime = ResidentOnlineRuntime.__new__(ResidentOnlineRuntime)
    runtime.max_requests = limit
    runtime.vocab_size = 16
    runtime._admission_lock = threading.RLock()
    runtime._accepted_ids = set()
    runtime._unreleased_ids = set()
    runtime._accepting = True
    runtime._waiting = collections.deque()
    runtime._ring_lock = threading.Lock()
    runtime._waiting_lock = threading.Lock()
    runtime._raise_drain_error = Mock()
    return runtime


class ResidentOnlineAdmissionTest(unittest.TestCase):
    def test_invalid_requests_do_not_consume_credit(self):
        runtime = admission_runtime()
        valid = torch.tensor([1, 2], dtype=torch.int64)
        invalid = [
            (-1, valid, 0), (2**31, valid, 0), (True, valid, 0),
            (0, valid, 1), (0, torch.tensor([], dtype=torch.int64), 0),
            (0, torch.zeros(64, dtype=torch.int64), 0),
            (0, torch.tensor([16], dtype=torch.int64), 0),
            (0, torch.tensor([-1], dtype=torch.int64), 0),
            (0, torch.tensor([1], dtype=torch.int32), 0),
            (0, torch.tensor([[1]], dtype=torch.int64), 0),
        ]
        with patch.object(OnlinePinnedRuntime, "submit") as transport:
            for rid, tokens, step in invalid:
                with self.subTest(rid=rid, tokens=tokens, step=step):
                    with self.assertRaises(ValueError):
                        runtime.submit(rid, tokens, step)
            transport.assert_not_called()
        self.assertEqual(runtime.accepted_count, 0)

    def test_queued_requests_count_and_duplicate_does_not_publish(self):
        runtime = admission_runtime(limit=2)
        tokens = torch.tensor([2, 3], dtype=torch.int64)
        with patch.object(OnlinePinnedRuntime, "submit", side_effect=[True, False]) as transport:
            self.assertTrue(runtime.submit(0, tokens))
            self.assertFalse(runtime.submit(1, tokens))  # Accepted, waiting on CPU.
            with self.assertRaises(ValueError):
                runtime.submit(1, tokens)
            with self.assertRaises(RuntimeError):
                runtime.submit(2, tokens)
            self.assertEqual(transport.call_count, 2)
        self.assertEqual(runtime.accepted_count, 2)

    def test_transport_failure_does_not_consume_credit(self):
        runtime = admission_runtime(limit=1)
        tokens = torch.tensor([3], dtype=torch.int64)
        with patch.object(OnlinePinnedRuntime, "submit", side_effect=RuntimeError("copy failed")):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                runtime.submit(0, tokens)
        self.assertEqual(runtime.accepted_count, 0)
        with patch.object(OnlinePinnedRuntime, "submit", return_value=True):
            runtime.submit(0, tokens)
        self.assertEqual(runtime.accepted_count, 1)

    def test_concurrent_submits_cannot_overrun_budget(self):
        runtime = admission_runtime(limit=3)
        accepted = []
        rejected = []
        def submit(rid):
            try:
                runtime.submit(rid, torch.tensor([rid], dtype=torch.int64))
                accepted.append(rid)
            except RuntimeError:
                rejected.append(rid)
        with patch.object(OnlinePinnedRuntime, "submit", return_value=True) as transport:
            threads = [threading.Thread(target=submit, args=(rid,)) for rid in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(transport.call_count, 3)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(len(rejected), 5)

    def test_shutdown_timeout_preserves_queue_and_can_be_retried(self):
        runtime = admission_runtime()
        tokens = torch.tensor([1], dtype=torch.int64)
        runtime._waiting.append((0, tokens, 0))
        runtime.flush_waiting = Mock(return_value=0)
        with patch.object(OnlinePinnedRuntime, "request_shutdown") as publish_shutdown:
            with self.assertRaisesRegex(TimeoutError, "shutdown flag was not published"):
                runtime.request_shutdown(timeout=0)
            publish_shutdown.assert_not_called()
            self.assertEqual(runtime.waiting_count, 1)
            with self.assertRaisesRegex(RuntimeError, "closing"):
                runtime.submit(1, tokens)
            # Model a caller releasing its held output, allowing admission.
            runtime.flush_waiting.side_effect = runtime._waiting.clear
            runtime.request_shutdown(timeout=1)
            publish_shutdown.assert_called_once()

    def test_shutdown_waits_for_popped_request_publication(self):
        runtime = admission_runtime()
        runtime._waiting.append((0, torch.tensor([1]), 0))
        runtime.flush_waiting = Mock(return_value=0)
        popped = threading.Event()
        allow_publication = threading.Event()
        close_checked = threading.Event()
        publications = []

        def background_flush():
            # Same critical section as native flush_waiting(): pop, then copy
            # and publish, without releasing its producer lock between them.
            with runtime._ring_lock:
                with runtime._waiting_lock:
                    runtime._waiting.popleft()
                popped.set()
                if not allow_publication.wait(timeout=5):
                    return
                publications.append("request")

        flusher = threading.Thread(target=background_flush)
        flusher.start()
        self.assertTrue(popped.wait(timeout=5))
        runtime.flush_waiting.side_effect = close_checked.set
        with patch.object(OnlinePinnedRuntime, "request_shutdown",
                          side_effect=lambda: publications.append("shutdown")):
            closer = threading.Thread(target=runtime.request_shutdown)
            closer.start()
            try:
                self.assertTrue(close_checked.wait(timeout=5))
                self.assertEqual(runtime.waiting_count, 0)
                self.assertEqual(publications, [])
            finally:
                allow_publication.set()
                flusher.join(timeout=5)
                closer.join(timeout=5)
        self.assertFalse(flusher.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(publications, ["request", "shutdown"])

    def test_blocking_shutdown_requires_output_ownership_to_be_resolved(self):
        runtime = admission_runtime()
        runtime._accepted_ids.update((0, 1))
        runtime._unreleased_ids.update((0, 1))
        runtime._mpk = types.SimpleNamespace(persistent_kernel=types.SimpleNamespace(wait=Mock()))
        runtime.stop = Mock()
        runtime.flush_waiting = Mock(return_value=0)
        with patch.object(OnlinePinnedRuntime, "request_shutdown") as publish_shutdown:
            with self.assertRaisesRegex(RuntimeError, "read/release or abandon"):
                runtime.shutdown()
            self.assertFalse(runtime._accepting)
            publish_shutdown.assert_not_called()
            runtime._mpk.persistent_kernel.wait.assert_not_called()
            with patch.object(OnlinePinnedRuntime, "release_request", return_value=False):
                self.assertFalse(runtime.release_request(0))
            self.assertIn(0, runtime._unreleased_ids)
            with patch.object(OnlinePinnedRuntime, "release_request", return_value=True):
                self.assertTrue(runtime.release_request(0))
            with patch.object(OnlinePinnedRuntime, "abandon_request"):
                runtime.abandon_request(1)
            runtime.shutdown()
            publish_shutdown.assert_called_once()
        runtime._mpk.persistent_kernel.wait.assert_called_once()
        runtime.stop.assert_called_once()

    def test_reset_only_reopens_after_native_reset_succeeds(self):
        runtime = admission_runtime()
        runtime._accepted_ids.add(1)
        runtime._accepting = False
        with patch.object(OnlinePinnedRuntime, "reset", side_effect=RuntimeError("still running")):
            with self.assertRaises(RuntimeError):
                runtime.reset()
        self.assertEqual(runtime.accepted_count, 1)
        self.assertFalse(runtime._accepting)
        with patch.object(OnlinePinnedRuntime, "reset"):
            runtime.reset()
        self.assertEqual(runtime.accepted_count, 0)
        self.assertTrue(runtime._accepting)


if __name__ == "__main__":
    unittest.main()
