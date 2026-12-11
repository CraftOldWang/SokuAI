import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from train_bc_macro import DELAYS, MACROS, Dataset, MacroGRU, combined_loss, get_losses


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for pinned streaming")
class PinnedBatchesTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.args = SimpleNamespace(seq_len=7, batch_size=5, pin_memory=True)
        self.windows = np.array([(i * 2, i % 7 + 1) for i in range(28)])
        rng = np.random.default_rng(42)
        rows = 64
        self.data = Dataset.__new__(Dataset)
        self.data.tensors = None
        self.data.arrays = (
            rng.random((rows, 4), dtype=np.float32),
            rng.random((rows, 3), dtype=np.float32),
            *(rng.integers(0, 4, rows) for _ in range(2)),
            rng.integers(0, MACROS, rows),
            rng.integers(0, len(DELAYS), rows),
            np.ones((rows, MACROS), np.uint8),
            np.full(rows, 63, np.uint8),
            *(rng.random(rows) > 0.2 for _ in range(3)),
            *(rng.integers(0, 257, (rows, 5), dtype=np.int32) for _ in range(2)),
        )

    @torch.no_grad()
    def test_equivalence_and_peak_cuda_memory(self):
        model = MacroGRU(4, 3, 4, 4, 8, feature_version=4).to(self.device).eval()
        shifts = torch.arange(len(DELAYS), device=self.device)
        self.args.pin_memory = False
        expected = [
            (
                tuple(t.cpu() for t in batch),
                combined_loss(get_losses(model, batch, shifts)[0], 0.5).item(),
            )
            for batch in self.data.batches(self.windows, self.args, self.device)
        ]
        self.args.pin_memory = True
        torch.cuda.reset_peak_memory_stats(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            batches = self.data.batches(self.windows, self.args, self.device)
            for batch, (expected_batch, expected_loss) in zip(batches, expected, strict=True):
                for actual, want in zip(batch, expected_batch, strict=True):
                    torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0)
                loss = combined_loss(get_losses(model, batch, shifts)[0], 0.5).item()
                self.assertAlmostEqual(loss, expected_loss, delta=1e-5)

        # Stress full training-sized slots across multiple reuses.
        self.args.batch_size, self.args.seq_len = 64, 64
        self.data.arrays = (
            np.zeros((64, 138), np.float32),
            np.zeros((64, 190), np.float32),
            *self.data.arrays[2:],
        )
        for batch in self.data.batches(
            np.tile([[0, 64]], (64 * 16 + 3, 1)), self.args, self.device
        ):
            value = batch[0].sum()
        self.assertEqual(value.item(), 0)
        self.assertLess(torch.cuda.max_memory_allocated(self.device), 250_000_000)

    def test_early_close_joins_prefetcher_and_keeps_yielded_batch_valid(self):
        batches = self.data.batches(self.windows, self.args, self.device)
        started = threading.Event()
        original = np.take

        def take(array, indices, **kwargs):
            if indices[0, 0] == self.windows[self.args.batch_size, 0]:
                started.set()
            return original(array, indices, **kwargs)

        with patch("train_bc_macro.np.take", side_effect=take):
            for batch in batches:
                self.assertTrue(started.wait(5))
                break
            batches.close()
        self.assertFalse(any(t.name.startswith("bc-prefetch") for t in threading.enumerate()))
        torch.testing.assert_close(batch[0][0, 0].cpu(), torch.from_numpy(self.data.arrays[0][0]))

    def test_extra_feature_batch_normalization(self):
        self.data.metadata = {}
        original = self.data.arrays
        normalized = []
        for side, array in zip(("self", "env"), original[:2]):
            mean = array.mean(axis=0)
            std = np.maximum(array.std(axis=0), 1e-3)
            self.data.metadata.update({f"{side}_mean": mean, f"{side}_std": std})
            normalized.append((array - mean) / std)
        self.data.arrays = (*normalized, *original[2:])
        expected = [
            tuple(t.cpu() for t in batch[:2])
            for batch in self.data.batches(self.windows, self.args, self.device)
        ]
        self.data.arrays = original
        self.data.mmap_features = True
        for batch, want in zip(
            self.data.batches(self.windows, self.args, self.device), expected, strict=True
        ):
            for actual, reference in zip(batch[:2], want):
                torch.testing.assert_close(actual.cpu(), reference, rtol=1e-6, atol=1e-6)

    def test_producer_exception_propagates_unchanged(self):
        failure = ValueError("gather failed on the second batch")
        original = np.take

        def take(array, indices, **kwargs):
            if indices[0, 0] == self.windows[self.args.batch_size, 0]:
                raise failure
            return original(array, indices, **kwargs)

        with patch("train_bc_macro.np.take", side_effect=take):
            batches = self.data.batches(self.windows, self.args, self.device)
            next(batches)
            with self.assertRaises(ValueError) as error:
                next(batches)
        self.assertIs(error.exception, failure)
        self.assertFalse(any(t.name.startswith("bc-prefetch") for t in threading.enumerate()))
