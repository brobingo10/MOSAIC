"""Thread budgets, stable reduction order, and short OpenMP teams."""

import ctypes
import importlib.util
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ThreadBudget(unittest.TestCase):
    def test_optional_runtime_and_nested_calls(self):
        from mosaic._accelerate import cpu

        with patch.object(cpu.ctypes, "CDLL", side_effect=OSError("unavailable")):
            self.assertIsNone(cpu._openmp.__wrapped__())
        with patch("torch.get_num_threads", return_value=8):
            with patch.object(cpu, "_openmp", return_value=None):
                self.assertIsNone(cpu._team(8))
            with patch.object(cpu, "_openmp") as runtime:
                self.assertIsNone(cpu._team(1))
                runtime.assert_not_called()
                omp = runtime.return_value
                omp.omp_in_parallel.return_value = 1
                self.assertIsNone(cpu._team(8))
                omp.omp_in_parallel.return_value = 0
                omp.omp_get_max_threads.return_value = 1
                self.assertIsNone(cpu._team(8))
                omp.omp_get_max_threads.return_value = 5
                omp.GOMP_parallel = ctypes.c_void_p(1)
                self.assertEqual(cpu._team(8).threads, 5)
                self.assertEqual(cpu._team(3).threads, 3)
                omp.omp_get_max_threads.return_value = 64
                self.assertEqual(cpu._team(12).threads, 8)

    def test_overlapping_builds_restore_the_process_default(self):
        import torch

        from mosaic._trained import default_dtype

        old = torch.get_default_dtype()
        use = torch.float64 if old is torch.float32 else torch.float32
        ready, left = Event(), Event()

        def follower():
            with default_dtype(use):
                ready.set()
                self.assertTrue(left.wait(10))
                self.assertIs(torch.get_default_dtype(), use)

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                with default_dtype(use):
                    future = pool.submit(follower)
                    self.assertTrue(ready.wait(10))
                left.set()
                future.result(timeout=10)
            self.assertIs(torch.get_default_dtype(), old)
            with default_dtype(use):
                with self.assertRaises(ArithmeticError), default_dtype(old), default_dtype(old):
                    self.assertIs(torch.get_default_dtype(), old)
                    raise ArithmeticError
                self.assertIs(torch.get_default_dtype(), use)
            self.assertIs(torch.get_default_dtype(), old)
        finally:
            torch.set_default_dtype(old)

    def test_build_local_accounting(self):
        from mosaic._accelerate import cpu

        with patch.object(cpu, "_team", return_value=None), cpu.team_sizes() as outer:
            cpu._run(Mock(), 1)
            with self.assertRaises(ArithmeticError), cpu.team_sizes() as inner:
                cpu._run(Mock(), 1)
                raise ArithmeticError
            cpu._run(Mock(), 1)
        self.assertEqual(inner, [1])
        self.assertEqual(outer, [1, 1])
        self.assertIsNone(cpu._sizes.get())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class NativeTeams(unittest.TestCase):
    def setUp(self):
        import torch

        from mosaic._accelerate import cpu
        from mosaic._accelerate.mace_edges import Layout

        if cpu.library() is None:
            self.skipTest("optional CPU contractions unavailable")
        gen = torch.Generator().manual_seed(180211)
        self.data = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=gen)
        self.ids = lambda k, *shape: torch.randint(k, shape, generator=gen)
        self.plan = Layout(4, 9, 128, ((0, 1, 0, 1), (1, 4, 1, 4), (1, 4, 4, 9)))

    def compare(self, call):
        import torch

        from mosaic._accelerate import cpu

        # Real teams may be smaller than requested (e.g. OMP_THREAD_LIMIT).
        threads = torch.get_num_threads()
        with patch.object(cpu, "_team", return_value=None), cpu.team_sizes() as single:
            reference = call()
        self.assertEqual(single, [1])
        for _ in range(3):
            with cpu.team_sizes() as used:
                actual = call()
            self.assertEqual(len(used), 1)
            self.assertLessEqual(1, used[0])
            self.assertLessEqual(used[0], threads)
            for a, b in zip(reference, actual, strict=True):
                if a is None:
                    self.assertIsNone(b)
                else:
                    self.assertTrue(torch.equal(a.view(torch.int64), b.view(torch.int64)))
        self.assertEqual(threads, torch.get_num_threads())

    def test_edge_derivatives_and_error_in_final_range(self):
        from mosaic._accelerate import cpu

        e = 65
        x, g = self.data(e, 512), self.data(e, 1152)
        w, dw, maps = self.data(e, 384), self.data(e, 3, 384), self.data(e, 4, 4, 9)
        for mixed in (False, True):
            self.compare(lambda mixed=mixed: cpu.split(self.plan, x, g, w, dw, maps, mixed=mixed))
        maps[-1, -1, -1, -1] = float("nan")
        with self.assertRaisesRegex(ArithmeticError, "values \\(2\\)"):
            cpu.split(self.plan, x, g, w, dw, maps, mixed=True)

    def test_scatter_overlapping_slots_and_padding(self):
        from mosaic._accelerate import cpu

        e, m, t = 113, 21, 53
        x, s, v = self.data(4, 3 * m, 320), self.data(e, 128), self.data(e, 3, 64)
        src, dst = self.ids(4, e), self.ids(t - 1, e, m)
        dst[:30], dst[-1] = 0, t - 2
        self.compare(lambda: (cpu.scatter(x, s, v, src, dst, t),))

    def test_links_cross_many_task_boundaries(self):
        import torch

        from mosaic._accelerate import cpu

        e, n, m, t = 13, 193, 8, 29
        x, kernel, w = self.data(m, 3, 4, 128), self.data(e, 4, 9), self.data(e, 384)
        dst = self.ids(t, n)
        dst[11:145] = 12
        index = torch.stack((self.ids(e, n), self.ids(m, n), dst.sort().values), 1)
        base = self.data(t, 3, 1152)

        def run():
            msg = base.clone()
            cpu.links(self.plan, x, kernel, w, index, msg)
            return (msg,)

        self.compare(run)
        # A bad final address must fail before in-place accumulation starts.
        index[-1, -1] = t
        msg = base.clone()
        with self.assertRaises(ArithmeticError):
            cpu.links(self.plan, x, kernel, w, index, msg)
        self.assertTrue(torch.equal(msg, base))

    def test_actual_team_when_the_runtime_permits_it(self):
        import torch

        from mosaic._accelerate import cpu

        runtime = cpu._openmp()
        if runtime is None or not hasattr(runtime, "omp_get_thread_limit"):
            self.skipTest("no compatible OpenMP runtime")
        count = min(4, torch.get_num_threads(), runtime.omp_get_max_threads())
        rules = torch.tensor([[0, 1, -1, -1]])
        with cpu.team_sizes() as used:
            cpu.monomials(self.data(4, 16, 128), self.data(2, 1, 128), rules, self.ids(2, 4), 1)
        self.assertLessEqual(used[0], count)
        if not runtime.omp_get_dynamic() and not runtime.omp_in_parallel():
            self.assertEqual(used[0], min(runtime.omp_get_thread_limit(), count))

    def test_polynomial_and_dynamically_reduced_team(self):
        import torch

        from mosaic._accelerate import cpu

        rules = torch.tensor([[0, 2, -1, -1], [0, 2, 2, -1], [1, 0, 1, 15], [1, 3, 3, 3]])
        n = 11
        args = self.data(n, 16, 128), self.data(3, len(rules), 128), rules, self.ids(3, n), 2
        self.compare(lambda: cpu.monomials(*args))
        # Simulate OpenMP satisfying a four-worker request with a single
        # synchronous participant. All four ranges must still be processed.
        worker = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        requested = []

        @ctypes.CFUNCTYPE(None, worker, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint)
        def limited(fn, arg, count, flags):
            requested.append(count)
            fn(arg)

        team = cpu._Team(ctypes.cast(limited, ctypes.c_void_p), 4, 0)
        reference = cpu.monomials(*args)
        with patch.object(cpu, "_team", return_value=team), cpu.team_sizes() as used:
            actual = cpu.monomials(*args)
        self.assertEqual(requested, [4])
        self.assertEqual(used, [1])
        for a, b in zip(reference, actual, strict=True):
            self.assertTrue(torch.equal(a, b))
