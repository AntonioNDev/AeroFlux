import threading
import unittest

from ui.worker import JobPool

class TestWorkerPairs(unittest.TestCase):
    def setUp(self):
        self.pool = JobPool(workers=2)
        self.addCleanup(self.pool.shutdown)

    def completion(self):
        while True:
            event = self.pool._events.get(timeout=5)
            if event.type != "progress":
                return event

    def test_pair_runs_on_distinct_workers_in_requested_order(self):
        barrier = threading.Barrier(2, timeout=3)

        def solve(angle):
            barrier.wait()
            return angle, threading.get_ident()

        self.pool.submit("run", lambda ctx: ctx.run_pair(lambda: solve(0), lambda: solve(12)))
        result = self.completion()
        self.assertEqual(result.type, "done")
        closed, selected = result.payload
        self.assertEqual((closed[0], selected[0]), (0, 12))
        self.assertNotEqual(closed[1], selected[1])

    def test_busy_pool_falls_back_without_duplicate_work(self):
        busy = threading.Event()
        release = threading.Event()
        calls = []

        def hold(ctx):
            busy.set()
            release.wait(5)

        self.pool.submit("save", hold)
        try:
            self.assertTrue(busy.wait(2))
            self.pool.submit("run", lambda ctx: ctx.run_pair(lambda: calls.append(0), lambda: calls.append(12)))
            self.assertEqual(self.completion().type, "done")

        finally:
            release.set()

        self.pool.shutdown()
        self.assertEqual(calls, [0, 12])

    def test_cancel_stops_both_workers(self):
        started = threading.Barrier(3, timeout=3)
        release = threading.Event()

        def job(ctx):
            def solve():
                started.wait()
                release.wait(3)
                ctx.progress(0.5)
                
            return ctx.run_pair(solve, solve)

        self.pool.submit("run", job)
        started.wait()
        self.pool.cancel("run")
        release.set()
        self.assertEqual(self.completion().type, "cancelled")
        self.pool.submit("run", lambda ctx: ctx.run_pair(lambda: 0, lambda: 6))
        self.assertEqual(self.completion().payload, (0, 6))

    def test_superseded_result_is_discarded(self):
        started = threading.Event()
        release = threading.Event()

        def wait_for_input(ctx):
            started.set()
            release.wait(3)
            return "stale"

        self.pool.submit("load", wait_for_input)
        self.assertTrue(started.wait(2))
        self.pool.submit("load", lambda ctx: "current")
        release.set()
        events = [self.completion(), self.completion()]
        self.assertCountEqual([(e.type, e.payload) for e in events], [("cancelled", None), ("done", "current")])

    def test_companion_error_reaches_caller(self):
        started = threading.Barrier(2, timeout=3)

        def fail():
            started.wait()
            raise ValueError("invalid flap")

        self.pool.submit("run", lambda ctx: ctx.run_pair(started.wait, fail))
        result = self.completion()
        self.assertEqual(result.type, "error")
        self.assertIsInstance(result.payload[0], ValueError)
