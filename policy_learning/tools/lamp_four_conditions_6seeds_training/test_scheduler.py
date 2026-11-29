"""CPU-only checks of slot allocation, condition barriers and failure drain."""
import subprocess
import sys
import unittest

from train import run_stage


class SchedulerTests(unittest.TestCase):
    def test_four_slots_refill_and_condition_barrier(self):
        events, processes = [], []

        def stage(name, seeds):
            def launch(seed, gpu):
                delay = .16 if seed == 0 else .025
                p = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({delay})"], start_new_session=True)
                processes.append(p)
                events.append(("start", name, seed, gpu))
                return p

            def finish(seed, gpu, code):
                self.assertEqual(code, 0)
                events.append(("finish", name, seed, gpu))

            return run_stage(seeds, ["g0", "g1", "g2", "g3"], launch, finish, poll_interval=.003)

        self.assertEqual(set(stage("first", range(6))), set(range(6)))
        self.assertEqual(set(stage("second", [3, 4, 5])), {3, 4, 5})
        slots, maximum = set(), 0
        for event, group, seed, gpu in events:
            if event == "start":
                self.assertNotIn(gpu, slots)
                slots.add(gpu)
                maximum = max(maximum, len(slots))
            else:
                self.assertIn(gpu, slots)
                slots.remove(gpu)
        self.assertEqual(maximum, 4)
        self.assertFalse(slots)
        first_ends = [i for i, e in enumerate(events) if e[0] == "finish" and e[1] == "first"]
        second_starts = [i for i, e in enumerate(events) if e[0] == "start" and e[1] == "second"]
        self.assertLess(max(first_ends), min(second_starts))
        seed4_start = next(i for i, e in enumerate(events) if e[:3] == ("start", "first", 4))
        seed0_end = next(i for i, e in enumerate(events) if e[:3] == ("finish", "first", 0))
        self.assertLess(seed4_start, seed0_end)
        self.assertTrue(all(p.poll() == 0 for p in processes))

    def test_failure_stops_pending_jobs_and_drains_running_seeds(self):
        started, ended, processes = [], [], []

        def launch(seed, gpu):
            delay, code = (.015, 7) if seed == 0 else (.12, 0)
            p = subprocess.Popen([sys.executable, "-c", f"import time,sys; time.sleep({delay}); sys.exit({code})"], start_new_session=True)
            started.append(seed)
            processes.append(p)
            return p

        with self.assertRaisesRegex(RuntimeError, "exit 7"):
            run_stage(range(6), list(range(4)), launch, lambda seed, gpu, code: ended.append(seed), poll_interval=.003)
        self.assertEqual(started, [0, 1, 2, 3])
        self.assertEqual(set(ended), {0, 1, 2, 3})
        self.assertTrue(all(p.poll() is not None for p in processes))

    def test_invalid_checkpoint_blocks_pending_work(self):
        started, processes = [], []

        def launch(seed, gpu):
            delay = .015 if seed == 0 else .12
            p = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({delay})"], start_new_session=True)
            started.append(seed)
            processes.append(p)
            return p

        def verify(seed, gpu, code):
            if seed == 0:
                raise ValueError("checkpoint has wrong step")

        with self.assertRaisesRegex(RuntimeError, "wrong step"):
            run_stage(range(6), list(range(4)), launch, verify, poll_interval=.003)
        self.assertEqual(started, [0, 1, 2, 3])
        self.assertTrue(all(p.poll() is not None for p in processes))


if __name__ == "__main__":
    unittest.main()
