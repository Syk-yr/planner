"""Whole-run progress must follow completions and preserve failure counts."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from navsim.planning.script import run_drift_caching as pipeline


def result(written=0, skipped=0, failures=0):
    return [dict(written=written, skipped=skipped, failures=failures, positives=0, metadata=[])]


class ProgressTests(unittest.TestCase):
    def test_parallel_reports_fast_log_before_slow_log(self):
        release_slow = threading.Event()
        messages = []

        def cache(tasks):
            if tasks[0]['log_file'] == 'slow':
                if not release_slow.wait(10):
                    raise AssertionError('Progress waited for input order')
                return result(written=1)
            return result(skipped=2, failures=1)

        def log(fmt, *args):
            message = fmt % args
            messages.append(message)
            if 'Caching logs: 1/2' in message:
                release_slow.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            class Worker:
                def submit(self, task, *args):
                    return pool.submit(task.fn, *args)
            with patch.object(pipeline, 'cache_logs', side_effect=cache), \
                    patch.object(pipeline.logger, 'info', side_effect=log):
                results = pipeline.run_cache_tasks(Worker(), [{'log_file': 'slow'}, {'log_file': 'fast'}])
        self.assertEqual([row['written'] for row in results], [0, 1])
        self.assertIn('1/2 | scenes: written=0 reused=2 failed=1', messages[1])
        self.assertIn('2/2 | scenes: written=1 reused=2 failed=1', messages[2])

    def test_sequential_counts_all_logs(self):
        with patch.object(pipeline, 'cache_logs', side_effect=[result(written=3), result(skipped=2)]), \
                self.assertLogs(pipeline.logger, level='INFO') as logs:
            rows = pipeline.run_cache_tasks(Sequential(), [{}, {}])
        self.assertEqual(len(rows), 2)
        self.assertIn('2/2 | scenes: written=3 reused=2 failed=0', logs.output[-1])

    def test_worker_error_is_not_reported_as_complete(self):
        with patch.object(pipeline, 'cache_logs', side_effect=RuntimeError('log unreadable')), \
                self.assertLogs(pipeline.logger, level='INFO') as logs:
            with self.assertRaisesRegex(RuntimeError, 'log unreadable'):
                pipeline.run_cache_tasks(Sequential(), [{}])
        self.assertFalse(any('1/1' in line for line in logs.output))


if __name__ == '__main__':
    unittest.main()
