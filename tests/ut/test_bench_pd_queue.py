# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_pd_queue.py"
SPEC = importlib.util.spec_from_file_location("bench_pd_queue", SCRIPT)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

METRICS = """
# HELP vllm:num_requests_waiting Ignored documentation
vllm:num_requests_running{model_name="private name"} 4
vllm:num_requests_waiting 5
vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 3
vllm:num_requests_waiting_by_reason{reason="deferred",model_name="private name"} 2
vllm:num_requests_waiting_by_reason{reason="other"} 99
vllm:kv_cache_usage_perc{engine="0"} 0.82
vllm:num_preemptions_total 5
vllm:prompt_tokens_total{engine="0"} 1.0e3
vllm:prompt_tokens_cached_total 555
vllm:generation_tokens_total 120
vllm:request_queue_time_seconds_sum 3.0
vllm:request_queue_time_seconds_count 80
vllm:request_queue_time_seconds_bucket{le="10"} 80
"""


class TestBenchPDQueue(unittest.TestCase):
    def test_invalid_duration_and_credentials(self):
        for option, value in (
            ("--prefill-url", "http://user:password@localhost"),
            ("--decode-url", "https://localhost?secret=1"),
            ("--duration", "0"),
            ("--duration", "nan"),
        ):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(["--duration", "10", option, value])

    def test_gauges_weighted_histogram_and_counter_windows(self):
        first = bench.queue_metrics(METRICS)
        self.assertEqual(set(first), set(bench.GAUGES + bench.COUNTERS))
        last = dict(
            first,
            waiting=3,
            kv_cache_usage_perc=0.42,
            num_preemptions_total=8,
            prompt_tokens_total=1100,
            generation_tokens_total=170,
            request_queue_time_seconds_sum=3.5,
            request_queue_time_seconds_count=84,
        )
        report = bench.summarize([dict(first, time=1), dict(last, time=3.5)])
        self.assertEqual(report["waiting"], {"n": 2, "peak": 5, "mean": 4})
        self.assertEqual(report["kv_cache_usage_perc"]["peak"], 0.82)
        self.assertEqual(report["preemptions"], 3)
        self.assertEqual(report["prompt_tokens_per_s"], 40)
        self.assertEqual(report["generation_tokens_per_s"], 20)
        self.assertEqual(report["mean_queue_ms"], 125)
        self.assertEqual(report["queue_observations"], 4)

    def test_reset_excludes_interval_even_for_increasing_counters(self):
        rows = [
            {"time": 1, "num_preemptions_total": 1, "prompt_tokens_total": 10},
            {"time": 3, "num_preemptions_total": 3, "prompt_tokens_total": 30},
            {"time": 4, "num_preemptions_total": 0, "prompt_tokens_total": 100},
            {"time": 5, "num_preemptions_total": 1, "prompt_tokens_total": 120},
        ]
        report = bench.summarize(rows)
        self.assertEqual(report["reset_intervals"], 1)
        self.assertEqual(report["preemptions"], 3)
        self.assertEqual(report["counter_window_s"]["prompt_tokens_total"], 3)
        self.assertAlmostEqual(report["prompt_tokens_per_s"], 40 / 3)

    def test_missing_metrics_and_zero_observations(self):
        row = bench.queue_metrics(METRICS)
        incomplete = dict(row)
        del incomplete["request_queue_time_seconds_count"]
        report = bench.summarize([dict(row, time=1), {"time": 2}, dict(incomplete, time=3)])
        self.assertIsNone(report["prompt_tokens_per_s"])
        self.assertIsNone(report["queue_observations"])
        self.assertIsNone(bench.summarize([])["capacity"])
        idle = bench.summarize([dict(row, time=1), dict(row, time=2)])
        self.assertEqual(idle["queue_observations"], 0)
        self.assertIsNone(idle["mean_queue_ms"])
        self.assertEqual(idle["preemptions"], 0)
        self.assertNotIn("prompt_tokens_total", bench.queue_metrics(METRICS * 2))

    def test_only_redacted_backend_metrics_are_saved(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(bench, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(METRICS.encode())) as mock_get,
        ):
            bench.main(["--label", "both", "--duration", "0.1", "--output-dir", tmp])
            self.assertEqual(
                {call.args[0] for call in mock_get.call_args_list},
                {"http://127.0.0.1:13730/metrics", "http://127.0.0.1:13740/metrics"},
            )
            (run_dir,) = Path(tmp).iterdir()
            self.assertEqual({p.name for p in run_dir.iterdir()}, {"prefill.jsonl", "decode.jsonl", "summary.json"})
            for path in run_dir.iterdir():
                body = path.read_text(encoding="utf-8")
                self.assertNotIn("private name", body)
                self.assertNotIn("127.0.0.1", body)
            report = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["prefill"]["deferred"]["peak"], 2)
            self.assertEqual(report["decode"]["capacity"]["peak"], 3)
            self.assertIsNone(report["decode"]["generation_tokens_per_s"])


if __name__ == "__main__":
    unittest.main()
