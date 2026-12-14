# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Monitor two single-engine vLLM 0.26.0 servers during an independent 1P1D test.

Start the client separately. Align the monitor with measured traffic, excluding
warmup. Repeat with --label baseline, p, d and both, keeping the workload fixed.
Use client measurements for TTFT, TPOT, throughput and failures. Engine counters
include internal work. Deferred requests may be blocked for reasons other than KV.
"""

import argparse
import json
import math
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import pairwise
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit
from urllib.request import urlopen

SAMPLE_INTERVAL_S = 1.0
SCRAPE_TIMEOUT_S = 2.0
GAUGES = ("running", "waiting", "capacity", "deferred", "kv_cache_usage_perc")
QUEUE_HISTOGRAM = ("request_queue_time_seconds_sum", "request_queue_time_seconds_count")
COUNTERS = ("num_preemptions_total", "prompt_tokens_total", "generation_tokens_total", *QUEUE_HISTOGRAM)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=str.lower, choices=("baseline", "p", "d", "both"))
    parser.add_argument("--duration", type=float, required=True, help="Sampling duration in seconds")
    parser.add_argument("--prefill-url", default="http://127.0.0.1:13730", help="P origin without /metrics")
    parser.add_argument("--decode-url", default="http://127.0.0.1:13740", help="D origin without /metrics")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args(argv)
    for url in (args.prefill_url, args.decode_url):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.path.strip("/"):
            parser.error("Expected an HTTP(S) origin without a path")
        if parsed.username is not None or parsed.query or parsed.fragment:
            parser.error("Do not include credentials, query strings or fragments in URLs")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("Duration must be finite and positive")
    args.label = args.label or "monitor"
    return args


def queue_metrics(body):
    """Read an allowlist of numeric samples, dropping all labels and ambiguous counters."""
    metrics = {}
    for line in body.splitlines():
        match = re.fullmatch(r"vllm:(\w+)(\{.*\})?\s+(\S+)(?:\s+.*)?", line)
        if not match:
            continue
        key, labels, value = match.groups()
        if key == "num_requests_waiting_by_reason":
            reason = re.search(r'(?:\{|,)reason="(capacity|deferred)"', labels or "")
            if not reason:
                continue
            key = reason[1]
        elif key in ("num_requests_running", "num_requests_waiting"):
            key = key.removeprefix("num_requests_")
        elif key not in COUNTERS and key != "kv_cache_usage_perc":
            continue
        number = float(value)
        if not math.isfinite(number) or number < 0:
            continue
        if key in COUNTERS or key == "kv_cache_usage_perc":
            # Combining multiple engines could hide a reset in one of them.
            metrics[key] = None if key in metrics else number
        else:
            metrics[key] = metrics.get(key, 0) + number
    return {k: v for k, v in metrics.items() if v is not None}


def sample_backend(url, path, stop):
    with path.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            try:
                with urlopen(url.rstrip("/") + "/metrics", timeout=SCRAPE_TIMEOUT_S) as response:
                    metrics = queue_metrics(response.read().decode())
            except (OSError, HTTPException, ValueError):
                metrics = {}
            print(json.dumps({"time": time.monotonic(), "unix_s": time.time(), **metrics}), file=stream, flush=True)
            stop.wait(SAMPLE_INTERVAL_S)


def summarize(samples):
    """Compute rates over observed intervals, excluding missing samples and server resets."""
    report = {"polls": len(samples), "reset_intervals": 0}
    for key in GAUGES:
        values = [row[key] for row in samples if key in row]
        report[key] = {"n": len(values), "mean": sum(values) / len(values), "peak": max(values)} if values else None

    delta = dict.fromkeys(COUNTERS, 0.0)
    seconds = dict.fromkeys(COUNTERS, 0.0)
    for prev, curr in pairwise(samples):
        elapsed = curr["time"] - prev["time"]
        common = prev.keys() & curr.keys() & set(COUNTERS)
        if any(curr[key] < prev[key] for key in common):
            report["reset_intervals"] += 1
            continue
        if not common.issuperset(QUEUE_HISTOGRAM):
            common.difference_update(QUEUE_HISTOGRAM)
        for key in common:
            delta[key] += curr[key] - prev[key]
            seconds[key] += elapsed

    report["counter_window_s"] = {key: duration or None for key, duration in seconds.items()}
    report["preemptions"] = delta["num_preemptions_total"] if seconds["num_preemptions_total"] else None
    for key in ("prompt_tokens", "generation_tokens"):
        total = key + "_total"
        report[key + "_per_s"] = delta[total] / seconds[total] if seconds[total] else None
    total, count = QUEUE_HISTOGRAM
    report["queue_observations"] = delta[count] if seconds[count] else None
    report["mean_queue_ms"] = 1000 * delta[total] / delta[count] if delta[count] else None
    return report


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.label}-", dir=args.output_dir))
    print(f"Private results in {run_dir}", flush=True)
    stop = Event()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            role: pool.submit(sample_backend, url, run_dir / f"{role}.jsonl", stop)
            for role, url in (("prefill", args.prefill_url), ("decode", args.decode_url))
        }
        try:
            stop.wait(args.duration)
        except KeyboardInterrupt:
            print("Monitoring stopped. Summarizing samples collected so far.")
        finally:
            end = time.monotonic()
            stop.set()

    report = {"label": args.label, "duration_s": end - start}
    for role, job in jobs.items():
        job.result()
        rows = (run_dir / f"{role}.jsonl").read_text(encoding="utf-8").splitlines()
        report[role] = summarize([row for row in map(json.loads, rows) if row["time"] <= end])
    summary = json.dumps(report, indent=2)
    (run_dir / "summary.json").write_text(summary, encoding="utf-8")
    print(summary)
    if any(report[role][reason] is None for role in jobs for reason in ("capacity", "deferred")):
        print("Missing queue samples. Check both /metrics endpoints and run a longer test.")


if __name__ == "__main__":
    main()
