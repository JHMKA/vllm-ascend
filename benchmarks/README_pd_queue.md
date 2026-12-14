# Experimental queue scheduling for one prefiller and one decoder

This experiment targets vLLM-Ascend v0.26.0rc1 with vLLM v0.26.0, one DP rank per engine, FCFS and a KV connector. All changes are off by default. No kernel, worker, proxy or transfer format changes are required.

## Start with the prefiller

Keep the decoder unchanged. Merge this field into the prefiller's existing JSON if it already has an `--additional-config` option. Restart the process after changing Python files or options.

```shell
--additional-config '{"scheduler_config":{"pd_queue_config":{"enabled":true}}}'
```

Confirm the server uses the modified plugin. The engine log should show `PDQueue enabled role=kv_producer`, the effective scheduler, sequence cap, token budget and settings. Check the import path inside the serving environment if the log is missing.

```shell
python -c "import vllm, vllm_ascend.core.pd_queue as q; print(vllm.__version__, q.__file__)"
```

The normal scheduler serves running sequences first. FCFS revisits deferred requests before the ordinary queue. A remote KV load can reserve blocks without taking a running slot or consuming local token budget in that step. With one replica on each side, changing the proxy's instance ranking cannot move work to another replica.

### Prefill experiment

When the head fits, the default experiment leaves it in place. When it would be split, the scheduler examines a bounded prefix for one or two whole prompts that fit the remaining budget. Only the first choice is moved. The scheduler recomputes the next choice from the actual residual. Lengths are conservative estimates, especially with prefix caching. Scoring never invokes the connector. For example, MooncakeHybrid can truncate the producer prompt to N−1 during matching.

| Setting | Default | Behavior |
| --- | --- | --- |
| `prefill_lookahead` | 16 | Inspect at most this many entries including the head, from 1 to 64. |
| `prefill_max_bypasses` | 2 | Maximum promotions past the same ordinary queue head. A failed allocation retains the limit. |
| `prefill_min_tail` | 128 | If a nonempty batch has fewer tokens left and no selected request fits, close the batch before splitting a fresh request. Zero disables this. |
| `prefill_max_wait_ms` | 0 | If positive, stop bypassing an oldest request once it reaches this age. This is a promotion cutoff, not an end-to-end deadline. |
| `prefill_short_first` | false | Optionally favor the shortest fitting prompt even if the head fits. Evaluate long prompts separately. |

The bypass limit protects the current head. Requests deeper in the window can experience more overtakes. Preempted and partially computed requests form barriers. No queue scan touches running or skipped work. Logs report cumulative selection changes and early batch stops. Monitor throughput because unused tails can increase the batch count. If throughput drops, try `prefill_min_tail=0` with all other settings fixed.

For a separate short-first trial on P, use the following setting. A lower median may come at a higher P95 or P99. Under sustained saturation, rearranging a fixed amount of work cannot guarantee a lower mean.

```shell
--additional-config '{"scheduler_config":{"pd_queue_config":{"enabled":true,"prefill_short_first":true}}}'
```

### Optional decode experiment

Only test this on D if transfer bursts coincide with high inter-token latency or stalls. Start with P unchanged to isolate the effect.

```shell
--additional-config '{"scheduler_config":{"pd_queue_config":{"enabled":true,"decode_max_inflight":8,"decode_max_starts":2,"decode_max_prompt_tokens":0}}}'
```

The decoder rechecks pending remote loads once per scheduling pass that attempts a new async match. The in-flight count is also bounded at admission by free running slots, including slots held by streaming sessions. The optional token limit sums full prompt lengths as a proxy for pressure. Zero disables the token limit. An oversized transfer may proceed alone subject to normal allocation checks. Completed loads and local chunks retain their regular handling. The deferral counter includes repeated attempts.

Delaying D can increase P block retention and TTFT. Stop this experiment if transfer timeouts, expired producer blocks, failures or tail latencies increase. The policy does not change the cost of an individual decode step. It supports the standard sync and async scheduler paths and the existing D recompute path. Do not combine it with priority, balance, short-request-first, batch-job, profiling or other custom schedulers.

## Compare on a fixed workload

1. Establish a baseline with the options absent, then repeat with only P enabled. Keep the input order, tokenizer, EOS behavior, concurrency, proxy, cache settings and token budget fixed. Run a short correctness check first, including a long prompt, mixed lengths and cancellation. With greedy sampling, compare output token IDs and finish reasons against the baseline.
2. After warmup, start the original streaming client separately. In a second shell with access to the two engines, run the sampler during the same measurement window. Change the label for each deployment. Labels only identify runs.
3. Compare client TTFT, TPOT, inter-token latency and end-to-end P50/P95/P99 by input length. Keep the same number of completed requests, account for errors and timeouts, and compare actual generated lengths, requests/s and output tokens/s. Repeat at low and high load. If testing fixed arrival rates, also record client-side queue time.
4. Compare P prompt tokens/s and capacity backlog against D running, deferred, preemptions and KV utilization. Deferred includes blocked grammar and LoRA work. Engine queue means are computed from completed histogram observations and exclude proxy time. A drop in one engine queue alone does not establish lower client latency.
5. Roll back by removing `pd_queue_config` and restarting the affected process. Leave the other engine and proxy unchanged.

```shell
python benchmarks/bench_pd_queue.py --label baseline --duration 300 \
  --prefill-url http://127.0.0.1:13730 --decode-url http://127.0.0.1:13740
```

The sampler uses the standard library and polls each engine's `/metrics` about once per second. It generates no inference requests. Use `--label p`, `d` or `both` on later runs. Each invocation creates a separate directory under `benchmarks/results/` with two JSONL traces and `summary.json`. KV usage is a fraction. Missing metrics are null. Counter reset intervals are excluded.

## CPU regression checks

In the matching development environment, run the following tests.

```shell
python -m pytest -q tests/ut/core/test_pd_queue.py tests/ut/core/test_pd_queue_schedule.py \
  tests/ut/test_bench_pd_queue.py tests/ut/patch/platform/test_kv_delivery_preemption.py
```

The deterministic 2,048-prompt replay in `test_pd_queue.py` checks token conservation and counts splits at a 16,384-token budget. It assumes a saturated text queue without cache hits and omits model execution, hybrid truncation, network transfer and token generation. It cannot estimate NPU latency.
