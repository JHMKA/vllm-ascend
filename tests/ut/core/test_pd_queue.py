# SPDX-License-Identifier: Apache-2.0
"""Rank-local PD queue CPU tests using vLLM's actual FCFS queue."""

import time
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.core.pd_queue import DecodeWindow, PDQueueConfig, PrefillWindow


class _Request:
    def __init__(self, name, length, status=RequestStatus.WAITING):
        self.request_id = name
        self.num_prompt_tokens = length
        self.num_computed_tokens = 0
        self.num_output_tokens = 0
        self.num_preemptions = 0
        self.arrival_time = time.time()
        self.status = status


def _queue(*lengths):
    queue = create_request_queue(SchedulingPolicy.FCFS)
    for idx, length in enumerate(lengths):
        queue.add_request(_Request(str(idx), length))
    return queue


def _config(role="kv_producer", dp=1, policy="fcfs", cls=None):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        scheduler_config=SimpleNamespace(policy=policy, scheduler_cls=cls),
    )


def test_nested_config_defaults_and_activation():
    assert SchedulerConfig({}, False).pd_queue_config is None
    assert not PDQueueConfig.parse({}).enabled
    extensions = SchedulerConfig({"scheduler_config": {"pd_queue_config": {"enabled": True}}}, False)
    for role in ("kv_producer", "kv_consumer"):
        extensions.pd_queue_config.validate_runtime(_config(role), extensions)
    extensions.recompute_scheduler_enable = True
    extensions.pd_queue_config.validate_runtime(
        _config("kv_consumer", cls="vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler"), extensions
    )
    extensions.short_request_first_config.enabled = True
    with pytest.raises(ValueError, match="conflicts"):
        extensions.pd_queue_config.validate_runtime(_config(), extensions)


@pytest.mark.parametrize("config", [_config("kv_both"), _config(dp=2), _config(policy="priority"), _config(cls="X")])
def test_reject_incompatible_schedulers(config):
    with pytest.raises(ValueError, match="pd_queue_config"):
        PDQueueConfig(enabled=True).validate_runtime(config, SchedulerConfig({}, False))


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"enabled": "false"},
        {"prefill_lookahead": 65},
        {"prefill_max_bypasses": 0},
        {"decode_max_inflight": -1},
        {"decode_max_starts": True},
        {"decode_max_prompt_tokens": 1.5},
        {"typo": 1},
    ],
)
def test_invalid_limits(raw):
    with pytest.raises(ValueError, match="pd_queue_config"):
        PDQueueConfig.parse(raw)


def test_pack_only_leaves_fitting_head_alone_and_uses_largest_fit_for_residual():
    policy = PrefillWindow(PDQueueConfig())
    queue = _queue(6000, 4800, 700, 2100, 900)
    assert not policy.prepare(queue, 8192, 0, batch_started=False)
    assert queue.pop_request().num_prompt_tokens == 6000
    assert not policy.prepare(queue, 2192, 0, batch_started=True)
    assert queue.pop_request().num_prompt_tokens == 2100
    assert policy.prepare(queue, 92, 0, batch_started=True)
    assert [r.num_prompt_tokens for r in queue] == [4800, 700, 900]


def test_pair_can_beat_largest_single_fit_without_pinning_a_second_request():
    policy = PrefillWindow(PDQueueConfig())
    queue = _queue(6000, 3500, 1900, 2100)
    assert not policy.prepare(queue, 4000, 0, batch_started=True)
    assert queue.pop_request().num_prompt_tokens == 1900
    assert not policy.prepare(queue, 2100, 0, batch_started=True)
    assert queue.pop_request().num_prompt_tokens == 2100
    assert queue.peek_request().num_prompt_tokens == 6000
    policy = PrefillWindow(PDQueueConfig(prefill_max_bypasses=1))
    queue = _queue(6000, 3500, 1900, 2100)
    assert not policy.prepare(queue, 4000, 0, batch_started=True)
    assert queue.peek_request().num_prompt_tokens == 3500


def test_shortest_then_best_fit_preserves_ties_and_respects_window():
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True, prefill_lookahead=4))
    queue = _queue(6000, 1200, 1200, 2700, 400)
    assert not policy.prepare(queue, 8192, 0, batch_started=False)
    assert queue.pop_request().request_id == "1"
    assert not policy.prepare(queue, 3000, 0, batch_started=True)
    assert queue.pop_request().request_id == "3"
    assert not policy.prepare(queue, 6500, 0, batch_started=True)
    assert queue.pop_request().request_id == "0"
    assert [r.request_id for r in queue] == ["2", "4"]
    assert policy.promotions == 2


def test_prefill_progress_under_endless_short_arrivals():
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True, prefill_max_bypasses=2))
    queue = _queue(7500)
    for i in range(3):
        queue.add_request(_Request(f"new-{i}", 100))
        policy.prepare(queue, 16384, 0, batch_started=False)
        selected = queue.pop_request()
    assert selected.request_id == "0"


def test_allocation_retries_cannot_refresh_a_heads_bypass_limit():
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True, prefill_max_bypasses=2))
    queue = _queue(8192, 512, 512, 512, 512)
    head = queue.peek_request()
    for _ in range(2):
        policy.prepare(queue, 16384, 0, batch_started=False)
        promoted = queue.peek_request()
        # Retrying a failed allocation must not spend a second credit.
        policy.prepare(queue, 16384, 0, batch_started=False)
        assert queue.pop_request() is promoted
    for _ in range(4):
        policy.prepare(queue, 16384, 0, batch_started=False)
        assert queue.peek_request() is head
    assert queue.pop_request() is head
    assert policy.promotions == 2


def test_old_head_and_recovery_are_barriers():
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True, prefill_max_wait_ms=1000))
    queue = _queue(4096, 1024)
    queue.peek_request().arrival_time -= 2
    policy.prepare(queue, 8192, 0, batch_started=False)
    assert queue.pop_request().request_id == "0"
    for attr, value in [
        ("status", RequestStatus.PREEMPTED),
        ("num_preemptions", 1),
        ("num_computed_tokens", 1),
        ("num_output_tokens", 1),
    ]:
        queue = _queue(4096, 2048, 512)
        setattr(list(queue)[1], attr, value)
        for _ in range(2):
            policy.prepare(queue, 8192, 0, batch_started=False)
            assert queue.pop_request().num_prompt_tokens != 512


def test_tiny_residual_cannot_stall_an_empty_batch():
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True, prefill_min_tail=128))
    queue = _queue(4096, 256)
    assert policy.prepare(queue, 64, 0, batch_started=True)
    assert not policy.prepare(queue, 64, 0, batch_started=False)
    assert not policy.prepare(queue, 512, 128, batch_started=True)
    assert queue.peek_request().request_id == "0"
    queue.add_request(_Request("fits", 64))
    assert not policy.prepare(queue, 64, 0, batch_started=True)
    assert queue.pop_request().request_id == "fits"


def test_cancellation_and_batched_removal_do_not_leave_shadow_requests():
    queue = _queue(4000, 200, 100, 1000)
    policy = PrefillWindow(PDQueueConfig(prefill_short_first=True))
    policy.prepare(queue, 4096, 0, batch_started=False)
    queue.remove_request(queue.peek_request())
    queue.remove_requests(list(queue)[1:])
    assert not policy.prepare(queue, 4096, 0, batch_started=False)
    assert queue.pop_request().request_id == "0"
    assert not queue


def _engine(*pending, slots=8):
    return SimpleNamespace(current_step=1, max_num_running_reqs=slots, _inflight_prefills=set(pending))


def test_decode_accounts_for_live_remote_loads_but_not_local_chunks():
    policy = DecodeWindow(PDQueueConfig(decode_max_inflight=2, decode_max_starts=2))
    remote = _Request("remote", 3200, RequestStatus.WAITING_FOR_REMOTE_KVS)
    engine = _engine(remote, _Request("partial", 4096, RequestStatus.RUNNING))
    candidate = _Request("next", 100)
    assert not policy.should_defer(engine, candidate, num_running=0)
    assert policy.should_defer(engine, candidate, num_running=0)
    # Aborted and unallocated requests must not leak credit into later steps.
    engine._inflight_prefills.remove(remote)
    engine.current_step += 1
    assert not policy.should_defer(engine, candidate, num_running=0)
    assert not policy.should_defer(engine, candidate, num_running=0)
    assert policy.should_defer(engine, candidate, num_running=0)


def test_decode_limits_launches_and_respects_streaming_slots():
    policy = DecodeWindow(PDQueueConfig(decode_max_starts=1))
    engine = _engine()
    request = _Request("r", 500)
    assert not policy.should_defer(engine, request, 0)
    assert policy.should_defer(engine, request, 0)
    policy = DecodeWindow(PDQueueConfig())
    assert not policy.should_defer(engine, request, 7)
    assert policy.should_defer(engine, request, 7)


def test_token_pressure_allows_one_oversized_transfer_and_recovers_after_completion():
    policy = DecodeWindow(PDQueueConfig(decode_max_prompt_tokens=4096))
    ready = _Request("previous", 3000, RequestStatus.WAITING_FOR_REMOTE_KVS)
    engine = _engine(ready)
    assert policy.should_defer(engine, _Request("next", 2048), 0)
    ready.status = RequestStatus.RUNNING
    engine.current_step += 1
    assert not policy.should_defer(engine, _Request("large", 7500), 1)
    assert policy.should_defer(engine, _Request("small", 100), 1)


def _replay(lengths, policy):
    """Saturated text-only token accounting. No device or timing model."""
    queue = _queue(*lengths)
    budget = 16384
    splits = batches = scheduled = remaining = 0
    completed = set()
    while queue or remaining:
        batches += 1
        left = budget - remaining
        remaining = 0
        while queue and left:
            if policy and policy.prepare(queue, left, 0, batch_started=left != budget):
                break
            request = queue.pop_request()
            assert request.request_id not in completed
            completed.add(request.request_id)
            remaining = max(0, request.num_prompt_tokens - left)
            splits += int(remaining > 0)
            left = max(0, left - request.num_prompt_tokens)
        assert 0 <= left < budget
        scheduled += budget - left
    assert scheduled == sum(lengths)
    assert len(completed) == len(lengths)
    return batches, splits


def test_mixed_length_replay_preserves_work_and_reduces_partial_chunks():
    # Deterministic synthetic prompts with no prefix reuse, not a latency test.
    lengths = [256 + 64 * ((i * 53 + i // 7) % 113) for i in range(2048)]
    baseline = _replay(lengths, None)
    packed = _replay(lengths, PrefillWindow(PDQueueConfig()))
    assert packed[1] < baseline[1]
    assert packed[0] <= baseline[0] + 1
