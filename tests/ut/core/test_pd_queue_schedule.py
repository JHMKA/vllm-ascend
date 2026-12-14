# SPDX-License-Identifier: Apache-2.0
"""Exercise the Ascend waiting loops with CPU-only cache and connector doubles."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import RequestStatus

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.core.pd_queue import DecodeWindow, PDQueueConfig, PrefillWindow
from vllm_ascend.core.recompute_scheduler import RecomputeScheduler
from vllm_ascend.patch.platform import patch_balance_schedule as balance
from vllm_ascend.patch.platform.patch_kv_delivery_preemption import KVDeliveryScheduler


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("enabled", [False, True])
def test_install_only_on_requested_role(monkeypatch, role, enabled):
    def initialize(scheduler, *_args):
        scheduler.max_num_running_reqs = 256
        scheduler.max_num_scheduled_tokens = 16384

    additional = {"scheduler_config": {"pd_queue_config": {"enabled": enabled}}}
    extensions = SchedulerConfig(additional, False)
    config = SimpleNamespace(
        additional_config=additional,
        kv_transfer_config=SimpleNamespace(kv_role=role, is_kv_producer=role == "kv_producer"),
    )
    monkeypatch.setattr(KVDeliveryScheduler, "__init__", initialize)
    monkeypatch.setattr(balance, "init_ascend_config", lambda _: SimpleNamespace(scheduler_config=extensions))
    monkeypatch.setattr(balance, "_balance_scheduling_enabled", lambda _: False)
    scheduler = balance.BalanceScheduler(config, MagicMock(), MagicMock(), 16)
    assert isinstance(scheduler._pd_prefill, PrefillWindow) == (enabled and role == "kv_producer")
    assert isinstance(scheduler._pd_decode, DecodeWindow) == (enabled and role == "kv_consumer")


class _Request:
    def __init__(self, name, length):
        self.request_id = name
        self.num_prompt_tokens = self.num_tokens = length
        self.num_preemptions = self.num_computed_tokens = self.num_output_tokens = self.num_stale_output_tokens = 0
        self.prefill_stats = None
        self.has_encoder_inputs = False
        self.status = RequestStatus.WAITING


def _engine(cls, monkeypatch):
    s = cls.__new__(cls)
    s.current_step = 0
    s._pause_state = PauseState.UNPAUSED
    s.max_num_scheduled_tokens = 8192
    s.max_num_running_reqs = 8
    s.num_waiting_for_streaming_input = s.max_num_encoder_input_tokens = 0
    s.running = []
    s.policy = SchedulingPolicy.FCFS
    s.waiting = create_request_queue(s.policy)
    s.skipped_waiting = create_request_queue(s.policy)
    s._inflight_prefills = set()
    s.finished_recving_kv_req_ids = set()
    s.failed_recving_kv_req_ids = set()
    s.connector = MagicMock()
    s.connector.get_num_new_matched_tokens.side_effect = lambda req, local: (req.num_tokens - 1, True)
    s.connector_prefix_cache_stats = s.lora_config = s.ec_connector = s.dynamic_sd_lookup = None
    s.is_kv_producer = s.has_mamba_layers = s.need_mamba_block_aligned_split = False
    s.needs_kv_cache_zeroing = s.is_encoder_decoder = s.use_v2_model_runner = s.defer_block_free = s.log_stats = False
    s.num_spec_tokens = s.num_lookahead_tokens = 0
    s.scheduler_reserve_full_isl = True
    s.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0, enable_chunked_prefill=True)
    s.kv_cache_manager = MagicMock()
    s.kv_cache_manager.get_computed_blocks.return_value = ([], 0, 0)
    s.kv_cache_manager.take_kv_cache_block_copies.return_value = (None, None)
    s.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    s._inflight_prefill_reserved_blocks = lambda: 0
    s.encoder_cache_manager = MagicMock()
    s.prev_step_scheduled_req_ids = set()
    s.finished_req_ids = set()
    s.reset_preempted_req_ids = set()
    s._update_after_schedule = MagicMock()
    s._make_cached_request_data = MagicMock()
    s._build_kv_connector_meta = MagicMock()
    monkeypatch.setattr(NewRequestData, "from_request", MagicMock())
    return s


@pytest.mark.parametrize("enabled", [False, True])
def test_actual_prefill_budget_and_no_extra_connector_probes(monkeypatch, enabled):
    s = _engine(KVDeliveryScheduler, monkeypatch)
    if enabled:
        s._pd_prefill = PrefillWindow(PDQueueConfig())
    s.connector.get_num_new_matched_tokens.side_effect = lambda *_: (0, False)
    for key, length in (("first", 6000), ("split", 4800), ("fits", 2100)):
        s.waiting.add_request(_Request(key, length))

    output = s.schedule()
    assert output.num_scheduled_tokens == ({"first": 6000, "fits": 2100} if enabled else {"first": 6000, "split": 2192})
    assert s.connector.get_num_new_matched_tokens.call_count == 2
    assert s.waiting.peek_request().request_id == ("split" if enabled else "fits")


@pytest.mark.parametrize("cls", [KVDeliveryScheduler, RecomputeScheduler])
def test_async_admission_resumes_ready_request_behind_throttled_skip(monkeypatch, cls):
    s = _engine(cls, monkeypatch)
    s._pd_decode = DecodeWindow(PDQueueConfig(decode_max_inflight=1))
    first, second = _Request("first", 100), _Request("second", 100)
    s.waiting.add_request(first)
    s.waiting.add_request(second)
    assert s.schedule().total_num_scheduled_tokens == 0
    assert list(s.skipped_waiting) == [first]
    assert list(s.waiting) == [second]
    assert s.connector.update_state_after_alloc.call_count == 1

    # A skipped request (e.g. LoRA) becomes eligible for a new transfer
    # before an already-completed receive has been promoted. Do not deadlock.
    retry = _Request("skipped", 256)
    s.skipped_waiting.prepend_request(retry)
    s.finished_recving_kv_req_ids.add(first.request_id)
    assert s.schedule().num_scheduled_tokens == {"first": 1}
    assert list(s.skipped_waiting) == [retry]
    assert list(s.waiting) == [second]
    assert not s.finished_recving_kv_req_ids
    assert first.status == RequestStatus.RUNNING
    assert retry.status == second.status == RequestStatus.WAITING
