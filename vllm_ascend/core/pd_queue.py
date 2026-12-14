# SPDX-License-Identifier: Apache-2.0
"""Optional, rank-local admission policies for disaggregated prefill and decode."""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from itertools import islice
from operator import attrgetter
from typing import TYPE_CHECKING

from vllm.logger import logger
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.request_queue import RequestQueue
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

    from vllm_ascend.ascend_config import SchedulerConfig


_MAX_LOOKAHEAD = 64
_MS_PER_SECOND = 1000
_LOG_INTERVAL_S = 10


@dataclass(frozen=True)
class PDQueueConfig:
    """Settings for scheduler_config.pd_queue_config. Integer limits are per rank."""

    enabled: bool = False
    prefill_short_first: bool = False
    prefill_lookahead: int = 16
    prefill_max_bypasses: int = 2
    prefill_max_wait_ms: int = 0
    prefill_min_tail: int = 128
    decode_max_inflight: int = 8
    decode_max_starts: int = 2
    decode_max_prompt_tokens: int = 0

    @classmethod
    def parse(cls, raw: dict) -> PDQueueConfig:
        if not isinstance(raw, dict):
            raise ValueError("pd_queue_config must be a dict")
        unknown = set(raw) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown pd_queue_config keys: {sorted(unknown)}")
        config = cls(**raw)
        for name, value in vars(config).items():
            if name in {"enabled", "prefill_short_first"}:
                if type(value) is not bool:
                    raise ValueError(f"pd_queue_config.{name} must be a boolean")
                continue
            minimum = 0 if name in {"decode_max_prompt_tokens", "prefill_max_wait_ms", "prefill_min_tail"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"pd_queue_config.{name} must be an integer >= {minimum}")
        if config.prefill_lookahead > _MAX_LOOKAHEAD:
            raise ValueError(f"pd_queue_config.prefill_lookahead must be <= {_MAX_LOOKAHEAD}")
        return config

    def validate_runtime(self, config: VllmConfig, extensions: SchedulerConfig) -> None:
        if not self.enabled:
            return
        role = getattr(config.kv_transfer_config, "kv_role", None)
        if role not in {"kv_producer", "kv_consumer"} or config.parallel_config.data_parallel_size != 1:
            raise ValueError("pd_queue_config requires a disaggregated kv_producer or kv_consumer with DP=1")
        if config.scheduler_config.policy != "fcfs":
            raise ValueError("pd_queue_config requires fcfs")
        if (
            extensions.enable_balance_scheduling
            or extensions.short_request_first_config.enabled
            or extensions.batch_job_sched_config.enabled
            or extensions.profiling_chunk_config.enabled
        ):
            raise ValueError(
                "pd_queue_config conflicts with balance, short-request-first, batch or profiling scheduling"
            )
        scheduler_cls = config.scheduler_config.scheduler_cls
        if scheduler_cls is not None and not (
            role == "kv_consumer"
            and extensions.recompute_scheduler_enable
            and scheduler_cls
            in {
                "vllm_ascend.core.recompute_scheduler.RecomputeScheduler",
                "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler",
            }
        ):
            raise ValueError("pd_queue_config cannot override a custom scheduler")


def _fresh(request: Request) -> bool:
    return (
        request.status == RequestStatus.WAITING
        and not request.num_computed_tokens
        and not request.num_output_tokens
        and not request.num_preemptions
    )


class PrefillWindow:
    """Promote a prompt that fits this step, within a bounded FIFO prefix."""

    def __init__(self, config: PDQueueConfig):
        self.config = config
        self._head_id: str | None = None
        self._promoted_id: str | None = None
        self._bypasses = 0
        self.promotions = 0
        self.tail_stops = 0
        self._next_log = time.monotonic() + _LOG_INTERVAL_S

    def _choose(self, queue: RequestQueue, head: Request, limit: int) -> Request:
        # Never probe the connector here. Hybrid models can mutate the prompt.
        candidates = []
        for candidate in islice(queue, 1, self.config.prefill_lookahead):
            if not _fresh(candidate):
                break
            if candidate.num_prompt_tokens <= limit:
                candidates.append(candidate)
        if not candidates:
            return head
        by_length = attrgetter("num_prompt_tokens")
        if head.num_prompt_tokens <= limit:
            shortest = min(candidates, key=by_length)
            return shortest if shortest.num_prompt_tokens < head.num_prompt_tokens else head

        best = max(candidates, key=by_length)
        best_size = best.num_prompt_tokens
        if self.config.prefill_max_bypasses - self._bypasses < 2 or best_size == limit:
            return best
        # Compare with the closest two-prompt fit in O(W log W). Commit only
        # the first choice. The next iteration sees the real remaining budget
        # after cache hits, hybrid truncation and normal allocation checks.
        candidates.sort(key=by_length)
        left, right = 0, len(candidates) - 1
        while left < right:
            size = candidates[left].num_prompt_tokens + candidates[right].num_prompt_tokens
            if size > limit:
                right -= 1
            else:
                if size > best_size:
                    best_size = size
                    best = candidates[left]
                left += 1
        return best

    def prepare(self, queue: RequestQueue, budget: int, chunk_limit: int, *, batch_started: bool) -> bool:
        """Choose the front request. Return True only to close a tiny batch tail."""
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + _LOG_INTERVAL_S
            logger.info("PDQueue P cumulative promotions=%d tail_stops=%d", self.promotions, self.tail_stops)
        head = queue.peek_request()
        # A failed allocation may leave a promoted request at the front.
        # Retry it in place and keep protecting the same original head.
        if not _fresh(head) or head.request_id == self._promoted_id:
            return False
        if self._head_id != head.request_id:
            self._bypasses = 0
            self._head_id = head.request_id
        self._promoted_id = None
        limit = min(budget, chunk_limit) if chunk_limit > 0 else budget
        # vLLM Request.arrival_time uses the wall clock, unlike schedule() timestamps.
        max_wait = self.config.prefill_max_wait_ms
        aged = max_wait and (time.time() - head.arrival_time) * _MS_PER_SECOND >= max_wait
        best = head
        fill_tail = head.num_prompt_tokens > limit
        if (
            (fill_tail or self.config.prefill_short_first)
            and not aged
            and self._bypasses < self.config.prefill_max_bypasses
            and len(queue) > 1
        ):
            best = self._choose(queue, head, limit)

        if best is not head:
            # Reorder before peek; the standard FCFS queue still owns removal,
            # cancellation and preemption. Ties preserve arrival order.
            queue.remove_request(best)
            queue.prepend_request(best)
            self._promoted_id = best.request_id
            self._bypasses += 1
            self.promotions += 1
        elif batch_started and budget < self.config.prefill_min_tail and head.num_prompt_tokens > budget:
            self.tail_stops += 1
            return True
        return False


class DecodeWindow:
    """Budget new async KV reservations without blocking completed transfers."""

    def __init__(self, config: PDQueueConfig):
        self.config = config
        self._step = -1
        self._pending = 0
        self._tokens = 0
        self._starts = 0
        self.deferrals = 0
        self._next_log = time.monotonic() + _LOG_INTERVAL_S

    def should_defer(self, scheduler: Scheduler, request: Request, num_running: int) -> bool:
        # Called only for actual async matches, just before admission. Rebuild
        # once per step from the scheduler's authoritative set. This accounts
        # for completion, abort and failed transfers without shadow request IDs.
        if self._step != scheduler.current_step:
            self._step = scheduler.current_step
            self._starts = self._pending = self._tokens = 0
            for pending in scheduler._inflight_prefills:
                if pending.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    self._pending += 1
                    self._tokens += pending.num_prompt_tokens

            now = time.monotonic()
            if now >= self._next_log:
                self._next_log = now + _LOG_INTERVAL_S
                logger.info("PDQueue D pending=%d cumulative deferrals=%d", self._pending, self.deferrals)

        free_slots = scheduler.max_num_running_reqs - num_running
        limit = self.config.decode_max_prompt_tokens
        # An oversized singleton must make progress. The original KV block
        # reservation and allocation checks still have the final say.
        if (
            self._pending >= min(free_slots, self.config.decode_max_inflight)
            or self._starts >= self.config.decode_max_starts
            or (limit and self._pending and self._tokens + request.num_prompt_tokens > limit)
        ):
            self.deferrals += 1
            return True

        # Async loads cost zero local tokens. Reserve a credit before the
        # allocation. Allocation failure ends this pass and next step recounts.
        self._starts += 1
        self._pending += 1
        self._tokens += request.num_prompt_tokens
        return False
