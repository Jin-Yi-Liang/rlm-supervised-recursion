"""Collect model usage, tool attempts and task outcomes."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from time import perf_counter_ns
from uuid import uuid4

from rlm.supervised_rlm.pricing import Cost, summarize_case
from rlm.supervised_rlm.schemas import AgentRole, TaskRecord, TaskStatus
from rlm.supervised_rlm.storage import serialize, write_json


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    source: str = "UNAVAILABLE"
    reasoning_tokens: int | None = None
    prompt_cache_hit_tokens: int | None = None
    prompt_cache_miss_tokens: int | None = None

    @classmethod
    def from_provider(cls, usage: dict | None) -> "TokenUsage":
        if usage is None:
            return cls()
        prompt = usage.get("prompt_tokens")
        hit = usage.get("prompt_cache_hit_tokens")
        if hit is None:
            hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        miss = usage.get("prompt_cache_miss_tokens")
        if miss is None and prompt is not None and hit is not None:
            miss = prompt - hit
        return cls(
            prompt,
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
            "PROVIDER",
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            hit,
            miss,
        )


@dataclass(frozen=True)
class LLMCallRecord:
    request_id: str
    task_id: str
    agent_role: AgentRole
    model: str
    duration_ms: float
    success: bool
    finish_reason: str | None
    usage: TokenUsage
    candidate_version: int | None
    reasoning_present: bool = False
    actual_model: str | None = None
    provider_response_id: str | None = None
    provider_request_id: str | None = None
    service_tier: str | None = None
    error_kind: str | None = None
    http_status: int | None = None
    pricing_version: str | None = None
    cost: Cost | None = None

    @property
    def cached_input_tokens(self) -> int | None:
        cached = self.usage.prompt_cache_hit_tokens
        if cached is None and self.pricing_version and self.usage.input_tokens is not None:
            return 0
        return cached

    def openai_record(self) -> dict:
        cached = self.cached_input_tokens
        prompt = self.usage.input_tokens
        return {
            **{key: value for key, value in asdict(self).items() if key != "cost"},
            "role": self.agent_role,
            "latency_ms": self.duration_ms,
            "requested_model": self.model,
            "input_tokens": prompt,
            "cached_input_tokens": cached,
            "uncached_input_tokens": prompt - cached
            if prompt is not None and cached is not None
            else None,
            "output_tokens": self.usage.output_tokens,
            "reasoning_tokens": self.usage.reasoning_tokens,
            "total_tokens": self.usage.total_tokens,
            "cost_status": "calculated" if self.cost is not None else "unavailable",
            **(
                self.cost.as_dict()
                if self.cost is not None
                else {key: None for key in Cost().as_dict()}
            ),
        }


LEGACY_LLM_FIELDS = (
    "request_id",
    "task_id",
    "agent_role",
    "model",
    "duration_ms",
    "success",
    "finish_reason",
    "usage",
    "candidate_version",
    "reasoning_present",
)


@dataclass(frozen=True)
class ToolCallRecord:
    tool_call_id: str
    task_id: str
    agent_role: AgentRole
    tool_name: str
    protocol_valid: bool
    tool_known: bool
    arguments_valid: bool
    executed: bool
    execution_success: bool | None
    duration_ms: float
    error_code: str | None
    semantic_correct: bool | None = None


@dataclass(frozen=True)
class CandidateEvent:
    task_id: str
    candidate_version: int
    submission_id: str
    status: str
    duration_ms: float
    error: str | None = None


@dataclass(frozen=True)
class RoleMetricsSnapshot:
    llm_calls: int
    llm_failures: int
    input_tokens: int | None
    output_tokens: int | None
    token_usage_coverage: float | None
    reasoning_tokens: int | None
    prompt_cache_hit_tokens: int | None
    prompt_cache_miss_tokens: int | None
    length_finishes: int
    step_limits_reached: int
    llm_duration_ms: float
    agent_duration_ms: float


@dataclass(frozen=True)
class RunMetricsSnapshot:
    run_id: str
    run_status: str
    wall_time_ms: float
    llm_calls: int
    llm_failures: int
    input_tokens: int | None
    output_tokens: int | None
    token_usage_coverage: float | None
    reasoning_tokens: int | None
    prompt_cache_hit_tokens: int | None
    prompt_cache_miss_tokens: int | None
    length_finishes: int
    step_limits_reached: int
    tool_calls: int
    tool_protocol_valid: int
    tool_arguments_valid: int
    tool_executed: int
    tool_execution_success: int
    tool_semantic_evaluated: int
    tool_semantic_correct: int
    candidates_submitted: int
    candidates_aborted: int
    candidates_invalid: int
    candidates_accepted: int
    completed_tasks: int
    failed_tasks: int
    total_tasks: int
    roles: dict[str, RoleMetricsSnapshot]


def elapsed(started: int) -> float:
    return (perf_counter_ns() - started) / 1_000_000


class MetricsCollector:
    def __init__(self, folder: Path, run_id: str):
        self.folder = folder
        self.run_id = run_id
        self.started = perf_counter_ns()
        self.finished_ms: float | None = None
        self.llm: list[LLMCallRecord] = []
        self.tools: list[ToolCallRecord] = []
        self.candidates: dict[tuple[str, int, str], CandidateEvent] = {}
        self.step_limits: Counter[AgentRole] = Counter()
        self.agent_steps: Counter[AgentRole] = Counter()
        self.child_sessions: set[str] = set()
        self.accepted: set[tuple[str, int]] = set()
        self.phase_times: Counter = Counter()
        self.seen: set[str] = set()
        self.lock = RLock()

    def event(self, kind: str, fields: object, identity: str | None = None) -> None:
        with self.lock:
            identity = identity or uuid4().hex
            if identity in self.seen:
                return
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as stream:
                print(
                    serialize(
                        {
                            "event_id": identity,
                            "run_id": self.run_id,
                            "event": kind,
                            "utc": datetime.now(UTC).isoformat(),
                            "data": fields,
                        }
                    ),
                    file=stream,
                )
            self.seen.add(identity)

    def record_llm_call(self, record: LLMCallRecord) -> None:
        with self.lock:
            if record.request_id not in self.seen:
                fields = (
                    record.openai_record()
                    if record.pricing_version
                    else {
                        key: value
                        for key, value in asdict(record).items()
                        if key in LEGACY_LLM_FIELDS
                    }
                )
                self.event("llm", fields, record.request_id)
                self.llm.append(record)

    def record_agent_step(self, role: AgentRole, task_id: str, step: int) -> None:
        with self.lock:
            self.agent_steps[role] += 1
            self.event("agent_step", {"role": role, "task_id": task_id, "step": step})

    def openai_summary(self) -> tuple[dict, dict]:
        with self.lock:
            cost = summarize_case(self.llm)
            behavior = {
                "root_steps": self.agent_steps[AgentRole.ROOT],
                "subagent_steps": self.agent_steps[AgentRole.CHILD],
                "subagent_count": len(self.child_sessions),
                "root_agent_ms": self.phase_times[AgentRole.ROOT],
                "subagent_ms_sum": self.phase_times[AgentRole.CHILD],
                "llm_request_ms_sum": sum(call.duration_ms for call in self.llm),
                "tool_execution_ms_sum": sum(tool.duration_ms or 0 for tool in self.tools),
                "python_repl_calls": sum(
                    tool.tool_name == "execute_python" and tool.executed for tool in self.tools
                ),
                "timeout_count": sum(call.error_kind == "timeout" for call in self.llm)
                + sum(tool.error_code == "EXECUTION_TIMEOUT" for tool in self.tools),
                "plan_update_count": len(list((self.folder / "plans").glob("v*.json"))),
            }
            return cost, behavior

    def record_tool_call(self, record: ToolCallRecord) -> None:
        with self.lock:
            if record.tool_call_id not in self.seen:
                self.event("tool", record, record.tool_call_id)
                self.tools.append(record)

    def record_candidate(self, record: CandidateEvent) -> None:
        with self.lock:
            key = (record.submission_id, record.candidate_version, record.status)
            if key not in self.candidates:
                self.event("candidate", record)
                self.candidates[key] = record

    def record_task_state(self, record: TaskRecord) -> None:
        self.event("task_state", record)

    def record_step_limit(self, role: AgentRole, task_id: str) -> None:
        with self.lock:
            self.step_limits[role] += 1
            self.event("step_budget_exhausted", {"role": role, "task_id": task_id})

    def record_acceptance(self, task_id: str, candidate_version: int) -> None:
        with self.lock:
            self.accepted.add((task_id, candidate_version))

    def record_phase(self, role: AgentRole, task_id: str, started: int) -> None:
        with self.lock:
            duration = elapsed(started)
            self.phase_times[role] += duration
            self.event(
                "agent_phase_finished", {"role": role, "task_id": task_id, "duration_ms": duration}
            )

    def role_summary(
        self, calls: list[LLMCallRecord], duration: float = 0, step_limits: int = 0
    ) -> RoleMetricsSnapshot:
        def measured_total(field: str) -> int | None:
            values = [getattr(call.usage, field) for call in calls]
            known = [value for value in values if value is not None]
            return sum(known) if known else None

        measured = sum(
            call.usage.input_tokens is not None and call.usage.output_tokens is not None
            for call in calls
        )
        return RoleMetricsSnapshot(
            len(calls),
            sum(not call.success for call in calls),
            measured_total("input_tokens"),
            measured_total("output_tokens"),
            measured / len(calls) if calls else None,
            measured_total("reasoning_tokens"),
            measured_total("prompt_cache_hit_tokens"),
            measured_total("prompt_cache_miss_tokens"),
            sum(call.finish_reason == "length" for call in calls),
            step_limits,
            sum(call.duration_ms for call in calls),
            duration,
        )

    def get_role_metrics(self, role: AgentRole) -> RoleMetricsSnapshot:
        with self.lock:
            return self.role_summary(
                [item for item in self.llm if item.agent_role == role],
                self.phase_times[role],
                self.step_limits[role],
            )

    def get_task_metrics(self, task_id: str) -> dict:
        with self.lock:
            return {
                "task_id": task_id,
                "roles": {
                    role: self.role_summary(
                        [
                            item
                            for item in self.llm
                            if item.agent_role == role and item.task_id == task_id
                        ]
                    )
                    for role in AgentRole
                },
            }

    def get_run_metrics(self, status: str, records: list[TaskRecord]) -> RunMetricsSnapshot:
        with self.lock:
            usage = self.role_summary(self.llm, step_limits=sum(self.step_limits.values()))
            candidates = Counter(item.status for item in self.candidates.values())
            semantic = [
                item.semantic_correct for item in self.tools if item.semantic_correct is not None
            ]
            return RunMetricsSnapshot(
                self.run_id,
                status,
                self.finished_ms if self.finished_ms is not None else elapsed(self.started),
                usage.llm_calls,
                usage.llm_failures,
                usage.input_tokens,
                usage.output_tokens,
                usage.token_usage_coverage,
                usage.reasoning_tokens,
                usage.prompt_cache_hit_tokens,
                usage.prompt_cache_miss_tokens,
                usage.length_finishes,
                usage.step_limits_reached,
                len(self.tools),
                sum(item.protocol_valid for item in self.tools),
                sum(item.arguments_valid for item in self.tools),
                sum(item.executed for item in self.tools),
                sum(item.execution_success is True for item in self.tools),
                len(semantic),
                sum(semantic),
                candidates["SUBMITTED"],
                candidates["ABORTED"],
                candidates["INVALID"],
                len(self.accepted),
                sum(record.is_accepted() for record in records),
                sum(record.status == TaskStatus.FAILED for record in records),
                len(records),
                {role: self.get_role_metrics(role) for role in AgentRole},
            )

    def finish_run(self, status: str, records: list[TaskRecord]) -> RunMetricsSnapshot:
        self.finished_ms = elapsed(self.started)
        snapshot = self.get_run_metrics(status, records)
        self.export_run(snapshot, self.folder / "metrics.json")
        return snapshot

    def export_run(self, snapshot: RunMetricsSnapshot, path: Path) -> None:
        values = asdict(snapshot)
        values["tool_semantic_accuracy"] = (
            snapshot.tool_semantic_correct / snapshot.tool_semantic_evaluated
            if snapshot.tool_semantic_evaluated
            else None
        )
        values["tool_protocol_rate"] = (
            snapshot.tool_protocol_valid / snapshot.tool_calls if snapshot.tool_calls else None
        )
        values["tool_argument_rate"] = (
            snapshot.tool_arguments_valid / snapshot.tool_calls if snapshot.tool_calls else None
        )
        values["tool_execution_rate"] = (
            snapshot.tool_execution_success / snapshot.tool_executed
            if snapshot.tool_executed
            else None
        )
        checked = snapshot.candidates_submitted + snapshot.candidates_invalid
        values["candidate_submission_attempts"] = checked + snapshot.candidates_aborted
        values["output_format_compliance_rate"] = (
            snapshot.candidates_submitted / checked if checked else None
        )
        # The historical OOLONG summarizer reads these keys from metrics.json.
        values.update(
            candidates_rejected=0,
            plan_issues=0,
            review_incomplete=0,
            repair_attempts=0,
            repaired_tasks_accepted=0,
            repair_success_rate=None,
            rejection_rate=None,
        )
        values["roles"]["SUPERVISOR"] = asdict(self.role_summary([]))
        write_json(path, values)
