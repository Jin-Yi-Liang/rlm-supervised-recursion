"""Backend protocol, Qwen-compatible client and shared, budgeted agent loop."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Protocol
from uuid import uuid4

import httpx
from openai import OpenAI

from rlm.supervised_rlm.metrics import (
    LLMCallRecord,
    MetricsCollector,
    TokenUsage,
    ToolCallRecord,
    elapsed,
)
from rlm.supervised_rlm.pricing import SpendingBudget
from rlm.supervised_rlm.repl import REPLRuntime
from rlm.supervised_rlm.schemas import AgentRole, BudgetExhausted, RunConfig, TraceRecord
from rlm.supervised_rlm.storage import serialize, write_json, write_text
from rlm.utils.parsing import find_code_blocks

Message = dict[str, str]


@dataclass(frozen=True)
class ModelReply:
    content: str
    usage: TokenUsage = TokenUsage()
    finish_reason: str | None = None
    reasoning_present: bool = False
    actual_model: str | None = None
    provider_response_id: str | None = None
    provider_request_id: str | None = None
    service_tier: str | None = None
    error_kind: str | None = None


class Backend(Protocol):
    model: str

    def count_tokens(self, messages: list[Message], thinking: bool) -> int: ...

    def complete(
        self, messages: list[Message], thinking: bool, timeout: float, request_dir: Path
    ) -> ModelReply: ...


class QwenClient:
    def __init__(self, base_url: str, model: str, config: RunConfig, *, api_key: str = "EMPTY"):
        self.model = model
        self.config = config
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(trust_env=False)
        self.sdk = OpenAI(
            base_url=self.base_url,
            api_key=api_key,
            http_client=self.http,
            max_retries=0,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sdk.close()

    def count_tokens(self, messages: list[Message], thinking: bool) -> int:
        response = self.http.post(
            self.base_url.removesuffix("/v1") + "/tokenize",
            json={
                "model": self.model,
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": thinking},
            },
            timeout=15,
        )
        response.raise_for_status()
        return response.json()["count"]

    def generation_options(self, thinking: bool) -> dict:
        return {"chat_template_kwargs": {"enable_thinking": thinking}, "top_k": 20}

    def complete(
        self,
        messages: list[Message],
        thinking: bool,
        timeout: float,
        request_dir: Path,
    ) -> ModelReply:
        options = self.generation_options(thinking)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.config.max_output_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "presence_penalty": 0.0,
        }
        write_json(request_dir / "request.json", payload | options)
        try:
            response = self.sdk.chat.completions.create(
                **payload, timeout=timeout, extra_body=options
            )
        except Exception as error:
            detail = str(error).replace(self.sdk.api_key, "[REDACTED]")
            write_json(
                request_dir / "error.json", {"type": type(error).__name__, "message": detail}
            )
            raise RuntimeError(f"{type(error).__name__}: {detail}") from None
        raw = response.model_dump()
        write_json(request_dir / "response.json", raw)
        choice = response.choices[0]
        content = choice.message.content or ""
        reasoning_present = bool(
            getattr(choice.message, "reasoning_content", None)
            or getattr(choice.message, "reasoning", None)
        )
        if "</think>" in content:
            thought, content = content.split("</think>", 1)
            reasoning_present |= bool(thought.removeprefix("<think>").strip())
        elif content.lstrip().startswith("<think>"):
            reasoning_present, content = True, ""
        return ModelReply(
            content.strip(),
            TokenUsage.from_provider(raw.get("usage")),
            choice.finish_reason,
            reasoning_present,
        )


@dataclass
class AgentSession:
    role: AgentRole
    task_id: str
    session_id: str
    messages: list[Message]
    candidate_version: int | None = None
    history: list[TraceRecord] = field(default_factory=list)


class AgentLoop:
    def __init__(
        self,
        folder: Path,
        backend: Backend,
        config: RunConfig,
        metrics: MetricsCollector,
        *,
        child_backend: Backend | None = None,
        spending_budget: SpendingBudget | None = None,
    ):
        self.child_backend = child_backend
        self.spending_budget = spending_budget
        self.folder, self.backend, self.config, self.metrics = folder, backend, config, metrics
        self.calls = self.tokens = 0
        self.budget_lock = Lock()

    def time_left(self) -> float:
        if self.config.deadline is None:
            return 600
        remaining = self.config.deadline - time.time()
        if remaining <= 2:
            raise BudgetExhausted("Run deadline reached")
        return min(600, remaining - 1)

    def backend_for(self, role: AgentRole) -> Backend:
        if role == AgentRole.CHILD and self.child_backend is not None:
            return self.child_backend
        return self.backend

    def window(self, session: AgentSession, thinking: bool) -> tuple[list[Message], int]:
        backend = self.backend_for(session.role)
        messages = session.messages.copy()
        maximum = self.config.context_window - self.config.max_output_tokens
        count = backend.count_tokens(messages, thinking)
        if count <= maximum:
            return messages, count
        # Preserve the initial contract and the latest turns. The entire transcript remains on disk.
        marker = {
            "role": "user",
            "content": "Earlier turns are archived. Your Python variables and current task state persist.",
        }
        tail = messages[2:]
        while len(tail) > 2:
            tail = tail[2:]
            reduced = [*messages[:2], marker, *tail]
            count = backend.count_tokens(reduced, thinking)
            if count <= maximum:
                return reduced, count
        raise BudgetExhausted("The agent contract and latest turns exceed the model context window")

    def call(self, session: AgentSession) -> ModelReply:
        self.time_left()
        thinking = True
        backend = self.backend_for(session.role)
        messages, count = self.window(session, thinking)
        reserved = count + self.config.max_output_tokens
        with self.budget_lock:
            if (
                self.calls >= self.config.max_model_calls
                or self.tokens + reserved > self.config.max_tokens
            ):
                raise BudgetExhausted("Global model calls or token budget exhausted")
            cost_reservation = None
            if self.spending_budget is not None:
                # The server context window is a conservative bound even if token estimates drift.
                cost_reservation = self.spending_budget.reserve(
                    backend.model,
                    self.config.context_window,
                    self.config.max_output_tokens,
                )
            self.calls += 1
            sequence = self.calls
            self.tokens += reserved
        request_id = uuid4().hex
        location = self.folder / "wire" / f"{sequence:05d}-{session.role.lower()}"
        result, failure = None, None
        attempted = False
        started = perf_counter_ns()
        try:
            write_json(
                location / "meta.json",
                {
                    "request_id": request_id,
                    "role": session.role,
                    "task_id": session.task_id,
                    "session_id": session.session_id,
                    "candidate_version": session.candidate_version,
                    "prompt_tokens_checked": count,
                    "thinking": thinking,
                    **({"requested_model": backend.model} if self.spending_budget else {}),
                },
            )
            timeout = self.time_left()
            attempted = True
            started = perf_counter_ns()
            result = backend.complete(messages, thinking, timeout, location)
            write_text(location / "model-output.txt", result.content)
            if result.error_kind:
                raise RuntimeError(f"OpenAI {result.error_kind}")
            return result
        except Exception as error:
            failure = error
            raise
        finally:
            usage = result.usage if result else TokenUsage()
            with self.budget_lock:
                if usage.total_tokens is not None:
                    self.tokens += usage.total_tokens - reserved
            cost = None
            if self.spending_budget is not None:
                assert cost_reservation is not None
                if result is not None:
                    cost = self.spending_budget.pricing.from_usage(
                        result.actual_model, usage, result.service_tier
                    )
                self.spending_budget.settle(
                    cost_reservation,
                    cost,
                    str(failure) if failure is not None else None,
                    attempted=attempted,
                )
            if attempted or self.spending_budget is None:
                record = LLMCallRecord(
                    request_id,
                    session.task_id,
                    session.role,
                    backend.model,
                    elapsed(started),
                    result is not None and not result.error_kind,
                    result.finish_reason if result else None,
                    usage,
                    session.candidate_version,
                    result.reasoning_present if result else False,
                    actual_model=result.actual_model if result else None,
                    provider_response_id=result.provider_response_id if result else None,
                    provider_request_id=(
                        result.provider_request_id
                        if result
                        else getattr(failure, "provider_request_id", None)
                    ),
                    service_tier=result.service_tier if result else None,
                    error_kind=(
                        result.error_kind
                        if result
                        else getattr(failure, "kind", type(failure).__name__)
                        if failure
                        else None
                    ),
                    http_status=getattr(failure, "status", None),
                    pricing_version=(
                        self.spending_budget.pricing.version if self.spending_budget else None
                    ),
                    cost=cost,
                )
                self.metrics.record_llm_call(record)
                if self.spending_budget is not None:
                    write_json(location / "usage-cost.json", record.openai_record())

    def message(self, session: AgentSession, role: str, content: str) -> None:
        item = {"role": role, "content": content}
        session.messages.append(item)
        with (self.folder / "agents" / f"{session.session_id}.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            print(serialize({"message": item}), file=stream)

    def start(
        self, role: AgentRole, task_id: str, system: str, brief: object, version: int | None = None
    ):
        session = AgentSession(role, task_id, uuid4().hex, [], version)
        (self.folder / "agents").mkdir(exist_ok=True)
        if self.spending_budget is not None and role == AgentRole.CHILD:
            with self.metrics.lock:
                self.metrics.child_sessions.add(session.session_id)
        self.metrics.event(
            "agent_started",
            {
                "role": role,
                "task_id": task_id,
                "session_id": session.session_id,
                "candidate_version": version,
            },
        )
        self.message(session, "system", system)
        self.message(session, "user", serialize(brief))
        return session

    def tool_protocol(self, session: AgentSession, valid: bool, error: str | None = None) -> None:
        if not valid:
            self.metrics.record_tool_call(
                ToolCallRecord(
                    uuid4().hex,
                    session.task_id,
                    session.role,
                    "execute_python",
                    False,
                    False,
                    False,
                    False,
                    None,
                    0,
                    error,
                )
            )

    def turn(
        self,
        session: AgentSession,
        repl: REPLRuntime,
        step: int,
        pending_variables: Callable,
        finish_cell: Callable,
    ) -> object:
        if self.spending_budget is not None:
            self.metrics.record_agent_step(session.role, session.task_id, step)
        reply = self.call(session)
        self.message(session, "assistant", reply.content)
        code_response = re.sub(r"(?m)^```python[ \t]*$", "```repl", reply.content)
        blocks = find_code_blocks(code_response)
        outputs = []
        outcome = None
        if not blocks:
            if "```" in reply.content:
                self.tool_protocol(session, False, "INVALID_TOOL_PROTOCOL")
            if reply.finish_reason == "length":
                outputs.append(
                    "The response reached the token limit without a complete REPL block."
                )
            outputs.append("Use a fenced repl block with valid Python and the provided tools.")
        for code in blocks[:8]:
            execution_id = uuid4().hex
            started = perf_counter_ns()
            result = None
            error_code = "REPL_FAILURE"
            try:
                result, snapshot = repl.execute(code, execution_id, pending_variables)
            except Exception as error:
                if self.spending_budget is not None and str(error) in {
                    "Python execution timed out",
                    "Python worker did not read its reply",
                }:
                    error_code = "EXECUTION_TIMEOUT"
                raise
            finally:
                self.metrics.record_tool_call(
                    ToolCallRecord(
                        execution_id,
                        session.task_id,
                        session.role,
                        "execute_python",
                        True,
                        True,
                        True,
                        True,
                        result.success if result else False,
                        elapsed(started),
                        result.error_type if result else error_code,
                    )
                )
            trace = TraceRecord(execution_id, step, code, result)
            session.history.append(trace)
            with (self.folder / "agents" / f"{session.session_id}.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                print(serialize({"execution": trace}), file=stream)
            output = (result.stdout + result.stderr)[:4200]
            if not result.success:
                output += f"\n{result.error_type}: {result.error_message}"
            outcome, detail = finish_cell(result, snapshot)
            outputs.append(output + ("\n" + detail if detail else ""))
            if outcome is not None:
                break
        self.message(
            session,
            "user",
            "\n".join(outputs)[:9000] or "Execution completed without printed output.",
        )
        return outcome
