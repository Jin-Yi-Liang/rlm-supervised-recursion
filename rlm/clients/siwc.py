"""Model and usage adaptation for a signed-in SIWC Responses transport."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, local
from typing import Any, Protocol
from uuid import uuid4

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary

Message = dict[str, str]
Prompt = str | list[Message]
REQUEST_OPTIONS = {"reasoning", "instructions", "stream", "store"}
TEXT_ROLES = {"user", "assistant", "system", "developer"}


class SiwcError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
        usage: dict[str, Any] | None = None,
        upstream: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.status = status
        self.usage = usage
        self.upstream = upstream


@dataclass(frozen=True)
class SiwcReply:
    text: str
    usage: dict[str, Any] | None
    upstream: dict[str, Any] | None = None
    finish_reason: str = "stop"

    def as_log(self) -> dict[str, Any]:
        return {"text": self.text, "usage": self.usage, "upstream": self.upstream}


class SiwcTransport(Protocol):
    def __call__(self, payload: dict[str, Any], timeout: float, /) -> SiwcReply: ...


def request_payload(
    model: str, prompt: Prompt, options: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("SIWC requires a model slug")
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("SIWC requires text or a nonempty list of messages")

    messages = []
    for item in prompt:
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "content"}
            or not isinstance(item["role"], str)
            or item["role"] not in TEXT_ROLES
            or not isinstance(item["content"], str)
        ):
            raise ValueError(
                "SIWC supports only text user, assistant, system or developer messages"
            )
        role = "developer" if item["role"] == "system" else item["role"]
        messages.append({"role": role, "content": item["content"]})

    options = dict(options or {})
    unknown = options.keys() - REQUEST_OPTIONS
    if unknown:
        raise ValueError(f"Unsupported SIWC request options: {', '.join(sorted(unknown))}")
    if options.get("stream", True) is not True or options.get("store", False) is not False:
        raise ValueError("SIWC requires stream=True and store=False")

    payload: dict[str, Any] = {"model": model, "input": messages, "store": False, "stream": True}
    if (instructions := options.get("instructions")) is not None:
        if not isinstance(instructions, str):
            raise ValueError("SIWC instructions must be text")
        payload["instructions"] = instructions
    if (reasoning := options.get("reasoning")) is not None:
        if (
            not isinstance(reasoning, Mapping)
            or not reasoning
            or reasoning.keys() - {"effort", "mode"}
            or any(not isinstance(value, str) or not value for value in reasoning.values())
        ):
            raise ValueError("SIWC reasoning must contain effort and/or mode")
        payload["reasoning"] = dict(reasoning)
    return payload


def token_usage_for_chat(usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Map Responses usage into the existing RLM provider field names."""
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "prompt_tokens_details": usage.get("input_tokens_details"),
        "completion_tokens_details": usage.get("output_tokens_details"),
    }


class SiwcClient(BaseLM):
    """Use an already-authorized transport with the original RLM client interface."""

    def __init__(
        self,
        model_name: str,
        *,
        transport: SiwcTransport,
        timeout: float = 180,
        sampling_args: dict[str, Any] | None = None,
        trace_dir: Path | None = None,
    ):
        super().__init__(model_name=model_name, timeout=timeout)
        self.sampling_args = dict(sampling_args or {})
        request_payload(model_name, "", self.sampling_args)
        self.transport = transport
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.lock = Lock()
        self.by_model: dict[str, ModelUsageSummary] = {}
        self.last: ModelUsageSummary | None = None
        self.call_context = local()

    def perform(self, prompt: Prompt, model: str) -> tuple[str, ModelUsageSummary]:
        payload = request_payload(model, prompt, self.sampling_args)
        directory = self.trace_dir / uuid4().hex if self.trace_dir is not None else None
        reply = call_siwc(self.transport, payload, self.timeout, directory)
        usage = token_usage_for_chat(reply.usage) or {}
        input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if type(input_tokens) is not int or type(output_tokens) is not int:
            raise SiwcError("usage_missing", "SIWC did not report input and output token usage")
        last = ModelUsageSummary(1, input_tokens, output_tokens)
        with self.lock:
            total = self.by_model.setdefault(model, ModelUsageSummary(0, 0, 0))
            total.total_calls += 1
            total.total_input_tokens += input_tokens
            total.total_output_tokens += output_tokens
            self.last = last
        return reply.text, last

    def completion(self, prompt: Prompt, model: str | None = None) -> str:
        text, self.call_context.usage = self.perform(prompt, model or self.model_name)
        return text

    async def acompletion(self, prompt: Prompt, model: str | None = None) -> str:
        text, _ = await asyncio.to_thread(self.perform, prompt, model or self.model_name)
        return text

    def get_usage_summary(self) -> UsageSummary:
        with self.lock:
            return UsageSummary(
                {
                    model: ModelUsageSummary(
                        usage.total_calls, usage.total_input_tokens, usage.total_output_tokens
                    )
                    for model, usage in self.by_model.items()
                }
            )

    def get_last_usage(self) -> ModelUsageSummary:
        with self.lock:
            value = getattr(self.call_context, "usage", self.last)
            return (
                ModelUsageSummary(
                    value.total_calls, value.total_input_tokens, value.total_output_tokens
                )
                if value is not None
                else ModelUsageSummary(0, 0, 0)
            )


def call_siwc(
    transport: SiwcTransport, payload: dict[str, Any], timeout: float, folder: Path | None
) -> SiwcReply:
    if folder is None:
        return transport(payload, timeout)

    from rlm.supervised_rlm.storage import write_json

    write_json(folder / "request.json", payload)
    try:
        reply = transport(payload, timeout)
    except SiwcError as error:
        write_json(
            folder / "error.json",
            {
                "code": error.code,
                "message": str(error),
                "status": error.status,
                "usage": error.usage,
                "upstream": error.upstream,
            },
        )
        raise
    write_json(folder / "response.json", reply.as_log())
    return reply
