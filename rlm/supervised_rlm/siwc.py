"""Use SIWC for model calls through the existing planning Backend protocol."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rlm.clients.siwc import SiwcTransport, call_siwc, request_payload, token_usage_for_chat
from rlm.supervised_rlm.client import Message, ModelReply
from rlm.supervised_rlm.metrics import TokenUsage


class SiwcBackend:
    def __init__(
        self,
        *,
        model: str,
        transport: SiwcTransport,
        count_tokens: Callable[[list[Message], bool], int],
        sampling_args: Mapping[str, Any] | None = None,
    ):
        self.model = model
        self.transport = transport
        self.count = count_tokens
        self.sampling_args = dict(sampling_args or {})
        request_payload(model, "", self.sampling_args)

    def count_tokens(self, messages: list[Message], thinking: bool) -> int:
        return self.count(messages, thinking)

    def complete(
        self, messages: list[Message], thinking: bool, timeout: float, request_dir: Path
    ) -> ModelReply:
        payload = request_payload(self.model, messages, self.sampling_args)
        reply = call_siwc(self.transport, payload, timeout, request_dir)
        usage = TokenUsage.from_provider(token_usage_for_chat(reply.usage))
        return ModelReply(
            reply.text.strip(), usage, reply.finish_reason, bool(usage.reasoning_tokens)
        )
