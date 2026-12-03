"""Official GPT-5 Chat Completions adapter for the Plan-RLM Backend protocol."""

import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
import tiktoken
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError

from rlm.supervised_rlm.client import Message, ModelReply
from rlm.supervised_rlm.metrics import TokenUsage
from rlm.supervised_rlm.pricing import MODEL_FAMILIES
from rlm.supervised_rlm.storage import write_json

BASE_URL = "https://api.openai.com/v1"
CONTEXT_WINDOW = 400_000
MAX_OUTPUT_TOKENS = 128_000
REASONING_EFFORTS = ("minimal", "low", "medium", "high")


class OpenAICallError(RuntimeError):
    def __init__(self, kind: str, status: int | None = None, request_id: str | None = None):
        super().__init__(f"OpenAI {kind}" + (f" (HTTP {status})" if status is not None else ""))
        self.kind = kind
        self.status = status
        self.provider_request_id = request_id


def proxy_endpoint(proxy: str) -> dict:
    try:
        parsed = urlsplit(proxy)
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https", "socks5", "socks5h"}
            or not parsed.hostname
            or not port
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
    except ValueError:
        raise ValueError("Provide a valid explicit HTTP, HTTPS or SOCKS5 proxy URL") from None
    return {"protocol": parsed.scheme, "host": parsed.hostname, "port": port}


class OpenAIBackend:
    def __init__(
        self,
        model: str,
        *,
        reasoning_effort: str,
        max_output_tokens: int,
        proxy: str,
        base_url: str = BASE_URL,
    ):
        if model not in MODEL_FAMILIES:
            raise ValueError("Use one of the pinned GPT-5 experiment snapshots")
        if base_url.rstrip("/") != BASE_URL:
            raise ValueError(
                "This backend requires the official https://api.openai.com/v1 endpoint"
            )
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError("Invalid GPT-5 reasoning effort")
        if not 0 < max_output_tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError("Invalid GPT-5 completion token limit")
        proxy_endpoint(proxy)
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required")
        parsed = urlsplit(proxy)
        self.secrets = tuple(
            value
            for value in (
                key,
                parsed.username,
                parsed.password,
                unquote(parsed.username or ""),
                unquote(parsed.password or ""),
            )
            if value
        )
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.encoding = tiktoken.encoding_for_model(model)
        try:
            self.http = httpx.Client(
                proxy=proxy, trust_env=False, verify=True, follow_redirects=False
            )
        except (ImportError, ValueError):
            raise ValueError("Could not configure the explicit OpenAI proxy") from None
        self.sdk = OpenAI(api_key=key, base_url=BASE_URL, http_client=self.http, max_retries=0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sdk.close()

    def count_tokens(self, messages: list[Message], thinking: bool) -> int:
        # Chat Completions framing estimate, with headroom for provider-added framing.
        return 64 + sum(
            4 + sum(len(self.encoding.encode_ordinary(value)) for value in message.values())
            for message in messages
        )

    def scrub(self, value):
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
        elif isinstance(value, dict):
            value = {key: self.scrub(item) for key, item in value.items()}
        elif isinstance(value, list):
            value = [self.scrub(item) for item in value]
        return value

    def error(self, error: OpenAIError) -> OpenAICallError:
        status = error.status_code if isinstance(error, APIStatusError) else None
        request_id = error.request_id if isinstance(error, APIStatusError) else None
        if isinstance(error, APITimeoutError):
            kind = "timeout"
        elif isinstance(error, APIConnectionError):
            kind = "connection_error"
        else:
            kind = type(error).__name__
        return OpenAICallError(kind, status, self.scrub(request_id))

    def verify_model(self, timeout: float = 20) -> None:
        try:
            model = self.sdk.models.retrieve(self.model, timeout=timeout)
        except OpenAIError as error:
            raise self.error(error) from None
        if model.id != self.model:
            raise OpenAICallError("model_snapshot_mismatch")

    def complete(
        self, messages: list[Message], thinking: bool, timeout: float, request_dir: Path
    ) -> ModelReply:
        payload = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": self.reasoning_effort,
            "max_completion_tokens": self.max_output_tokens,
            "service_tier": "default",
            "store": False,
        }
        write_json(request_dir / "request.json", self.scrub(payload))
        write_json(request_dir / "transport.json", {"timeout_seconds": timeout, "max_retries": 0})
        try:
            response = self.sdk.chat.completions.create(**payload, timeout=timeout)
        except OpenAIError as error:
            safe_error = self.error(error)
            write_json(
                request_dir / "error.json",
                {
                    "type": safe_error.kind,
                    "http_status": safe_error.status,
                    "provider_request_id": safe_error.provider_request_id,
                },
            )
            raise safe_error from None
        raw = self.scrub(response.model_dump(mode="json"))
        write_json(request_dir / "response.json", raw)
        usage = TokenUsage.from_provider(raw.get("usage"))
        choice = (raw.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        error_kind = None
        if raw.get("model") != self.model:
            error_kind = "model_snapshot_mismatch"
        elif not raw.get("choices") or not isinstance(content, str):
            error_kind = "invalid_completion"
        return ModelReply(
            content=content.strip() if isinstance(content, str) else "",
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            reasoning_present=bool(usage.reasoning_tokens),
            actual_model=raw.get("model"),
            provider_response_id=raw.get("id"),
            provider_request_id=self.scrub(response._request_id),
            service_tier=raw.get("service_tier"),
            error_kind=error_kind,
        )
