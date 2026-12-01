import asyncio
import http.client
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import UUID

import pytest

from rlm import RLM
from rlm.clients import get_client
from rlm.clients.siwc import SiwcError, SiwcReply, request_payload
from rlm.clients.siwc_stdio import StdioSiwcTransport, read_events
from rlm.logger import RLMLogger
from rlm.supervised_rlm.client import AgentLoop
from rlm.supervised_rlm.metrics import MetricsCollector
from rlm.supervised_rlm.schemas import AgentRole, RunConfig
from rlm.supervised_rlm.siwc import SiwcBackend

USAGE = {
    "input_tokens": 17,
    "output_tokens": 11,
    "total_tokens": 28,
    "input_tokens_details": {"cached_tokens": 5},
    "output_tokens_details": {"reasoning_tokens": 7},
}
THINKING = {"reasoning": {"effort": "medium", "mode": "standard"}}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_request_keeps_message_order_and_config():
    history = [
        {"role": "system", "content": "guide"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "previous reply"},
    ]
    payload = request_payload("gpt-6.2-sol", history, THINKING | {"instructions": "answer"})
    assert payload == {
        "model": "gpt-6.2-sol",
        "input": [{"role": "developer", "content": "guide"}, *history[1:]],
        "stream": True,
        "store": False,
        "reasoning": {"effort": "medium", "mode": "standard"},
        "instructions": "answer",
    }
    assert history[0]["role"] == "system"
    assert "reasoning" not in request_payload("gpt-6.2-sol", "use provider default")


@pytest.mark.parametrize(
    "options",
    [
        {"tools": [{"type": "web_search"}]},
        {"temperature": 0.6},
        {"top_p": 0.95},
        {"max_tokens": 4096},
        {"max_output_tokens": 4096},
        {"store": True},
        {"stream": False},
        {"reasoning": {"tools": []}},
    ],
)
def test_unsupported_options_fail_instead_of_changing_experiment(options):
    with pytest.raises(ValueError, match="SIWC"):
        request_payload("gpt-6.2-sol", "test", options)


def test_original_client_tracks_exact_successful_usage_with_same_logs(tmp_path):
    sent = []

    def transport(payload, timeout):
        sent.append((payload, timeout))
        return SiwcReply(" answer ", USAGE, {"attempts": 1})

    client = get_client(
        "siwc",
        {
            "model_name": "gpt-6.2-sol",
            "transport": transport,
            "sampling_args": THINKING,
            "trace_dir": tmp_path,
            "timeout": 51,
        },
    )
    assert client.completion("root") == " answer "
    assert asyncio.run(client.acompletion("sub")) == " answer "
    assert [payload["input"][0]["content"] for payload, _ in sent] == ["root", "sub"]
    assert all(
        timeout == 51 and payload["reasoning"] == THINKING["reasoning"] for payload, timeout in sent
    )
    assert client.get_last_usage().to_dict() == {
        "total_calls": 1,
        "total_input_tokens": 17,
        "total_output_tokens": 11,
    }
    assert client.get_usage_summary().model_usage_summaries["gpt-6.2-sol"].to_dict() == {
        "total_calls": 2,
        "total_input_tokens": 34,
        "total_output_tokens": 22,
    }
    assert len(list(tmp_path.glob("*/request.json"))) == 2
    for path in tmp_path.glob("*/response.json"):
        assert load(path) == {"text": " answer ", "usage": USAGE, "upstream": {"attempts": 1}}


def test_planning_usage_preserves_existing_event_and_metrics_fields(tmp_path):
    calls = []
    counts = []

    def transport(payload, timeout):
        calls.append(payload)
        if len(calls) == 2:
            raise SiwcError("stream_interrupted", "Stream interrupted")
        return SiwcReply("answer", USAGE)

    def count_tokens(messages, thinking):
        counts.append((messages, thinking))
        return 50

    backend = SiwcBackend(
        model="gpt-6.2-sol",
        transport=transport,
        count_tokens=count_tokens,
        sampling_args=THINKING,
    )
    metrics = MetricsCollector(tmp_path, "test")
    loop = AgentLoop(tmp_path, backend, RunConfig(), metrics)
    root = loop.start(AgentRole.ROOT, "root", "rules", "question")
    child = loop.start(AgentRole.CHILD, "child", "rules", "subproblem")
    assert loop.call(root).usage.total_tokens == 28
    with pytest.raises(SiwcError, match="Stream interrupted"):
        loop.call(child)
    assert counts and all(thinking is True for _, thinking in counts)
    assert all(payload["reasoning"] == THINKING["reasoning"] for payload in calls)
    events = [
        event["data"]
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
        if (event := json.loads(line))["event"] == "llm"
    ]
    assert events[0]["usage"] == {
        "source": "PROVIDER",
        "input_tokens": 17,
        "output_tokens": 11,
        "total_tokens": 28,
        "reasoning_tokens": 7,
        "prompt_cache_hit_tokens": 5,
        "prompt_cache_miss_tokens": 12,
    }
    assert events[1]["usage"]["source"] == "UNAVAILABLE"
    assert events[1]["usage"]["total_tokens"] is None
    assert metrics.get_role_metrics(AgentRole.CHILD).input_tokens is None
    assert metrics.get_role_metrics(AgentRole.CHILD).token_usage_coverage == 0
    assert load(tmp_path / "wire/00002-child/error.json")["usage"] is None


def test_transport_keeps_provider_usage_when_completion_is_missing(monkeypatch, tmp_path):
    request_id = UUID(int=1)
    monkeypatch.setattr("rlm.clients.siwc_stdio.uuid4", lambda: request_id)
    replies = io.StringIO(
        "\n".join(
            json.dumps(message)
            for message in (
                {"type": "wire_request", "id": request_id.hex, "authorization": "Bearer test-key"},
                {
                    "id": request_id.hex,
                    "error": {"code": "response_incomplete", "message": "Stopped early"},
                    "upstream": {"attempts": 1},
                    "usage": USAGE,
                },
            )
        )
        + "\n"
    )
    outgoing = io.StringIO()

    class Proxy:
        def forward(self, payload, authorization, timeout):
            assert payload == request_payload("gpt-6.2-sol", "question", THINKING)
            assert authorization == "Bearer test-key"
            assert 74 < timeout <= 75
            return {"status": 200, "reportedUsage": USAGE, "body": ""}

    transport = StdioSiwcTransport(outgoing, replies, Proxy())
    backend = SiwcBackend(
        model="gpt-6.2-sol",
        transport=transport,
        count_tokens=lambda messages, thinking: len(messages),
        sampling_args=THINKING,
    )
    with pytest.raises(SiwcError, match="Stopped early"):
        backend.complete([{"role": "user", "content": "question"}], True, 75, tmp_path)
    assert load(tmp_path / "error.json")["usage"] == USAGE
    assert load(tmp_path / "error.json")["upstream"] == {"attempts": 1}
    assert "test-key" not in outgoing.getvalue()


def test_sse_requires_terminal_event_and_preserves_reported_usage():
    terminal = {"type": "response.completed", "response": {"usage": USAGE}}
    stream = io.BytesIO(b": ok\n\ndata: " + json.dumps(terminal).encode() + b"\n\n")
    raw, event = read_events(stream, time.monotonic() + 2)
    assert event == terminal and raw.endswith("\n\n")
    with pytest.raises(http.client.IncompleteRead):
        read_events(
            io.BytesIO(b'data: {"type":"response.output_text.delta"}\n\n'), time.monotonic() + 2
        )


def test_registered_client_runs_the_existing_native_harness(tmp_path):
    calls = []

    def transport(payload, timeout):
        calls.append(payload)
        return SiwcReply(
            """```repl
answer["content"] = "42"
answer["ready"] = True
```""",
            USAGE,
        )

    harness = RLM(
        backend="siwc",
        backend_kwargs={
            "model_name": "gpt-6.2-sol",
            "transport": transport,
            "sampling_args": THINKING,
            "trace_dir": tmp_path / "wire",
        },
        environment="local",
        max_iterations=2,
        max_concurrent_subcalls=1,
        logger=RLMLogger(log_dir=str(tmp_path / "trajectory")),
    )
    result = harness.completion(prompt="fixture", root_prompt="Return 42.")
    assert result.response == "42"
    assert len(calls) == 1 and calls[0]["reasoning"] == THINKING["reasoning"]
    assert len(list((tmp_path / "wire").glob("*/response.json"))) == 1
    assert len(list((tmp_path / "trajectory").glob("*.jsonl"))) == 1


def test_stdio_keeps_simultaneous_inference_replies_separate():
    broker_read, worker_write = os.pipe()
    worker_read, broker_write = os.pipe()
    forwards = Barrier(2, timeout=3)

    class Proxy:
        def forward(self, payload, authorization, timeout):
            text = payload["input"][0]["content"]
            forwards.wait()
            return {"status": 200, "body": text, "attempts": 1}

    with (
        os.fdopen(broker_read, "r") as requests,
        os.fdopen(worker_write, "w", buffering=1) as outgoing,
        os.fdopen(worker_read, "r") as incoming,
        os.fdopen(broker_write, "w", buffering=1) as replies,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        transport = StdioSiwcTransport(outgoing, incoming, Proxy())

        def answer():
            sent = [json.loads(requests.readline()) for _ in range(2)]
            for request in reversed(sent):
                print(
                    json.dumps(
                        {
                            "type": "wire_request",
                            "id": request["id"],
                            "authorization": "Bearer fake",
                        }
                    ),
                    file=replies,
                    flush=True,
                )
            responses = [json.loads(requests.readline()) for _ in range(2)]
            assert {row["type"] for row in responses} == {"wire_response"}
            for response in reversed(responses):
                print(
                    json.dumps({"id": response["id"], "text": response["body"], "usage": USAGE}),
                    file=replies,
                    flush=True,
                )

        broker = pool.submit(answer)
        results = [
            pool.submit(transport, request_payload("gpt-6.2-sol", text, THINKING), 4)
            for text in ("root", "sub")
        ]
        assert [result.result(timeout=8).text for result in results] == ["root", "sub"]
        broker.result(timeout=2)
        replies.close()
        transport.reader.join(timeout=2)
        assert not transport.reader.is_alive()


@pytest.mark.parametrize("enabled", [True, False])
def test_stdio_replays_only_when_quota_failover_is_enabled(monkeypatch, enabled):
    request_id = UUID(int=2)
    monkeypatch.setattr("rlm.clients.siwc_stdio.uuid4", lambda: request_id)
    messages = [
        {
            "type": "wire_request",
            "id": request_id.hex,
            "authorization": f"Bearer {profile}-test",
        }
        for profile in ("primary", "fallback")
    ]
    messages.append({"id": request_id.hex, "text": "completed", "usage": USAGE})
    incoming = io.StringIO("".join(json.dumps(message) + "\n" for message in messages))
    outgoing = io.StringIO()
    payload = request_payload("gpt-6.2-sol", "same question", THINKING)
    attempts = []

    class Proxy:
        def forward(self, forwarded, authorization, timeout):
            assert forwarded == payload
            attempts.append(authorization)
            return {"status": 429 if len(attempts) == 1 else 200, "attempts": 1}

    transport = StdioSiwcTransport(outgoing, incoming, Proxy(), quota_fallback=enabled)
    if enabled:
        assert transport(payload, 30).text == "completed"
        assert attempts == ["Bearer primary-test", "Bearer fallback-test"]
    else:
        with pytest.raises(SiwcError, match="Unexpected additional SIWC wire request"):
            transport(payload, 30)
        assert attempts == ["Bearer primary-test"]
    request = json.loads(outgoing.getvalue().splitlines()[0])
    assert request.get("quota_fallback", False) is enabled
    assert "Bearer" not in outgoing.getvalue()
