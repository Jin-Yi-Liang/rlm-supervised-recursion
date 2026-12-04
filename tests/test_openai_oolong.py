"""Offline tests for the Plan-RLM GPT-5 experiment and official scorer."""

import hashlib
import json
import socketserver
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier, Thread

import httpx
import pytest

from rlm.supervised_rlm import RunConfig, SessionRuntime
from rlm.supervised_rlm.metrics import LLMCallRecord, MetricsCollector, TokenUsage
from rlm.supervised_rlm.pricing import (
    ROOT_MODEL,
    SUB_MODEL,
    Pricing,
    summarize_benchmark,
)
from rlm.supervised_rlm.schemas import AgentRole

arrow = pytest.importorskip("pyarrow")
pytest.importorskip("tiktoken")
pytest.importorskip("dateutil.parser")

import pyarrow.parquet as pq  # noqa: E402
import tiktoken  # noqa: E402
from openai import OpenAI  # noqa: E402

from benchmarks.oolong_synth import REVISION, Case, sha256  # noqa: E402
from examples.planning_only_oolong_synth import arguments, run  # noqa: E402
from rlm.supervised_rlm.openai_backend import OpenAIBackend, OpenAICallError  # noqa: E402

MOCK_CREDENTIAL = "example-value-only-for-mock"
MOCK_PROXY_SECRET = "example-proxy-password"
PROXY = f"http://mock-proxy-user:{MOCK_PROXY_SECRET}@proxy.test:7890"
CONTEXT = "\nhead\n" + "é Ω 012-abc\n" * 52_000 + "tail\n"
QUESTION = "Give the final label with the official format."
GOLD = "private-expected-label"


@pytest.mark.parametrize(
    ("model", "cached", "expected"),
    [
        (ROOT_MODEL, 0, "0.00325"),
        (ROOT_MODEL, 800, "0.00235"),
        (SUB_MODEL, 0, "0.00065"),
        (SUB_MODEL, 800, "0.00047"),
        (ROOT_MODEL, None, "0.00325"),
        ("unknown", 800, None),
    ],
)
def test_official_rates(model, cached, expected):
    usage = TokenUsage.from_provider(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": cached} if cached is not None else {},
            "completion_tokens_details": {"reasoning_tokens": 150},
        }
    )
    cost = Pricing().from_usage(model, usage, "default")
    assert (cost.total_cost_usd if cost else None) == (
        Decimal(expected) if expected is not None else None
    )
    assert Pricing().from_usage(model, usage, "flex") is None
    assert Pricing().from_usage(model, TokenUsage(), "default") is None


def test_audited_pricing_config_round_trips(tmp_path):
    path = tmp_path / "pricing.json"
    table = Pricing().metadata()
    table["rates_per_million"]["gpt-5"]["output"] = "11"
    path.write_text(json.dumps(table))
    loaded = Pricing.load(path)
    assert loaded.metadata() == table
    assert loaded.cost(ROOT_MODEL, 0, 0, 100).total_cost_usd == Decimal("0.0011")
    table["service_tier"] = "flex"
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="standard-tier"):
        Pricing.load(path)


def test_concurrent_cost_aggregation_and_duplicate_event(tmp_path):
    metrics = MetricsCollector(tmp_path, "mock")

    def record(i):
        root = i % 2 == 0
        model = ROOT_MODEL if root else SUB_MODEL
        role = AgentRole.ROOT if root else AgentRole.CHILD
        usage = TokenUsage(1000, 200, 1200, "PROVIDER", 150, 800, 200)
        call = LLMCallRecord(
            str(i),
            str(i),
            role,
            model,
            1,
            False,
            "length",
            usage,
            None,
            actual_model=model,
            pricing_version=Pricing().version,
            cost=Pricing().from_usage(model, usage, "default"),
        )
        metrics.record_llm_call(call)
        metrics.record_llm_call(call)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(20)))
    case, _ = metrics.openai_summary()
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 20
    assert Decimal(case["root_cost_usd"]) == Decimal("0.0235")
    assert Decimal(case["sub_cost_usd"]) == Decimal("0.0047")
    assert Decimal(case["total_cost_usd"]) == Decimal("0.0282")
    assert Decimal(case["cost_by_model"][SUB_MODEL]["total_cost_usd"]) == Decimal("0.0047")
    assert case["cost_coverage"] == 1
    assert case["total_tokens"] == 24_000
    single = summarize_benchmark([case])
    assert Decimal(single["mean_api_cost_usd"]) == Decimal("0.0282")
    assert Decimal(single["population_cost_stddev_usd"]) == 0
    assert single["sample_cost_stddev_usd"] is None
    two = summarize_benchmark([case, case | {"total_cost_usd": "0.0082"}])
    assert Decimal(two["mean_api_cost_usd"]) == Decimal("0.0182")
    assert Decimal(two["population_cost_stddev_usd"]) == Decimal("0.01")
    assert float(two["sample_cost_stddev_usd"]) == pytest.approx(0.0141421356)
    assert Decimal(two["median_api_cost_usd"]) == Decimal("0.0182")
    assert summarize_benchmark([case], expected_cases=2)["mean_api_cost_usd"] is None


def test_runner_has_no_per_case_usd_cap():
    with pytest.raises(SystemExit) as error:
        arguments(["--out", "unused", "--dry-run", "--max-case-cost-usd", "5"])
    assert error.value.code == 2


@pytest.fixture
def tokenizers(monkeypatch):
    selected = []
    calls = []

    class Encoding:
        def __init__(self, model):
            self.model = model

        def encode_ordinary(self, value):
            calls.append(self.model)
            return list(range(len(value) // (4 if self.model == ROOT_MODEL else 3)))

    def factory(model):
        selected.append(model)
        return Encoding(model)

    monkeypatch.setattr(tiktoken, "encoding_for_model", factory)
    monkeypatch.setenv("OPENAI_API_KEY", MOCK_CREDENTIAL)
    return selected, calls


def completion(request, *, content="Answer: x", usage=True, empty=False):
    payload = json.loads(request.content)
    return httpx.Response(
        200,
        headers={"x-request-id": "req-mock"},
        json={
            "id": "chatcmpl-mock",
            "model": payload["model"],
            "created": 1,
            "object": "chat.completion",
            "service_tier": "default",
            "choices": []
            if empty
            else [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
                "prompt_tokens_details": {"cached_tokens": 800},
                "completion_tokens_details": {"reasoning_tokens": 150},
            }
            if usage
            else None,
        },
    )


def sdk_factory(monkeypatch, handler):
    import rlm.supervised_rlm.openai_backend as backend

    def sdk(**kwargs):
        kwargs["http_client"].close()
        kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(handler))
        assert kwargs["max_retries"] == 0
        return OpenAI(**kwargs)

    monkeypatch.setattr(backend, "OpenAI", sdk)


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    shard = source / "validation-00000-of-00001.parquet"
    all_rows = [
        {
            "id": identifier,
            "dataset": subset,
            "context_len": length,
            "task_group": "counting",
            "task": "TASK_TYPE.MOST_FREQ",
            "answer_type": "ANSWER_TYPE.LABEL",
            "question": QUESTION,
            "answer": repr([GOLD]),
            "context_window_id": 2,
            "context_window_text": CONTEXT,
            "context_window_text_with_labels": "TRAINING-ONLY-LABELS",
        }
        for identifier, subset, length in (
            (91, "spam", 131072),
            (92, "trec_coarse", 32768),
            (67, "trec_coarse", 131072),
            (4, "trec_coarse", 131072),
        )
    ]
    pq.write_table(arrow.Table.from_pylist(all_rows), shard, row_group_size=2)
    return source, shard


@pytest.mark.parametrize("sub_model", [SUB_MODEL, ROOT_MODEL])
def test_mock_run_one_case_with_two_parallel_children(
    tmp_path, monkeypatch, dataset, tokenizers, sub_model
):
    source, shard = dataset
    original_hash = hashlib.sha256(shard.read_bytes()).hexdigest()
    sub_barrier = Barrier(2)
    model_calls = []
    probes = []
    root_code = """assert context.startswith("\\nhead\\n") and context.endswith("tail\\n")
assert len(context) == CONTEXT_LENGTH
d = create_plan("Check both ends")
for task_id, value in [("a", context[:6]), ("b", context[-5:])]:
    add_task(d, task_id, "Return the provided text", store_input(value), "Only the slice")
    set_task_acceptance(d, task_id, ["Return the text"], "string")
commit_plan(d)
items = rlm_query_batched(["a", "b"])
submit_root_answer(final_text="Label: " + "".join(read_accepted_result(x.receipt.receipt_id).value for x in items))
""".replace("CONTEXT_LENGTH", str(len(CONTEXT)))
    child_code = """assert context in ("\\nhead\\n", "tail\\n")
result = "private-" if context.startswith("\\n") else "expected-label"
submit_candidate("result")
"""

    def handler(request):
        assert request.headers["authorization"] == f"Bearer {MOCK_CREDENTIAL}"
        if request.method == "GET":
            model = request.url.path.rsplit("/", 1)[1]
            probes.append(model)
            return httpx.Response(
                200, json={"id": model, "object": "model", "created": 1, "owned_by": "openai"}
            )
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert set(body) == {
            "model",
            "messages",
            "reasoning_effort",
            "max_completion_tokens",
            "service_tier",
            "store",
        }
        assert body["max_completion_tokens"] == 128000 and not body["store"]
        assert body["service_tier"] == "default"
        assert request.extensions["timeout"]["read"] == 300
        assert GOLD not in request.content.decode()
        assert "TRAINING-ONLY-LABELS" not in request.content.decode()
        assert CONTEXT not in request.content.decode()
        role = json.loads(body["messages"][1]["content"])
        model_calls.append(body["model"])
        if "goal" in role:
            assert role["goal"] == QUESTION and body["model"] == ROOT_MODEL
            assert body["reasoning_effort"] == "medium"
            return completion(request, content=f"```repl\n{root_code}```")
        assert body["model"] == sub_model and body["reasoning_effort"] == "medium"
        sub_barrier.wait(timeout=10)
        return completion(request, content=f"```repl\n{child_code}```")

    sdk_factory(monkeypatch, handler)
    out = tmp_path / "result"
    options = [
        "--dataset-path",
        str(source),
        "--dataset-revision",
        "mock",
        "--out",
        str(out),
        "--proxy",
        PROXY,
        "--case-limit",
        "1",
    ]
    if sub_model == ROOT_MODEL:
        options.extend(["--sub-model", sub_model])
    assert run(arguments(options)) == 0
    config = json.loads((out / "config.json").read_text())
    assert config["benchmark_total_cases"] == 2 and config["case_limit"] == 1
    assert config["root_model"] == ROOT_MODEL and config["sub_model"] == sub_model
    assert config["deadline_seconds"] == 3600
    assert config["harness"] == {
        "context_window": 400000,
        "max_output_tokens": 128000,
        "max_root_steps": 100,
        "max_child_steps": 100,
        "max_parallel_children": 4,
        "max_tasks": 64,
        "max_model_calls": 1000,
        "max_tokens": 10000000,
        "max_cell_tool_calls": 1024,
        "model_request_timeout": 300,
        "execution_timeout": 45,
        "deadline": None,
    }
    assert model_calls == [ROOT_MODEL, sub_model, sub_model]
    assert probes == [ROOT_MODEL, sub_model]
    assert tokenizers[0] == [ROOT_MODEL, sub_model]
    assert set(tokenizers[1]) == {ROOT_MODEL, sub_model}
    assert hashlib.sha256(shard.read_bytes()).hexdigest() == original_hash
    assert list(out.glob("case-*")) == [out / "case-67"]
    row = out / "case-67"
    manifest = json.loads((row / "dataset_manifest.json").read_text())
    assert manifest["context_sha256"] == sha256(CONTEXT)
    assert manifest["question_sha256"] == sha256(QUESTION)
    assert manifest["original_sample_index"] == 2
    assert CONTEXT in [json.loads(path.read_text()) for path in (row / "artifacts").glob("*.json")]
    score = json.loads((row / "evaluation.json").read_text())
    assert score["oolong_score"] == 1 and score["ground_truth"] == GOLD
    metrics = json.loads((row / "metrics.json").read_text())
    assert metrics["root_steps"] == 1 and metrics["subagent_steps"] == 2
    assert metrics["subagent_count"] == 2 and metrics["python_repl_calls"] == 3
    assert metrics["plan_update_count"] == 1 and metrics["task_submission_count"] == 2
    costs = json.loads((row / "cost_summary.json").read_text())
    root_cost = Decimal("0.00235")
    child_cost = Decimal("0.00470") if sub_model == ROOT_MODEL else Decimal("0.00094")
    assert Decimal(costs["root_cost_usd"]) == root_cost
    assert Decimal(costs["sub_cost_usd"]) == child_cost
    assert Decimal(costs["total_cost_usd"]) == root_cost + child_cost
    assert set(costs["cost_by_model"]) == {ROOT_MODEL, sub_model}
    if sub_model == ROOT_MODEL:
        both = costs["cost_by_model"][ROOT_MODEL]
        assert both["llm_calls"] == 3 and Decimal(both["total_cost_usd"]) == root_cost + child_cost
    for entry in row.glob("wire/*/usage-cost.json"):
        call = json.loads(entry.read_text())
        assert call["provider_response_id"] == "chatcmpl-mock"
        assert call["provider_request_id"] == "req-mock"
        assert call["requested_model"] == call["actual_model"]
        transport = json.loads((entry.parent / "transport.json").read_text())
        assert transport["timeout_seconds"] == 300
    for path in out.rglob("*"):
        if path.is_file():
            assert MOCK_CREDENTIAL not in path.read_text()
            assert MOCK_PROXY_SECRET not in path.read_text()


@pytest.mark.parametrize(
    ("scenario", "known", "expected_calls"),
    [
        ("no_usage", False, 1),
        ("empty_choices", True, 1),
        ("timeout", False, 1),
        ("unauthorized", False, 1),
    ],
)
def test_unknown_and_failed_calls_are_accounted(
    tmp_path, monkeypatch, tokenizers, scenario, known, expected_calls
):
    attempts = []

    def handler(request):
        attempts.append(request)
        if scenario == "timeout":
            raise httpx.ReadTimeout("timeout with " + MOCK_CREDENTIAL, request=request)
        if scenario == "unauthorized":
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": MOCK_CREDENTIAL,
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                    }
                },
            )
        return completion(request, usage=scenario != "no_usage", empty=scenario == "empty_choices")

    sdk_factory(monkeypatch, handler)
    cfg = RunConfig()
    with OpenAIBackend(
        ROOT_MODEL, proxy=PROXY, reasoning_effort="medium", max_output_tokens=4096
    ) as client:
        runtime = SessionRuntime(client, tmp_path, pricing=Pricing())
        outcome = runtime.solve("question", "data", cfg)
    case, _ = runtime.metrics.openai_summary()
    assert case["unknown_cost_calls"] == (0 if known else 1)
    benchmark = summarize_benchmark([case])
    assert benchmark["complete"] is known
    assert (benchmark["mean_api_cost_usd"] is not None) is known
    assert outcome.status in {"FAILED", "INCOMPLETE"}
    assert len(attempts) == expected_calls
    data = json.loads(next(tmp_path.glob("wire/*/usage-cost.json")).read_text())
    assert (data["total_cost_usd"] is not None) is known
    assert data["success"] is (scenario == "no_usage")
    assert runtime.loop.openai_stop_reason
    if not known:
        assert data["cost_status"] == "unavailable"
    for path in tmp_path.rglob("*.json"):
        assert MOCK_CREDENTIAL not in path.read_text()


def test_proxy_is_used_even_with_no_proxy_environment(monkeypatch, tokenizers):
    connects = []

    class ProxyHandler(socketserver.StreamRequestHandler):
        def handle(self):
            connects.append(self.rfile.readline(2048).decode().strip())
            self.wfile.write(
                b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n"
            )

    monkeypatch.setenv("NO_PROXY", "*")
    with socketserver.TCPServer(("127.0.0.1", 0), ProxyHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with (
                OpenAIBackend(
                    ROOT_MODEL,
                    proxy=f"http://127.0.0.1:{server.server_address[1]}",
                    reasoning_effort="medium",
                    max_output_tokens=4096,
                ) as client,
                pytest.raises(OpenAICallError, match="connection_error"),
            ):
                client.verify_model(timeout=2)
        finally:
            server.shutdown()
            thread.join()
    assert connects == ["CONNECT api.openai.com:443 HTTP/1.1"]


@pytest.mark.parametrize(
    ("answer_type", "gold", "prediction", "parsed", "score"),
    [
        ("LABEL", "['entity']", "Label: **entity**", "entity", 1),
        ("NUMERIC", "[12]", "Answer: 10", "10", 0.5625),
        ("DATE", "[datetime.date(2024, 12, 4)]", "Date: 2024-12-04", "2024-12-04 00:00:00", 1),
        ("USER", "[210]", "User: [210]", "210", 1),
        (
            "COMPARISON",
            "['entity is more common than location']",
            "Answer: entity is more common than location",
            "more common",
            1,
        ),
        ("NUMERIC", "[12]", "Answer: seven", "seven", 0),
    ],
)
def test_pinned_official_score_path(tmp_path, answer_type, gold, prediction, parsed, score):
    path = tmp_path / "evaluation.parquet"
    pq.write_table(arrow.Table.from_pylist([{"answer": gold, "context_window_id": 1}]), path)
    case = Case(
        path,
        0,
        0,
        0,
        {
            "id": 1,
            "dataset": "trec_coarse",
            "task": "original_type",
            "answer_type": "ANSWER_TYPE." + answer_type,
        },
    )
    result = case.evaluate(prediction, ROOT_MODEL)
    assert result["oolong_score"] == score and result["parsed_answer"] == parsed
    assert case.evaluate(None, ROOT_MODEL)["oolong_score"] is None


def test_pinned_dataset_cannot_be_claimed_for_partial_shards(tmp_path, dataset):
    source, _ = dataset
    with pytest.raises(ValueError, match="seven official shards"):
        run(
            arguments(
                [
                    "--dataset-path",
                    str(source),
                    "--dataset-revision",
                    REVISION,
                    "--out",
                    str(tmp_path / "out"),
                    "--dry-run",
                ]
            )
        )
