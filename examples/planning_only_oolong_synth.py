"""Run Plan-RLM with pinned official GPT-5 models on OOLONG-Synth."""

import argparse
import json
import subprocess
import time
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

from benchmarks.oolong_synth import (
    EVALUATOR,
    REVISION,
    Case,
    case_manifest,
    read_inputs,
    scan_dataset,
)
from rlm.supervised_rlm import RunConfig, SessionRuntime
from rlm.supervised_rlm.metrics import elapsed
from rlm.supervised_rlm.openai_backend import (
    BASE_URL,
    CONTEXT_WINDOW,
    MAX_OUTPUT_TOKENS,
    REASONING_EFFORTS,
    OpenAIBackend,
    OpenAICallError,
    proxy_endpoint,
)
from rlm.supervised_rlm.pricing import (
    ROOT_MODEL,
    SUB_MODEL,
    Pricing,
    SpendingBudget,
    summarize_benchmark,
)
from rlm.supervised_rlm.storage import write_json

DEFAULT_DATASET = Path("/workspace/rlm-repro/data/raw/oolong_synth_paper/data")


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_dollars(value: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("expected a positive dollar amount") from None
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive dollar amount")
    return number


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-revision", default=REVISION)
    parser.add_argument("--dataset-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--dataset-subset", default="trec_coarse")
    parser.add_argument("--context-length", type=positive_integer, default=131072)
    parser.add_argument("--case-id", type=int)
    parser.add_argument("--case-limit", type=positive_integer, default=1)
    parser.add_argument("--root-model", choices=(ROOT_MODEL,), default=ROOT_MODEL)
    parser.add_argument("--sub-model", choices=(SUB_MODEL,), default=SUB_MODEL)
    parser.add_argument("--root-reasoning-effort", choices=REASONING_EFFORTS, default="medium")
    parser.add_argument("--sub-reasoning-effort", choices=REASONING_EFFORTS, default="medium")
    parser.add_argument(
        "--max-output-tokens", type=positive_integer, default=RunConfig().max_output_tokens
    )
    parser.add_argument("--base-url", choices=(BASE_URL,), default=BASE_URL)
    parser.add_argument("--proxy", help="Explicit namespace proxy URL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline-seconds", type=positive_integer, default=3600)
    parser.add_argument("--max-case-cost-usd", type=positive_dollars, default=Decimal("5"))
    parser.add_argument(
        "--pricing-config", type=Path, help="Override the audited standard pricing JSON"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Write data manifests without API calls"
    )
    args = parser.parse_args(argv)
    if args.case_id is not None and args.case_limit != 1:
        parser.error("--case-id selects one case and requires --case-limit 1")
    if args.max_output_tokens > MAX_OUTPUT_TOKENS:
        parser.error(f"--max-output-tokens cannot exceed {MAX_OUTPUT_TOKENS}")
    if not args.dry_run and not args.proxy:
        parser.error("--proxy is required for OpenAI execution")
    return args


def git_revision() -> str:
    root = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def run_case(
    case: Case,
    question: str,
    context: str,
    manifest: dict,
    runtime: SessionRuntime,
    config: RunConfig,
    budget: SpendingBudget,
):
    case_dir = runtime.folder
    started = time.perf_counter_ns()
    handle = runtime.start_run(question, context, config)
    interrupted = False
    try:
        outcome = runtime.run(handle.run_id)
    except KeyboardInterrupt:
        outcome = runtime.outcome
        interrupted = True
    assert outcome is not None
    case_wall_time_ms = elapsed(started)
    write_json(case_dir / "dataset_manifest.json", manifest)
    cost, behavior = runtime.metrics.openai_summary()
    cost.update(
        {
            "pricing_version": budget.pricing.version,
            "known_cost_lower_bound_usd": cost["total_cost_usd"],
            "confirmed_dashboard_charge_usd": None,
            "safety_limit_usd": str(budget.limit),
            "unresolved_reservation_usd": str(budget.unresolved),
            "request_stop_reason": budget.stop_reason,
        }
    )
    evaluation_started = time.perf_counter_ns()
    try:
        evaluation = case.evaluate(
            outcome.final_text if outcome.status == "COMPLETED" else None, runtime.backend.model
        )
    except (KeyError, TypeError, ValueError, SyntaxError) as error:
        evaluation = {
            "evaluation_status": "evaluation_error",
            "evaluator_version": EVALUATOR,
            "error_type": type(error).__name__,
            "case_id": case.identity["id"],
            "predicted_answer": outcome.final_text,
            "oolong_score": None,
        }
    evaluation.update(
        completion_status=outcome.status,
        evaluation_ms=elapsed(evaluation_started),
    )
    write_json(case_dir / "evaluation.json", evaluation)
    write_json(case_dir / "cost_summary.json", cost)
    metrics_path = case_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics.update(
        **behavior,
        case_wall_clock_ms=case_wall_time_ms,
        evaluation_ms=evaluation["evaluation_ms"],
        root_llm_calls=cost["root_llm_calls"],
        sub_llm_calls=cost["sub_llm_calls"],
        total_tokens=cost["total_tokens"],
        task_submission_count=metrics["candidates_submitted"],
        task_failure_count=metrics["failed_tasks"],
        cost_summary=cost,
    )
    write_json(metrics_path, metrics)
    return (
        {"case_id": case.identity["id"], "outcome": outcome.status, **evaluation},
        cost,
        interrupted,
    )


def run(args: argparse.Namespace) -> int:
    cases, manifest = scan_dataset(
        args.dataset_path,
        args.dataset_revision,
        args.dataset_split,
        args.dataset_subset,
        args.context_length,
    )
    if args.case_id is not None:
        cases = [case for case in cases if case.identity["id"] == args.case_id]
        if not cases:
            raise ValueError("The requested case ID is outside the selected dataset group")
    if args.case_limit > len(cases):
        raise ValueError("The case limit exceeds the size of the selected dataset group")
    cases = cases[: args.case_limit]
    inputs = list(read_inputs(cases))
    pricing = Pricing.load(args.pricing_config) if args.pricing_config else Pricing()
    config = RunConfig(context_window=CONTEXT_WINDOW, max_output_tokens=args.max_output_tokens)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_json(
        args.out / "config.json",
        {
            "method": "Explicit Global Planning + RLM_call",
            "git_commit": git_revision(),
            "api": "Chat Completions",
            "base_url": args.base_url,
            "proxy": proxy_endpoint(args.proxy) if args.proxy else None,
            "token_counter": "tiktoken encoding_for_model, 4 framing tokens per message plus 64",
            "root_model": args.root_model,
            "sub_model": args.sub_model,
            "root_reasoning_effort": args.root_reasoning_effort,
            "sub_reasoning_effort": args.sub_reasoning_effort,
            "harness": config,
            "deadline_seconds": args.deadline_seconds,
            "max_case_cost_usd": str(args.max_case_cost_usd),
            "case_limit": args.case_limit,
            "dry_run": args.dry_run,
            "case_ids": [case.identity["id"] for case in cases],
        },
    )
    write_json(args.out / "pricing.json", pricing.metadata())
    selected = [
        case_manifest(case, question, context, manifest) for case, question, context in inputs
    ]
    write_json(args.out / "dataset_manifest.json", {**manifest, "selected_cases": selected})
    if args.dry_run:
        return 0

    options = {
        "base_url": args.base_url,
        "proxy": args.proxy,
        "max_output_tokens": args.max_output_tokens,
    }
    results, costs = [], []
    preflight_passed = False
    try:
        with (
            OpenAIBackend(
                args.root_model, reasoning_effort=args.root_reasoning_effort, **options
            ) as root,
            OpenAIBackend(
                args.sub_model, reasoning_effort=args.sub_reasoning_effort, **options
            ) as sub,
        ):
            root.verify_model()
            sub.verify_model()
            write_json(
                args.out / "preflight.json", {"status": "passed", "models": [root.model, sub.model]}
            )
            preflight_passed = True
            for (case, question, context), metadata in zip(inputs, selected, strict=True):
                budget = SpendingBudget(pricing, args.max_case_cost_usd)
                case_dir = args.out / f"case-{case.identity['id']}"
                runtime = SessionRuntime(root, case_dir, child_backend=sub, spending_budget=budget)
                result, cost, interrupted = run_case(
                    case,
                    question,
                    context,
                    metadata,
                    runtime,
                    replace(config, deadline=time.time() + args.deadline_seconds),
                    budget,
                )
                results.append(result)
                costs.append(cost)
                if interrupted or budget.stop_reason or result["outcome"] == "FAILED":
                    break
    except (OpenAICallError, ValueError) as error:
        if preflight_passed:
            raise
        write_json(args.out / "preflight.json", {"status": "failed", "error": str(error)})
    finally:
        benchmark = summarize_benchmark(costs, expected_cases=len(cases))
        write_json(args.out / "cost_summary.json", benchmark)
        write_json(args.out / "results.json", {"requested_cases": len(cases), "results": results})
    return int(
        len(results) != len(cases)
        or any(result["evaluation_status"] != "scored" for result in results)
    )


def main() -> int:
    return run(arguments())


if __name__ == "__main__":
    raise SystemExit(main())
