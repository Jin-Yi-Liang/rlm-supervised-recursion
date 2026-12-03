"""OpenAI standard-tier usage pricing and shared per-case spending limit."""

import json
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean, median, pstdev, stdev
from threading import Lock
from typing import TYPE_CHECKING

from rlm.supervised_rlm.schemas import AgentRole, BudgetExhausted

if TYPE_CHECKING:
    from rlm.supervised_rlm.metrics import LLMCallRecord, TokenUsage

ROOT_MODEL = "gpt-5-2025-08-07"
SUB_MODEL = "gpt-5-mini-2025-08-07"
PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"
PRICING_VERSION = "openai-standard-2026-12-04"
PRICING_CHECKED_AT = "2026-12-04"
MILLION = Decimal(1_000_000)
RATE_NAMES = ("input", "cached_input", "output")

STANDARD_RATES = {
    "gpt-5": ("1.25", "0.125", "10.00"),
    "gpt-5-mini": ("0.25", "0.025", "2.00"),
}
MODEL_FAMILIES = {ROOT_MODEL: "gpt-5", SUB_MODEL: "gpt-5-mini"}


@dataclass(frozen=True)
class Cost:
    input_cost_usd: Decimal = Decimal(0)
    cached_input_cost_usd: Decimal = Decimal(0)
    output_cost_usd: Decimal = Decimal(0)

    @property
    def total_cost_usd(self) -> Decimal:
        return self.input_cost_usd + self.cached_input_cost_usd + self.output_cost_usd

    def as_dict(self) -> dict[str, str]:
        return {
            **{field.name: str(getattr(self, field.name)) for field in fields(self)},
            "total_cost_usd": str(self.total_cost_usd),
        }


@dataclass(frozen=True)
class Pricing:
    version: str = PRICING_VERSION
    checked_at: str = PRICING_CHECKED_AT
    rates: dict[str, tuple[str, str, str]] = field(default_factory=STANDARD_RATES.copy)

    @classmethod
    def load(cls, path: Path) -> "Pricing":
        raw = json.loads(path.read_text())
        metadata = {
            "pricing_source_url": PRICING_SOURCE,
            "currency": "USD",
            "service_tier": "default",
            "provider": "OpenAI",
        }
        try:
            if any(raw[key] != value for key, value in metadata.items()):
                raise ValueError
            version, checked = raw["pricing_version"], raw["pricing_checked_at"]
            date.fromisoformat(checked)
            models = raw["rates_per_million"]
            if (
                not isinstance(version, str)
                or not version.strip()
                or models.keys() != STANDARD_RATES.keys()
            ):
                raise ValueError
            rates = {}
            for model, model_rates in models.items():
                input_rate, cached, output = (Decimal(str(model_rates[key])) for key in RATE_NAMES)
                if any(not rate.is_finite() or rate < 0 for rate in (input_rate, cached, output)):
                    raise ValueError
                if cached > input_rate:
                    raise ValueError
                rates[model] = (str(input_rate), str(cached), str(output))
        except (AttributeError, InvalidOperation, KeyError, TypeError, ValueError):
            raise ValueError("Invalid OpenAI standard-tier pricing configuration") from None
        return cls(version, checked, rates)

    def metadata(self) -> dict:
        return {
            "pricing_version": self.version,
            "pricing_checked_at": self.checked_at,
            "pricing_source_url": PRICING_SOURCE,
            "currency": "USD",
            "provider": "OpenAI",
            "service_tier": "default",
            "rates_per_million": {
                model: dict(zip(RATE_NAMES, rates, strict=True))
                for model, rates in self.rates.items()
            },
        }

    def cost(self, model: str | None, input_tokens: int, cached: int, output: int) -> Cost | None:
        rates = self.rates.get(MODEL_FAMILIES.get(model, model))
        if rates is None:
            return None
        return Cost(
            *(
                Decimal(tokens) * Decimal(price) / MILLION
                for tokens, price in zip(
                    (input_tokens - cached, cached, output), rates, strict=True
                )
            )
        )

    def from_usage(self, model: str | None, usage: "TokenUsage", tier: str | None) -> Cost | None:
        if tier not in (None, "default"):
            return None
        prompt, output = usage.input_tokens, usage.output_tokens
        cached = usage.prompt_cache_hit_tokens
        if cached is None:
            cached = 0  # OpenAI omitted cache details, so bill all input at the uncached rate.
        if (
            usage.source != "PROVIDER"
            or any(type(value) is not int or value < 0 for value in (prompt, cached, output))
            or cached > prompt
        ):
            return None
        return self.cost(model, prompt, cached, output)


class SpendingBudget:
    def __init__(self, pricing: Pricing, limit: Decimal):
        if not limit.is_finite() or limit <= 0:
            raise ValueError("The per-case USD limit must be positive and finite")
        self.pricing = pricing
        self.limit = limit
        self.in_flight = Decimal(0)
        self.known = Decimal(0)
        self.unresolved = Decimal(0)
        self.stop_reason: str | None = None
        self.lock = Lock()

    def reserve(self, model: str, input_limit: int, output_limit: int) -> Decimal:
        maximum = self.pricing.cost(model, input_limit, 0, output_limit)
        if maximum is None:
            raise BudgetExhausted("The requested OpenAI model has no configured price")
        amount = maximum.total_cost_usd
        with self.lock:
            if self.stop_reason is not None:
                raise BudgetExhausted(self.stop_reason)
            if self.known + self.in_flight + self.unresolved + amount > self.limit:
                raise BudgetExhausted("OpenAI USD budget cannot cover another request")
            self.in_flight += amount
        return amount

    def settle(
        self, amount: Decimal, cost: Cost | None, failure: str | None, *, attempted: bool
    ) -> None:
        with self.lock:
            self.in_flight -= amount
            if not attempted:
                return
            if cost is None:
                self.unresolved += amount
            else:
                self.known += cost.total_cost_usd
            if self.stop_reason is None:
                self.stop_reason = failure or (
                    "OpenAI call cost unavailable" if cost is None else None
                )


def cost_group(records: Iterable["LLMCallRecord"]) -> dict:
    calls = {record.request_id: record for record in records}.values()
    known = [record for record in calls if record.cost is not None]
    total = Cost(
        *(
            sum((getattr(record.cost, field.name) for record in known), Decimal(0))
            for field in fields(Cost)
        )
    )
    tokens = ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens")
    token_totals = {}
    for name in tokens:
        values = [value for record in calls if (value := getattr(record.usage, name)) is not None]
        token_totals[name] = sum(values) if values else None
    cached = [
        record.cached_input_tokens for record in calls if record.cached_input_tokens is not None
    ]
    return {
        **total.as_dict(),
        **token_totals,
        "cached_input_tokens": sum(cached) if cached else None,
        "llm_calls": len(calls),
        "unknown_cost_calls": len(calls) - len(known),
        "cost_coverage": len(known) / len(calls) if calls else None,
        "complete": len(known) == len(calls),
        "cost_status": "complete" if len(known) == len(calls) else "known_lower_bound",
    }


def summarize_case(records: Iterable["LLMCallRecord"]) -> dict:
    calls = list(records)
    models = sorted({record.actual_model or record.model for record in calls})
    by_model = {
        model: cost_group(
            record for record in calls if (record.actual_model or record.model) == model
        )
        for model in models
    }
    root, sub = (
        cost_group(record for record in calls if record.agent_role == role)
        for role in (AgentRole.ROOT, AgentRole.CHILD)
    )
    return {
        **cost_group(calls),
        "root_cost_usd": root["total_cost_usd"],
        "sub_cost_usd": sub["total_cost_usd"],
        "cost_by_role": {"ROOT": root, "CHILD": sub},
        "cost_by_model": by_model,
        "root_llm_calls": root["llm_calls"],
        "sub_llm_calls": sub["llm_calls"],
        "total_llm_calls": root["llm_calls"] + sub["llm_calls"],
        "judge_cost_usd": "0",
    }


def summarize_benchmark(cases: list[dict], expected_cases: int | None = None) -> dict:
    values = [Decimal(case["total_cost_usd"]) for case in cases]
    requested = expected_cases if expected_cases is not None else len(cases)
    complete = bool(cases) and len(cases) == requested and all(case["complete"] for case in cases)
    return {
        "case_count": len(cases),
        "requested_cases": requested,
        "complete": complete,
        "unknown_cost_calls": sum(case["unknown_cost_calls"] for case in cases),
        "known_cost_lower_bound_usd": str(sum(values, Decimal(0))),
        "total_api_cost_usd": str(sum(values, Decimal(0))) if complete else None,
        "mean_api_cost_usd": str(mean(values)) if complete else None,
        "population_cost_stddev_usd": str(pstdev(values)) if complete else None,
        "sample_cost_stddev_usd": str(stdev(values)) if complete and len(values) > 1 else None,
        "min_api_cost_usd": str(min(values)) if complete else None,
        "max_api_cost_usd": str(max(values)) if complete else None,
        "median_api_cost_usd": str(median(values)) if complete else None,
    }
