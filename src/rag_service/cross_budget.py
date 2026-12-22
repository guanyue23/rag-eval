"""Thread-safe hard budget for the cross-collection research agent (pilot only).

Prices are the conservative budget prices used in the 2026-12-20 plan:
input CNY 2 / 1M tokens and output CNY 8 / 1M tokens (NOT an invoice;
actual DeepSeek billing can be lower with cache hits and time-of-day discounts).
A ticket reserves a worst-case amount BEFORE a request; after the response the
ticket is settled with the provider-reported usage. Rejected calls never touch
the network. An API exception conservatively consumes the full reservation.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import threading
from typing import Any, Callable

PRICE_INPUT_CNY_PER_M = Decimal("2")
PRICE_OUTPUT_CNY_PER_M = Decimal("8")
_MILLION = Decimal(1_000_000)
_CENT = Decimal("0.000001")


class BudgetExceeded(RuntimeError):
    """Raised before an LLM call if its worst-case cost cannot fit the hard cap."""


def usage_cost(in_tokens: int | float, out_tokens: int | float) -> Decimal:
    return ((Decimal(str(int(in_tokens))) * PRICE_INPUT_CNY_PER_M +
             Decimal(str(int(out_tokens))) * PRICE_OUTPUT_CNY_PER_M) / _MILLION).quantize(
        _CENT, rounding=ROUND_HALF_UP)


def record_usage_cost(usage: dict) -> Decimal:
    total_in = sum(int(v) for k, v in usage.items() if k.endswith("_in"))
    total_out = sum(int(v) for k, v in usage.items() if k.endswith("_out"))
    return usage_cost(total_in, total_out)


def estimate_input_tokens(messages: list[dict]) -> int:
    """A deliberately conservative prompt-token upper estimate.

    English is usually ~0.25-0.4 token/char and Chinese ~0.6-1 token/char.
    We reserve 3 tokens per character plus per-message overhead. This is not
    a tokenizer call; it only decides whether another request is safe to start.
    """
    chars = sum(len(str(m.get("role", ""))) + len(str(m.get("content", ""))) for m in messages)
    return int(chars) * 3 + 80 * len(messages) + 100


class CostBudget:
    """A reservation ledger; all money values use Decimal CNY."""

    def __init__(self, limit_cny: float | str | Decimal = Decimal("10")) -> None:
        self.limit = Decimal(str(limit_cny))
        if self.limit <= 0:
            raise ValueError("limit_cny must be positive")
        self._lock = threading.Lock()
        self._spent = Decimal("0")
        self._reserved = Decimal("0")
        self._open: dict[int, Decimal] = {}
        self._next_ticket = 1
        self._in = 0
        self._out = 0
        self._calls = 0
        self._rejected = 0
        self._ledger: list[dict] = []
        self.blocked = False

    def reserve(self, messages: list[dict], max_tokens: int) -> int:
        est_in = estimate_input_tokens(messages)
        amount = (Decimal(est_in) * PRICE_INPUT_CNY_PER_M + Decimal(int(max_tokens)) *
                  PRICE_OUTPUT_CNY_PER_M) / _MILLION
        with self._lock:
            if self._spent + self._reserved + amount > self.limit:
                self._rejected += 1
                self.blocked = True
                raise BudgetExceeded(
                    f"hard budget would be exceeded: spent={self._spent} reserved={self._reserved} "
                    f"new_reserve={amount.quantize(_CENT)} limit={self.limit}")
            ticket = self._next_ticket
            self._next_ticket += 1
            self._open[ticket] = amount
            self._reserved += amount
            return ticket

    def settle(self, ticket: int, usage: dict) -> Decimal:
        """Replace one reservation with the actual provider-reported usage cost."""
        ti, to = int(usage.get("in", 0)), int(usage.get("out", 0))
        actual = usage_cost(ti, to)
        with self._lock:
            reserved = self._pop_open(ticket)
            self._spent += actual
            self._calls += 1
            self._in += ti
            self._out += to
            self._ledger.append({"ticket": ticket, "kind": "settled", "in": ti, "out": to,
                                 "cost_cny": str(actual), "reserved_cny": str(reserved)})
            return actual

    def abort(self, ticket: int, reason: str = "") -> Decimal:
        """Conservatively charge the reservation when the request outcome is unknown."""
        with self._lock:
            reserved = self._pop_open(ticket)
            self._spent += reserved
            self._calls += 1
            self._ledger.append({"ticket": ticket, "kind": "aborted_charge_reserved",
                                 "cost_cny": str(reserved), "reason": str(reason)[:240]})
            return reserved

    def _pop_open(self, ticket: int) -> Decimal:
        if ticket not in self._open:
            raise KeyError(f"unknown or already-settled ticket {ticket}")
        amount = self._open.pop(ticket)
        self._reserved -= amount
        return amount

    def adopt_spent(self, spent_cny: float | str | Decimal, input_tokens: int = 0,
                    output_tokens: int = 0, calls: int = 0, reason: str = "resume") -> None:
        """Restore prior spend before any new call; raises if prior spend breaks the cap."""
        with self._lock:
            prior = Decimal(str(spent_cny))
            if self._spent + self._reserved + prior > self.limit:
                self.blocked = True
                raise BudgetExceeded(
                    f"restored spend already exceeds/breaks the cap: prior={prior} limit={self.limit}")
            self._spent += prior
            self._in += int(input_tokens)
            self._out += int(output_tokens)
            self._calls += int(calls)
            self._ledger.append({"ticket": 0, "kind": "restored_spent", "cost_cny": str(prior),
                                 "in": int(input_tokens), "out": int(output_tokens),
                                 "calls": int(calls), "reason": reason})

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "limit_cny": str(self.limit), "spent_cny": str(self._spent.quantize(_CENT)),
                "reserved_cny": str(self._reserved.quantize(_CENT)),
                "remaining_cny": str((self.limit - self._spent - self._reserved).quantize(_CENT)),
                "input_tokens": self._in, "output_tokens": self._out, "calls": self._calls,
                "rejected_calls": self._rejected, "blocked": self.blocked,
                "ledger": list(self._ledger),
            }


def make_budgeted_ask(runtime: Any, budget: CostBudget) -> Callable[..., tuple]:
    """Wrap runtime.ask(messages,max_tokens,json_mode)->(text,usage) with hard accounting."""
    def ask(messages: list[dict], max_tokens: int, json_mode: bool = False):
        ticket = budget.reserve(messages, max_tokens)
        try:
            text, usage = runtime.ask(messages, max_tokens, json_mode)
        except Exception as exc:
            budget.abort(ticket, f"{type(exc).__name__}: {exc}")
            raise
        budget.settle(ticket, usage)
        return text, usage
    return ask
