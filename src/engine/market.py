"""A synthetic minute quote stream, a cheap call mark, and a cash ledger."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


SCENARIOS = ("ordinary", "choppy", "gradual", "gap", "reversal")
MINUTES = 390
EVENT_DAY = 10  # zero based


@dataclass(frozen=True)
class Contract:
    spot: float
    strike: float
    variance: float
    days: int
    year_per_day: float
    fee_rate: float


def quotes(contract, scenario, paths, seed):
    """One executable quote per minute, plus a valuation-only close at minute 390."""
    if scenario not in SCENARIOS or paths < 1:
        raise ValueError("Choose a known scenario and at least one path")
    rng = np.random.default_rng(seed)
    spot = np.full(paths, contract.spot, dtype=float)
    dt = contract.year_per_day / MINUTES
    for day in range(contract.days):
        close = spot.copy()
        if scenario in ("gap", "reversal") and day == EVENT_DAY:
            spot = close * 1.30
        for minute in range(MINUTES + 1):
            variance = contract.variance * (4 if scenario == "choppy" else 1)
            if minute:
                step = rng.normal(-0.5 * variance * dt, np.sqrt(variance * dt), paths)
                if scenario == "gradual" and day == EVENT_DAY:
                    step += np.log(1.12) / MINUTES
                if scenario == "choppy" and day == EVENT_DAY:
                    step += (1 if (minute - 1) // 20 % 2 == 0 else -1) * 0.0007
                spot = spot * np.exp(step)
                if scenario == "reversal" and day == EVENT_DAY and minute == 20:
                    spot *= 0.80
            remaining = (contract.days - day - minute / MINUTES) * contract.year_per_day
            yield day, minute, spot, variance, max(remaining, 0.0), close


def mark_and_delta(spot, variance, remaining, strike):
    """Zero-rate Black–Scholes proxy for monitoring a single short call."""
    sd = np.sqrt(np.maximum(variance * remaining, 1e-15))
    d1 = np.log(spot / strike) / sd + 0.5 * sd
    delta = ndtr(d1)
    return spot * delta - strike * ndtr(d1 - sd), delta


class PaperAccount:
    def __init__(self, paths):
        self.position = np.zeros(paths)
        self.cash = np.zeros(paths)
        self.fees = np.zeros(paths)
        self.trades = np.zeros(paths, dtype=int)

    def execute(self, spot, target, approved, fee_rate):
        """A quote is executable at its displayed price; friction is charged once."""
        quantity = np.where(approved, target - self.position, 0.0)
        quantity[np.abs(quantity) < 1e-12] = 0.0
        fee = np.abs(quantity) * spot * fee_rate
        self.cash -= quantity * spot + fee
        self.position += quantity
        self.fees += fee
        self.trades += quantity != 0
        return quantity, fee

    def value(self, spot, call_mark):
        return self.cash + self.position * spot - call_mark


def expected_shortfall(values, level=0.95, axis=-1):
    """Empirical upper-tail mean with fractional mass at the quantile."""
    data = np.sort(np.moveaxis(np.asarray(values), axis, -1), axis=-1)[..., ::-1]
    if not 0 <= level < 1 or not data.shape[-1]:
        raise ValueError("Need losses and a tail level in [0, 1)")
    weights = np.clip(data.shape[-1] * (1 - level) - np.arange(data.shape[-1]), 0, 1)
    return np.sum(data * weights, axis=-1) / weights.sum()
