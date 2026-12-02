"""Reproduce the independent pilot review without fitting any parameters or writing results."""
from engine.paths import PROJECT_ROOT

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from market import Contract, MINUTES, mark_and_delta, quotes


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def es95(loss):
    descending = np.sort(loss, axis=-1)[..., ::-1]
    mass = descending.shape[-1] * 0.05
    count = int(mass)
    return (descending[..., :count].sum(axis=-1) +
            (mass - count) * descending[..., count]) / mass


def scheduled_delta(c, scenario, n, seed, schedule):
    # Replay the original quote generator. Keep a separate gains-based ledger.
    previous = np.full(n, c.spot)
    position = np.zeros(n)
    gains = np.zeros(n)
    fees = np.zeros(n)
    for _, minute, spot, variance, remaining, _ in quotes(c, scenario, n, seed):
        gains += position * (spot - previous)
        if minute in schedule:
            _, delta = mark_and_delta(spot, variance, remaining, c.strike)
            qty = delta - position
            qty[np.abs(qty) < 1e-12] = 0.0
            fees += c.fee_rate * spot * np.abs(qty)
            position += qty
        previous = spot
    return np.maximum(spot - c.strike, 0.0) - gains + fees, fees, spot


def event_decisions(run, meta, scenario, minute, teacher, gates):
    """Recover all accounts at one event with the unchanged, frozen replay loop."""
    import run_pilot
    from unittest.mock import patch

    captured = {}
    clock = None

    def stream(*args):
        nonlocal clock
        for tick in quotes(*args):
            clock = tick[:2]
            yield tick
            if clock == (meta["event_day"], minute):
                return

    class ObservedAccount(run_pilot.PaperAccount):
        def execute(self, spot, target, approved, fee_rate):
            if clock == (meta["event_day"], minute):
                captured.update(spot=spot.copy(), position=self.position.copy(),
                                target=target.copy(), approved=approved.copy())
            return super().execute(spot, target, approved, fee_rate)

    with patch.object(run_pilot, "quotes", stream), patch.object(run_pilot, "PaperAccount", ObservedAccount):
        _, _, rows = run_pilot.replay(teacher, gates, meta["diagnostics"]["review_threshold"],
                                      scenario, "adaptive", meta["paths_per_scenario"], meta["test_seeds"][scenario])
    saved = [r for r in read_rows(run / "trace.csv") if r["scenario"] == scenario and
             (int(r["day"]), int(r["minute"])) <= (meta["event_day"], minute)]
    assert len(saved) == len(rows)
    for old, new in zip(saved, rows):
        for field in ("day", "minute", "teacher_called", "approved", "cash", "position_after", "spot"):
            np.testing.assert_allclose(float(old[field]), new[field], atol=1e-10)
    return captured


def review(run):
    meta = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    records = read_rows(run / "path_metrics.csv")
    contract = Contract(**meta["contract"])
    rng = np.random.default_rng(20261128)
    n = meta["paths_per_scenario"]
    print("Scenario | ES95 adaptive / scheduled / minute / delta | delta fees")
    print("Differences below are adaptive minus comparator, with paired percentile intervals.")
    for scenario, seed in meta["test_seeds"].items():
        def rows(strategy):
            return sorted((r for r in records if r["scenario"] == scenario and r["strategy"] == strategy),
                          key=lambda r: int(r["path_id"]))
        saved = [rows(s) for s in ("adaptive", "scheduled", "every_minute")]
        assert all([int(r["path_id"]) for r in group] == list(range(n)) for group in saved)
        delta, fees, final_spot = scheduled_delta(contract, scenario, n, seed, meta["schedule_minutes"])
        for group in saved:
            np.testing.assert_allclose(final_spot, [float(r["final_spot"]) for r in group], rtol=1e-13)
        losses = [np.array([float(r["loss"]) for r in group]) for group in saved] + [delta]
        scores = np.array([es95(x) for x in losses])
        print(scenario, scores.round(5), round(fees.mean(), 5))
        differences = []
        for _ in range(20):
            idx = rng.integers(n, size=(1000, n))
            boot = np.array([es95(x[idx]) for x in losses])
            differences.append(boot[0] - boot[1:])
        intervals = np.quantile(np.concatenate(differences, axis=1), [0.025, 0.975], axis=1)
        for name, diff, ci in zip(("scheduled", "every_minute", "delta"), scores[0]-scores[1:], intervals.T):
            print(f"  {name}: {diff:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]")

    # Conditional diagnostic using the training objective's zero-drift diffusion.
    # Midpoint normal quantiles approximate the expectation without random draws.
    import torch
    from policy import DecisionNet, Teacher
    from run_pilot import DEFAULT_TEACHER

    torch.set_num_threads(1)
    teacher = Teacher(DEFAULT_TEACHER, DEFAULT_TEACHER / "results/single_call_option/ours_stock/experiment.pt")
    gates = DecisionNet()
    gates.load_state_dict(torch.load(run / "decision.pt", map_location="cpu", weights_only=True)["state_dict"])
    gates.eval()
    z = ndtri((np.arange(16384) + 0.5) / 16384)
    for scenario, minute in (("gap", 0), ("reversal", 20)):
        event = event_decisions(run, meta, scenario, minute, teacher, gates)
        spot, pos, target = (event[key][:, None] for key in ("spot", "position", "target"))
        remaining = (contract.days - meta["event_day"] - minute / MINUTES) * contract.year_per_day
        horizon = min(remaining, 60 / MINUTES * contract.year_per_day)
        var = contract.variance
        future = spot * np.exp(-var*horizon/2 + np.sqrt(var*horizon)*z)
        start, delta = mark_and_delta(spot, var, remaining, contract.strike)
        end, _ = mark_and_delta(future, var, remaining-horizon, contract.strike)
        hold = es95(end-start-pos*(future-spot))
        trade = es95(end-start-target*(future-spot)) + (abs(target-pos)*spot*contract.fee_rate).ravel()
        preferred, approved = trade < hold, event["approved"]
        print(f"{scenario} minute {minute}, path 0: delta={delta.item(0):.6f}, hold={hold[0]:.6f}, "
              f"proposal={trade[0]:.6f}, approved={approved[0]}")
        print(f"  All paths: approve / proxy prefers hold={np.sum(approved & ~preferred)}, "
              f"approve / proxy prefers trade={np.sum(approved & preferred)}, "
              f"decline / proxy prefers hold={np.sum(~approved & ~preferred)}, "
              f"decline / proxy prefers trade={np.sum(~approved & preferred)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=PROJECT_ROOT / "result" / "pilot")
    review(parser.parse_args().results)
