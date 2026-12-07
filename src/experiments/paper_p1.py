"""Calibrate and evaluate the two fixed-85-request paper policies."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd

from engine.long_horizon_market import EVENT_FREE_LAW, ISSUES, SESSIONS
from engine.market import MINUTES, mark_and_delta
from engine.paths import PROJECT_ROOT
from experiments.holdings_round6 import get_config, load_frozen
from experiments.paper_budget import BudgetPolicy, ONE_WINDOW_SESSIONS, REQUESTS, run_budget_issue
from experiments.paper_followup import (
    ARCHIVE_ROOT, DRAWS, digest, environments, lock, protocol, read_issue, read_json,
    record_process, save_json, save_table, score, verify_books, write_issue,
)
from experiments.run_pilot import DEFAULT_TEACHER
from reporting.long_horizon_analysis import read_table, tail

SEEDS = dict(smoke=261200, calibration=261201, test=261202, bootstrap=261203)
GRID = list(product((.075, .15, .30), (.025, .075, .15)))
LEARNED = BudgetPolicy("budgeted_learned")
BASELINE = "budgeted_threshold"
CALIBRATION_HISTORIES, TEST_HISTORIES = 64, 256


def audit_seeds():
    """Check historical source, manifests and teacher settings before generating test quotes."""
    paths = {p for p in (PROJECT_ROOT / "src").rglob("*.py") if not p.name.startswith("paper_")}
    for name in ("manifest.json", "protocol.json"):
        paths.update(p for p in ARCHIVE_ROOT.rglob(name) if not any(part.startswith("paper_p") for part in p.parts))
    paths.update((DEFAULT_TEACHER / "scripts").rglob("*.py"))
    regex = re.compile(rf"(?<!\d)(?:{'|'.join(map(str, SEEDS.values()))})(?!\d)")
    for path in sorted(paths):
        assert not regex.search(path.read_text(encoding="utf-8-sig")), path
    assert len(set(SEEDS.values())) == len(SEEDS)
    return dict(scanned_files=len(paths), collisions=0)


def verify_budget(frame):
    summary = {}
    for policy, group in frame.groupby("policy"):
        mismatch = (group.calls.ne(REQUESTS) | group.actual_calls.ne(REQUESTS)
                    | group.entry_calls.ne(1) | group.close_calls.ne(29)
                    | (group.triggered_calls + group.fallback_calls).ne(55))
        assert not mismatch.any(), policy
        summary[policy] = dict(contracts=len(group), min_calls=int(group.calls.min()),
                               max_calls=int(group.calls.max()), mismatches=int(mismatch.sum()),
                               actual_requests=int(group.actual_calls.sum()),
                               triggered_calls=int(group.triggered_calls.sum()),
                               fallback_calls=int(group.fallback_calls.sum()))
    return summary


def replay(dh, gates, cutoff, env, policies, *, trace=False):
    _, quotes, previous, variance, closes, cv, market = env
    ledger, trace_table = run_budget_issue(
        quotes, previous, variance, closes, cv, dh, gates, cutoff, policies, trace=trace,
    )
    frame = ledger.merge(market, on="history", validate="many_to_one")
    verify_books(frame, len(market), [policy.name for policy in policies], dh.contract.fee_rate)
    verify_budget(frame)
    assert not frame[["imposed_events", "imposed_reversals"]].to_numpy().any()
    return frame, trace_table


def smoke(out, base, dh, gates, cutoff):
    record_process(out, "smoke")
    market = next(environments(SEEDS["smoke"], 4, dh.contract, count=1))
    simple = BudgetPolicy("threshold_smoke", .15, .075)
    books, orders = replay(dh, gates, cutoff, market, (LEARNED, simple), trace=True)
    assert not orders.duplicated(["policy", "history", "day", "minute"]).any()
    assert orders.groupby(["policy", "history"]).size().eq(84).all()
    assert not ((orders.day == 29) & (orders.minute == MINUTES)).any()
    assert orders.loc[orders.route.eq("close"), "minute"].eq(MINUTES).all()
    for (day, _, policy), group in orders.groupby(["day", "history", "policy"]):
        intraday = sorted(group.loc[group.minute.lt(MINUTES), "minute"])
        if day + 1 in ONE_WINDOW_SESSIONS:
            assert len(intraday) == 1
        else:
            assert len(intraday) == 2 and intraday[0] < MINUTES // 2 <= intraday[1]
    simple_rows = orders[orders.policy.eq(simple.name)]
    assert simple_rows.approved.eq(abs(simple_rows.target - simple_rows.holding).ge(.075)).all()
    _, quotes, _, variance, _, _, _ = market
    for row in simple_rows.itertuples():
        if row.route == "close":
            continue
        twice = row.day + 1 not in ONE_WINDOW_SESSIONS
        start = MINUTES // 2 if twice and row.minute >= MINUTES // 2 else 0
        end = MINUTES // 2 - 1 if twice and start == 0 else MINUTES - 1
        minutes = np.arange(start, end + 1)
        remaining = (dh.contract.days - row.day - minutes / MINUTES) * dh.contract.year_per_day
        spot = quotes[row.day, minutes, row.history]
        _, delta = mark_and_delta(spot, variance[row.day, row.history], remaining, dh.contract.strike)
        hits = minutes[abs(delta - row.holding) >= .15]
        assert row.minute == (hits[0] if len(hits) else end)
        assert row.route == ("trigger" if len(hits) else "fallback")
    save_table(out / "contract_ledgers.csv", books)
    save_table(out / "requests.csv", orders)
    save_json(out / "verification.json", dict(status="passed", protocol=base, call_budget=verify_budget(books),
                                             first_threshold_hit_verified=True))
    print("P1 smoke passed on four paths, including an independent first-trigger check.", flush=True)


def gather(out, base, dh, gates, cutoff, phase, policies, extra=None):
    record_process(out, phase)
    size = CALIBRATION_HISTORIES if phase == "calibration" else TEST_HISTORIES
    manifest_hash = lock(out, dict(protocol=base, stage=phase, histories=size,
                                   seed=SEEDS[phase], policies=[vars(policy) for policy in policies],
                                   calibration=extra))
    started = perf_counter()
    frames = []
    for env in environments(SEEDS[phase], size, dh.contract):
        issue = env[0]
        frame = read_issue(out, issue, manifest_hash)
        if frame is None:
            frame, _ = replay(dh, gates, cutoff, env, policies)
            write_issue(out, issue, manifest_hash, frame)
            print(f"P1 {phase} issue {issue}/{ISSUES} {perf_counter()-started:.1f}s", flush=True)
        else:
            observed = frame.loc[frame.policy.eq(policies[0].name)].sort_values("history")
            np.testing.assert_array_equal(observed.market_sha256, env[-1].market_sha256)
            print(f"P1 {phase} issue {issue}/{ISSUES} resumed", flush=True)
        frames.append(frame)
    books = pd.concat(frames, ignore_index=True)
    verify_books(books, size, [p.name for p in policies], dh.contract.fee_rate)
    audit = dict(status="passed", manifest_sha256=manifest_hash, matched_market_hashes=True,
                 histories=size, issues=ISSUES, call_budget=verify_budget(books),
                 seconds=perf_counter()-started)
    save_table(out / "contract_ledgers.csv", books)
    return books, audit


def calibrate(out, base, dh, gates, cutoff):
    locked = out / "selected_parameters.json"
    if locked.is_file():
        choice = read_json(locked)
        assert digest(out / "manifest.json") == choice["calibration_manifest_sha256"]
        assert read_json(out / "manifest.json")["protocol"] == base
        assert digest(out / "grid_calibration.csv") == choice["grid_sha256"]
        assert read_json(out / "verification.json")["status"] == "passed"
        print("P1 calibration already locked.", flush=True)
        return choice
    grid = tuple(BudgetPolicy(f"grid_{i:02}", a, b) for i, (a, b) in enumerate(GRID))
    books, audit = gather(out, base, dh, gates, cutoff, "calibration", grid)
    histories = books.groupby(["policy", "history"], as_index=False)[["loss", "fees", "calls", "fills", "turnover"]].sum()
    save_table(out / "history_ledgers.csv", histories)
    scores = []
    for i, policy in enumerate(grid):
        group = histories.loc[histories.policy.eq(policy.name)]
        scores.append(dict(grid_index=i, alert_threshold=policy.alert_threshold, order_threshold=policy.order_threshold,
                           histories=len(group), es95=float(tail(group.loss)), mean_fees=float(group.fees.mean()/ISSUES)))
    table = pd.DataFrame(scores)
    index = min(range(len(table)), key=lambda i: (scores[i]["es95"], scores[i]["mean_fees"], i))
    table["selected"] = table.grid_index.eq(index)
    grid_file = out / "grid_calibration.csv"
    save_table(grid_file, table)
    save_json(out / "verification.json", audit)
    choice = dict(**scores[index], grid_sha256=digest(grid_file),
                  calibration_manifest_sha256=digest(out / "manifest.json"))
    save_json(locked, choice)
    print(f"P1 parameters locked: a={choice['alert_threshold']}, b={choice['order_threshold']}", flush=True)
    return choice


def test(out, base, dh, gates, cutoff, choice):
    simple = BudgetPolicy(BASELINE, choice["alert_threshold"], choice["order_threshold"])
    policies = (LEARNED, simple)
    names = tuple(policy.name for policy in policies)
    books, audit = gather(out, base, dh, gates, cutoff, "test", policies, extra=choice)
    history, card, contrasts, draws = score(books, names, (names,), SEEDS["bootstrap"])
    for key in ("entry_calls", "close_calls", "triggered_calls", "fallback_calls", "actual_calls"):
        card[key + "_per_contract"] = card.policy.map(books.groupby("policy")[key].mean())
    card["trigger_share"] = card.triggered_calls_per_contract / 55.
    card["fallback_share"] = card.fallback_calls_per_contract / 55.
    for file, frame in (("history_ledgers", history), ("scorecard", card),
                        ("comparisons", contrasts), ("paired_bootstrap", draws)):
        save_table(out / f"{file}.csv", frame)
    save_json(out / "verification.json", audit)
    print(f"P1 test verified\n{card.to_string(index=False)}\n{contrasts.to_string(index=False)}", flush=True)


def run(args):
    config = get_config(args)
    dh, gates = load_frozen(config)
    out = args.output
    base = protocol(config, dh, [Path(__file__).resolve(), Path(__file__).with_name("paper_budget.py").resolve()])
    base.update(seeds=SEEDS, seed_audit=audit_seeds(), market=EVENT_FREE_LAW, issues=ISSUES,
                sessions=SESSIONS, bootstrap_draws=DRAWS, calibration_histories=CALIBRATION_HISTORIES,
                test_histories=TEST_HISTORIES, threshold_grid=[list(pair) for pair in GRID],
                threshold_selection=["minimum empirical ES95", "lower mean fee", "earlier grid index"],
                window_rule=dict(entry=1, closes=29, intraday=55, total=REQUESTS,
                                 one_window_sessions=list(ONE_WINDOW_SESSIONS),
                                 one_window_minutes=[0, 389], two_window_minutes=[[0, 194], [195, 389]],
                                 fallback="last minute if no trigger, then apply the arm's approval rule",
                                 event_order="check trigger first at the final quote",
                                 shared_entry="same target and fees from identical C0 inputs, one counted network request per account"))
    cutoff = config["review_cut"]
    if args.stage == "smoke":
        smoke(out / "smoke", base, dh, gates, cutoff)
        return
    p0 = PROJECT_ROOT / "result" / "paper_p0_jump_extension"
    assert all(read_json(p0 / env / "verification.json")["status"] == "passed" for env in ("event_free", "stress"))
    assert read_json(out / "smoke" / "verification.json")["protocol"] == base
    lock(out, base)
    choice = calibrate(out / "calibration", base, dh, gates, cutoff)
    if args.stage == "run":
        test(out / "test", base, dh, gates, cutoff, choice)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "calibrate", "run"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "result/paper_p1_call_budget")
    parser.add_argument("--dh-root", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--original", type=Path)
    run(parser.parse_args())
