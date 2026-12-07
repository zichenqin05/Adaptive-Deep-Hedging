"""Add the original Close-anchored policy to both archived seed-14101 markets."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from engine.long_horizon_market import EVENT_FREE_LAW, HISTORIES, ISSUES, LAW, SESSIONS
from engine.paths import PROJECT_ROOT
from engine.replay import run_issue
from experiments.holdings_round6 import get_config, load_frozen
from experiments.paper_followup import (
    ACTIVITY, ARCHIVE_ROOT, DRAWS, digest, environments, lock, protocol, read_issue,
    read_json, record_process, save_json, save_table, score, verify_books, write_issue,
)
from experiments.run_pilot import DEFAULT_TEACHER
from reporting.long_horizon_analysis import read_table
from strategies import close_anchored, existing_adaptive, original_daily_close

MARKET_SEED, BOOTSTRAP_SEED = 14101, 14102
POLICIES = ("daily_close", "final", "close_anchored")
CONTRASTS = (("close_anchored", "daily_close"), ("close_anchored", "final"), ("final", "daily_close"))
SMOKE_IDS = [0, 49, 255]
KEYS = ["loss", *ACTIVITY, "entry_calls", "entry_fee", "entry_fills"]


def archive_inputs(name, base, config):
    archive = ARCHIVE_ROOT / name
    manifest = read_json(archive / "manifest.json")
    assert manifest.get("seed", manifest.get("market_seed")) == MARKET_SEED
    assert manifest["market"] == (LAW if name == "final_daily_close" else EVENT_FREE_LAW)
    assert manifest["bootstrap"]["seed"] == BOOTSTRAP_SEED
    assert (manifest["histories"], manifest["sessions"], manifest["issues"]) == (HISTORIES, SESSIONS, ISSUES)
    if name == "final_daily_close":
        assert manifest["weights"] == {key: config[key] for key in ("original_sha256", "dh_sha256")}
        assert manifest["thresholds"]["gate1"] == config["review_cut"]
        for key, val in manifest["thresholds"].items():
            assert val == base["thresholds"][key]
        assert manifest["contract"] == base["contract"]
    else:
        assert manifest["dh_sha256"] == config["dh_sha256"]
        assert manifest["gates_sha256"] == config["original_sha256"]
    files = [archive / "manifest.json", archive / "comparison.csv", archive / "history_ledgers.csv"]
    if name == "final_daily_close":
        files.extend(archive / "issues" / f"issue_{i:02}.csv" for i in range(1, ISSUES + 1))
    return archive, {str(p.relative_to(ARCHIVE_ROOT)): digest(p) for p in files}


def compare_archived(current, archive, keys):
    index = [name for name in ("policy", "history", "issue") if name in current and name in archive]
    first = current.set_index(index)[keys].sort_index()
    second = archive.set_index(index)[keys].reindex(first.index)
    pd.testing.assert_frame_equal(first, second, check_dtype=False, check_exact=False, rtol=0, atol=1e-9)


def replay_chunk(dh, gates, cutoff, env, archive, sample=None):
    issue, quotes, previous, variance, closes, cv, data = env
    entry = dh.propose(0, closes[0], cv[0], np.zeros(HISTORIES))
    ids = np.arange(HISTORIES) if sample is None else np.array(sample)
    daily, daily_tape = original_daily_close.replay_daily(
        dh, closes[:, ids], cv[:, ids], quotes[:, 0, ids], entry[ids],
    )
    assert daily_tape.loc[daily_tape.close_index.eq(30), "decision"].eq(False).all()
    assert daily_tape.loc[daily_tape.close_index.eq(30), "shares_traded"].eq(0).all()
    daily["scheduled_calls"] = 0
    pieces = [daily]
    if archive is not None:
        old = read_table(archive / "issues" / f"issue_{issue:02}.csv")
        for policy in ("daily_close", "final"):
            aligned = old.loc[old.policy.eq(policy)].sort_values("history")
            np.testing.assert_array_equal(aligned.history, data.history)
            np.testing.assert_array_equal(aligned.market_sha256, data.market_sha256)
        compare_archived(daily.assign(history=ids), old, [*KEYS, "final_spot", "final_cash", "final_position"])
    if archive is None or sample is not None:
        basic, _, _ = run_issue(
            quotes[..., ids], previous[:, ids], variance[:, ids], dh, gates, cutoff,
            designs=(existing_adaptive.POLICY,), measure_timing=True,
            initial_target=entry[ids], breakdown=True,
        )
        basic["close_calls_after_entry"] = 0
        assert basic.scheduled_calls.eq(60).all()
        if archive is not None:
            compare_archived(basic.assign(history=ids), old, [*KEYS, "final_spot", "final_cash", "final_position"])
        pieces.append(basic)
    else:
        basic = old.loc[old.policy.eq("final")].drop(columns=list(set(data) & set(old) - {"history"}))
        pieces.append(basic)
    close, _, _ = run_issue(
        quotes[..., ids], previous[:, ids], variance[:, ids], dh, gates, cutoff,
        designs=(close_anchored.POLICY,), measure_timing=True, initial_target=entry[ids], breakdown=True,
    )
    close["close_calls_after_entry"] = close.close_calls
    assert close.close_calls.eq(29).all()
    pieces.append(close)
    if sample is not None:
        pieces = [frame.assign(history=ids) for frame in pieces]
    frame = pd.concat(pieces, ignore_index=True).merge(data, on="history", validate="many_to_one")
    verify_books(frame, HISTORIES, POLICIES, dh.contract.fee_rate, ids=sample)
    return frame


def run(args):
    stress = args.environment == "stress"
    out = args.output / args.environment
    stage_out = out / "smoke" if args.stage == "smoke" else out
    record_process(stage_out, args.stage)
    config = get_config(args)
    dh, gates = load_frozen(config)
    base = protocol(config, dh, [Path(__file__).resolve()])
    name = "final_daily_close" if stress else "no_event_daily_close"
    archive, archive_hashes = archive_inputs(name, base, config)
    base.update(environment=args.environment, market=LAW if stress else EVENT_FREE_LAW,
                seeds=dict(market=MARKET_SEED, bootstrap=BOOTSTRAP_SEED), draws=DRAWS,
                histories=HISTORIES, sessions=SESSIONS, issues=ISSUES, archive_hashes=archive_hashes,
                stress_basic_uses_archive=stress, policies=list(POLICIES))
    if args.stage == "smoke":
        env = next(environments(MARKET_SEED, HISTORIES, dh.contract, stress=stress, count=1))
        frame = replay_chunk(dh, gates, config["review_cut"], env, archive if stress else None, SMOKE_IDS)
        save_table(stage_out / "ledger.csv", frame)
        save_json(stage_out / "verification.json", dict(status="passed", ids=SMOKE_IDS, protocol=base))
        print(f"P0 {args.environment} smoke passed for archived IDs {SMOKE_IDS}", flush=True)
        return

    assert read_json(out / "smoke" / "verification.json")["protocol"] == base
    manifest_hash = lock(out, base)
    frames = []
    start = perf_counter()
    for env in environments(MARKET_SEED, HISTORIES, dh.contract, stress=stress):
        issue = env[0]
        frame = read_issue(out, issue, manifest_hash)
        if frame is None:
            frame = replay_chunk(dh, gates, config["review_cut"], env, archive if stress else None)
            write_issue(out, issue, manifest_hash, frame)
            print(f"P0 {args.environment} issue {issue}/{ISSUES} {perf_counter()-start:.1f}s", flush=True)
        else:
            market = frame.loc[frame.policy.eq("daily_close")].sort_values("history")
            np.testing.assert_array_equal(market.market_sha256, env[-1].market_sha256)
            print(f"P0 {args.environment} issue {issue}/{ISSUES} resumed", flush=True)
        frames.append(frame)

    books = pd.concat(frames, ignore_index=True)
    verify_books(books, HISTORIES, POLICIES, dh.contract.fee_rate)
    history, scorecard, comparisons, boot = score(books, POLICIES, CONTRASTS, BOOTSTRAP_SEED)
    archived_history = read_table(archive / "history_ledgers.csv")
    compare_archived(history.loc[history.policy.isin(POLICIES[:2])], archived_history, ["loss", *ACTIVITY])
    prior = read_table(archive / "comparison.csv").iloc[0]
    both = comparisons.iloc[2]
    for metric in ("es95_difference", "paired_lower", "paired_upper"):
        assert abs(both[metric] - prior[metric]) < 1e-8, (metric, both[metric], prior[metric])
    expected = "+13.595" if stress else "-4.550"
    assert f"{both.es95_difference:+.3f}" == expected
    unique = books.loc[books.policy.eq("daily_close")]
    counts = {key: int(unique[key].sum()) for key in ("imposed_events", "imposed_reversals", "imposed_opening", "imposed_extreme")}
    assert all(value > 0 for value in counts.values()) if stress else not any(counts.values())
    assert all(digest(ARCHIVE_ROOT / path) == expected for path, expected in archive_hashes.items())
    for file, frame in (("contract_ledgers", books), ("history_ledgers", history), ("scorecard", scorecard),
                        ("comparisons", comparisons), ("paired_bootstrap", boot)):
        save_table(out / f"{file}.csv", frame)
    save_json(out / "verification.json", dict(
        status="passed", manifest_sha256=manifest_hash, complete_issues=list(range(1, ISSUES + 1)),
        complete_histories=HISTORIES, contracts_per_policy=ISSUES * HISTORIES,
        archived_basic_difference=expected, realized_events=counts, seconds=perf_counter()-start,
        matched_market_hashes=True, original_ledger_parity=True, terminal_and_fee_ledgers=True,
    ))
    print(f"P0 {args.environment} verified\n{comparisons.to_string(index=False)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "run"))
    parser.add_argument("environment", choices=("event_free", "stress"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "result/paper_p0_jump_extension")
    parser.add_argument("--dh-root", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--original", type=Path)
    run(parser.parse_args())
