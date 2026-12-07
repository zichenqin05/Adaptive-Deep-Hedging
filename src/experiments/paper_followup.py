"""Resumable paper replays with matched history IDs and locked frozen inputs."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from engine.long_horizon_market import ISSUES, SESSIONS, LongMarket
from engine.paths import PROJECT_ROOT
from experiments.final_daily_close import observations
from reporting.long_horizon_analysis import read_table, tail

ARCHIVE_ROOT = PROJECT_ROOT / "result"
DRAWS = 5_000
ACTIVITY = ("calls", "fills", "turnover", "fees")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    table.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def record_process(out, stage):
    out.mkdir(parents=True, exist_ok=True)
    event = dict(pid=os.getpid(), stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                 python=sys.executable, argv=sys.argv)
    with (out / "processes.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")


def protocol(config, dh, files):
    files = [*files, Path(__file__)]
    for name in ("engine/long_horizon_market.py", "engine/market.py", "engine/policy.py",
                 "engine/replay.py", "experiments/round5_precision.py",
                 "experiments/final_daily_close.py", "experiments/holdings_round6.py",
                 "strategies/original_daily_close.py", "strategies/close_anchored.py",
                 "strategies/existing_adaptive.py", "reporting/long_horizon_analysis.py"):
        files.append(PROJECT_ROOT / "src" / name)
    return dict(
        contract=asdict(dh.contract), seeds={},
        hashes={str(p.relative_to(PROJECT_ROOT)): digest(p) for p in files},
        model_hashes={name: config[name] for name in ("original_sha256", "dh_sha256")},
        thresholds=dict(gate1=float(config["review_cut"]), gate2=.50, move=.0075,
                        loss=.35, mismatch_band=.15, severe=.05, fill_floor=1e-12),
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     pandas=pd.__version__, torch=torch.__version__),
    )


def lock(out, specification):
    path = out / "manifest.json"
    if path.is_file():
        if read_json(path) != specification:
            raise ValueError(f"Locked manifest mismatch: {path}")
    else:
        save_json(path, specification)
    return digest(path)


def environments(seed, size, contract, *, stress=False, count=ISSUES):
    """Generate all IDs at their original array width, including during recovery."""
    market = LongMarket(seed, size, SESSIONS, issue_at_close=True, stress=stress)
    coming_in = market.starting_close_variance
    for issue, quotes, previous, variance, anchor, close in market.issues(contract, count):
        closes, cv = observations(quotes, previous, variance, coming_in)
        tape = np.concatenate((quotes.reshape(-1, size), cv, previous), axis=0).T.copy()
        hashes = [sha256(row.astype("<f8", copy=False).tobytes()).hexdigest() for row in tape]
        market_data = pd.DataFrame(dict(
            history=np.arange(size), issue=issue, market_sha256=hashes,
            raw_prior_close=anchor, raw_open=anchor * quotes[0, 0] / 100., raw_close=close,
            C0_variance=coming_in, C30_variance=variance[-1],
            **market.observed_conditions(issue, quotes, previous),
        ))
        coming_in = variance[-1].copy()
        yield issue, quotes, previous, variance, closes, cv, market_data


def verify_books(books, size, policies, fee_rate, *, ids=None):
    assert set(books.policy) == set(policies)
    assert not books.duplicated(["policy", "issue", "history"]).any()
    expected_ids = list(range(size)) if ids is None else sorted(ids)
    for _, subset in books.groupby(["policy", "issue"]):
        assert sorted(subset.history) == expected_ids
    for key in ("market_sha256", "raw_close", "final_spot", "expiry_payoff", "entry_calls",
                "entry_position", "entry_fills", "entry_fee"):
        assert books.groupby(["issue", "history"])[key].nunique().eq(1).all(), key
    for actual, expected in (
        (books.turnover * fee_rate, books.fees),
        (books.bought_shares - books.sold_shares, books.final_position),
        (-books.signed_stock_spend - books.fees, books.final_cash),
        (books.expiry_payoff - books.final_cash - books.final_position * books.final_spot, books.loss),
        (100. * books.raw_close / books.raw_prior_close, books.final_spot),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    assert (books.fills <= books.approvals).all() and (books.approvals <= books.calls).all()
    np.testing.assert_array_equal(books.calls, books.proposals)


def issue_path(out, issue):
    return out / "issues" / f"issue_{issue:02}.csv"


def read_issue(out, issue, manifest_hash):
    path = issue_path(out, issue)
    marker = path.with_suffix(".json")
    if not marker.is_file():
        return None
    metadata = read_json(marker)
    assert metadata["manifest_sha256"] == manifest_hash
    assert metadata["issue"] == issue and metadata["sha256"] == digest(path)
    frame = read_table(path)
    assert len(frame) == metadata["rows"] and frame.issue.eq(issue).all()
    return frame


def write_issue(out, issue, manifest_hash, frame):
    path = issue_path(out, issue)
    save_table(path, frame)
    save_json(path.with_suffix(".json"), dict(
        issue=issue, rows=len(frame), manifest_sha256=manifest_hash, sha256=digest(path),
        histories=sorted(map(int, frame.history.unique())),
    ))


def score(books, policies, comparisons, bootstrap_seed):
    histories = books.groupby(["policy", "history"], as_index=False)[["loss", *ACTIVITY]].sum()
    wide = histories.pivot(index="history", columns="policy", values="loss")[list(policies)]
    values = wide.to_numpy().T
    rng = np.random.default_rng(bootstrap_seed)
    ids = rng.integers(0, len(wide), size=(DRAWS, len(wide)))
    draws = tail(values[:, ids])
    estimates = tail(values)
    scorecard, result, bootstrap = [], [], {}
    for i, policy in enumerate(policies):
        trades = books[books.policy.eq(policy)]
        scorecard.append(dict(policy=policy, histories=len(wide), contracts=len(trades),
                              es95=estimates[i], mean_loss=values[i].mean(),
                              **{key: trades[key].mean() for key in ACTIVITY}))
    for first, second in comparisons:
        i, j = policies.index(first), policies.index(second)
        difference = draws[i] - draws[j]
        lower, upper = np.quantile(difference, [.025, .975])
        result.append(dict(policy=first, comparator=second, es95_difference=estimates[i] - estimates[j],
                           paired_lower=lower, paired_upper=upper))
        bootstrap[f"{first}_minus_{second}"] = difference
    return histories, pd.DataFrame(scorecard), pd.DataFrame(result), pd.DataFrame(bootstrap)
