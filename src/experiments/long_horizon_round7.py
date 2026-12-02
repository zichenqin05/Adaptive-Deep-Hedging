"""Run and audit four frozen policies on continuous two-year synthetic histories."""
import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import torch

from diagnostic_replay import replay
from gate2_round3 import digest, save_csv, save_json
from holdings_round6 import get_config, read_json, load_frozen
from long_horizon_market import DEVELOPMENT_SEED, HISTORIES, ISSUES, LAW, SEED, SESSIONS, StressMarket as LongMarket
from engine.replay import (BREAKDOWN_COUNTS, COUNTS, IssuePolicy, ORIGINAL_ADAPTIVE,
                           ROUND7_DESIGNS, TIMING_COUNTS, TWICE_DAILY, run_issue)
from run_pilot import DEFAULT_TEACHER, ROOT

POLICIES = ('original', 'blend', 'delta', 'scheduled')
BOOTSTRAP = dict(seed=12102, draws=5000, unit='whole independent history, matched across policies')
RESULT = ROOT / 'result/long_horizon_round7'
GRAPH = ROOT / 'graph/long_horizon_round7'
LOG = ROOT / 'sol_logs/13_long_horizon_round7.md'
HISTORICAL = dict(
    used=False, complete_contracts=0,
    coverage='No documented local one-to-two-year minute stock tape or configured market-data credentials were found.',
    local_reference='../../Deep-Hedging-Implementation/docs/historical_data.md',
    provider_reference='https://docs.alpaca.markets/us/v1.4.2/reference/stockbars',
)


class ParityMarket:
    """Adapt one development issue to the pre-existing replay's market interface."""
    def __init__(self, quotes, previous, variance):
        self.quotes, self.previous, self.variances = quotes, previous, variance
        self.size = self.block = quotes.shape[-1]
        self.seeds = [DEVELOPMENT_SEED]
        self.info = pd.DataFrame(dict(path=np.arange(self.size), event_day=-1, shock_minute=-1,
                                      delay=0, scenario='development', seed=DEVELOPMENT_SEED))
        self.prefix_pairs = ()
        self.has_event = np.zeros(self.size, bool)
        self.onset = self.fork = np.full(self.size, -1)
        self.timeline = np.array([], dtype=int)
        self.info = self.info.assign(clock='none', branch='none', direction='none',
                                     parent=self.info.path, fork_minute=-1, magnitude=0.)

    def sessions(self):
        for day, prices in enumerate(self.quotes):
            self.variance = self.variances[day]
            yield day, self.previous[day], prices


def development(dh, gates, cutoff):
    dev_size = 12
    market = LongMarket(DEVELOPMENT_SEED, dev_size, 30)
    _, quotes, past, variance, _, _ = next(market.issues(dh.contract, 1))
    start = perf_counter()
    run_issue(quotes, past, variance, dh, gates, cutoff)
    elapsed = perf_counter()-start
    # Verify trades and gate decisions as well as all four final books.
    actual, timeline, _ = run_issue(quotes, past, variance, dh, gates, cutoff, capture_eligible=True)
    report = {}
    for name, weight in zip(POLICIES, (0., .5, 1., 0.)):
        old_market = ParityMarket(quotes, past, variance)
        # Force the stock-only shim to be an event market, but with no designated example rows.
        old, settled = replay(old_market, dh, gates, cutoff,
                              'scheduled' if name == 'scheduled' else 'adaptive', delta_weight=weight)
        ours = actual[actual.policy.eq(name)].reset_index(drop=True)
        here = timeline[timeline.policy.eq(name)].reset_index(drop=True)
        np.testing.assert_array_equal(here.history, old.account)
        for k in ('day','minute','forced','called','approved','gate2_quantity','gate2_fee'):
            np.testing.assert_array_equal(here[k], old[k])
        for k in ('holding','actual_target','filled_qty','paid_fee','filled_position','cash_after'):
            np.testing.assert_allclose(here[k], old[k], atol=1e-10, rtol=0)
        for k in ('gate1_score','gate2_score'):
            np.testing.assert_allclose(here[k], old[k], atol=1e-6, rtol=0)
        for k in ('loss','fees','fills','calls','reviews','final_cash','final_position','final_spot'):
            np.testing.assert_allclose(ours[k], settled[k], atol=1e-10, rtol=0)
        report[name] = dict(accounts=dev_size, reviews=len(here), fills=int(ours.fills.sum()), parity='passed')
    return dict(seed=DEVELOPMENT_SEED, histories=dev_size, sessions=30, timed_seconds=elapsed, policies=report)


def lock(path, config, contract, market):
    used = set()
    for file in ('gate_diagnostics/protocol.json', 'gate2_round3/manifest.json', 'gate2_round4/manifest.json',
                 'gate2_round5/manifest.json', 'holdings_round6/manifest.json'):
        earlier = read_json(ROOT/'result'/file)
        blocks = earlier['splits'] if 'splits' in earlier else earlier['seed_blocks']
        used.update(seed for block in blocks.values() for seed in block[0])
    assert len({SEED, DEVELOPMENT_SEED, BOOTSTRAP['seed']}) == 3
    assert not used.intersection((SEED, DEVELOPMENT_SEED, BOOTSTRAP['seed']))
    previous = read_json(ROOT/'result/holdings_round6/manifest.json')
    hashes = {key:config[key] for key in ('original_sha256','dh_sha256')}
    assert hashes == previous['model_hashes'] and vars(contract) == previous['contract']
    manifest = dict(
        experiment='Round 7 long-horizon frozen-policy evaluation', seed=SEED, histories=HISTORIES,
        sessions=SESSIONS, issues=ISSUES, contract=vars(contract), model_hashes=hashes,
        thresholds=dict(gate1=config['review_cut'], gate2=.50, move=.0075, loss=.35, mismatch_band=.15, severe=.05),
        schedule_minutes=[0,195], calendar=dict(tradable_minutes=list(range(0,390)), valuation_close=390, model_year_per_session=contract.year_per_day),
        policy_weights=dict(zip(POLICIES, (0., .5, 1., 0.))),
        twice_daily='Round 4 scheduled replay. Minutes 0 and 195 bypass Gate 1 routing but still apply original Gate 2.',
        market=LAW, trace=market.trace_plan(), bootstrap=BOOTSTRAP, historical=HISTORICAL,
        first_quote='Each new book uses its own issue open as detector reference. During the issue, the previous close is the opening reference.',
        settlement='One short ATM European call per book. Close stock mark, no maturity trade or fee. Start each book with zero cash and inventory.',
        unit='Normalized currency per short call, per issue opening spot and strike both 100. Sum 17 equal initial-notional issues.',
        target=dict(relative_es95_min_percent=10., upper_paired_bound_below=0., max_fee_delta_per_issue=.02, max_dh_delta_per_issue=5.),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, torch=str(torch.__version__)),
    )
    save_json(path, manifest)
    return manifest, digest(path)


def simulate(out, config, dh, gates, smoke_only=False):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use fresh versioned Round 7 output paths.')
    out.mkdir(exist_ok=True, parents=True)
    cutoff = config['review_cut']
    smoke = development(dh, gates, cutoff)
    print(f"Development: {smoke['histories']} histories, 30 sessions, {smoke['timed_seconds']:.2f} seconds per issue. Four policies matched legacy replay.", flush=True)
    save_json(out/'development.json', smoke)
    if smoke_only:
        return
    market = LongMarket(SEED, HISTORIES, SESSIONS)
    manifest, manifest_hash = lock(out/'manifest.json', config, dh.contract, market)
    trace_plan = manifest['trace']
    issue_dir = out/'issues'
    issue_dir.mkdir()
    start = perf_counter()
    diagnostics = []
    for issue, quotes, past, variance, opening, closing in market.issues(dh.contract, ISSUES):
        assert digest(out/'manifest.json') == manifest_hash
        if issue > 1:
            assert np.all(last_close > 0) and np.all(opening > 0)
        plan = trace_plan if issue == trace_plan['issue'] else None
        ledgers, trace, audit = run_issue(quotes, past, variance, dh, gates, cutoff, plan)
        for key, values in market.observed_conditions(issue, quotes, past).items():
            ledgers[key] = values[ledgers.history]
        ledgers['raw_open'] = opening[ledgers.history]
        ledgers['raw_close'] = closing[ledgers.history]
        close = last_close if issue > 1 else np.full(HISTORIES, 100.)
        ledgers['raw_prior_close'] = close[ledgers.history]
        last_close = closing
        ledgers['issue'] = issue
        # Every policy shares the same quote and annual variance arrays in run_issue.
        common = np.concatenate((quotes.reshape(-1, HISTORIES), variance, past), axis=0).T.copy()
        quote_hash = [hashlib.sha256(row.astype('<f8', copy=False).tobytes()).hexdigest() for row in common]
        ledgers['market_sha256'] = np.array(quote_hash)[ledgers.history]
        save_csv(ledgers,issue_dir/f'issue_{issue:02}.csv')
        if plan is not None:
            save_csv(trace.assign(issue=issue, session=trace_plan['session']),out/'selected_trace.csv')
        diagnostics.append(dict(issue=issue, **audit))
        print(f'Issue {issue:02}/{ISSUES}: {len(ledgers)} settled books, elapsed {perf_counter()-start:.1f}s', flush=True)
    assert digest(Path(config['original'])) == config['original_sha256']
    assert digest(Path(config['checkpoint'])) == config['dh_sha256']
    save_json(out/'replay_audit.json', dict(manifest_sha256=manifest_hash, issue_audits=diagnostics,
                                          frozen_hashes_verified=True, fresh_seed_verified=True,
                                          shared_quote_arrays=True, wall_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run','development','report'))
    parser.add_argument('--original', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dh-root', type=Path, default=DEFAULT_TEACHER)
    parser.add_argument('--output', type=Path, default=RESULT)
    parser.add_argument('--graph', type=Path, default=GRAPH)
    parser.add_argument('--log', type=Path, default=LOG)
    args = parser.parse_args()
    if args.stage in ('run','development'):
        config = get_config(args)
        dh, gates = load_frozen(config)
        simulate(args.output, config, dh, gates, args.stage == 'development')
    if args.stage != 'development':
        from long_horizon_analysis import report
        report(args.output, args.graph, args.log)


if __name__ == '__main__':
    main()
