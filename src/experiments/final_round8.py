"""Run the final matched experiment on the locked Round 7 market law."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from diagnostic_replay import replay
from gate2_round3 import digest, save_csv, save_json
from holdings_round6 import get_config, load_frozen, read_json
from long_horizon_market import HISTORIES, ISSUES, LAW, SESSIONS, StressMarket as LongMarket
from long_horizon_round7 import IssuePolicy, ORIGINAL_ADAPTIVE, ParityMarket, TWICE_DAILY, run_issue
from run_pilot import DEFAULT_TEACHER, ROOT
from strategies.existing_adaptive import POLICY as FINAL_ADAPTIVE
from strategies.fixed_twice_daily import POLICY as FIXED_AUTOMATIC

STATIC_HEDGE = IssuePolicy('static', clock='entry', automatic_fill=True)
DESIGNS = (FINAL_ADAPTIVE, ORIGINAL_ADAPTIVE, TWICE_DAILY, FIXED_AUTOMATIC, STATIC_HEDGE)
SEED = 13101
SMOKE_SEED = 13001
SMOKE_SIZE = 12
BOOTSTRAP = dict(seed=13102, draws=5000, unit='independent whole histories, identically resampled across five policies')
RESULT = ROOT/'result/final_round8'
GRAPH = ROOT/'graph/final_round8'
LOG = ROOT/'sol_logs/15_final_round8.md'


def trace_plan(market):
    # Prefer a planned extreme intraday shock whose full reversal straddles 195.
    near = market.extreme & (market.onset >= 165) & (market.onset < 195) & (market.fork > 195)
    near[:30] = False
    session, history = map(int, np.argwhere(near)[0])
    onset, reversal = int(market.onset[session,history]), int(market.fork[session,history])
    return dict(rule='Earliest session after issue 1 with extreme onset at minute 165–194 and a full reversal after minute 195; ties use lowest history index',
                session=session, history=history, issue=session//30+1, day=session%30, scheduled_minute=195,
                onset=onset, reversal=reversal, first_minute=max(0,onset-10), last_minute=min(389,reversal+12),
                planned_jump=float(market.return_at_jump[session,history]))


def smoke(out, dh, gates, cutoff):
    market = LongMarket(SMOKE_SEED, SMOKE_SIZE, dh.contract.days)
    _, quotes, past, var, _, _ = next(market.issues(dh.contract,1))
    then = perf_counter()
    rows, trace, _ = run_issue(quotes,past,var,dh,gates,cutoff,capture_eligible=True,designs=DESIGNS,measure_timing=True)
    seconds = perf_counter()-then
    legacy, reference, _ = run_issue(quotes,past,var,dh,gates,cutoff,capture_eligible=True)
    results = {}
    for name in ('original','scheduled'):
        got = rows.loc[rows.policy.eq(name),legacy.columns].reset_index(drop=True)
        want = legacy[legacy.policy.eq(name)].reset_index(drop=True)
        pd.testing.assert_frame_equal(got,want,check_exact=False,atol=1e-10,rtol=0)
        got = trace[trace.policy.eq(name)].reset_index(drop=True)
        want = reference[reference.policy.eq(name)].reset_index(drop=True)
        scores = ['gate1_score','gate2_score']
        pd.testing.assert_frame_equal(got.drop(columns=scores),want.drop(columns=scores),
                                      check_exact=False,atol=1e-10,rtol=0)
        np.testing.assert_allclose(got[scores],want[scores],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(got[['gate2_quantity','gate2_fee']],want[['gate2_quantity','gate2_fee']])
        old_market = ParityMarket(quotes,past,var)
        old_market.seeds = [SMOKE_SEED]
        old_rows, old_books = replay(old_market,dh,gates,cutoff,
                                     'scheduled' if name=='scheduled' else 'adaptive',delta_weight=0.)
        np.testing.assert_array_equal(got.history,old_rows.account)
        flags = ['day','minute','called','approved']
        np.testing.assert_array_equal(got[flags],old_rows[flags])
        for field in ('gate2_quantity','gate2_fee'):
            np.testing.assert_array_equal(got[field],old_rows[field])
        fills = ['actual_target','filled_qty','paid_fee','cash_after','filled_position']
        np.testing.assert_allclose(got[fills],old_rows[fills],atol=1e-10,rtol=0)
        totals = ['fees','loss','calls','reviews','fills','final_position','final_cash']
        np.testing.assert_allclose(legacy.loc[legacy.policy.eq(name),totals],old_books[totals],atol=1e-10,rtol=0)
        results[name] = dict(ledger='passed', exact_decisions='passed', legacy_parity='passed', trace_rows=len(got))
    daily = rows[rows.policy.eq('final')]
    assert daily.scheduled_calls.eq(60).all()
    assert daily.scheduled_alert_collisions.sum() > 0
    np.testing.assert_array_equal(daily.scheduled_alert_calls, daily.scheduled_alert_collisions)
    assert (daily.scheduled_approvals < daily.scheduled_calls).any()
    assert (daily.off_schedule_fills > 0).any()
    auto = trace[trace.policy.isin(['static','fixed_auto'])]
    assert auto.gate1_score.isna().all() and auto.gate2_score.isna().all()
    assert auto.approved.all()
    static = rows[rows.policy.eq('static')]
    assert static.calls.eq(1).all() and static.fills.le(1).all()
    np.testing.assert_array_equal(static.entry_position,static.final_position)
    save_csv(rows,out/'smoke_ledgers.csv')
    save_json(out/'smoke.json',dict(seed=SMOKE_SEED,histories=SMOKE_SIZE,sessions=dh.contract.days,
                                   wrapper_parity=results, wall_seconds=seconds,
                                   scheduled_collision_rows=int(daily.scheduled_alert_collisions.sum()),
                                   final_scheduled_refusals=int((daily.scheduled_calls-daily.scheduled_approvals).sum()),
                                   automatic_ignores_gate_scores=True, static_unchanged=True))


def lock(out, config, contract, market):
    previous = read_json(ROOT/'result/long_horizon_round7/manifest.json')
    round7_smoke = read_json(ROOT/'result/long_horizon_round7/development.json')
    used = {previous['seed'], previous['bootstrap']['seed'], round7_smoke['seed']}
    for relative in ('gate_diagnostics/protocol.json','gate2_round3/manifest.json','gate2_round4/manifest.json',
                     'gate2_round5/manifest.json','holdings_round6/manifest.json'):
        prior = read_json(ROOT/'result'/relative)
        for block in (prior.get('splits') or prior['seed_blocks']).values():
            used.update(block[0])
    fresh = {SEED,SMOKE_SEED,BOOTSTRAP['seed']}
    assert len(fresh)==3 and not used.intersection(fresh)
    hashes = {key:config[key] for key in ('original_sha256','dh_sha256')}
    assert previous['model_hashes'] == hashes
    c = vars(contract)
    assert previous['contract'] == c and config['review_cut'] == previous['thresholds']['gate1']
    assert previous['market'] == LAW and previous['schedule_minutes'] == [0,195]
    assert (previous['histories'],previous['sessions'],previous['issues']) == (HISTORIES,SESSIONS,ISSUES)
    locked = dict(experiment='Round 8 final schedules and controls', histories=HISTORIES, sessions=SESSIONS,
                  issues=ISSUES, seed=SEED, smoke_seed=SMOKE_SEED, bootstrap=BOOTSTRAP, model_hashes=hashes,
                  market=LAW, contract=c, thresholds=previous['thresholds'], schedule_minutes=[0,195],
                  first_quote=previous['first_quote'], settlement=previous['settlement'],
                  unit=previous['unit'], trace=trace_plan(market),
                  designs=[asdict(d) for d in DESIGNS],
                  comparisons=['fixed_auto','static','scheduled','original'],
                  score='ES95 of whole history sums, fractional tail mass, before premium and after filled-value fees',
                  improvement='100 * (comparator ES95 - final ES95) / comparator ES95',
                  substantial_gain_vs_original=dict(min_improvement_percent=10, upper_bound_below=0,
                                                    fee_increase_max_per_issue=.02, call_increase_max_per_issue=5),
                  round7_manifest_sha256=digest(ROOT/'result/long_horizon_round7/manifest.json'))
    save_json(out/'manifest.json',locked)
    return locked,digest(out/'manifest.json')


def simulate(out, config, dh, gates):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a fresh versioned output directory for a repeated run.')
    out.mkdir(parents=True,exist_ok=True)
    cutoff = config['review_cut']
    smoke(out,dh,gates,cutoff)
    market = LongMarket(SEED,HISTORIES,SESSIONS)
    protocol, locked_hash = lock(out,config,dh.contract,market)
    print(f'Smoke passed, locked {locked_hash}. Starting {HISTORIES} fresh histories.',flush=True)
    selected = protocol['trace']
    issues = out/'issues'
    issues.mkdir()
    records = []
    prior = np.full(HISTORIES,100.)
    then = perf_counter()
    for issue, quotes, past, variance, opened, closed in market.issues(dh.contract,ISSUES):
        assert digest(out/'manifest.json')==locked_hash
        plan = selected if issue==selected['issue'] else None
        rows, trace, audit = run_issue(quotes,past,variance,dh,gates,cutoff,plan,designs=DESIGNS,measure_timing=True)
        keys = rows.history
        common = np.concatenate((quotes.reshape(-1,HISTORIES),variance,past),axis=0).T.copy()
        quote_hashes = [hashlib.sha256(row.astype('<f8',copy=False).tobytes()).hexdigest() for row in common]
        rows = rows.assign(issue=issue,raw_prior_close=prior[keys],raw_open=opened[keys],raw_close=closed[keys],
                           market_sha256=np.array(quote_hashes)[keys])
        prior = closed
        save_csv(rows,issues/f'issue_{issue:02}.csv')
        if plan:
            save_csv(trace.assign(issue=issue,session=selected['session']),out/'selected_trace.csv')
        records.append(dict(issue=issue,**audit))
        print(f'Issue {issue:02}/{ISSUES}: {len(rows)} settled accounts in matched markets; {perf_counter()-then:.1f}s elapsed.',flush=True)
    for key in ('original','checkpoint'):
        hash_key = 'original_sha256' if key=='original' else 'dh_sha256'
        assert digest(Path(config[key]))==config[hash_key]
    save_json(out/'replay_audit.json',dict(manifest_sha256=locked_hash,issue_audits=records,
                                        frozen_hashes_verified=True, fresh_seed_verified=True, shared_quote_arrays=True,
                                        wall_seconds=perf_counter()-then))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('run','smoke','report'))
    parser.add_argument('--original',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--output',type=Path,default=RESULT)
    parser.add_argument('--graph',type=Path,default=GRAPH)
    parser.add_argument('--log',type=Path,default=LOG)
    args = parser.parse_args()
    if args.stage in ('run','smoke'):
        config = get_config(args)
        dh,gates = load_frozen(config)
        if args.stage=='smoke':
            args.output.mkdir(parents=True,exist_ok=True)
            if any(args.output.iterdir()):
                raise FileExistsError('Choose a fresh directory for the smoke-stage outputs.')
            smoke(args.output,dh,gates,config['review_cut'])
            return
        simulate(args.output,config,dh,gates)
    from final_round8_report import report
    report(args.output,args.graph,args.log)


if __name__=='__main__':
    main()
