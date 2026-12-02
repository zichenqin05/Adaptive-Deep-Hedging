"""Run the four named holdings policies on a locked event-free market."""
import argparse
import hashlib
from itertools import chain
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from engine.long_horizon_market import EVENT_FREE_LAW, HISTORIES, ISSUES, SESSIONS, LongMarket
from engine.market import Contract, MINUTES
from engine.paths import PROJECT_ROOT as ROOT
from engine.replay import BREAKDOWN_COUNTS, TIMING_COUNTS, run_issue
from experiments.final_daily_close import observations
from experiments.holdings_round6 import get_config, load_frozen
from experiments.run_pilot import DEFAULT_TEACHER
from reporting.long_horizon_analysis import MEASURES, read_json, read_table, save_json, save_table, tail
from strategies import close_anchored, existing_adaptive, fixed_twice_daily, original_daily_close

MINUTE_POLICIES = (fixed_twice_daily.POLICY, existing_adaptive.POLICY, close_anchored.POLICY)
BASELINE = original_daily_close.POLICY
POLICIES = ('fixed_auto', BASELINE, 'final', 'close_anchored')
NEW_SEED, BOOTSTRAP_SEED = 15101, 15102
OUT = ROOT/'result/four_policy_event_free'
LOG = ROOT/'run-output/four_policy_report.md'
WORK = ('entry_calls','entry_fee','entry_fills',*TIMING_COUNTS,*BREAKDOWN_COUNTS,
        'minute_calls','close_calls_after_entry','stock_gain','overnight_stock_gain','intraday_stock_gain')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def zero_calendar(market):
    summary = dict(imposed_jumps=int(market.event.sum()),imposed_reversals=int(market.reversal.sum()),
                   imposed_onsets=int(np.count_nonzero(market.onset!=-1)),
                   scheduled_reversals=int(np.count_nonzero(market.fork!=-1)))
    assert not any(summary.values())
    return summary


def add_minute_gains(books):
    return books.assign(stock_gain=books.overnight_stock_gain+books.intraday_stock_gain,
                        close_calls_after_entry=books.close_calls)


def add_daily_counts(books,tape,days):
    overnight = tape.groupby('history').overnight_stock_gain.sum().reindex(books.history).to_numpy()
    breakdown = dict.fromkeys((*TIMING_COUNTS,*BREAKDOWN_COUNTS),0)
    breakdown.update(candidate_orders=books.fills,close_calls=days-1,close_approvals=days-1,
                     close_fills=books.fills-books.entry_fills)
    return books.assign(**breakdown,overnight_stock_gain=overnight,intraday_stock_gain=books.stock_gain-overnight)


def parity(out, dh, gates, cutoff, pre):
    data = np.load(pre/'market.npz')
    quotes,previous,variance,entry_variance = (data[k] for k in ('quotes','previous','variance','entry_variance'))
    closes,cv = observations(quotes,previous,variance,entry_variance)
    start = dh.propose(0,closes[0],cv[0],np.zeros(quotes.shape[-1]))
    daily,tape = original_daily_close.replay_daily(dh,closes,cv,quotes[:,0],start)
    minute,trace,_ = run_issue(quotes,previous,variance,dh,gates,cutoff,capture_eligible=True,
                              designs=MINUTE_POLICIES,measure_timing=True,initial_target=start,breakdown=True)
    old_auto,old_auto_trace,_ = run_issue(quotes,previous,variance,dh,gates,cutoff,capture_eligible=True,
                                         designs=(fixed_twice_daily.POLICY,),measure_timing=True)
    source_checks = {}
    for name,book,rows in (
        ('A',minute[minute.policy.eq('fixed_auto')],trace[trace.policy.eq('fixed_auto')]),
        ('B',daily,tape),('C',minute[minute.policy.eq('final')],trace[trace.policy.eq('final')]),
        ('A_prior',old_auto,old_auto_trace),
    ):
        for label,actual in [('ledger',book),('trace',rows)]:
            expected = read_table(pre/f'{name}_{label}.csv')
            inputs = ['gate2_quantity','gate2_fee']
            columns = [c for c in expected if c not in ('gate1_score','gate2_score',*inputs)]
            pd.testing.assert_frame_equal(actual[columns].reset_index(drop=True),expected[columns],
                                          check_exact=False,atol=1e-10,rtol=0,check_dtype=False)
            for key in ('gate1_score','gate2_score'):
                if key in expected:
                    np.testing.assert_allclose(actual[key],expected[key],atol=1e-6,rtol=0)
            for key in inputs:
                if key in expected:
                    np.testing.assert_array_equal(actual[key].astype('float32'),expected[key].astype('float32'))
        source_checks[name] = dict(accounts=len(book),trace_rows=len(rows),status='passed')
    shutil.copytree(pre,out/'pre_refactor')
    return source_checks


class FixtureHoldings:
    contract = Contract(100.,100.,.04,3,1/365,.001)

    def __init__(self):
        self.inputs = []

    def propose(self, day, spot, var, held):
        self.inputs.append((day,spot.copy(),var.copy(),held.copy()))
        return .50 + (spot-100.)/1000. + .02*var


class FixtureGates:
    def encode(self, x):
        return x

    def review(self, x):
        return torch.full((len(x),1),-20.)

    def order_logits(self, x, _):
        return torch.where(torch.isclose(x[:,2],torch.tensor(1/3)), -20., 20.)


def timing_fixture(out):
    dh,gates = FixtureHoldings(),FixtureGates()
    quotes = np.full((3,391,1),100.)
    quotes[0,235:244,0] = 107.
    quotes[0,244:257,0] = 96.
    quotes[0,390,0] = 103.
    quotes[1,:20,0] = 110.
    quotes[1,390,0] = 102.
    var = np.array([[.04],[.16],[.04]])

    def test(prices, model):
        previous = np.vstack(([100.],prices[:-1,-1]))
        # Save every minute of the first test session and the next including both closes.
        pos = dict(day=0,history=0,onset=235,reversal=244,first_minute=0,last_minute=390,
                   include_close=True,following_open_minutes=391)
        return run_issue(prices,previous,var,model,gates,.5,trace=pos,designs=(close_anchored.POLICY,),
                         measure_timing=True,initial_target=np.array([.501]),breakdown=True)

    books,rows,_ = test(quotes,dh)
    indexed = rows.set_index(['day','minute'])
    assert not indexed.loc[(0,0),'called'] and not indexed.loc[(0,195),'called']
    assert indexed.loc[(1,0),'forced'] and indexed.loc[(1,0),'called']
    assert indexed.loc[(0,235),'called'] and indexed.loc[(0,244),'called']
    accept,decline = (indexed.loc[(day,390)] for day in (0,1))
    assert accept.approved and accept.filled_qty!=0 and decline.called and not decline.approved
    assert decline.holding==decline.filled_position and decline.paid_fee==0.
    assert books.close_calls.item()==2 and books.close_approvals.item()==books.close_declines.item()==1
    assert books.scheduled_calls.item()==0
    assert any(day==1 and spot.item()==103. and v.item()==.04 and held.item()==accept.holding
               for day,spot,v,held in dh.inputs)
    assert not any(spot.item()==quotes[-1,-1,0] and day==3 for day,spot,_,_ in dh.inputs)
    future = quotes.copy()
    future[1:,:,0] *= 1.12
    _,altered,_ = test(future,FixtureHoldings())
    pd.testing.assert_frame_equal(rows[rows.day.eq(0)],altered[altered.day.eq(0)],check_exact=True)
    save_table(out/'D_timing_fixture.csv',rows)
    return dict(status='passed',quiet_open_and_midday=True,opening_gap_routes=True,
                repeated_intraday_alerts=True,close_accept_and_refuse=True,
                uses_close_price_variance_inventory_and_next_daily_network=True,
                no_expiry_trade=True,future_quotes_do_not_change_prior_decisions=True)


def example(quotes,previous):
    gaps = abs(quotes[1:-1,0]/previous[1:-1]-1.)
    day,history = map(int,np.unravel_index(gaps.argmax(),gaps.shape))
    open_day = day+1
    return dict(rule='First issue, largest absolute observed opening gap over sessions 1–28. Ties in time then history order.',
                issue=1,history=history,day=open_day-1,open_day=open_day,first_minute=350,last_minute=390,
                onset=390,reversal=390,include_close=True,following_open_minutes=211,gap_space=22,
                opening_return=float(quotes[open_day,0,history]/previous[open_day,history]-1.))


def lock(out, config, contract, market, trace):
    benchmark = read_json(ROOT/'result/no_event_daily_close/manifest.json')
    previous = read_json(ROOT/'result/final_daily_close/manifest.json')
    assert benchmark['market']==EVENT_FREE_LAW and benchmark['market_seed']==14101
    assert set((NEW_SEED,BOOTSTRAP_SEED,15001)).isdisjoint({14101,14102,14001,13101,13102,12101,12102})
    weights = dict(holdings_sha256=config['dh_sha256'],gates_sha256=config['original_sha256'])
    assert weights==dict(holdings_sha256=benchmark['dh_sha256'],gates_sha256=benchmark['gates_sha256'])
    assert vars(contract)==previous['contract'] and config['review_cut']==previous['thresholds']['gate1']
    schedule = dict(fixed_auto=[0,195],daily_close=[390],final=[0,195],close_anchored=[390])
    save_json(out/'manifest.json',dict(
        title='Four policies on event-free Monte Carlo',seed=NEW_SEED,regression_seed=14101,
        histories=HISTORIES,issues=ISSUES,sessions=SESSIONS,market=EVENT_FREE_LAW,imposed_events=zero_calendar(market),
        contract=vars(contract),weights=weights,thresholds=previous['thresholds'],schedule=schedule,trace=trace,
        bootstrap=dict(seed=BOOTSTRAP_SEED,draws=5000,unit='paired complete 17-issue history'),
        shared_entry='Flat at C0, execute one common holdings target using C0 price and observed variance. Entry fee in each book.',
        close_clock='Across an issue with sessions 0–29, Cj for j=1..30 is minute 390 of session j-1. C0 is the previous close.',
        features='Intraday session k uses network k. At Cj, use network j with the observed close and current variance; time remaining is (30-j)/365.',
        execution='Same-quote execution, including decision closes. Fees are 0.1% of executed turnover; zero-size orders do not fill.',
        settlement='C30 marks stock and pays the option once, no C30 trade for the expiring issue. New issue opens independently.',
        loss='Equal-notional sum of 17 normalized expiry losses after fees and before premium.',
        contrasts=['D-B','D-C','A-B'],versions=dict(python=platform.python_version(),torch=str(torch.__version__),
                                                   pandas=pd.__version__,numpy=np.__version__)))
    return digest(out/'manifest.json')


def trace_table(minute,daily,plan):
    day = plan['day']
    history = plan['history']
    shared = minute[minute.policy.eq('final')].sort_values(['day','minute']).reset_index(drop=True)
    lookup = daily[daily.history.eq(history)].set_index('close_index')
    last = shared.day+shared.minute.eq(MINUTES)
    close = shared.minute.eq(MINUTES)
    book = lookup.loc[last].reset_index(drop=True)
    base = shared[['history','day','minute','spot','variance','remaining']].assign(
        policy=BASELINE,eligible=close,called=close,approved=close,why=0,forced=False,dh_evaluated=close,
        actual_target=book.target.where(close),holding=book.holding_before.where(close,book.holding_after),
        filled_qty=book.shares_traded.where(close,0.),paid_fee=book.paid_fee.where(close,0.),
        filled_position=book.holding_after,cash_before=book.cash_before.where(close,book.cash_after),
        cash_after=book.cash_after)
    trace = pd.concat([minute,base],ignore_index=True)
    trace['session'] = (plan['issue']-1)*30+trace.day
    trace['display_x'] = (trace.day-day)*(MINUTES+plan['gap_space'])+trace.minute
    return trace.sort_values(['display_x','policy'])


def evaluate(out,config,dh,gates,*,regression=False):
    c,cut = dh.contract,config['review_cut']
    market = LongMarket(14101 if regression else NEW_SEED,HISTORIES,SESSIONS,issue_at_close=True)
    calendar = zero_calendar(market)
    stream = market.issues(c,ISSUES)
    if regression:
        plans = (existing_adaptive.POLICY,)
    else:
        first = next(stream)
        plan = example(first[1],first[2])
        manifest_hash = lock(out,config,c,market,plan)
        print(f'Locked {manifest_hash}',flush=True)
        stream = chain([first],stream)
        plans = MINUTE_POLICIES
    entry_variance = market.starting_close_variance
    start = perf_counter()
    history = []
    audits = []
    for issue,quotes,previous,variance,anchor,close in stream:
        closes,cv = observations(quotes,previous,variance,entry_variance)
        entry = dh.propose(0,closes[0],cv[0],np.zeros(HISTORIES))
        daily,tape = original_daily_close.replay_daily(dh,closes,cv,quotes[:,0],entry)
        minute,ticks,_ = run_issue(quotes,previous,variance,dh,gates,cut,
                                  trace=plan if not regression and issue==plan['issue'] else None,
                                  designs=plans,measure_timing=True,initial_target=entry,breakdown=True)
        books = pd.concat([add_minute_gains(minute),add_daily_counts(daily,tape,c.days)],ignore_index=True)
        books = books.assign(issue=issue)
        if regression:
            history.append(books[[*MEASURES,*WORK,'policy','history','issue']])
        else:
            assert digest(out/'manifest.json')==manifest_hash
            idx = books.history
            market_data = np.concatenate((quotes.reshape(-1,HISTORIES),cv,previous),axis=0).T.copy()
            hashes = [hashlib.sha256(row.astype('<f8',copy=False).tobytes()).hexdigest() for row in market_data]
            books = books.assign(raw_prior_close=anchor[idx],raw_open=(anchor*quotes[0,0]/100.)[idx],
                                 raw_close=close[idx],C0_variance=entry_variance[idx],C30_variance=variance[-1,idx],
                                 market_sha256=np.array(hashes)[idx])
            save_table(out/'issues'/f'issue_{issue:02}.csv',books)
            audits.append(dict(issue=issue,proposals=int(books.proposals.sum()),fills=int(books.fills.sum())))
            if issue==plan['issue']:
                save_table(out/'selected_trace.csv',trace_table(ticks,tape,plan))
                save_table(out/'selected_daily_closes.csv',tape[tape.history.eq(plan['history'])])
        entry_variance = variance[-1].copy()
        print(f'{"Regression" if regression else "Fresh"} issue {issue}/{ISSUES}, {perf_counter()-start:.1f}s',flush=True)
    if regression:
        combined = pd.concat(history).groupby(['policy','history'],as_index=False)[[*MEASURES,*WORK]].sum()
        old = read_table(ROOT/'result/no_event_daily_close/history_ledgers.csv')
        columns = list(old)
        pd.testing.assert_frame_equal(combined[columns],old,check_exact=False,atol=1e-9,rtol=0,check_dtype=False)
        estimates = {key:float(tail(rows.loss)) for key,rows in combined.groupby('policy')}
        assert abs(estimates[BASELINE]-68.059668)<.0001 and abs(estimates['final']-63.510162)<.0001
        save_table(out/'regression_history_ledgers.csv',combined)
        save_json(out/'regression.json',dict(seed=14101,es95=estimates,old_history_ledger_parity='passed',
                                            realized_calendar=calendar,wall_seconds=perf_counter()-start))
    else:
        for name,expected in [('original',config['original_sha256']),('checkpoint',config['dh_sha256'])]:
            assert digest(Path(config[name]))==expected
        save_json(out/'replay_audit.json',dict(manifest_sha256=manifest_hash,issue_audits=audits,
                                             frozen_hashes_verified=True,fresh_seed_verified=True,shared_quote_arrays=True,
                                             wall_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('check','regression','run','report'),nargs='?',default='run')
    parser.add_argument('--output',type=Path,default=ROOT/'run-output/four_policy_event_free')
    parser.add_argument('--graph',type=Path,default=ROOT/'run-output/figures')
    parser.add_argument('--log',type=Path,default=LOG)
    archived_fixture = OUT/'pre_refactor'
    parser.add_argument('--pre-refactor',type=Path,default=archived_fixture)
    parser.add_argument('--original',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    args = parser.parse_args()
    out = args.output
    if args.stage!='report':
        out.mkdir(parents=True,exist_ok=True)
        cfg = get_config(args)
        dh,gates = load_frozen(cfg)
        if args.stage=='check':
            if (out/'source_checks.json').exists():
                raise FileExistsError('Source checks already exist. Choose a fresh output directory.')
            checks = timing_fixture(out)
            save_json(out/'source_checks.json',dict(pre_refactor=parity(out,dh,gates,cfg['review_cut'],args.pre_refactor),
                                                   D=checks))
            return
        if args.stage=='run':
            if (out/'manifest.json').exists():
                raise FileExistsError('Use a fresh output directory for another formal replay.')
            if not (out/'source_checks.json').is_file():
                raise ValueError('Run the comparison checks before the formal replay.')
            (out/'issues').mkdir()
        if args.stage=='regression' and (out/'regression.json').exists():
            raise FileExistsError('Regression already exists in this directory.')
        evaluate(out,cfg,dh,gates,regression=args.stage=='regression')
    if args.stage=='report':
        from reporting.four_policy_report import report
        report(out,args.graph,args.log)


if __name__=='__main__':
    main()
