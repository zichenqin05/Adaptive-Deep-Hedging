"""Compare final minute-adaptive DH with the stock-only upstream close-to-close policy."""
import argparse
import hashlib
from itertools import chain
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from final_round8 import FINAL_ADAPTIVE
from gate2_round3 import digest, save_csv, save_json
from holdings_round6 import get_config, load_frozen, read_json
from long_horizon_market import HISTORIES, ISSUES, LAW, SESSIONS, StressMarket as LongMarket
from long_horizon_round7 import run_issue
from market import MINUTES
from run_pilot import DEFAULT_TEACHER, ROOT
from strategies.original_daily_close import replay_daily

RESULT = ROOT/'result/final_daily_close'
GRAPH = ROOT/'graph/final_daily_close'
LOG = ROOT/'sol_logs/16_final_daily_close.md'
SEED, SMOKE_SEED, BOOTSTRAP_SEED = 14101, 14001, 14102
SMOKE_HISTORIES = 12
BOOTSTRAP = dict(seed=BOOTSTRAP_SEED,draws=5000,unit='whole matched 17-issue history')
UPSTREAM = 'scripts/general_nn.py'


def observations(quotes, previous, variance, entry_variance):
    closes = np.concatenate([previous[:1],quotes[:,-1]],axis=0)
    close_variance = np.concatenate([entry_variance[None,:],variance],axis=0)
    np.testing.assert_array_equal(previous,closes[:-1])
    return closes,close_variance


def adaptive_books(quotes, previous, variance, dh, gates, cutoff, target, trace=None):
    books, ticks, audit = run_issue(quotes,previous,variance,dh,gates,cutoff,trace=trace,
                                   designs=(FINAL_ADAPTIVE,),measure_timing=True,initial_target=target)
    books = books.assign(close_calls_after_entry=0,stock_gain=books.final_position*books.final_spot-books.signed_stock_spend)
    return books,ticks,audit


@torch.inference_mode()
def parity(out, dh, gates, cutoff):
    from scripts.general_nn import DataSet, generalNN

    c = dh.contract
    market = LongMarket(SMOKE_SEED,SMOKE_HISTORIES,c.days,issue_at_close=True)
    _,quotes,previous,variance,_,_ = next(market.issues(c,1))
    closes,vol = observations(quotes,previous,variance,market.starting_close_variance)
    target = dh.propose(0,closes[0],vol[0],np.zeros(market.size))
    daily,tape = replay_daily(dh,closes,vol,quotes[:,0],target)
    adaptive,_,audit = adaptive_books(quotes,previous,variance,dh,gates,cutoff,target)
    x = torch.tensor(closes.T[:,:,None])
    v = torch.tensor(vol.T[:,:,None])
    dataset = DataSet(prices=x,stock_prices=x,variances=v,payoffs=np.maximum(closes[-1]-c.strike,0.))
    upstream = dh.model(dataset.stock_prices,dataset.variances)
    losses,fees = generalNN.calculate_losses(SimpleNamespace(settings=dh.model.settings),dataset,upstream)
    target_tape = tape[tape.decision].sort_values(['history','close_index'])
    old_hold = upstream[:,:,0].numpy()
    old_delta = np.diff(old_hold,axis=1,prepend=np.zeros((market.size,1)))
    old_fee = abs(old_delta)*closes.T[:,:-1]*c.fee_rate
    old_gain = old_hold*np.diff(closes.T,axis=1)
    old_overnight = old_hold*(quotes[:,0].T-closes.T[:,:-1])
    raw_reference = dict(upstream_target=old_hold.ravel(),upstream_fee=old_fee.ravel(),
                         upstream_interval_gain=old_gain.ravel(),upstream_overnight_gain=old_overnight.ravel())
    for column, expected in zip(('target','paid_fee','interval_stock_gain','overnight_stock_gain'),raw_reference.values()):
        np.testing.assert_allclose(target_tape[column],expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(target_tape.holding_after,old_hold.ravel(),atol=1e-11,rtol=0)
    for lhs,rhs in [(daily.loss,losses.numpy()),(daily.fees,fees.numpy()),(daily.stock_gain,old_gain.sum(axis=1))]:
        np.testing.assert_allclose(lhs,rhs,atol=1e-10,rtol=0)
    stop = 13
    future_price, future_variance = closes.copy(),vol.copy()
    future_price[stop+1:] *= 1.07
    future_variance[stop+1:] *= 1.2
    alternative = dh.model(torch.tensor(future_price.T[:,:,None]),torch.tensor(future_variance.T[:,:,None]))
    np.testing.assert_array_equal(upstream[:,:stop+1].numpy(),alternative[:,:stop+1].numpy())
    _,alternate = replay_daily(dh,future_price,future_variance,quotes[:,0],target)
    cols = ['target','holding_after','paid_fee','cash_after']
    pd.testing.assert_frame_equal(tape.loc[tape.close_index.le(stop),cols],
                                  alternate.loc[alternate.close_index.le(stop),cols],check_exact=True)
    for key in ('entry_position','entry_fee','entry_fills','first_open','first_overnight_stock_gain'):
        np.testing.assert_array_equal(daily[key],adaptive[key])
    assert adaptive.scheduled_calls.eq(60).all()
    assert adaptive.scheduled_alert_collisions.sum()>0
    np.testing.assert_array_equal(adaptive.scheduled_alert_calls,adaptive.scheduled_alert_collisions)
    assert daily.calls.eq(30).all() and tape.loc[~tape.decision,'shares_traded'].eq(0).all()
    tape = tape.join(target_tape.assign(**raw_reference)[list(raw_reference)])
    tape['upstream_total_loss'] = losses.numpy()[tape.history]
    tape['upstream_total_fees'] = fees.numpy()[tape.history]
    save_csv(tape,out/'parity_close_mapping.csv')
    save_csv(pd.concat([adaptive,daily],ignore_index=True),out/'parity_ledgers.csv')
    save_json(out/'parity.json',dict(
        seed=SMOKE_SEED, histories=market.size, close_observations=31, decision_targets=30,
        upstream_forward_holdings_fees_gains_losses='passed', no_future_inputs='passed with a perturbed future after C13',
        close_30_no_trade='passed', equal_C0_holdings_fees_and_overnight_exposure='passed',
        adaptive_scheduled_and_alert_counts='passed', adaptive_calls=int(adaptive.calls.sum()),
        adaptive_fills=int(adaptive.fills.sum()), adaptive_proposals_audited=audit['proposals'],
        max_upstream_loss_error=float(abs(daily.loss-losses.numpy()).max())))


def select_trace(quotes):
    changes = np.abs(quotes[:-1,1:MINUTES]/quotes[:-1,:MINUTES-1]-1.)
    rows = np.argwhere(changes>=.18)
    day, index, history = map(int,rows[0])
    minute = index+1
    # The replay accepts the old reversal-window key. Explicit window bounds supersede it here.
    return dict(rule='First issue. Earliest actual intraday absolute one-minute return at least 18%, before session 30. Ties use lowest history index.',
                issue=1, day=day,history=history,onset=minute,reversal=minute,first_minute=max(0,minute-12),
                last_minute=MINUTES-1,include_close=True,following_open_minutes=15,
                overnight_plot_gap=24,observed_return=float(quotes[day,minute,history]/quotes[day,minute-1,history]-1.))


def lock(out,config,contract,trace):
    paths = ['gate_diagnostics/protocol.json','gate2_round3/manifest.json','gate2_round4/manifest.json',
             'gate2_round5/manifest.json','holdings_round6/manifest.json']
    used = set()
    for rel in paths:
        previous = read_json(ROOT/'result'/rel)
        for block in (previous.get('splits') or previous['seed_blocks']).values():
            used.update(block[0])
    for rel in ('long_horizon_round7/manifest.json','final_round8/manifest.json'):
        prior = read_json(ROOT/'result'/rel)
        used.update((prior['seed'],prior['bootstrap']['seed']))
    old = read_json(ROOT/'result/final_round8/manifest.json')
    used.update((old['smoke_seed'],read_json(ROOT/'result/long_horizon_round7/development.json')['seed']))
    assert len({SEED,SMOKE_SEED,BOOTSTRAP_SEED})==3 and not used.intersection({SEED,SMOKE_SEED,BOOTSTRAP_SEED})
    hashes = {key:config[key] for key in ('original_sha256','dh_sha256')}
    assert old['model_hashes']==hashes and old['contract']==vars(contract) and old['market']==LAW
    assert old['thresholds']['gate1']==config['review_cut'] and old['schedule_minutes']==[0,195]
    upstream = Path(config['dh_root'])/UPSTREAM
    payload = dict(
        experiment='Final adaptive versus original once-daily closing-price DH',
        weights=hashes,upstream_daily_source=UPSTREAM,upstream_daily_sha256=digest(upstream),
        seed=SEED,smoke_seed=SMOKE_SEED,bootstrap=BOOTSTRAP,trace=trace,
        market=LAW,histories=HISTORIES,issues=ISSUES,sessions=SESSIONS,contract=vars(contract),
        schedule_minutes=[0,195],thresholds=old['thresholds'],
        normalization='Common actual preceding close C0 and ATM strike at 100. Separate equal-notional books per issue.',
        initial_close='Raw 100 anchor before session zero, with observed stationary variance regime. The first and all later overnights use the Round 7 law.',
        close_clock='Synthetic sessions s=0..509. Issue i starts at session 30*(i-1)-1 minute 390. Cj is session 30*(i-1)+j-1 minute 390. Daily network j at Cj for j=0..29, C30 payoff only.',
        intraday_clock='Session k=0..29 uses frozen network k and remaining time (30-k-minute/390)/365. Opens compare to the last actual close. At the first open detector memory starts empty.',
        initial_hedge='Network 0 with C0, C0 observed variance and zero inventory. One shared computed target, fee charged separately in each book. Count one entry consultation per policy.',
        execution='Same-close observation and execution for daily DH and for the shared C0 entry. Adaptive fills on minutes 0..389 after C0. Proportional fees only on fills.',
        settlement='C30 minute 390 marks stock and settles the call once without an old-issue trade or liquidation fee. Next issue can open there.',
        endpoint='ES95 across equal-weight whole-history sums of all 17 normalized after-fee losses before premium. Fractional 5% boundary.',
        improvement='100 * (daily_close_ES95 - adaptive_ES95) / daily_close_ES95',
    )
    save_json(out/'manifest.json',payload)
    return digest(out/'manifest.json')


def join_trace(ticks,daily_tape,trace):
    rows = ticks.sort_values(['day','minute']).reset_index(drop=True)
    tape = daily_tape[daily_tape.history.eq(trace['history'])].set_index('close_index')
    closed = rows.minute.eq(MINUTES)
    tick_day = rows.day.to_numpy()
    close_index = tick_day + closed.to_numpy()
    book = tape.loc[close_index].reset_index(drop=True)
    is_decision = closed & book.decision
    assert np.array_equal(rows.loc[closed,'spot'],book.loc[closed,'closing_price'])
    gain = book.holding_after.to_numpy()*(rows.spot.to_numpy()-book.closing_price.to_numpy())
    return rows.assign(
        daily_close_index=close_index,daily_review=is_decision,daily_target=book.target.where(is_decision),
        daily_shares_traded=book.shares_traded.where(is_decision,0.),daily_paid_fee=book.paid_fee.where(is_decision,0.),
        daily_holding=book.holding_after,daily_cash=book.cash_after,daily_gain_since_last_close=gain,
        adaptive_review=rows.eligible,adaptive_fill=rows.filled_qty.ne(0),daily_fill=is_decision & book.shares_traded.ne(0.),
        x=(tick_day-trace['day'])*(MINUTES+trace['overnight_plot_gap'])+rows.minute)


def run(out,config,dh,gates):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh versioned directory for a repeat.')
    out.mkdir(parents=True,exist_ok=True)
    cutoff = config['review_cut']
    parity(out,dh,gates,cutoff)
    print(f'Daily upstream parity passed on {SMOKE_HISTORIES} histories.',flush=True)
    c = dh.contract
    market = LongMarket(SEED,HISTORIES,SESSIONS,issue_at_close=True)
    stream = market.issues(c,ISSUES)
    first = next(stream)
    track = select_trace(first[1])
    manifest_hash = lock(out,config,c,track)
    print(f'Locked {manifest_hash}. Starting {HISTORIES} independent histories.',flush=True)
    issues = out/'issues'
    issues.mkdir()
    start = perf_counter()
    entry_variance = market.starting_close_variance
    checks = []
    for issue,quotes,previous,variance,anchor,raw_close in chain([first],stream):
        assert digest(out/'manifest.json')==manifest_hash
        closes,close_variance = observations(quotes,previous,variance,entry_variance)
        target = dh.propose(0,closes[0],close_variance[0],np.zeros(HISTORIES))
        daily,tape = replay_daily(dh,closes,close_variance,quotes[:,0],target)
        adaptive,ticks,audit = adaptive_books(quotes,previous,variance,dh,gates,cutoff,target,
                                             track if issue==track['issue'] else None)
        for col in ('entry_position','entry_fee','entry_fills','first_overnight_stock_gain'):
            np.testing.assert_array_equal(adaptive[col],daily[col])
        assert adaptive.scheduled_calls.eq(60).all()
        np.testing.assert_array_equal(adaptive.scheduled_alert_collisions,adaptive.scheduled_alert_calls)
        all_books = pd.concat([adaptive,daily],ignore_index=True)
        idx = all_books.history
        data = np.concatenate((quotes.reshape(-1,HISTORIES),close_variance,previous),axis=0).T.copy()
        hashes = [hashlib.sha256(row.astype('<f8',copy=False).tobytes()).hexdigest() for row in data]
        all_books = all_books.assign(issue=issue,raw_prior_close=anchor[idx],raw_open=(anchor*quotes[0,0]/100.)[idx],
                                     raw_close=raw_close[idx],C0_variance=entry_variance[idx],
                                     C30_variance=variance[-1,idx],market_sha256=np.array(hashes)[idx])
        entry_variance = variance[-1].copy()
        save_csv(all_books,issues/f'issue_{issue:02}.csv')
        if issue==track['issue']:
            trace = join_trace(ticks,tape,track)
            save_csv(trace,out/'selected_trace.csv')
            save_csv(tape[tape.history.eq(track['history'])],out/'selected_daily_closes.csv')
        checks.append(dict(issue=issue,proposals=int(all_books.proposals.sum()),fills=int(all_books.fills.sum()),
                           adaptive_proposals=audit['proposals'],adaptive_fills=audit['fills']))
        print(f'Issue {issue:02}/{ISSUES}: {len(all_books)} settled accounts, {perf_counter()-start:.1f}s elapsed.',flush=True)
    for name,key in [('original','original_sha256'),('checkpoint','dh_sha256')]:
        assert digest(Path(config[name]))==config[key]
    assert digest(out/'manifest.json')==manifest_hash
    save_json(out/'replay_audit.json',dict(
        manifest_sha256=manifest_hash,issue_audits=checks,wall_seconds=perf_counter()-start,
        frozen_hashes_verified=True,fresh_seed_verified=True,shared_quote_arrays=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('run','report'))
    parser.add_argument('--output',type=Path,default=RESULT)
    parser.add_argument('--graph',type=Path,default=GRAPH)
    parser.add_argument('--log',type=Path,default=LOG)
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--original',type=Path)
    args = parser.parse_args()
    if args.stage=='run':
        config = get_config(args)
        dh,gates = load_frozen(config)
        run(args.output,config,dh,gates)
    from final_daily_close_report import report
    report(args.output,args.graph,args.log)


if __name__=='__main__':
    main()
