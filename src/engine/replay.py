"""Minute replay, close-anchored timing and self-financing accounts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from engine.market import MINUTES, PaperAccount, mark_and_delta
from engine.policy import Detector, features, proposal_inputs

COUNTS = ('reviews', 'proposals', 'approvals', 'calls')

@dataclass(frozen=True)
class IssuePolicy:
    name: str
    clock: str = 'adaptive'
    guarantee_schedule: bool = False
    automatic_fill: bool = False
    delta_weight: float = 0.


ORIGINAL_ADAPTIVE = IssuePolicy('original')
TWICE_DAILY = IssuePolicy('scheduled', clock='twice_daily', guarantee_schedule=True)
ROUND7_DESIGNS = (ORIGINAL_ADAPTIVE, IssuePolicy('blend', delta_weight=.5),
                  IssuePolicy('delta', delta_weight=1.), TWICE_DAILY)
TIMING_COUNTS = ('scheduled_reviews', 'scheduled_calls', 'scheduled_approvals', 'scheduled_fills',
                 'scheduled_alert_collisions', 'scheduled_alert_calls', 'off_schedule_proposals', 'off_schedule_fills')
BREAKDOWN_COUNTS = ('candidate_orders','close_calls','close_approvals','close_declines','close_fills',
                    'intraday_alerts','intraday_alert_calls','intraday_alert_fills')


@torch.inference_mode()
def run_issue(quotes, previous, variance, dh, gates, cutoff, trace=None, capture_eligible=False, *,
              designs=ROUND7_DESIGNS, measure_timing=False, initial_target=None, breakdown=False):
    """Run separate fresh books in one minute loop using the existing gates and executor."""
    c = dh.contract
    n = quotes.shape[-1]
    policy = np.repeat([design.name for design in designs], n)
    history = np.tile(np.arange(n), len(designs))
    clocks = np.repeat([design.clock for design in designs], n)
    assert np.isin(clocks, ['adaptive', 'twice_daily', 'entry', 'close_adaptive']).all()
    guaranteed = np.repeat([design.guarantee_schedule for design in designs], n)
    automatic = np.repeat([design.automatic_fill for design in designs], n)
    weights = np.repeat([design.delta_weight for design in designs], n)
    adaptive = clocks == 'adaptive'
    close_anchored = clocks == 'close_adaptive'
    has_closing_policy = close_anchored.any()
    monitors = adaptive | close_anchored
    static = clocks == 'entry'
    fixed = clocks == 'twice_daily'
    pure = weights == 1.
    mixer = weights == .5
    size = len(policy)
    account, detector = PaperAccount(size), Detector(size)
    keys = COUNTS + TIMING_COUNTS if measure_timing else COUNTS
    counters = np.zeros((len(keys), size), dtype=np.int64)
    clock_counts = np.zeros((len(BREAKDOWN_COUNTS),size),dtype=np.int64)
    overnight_gain = np.zeros(size)
    entry_position = np.zeros(size)
    turnover = np.zeros(size)
    signed_spend = np.zeros(size)
    bought = np.zeros(size)
    sold = np.zeros(size)
    trace_rows = []
    audit = dict(proposals=0, fills=0, max_order_input_error=0., max_fee_error=0.)
    entry_fee = np.zeros(size)
    entry_fill = np.zeros(size, dtype=bool)
    if initial_target is not None:
        assert measure_timing and not static.any() and initial_target.shape == (n,)
        assert np.array_equal(previous[0], np.full(n,c.spot))
        spot = previous[0,history]
        qty, entry_fee = account.execute(spot, initial_target[history], np.ones(size,bool), c.fee_rate)
        entry_position = account.position.copy()
        entry_fill = qty != 0
        turnover = abs(qty)*spot
        signed_spend = qty*spot
        bought = np.maximum(qty,0.)
        sold = np.maximum(-qty,0.)
        counters[:4] += 1
        clock_counts[0] += entry_fill
        audit['proposals'] += size
        audit['fills'] += int(entry_fill.sum())
    for day, prices in enumerate(quotes):
        var = variance[day]
        expanded_var = var[history]
        prior_close = previous[day, history]
        decision_close = has_closing_policy and day < c.days-1
        for minute, spot in enumerate(prices if decision_close else prices[:-1]):
            time_left = (c.days - day - minute / MINUTES) * c.year_per_day
            mark, delta = mark_and_delta(spot, var, time_left, c.strike)
            s, d = spot[history], delta[history]
            held = account.position.copy()
            book = account.value(s, mark[history])
            at_close = minute == MINUTES
            if at_close:
                prior_quote, prior_band = detector.last_quote, detector.mismatch_band
            reason, move, loss = detector.observe(minute, s, prior_close, book, d - held)
            scheduled_quote = minute in (0, MINUTES // 2)
            entry_quote = day == 0 and minute == 0
            market_alert = reason & 7 != 0
            if at_close:
                detector.last_quote[~close_anchored] = prior_quote[~close_anchored]
                detector.mismatch_band[~close_anchored] = prior_band[~close_anchored]
                eligible = close_anchored
            else:
                eligible = ((adaptive & (reason != 0)) | (close_anchored & market_alert)
                            | (fixed & scheduled_quote) | (static & entry_quote))
                reason[close_anchored] &= 7
            if breakdown and minute == 0:
                overnight_gain += held*(s-prior_close)
            detector.reviewed(eligible, book)
            ids = np.flatnonzero(eligible)
            selected = np.empty(0, dtype=int)
            orders = np.empty(0, dtype=int)
            filled = np.empty(0, dtype=int)
            cash_before = None
            trace_quote = trace is not None and day == trace['day'] and (
                trace.get('first_minute', trace['onset'] - 12) <= minute <=
                trace.get('last_minute', trace['reversal'] + 18))
            if trace is not None and day == trace['day'] + 1:
                trace_quote = minute < trace.get('following_open_minutes', 0)
            if trace_quote or capture_eligible:
                cash_before = account.cash.copy()
            scores1, scores2, proposal, extra, teacher = (None,) * 5
            approved = np.zeros(0, dtype=bool)
            if len(ids):
                gated = ~automatic[ids]
                active = ids[gated]
                scores1 = np.full(len(ids), np.nan, dtype='float32')
                if len(active):
                    x = features(c, s[active], expanded_var[active], time_left, held[active], d[active], move[active], loss[active])
                    encoded = gates.encode(torch.from_numpy(x))
                    # At the close this score is logged for diagnostics only. Routing is unconditional.
                    scores1[gated] = gates.review(encoded).flatten().sigmoid().numpy()
                route = (automatic[ids] | (guaranteed[ids] & scheduled_quote) | at_close
                         | (abs(move[ids]) >= .05) | (scores1 >= cutoff))
                selected = ids[route]
                if len(selected):
                    model = ~pure[selected]
                    orders = selected[model]
                    teacher = np.full(len(selected), np.nan)
                    if len(orders):
                        teacher[model] = dh.propose(day+int(at_close), s[orders], expanded_var[orders], held[orders])
                    proposal = d[selected].copy()
                    proposal[model] = teacher[model]
                    mix = mixer[selected]
                    proposal[mix] = .5 * (teacher[mix] + d[selected[mix]])
                    extra = proposal_inputs(c, s[selected], held[selected], proposal)
                    expected_target = np.where(pure[selected], d[selected],
                                               np.where(mix, .5*(teacher+d[selected]), teacher))
                    np.testing.assert_array_equal(proposal, expected_target)
                    requested = expected_target - held[selected]
                    if breakdown:
                        clock_counts[0,selected[abs(requested)>=1e-12]] += 1
                    expected_inputs = np.column_stack([requested, abs(requested)*s[selected]*c.fee_rate]).astype('float32')
                    np.testing.assert_array_equal(extra, expected_inputs)
                    learned = ~automatic[selected]
                    scores2 = np.full(len(selected), np.nan, dtype='float32')
                    if learned.any():
                        scores2[learned] = gates.order_logits(encoded[route[gated]], torch.from_numpy(extra[learned])).sigmoid().numpy()
                    approved = automatic[selected] | (scores2 >= .50)
                    targets = held.copy()
                    targets[selected] = proposal
                    accepted = np.zeros(len(policy), bool)
                    accepted[selected] = approved
                    qty, fee = account.execute(s, targets, accepted, c.fee_rate)
                    filled = selected[qty[selected] != 0]
                    notionals = abs(qty[filled])*s[filled]
                    if len(filled):
                        assert np.array_equal(fee[filled], notionals*c.fee_rate)
                        assert np.array_equal(qty[filled], targets[filled]-held[filled])
                        assert accepted[filled].all()
                    turnover[filled] += notionals
                    signed_spend[filled] += qty[filled]*s[filled]
                    bought[filled] += np.maximum(qty[filled], 0.)
                    sold[filled] += np.maximum(-qty[filled], 0.)
                    audit['proposals'] += len(selected)
                    audit['fills'] += len(filled)
            for counts, indices in zip(counters, (ids, selected, selected[approved], orders)):
                counts[indices] += 1
            if breakdown:
                if at_close:
                    for counts,indices in zip(clock_counts[1:5],(orders,selected[approved],selected[~approved],filled)):
                        counts[indices] += 1
                else:
                    alert = monitors & market_alert
                    clock_counts[5,alert] += 1
                    clock_counts[6,selected[alert[selected]]] += 1
                    clock_counts[7,filled[alert[filled]]] += 1
            if measure_timing:
                if entry_quote and initial_target is None:
                    entry_position = account.position.copy()
                elif len(filled):
                    assert not static[filled].any()
                if scheduled_quote:
                    assert np.all(np.isin(np.flatnonzero(guaranteed), orders, assume_unique=True))
                    collisions = ids[adaptive[ids] & (reason[ids] & 7 != 0)]
                    call_collisions = orders[adaptive[orders] & (reason[orders] & 7 != 0)]
                    for counts, indices in zip(counters[4:8],(ids,orders,selected[approved],filled)):
                        counts[indices[~close_anchored[indices]]] += 1
                    counters[8,collisions] += 1
                    counters[9,call_collisions] += 1
                    counters[10,selected[close_anchored[selected]]] += 1
                    counters[11,filled[close_anchored[filled]]] += 1
                elif not at_close:
                    counters[10, selected] += 1
                    counters[11, filled] += 1
            if trace_quote or (capture_eligible and len(ids)):
                watched = np.flatnonzero(history == trace['history']) if trace_quote else ids
                i1 = {j: i for i, j in enumerate(ids)}
                i2 = {j: i for i, j in enumerate(selected)}
                for j in watched:
                    if at_close and not close_anchored[j]:
                        continue
                    k1, k2 = i1.get(j), i2.get(j)
                    active = k2 is not None
                    trace_rows.append(dict(
                        policy=policy[j], history=history[j], day=day, minute=minute,
                        spot=s[j], variance=expanded_var[j], remaining=time_left, why=reason[j], move=move[j],
                        book_loss=loss[j], eligible=k1 is not None,
                        forced=bool(k1 is not None and monitors[j] and not at_close and abs(move[j])>=.05),
                        gate1_score=scores1[k1] if k1 is not None else np.nan, called=active,
                        gate2_score=scores2[k2] if active else np.nan, approved=bool(active and approved[k2]),
                        dh_target=teacher[k2] if active else np.nan, dh_evaluated=bool(active and not pure[j]),
                        delta=d[j], actual_target=proposal[k2] if active else np.nan,
                        gate2_quantity=extra[k2,0] if active else np.nan, gate2_fee=extra[k2,1] if active else np.nan,
                        holding=held[j], filled_qty=qty[j] if len(selected) else 0.,
                        paid_fee=fee[j] if len(selected) else 0., filled_position=account.position[j],
                        cash_before=cash_before[j], cash_after=account.cash[j]))
        if trace is not None and day == trace['day'] and trace.get('include_close', False):
            missing = ~close_anchored if decision_close else np.ones(size,bool)
            for j in np.flatnonzero((history == trace['history']) & missing):
                trace_rows.append(dict(
                    policy=policy[j],history=history[j],day=day,minute=MINUTES,spot=prices[-1,history[j]],
                    variance=expanded_var[j],remaining=(c.days-day-1)*c.year_per_day,why=0,eligible=False,
                    forced=False,called=False,approved=False,dh_evaluated=False,holding=account.position[j],
                    filled_position=account.position[j],filled_qty=0.,paid_fee=0.,
                    cash_before=account.cash[j],cash_after=account.cash[j]))
    terminal = quotes[-1,-1,history]
    payoff = np.maximum(terminal-c.strike, 0.)
    loss = -account.value(terminal, payoff)
    np.testing.assert_allclose(account.cash, -signed_spend-account.fees, atol=1e-10, rtol=0)
    np.testing.assert_allclose(account.position, bought-sold, atol=1e-10, rtol=0)
    np.testing.assert_allclose(account.fees, turnover*c.fee_rate, atol=1e-10, rtol=0)
    assert not counters[3, pure].any()
    assert np.array_equal(counters[1, ~pure], counters[3, ~pure])
    assert (counters[0, fixed] == 2*c.days+int(initial_target is not None)).all()
    assert (counters[1, fixed] == counters[0, fixed]).all()
    assert (counters[3, static] == 1).all()
    assert np.all(account.trades <= counters[2])
    assert np.all(counters[2] <= counters[1]) and np.all(counters[1] <= counters[0])
    timing = {}
    if measure_timing:
        assert np.array_equal(account.position[static], entry_position[static])
        timing['entry_position'] = entry_position
    if initial_target is not None:
        first_open = quotes[0,0,history]
        timing.update(entry_fee=entry_fee, entry_calls=np.ones(size,int), entry_fills=entry_fill.astype(int),
                      minute_calls=counters[3]-1, first_open=first_open,
                      first_overnight_stock_gain=entry_position*(first_open-c.spot))
    if breakdown:
        timing.update(zip(BREAKDOWN_COUNTS,clock_counts))
        timing['overnight_stock_gain'] = overnight_gain
        timing['intraday_stock_gain'] = account.position*terminal-signed_spend-overnight_gain
        timing['minute_calls'] = counters[3]-clock_counts[1]-(initial_target is not None)
    return pd.DataFrame(dict(policy=policy, history=history,
                             **dict(zip(keys, counters)), **timing, turnover=turnover, fills=account.trades, fees=account.fees,
                             bought_shares=bought, sold_shares=sold, signed_stock_spend=signed_spend,
                             final_spot=terminal, final_position=account.position, final_cash=account.cash,
                             expiry_payoff=payoff, loss=loss)), pd.DataFrame(trace_rows), audit
