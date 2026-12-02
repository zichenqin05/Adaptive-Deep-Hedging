"""Paired one-hour and through-expiry labels from a saved Gate 2 quote."""
import time

import numpy as np
import pandas as pd
import torch

from market import MINUTES, PaperAccount, expected_shortfall, mark_and_delta
from policy import Detector, features, proposal_inputs

SNAPSHOT = ['state_num', 'day', 'minute', 'spot', 'variance', 'holding',
            'cash_before', 'actual_target', 'review_value', 'mismatch_band']
DEPTHS = np.array([0., .5, 1.])
DELAYS = np.array([12, 27, 46])


def weighted_es95(losses, weights):
    """Pool draws and average the upper 5% probability mass, fractionally at the boundary."""
    losses = np.asarray(losses, dtype=float)
    weights = np.broadcast_to(np.asarray(weights, dtype=float), losses.shape)
    if (not losses.shape[-1] or not np.isfinite(losses).all() or
            not np.isfinite(weights).all() or np.any(weights < 0) or
            not np.allclose(weights.sum(axis=-1), 1., atol=1e-12, rtol=0)):
        raise ValueError('Need finite losses and nonnegative weights summing to one for each state')
    order = np.argsort(-losses, axis=-1)
    sorted_loss = np.take_along_axis(losses, order, axis=-1)
    sorted_weight = np.take_along_axis(weights, order, axis=-1)
    previous_mass = np.cumsum(sorted_weight, axis=-1) - sorted_weight
    tail_weight = np.minimum(sorted_weight, np.maximum(0., .05-previous_mass))
    return (sorted_loss * tail_weight).sum(axis=-1) / .05


def strata_round5(draws):
    if draws < 9:
        raise ValueError('Round 5 requires at least one draw in every branch cell')
    cell_counts = np.full(9, draws//9)
    cell_counts[:draws%9] += 1
    return np.repeat(np.arange(9), cell_counts), cell_counts


def round5_weights(cells, cell_counts, depth_probabilities=(1/3, 1/3, 1/3)):
    """Cell -1 denotes a diffusion draw, with equal weights across that state."""
    cells = np.asarray(cells)
    probabilities = np.repeat(np.asarray(depth_probabilities)/3, 3)
    safe = np.maximum(cells, 0)
    return np.where(cells < 0, 1/cells.shape[-1], probabilities[safe]/cell_counts[safe])


@torch.inference_mode()
def simulate(states, dh, gates, review_cut, order_cut, draws, stream_seed, *, branch_law=False,
             round5=False, return_draws=False):
    """Continue both accounts under the same frozen policy and fresh Brownian shocks."""
    if return_draws and not round5:
        raise ValueError('Per-draw output belongs to the Round 5 estimator')
    c = dh.contract
    columns = SNAPSHOT + (['observed_return'] if branch_law else [])
    states = states[columns].sort_values(['day', 'minute', 'state_num'])
    n = len(states)
    width = n * draws
    shape = (n, draws)
    account = PaperAccount(2 * width)
    detector = Detector(2 * width)
    repeat = lambda key: np.repeat(states[key].to_numpy(), draws)
    double = lambda x: np.tile(x, 2)
    holding, cash = repeat('holding'), repeat('cash_before')
    target = repeat('actual_target')
    initial = repeat('spot')
    variance = repeat('variance')
    account.position[:] = double(holding)
    account.cash[:] = double(cash)
    detector.review_value = double(repeat('review_value'))
    detector.mismatch_band[:] = double(repeat('mismatch_band'))
    detector.last_quote = double(initial)
    account.execute(double(initial), double(target), np.arange(2 * width) >= width, c.fee_rate)
    np.testing.assert_allclose(account.position[width:], target, atol=1e-12)
    np.testing.assert_allclose(account.cash[:width], cash)
    np.testing.assert_allclose(account.fees[width:], abs(target-holding)*initial*c.fee_rate, atol=1e-12)
    initial_fee = account.fees[width:].copy()

    first = states.day.to_numpy()*MINUTES + states.minute.to_numpy()
    total = c.days*MINUTES
    end = np.minimum(first + 60, total)
    state_keys = [int(key) for key in states.state_num]
    if round5 and len(set(state_keys)) != len(state_keys):
        raise ValueError('Round 5 snapshot keys must be unique within a batch')
    generators = [np.random.default_rng([stream_seed, k]) for k in state_keys] if not round5 else None
    if round5:
        cell_ids, cell_counts = strata_round5(draws)
        cells = np.full(shape,-1,dtype=np.int8)
    branch_events = {}
    if branch_law:
        for i,row in enumerate(states.itertuples(index=False)):
            if row.minute == 0 or abs(row.observed_return) < .0075:
                continue
            if round5:
                cells[i] = cell_ids
                duration = DELAYS[cell_ids % 3]
                depth = DEPTHS[cell_ids // 3]
            else:
                branch_rng = np.random.default_rng([stream_seed,int(row.state_num),42])
                duration = branch_rng.choice([12,27,46],draws)
                depth = branch_rng.choice([0.,.5,1.],draws)
            for delay in (12,27,46):
                tick = first[i]+delay
                slots = np.flatnonzero((duration==delay)&(depth>0))
                factor = np.exp(-np.log1p(row.observed_return)*depth[slots])
                branch_events.setdefault(tick,[]).append((i*draws+slots,factor))
    spot = initial.copy()
    hour_spot = np.empty(shape)
    sd = np.sqrt(variance * c.year_per_day / MINUTES)
    drift = -0.5 * sd**2
    for day in range(int(states.day.min()), c.days):
        day_start = day*MINUTES
        # A day key gives each snapshot the same futures even when the first day
        # covered by a batch changes.
        rngs = ([np.random.default_rng([5,stream_seed,k,day]) for k in state_keys]
                if round5 else generators)
        increments = np.stack([rng.standard_normal((MINUTES, draws)) for rng in rngs], axis=1)
        returns = np.exp(increments.reshape(MINUTES, width)*sd+drift)
        previous_close = spot.copy()
        for minute in range(MINUTES + 1):
            tick = day_start+minute
            active = np.searchsorted(first, tick, side='left') * draws
            if not active:
                continue
            if minute:
                spot[:active] *= returns[minute-1,:active]
                for slots,factor in branch_events.get(tick,()):
                    spot[slots] *= factor
                at_hour = np.flatnonzero(end == tick)
                hour_spot[at_hour] = spot.reshape(shape)[at_hour]
            if minute == MINUTES:
                continue

            # Run the same detector on the active prefix of each clone.
            idx = np.r_[np.arange(active), width + np.arange(active)]
            price = double(spot[:active])
            var = double(variance[:active])
            remaining = (total-tick)*c.year_per_day/MINUTES
            if round5:
                mark, delta = (double(x) for x in mark_and_delta(spot[:active],variance[:active],
                                                               remaining,c.strike))
            else:
                mark, delta = mark_and_delta(price, var, remaining, c.strike)
            pos = account.position[idx]
            book = account.cash[idx] + pos*price - mark
            # Slice Detector's mutable memory to the active rows, then copy it back.
            active_detector = Detector(len(idx))
            active_detector.review_value = detector.review_value[idx]
            active_detector.mismatch_band = detector.mismatch_band[idx]
            active_detector.last_quote = detector.last_quote[idx]
            reason, move, loss = active_detector.observe(minute, price, double(previous_close[:active]),
                                                       book, delta-pos)
            eligible = reason != 0
            active_detector.reviewed(eligible, book)
            detector.review_value[idx] = active_detector.review_value
            detector.mismatch_band[idx] = active_detector.mismatch_band
            detector.last_quote[idx] = active_detector.last_quote
            reviewed = np.flatnonzero(eligible)
            if not len(reviewed):
                continue
            j = reviewed
            state = features(c, price[j], var[j], remaining, pos[j], delta[j], move[j], loss[j])
            enc = gates.encode(torch.from_numpy(state))
            route = ((gates.review(enc).flatten().sigmoid().numpy() >= review_cut) |
                     (np.abs(move[j]) >= 0.05))
            j = j[route]
            if not len(j):
                continue
            proposal = dh.propose(day, price[j], var[j], pos[j])
            extra = proposal_inputs(c, price[j], pos[j], proposal)
            approve = gates.order_logits(enc[route], torch.from_numpy(extra)).sigmoid().numpy() >= order_cut
            trade = j[approve]
            # The normal executor supplies the single-charge fill arithmetic.
            orders = PaperAccount(len(trade))
            orders.cash = account.cash[idx[trade]]
            orders.position = account.position[idx[trade]]
            orders.execute(price[trade], proposal[approve], np.ones(len(trade), bool), c.fee_rate)
            account.cash[idx[trade]], account.position[idx[trade]] = orders.cash, orders.position
            if round5:
                account.fees[idx[trade]] += orders.fees

    horizon_left = (total-end)[:,None]*c.year_per_day/MINUTES
    option_hour = mark_and_delta(hour_spot, variance.reshape(shape), horizon_left, c.strike)[0]
    option_terminal = np.maximum(spot-c.strike, 0)
    terminal_loss = -account.value(double(spot), double(option_terminal)).reshape(2,n,draws)
    hour_loss = option_hour - (cash+holding*hour_spot.ravel()).reshape(shape)
    hour_trade_loss = option_hour - (cash-(target-holding)*initial-initial_fee+target*hour_spot.ravel()).reshape(shape)
    hour_hold, hour_trade = expected_shortfall(hour_loss), expected_shortfall(hour_trade_loss)
    if round5:
        weights = round5_weights(cells,cell_counts)
        expiry_hold, expiry_trade = weighted_es95(terminal_loss,weights)
    else:
        expiry_hold, expiry_trade = expected_shortfall(terminal_loss)
    output = pd.DataFrame(dict(state_num=states.state_num, hour_hold=hour_hold, hour_trade=hour_trade,
                             expiry_hold=expiry_hold, expiry_trade=expiry_trade,
                             hour_benefit=hour_hold-hour_trade, expiry_benefit=expiry_hold-expiry_trade,
                             draws=draws, stream_seed=stream_seed)).reset_index(drop=True)
    if not round5:
        return output
    alternate = round5_weights(cells,cell_counts,(.5,.25,.25))
    a_hold,a_trade = weighted_es95(terminal_loss,alternate)
    output['sensitivity_benefit'] = a_hold-a_trade
    output['stratified'] = (cells >= 0).any(axis=1)
    if return_draws:
        return output, dict(state_num=states.state_num.to_numpy(dtype=np.uint64), cell=cells,
                            weight=weights, sensitivity_weight=alternate, loss_wait=terminal_loss[0],
                            loss_trade=terminal_loss[1], terminal_spot=spot.reshape(shape),
                            cash=account.cash.reshape(2,n,draws), position=account.position.reshape(2,n,draws),
                            fees=account.fees.reshape(2,n,draws), initial_trade_fee=initial_fee.reshape(shape))
    return output


def label_batches(states, dh, gates, review_cut, order_cut, draws, seed):
    blocks = []
    for start in range(0, len(states), 40):
        before = time.perf_counter()
        blocks.append(simulate(states.iloc[start:start+40], dh, gates, review_cut, order_cut, draws, seed))
        print(f'Labels {start+len(blocks[-1])}/{len(states)} at {draws} draws in {time.perf_counter()-before:.1f} s',
              flush=True)
    return pd.concat(blocks, ignore_index=True)
