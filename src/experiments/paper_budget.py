"""Causal fixed-window consultation rules for the paper's budgeted comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from engine.market import MINUTES, PaperAccount, mark_and_delta
from engine.policy import Detector, features, proposal_inputs

ONE_WINDOW_SESSIONS = (6, 12, 18, 24, 30)
REQUESTS = 85


@dataclass(frozen=True)
class BudgetPolicy:
    name: str
    alert_threshold: float | None = None
    order_threshold: float = 0.


@torch.inference_mode()
def run_budget_issue(quotes, previous, variance, closes, close_variance, dh, gates, cutoff,
                     policies, *, trace=False):
    """Evaluate the holdings network only when a window or a close routes an account."""
    contract = dh.contract
    n = quotes.shape[-1]
    history = np.tile(np.arange(n), len(policies))
    names = np.repeat([p.name for p in policies], n)
    levels = np.repeat([np.nan if p.alert_threshold is None else p.alert_threshold for p in policies], n)
    order_levels = np.repeat([p.order_threshold for p in policies], n)
    learned = np.isnan(levels)
    size = len(history)
    account = PaperAccount(size)
    detector = Detector(size) if learned.any() else None
    actual = np.zeros(size, dtype=int)
    counts = np.zeros((4, size), dtype=int)
    entry_calls, close_calls, triggered_calls, fallback_calls = counts
    approvals = np.zeros(size, dtype=int)
    turnover, spend, bought, sold = np.zeros((4, size))
    rows = []

    def request(network, ids, spot, observed_var, held):
        assert len(ids) == len(np.unique(ids))
        targets = dh.propose(network, spot, observed_var, held)
        assert len(targets) == len(ids) and np.isfinite(targets).all()
        actual[ids] += 1
        return targets

    def execute(s, held, ids, proposal, approved):
        targets = held.copy()
        targets[ids] = proposal
        permitted = np.zeros(size, dtype=bool)
        permitted[ids] = approved
        approvals[ids] += approved
        quantity, fee = account.execute(s, targets, permitted, contract.fee_rate)
        traded = np.abs(quantity) * s
        np.testing.assert_array_equal(quantity[~permitted], 0.)
        np.testing.assert_array_equal(fee, traded * contract.fee_rate)
        turnover[:] += traded
        spend[:] += quantity * s
        bought[:] += np.maximum(quantity, 0.)
        sold[:] += np.maximum(-quantity, 0.)
        return quantity, fee

    ids = np.arange(size)
    entry_spot, entry_var = closes[0, history], close_variance[0, history]
    entry_target = request(0, ids, entry_spot, entry_var, account.position)
    for policy_target in entry_target.reshape((len(policies), n))[1:]:
        np.testing.assert_array_equal(policy_target, entry_target[:n])
    entry_qty, entry_fee = execute(entry_spot, account.position.copy(), ids, entry_target, np.ones(size, bool))
    entry_calls[:] = 1

    for day, prices in enumerate(quotes):
        has_close = day < contract.days - 1
        twice = (day + 1) not in ONE_WINDOW_SESSIONS
        spent_window = np.zeros(size, dtype=bool)
        prior_close = previous[day, history]
        var = variance[day]
        observed_var = var[history]
        for minute, raw_spot in enumerate(prices if has_close else prices[:-1]):
            if twice and minute == MINUTES // 2:
                assert spent_window.all()
                spent_window.fill(False)
            at_close = minute == MINUTES
            window_end = minute == MINUTES - 1 or (twice and minute == MINUTES // 2 - 1)
            pending = ~spent_window
            remaining = (contract.days - day - minute / MINUTES) * contract.year_per_day
            marks, ref_delta = mark_and_delta(raw_spot, var, remaining, contract.strike)
            s, d = raw_spot[history], ref_delta[history]
            held = account.position.copy()
            active = ~learned & pending & (np.abs(d - held) >= levels)
            learned_ids = np.empty(0, dtype=int)
            if detector is not None:
                book = account.value(s, marks[history])
                reason, move, loss = detector.observe(minute, s, prior_close, book, d - held)
                alerts = reason & 7 != 0
                detector.reviewed(learned & (alerts | at_close), book)
                # Keep detector memory even when no consultation slot is left.
                learned_ids = np.flatnonzero(learned & (at_close | (pending & (alerts | window_end))))
                if len(learned_ids):
                    j = learned_ids
                    state = features(contract, s[j], observed_var[j], remaining, held[j], d[j], move[j], loss[j])
                    encoded = gates.encode(torch.from_numpy(state))
                    if not at_close:
                        scores = gates.review(encoded).flatten().sigmoid().numpy()
                        active[j] = alerts[j] & ((np.abs(move[j]) >= .05) | (scores >= cutoff))
            routed = np.ones(size, dtype=bool) if at_close else pending & (active | window_end)
            selected = np.flatnonzero(routed)
            if len(selected):
                proposal = request(day + int(at_close), selected, s[selected], observed_var[selected], held[selected])
                approved = np.abs(proposal - held[selected]) >= order_levels[selected]
                selected_learned = learned[selected]
                if selected_learned.any():
                    j = selected[selected_learned]
                    encoded_rows = np.searchsorted(learned_ids, j)
                    np.testing.assert_array_equal(learned_ids[encoded_rows], j)
                    extra = proposal_inputs(contract, s[j], held[j], proposal[selected_learned])
                    scores = gates.order_logits(encoded[encoded_rows], torch.from_numpy(extra)).sigmoid().numpy()
                    approved[selected_learned] = scores >= .50
                qty, fee = execute(s, held, selected, proposal, approved)
                if at_close:
                    close_calls[selected] += 1
                else:
                    assert not spent_window[selected].any()
                    spent_window[selected] = True
                    triggered_calls[selected] += active[selected]
                    fallback_calls[selected] += ~active[selected]
                if trace:
                    rows.extend(dict(
                        policy=names[j], history=history[j], day=day, minute=minute,
                        route="close" if at_close else "trigger" if active[j] else "fallback",
                        holding=held[j], spot=s[j], delta=d[j], target=target,
                        approved=bool(is_approved), quantity=qty[j], fee=fee[j],
                    ) for j, target, is_approved in zip(selected, proposal, approved))
            if window_end:
                assert spent_window.all()

    calls = counts.sum(axis=0)
    np.testing.assert_array_equal(calls, actual)
    np.testing.assert_array_equal(entry_calls, 1)
    np.testing.assert_array_equal(close_calls, 29)
    np.testing.assert_array_equal(triggered_calls + fallback_calls, 55)
    np.testing.assert_array_equal(calls, REQUESTS)
    terminal = quotes[-1, -1, history]
    payoff = np.maximum(terminal - contract.strike, 0.)
    ledger = pd.DataFrame(dict(
        policy=names, history=history, entry_calls=entry_calls, close_calls=close_calls,
        triggered_calls=triggered_calls, fallback_calls=fallback_calls, actual_calls=actual,
        calls=calls, proposals=calls, approvals=approvals, turnover=turnover, fills=account.trades,
        fees=account.fees, entry_position=entry_qty, entry_fee=entry_fee, entry_fills=(entry_qty != 0).astype(int),
        final_position=account.position, bought_shares=bought, sold_shares=sold, signed_stock_spend=spend,
        final_cash=account.cash, final_spot=terminal, expiry_payoff=payoff, loss=-account.value(terminal, payoff),
    ))
    return ledger, pd.DataFrame(rows)
