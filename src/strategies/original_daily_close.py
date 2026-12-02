"""B ? Execute the original daily holdings target at C0 through C29, bypassing both gates."""
import numpy as np
import pandas as pd

from market import MINUTES, PaperAccount

POLICY = "daily_close"


def replay_daily(dh, closes, close_variance, opens, shared_target):
    """Traverse C0–C29 with the prior actual fill; observe C30 for settlement only."""
    contract = dh.contract
    days, n = contract.days, closes.shape[1]
    assert closes.shape == close_variance.shape == (days+1,n) and opens.shape==(days,n)
    account = PaperAccount(n)
    rows = []
    turnover, spend, bought, sold, gain = np.zeros((5,n))
    for close_index in range(days+1):
        close, variance = closes[close_index], close_variance[close_index]
        held, cash_before = account.position.copy(), account.cash.copy()
        if close_index < days:
            target = shared_target if close_index==0 else dh.propose(close_index,close,variance,held)
            qty, fee = account.execute(close,target,np.ones(n,bool),contract.fee_rate)
            np.testing.assert_array_equal(fee,abs(qty)*close*contract.fee_rate)
            turnover += abs(qty)*close
            spend += qty*close
            bought += np.maximum(qty,0.)
            sold += np.maximum(-qty,0.)
            first_open = opens[close_index]
            gain_step = account.position*(closes[close_index+1]-close)
            overnight = account.position*(first_open-close)
            gain += gain_step
        else:
            target = first_open = gain_step = overnight = np.full(n,np.nan)
            qty = fee = np.zeros(n)
        rows.append(pd.DataFrame(dict(
            history=np.arange(n),close_index=close_index,session_in_issue=close_index-1,minute=MINUTES,
            closing_price=close,variance=variance,network_index=close_index if close_index<days else np.nan,
            decision=close_index<days,holding_before=held,target=target,shares_traded=qty,paid_fee=fee,
            holding_after=account.position.copy(),cash_before=cash_before,cash_after=account.cash.copy(),
            next_open=first_open,overnight_stock_gain=overnight,interval_stock_gain=gain_step,
        )))
    terminal = closes[-1]
    payoff = np.maximum(terminal-contract.strike,0.)
    loss = -account.value(terminal,payoff)
    np.testing.assert_allclose(loss,payoff-gain+account.fees,atol=1e-10,rtol=0)
    entry = rows[0]
    ledger = pd.DataFrame(dict(
        policy='daily_close',history=np.arange(n),reviews=days,proposals=days,approvals=days,calls=days,
        fills=account.trades,fees=account.fees,turnover=turnover,bought_shares=bought,sold_shares=sold,
        signed_stock_spend=spend,final_spot=terminal,final_position=account.position,final_cash=account.cash,
        expiry_payoff=payoff,loss=loss,entry_position=entry.holding_after,entry_fee=entry.paid_fee,
        entry_calls=1,entry_fills=entry.shares_traded.ne(0).astype(int),minute_calls=0,
        first_open=entry.next_open,first_overnight_stock_gain=entry.overnight_stock_gain,
        close_calls_after_entry=days-1,stock_gain=gain,
    ))
    return ledger,pd.concat(rows,ignore_index=True)
