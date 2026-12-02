"""Matched replays and post-replay conditional one-hour references."""
import copy

import numpy as np
import pandas as pd
from scipy.special import ndtri
import torch

from diagnostic_market import MINUTES, SCENARIOS, REFERENCE_SIZE
from market import PaperAccount
from market import mark_and_delta
from policy import Detector, features, proposal_inputs
from review_results import es95

STATE = ['log_moneyness','volatility','remaining_fraction','holding','mismatch','observed_return','scaled_book_loss']
EXTRA = ['proposed_change','estimated_fee']
FIELDS = ['account','day','minute','spot','variance','remaining','reason','eligible','forced','called',
          'gate1_score','gate2_score','approved','actual_target','filled_qty','paid_fee','filled_position',
          'cash_before','cash_after','sample_nonalert','sample_timeline',*STATE]

@torch.inference_mode()
def replay(market, dh, gates, cutoff, variant, repair=None, *, capture_states=False, paired_timeline=False,
           event_action=None, paths_only=False, delta_weight=None):
    if delta_weight not in (None, 0., .5, 1.):
        raise ValueError('Use a DH, midpoint or pure delta target')
    target_fields = ['dh_target','delta_target','gate2_quantity','gate2_fee']
    c, n, info = dh.contract, market.size, market.info
    account, detector = PaperAccount(n), Detector(n)
    records, reviews, calls = [], np.zeros(n,int), np.zeros(n,int)
    days = info.event_day.to_numpy()
    shocks = info.shock_minute.to_numpy()
    forks = shocks + info.delay.to_numpy()
    b = market.block
    example = 8*b  # first rally_reversal seed and path
    snapshot_fields = ['review_value', 'mismatch_band', 'prior_refusals']
    consecutive_refusals = np.zeros(n, dtype=int)
    event_market = hasattr(market, 'prefix_pairs')
    sibling_pairs = (market.prefix_pairs if event_market else
                     [(slice(p*b,(p+1)*b),slice(q*b,(q+1)*b)) for p,q in ((6,8),(7,9))])
    if paths_only:
        sibling_pairs = ()
    intervals = np.zeros(n, bool)
    # Design-independent random phase, one systematic sample per 195 tradable minutes.
    rng = np.random.default_rng([market.seeds[0], 971])
    phase = rng.integers(0,195,size=(c.days,n))
    for day, previous, prices in market.sessions():
        for minute, spot in enumerate(prices[:-1]):
            remaining = (c.days-day-minute/MINUTES)*c.year_per_day
            mark, delta = mark_and_delta(spot,market.variance,remaining,c.strike)
            book = account.value(spot,mark)
            position = account.position.copy()
            cash = account.cash.copy()
            reason, move, loss = detector.observe(minute,spot,previous,book,delta-position)
            eligible = (reason & 8 != 0) if variant == 'scheduled' else (reason != 0)
            detector.reviewed(eligible,book)
            forced = eligible & (np.abs(move)>=0.05) if variant != 'scheduled' else np.zeros(n,bool)
            sample = (variant == 'A') & ~eligible & (phase[day]==minute%195)
            timeline = np.zeros(n,bool)
            if variant == 'A' and day == days[example] and shocks[example]-10 <= minute <= forks[example]+10:
                timeline[example] = True
            if paired_timeline and day == days[example] and shocks[example]-10 <= minute <= forks[example]+35:
                timeline[[6*b, example]] = True
            initial = branch_quote = np.zeros(n, bool)
            if event_market:
                event_today = market.has_event & (day==days)
                initial = event_today & (minute==market.onset)
                branch_quote = event_today & (minute==market.fork)
                selected = market.timeline
                timeline[selected] = (event_today[selected] & (minute>=shocks[selected]-8) &
                                      (minute<=forks[selected]+16))
            rows = np.flatnonzero(eligible | sample | timeline | initial | branch_quote) if not paths_only else ()
            state = features(c,spot,market.variance,remaining,position,delta,move,loss)
            g1, g2, target = (np.full(n,np.nan) for _ in range(3))
            if delta_weight is not None:
                dh_target, gate2_qty, gate2_fee = (np.full(n,np.nan) for _ in range(3))
            routed, approve = np.zeros(n,bool), np.zeros(n,bool)
            ids = np.flatnonzero(eligible)
            if len(ids):
                enc = gates.encode(torch.from_numpy(state[ids]))
                g1[ids] = gates.review(enc).flatten().sigmoid().numpy()
                t1 = cutoff
                if repair and repair.gate == 1:
                    g1[ids], t1 = repair.score(state[ids]), repair.cut
                routed[ids] = (variant in ('B','D','scheduled')) | forced[ids] | (g1[ids]>=t1)
                act = np.flatnonzero(routed)
                if len(act):
                    if delta_weight == 1.:
                        target[act] = delta[act]
                    else:
                        dh_values = dh.propose(day,spot[act],market.variance[act],position[act])
                        target[act] = dh_values if delta_weight != .5 else .5*(dh_values + delta[act])
                        if delta_weight is not None:
                            dh_target[act] = dh_values
                    extra = proposal_inputs(c,spot[act],position[act],target[act])
                    if delta_weight is not None:
                        gate2_qty[act], gate2_fee[act] = extra.T
                    g2[act] = gates.order_logits(enc[routed[ids]],torch.from_numpy(extra)).sigmoid().numpy()
                    t2 = 0.5
                    if repair and repair.gate == 2:
                        g2[act], t2 = repair.score(state[act],extra), repair.cut
                    approve[act] = (variant in ('C','D')) | (g2[act]>=t2)
            if event_action is not None:
                approve[initial & routed] = event_action == 'trade'
            qty, fee = account.execute(spot,np.where(routed,target,position),approve,c.fee_rate)
            if event_market:
                intervals |= event_today & (minute>=shocks) & (minute<forks) & (qty!=0)
            calls += routed
            reviews += eligible
            if len(rows):
                scalar = lambda x: np.full(len(rows),x)
                data = [rows,scalar(day),scalar(minute),spot[rows],market.variance[rows],scalar(remaining),
                        reason[rows],eligible[rows],forced[rows],routed[rows],g1[rows],g2[rows],
                        approve[rows],target[rows],qty[rows],fee[rows],account.position[rows],
                        cash[rows],account.cash[rows],sample[rows],timeline[rows]]
                snapshot = [detector.review_value[rows], detector.mismatch_band[rows],
                            consecutive_refusals[rows]] if capture_states else []
                components = ([dh_target[rows],delta[rows],gate2_qty[rows],gate2_fee[rows]]
                              if delta_weight is not None else [])
                records.append(np.column_stack([*data,state[rows],*snapshot,*components]))
                # State for model scoring is float32; the ledger holding must remain exact.
                records[-1][:,FIELDS.index('holding')] = position[rows]
            if capture_states:
                consecutive_refusals[routed] = np.where(approve[routed], 0, consecutive_refusals[routed]+1)
            for left,right in sibling_pairs:
                mask = (day<days[right]) | ((day==days[right]) & (minute<forks[right]))
                if mask.any():
                    for values in (spot,reason,routed,approve,account.position,account.cash):
                        if np.any(np.abs(values[left][mask].astype(float)-values[right][mask])>1e-9):
                            raise AssertionError('A paired branch diverged before its fork')
                    if event_market:
                        # Float32 scores can differ by a few ULPs when sibling rows
                        # land at different offsets within a batched matrix operation.
                        for values,tol in ((g1,2e-7),(g2,2e-7),(target,1e-9),(qty,1e-9),(fee,1e-9)):
                            a,b = values[left][mask],values[right][mask]
                            if np.any(np.isnan(a)!=np.isnan(b)) or np.any(np.abs(a-b)>tol):
                                raise AssertionError('A paired proposal or fill diverged before its fork')
    final = prices[-1]
    paths = info.copy()
    paths['variant'] = variant
    for key,values in dict(reviews=reviews,calls=calls,fills=account.trades,fees=account.fees,
                           final_spot=final,final_cash=account.cash,final_position=account.position,
                           loss=-account.value(final,np.maximum(final-c.strike,0))).items():
        paths[key]=values
    if event_market:
        paths['filled_during_shock'] = intervals
    if delta_weight is not None:
        paths['proposals'] = calls
        paths['calls'] = calls if delta_weight != 1. else 0
    if paths_only:
        return None,paths
    columns = FIELDS + (snapshot_fields if capture_states else [])
    if delta_weight is not None:
        columns += target_fields
    df = pd.DataFrame(np.concatenate(records),columns=columns)
    for key in ['account','day','minute','reason']: df[key]=df[key].astype(int)
    for key in ['eligible','forced','called','approved','sample_nonalert','sample_timeline']:
        df[key]=df[key].astype(bool)
    if delta_weight is not None:
        df['dh_evaluated'] = df.called & (delta_weight != 1.)
    for key in ('scenario','seed','path'): df[key]=info[key].to_numpy()[df.account]
    if event_market:
        for key in ('clock','branch','direction','parent','event_day','shock_minute','fork_minute','delay','magnitude'):
            df[key] = info[key].to_numpy()[df.account]
    df['variant']=variant
    return df,paths

def local_reference(frame, c, size, stress=False):
    """Midpoint normal integration; stress mixture adds symmetric independent jumps."""
    def normals(n):
        return ndtri((np.arange(n)+0.5)/n)
    if stress:
        tail = size//32
        z = np.concatenate([normals(size-2*tail), normals(tail), normals(tail)])
        mult = np.repeat([1.,0.92,1.08], [size-2*tail,tail,tail])
    else:
        z, mult = normals(size), 1.
    hold, trade = [], []
    for start in range(0,len(frame),256):
        sub = frame.iloc[start:start+256]
        s,v,t,h,target = [sub[key].to_numpy()[:,None] for key in
                         ('spot','variance','remaining','holding','proposal')]
        horizon = np.minimum(t,60/MINUTES*c.year_per_day)
        future = s*np.exp(-v*horizon/2+np.sqrt(v*horizon)*z)*mult
        mark = mark_and_delta(s,v,t,c.strike)[0]
        option_move = mark_and_delta(future,v,t-horizon,c.strike)[0]-mark
        ds = future-s
        hold.append(es95(option_move-h*ds))
        trade.append(es95(option_move-target*ds)+sub.estimated_fee.to_numpy())
    return np.concatenate(hold),np.concatenate(trade)

@torch.inference_mode()
def annotate(df, dh, gates, shadow):
    """Called only after the account is settled. Shadow proposals never change replay."""
    df['shadow_called']=shadow
    df['proposal']=df.actual_target.copy()
    df['shadow_gate1']=np.nan
    df['shadow_gate2']=np.nan
    if shadow:
        offline = copy.deepcopy(dh)
        for day,rows in df.groupby('day').groups.items():
            s = df.loc[rows]
            df.loc[rows,'proposal']=offline.propose(day,s.spot.to_numpy(),s.variance.to_numpy(),s.holding.to_numpy())
        np.testing.assert_allclose(df.loc[df.called,'proposal'],df.loc[df.called,'actual_target'],atol=1e-12)
    selected = df.proposal.notna()
    df['proposed_change']=df.proposal-df.holding
    df['estimated_fee']=abs(df.proposed_change)*df.spot*dh.contract.fee_rate
    s=df.loc[selected]
    if shadow:
        enc=gates.encode(torch.tensor(s[STATE].to_numpy(),dtype=torch.float32))
        extra=torch.tensor(s[EXTRA].to_numpy(),dtype=torch.float32)
        df.loc[selected,'shadow_gate1']=gates.review(enc).flatten().sigmoid().numpy()
        df.loc[selected,'shadow_gate2']=gates.order_logits(enc,extra).sigmoid().numpy()
    h,tr=local_reference(s,dh.contract,REFERENCE_SIZE)
    df.loc[selected,'hold_risk']=h
    df.loc[selected,'trade_risk']=tr
    df['benefit']=df.hold_risk-df.trade_risk
    if shadow:
        for name,size,stress in [('coarse',256,False),('stress',REFERENCE_SIZE,True)]:
            h,tr=local_reference(s,dh.contract,size,stress)
            df.loc[selected,'benefit_'+name]=h-tr
    return df

def audit(rows, paths, c):
    """Rebuild ledgers using just the exported records, including stretches of inactivity."""
    np.testing.assert_allclose(rows.filled_position, rows.holding+rows.filled_qty,atol=1e-12)
    np.testing.assert_allclose(rows.paid_fee,abs(rows.filled_qty)*rows.spot*c.fee_rate,atol=1e-12)
    np.testing.assert_allclose(rows.cash_after,rows.cash_before-rows.filled_qty*rows.spot-rows.paid_fee,atol=1e-10)
    want=np.where(rows.approved,rows.actual_target-rows.holding,0.)
    want[abs(want)<1e-12]=0.
    np.testing.assert_allclose(rows.filled_qty,want,atol=1e-12)
    assert not (rows.approved & ~rows.called).any() and not (rows.forced & ~rows.called).any()
    grouped=rows.groupby('account',sort=True)
    for post,pre in [('filled_position','holding'),('cash_after','cash_before')]:
        np.testing.assert_allclose(grouped[post].shift().fillna(0),rows[pre],atol=1e-10)
    if 'dh_evaluated' in rows:
        assert not (rows.dh_evaluated & ~rows.called).any()
        np.testing.assert_allclose(grouped.called.sum(),paths.proposals)
        np.testing.assert_allclose(grouped.dh_evaluated.sum(),paths.calls)
    else:
        np.testing.assert_allclose(grouped.called.sum(),paths.calls)
    np.testing.assert_allclose(grouped.eligible.sum(),paths.reviews)
    np.testing.assert_allclose(rows.filled_qty.ne(0).groupby(rows.account).sum(),paths.fills)
    np.testing.assert_allclose(grouped.paid_fee.sum(),paths.fees)
    np.testing.assert_allclose(grouped.cash_after.last(),paths.final_cash,atol=1e-10)
    np.testing.assert_allclose(grouped.filled_position.last(),paths.final_position,atol=1e-12)
    np.testing.assert_allclose(np.maximum(paths.final_spot-c.strike,0)-paths.final_cash
                               -paths.final_spot*paths.final_position,paths.loss,atol=1e-10)
