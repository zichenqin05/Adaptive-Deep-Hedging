"""Whole-parent paired estimates for balanced shock clocks and account outcomes."""
import numpy as np
import pandas as pd

from diagnostic_market import SCENARIOS
from diagnostic_replay import local_reference
from gate2_round4 import BOOT_DRAWS, BOOT_SEED, TIE
from market import expected_shortfall
from round4_market import BRANCHES, CLOCKS, DIRECTIONS

PARENT_ORDER = ['seed','path','clock','branch']


def resample(frame, rng, draws=BOOT_DRAWS):
    blocks=[]
    offset=0
    for _,rows in frame.groupby('seed',sort=True):
        n=rows.parent.nunique()
        blocks.append(rng.integers(n,size=(draws,n))+offset)
        offset+=n
    return np.concatenate(blocks,axis=1)


def matrix(frame, name):
    counts=frame.groupby('parent',sort=False).size()
    assert counts.nunique()==1
    return frame.sort_values(PARENT_ORDER)[name].to_numpy().reshape(len(counts),counts.iloc[0])


def tail(vector):
    return expected_shortfall(vector.reshape(vector.shape[0],-1), axis=1)


def scenario_estimates(paths):
    rows=[]
    for name,g in paths.groupby('scenario',sort=False):
        rows.append(dict(scenario=name,accounts=len(g),parents=g.parent.nunique(),tail_mass=.05*len(g),
                         parent_equivalent_tail=.05*g.parent.nunique(),es95=expected_shortfall(g.loss.to_numpy()),
                         mean_loss=g.loss.mean(),fees=g.fees.mean(),fills=g.fills.mean(),calls=g.calls.mean()))
    return pd.DataFrame(rows)


def comparison(paths, ref, boot=True):
    keys=['account','parent','scenario','clock','branch','final_spot']
    pd.testing.assert_frame_equal(paths[keys].reset_index(drop=True),ref[keys].reset_index(drop=True))
    a,b=scenario_estimates(paths),scenario_estimates(ref)
    result=dict(delta=a.es95.mean()-b.es95.mean(),es95=a.es95.mean(),reference_es95=b.es95.mean(),
                fee_delta=a.fees.mean()-b.fees.mean(),call_delta=a.calls.mean()-b.calls.mean(),
                fees=a.fees.mean(),calls=a.calls.mean(),fills=a.fills.mean())
    if boot:
        rng=np.random.default_rng(BOOT_SEED)
        by_family, paired={},[]
        for scenario in SCENARIOS:
            original=ref[ref.scenario==scenario]
            alternative=paths[paths.scenario==scenario]
            family=original.family.iloc[0]
            if family not in by_family:
                by_family[family]=resample(original,rng)
            idx=by_family[family]
            paired.append(tail(matrix(alternative,'loss')[idx])-tail(matrix(original,'loss')[idx]))
        lo,hi=np.quantile(np.mean(paired,axis=0),[.025,.975])
        result.update(low=float(lo),high=float(hi))
    return result


def clock_comparison(policies):
    rng=np.random.default_rng(BOOT_SEED+1)
    tables,changes,estimates={},[],[]
    ref=policies['original']
    for direction in DIRECTIONS:
        dd=ref[(ref.direction==direction)&(ref.clock=='between')&(ref.branch=='persistent')]
        idx=resample(dd,rng)
        for branch in BRANCHES:
            gap={}
            for clock in CLOCKS:
                filt=lambda x: x[(x.direction==direction)&(x.branch==branch)&(x.clock==clock)]
                result={}
                for name,paths in policies.items():
                    frame=filt(paths)
                    loss=matrix(frame,'loss')
                    es=expected_shortfall(loss.ravel())
                    result[name]=(es,tail(loss[idx]))
                    estimates.append(dict(policy=name,direction=direction,branch=branch,clock=clock,
                                          paths=len(frame),parents=frame.parent.nunique(),tail_mass=.05*len(frame),
                                          es95=es,fees=frame.fees.mean(),calls=frame.calls.mean(),
                                          filled=int(frame.filled_during_shock.sum()),
                                          fill_fraction=frame.filled_during_shock.mean()))
                for name in ('scheduled','A'):
                    point=result[name][0]-result['original'][0]
                    samples=result[name][1]-result['original'][1]
                    gap[clock,name]=point,samples
                    lo,hi=np.quantile(samples,[.025,.975])
                    changes.append(dict(direction=direction,branch=branch,comparison=name,clock=clock,
                                        delta=point,low=lo,high=hi,parents=len(dd),tail_mass=.05*len(dd)))
            for name in ('scheduled','A'):
                d0,v0=gap['between',name]
                d1,v1=gap['spans',name]
                tables[direction,branch,name]=d1-d0,v1-v0,d0,v0,d1,v1
                lo,hi=np.quantile(v1-v0,[.025,.975])
                changes.append(dict(direction=direction,branch=branch,comparison=name,clock='spans minus between',
                                    delta=d1-d0,low=lo,high=hi,parents=len(dd),tail_mass=.05*len(dd)))
    for branch_set,label in [(('persistent',),'persistent both directions'),
                             (('half','full'),'reversal depths and directions'),
                             (('full',),'full reversals both directions')]:
        for name in ('scheduled','A'):
            group=[tables[d,b,name] for d in DIRECTIONS for b in branch_set]
            for clock,i in [('spans minus between',0),('between',2),('spans',4)]:
                point=np.mean([p[i] for p in group])
                draws=np.mean([p[i+1] for p in group],axis=0)
                lo,hi=np.quantile(draws,[.025,.975])
                changes.append(dict(direction='equal mean',branch=label,comparison=name,clock=clock,
                                    delta=point,low=lo,high=hi,parents=2*len(dd),tail_mass=.05*len(dd)))
    return pd.DataFrame(estimates),pd.DataFrame(changes)


def action_groups(rows):
    rng=np.random.default_rng(BOOT_SEED+2)
    records=[]
    specifications=[['direction','side','clock','branch'],['direction','clock','branch'],['branch']]
    for group_keys in specifications:
        for key,g in rows.groupby(group_keys,sort=True):
            if not isinstance(key,tuple):
                key=(key,)
            summary=dict(zip(group_keys,key))
            groups=[g[g.seed==seed] for seed in sorted(g.seed.unique())]
            sums,decision_sums,count=np.zeros((3,BOOT_DRAWS))
            for block in groups:
                totals=(block.groupby('parent').agg(realized=('loss_wait_minus_trade','sum'),
                                                    decision=('expiry_benefit','sum'),
                                                    n=('state_num','size')).to_numpy())
                subs=rng.integers(len(totals),size=(BOOT_DRAWS,len(totals)))
                pair=totals[subs].sum(axis=1)
                sums+=pair[:,0]
                decision_sums+=pair[:,1]
                count+=pair[:,2]
            low,high=np.quantile(sums/count,[.025,.975])
            decision_low,decision_high=np.quantile(decision_sums/count,[.025,.975])
            records.append(dict(**summary,group=' + '.join(group_keys),n=len(g),parents=g.parent.nunique(),
                          decision_states=g.state_num.nunique(),
                          average_realized_benefit=g.loss_wait_minus_trade.mean(),low=low,high=high,
                          decision_time_es95_benefit=g.expiry_benefit.mean(),
                          decision_time_low=decision_low,decision_time_high=decision_high,
                          positive_realized=(g.loss_wait_minus_trade>TIE).sum(),
                          fee_benefit_initial=g.fee_benefit_initial.mean(),
                          fee_benefit_later=g.fee_benefit_later.mean(),
                          trading_gain_initial=g.trading_gain_initial.mean(),
                          trading_gain_later=g.trading_gain_later.mean()))
    return pd.DataFrame(records)


def local_stats(rows,paths,contract,name):
    acting=rows[rows.called].copy()
    hold,trade=local_reference(acting,contract,1024)
    acting['one_hour_benefit']=hold-trade
    summary=[]
    for scenario in ('all','gradual_fall','rally_reversal','selloff_recovery'):
        g=acting if scenario=='all' else acting[acting.scenario==scenario]
        denom=len(paths) if scenario=='all' else paths.scenario.eq(scenario).sum()
        for tol in (0.,TIE,.005):
            missed=~g.approved & (g.one_hour_benefit>tol)
            harmful=g.approved & (g.one_hour_benefit<-tol)
            account=g.account.to_numpy()
            streak=missed.groupby([account,(~missed).groupby(account).cumsum()]).cumsum()
            longest=streak.groupby(account).max()
            summary.append(dict(policy=name,scenario=scenario,tolerance=tol,proposals=len(g),
                 beneficial=int((g.one_hour_benefit>tol).sum()),missed=int(missed.sum()),
                 harmful_opportunities=int((g.one_hour_benefit<-tol).sum()),harmful_approvals=int(harmful.sum()),
                 accounts=int(denom),streak3=int((longest>=3).sum()),longest=int(longest.max()),
                 error_per_proposal=(g.loc[missed,'one_hour_benefit'].sum()-g.loc[harmful,'one_hour_benefit'].sum())/len(g),
                 buys=int(g.filled_qty.gt(0).sum()),sells=int(g.filled_qty.lt(0).sum()),
                 severe_proposals=int(g.forced.sum()),severe_fills=int((g.forced&g.filled_qty.ne(0)).sum())))
    return summary
