"""Write reproducible statistics, action accounting and figures from the locked final test."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostic_replay import audit
from gate2_round4 import CALL_LIMIT, FEE_LIMIT, event_snapshots, read, save_csv, save_json
from round4_market import BRANCHES
from round4_stats import action_groups, clock_comparison, comparison, local_stats, scenario_estimates

COLORS=['#236778','#bc563a','#67578c']


def verify_clone_prefix(original, clone):
    cols=['account','day','minute','spot','reason','called','actual_target','approved',
          'holding','filled_qty','cash_before','cash_after']
    def pre(data):
        early=(data.day<data.event_day) | ((data.day==data.event_day)&(data.minute<data.shock_minute))
        return data.loc[(data.clock=='none')|early,cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(pre(original),pre(clone),check_exact=False,rtol=0,atol=1e-12)
    at_original=event_snapshots(original)
    at_clone=event_snapshots(clone)
    keys=['account','spot','holding','cash_before','review_value','mismatch_band','actual_target']
    pd.testing.assert_frame_equal(at_original[keys].reset_index(drop=True),at_clone[keys].reset_index(drop=True),
                                  check_exact=False,rtol=0,atol=1e-12)


def leg(rows, paths, called, prefix):
    data=rows[rows.clock.ne('none')]
    begins=data[(data.day==data.event_day)&(data.minute==data.shock_minute)].set_index('account')
    ends=data[(data.day==data.event_day)&(data.minute==data.fork_minute)].set_index('account')
    intra=data[(data.day==data.event_day)&(data.minute>=data.shock_minute)&(data.minute<data.fork_minute)]
    after=data[(data.day>data.event_day)|((data.day==data.event_day)&(data.minute>=data.shock_minute))]
    early_fees=intra.groupby('account').paid_fee.sum()
    late_fees=after.groupby('account').paid_fee.sum()-early_fees
    selected=paths.merge(called,on=['parent','clock'],validate='many_to_one').set_index('account')
    ids=selected.index
    at_fork=ends.loc[ids,'cash_before']+ends.loc[ids,'holding']*ends.loc[ids,'spot']
    at_start=begins.loc[ids,'cash_before']+begins.loc[ids,'holding']*begins.loc[ids,'spot']
    wing=selected.final_cash+selected.final_position*selected.final_spot
    early=early_fees.loc[ids]
    late=late_fees.loc[ids]
    result=selected[['parent','clock','branch','direction','seed','path','state_num','side']].copy()
    for name,value in dict(loss=selected.loss, wealth_at_start=at_start, wealth_at_fork=at_fork,
                           fees_initial=early, fees_later=late, trading_gains_initial=at_fork-at_start+early,
                           trading_gains_later=wing-at_fork+late, initial_qty=begins.loc[ids,'filled_qty'],
                           initial_fee=begins.loc[ids,'paid_fee']).items():
        result[prefix+'_'+name]=value
    return result.reset_index()


def actions(out, loaded, paths):
    original=loaded['original']
    snapshots=read(out/'shock_snapshots.csv')
    labels=read(out/'decision_time_labels.csv')
    states=snapshots.merge(labels,on='state_num',validate='one_to_one')
    states['side']=np.where(states.proposed_change>0,'buy','sell')
    counts=[]
    for (direction,clock),g in snapshots.groupby(['direction','clock']):
        counts.append(dict(direction=direction,clock=clock,parents=len(g),proposals=int(g.called.sum()),
                           nonzero=int((g.called&g.proposed_change.abs().ge(1e-12)).sum()),
                           original_filled=int(g.filled_qty.ne(0).sum())))
    save_csv(pd.DataFrame(counts),out/'shock_counts.csv')
    called=states[['parent','clock','state_num','side']]
    legs={}
    for action in ('wait','trade'):
        tag=f'clone_{action}'
        r=loaded[tag]
        verify_clone_prefix(original,r)
        legs[action]=leg(r,paths[tag],called,action)
        event_order=r[(r.clock!='none')&(r.day==r.event_day)&(r.minute==r.shock_minute)]
        if action=='wait':
            assert event_order.filled_qty.eq(0).all()
        else:
            proposed=event_order.actual_target-event_order.holding
            assert np.allclose(event_order.loc[event_order.called,'filled_qty'],proposed[event_order.called],atol=1e-12)
    key=list(legs['wait'].columns[:9])
    pair=legs['wait'].merge(legs['trade'],on=key,validate='one_to_one')
    assert len(pair)==3*len(called)
    mask=pair.set_index('account').index
    original_final=paths['original'].set_index('account').loc[mask,'loss']
    at_shock=original[(original.clock!='none')&(original.day==original.event_day)&
                      (original.minute==original.shock_minute)].set_index('account')
    use_trade=at_shock.loc[mask,'approved'].to_numpy()
    np.testing.assert_allclose(np.where(use_trade,pair.trade_loss,pair.wait_loss),original_final.to_numpy(),atol=1e-9)
    np.testing.assert_allclose(pair.trade_wealth_at_start,pair.wait_wealth_at_start,atol=1e-10)
    pair['loss_wait_minus_trade']=pair.wait_loss-pair.trade_loss
    for period in ('initial','later'):
        pair[f'fee_benefit_{period}']=pair[f'wait_fees_{period}']-pair[f'trade_fees_{period}']
        pair[f'trading_gain_{period}']=pair[f'trade_trading_gains_{period}']-pair[f'wait_trading_gains_{period}']
    recomposed=pair[['fee_benefit_initial','fee_benefit_later','trading_gain_initial','trading_gain_later']].sum(axis=1)
    np.testing.assert_allclose(pair.loss_wait_minus_trade,recomposed,atol=1e-10,rtol=0)
    pair=pair.merge(labels,on='state_num',validate='many_to_one')
    save_csv(pair,out/'action_pairs.csv')
    stats=action_groups(pair)
    save_csv(stats,out/'action_groups.csv')
    return stats,pair


def plot_clock(graph,table):
    z=table[table.comparison.eq('scheduled') & table.clock.isin(['between','spans'])]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.0),layout='constrained',sharex=True,sharey=True)
    for ax,direction,name in zip(axes,('up','down'),('Up shock','Down shock')):
        for j,branch in enumerate(BRANCHES):
            rows=z[z.direction.eq(direction)&z.branch.eq(branch)]
            y=2-j
            for offset,clock,color,label in [(0.14,'between',COLORS[0],'Between checks'),
                                             (-0.14,'spans',COLORS[1],'Spans a check')]:
                r=rows[rows.clock==clock].iloc[0]
                ax.plot([r.low,r.high],[y+offset]*2,color=color,lw=2)
                ax.scatter(r.delta,y+offset,s=46,zorder=3,color=color,label=label if j==0 else None)
        ax.axvline(0,color='#6c7479',ls='--')
        ax.set(yticks=[2,1,0],yticklabels=['Persistent','Half reversal','Full reversal'],title=name)
        ax.grid(axis='x',alpha=.18)
    axes[0].legend(loc='lower left',fontsize=8)
    fig.suptitle('Scheduled versus adaptive hedging around an intraday check')
    fig.supxlabel('Twice-daily minus original adaptive terminal ES95 (currency per call)')
    fig.savefig(graph/'clock_comparison.png',dpi=155)
    plt.close(fig)


def plot_actions(graph,table):
    z=table[table.group=='branch'].set_index('branch').loc[list(BRANCHES)]
    fig,ax=plt.subplots(figsize=(8.2,3.4),layout='constrained')
    for i,(name,r) in enumerate(z.iterrows()):
        ax.plot([r.low,r.high],[2-i,2-i],color=COLORS[i],lw=2)
        ax.scatter(r.average_realized_benefit,2-i,color=COLORS[i],s=65,zorder=3)
    ax.axvline(0,color='#6c7479',ls='--')
    ax.set(yticks=[2,1,0],yticklabels=[f'{name.title()} ({z.loc[name,"n"]:.0f} pairs)' for name in BRANCHES],
           xlabel='Mean realized loss if waiting minus loss if trading now (currency per call)',
           title='Through-expiry effect of one immediate order')
    ax.grid(axis='x',alpha=.18)
    fig.savefig(graph/'one_order_effect.png',dpi=155)
    plt.close(fig)


def plot_example(graph,trace):
    fig,axes=plt.subplots(2,3,figsize=(12.5,5.7),layout='constrained',sharey='row',sharex=True)
    for i,branch in enumerate(BRANCHES):
        chunk=trace[trace.branch==branch]
        price,shares=axes[:,i]
        base=chunk[chunk.variant=='clone_wait'].sort_values('minute')
        price.plot(base.minute,base.spot,color='#41505e')
        price.set(title=branch.title())
        for j,tag in enumerate(('clone_wait','clone_trade')):
            r=chunk[chunk.variant==tag].sort_values('minute')
            label=('Wait','Trade now')[j]
            shares.step(r.minute,r.filled_position,where='post',color=COLORS[j],label=label)
            called=r[r.called]
            shares.scatter(called.minute,called.actual_target,marker='D',s=28,facecolors='none',edgecolors=COLORS[j])
            fills=r[r.filled_qty.ne(0)]
            shares.scatter(fills.minute,fills.filled_position,color=COLORS[j],marker='x',s=38)
        for ax in (price,shares):
            ax.axvline(base.fork_minute.iloc[0],ls='--',color='#838b90')
            ax.axvline(base.shock_minute.iloc[0],ls=':',color='#838b90')
            ax.grid(axis='y',alpha=.16)
        shares.set(xlabel='Minute since open')
    axes[0,0].set(ylabel='Quote (currency)')
    axes[1,0].set(ylabel='Shares per call')
    handles,labels=axes[1,0].get_legend_handles_labels()
    axes[1,0].legend(handles,labels,loc='best',fontsize=8)
    fig.suptitle('First 30% up-shock parent spanning a check · diamonds are targets, crosses are fills')
    fig.savefig(graph/'parent_trace.png',dpi=155)
    plt.close(fig)


def report(out,graph,contract):
    graph.mkdir(parents=True,exist_ok=True)
    folder=out/'final'
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    validation=out/'validation'
    control=read(validation/'paths_original.csv')
    current_cutoff=read(validation/'paths_threshold_0.500.csv')
    np.testing.assert_allclose(current_cutoff[['loss','fees','fills','calls']],
                               control[['loss','fees','fills','calls']],rtol=0,atol=1e-12)
    neighbors=[]
    for name in ('threshold','round3_B'):
        for threshold in (.475,.500,.525):
            frame=read(validation/f'paths_{name}_{threshold:.3f}.csv')
            neighbors.append(dict(policy=name,threshold=threshold,**comparison(frame,control)))
    save_csv(pd.DataFrame(neighbors),out/'validation_adjacent_cutoffs.csv')
    names=['original','A','scheduled']+(['candidate'] if selection['candidate'] else [])
    all_names=names+['clone_wait','clone_trade']
    paths={k:read(folder/f'paths_{k}.csv') for k in all_names}
    ledgers={k:read(folder/f'decisions_{k}.csv.gz') for k in all_names}
    local,coincidences=[],[]
    for k in all_names:
        f=ledgers[k]
        assert not f.duplicated(['account','day','minute']).any()
        audit(f,paths[k],contract)
        if k in names:
            local.extend(local_stats(f,paths[k],contract,k))
            same_quote=f[f.eligible & ((f.reason & 8)!=0) & ((f.reason & 7)!=0)]
            for sc,g in same_quote.groupby('scenario'):
                coincidences.append(dict(policy=k,scenario=sc,merged_reviews=len(g),dh_calls=int(g.called.sum()),
                                         fills=int(g.filled_qty.ne(0).sum())))
        events=f[f.clock.ne('none') & f.day.eq(f.event_day) & f.minute.ge(f.shock_minute) &
                 f.minute.lt(f.fork_minute) & f.filled_qty.ne(0)]
        np.testing.assert_array_equal(paths[k].filled_during_shock,paths[k].account.isin(events.account))
        print('Read-back ledger reconciled:',k,flush=True)
    save_csv(pd.DataFrame(local),out/'final_gate_errors.csv')
    save_csv(pd.DataFrame(coincidences),out/'scheduled_alert_coincidences.csv')
    p={k:paths[k] for k in names}
    terminal=pd.concat([scenario_estimates(frame).assign(policy=name) for name,frame in p.items()])
    save_csv(terminal,out/'terminal_scenarios.csv')
    paired=pd.DataFrame([dict(policy=name,**comparison(x,p['original'])) for name,x in p.items()])
    save_csv(paired,out/'terminal_comparisons.csv')
    decision=dict(candidate=selection['candidate'],promote=False)
    if selection['candidate']:
        test=paired[paired.policy=='candidate'].iloc[0]
        decision.update(delta=test.delta,low=test.low,high=test.high,fee_delta=test.fee_delta,call_delta=test.call_delta,
                        promote=bool(test.high<0 and test.fee_delta<=FEE_LIMIT and test.call_delta<=CALL_LIMIT))
    save_json(out/'deployment.json',decision)
    clock,gaps=clock_comparison({k:p[k] for k in ('original','A','scheduled')})
    save_csv(clock,out/'clock_cells.csv')
    save_csv(gaps,out/'clock_contrasts.csv')
    stats,trade_pairs=actions(out,ledgers,paths)
    trace=pd.concat([ledgers[k][ledgers[k].sample_timeline].copy() for k in ('clone_wait','clone_trade')])
    assert len(trace.groupby(['variant','branch']))==6
    save_csv(trace,out/'parent_trace.csv')
    plot_clock(graph,gaps)
    plot_actions(graph,stats)
    plot_example(graph,trace)
    save_json(out/'checks.json',dict(market_design_and_parent_splits='passed before fitting',
         paired_branch_prefix='passed all orders and ledgers before fork in replay',
         action_clone_prefix='matches original before intervention and at pre-order snapshot',
         realized_policy_parity='clone choosing the original action reproduces the original terminal loss',
         action_decomposition='fee and two gains intervals reconcile all realized action pairs',
         rows=int(len(trade_pairs)),ledger_keys_and_fees='passed read-back for all final policies'))
    print(json.dumps(decision,indent=2),flush=True)
