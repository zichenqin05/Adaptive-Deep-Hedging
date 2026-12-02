"""Reconcile exported accounts and summarize Round 3 with paired path intervals."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from diagnostic_market import FAMILIES, SCENARIOS
from diagnostic_models import arrays
from diagnostic_replay import audit, local_reference
from gate2_round3 import ARMS, CALL_LIMIT, FEE_LIMIT, FIT_SEEDS, SPLITS, TIE, repair_for, save_csv, save_json
from market import expected_shortfall

POLICIES = ('original', 'scheduled', *ARMS)
KEY = ['scenario', 'seed', 'path']
COLORS = ['#296880','#b25436']
DRAWS = 3000
BOOTSTRAP_SEED = 8601
CONTRASTS = {'B−A': {'B':1,'A':-1}, 'D−C': {'D':1,'C':-1},
             'C−A': {'C':1,'A':-1}, 'D−B': {'D':1,'B':-1},
             'D−C−B+A': {'D':1,'C':-1,'B':-1,'A':1},
             **{f'{arm}−original':{arm:1,'original':-1} for arm in ARMS},
             'scheduled−original':{'scheduled':1,'original':-1}}


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def paired(out, paths, choice):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    names = ['es95','fees','fills','calls','mean_loss']
    estimates, samples = {}, {}
    table = []
    family_indices = {}
    for scenario, family in zip(SCENARIOS,FAMILIES):
        ref = paths['original'].query('scenario == @scenario').sort_values(['seed','path'])
        n = len(ref)
        if family not in family_indices:
            blocks = []
            offset = 0
            for _, block in ref.groupby('seed',sort=True):
                k = len(block)
                blocks.append(rng.integers(0,k,size=(DRAWS,k)) + offset)
                offset += k
            family_indices[family] = np.concatenate(blocks,axis=1)
        idx = family_indices[family]
        for policy in POLICIES:
            data = paths[policy].query('scenario == @scenario').sort_values(['seed','path'])
            np.testing.assert_array_equal(data[['seed','path','final_spot']],ref[['seed','path','final_spot']])
            matrix = np.column_stack([data.loss,data.fees,data.fills,data.calls,data.loss])
            val = matrix.mean(axis=0)
            val[0] = expected_shortfall(matrix[:,0])
            sampled = matrix[idx]
            boot = sampled.mean(axis=1)
            boot[:,0] = expected_shortfall(sampled[:,:,0])
            estimates[scenario,policy], samples[scenario,policy] = val, boot
            table.append(dict(scenario=scenario,policy=policy,n=n,tail_mass=0.05*n,
                              **dict(zip(names,val))))
    pooled = 'equal_scenario_mean'
    for policy in POLICIES:
        val = np.mean([estimates[s,policy] for s in SCENARIOS],axis=0)
        estimates[pooled,policy] = val
        samples[pooled,policy] = np.mean([samples[s,policy] for s in SCENARIOS],axis=0)
        table.append(dict(scenario=pooled,policy=policy,n=len(paths[policy]),tail_mass=np.nan,**dict(zip(names,val))))
    save_csv(pd.DataFrame(table),out/'terminal_summary.csv')
    differences = []
    for sc in (*SCENARIOS,pooled):
        for contrast, weights in CONTRASTS.items():
            value = sum(w * estimates[sc,p] for p,w in weights.items())
            draws = sum(w * samples[sc,p] for p,w in weights.items())
            lo,hi = np.quantile(draws,[0.025,0.975],axis=0)
            for name,d,l,h in zip(names,value,lo,hi):
                differences.append(dict(scenario=sc,contrast=contrast,metric=name,delta=d,low=l,high=h))
    results = pd.DataFrame(differences)
    save_csv(results,out/'contrasts.csv')
    challenger = choice['challenger']
    decision = dict(challenger=challenger, promote=False, noninferior=False)
    if challenger:
        comparison = challenger + '−original'
        eligible = results.query('scenario==@pooled and contrast==@comparison').set_index('metric')
        es, fee, calls = eligible.loc['es95'], eligible.loc['fees','delta'], eligible.loc['calls','delta']
        costs_ok = fee<=FEE_LIMIT and calls<=CALL_LIMIT
        decision.update(es_delta=es.delta, low=es.low, high=es.high, fee_delta=fee, calls_delta=calls,
                        promote=bool(es.high<0 and costs_ok), noninferior=bool(es.high<=0.10 and costs_ok))
    save_json(out/'adoption.json',decision)
    return results, decision


def own_stats(frame, paths, tag):
    output = []
    for tol in (0., TIE, .005):
        records = frame.copy()
        records['missed'] = ~records.approved & (records.benefit > tol)
        records['harmful'] = records.approved & (records.benefit < -tol)
        streaks = []
        for _, group in records.groupby(KEY,sort=False):
            error = group.missed
            streaks.append(error.groupby((~error).cumsum()).cumsum().to_numpy())
        # Replay rows are time-major, so map streaks back by the original row index.
        for (_,group),streak in zip(records.groupby(KEY,sort=False),streaks):
            records.loc[group.index,'streak'] = streak
        if tol==TIE:
            frame['material_streak'] = records.streak.astype(int)
        for sc in (*SCENARIOS,'all'):
            sub = records if sc=='all' else records[records.scenario==sc]
            p = paths if sc=='all' else paths[paths.scenario==sc]
            maxima = sub.groupby(KEY).streak.max()
            missed = sub[sub.missed]
            harmed = sub[sub.harmful]
            output.append(dict(policy=tag,scenario=sc,tolerance=tol,proposals=len(sub),paths=len(p),
                 beneficial=int((sub.benefit>tol).sum()),harmful_opportunities=int((sub.benefit<-tol).sum()),
                 declined=len(missed),harmful_approvals=len(harmed),longest_streak=int(sub.streak.max()),
                 paths_with_streak3=int((maxima>=3).sum()),fraction_streak3=(maxima>=3).sum()/len(p),
                 max_missed_benefit=missed.benefit.max(),median_missed_benefit=missed.benefit.median(),
                 median_harm=-harmed.benefit.median(), buys=int((sub.filled_qty>0).sum()),
                 sells=int((sub.filled_qty<0).sum()),severe_reviews=int(sub.forced.sum()),
                 severe_fills=int((sub.forced & sub.filled_qty.ne(0)).sum()),
                 local_error_per_proposal=(missed.benefit.sum()-harmed.benefit.sum())/len(sub)))
    return output


def fixed_states(out, original, choice):
    x, extra = arrays(original)
    scopes = [*SCENARIOS,'all']
    records = []
    for policy in ('original',*ARMS):
        if policy=='original':
            score = original.gate2_score.to_numpy()
            approve = original.approved.to_numpy()
        else:
            threshold = choice['arms'][policy]['threshold']
            score = repair_for(out,policy,threshold).score(x,extra)
            approve = score>=threshold
        original[f'score_{policy}'] = score
        original[f'approve_{policy}'] = approve
        for name in scopes:
            scope = np.ones(len(original),bool) if name=='all' else original.scenario.eq(name)
            benefit = original.benefit.to_numpy()[scope]
            yes = approve[scope]
            miss = ~yes & (benefit>TIE)
            harm = yes & (benefit<-TIE)
            records.append(dict(policy=policy,scenario=name,proposals=len(benefit),
                        beneficial=(benefit>TIE).sum(),harmful_opportunities=(benefit<-TIE).sum(),
                        missed=miss.sum(),harmful_approvals=harm.sum(),median_missed=np.median(benefit[miss]) if miss.any() else np.nan,
                        local_error_per_proposal=(benefit[miss].sum()-benefit[harm].sum())/len(benefit)))
    save_csv(pd.DataFrame(records),out/'fixed_state_stats.csv')
    save_csv(original[KEY+['day','minute','benefit'] + [f'{field}_{p}' for p in ('original',*ARMS)
             for field in ('score','approve')]],out/'fixed_state_scores.csv.gz')


def plot_contrasts(graph, data):
    subset = data.query("scenario=='equal_scenario_mean' and metric=='es95'").set_index('contrast')
    contrasts = ['B−A','D−C','C−A','D−B']
    labels = ['Practice data · one-hour label (B−A)','Practice data · expiry label (D−C)',
              'Expiry label · original states (C−A)','Expiry label · mixed states (D−B)']
    fig,ax = plt.subplots(figsize=(8.6,3.7),layout='constrained')
    for y,label in zip(range(3,-1,-1),contrasts):
        d,l,h = subset.loc[label,['delta','low','high']]
        ax.plot([l,h],[y,y],lw=2,color=COLORS[y//2],solid_capstyle='round')
        ax.scatter(d,y,s=58,color=COLORS[y//2],zorder=3)
    ax.axvline(0,color='#68757e',ls='--')
    ax.set(yticks=range(3,-1,-1),yticklabels=labels,ylim=(-.5,3.5),
           xlabel='Change in terminal ES95 (currency per call)',title='Effect of changing the practice data or scoring rule')
    ax.grid(axis='x',alpha=.18)
    fig.savefig(graph/'contrasts.png',dpi=155)
    plt.close(fig)


def plot_streaks(graph, stats):
    fig,axes = plt.subplots(1,2,figsize=(9.8,4.0),layout='constrained',sharey=True)
    for ax, scenario, name, color in zip(axes,['gradual_fall','selloff_recovery'],['Persistent falls','Selloffs followed by recovery'],COLORS):
        g = stats.query('scenario==@scenario and tolerance==@TIE').set_index('policy').loc[list(POLICIES)]
        ys = np.arange(len(g))[::-1]
        ax.barh(ys,100*g.fraction_streak3,color=color,height=.55)
        for y,(_,row) in zip(ys,g.iterrows()):
            ax.text(100*row.fraction_streak3+0.5,y,f'{row.paths_with_streak3}/{row.paths}',va='center',fontsize=9)
        ax.set(yticks=ys,yticklabels=['Original','Twice daily',*ARMS],xlim=(0,max(14,100*g.fraction_streak3.max()+13)),
               xlabel='Paths with a streak of 3+ (%)',title=name)
        ax.grid(axis='x',alpha=.18)
    fig.suptitle('Repeated refusals of materially useful trades')
    fig.savefig(graph/'refusal_streaks.png',dpi=155)
    plt.close(fig)


def plot_prefix(graph, timeline, fork):
    fig, axes = plt.subplots(3,2,figsize=(10.6,6.9),layout='constrained',
                             sharey='row',sharex=True,gridspec_kw={'height_ratios':[1,1.4,.65]})
    for i,(scenario,g) in enumerate(timeline.groupby('scenario',sort=False)):
        quote,shares,orders = axes[:,i]
        g = g.sort_values('minute')
        yes,gated = g[g.approved],g[g.called & ~g.approved]
        quote.plot(g.minute,g.spot,color=COLORS[0])
        quote.set(title='Rally continues' if scenario=='intraday_up' else 'Rally reverses')
        shares.step(g.minute,g.filled_position,where='post',color=COLORS[0],label='Filled shares')
        r = g[g.called]
        shares.scatter(r.minute,r.actual_target,marker='D',s=24,facecolors='none',edgecolors=COLORS[1],label='DH target')
        orders.scatter(yes.minute,np.ones(len(yes)),color=COLORS[0],marker='o',s=24)
        orders.scatter(gated.minute,np.zeros(len(gated)),color=COLORS[1],marker='x',s=24)
        orders.set(yticks=[0,1],yticklabels=['Decline','Approve'],ylim=(-.4,1.4),xlabel='Minute since open')
        for ax in axes[:,i]:
            ax.axvline(fork,ls='--',color='#737e85',alpha=.8)
            ax.grid(axis='y',alpha=.16)
    axes[0,0].set(ylabel='Price (currency)')
    axes[1,0].set(ylabel='Shares per call')
    axes[1,0].legend(loc='best',fontsize=8)
    fig.suptitle('Frozen original Gate 2 on two paths with the same intraday rally')
    fig.savefig(graph/'shared_prefix.png',dpi=155)
    plt.close(fig)


def report(out, graph, dh, base):
    choice = json.loads((out/'selection.json').read_text(encoding='utf-8'))
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    folder = out/'heldout'
    paths = {p:read(folder/f'paths_{p}.csv') for p in POLICIES}
    differences, decision = paired(out,paths,choice)
    stats, worst, example = [],[],None
    fit = []
    for arm in ARMS:
        for seed in FIT_SEEDS:
            frame = read(folder/f'fit_{arm}_{seed}.csv')
            for sc,g in frame.groupby('scenario'):
                fit.append(dict(arm=arm,fit_seed=seed,scenario=sc,es95=expected_shortfall(g.loss.to_numpy()),
                                fees=g.fees.mean(),calls=g.calls.mean(),fills=g.fills.mean()))
    save_csv(pd.DataFrame(fit),out/'fit_seed_variation.csv')
    for policy in POLICIES:
        rows = read(folder/f'decisions_{policy}.csv.gz')
        assert not rows.duplicated(KEY+['day','minute']).any()
        audit(rows,paths[policy],dh.contract)
        threshold = choice['arms'][policy]['threshold'] if policy in ARMS else 0.5
        np.testing.assert_array_equal(rows.loc[rows.called,'approved'],
                                      rows.loc[rows.called,'gate2_score']>=threshold)
        if policy=='original':
            timeline = rows.loc[rows.sample_timeline].copy()
            info = paths[policy].query("scenario=='rally_reversal' and seed==8301 and path==0").iloc[0]
            fork = int(info.shock_minute+info.delay)
            ids = ['minute','spot','called','approved','filled_qty','filled_position','cash_after']
            g1 = timeline.query("scenario=='intraday_up' and minute<@fork")[ids].to_numpy(dtype=float)
            g2 = timeline.query("scenario=='rally_reversal' and minute<@fork")[ids].to_numpy(dtype=float)
            np.testing.assert_allclose(g1,g2,atol=1e-9,rtol=0)
            save_csv(timeline,out/'shared_prefix.csv')
        acting = rows.loc[rows.called].copy()
        h,t = local_reference(acting,dh.contract,1024)
        acting['hold_risk'], acting['trade_risk'], acting['benefit'] = h,t,h-t
        stats += own_stats(acting,paths[policy],policy)
        worst.append(acting[(~acting.approved)&(acting.benefit>TIE)].nlargest(10,'benefit'))
        if policy=='original':
            fixed_states(out,acting,choice)
        if policy==(choice['challenger'] or 'A'):
            group = acting.query("scenario=='gradual_fall'").merge(paths[policy][KEY+['event_day']],on=KEY)
            for _, span in group[group.day==group.event_day].groupby(KEY):
                entries = span.sort_values('minute')
                valid = entries.loc[~entries.approved & (entries.benefit<=0) & (entries.proposed_change<0)]
                if len(valid):
                    later = entries[(entries.minute>valid.iloc[0].minute)&(entries.benefit>TIE)&(entries.proposed_change<0)]
                    if len(later):
                        example = entries[entries.minute.between(valid.iloc[0].minute,later.iloc[0].minute)]
                        break
        save_csv(acting[KEY+['day','minute','hold_risk','trade_risk','benefit','material_streak']],
                 folder/f'local_reference_{policy}.csv.gz')
        print(f'Validated saved {policy} ledger and labeled {len(acting)} actual proposals',flush=True)
    if example is not None:
        save_csv(example,out/'refusal_example.csv')
    save_csv(pd.concat(worst),out/'largest_missed_opportunities.csv')
    stats = pd.DataFrame(stats)
    save_csv(stats,out/'own_account_stats.csv')
    precision = read(out/'label_precision.csv')
    for label in ('hour','expiry'):
        a,b = (precision[f'{label}_benefit_{s}'] for s in ('base','repeat'))
        precision[f'{label}_sign_change'] = (a>0)!=(b>0)
        precision[f'{label}_near_tie_base'] = abs(a)<=TIE
        precision[f'{label}_near_tie_repeat'] = abs(b)<=TIE
    save_csv(precision,out/'label_precision_signs.csv')
    states = read(out/'states.csv')
    members = read(out/'arm_states.csv')
    assert states.state_id.is_unique and states.state_num.is_unique
    assert members.groupby('arm').size().eq(manifest['train_states_per_arm']).all()
    for first,second in [('A','C'),('B','D')]:
        assert members.loc[members.arm==first,'state_id'].tolist()==members.loc[members.arm==second,'state_id'].tolist()
    membership = read(out/'split_membership.csv')
    assert membership.groupby(['family','seed','path']).split.nunique().max()==1
    assert set(membership.seed).isdisjoint({6101,6102,6103,6104})
    coverage = members.query("arm in ['A','B']").merge(states,on=['state_id','state_num'])
    coverage['three_prior_refusals'] = coverage.prior_refusals>=3
    coverage['inventory_mismatch'] = abs(coverage.mismatch)
    table = coverage.groupby(['arm','scenario','expiry_band','review_type','collector']).agg(
        n=('state_num','size'), repeated=('three_prior_refusals','sum'), mean_mismatch=('inventory_mismatch','mean'))
    table.reset_index().to_csv(out/'state_coverage.csv',index=False)
    graph.mkdir(parents=True,exist_ok=True)
    plot_contrasts(graph,differences)
    plot_streaks(graph,stats)
    plot_prefix(graph,timeline,fork)
    save_json(out/'checks.json',dict(historical_reproduction='passed',frozen_checkpoint_hashes='passed',
              state_id_parity='passed in label stage',split_and_market_design='passed in label stage',
              pre_fork_decisions='passed in all replays and selected trace',
              fee_cash_inventory_and_terminal_ledger='passed on re-read of all six held-out policy files',
              bootstrap=dict(seed=BOOTSTRAP_SEED,draws=DRAWS,unit='whole parent paths within seed'),
              causal_features=manifest['features']))
    print(json.dumps(decision,indent=2))
