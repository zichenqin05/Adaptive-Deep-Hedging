"""Audit the exported Round 5 results and write figures and the handoff."""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gate2_round3 import digest, save_json
from gate2_round5 import LAWS, read_json
from round5_precision import read_csv

COLORS={'original':'#344c5e','scheduled':'#817365','Diffusion':'#216579','Branch':'#b35233'}


def link(log,path,title):
    return f'[{title}]({Path(os.path.relpath(path,log.parent)).as_posix()})'


def precision_figure(points, phase, graph):
    g=points[points.kind.eq('repeatability')&points.phase.eq(phase)]
    labels=g[['left','right']].drop_duplicates().itertuples(index=False,name=None)
    fig,axes=plt.subplots(2,3,figsize=(11,6.7),layout='constrained',sharex=True,sharey=True)
    limits=max(.02,float(g[['score_left','score_right']].abs().max().max())*1.16)
    for column,(a,b) in enumerate(labels):
        for row,law in enumerate(LAWS):
            p=g[g.law.eq(law)&g.left.eq(a)&g.right.eq(b)]
            ax=axes[row,column]
            agree=~p.flip & ~p.near_left & ~p.near_right
            tie=p.near_left|p.near_right
            ax.scatter(p.score_left[agree],p.score_right[agree],s=15,color='#4192a1',alpha=.72)
            ax.scatter(p.score_left[tie],p.score_right[tie],s=18,facecolors='none',edgecolors='#696f76')
            ax.scatter(p.score_left[p.flip],p.score_right[p.flip],s=35,marker='x',color='#b54235')
            ax.scatter(p.score_left[p.material_flip],p.score_right[p.material_flip],s=54,
                       marker='s',facecolors='none',edgecolors='#b54235')
            ax.axhline(0,color='#adb2b4',lw=.6)
            ax.axvline(0,color='#adb2b4',lw=.6)
            ax.plot([-limits,limits],[-limits,limits],ls='--',color='#a1a9af',lw=.8)
            ax.set_xscale('symlog',linthresh=.001)
            ax.set_yscale('symlog',linthresh=.001)
            ticks=[x for x in (-10.,-.01,0.,.01,10.) if abs(x)<=limits]
            ax.set_xticks(ticks,[f'{x:g}' for x in ticks])
            ax.set_yticks(ticks,[f'{x:g}' for x in ticks])
            ax.set(xlim=(-limits,limits),ylim=(-limits,limits),
                   title=f'{law} · {a} / {b}\n{p.flip.sum()}/80 flips, {p.material_flip.sum()} material')
            if row==1:
                ax.set(xlabel=f'{a} score')
            if column==0:
                ax.set(ylabel='Second run score')
    fig.suptitle('Expiry labels across independent continuation draws\nRings mark near ties, crosses mark flips, squares mark material flips')
    fig.savefig(graph/'repeatability.png',dpi=150)
    plt.close(fig)


def risk_figure(frame,graph):
    shown=frame[~frame.policy.eq('original')].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(8.8,3.8),layout='constrained')
    for i,r in shown.iterrows():
        color=COLORS[r.policy]
        y=len(shown)-1-i
        ax.plot([r.low,r.high],[y,y],lw=2,color=color)
        ax.scatter(r.delta,y,s=55,color=color)
    ax.axvline(0,color='#6a747b',ls='--')
    ax.set(yticks=np.arange(len(shown))[::-1],
           yticklabels=[f'{r.policy.title()} minus {r.benchmark.title()}' for r in shown.itertuples()],
           xlabel='Change in mean scenario ES95 (currency per option)',title='Round 5 paired final risk')
    ax.grid(axis='x',alpha=.2)
    fig.savefig(graph/'terminal_risk.png',dpi=150)
    plt.close(fig)


def alert_figure(frame,graph):
    fig,axes=plt.subplots(2,1,figsize=(9.0,5.7),layout='constrained',sharex=True)
    ref=frame[frame.variant.eq('original')].sort_values('minute')
    shock=int(ref.shock_minute.iloc[0])
    axes[0].plot(ref.minute,ref.spot,color='#455063')
    axes[0].set(ylabel='Quote',title='First planned 30% up shock spanning a scheduled check')
    for policy,g in frame.groupby('variant',sort=False):
        g=g.sort_values('minute')
        color=COLORS[policy]
        axes[1].step(g.minute,g.filled_position,where='post',color=color,label=policy)
        called=g[g.called]
        axes[1].scatter(called.minute,called.actual_target,marker='D',facecolors='none',edgecolors=color,s=26)
        filled=g[g.filled_qty.ne(0)]
        axes[1].scatter(filled.minute,filled.filled_position,color=color,marker='x',s=42)
    axes[1].set(ylabel='Shares per option',xlabel='Minute since open')
    axes[1].legend(ncols=2,frameon=False)
    for ax in axes:
        ax.axvline(shock,color='#7a8491',ls=':')
        ax.grid(axis='y',alpha=.15)
    fig.savefig(graph/'alert_trace.png',dpi=150)
    plt.close(fig)


def independent_terminal(out,manifest,summary):
    for policy in summary.policy.unique():
        f=read_csv(out/'final'/f'paths_{policy}.csv')
        ledger=read_csv(out/'final'/f'decisions_{policy}.csv.gz')
        fee=ledger.filled_qty.abs()*ledger.spot*manifest['dh_contract']['fee_rate']
        np.testing.assert_allclose(fee,ledger.paid_fee,rtol=0,atol=1e-12)
        np.testing.assert_allclose(fee.groupby(ledger.account).sum().reindex(f.account),f.fees,rtol=0,atol=1e-10)
        for sc,g in f.groupby('scenario'):
            ordered=sorted(g.loss,reverse=True)
            mass=.05*len(ordered)
            whole=int(mass)
            es=(sum(ordered[:whole])+(mass-whole)*ordered[whole])/mass
            expected=summary[summary.policy.eq(policy)&summary.scenario.eq(sc)].iloc[0]
            assert g.parent.nunique()>=112 and len(g)==expected.accounts
            np.testing.assert_allclose([es,g.fees.mean()],[expected.es95,expected.fees],rtol=0,atol=1e-10)


def report(out,graph,log):
    locked=read_json(out/'budget.json')
    manifest=read_json(out/'manifest.json')
    if locked['manifest_sha256']!=digest(out/'manifest.json'):
        raise ValueError('The locked manifest changed')
    phase=locked['final_phase']
    precision=read_csv(out/'precision_comparisons.csv')
    flags=read_csv(out/'precision_flags.csv')
    graph.mkdir(exist_ok=True,parents=True)
    precision_figure(flags,phase,graph)
    if not locked['precision_pass']:
        failed=flags[flags.phase.eq(phase)&flags.kind.eq('repeatability')&flags.flip].copy()
        failed.assign(absolute_difference=failed.signed_difference.abs()).sort_values(
            ['material_flip','absolute_difference'],ascending=False).to_csv(out/'failed_states.csv',index=False)
        save_json(out/'deployment.json',dict(candidate=None,promote=False,active='original',
                 final_ledgers_audited=False,reason='Both laws did not jointly pass the precision gate.'))
    decision=read_json(out/'deployment.json')
    parts=['# Round 5 · Train Gate 2 on the cost of trading now versus waiting\n']
    budget=locked['selected']
    if budget:
        parts.append(f'**Selected draw budget {budget:,}.** Both laws met all three precision comparisons on 80 distinct parents.')
    else:
        parts.append('**Selected draw budget none.** The preregistered fallback did not qualify both laws.')
    action='Replace' if decision['promote'] else 'Keep'
    parts.append(f'**{action} Gate 2.** Active policy is {decision["active"]}. The original cutoff is 0.50.')
    parts.append('## Repeatability\n\n| Phase | Law | Comparison | Flips / 80 | Material flips / 80 | Material rate 95% interval | Pass |\n| --- | --- | --- | ---: | ---: | ---: | --- |')
    for row in precision[precision.stratum.eq('all')&precision.kind.eq('repeatability')].itertuples():
        parts[-1]+=f'\n| {row.phase} | {row.law} | {row.left} / {row.right} | {row.flips}/80 | {row.material_flips}/80 | [{row.material_low:.1%}, {row.material_high:.1%}] | {row.passes} |'
    src=lambda name,title: link(log,out/name,title)
    figure=lambda name,title: link(log,graph/name,title)
    z=precision[precision.kind.eq('weight sensitivity')&precision.law.eq('Branch')&precision.stratum.eq('all')]
    sensitivity='. '.join(f'{r.left} had {r.flips} flips, including {r.material_flips} material' for r in
                          z.drop_duplicates('left').itertuples())
    worst=precision[precision.phase.eq(phase)&precision.kind.eq('repeatability')&precision.stratum.eq('all')].sort_values(
        ['material_flips','flips'],ascending=False).iloc[0]
    parts.append(f'The alternate reversal probabilities changed decisions on the same Branch draws. {sensitivity}. '
                 f'{src("precision_comparisons.csv","Counts, subgroups and parent intervals")} · {src("precision_flags.csv","Signed per-state differences and flags")}')
    parts.append(f'Points compare signed benefits on the two axes. The largest material count in the plotted phase is '
                 f'{int(worst.material_flips)} of 80 for {worst.law} ({worst.left} versus {worst.right}). '
                 'The higher-draw reference also has sampling error. '
                 +figure('repeatability.png','Repeatability plot')+' · '+src('precision_flags.csv','Source table'))
    if not budget:
        f=read_csv(out/'failed_states.csv')
        material=f[f.material_flip]
        misses=material if len(material) else f
        locations=', '.join(f'{name} {int(n)}' for name,n in misses.stratum.value_counts().items())
        worst_state=misses.iloc[0]
        parts.append(f'Expiry fitting stopped after the statistical screen. The fallback flip records span {locations}. '
                     f'The largest disagreement was on {worst_state.state_id} ({worst_state.stratum}), where the '
                     f'{worst_state.law} score moved from {worst_state.score_left:+.4f} to {worst_state.score_right:+.4f}. '
                     'Repeated comparisons can refer to the same parent. '+src('failed_states.csv','Failed state IDs and signed scores'))
    else:
        summary=read_csv(out/'terminal_scenarios.csv')
        independent_terminal(out,manifest,summary)
        result=read_csv(out/'terminal_comparisons.csv')
        risk_figure(result,graph)
        alert=read_csv(out/'alert_trace.csv')
        alert_figure(alert,graph)
        options=read_json(out/'selection.json')
        direct=result[result.benchmark.eq('Diffusion')].iloc[0]
        train=read_json(out/'training_targets.json')
        original=result[result.policy.eq('original')].iloc[0]
        parts.append(f'## Account outcome\n\nThe original finished at {original.es95:.3f} mean scenario ES95. '
                     f'Training decisions differed between laws on {train["changed"]}/{train["states"]} shared states. '
                     f'Branch used cutoff {options["cutoffs"]["Branch"]:.3f} and Diffusion used {options["cutoffs"]["Diffusion"]:.3f}. '
                     f'Branch minus Diffusion was {direct.delta:+.3f} [{direct.low:+.3f}, {direct.high:+.3f}], '
                     f'with fee change {direct.fee_delta:+.4f} and DH-call change {direct.call_delta:+.2f} per path.')
        for r in result[(result.benchmark.eq('original'))&~result.policy.eq('original')].itertuples():
            parts.append(f'{r.policy} versus the original changed ES95 by {r.delta:+.3f} [{r.low:+.3f}, {r.high:+.3f}], '
                         f'fees by {r.fee_delta:+.4f}, and DH calls by {r.call_delta:+.2f} per path.')
        parts.append('The risk chart uses paired 95% intervals and zero for equal risk. '
                     f'The {direct.delta:+.3f} comparison averages ten scenario tail estimates under the locked simulator. '
                     +figure('terminal_risk.png','Terminal risk figure')+' · '+src('terminal_comparisons.csv','Source table'))
        shock=int(alert.shock_minute.iloc[0])
        at=alert[alert.minute.eq(shock)]
        descriptions=[]
        for r in at.itertuples():
            proposal='no proposal' if not r.called else f'{r.actual_target:.4f} target shares'
            descriptions.append(f'{r.variant} had {proposal}, '+('approved' if r.approved else 'no approval')+
                                f', fee {r.paid_fee:.4f}, and {r.filled_position:.4f} filled shares')
        parts.append(f'The alert figure follows minute {shock}, when the initial quote was {at.spot.iloc[0]:.2f}. '+
                     '. '.join(descriptions)+'. Diamonds show targets and crosses show later fills. This is one preselected parent. '
                     +figure('alert_trace.png','Alert trace figure')+' · '+src('alert_trace.csv','Source trace'))
        parts.append(src('validation_grid.csv','Threshold sweep')+' · '+src('selection.json','Frozen candidate')+
                     ' · '+src('fit_seed_sensitivity.csv','Individual fit seeds')+' · '+
                     src('own_account_errors.csv','Falls, both reversal directions, severe fills and refusal streaks'))
        parts.append('Fee and scenario tail arithmetic was independently reconstructed from the final ledgers.')
    scores=read_csv(out/'precision_scores.csv')
    plain=scores.merge(read_csv(out/'precision_states.csv')[['state_num','stratum']],on='state_num',validate='many_to_one')
    plain=plain[plain.stratum.str.startswith('ordinary')].pivot(index=['replicate','state_num'],
                                                                 columns='law',values='expiry_benefit')
    np.testing.assert_allclose(plain['Diffusion'],plain['Branch'],rtol=0,atol=1e-9)
    parts.append(f'Both laws matched on all {len(plain)} untriggered state-replicate comparisons. The read-back '
                 f'audit independently reconstructed {locked["estimates_audited"]} state-law-replicate scores '
                 'from the weighted losses, along with each initial fee.')
    timing=read_json(out/'timing.json')
    peak=timing.get('peak_working_set_bytes')
    peak_note=f' The process peak working set at that point was {peak/2**20:.1f} MiB.' if peak is not None else ''
    parts.append('## Reproduction\n\nFrom the experiment directory in the project Python environment, run '
                 '`python -B src/gate2_round5.py smoke` and '
                 '`python -B -u src/gate2_round5.py run --original <verified-checkpoint>`. '
                 'Stages can also be run separately in order as prepare, precision, validate, final, and report. '
                 'Use new output, graph and log paths for a fresh repeat. '
                 f'The timing batch used {timing["states"]} states and {timing["draws_per_state"]} draws in '
                 f'{timing["seconds"]:.2f} seconds, with {timing["resident_bytes"]/2**20:.1f} MiB resident at the end and '
                 f'{timing["workers"]} worker slots for the formal jobs.'+peak_note+' '
                 +src('manifest.json','Locked protocol and hashes')+' · '+src('precision_cells.csv','Counts, probabilities and draw weights')+
                 ' · '+src('precision_draws','Paired per-draw losses and ledgers'))
    if not budget:
        parts.append('**Next action.** In `round3_labels.simulate`, test pairing every Brownian innovation path '
                     'with its negative. Pair inside each depth-delay cell for Branch and across the entire sample '
                     'for Diffusion. Preserve cell probabilities and pair both actions on every path. '
                     'Require a fresh independent 80-state panel to pass the same 8 total and 4 material flip limits.')
    elif not decision['promote']:
        parts.append('**Next action.** Inspect the saved severe-event alert orders and predeclare one repeat on the shock subgroup with the largest adverse paired terminal gap.')
    else:
        parts.append('**Next action.** Freeze the passing ensemble and cutoff and reproduce the acceptance result on a fresh scenario seed block.')
    log.write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
