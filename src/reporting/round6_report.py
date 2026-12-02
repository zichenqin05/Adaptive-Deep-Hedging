"""Render the Round 6 tables, figures and reviewer handoff from saved replays."""
from engine.paths import PROJECT_ROOT

import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from diagnostic_market import SCENARIOS
from holdings_round6 import POLICY_NAMES, WEIGHTS, read_csv, read_json
from gate2_round3 import save_csv

SCENARIO_NAMES = {
    'quiet':'Quiet', 'choppy':'Choppy', 'gradual_rise':'Gradual rise', 'gradual_fall':'Gradual fall',
    'gap_up':'Opening gap up', 'gap_down':'Opening gap down', 'intraday_up':'Persistent intraday rise',
    'intraday_down':'Persistent intraday fall', 'rally_reversal':'Rally then reversal',
    'selloff_recovery':'Selloff then recovery',
}
COLORS = {'original':'#3b5062','blend':'#147a7b','delta':'#b75a34'}
MARKERS = {'original':'o','blend':'D','delta':'^'}


def risk_figure(details,graph):
    fig,ax = plt.subplots(figsize=(9,5.5),layout='constrained')
    y = np.arange(len(SCENARIOS))[::-1]
    for policy,offset in zip(WEIGHTS,[.21,0.,-.21]):
        table = details[details.policy.eq(policy)].set_index('scenario')
        ax.scatter(table.loc[list(SCENARIOS),'es95'],y+offset,color=COLORS[policy],s=54,
                   marker=MARKERS[policy],label=POLICY_NAMES[policy],zorder=3)
    ax.set(yticks=y,yticklabels=[SCENARIO_NAMES[s] for s in SCENARIOS],ylim=(-.55,len(y)-.45),
           xlabel='Terminal ES95 after fees (currency per option)')
    fig.suptitle('Tail risk with three proposed holdings')
    ax.set_axisbelow(True)
    ax.grid(axis='both',alpha=.16)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.),ncols=3,frameon=False)
    fig.savefig(graph/'scenario_risk.png',dpi=160,bbox_inches='tight')
    plt.close(fig)


def trace_data(out,manifest):
    account = manifest['trace']['account']
    records = []
    for policy in WEIGHTS:
        rows = read_csv(out/f'decisions_{policy}.csv.gz')
        trace = rows[rows.sample_timeline & rows.account.eq(account)].copy()
        assert trace.variant.eq(policy).all() and trace.branch.eq('full').all()
        records.append(trace.sort_values(['day','minute']))
    keys = ['account','day','minute','spot']
    for trace in records[1:]:
        pd.testing.assert_frame_equal(records[0][keys].reset_index(drop=True),trace[keys].reset_index(drop=True))
    combined = pd.concat(records,ignore_index=True)
    save_csv(combined,out/'shock_trace.csv')
    return combined


def trace_figure(trace,metadata,graph):
    fig,axes = plt.subplots(4,1,figsize=(9.6,7.2),layout='constrained',sharex=True,
                            gridspec_kw={'height_ratios':[1.1,1.,1.,1.]})
    sample = trace[trace.variant.eq('original')]
    axes[0].plot(sample.minute,sample.spot,color='#425162',lw=2)
    axes[0].set(ylabel='Price',title='One 30% rally and full reversal spanning a scheduled review')
    xmin,xmax = trace.minute.min(),trace.minute.max()
    for i,(ax,policy) in enumerate(zip(axes[1:],WEIGHTS)):
        g = trace[trace.variant.eq(policy)]
        ax.step(g.minute,g.filled_position,where='post',color=COLORS[policy],lw=2)
        proposals = g[g.called]
        ax.scatter(proposals.minute,proposals.actual_target,marker='D',facecolors='none',
                   edgecolors=COLORS[policy],s=34,zorder=3)
        fills = g[g.filled_qty.ne(0)]
        ax.scatter(fills.minute,fills.filled_position,marker='x',color=COLORS[policy],s=43,zorder=4)
        ax.set_ylabel(POLICY_NAMES[policy]+'\nshares')
        if i:
            ax.sharey(axes[1])
    for ax in axes:
        ax.axvline(metadata['initial_minute'],color='#748287',ls=':',lw=1.)
        ax.axvline(195,color='#748287',ls='-.',lw=1.)
        ax.axvline(metadata['fork_minute'],color='#748287',ls='--',lw=1.)
        ax.set_xlim(xmin-.5,xmax+.5)
        ax.grid(axis='y',alpha=.18)
    legend = [Line2D([],[],color='#536675',lw=2,label='Held shares'),
              Line2D([],[],color='#536675',marker='D',mfc='white',ls='',label='Proposed target'),
              Line2D([],[],color='#536675',marker='x',ls='',label='Fill'),
              Line2D([],[],color='#748287',ls=':',label='Jump'),
              Line2D([],[],color='#748287',ls='-.',label='Scheduled review'),
              Line2D([],[],color='#748287',ls='--',label='Reversal')]
    axes[0].legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,-.02),ncols=6,frameon=False,fontsize=8)
    axes[-1].set_xlabel('Minute since open')
    fig.savefig(graph/'shock_trace.png',dpi=160,bbox_inches='tight')
    plt.close(fig)


def write_report(out,graph,log,details,comparisons,criteria):
    manifest = read_json(out/'manifest.json')
    graph.mkdir(exist_ok=True,parents=True)
    log.parent.mkdir(exist_ok=True,parents=True)
    trace = trace_data(out,manifest)
    risk_figure(details,graph)
    trace_figure(trace,manifest['trace'],graph)
    triple = comparisons.set_index('policy')
    original,blend,delta = (triple.loc[key] for key in WEIGHTS)
    scenario = details.pivot(index='scenario',columns='policy',values='es95')
    def rel(path):
        return Path(os.path.relpath(path,log.parent)).as_posix()
    def source(path,title):
        return f'[{title}]({rel(path)})'

    choice = 'Recommend the blend' if all(criteria.values()) else 'Keep original'
    movement = 'reduced' if blend.risk_reduction_percent>=0 else 'increased'
    lines = [
        '# Round 6 · DH, 50:50 blend and pure delta',
        '',
        f'**{choice}.** Mean scenario terminal ES95 was **{original.es95:.3f}** for original DH, '
        f'**{blend.es95:.3f}** for the blend and **{delta.es95:.3f}** for pure delta. '
        f'The blend {movement} risk by **{abs(blend.risk_reduction_percent):.2f}%**. '
        f'Its absolute difference versus original was **{blend.delta:+.3f}** with paired 95% interval '
        f'**[{blend.low:+.3f}, {blend.high:+.3f}]**. Fees changed by **{blend.fee_delta:+.4f}** per option '
        f'and actual DH calls by **{blend.call_delta:+.2f}** per path. '
        +source(out/'terminal_comparisons.csv','Primary results'),
        '',
        '| Adoption condition | Observed | Result |',
        '| --- | ---: | --- |',
        f'| Relative risk reduction at least 10% | {blend.risk_reduction_percent:.2f}% | {"Pass" if criteria["relative_risk"] else "Miss"} |',
        f'| Paired upper bound below zero | {blend.high:+.3f} | {"Pass" if criteria["paired_uncertainty"] else "Miss"} |',
        f'| Fee change at most +0.02 | {blend.fee_delta:+.4f} | {"Pass" if criteria["fees"] else "Miss"} |',
        f'| Actual DH call change at most +5 | {blend.call_delta:+.2f} | {"Pass" if criteria["dh_calls"] else "Miss"} |',
        '',
        '## Paired account results',
        '',
        '| Scenario | Original DH ES95 | Blend ES95 | Pure delta ES95 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for key in SCENARIOS:
        r = scenario.loc[key]
        lines.append(f'| {SCENARIO_NAMES[key]} | {r.original:.3f} | {r.blend:.3f} | {r.delta:.3f} |')
    lines.extend([
        '',
        '| Policy | Mean fees per option | Mean fills per path | Routed proposals per path | Actual DH calls per path |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for r in triple.itertuples():
        lines.append(f'| {POLICY_NAMES[r.Index]} | {r.fees:.4f} | {r.fills:.2f} | {r.proposals:.2f} | {r.calls:.2f} |')
    lines.extend(['','The aggregate means weight all ten scenarios equally. '
                  +source(out/'scenario_comparison.csv','Per-scenario results, costs and workloads'),''])
    for key in ('gradual_fall','rally_reversal','selloff_recovery'):
        r = scenario.loc[key]
        lines.append(f'- **{SCENARIO_NAMES[key]}.** The blend changed ES95 by {r.blend-r.original:+.3f} '
                     f'and pure delta by {r.delta-r.original:+.3f}, each against the original on the same paths.')
    lead = (f'Pure delta is a separate research lead. Its average ES95 was {delta.risk_reduction_percent:.2f}% lower, '
            f'with a paired interval for the difference of [{delta.low:+.3f}, {delta.high:+.3f}]. '
            f'Mean fees increased by {delta.fee_delta:.4f} per option. Its gates routed {delta.proposals:.2f} '
            'proposals per path with zero DH calls.'
            if delta.delta<0 else
            f'Pure delta made zero DH calls and changed average ES95 by {delta.delta:+.3f}. It remains a diagnostic control.')
    lines.extend(['',lead+' '+source(out/'terminal_comparisons.csv','Pure delta comparison'),
        '', '## Figures','',
        f'![Scenario risk]({rel(graph/"scenario_risk.png")})',
    ])
    highlight = scenario.loc['gradual_fall']
    lines.append(f'The horizontal axis shows average loss in the worst 5% of terminal outcomes. In gradual falls, '
                 f'the blend recorded {highlight.blend:.3f} versus {highlight.original:.3f} for original DH. '
                 'Read comparisons within each row before comparing scenario difficulty. '
                 +source(out/'scenario_comparison.csv','Figure source'))
    m = manifest['trace']
    at_jump = trace[trace.minute.eq(m['initial_minute'])].set_index('variant')
    blend_at_reversal = trace.loc[trace.variant.eq('blend') & trace.minute.eq(m['fork_minute'])].iloc[0]
    lines.extend(['',f'![Common shock trace]({rel(graph/"shock_trace.png")})',
                  f'This is seed {m["seed"]}, path {m["path"]}, zero-based day {m["day"]}, selected before scoring. '
                  f'At minute {m["initial_minute"]} the quote was {at_jump.spot.iloc[0]:.2f}. '
                  'Diamonds show proposed shares, crosses mark fills and lines show shares held. '
                  f'The blend held {at_jump.loc["blend", "filled_position"]:.4f} shares after the jump. '
                  f'At the reversal in minute {m["fork_minute"]}, it traded {blend_at_reversal.filled_qty:.4f} '
                  f'shares and held {blend_at_reversal.filled_position:.4f}. '+source(out/'shock_trace.csv','Exact trace rows'),
                  '', '| Policy at the shock | Shares before | Target | Gate 2 | Paid fee | Shares after |',
                  '| --- | ---: | ---: | --- | ---: | ---: |'])
    for policy,row in at_jump.iterrows():
        target=f'{row.actual_target:.4f}' if row.called else '—'
        action=('Approved' if row.approved else 'Declined') if row.called else 'No proposal'
        lines.append(f'| {POLICY_NAMES[policy]} | {row.holding:.4f} | {target} | {action} | {row.paid_fee:.5f} | {row.filled_position:.4f} |')
    lines.extend([
        '', '## Locked comparison and checks', '',
        'The only candidate was the midpoint of the two target positions. The simulator computed the order and its '
        'estimated fee from that target and current holdings. Both gates used frozen weights and their original '
        'cutoffs. The virtual execution layer charged 0.1% of filled value and carried cash and filled shares into '
        'the next minute. Each policy used its own detector memory and account. Later alerts can therefore differ. '
        +source(out/'manifest.json','Locked manifest'),
        '',
        'The shared smoke batch exactly reproduced the existing DH trades, fees, holdings and terminal losses. '
        'The order audit independently reconstructed the current delta, the midpoint, the two exact float32 inputs '
        'recorded at Gate 2, the frozen score and the acceptance decision. The independent score pass uses '
        'a 1e−6 absolute tolerance for float32 batching differences and stores each observed maximum. '
        'The pure-delta policy ran with an object '
        'that raises if it is asked for a DH target. Saved records distinguish a routed proposal from a DH evaluation. '
        'Each final account passed the cash, stock and terminal payoff identities. '
        +source(out/'smoke.json','Smoke results')+' · '+source(out/'checks.json','Final audit'),
        '',
        'The test used 112 independent parents per scenario and 2,016 accounts per policy. Clock shifts and '
        'persistent, half and full reversal siblings stayed together. Quiet, choppy, gradual and gap scenarios '
        'have 5.6 accounts of ES95 tail mass. Persistent intraday scenarios have 11.2 and reversal families have '
        '22.4, with 112 independent parents in each. Each of the ten scenario tail means has weight 10%. '
        'The paired bootstrap resampled whole parents within seed for 2,500 draws. Independent arithmetic sorted '
        'the exported path losses and included the fractional boundary in all 30 scenario tail scores. '
        +source(out/'parent_accounts.csv','Matched parent and sibling IDs'),
        '',
        '## Reproduction',
        '',
        'Run from the experiment directory. In a Python environment with the project requirements, use '
        '`python -B -u src/holdings_round6.py run`. To render and reconcile an existing run, use '
        '`python -B -u src/holdings_round6.py report`. Use fresh `--output`, `--graph`, and `--log` paths for a repeat. '
        '`--original` accepts a byte-identical copy of the original gate. '
        +source(PROJECT_ROOT/'src/holdings_round6.py','Runner and audit code'),
        '',
        'The actual Windows invocation used the workspace Python and the prior staged packages.',
        '',
        '```powershell',
        "$lab = (Resolve-Path '../..').Path",
        "$py = Join-Path $lab '.venv-demo/Scripts/python.exe'",
        "$env:PYTHONPATH = (Join-Path $lab 'tmp/step1-torch') + ';' + (Join-Path $lab 'tmp/step1-scipy') + ';' + (Join-Path $lab 'tmp/round3-deps')",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:MPLCONFIGDIR = Join-Path $env:TEMP 'r6-mpl'",
        "$env:PYTHONIOENCODING = 'utf-8'",
        '& $py -B -u src/holdings_round6.py run',
        '```',
        '',
    ])
    log.write_text('\n'.join(lines),encoding='utf-8')
