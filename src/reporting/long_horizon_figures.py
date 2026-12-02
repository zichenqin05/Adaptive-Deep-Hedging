"""Editable matplotlib figures sourced from the saved Round 7 tables."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from long_horizon_analysis import NAMES, read_json, read_table

COLORS = dict(original='#243b53', blend='#007a78', delta='#ad4c26', scheduled='#74559a')
STYLES = dict(original='-',blend='--',delta='-.',scheduled=':')


def cumulative(table):
    fig, axes = plt.subplots(2, 2, figsize=(10,6.3), layout='constrained', sharex=True, sharey=True)
    for ax, (key, label) in zip(axes.flat, NAMES.items()):
        data = table[table.policy.eq(key)]
        ax.fill_between(data.issue, data.p10, data.p90, color=COLORS[key], alpha=.18, label='10th to 90th percentiles')
        ax.plot(data.issue, data['median'], color=COLORS[key], lw=2.2, label='Median history')
        ax.axhline(0, color='#99a4aa', lw=.8)
        ax.set_title(label)
        ax.set_xticks([1,5,9,13,17])
        ax.grid(alpha=.18)
    axes[0,0].legend(loc='upper left', frameon=False, fontsize=8)
    fig.supxlabel('Settled issue number (30 trading sessions per issue)')
    fig.supylabel('Cumulative after-fee loss (normalized units)')
    fig.suptitle('Cumulative loss along the 17-issue histories')
    return fig


def terminal(histories, summary):
    fig, (ax, tail_ax) = plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=False)
    for key, label in NAMES.items():
        loss = np.sort(histories.loc[histories.policy.eq(key),'loss'])
        p = np.arange(1,len(loss)+1)/len(loss)*100
        score = summary.loc[summary.policy.eq(key),'es95'].iloc[0]
        ax.plot(loss,p,color=COLORS[key],ls=STYLES[key],lw=2.2,label=label)
        tail_ax.plot(loss,p,color=COLORS[key],ls=STYLES[key],lw=2.2)
        tail_ax.scatter(score,95,marker='D',color=COLORS[key],s=38,zorder=5)
    ax.set(title='Full distribution',ylabel='Empirical loss percentile (%)')
    tail_ax.set(title='Worst 10% · diamonds show ES95',ylim=(90,100.7),ylabel='Empirical loss percentile (%)')
    lower = min(histories.groupby('policy').loss.quantile(.895))
    upper = histories.loss.max()
    tail_ax.set_xlim(lower, upper+.03*(upper-lower))
    tail_ax.axhline(95,color='#697680',lw=1,ls='--')
    for target in (ax,tail_ax):
        target.set_xlabel('After-fee loss across 17 issues')
        target.grid(alpha=.2)
    ax.legend(fontsize=8,loc='lower right',frameon=False)
    fig.suptitle('Terminal history losses and the upper tail')
    return fig


def single_contracts(table):
    fig, axes = plt.subplots(2,2,figsize=(10,6),layout='constrained',sharex=True,sharey=True)
    for ax, (key,label) in zip(axes.flat,NAMES.items()):
        data = table[table.policy.eq(key)]
        ax.fill_between(data.issue,data.p05,data.p95,color=COLORS[key],alpha=.18,label='5th to 95th percentiles')
        ax.plot(data.issue,data['median'],color=COLORS[key],lw=2,label='Median issue loss')
        ax.set_title(label)
        ax.set_xticks([1,5,9,13,17])
        ax.grid(alpha=.18)
    axes[0,0].legend(loc='upper right',frameon=False,fontsize=8)
    fig.supxlabel('Issue number')
    fig.supylabel('One-issue after-fee loss (normalized units)')
    fig.suptitle('Single-contract loss distributions by issue')
    return fig


def costs(summary):
    fig, axes = plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    rows = summary.set_index('policy').loc[list(NAMES)]
    y = np.arange(len(rows))
    for i, (metric, title) in enumerate((('fees_per_issue','Fees (normalized units per issue)'),
                                         ('calls_per_issue','Workload (count per issue)'))):
        ax = axes[i]
        colors = [COLORS[key] for key in NAMES]
        values = rows[metric]
        bars = ax.barh(y,values,color=colors, height=.4, label='Actual DH evaluations')
        ax.bar_label(bars,labels=[f'{x:.3f}' if i==0 else f'{x:.1f}' for x in values],padding=4)
        ax.set_xlabel(title)
        ax.set_yticks(y, list(NAMES.values()) if i == 0 else ['']*len(y))
        if i == 1:
            ax.scatter(rows.proposals_per_issue,y,facecolors='white',edgecolors='#1e2630',
                       marker='D',s=24,zorder=5,label='Proposals to Gate 2')
            ax.set_ylim(len(rows)-.4,-.9)
            ax.legend(loc='lower right',fontsize=8,frameon=False)
        else:
            ax.set_ylim(len(rows)-.4,-.9)
        ax.set_xlim(0, max(values)*1.22)
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('What each issued contract costs to hedge')
    return fig


def shock(trace, selection):
    fig, axes = plt.subplots(5,1,figsize=(10,8.2),layout='constrained',sharex=True,
                             gridspec_kw={'height_ratios':[1.25,1,1,1,1]})
    quote = trace[trace.policy.eq('original')]
    axes[0].plot(quote.minute, quote.spot, color='#243b53', lw=2.1)
    axes[0].set_ylabel('Stock price')
    axes[0].set_title(f'Common shock trace · history {selection["history"]}, issue {selection["issue"]}, session {selection["session"]+1}')
    y_min = min(trace.filled_position.min(), trace.actual_target.min())
    y_max = max(trace.filled_position.max(), trace.actual_target.max())
    margin = max((y_max-y_min)*.09,.02)
    for ax,(key,label) in zip(axes[1:],NAMES.items()):
        data = trace[trace.policy.eq(key)]
        ax.step(data.minute,data.filled_position,where='post',color=COLORS[key],lw=2)
        routed = data[data.called]
        executed = data[data.filled_qty.ne(0)]
        ax.scatter(routed.minute,routed.actual_target,edgecolors=COLORS[key],facecolors='none',marker='D',s=31)
        ax.scatter(executed.minute,executed.filled_position,c=COLORS[key],marker='x',s=42)
        ax.set_ylim(y_min-margin,y_max+margin)
        ax.set_ylabel('Shares')
        ax.set_title(label, loc='left', color=COLORS[key], fontsize=9, pad=2)
    for ax in axes:
        ax.axvline(selection['onset'],color='#778590',ls=':',lw=1.1)
        ax.axvline(selection['reversal'],color='#778590',ls='--',lw=1.1)
        ax.grid(axis='y',alpha=.18)
    if quote.minute.min() <= 195 <= quote.minute.max():
        for ax in axes:
            ax.axvline(195,color='#778590',ls='-.',lw=.9)
    handles = [
        Line2D([],[],color='#415467',lw=2,label='Held shares'),
        Line2D([],[],color='#415467',marker='D',mfc='white',ls='',label='Proposed target'),
        Line2D([],[],color='#415467',marker='x',ls='',label='Fill'),
        Line2D([],[],color='#778590',ls=':',label='Jump'),
        Line2D([],[],color='#778590',ls='--',label='Reversal'),
    ]
    if quote.minute.min() <= 195 <= quote.minute.max():
        handles.append(Line2D([],[],color='#778590',ls='-.',label='Scheduled check'))
    axes[-1].set_xlabel('Tradable minute since the open')
    axes[-1].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.46),
                    ncols=len(handles),fontsize=8,frameon=False)
    return fig


def figures(out):
    summary = read_table(out/'summary.csv')
    selection = read_json(out/'manifest.json')['trace']
    yield 'cumulative_loss.png', cumulative(read_table(out/'cumulative_loss.csv'))
    yield 'issue_distributions.png', single_contracts(read_table(out/'issue_distributions.csv'))
    yield 'terminal_tail.png', terminal(read_table(out/'history_ledgers.csv'),summary)
    yield 'cost_workload.png', costs(summary)
    yield 'shock_trace.png', shock(read_table(out/'selected_trace.csv'),selection)


def render(out, graph):
    graph.mkdir(parents=True,exist_ok=True)
    for name, figure in figures(out):
        figure.savefig(graph/name,dpi=160)
        plt.close(figure)
