"""Editable plots for the five-policy comparison and the locked price window."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from final_round8_report import NAMES
from long_horizon_analysis import read_json, read_table

COLORS = dict(final='#006d73',original='#39536d',scheduled='#8b5135',fixed_auto='#76578c',static='#758286')
MARKET = '#213648'


def differences(ax, rows, span):
    y = np.arange(len(rows))
    ax.axvline(0, color='#667580',ls='--',lw=1)
    for i, row in enumerate(rows.itertuples()):
        ax.hlines(i,row.paired_lower,row.paired_upper,color=COLORS[row.Index],lw=2.2)
        ax.scatter(row.difference,i,s=40,color=COLORS[row.Index],zorder=3)
    ax.set_xlim(-span,span)
    ax.set_ylim(len(rows)-.45,-.55)
    ax.set_yticks(y,[key[0] for key in map(NAMES.get,rows.index)])
    ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('A minus comparator (negative favors A)')


def outcomes(scores, comparisons):
    f = plt.figure(figsize=(12.5,6.8),layout='constrained')
    g = f.add_gridspec(2,2,width_ratios=[1.05,1.],height_ratios=[1.4,.9])
    ax = f.add_subplot(g[0,0])
    rows = scores.set_index('policy').loc[list(NAMES)]
    y = np.arange(len(rows))
    bars = ax.barh(y,rows.es95,color=[COLORS[key] for key in NAMES],height=.5)
    ax.bar_label(bars,labels=[f'{value:.3f}' for value in rows.es95],padding=5,fontsize=9)
    ax.set_yticks(y,list(NAMES.values()),fontsize=9)
    ax.set_ylim(len(rows)-.45,-.55)
    ax.set_xlim(0,rows.es95.max()*1.18)
    ax.set_title('Cumulative ES95 by policy',loc='left',fontweight='bold')
    ax.set_xlabel('Normalized loss across 17 issues after fees')
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.18)

    pair = comparisons.set_index('comparator')
    main = f.add_subplot(g[0,1])
    full_span = pair[['paired_lower','paired_upper']].abs().to_numpy().max()*1.12
    differences(main,pair,full_span)
    main.set_title('Paired differences with 95% intervals',loc='left',fontweight='bold')
    detail = f.add_subplot(g[1,1])
    nonstatic = pair.drop('static')
    detail_span = nonstatic[['paired_lower','paired_upper']].abs().to_numpy().max()*1.12
    if full_span > 1.5*detail_span:
        differences(detail,nonstatic,detail_span)
        detail.set_title('Detail for the three rebalancing comparisons',loc='left',fontsize=10,fontweight='bold')
    else:
        pair_values = [[f'A vs {NAMES[key][0]}', f'{row.difference:+.3f}',
                        f'[{row.paired_lower:+.3f}, {row.paired_upper:+.3f}]'] for key,row in pair.iterrows()]
        mini_table(detail,'Exact paired effects',['Contrast','ES95 difference','95% interval'],pair_values)

    table_ax = f.add_subplot(g[1,0])
    values = [[NAMES[key][0],f'{row.fees_per_issue:.4f}',f'{row.fills_per_issue:.2f}',f'{row.calls_per_issue:.2f}']
              for key,row in rows.iterrows()]
    mini_table(table_ax,'Mean work and fees per issued contract',['Policy','Fees','Fills','DH calls'],values)
    f.suptitle('What the final adaptive hedge adds',fontweight='bold',fontsize=15)
    return f


def mini_table(ax, title, columns, values):
    ax.set_axis_off()
    ax.set_title(title,loc='left',fontsize=10,fontweight='bold')
    table = ax.table(cellText=values,colLabels=columns,loc='center',cellLoc='right',
                     colLoc='right',bbox=(0,.04,1.,.82))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r,col),cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#edf2f4' if r==0 or r%2==0 else '#f7f9fa')
        if r==0:
            cell.set_text_props(weight='bold',color=MARKET)
        elif col==0:
            key = next(key for key,label in NAMES.items() if label[0]==values[r-1][0][-1])
            cell.set_text_props(weight='bold',color=COLORS[key])


def shock(trace, pick):
    f, axes = plt.subplots(6,1,figsize=(11,10),sharex=True,layout='constrained',
                           gridspec_kw={'height_ratios':[1.35,1,1,1,1,1]})
    quote = trace[trace.policy.eq('final')]
    axes[0].plot(quote.minute,quote.spot,lw=2,color=MARKET)
    axes[0].set_ylabel('Stock price')
    axes[0].set_title(f'Common shock path · history {pick["history"]}, issue {pick["issue"]}, session {pick["session"]+1}',
                      loc='left',fontweight='bold')
    lo = min(trace.holding.min(),trace.filled_position.min(),trace.actual_target.min())
    hi = max(trace.holding.max(),trace.filled_position.max(),trace.actual_target.max())
    spread = max(hi-lo,.15)
    for ax,(key,name) in zip(axes[1:],NAMES.items()):
        rows = trace[trace.policy.eq(key)]
        plotted = rows[rows.called]
        fills = rows[rows.filled]
        alert = rows[rows.detector_alert]
        review = rows[rows.eligible]
        color = COLORS[key]
        ax.step(rows.minute,rows.filled_position,where='post',lw=1.9,color=color)
        ax.scatter(plotted.minute,plotted.actual_target,marker='D',s=40,facecolors='white',edgecolors=color,zorder=4)
        ax.scatter(fills.minute,fills.filled_position,marker='x',s=33,color=color,zorder=5)
        ax.scatter(alert.minute,np.full(len(alert),hi+.24*spread),marker='.',s=13,c='#a7472c',zorder=4)
        ax.scatter(review.minute,np.full(len(review),hi+.11*spread),marker='|',s=55,c='#233744',zorder=4)
        ax.set_ylim(lo-.09*spread,hi+.32*spread)
        ax.set_ylabel('Shares')
        ax.set_title(name,loc='left',fontsize=9,color=color,pad=2,fontweight='bold')
    for ax in axes:
        ax.axvline(pick['scheduled_minute'],color='#526676',ls='--',lw=1.1)
        ax.axvline(pick['onset'],color='#91969b',ls=':',lw=1.15)
        ax.axvline(pick['reversal'],color='#91969b',ls=':',lw=1.15)
        ax.grid(axis='y',alpha=.17)
    handles = [
        Line2D([],[],color=MARKET,lw=2,label='Held shares'),
        Line2D([],[],color=MARKET,ls='',marker='D',mfc='white',label='DH consultation and target'),
        Line2D([],[],color=MARKET,ls='',marker='x',label='Executed order'),
        Line2D([],[],color='#a7472c',ls='',marker='.',label='Detector alert in A/B'),
        Line2D([],[],color='#233744',ls='',marker='|',label='Policy review'),
        Line2D([],[],color='#526676',ls='--',label='Scheduled check'),
        Line2D([],[],color='#91969b',ls=':',label='Jump and reversal'),
    ]
    axes[-1].set_xlabel('Tradable minute since the open')
    axes[-1].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.49),ncols=4,
                    fontsize=8,frameon=False,columnspacing=1.4)
    return f


def figures(out):
    yield 'policy_outcomes', outcomes(read_table(out/'scorecard.csv'),read_table(out/'comparisons.csv'))
    yield 'shock_trace', shock(read_table(out/'trace_actions.csv'),read_json(out/'manifest.json')['trace'])


def render(out, graph):
    graph.mkdir(parents=True,exist_ok=True)
    with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'adaptive-hedging-round8'}):
        for stem, fig in figures(out):
            fig.savefig(graph/(stem+'.png'),dpi=300)
            fig.savefig(graph/(stem+'.svg'),metadata={'Date':None})
            plt.close(fig)
