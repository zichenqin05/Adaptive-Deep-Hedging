"""Publication figures for the paired daily-close comparison."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from final_daily_close_report import NAMES

ADAPTIVE = '#00727b'
DAILY = '#9d4e31'
INK = '#203746'


def outcomes(summary, comparison):
    fig = plt.figure(figsize=(11.6,5.4),layout='constrained')
    layout = fig.add_gridspec(2,2,height_ratios=[1.5,1])
    score = fig.add_subplot(layout[0,0])
    data = summary.set_index('policy').loc[list(NAMES)]
    bars = score.barh([0,1],data.es95,color=[ADAPTIVE,DAILY],height=.48)
    score.set(yticks=[0,1],yticklabels=['Final adaptive DH','Original once-daily\nclosing-price DH'],
              ylim=(1.6,-.6),xlim=(0,1.21*data.es95.max()),xlabel='Cumulative ES95 after fees')
    score.bar_label(bars,labels=[f'{v:.3f}' for v in data.es95],padding=5)
    score.set_title('Tail loss across 17 issues',loc='left',fontweight='bold')
    score.set_axisbelow(True)
    score.grid(axis='x',alpha=.2)

    contrast = fig.add_subplot(layout[0,1])
    lo, hi = comparison.paired_lower,comparison.paired_upper
    point = comparison.es95_difference
    bound = max(abs(lo),abs(hi),.1)*1.17
    contrast.axvline(0,ls='--',color='#5e7280',lw=1.)
    contrast.hlines(0,lo,hi,color=INK,lw=3)
    contrast.scatter(point,0,s=55,marker='D',c=INK,zorder=4)
    contrast.text(.5,.87,f'{point:+.3f}   [{lo:+.3f}, {hi:+.3f}]',transform=contrast.transAxes,
                  ha='center',color=INK,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    contrast.set(xlim=(-bound,bound),ylim=(-.8,.8),yticks=[],xlabel='Adaptive minus original once-daily closing-price DH')
    contrast.set_title('Paired ES95 difference and 95% interval',loc='left',fontweight='bold')
    contrast.text(.025,.055,'Lower adaptive loss',transform=contrast.transAxes,ha='left',fontsize=9)
    contrast.text(.975,.055,'Lower daily-close loss',transform=contrast.transAxes,ha='right',fontsize=9)
    contrast.grid(axis='x',alpha=.18)

    ax = fig.add_subplot(layout[1,:])
    ax.set_axis_off()
    ax.set_title('Average cost and workload per 30-session issue',loc='left',fontweight='bold',pad=5)
    values = [[NAMES[key],f'{r.fees_per_issue:.4f}',f'{r.turnover_per_issue:.2f}',f'{r.fills_per_issue:.2f}',
               f'{r.calls_per_issue:.2f}'] for key,r in data.iterrows()]
    table = ax.table(cellText=values,colLabels=['Policy','Fees','Turnover','Fills','Actual DH calls'],
                     colWidths=[.39,.13,.14,.13,.21],bbox=(0,.12,1.,.73),cellLoc='right',colLoc='right')
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row,col),cell in table.get_celld().items():
        cell.set_facecolor('#e9f0f2' if row in (0,2) else '#f5f8f8')
        cell.set_edgecolor('white')
        if col==0:
            cell.set_text_props(ha='left',color=(INK,ADAPTIVE,DAILY)[row],weight='bold')
        elif row==0:
            cell.set_text_props(weight='bold',color=INK)
    fig.suptitle('Final adaptive DH versus original once-daily closing-price DH',fontweight='bold',fontsize=15)
    return fig


def path(trace, pick):
    fig, (price,positions,actions) = plt.subplots(3,1,figsize=(11.5,7.1),layout='constrained',sharex=True,
                                                 gridspec_kw={'height_ratios':[1.22,1.4,.65]})
    close_x = 390
    next_x = close_x+pick['overnight_plot_gap']
    before = trace[trace.x.le(close_x)]
    after = trace[trace.x.ge(next_x)]
    for part in (before,after):
        price.plot(part.x,part.spot,color=INK,lw=1.8)
    price.plot([close_x,next_x],[before.spot.iloc[-1],after.spot.iloc[0]],color='#83929b',ls=':',lw=1.4)
    price.set_ylabel('Stock price')
    price.set_title(f'One shared jump path · history {pick["history"]}, issue {pick["issue"]}',loc='left',fontweight='bold')
    positions.step(trace.x,trace.filled_position,color=ADAPTIVE,lw=1.9,where='post',label=NAMES['final'])
    positions.step(trace.x,trace.daily_holding,color=DAILY,lw=1.9,ls='--',where='post',label=NAMES['daily_close'])
    adaptive = trace[trace.adaptive_fill]
    daily = trace[trace.daily_fill]
    targets = trace[trace.daily_review]
    positions.scatter(targets.x,targets.daily_target,marker='D',s=63,facecolor='white',edgecolor=DAILY,zorder=4)
    positions.scatter(adaptive.x,adaptive.filled_position,color=ADAPTIVE,marker='x',s=38,zorder=5)
    positions.scatter(daily.x,daily.daily_holding,color=DAILY,marker='x',s=39,zorder=5)
    positions.set_ylabel('Stock held (shares)')
    handles, _ = positions.get_legend_handles_labels()
    handles += [Line2D([],[],marker='D',ls='',mfc='white',mec=DAILY,label='Daily target at the close'),
                Line2D([],[],marker='x',ls='',color=INK,label='Actual fill')]
    positions.legend(handles=handles,loc='best',frameon=False,ncols=2,fontsize=9)
    reviews = trace[trace.adaptive_review]
    calls = trace[trace.called]
    for rows,y,color,marker in ((reviews,2,ADAPTIVE,'|'),(calls,1,ADAPTIVE,'|'),(targets,0,DAILY,'D')):
        actions.scatter(rows.x,np.full(len(rows),y),s=44,c=color,marker=marker)
    actions.set(yticks=[0,1,2],yticklabels=['Daily close decision','Adaptive DH call','Adaptive review'],ylim=(-.5,2.5))
    actions.set_xlabel('Trading minute since the open · shaded space separates sessions')
    tick_x = [pick['onset'],close_x,next_x]
    tick_l = [f"Jump\n{pick['onset']}",'Close\n390','Next open\n0']
    middle = (pick['onset']+close_x)//40*20
    if pick['onset']+22 < middle < close_x-20:
        tick_x.insert(1,middle)
        tick_l.insert(1,str(middle))
    actions.set_xticks(tick_x,tick_l)
    for ax in (price,positions,actions):
        ax.axvspan(close_x,next_x,color='#dce5e7',alpha=.5,zorder=0)
        for v,ls in [(pick['onset'],':'),(close_x,'--'),(next_x,'--')]:
            ax.axvline(v,color='#687e8d',ls=ls,lw=.85,zorder=1)
        ax.grid(axis='y',alpha=.16)
    return fig


def render(graph, summary, comparison, trace, pick):
    graph.mkdir(parents=True,exist_ok=True)
    with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'daily-close-final'}):
        for name,fig in (('daily_close_outcomes',outcomes(summary,comparison)),('daily_close_trace',path(trace,pick))):
            fig.savefig(graph/(name+'.png'),dpi=300)
            fig.savefig(graph/(name+'.svg'),metadata={'Date':None})
            plt.close(fig)
