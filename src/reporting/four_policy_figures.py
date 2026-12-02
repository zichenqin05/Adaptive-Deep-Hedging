"""Editable figures for the four-policy event-free study."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from reporting.four_policy_report import NAMES

COLORS = dict(fixed_auto='#5c6c89',daily_close='#9a5435',final='#64539a',close_anchored='#007d78')
INK = '#263e4c'


def risk(summary, contrasts):
    fig,(rank,paired) = plt.subplots(1,2,figsize=(11,4.35),layout='constrained')
    scores = summary.set_index('policy').loc[list(NAMES)]
    bars = rank.barh(list(NAMES.values()),scores.cumulative_es95,color=list(COLORS.values()),height=.5)
    rank.invert_yaxis()
    rank.set_xlim(0,scores.cumulative_es95.max()*1.2)
    rank.bar_label(bars,labels=[f'{value:.3f}' for value in scores.cumulative_es95],padding=4)
    rank.set_title('Cumulative tail loss by policy',loc='left',fontweight='bold')
    rank.set_xlabel('ES95 over 17 issues, after fees')
    estimate = contrasts.set_index('contrast').loc['D-B']
    point,lo,hi = estimate.es95_difference,estimate.paired_lower,estimate.paired_upper
    bound = max(abs(lo),abs(hi),.1)*1.17
    paired.axvline(0,ls='--',lw=1.,color='#74838c')
    paired.hlines(0,lo,hi,lw=3,color=INK)
    paired.scatter([point],[0],marker='D',s=54,color=INK,zorder=4)
    paired.set(ylim=(-1,1),yticks=[],xlim=(-bound,bound),xlabel='D minus B · negative favors D')
    paired.set_title('Paired 95% interval for D versus B',loc='left',fontweight='bold')
    paired.text(.5,.86,f'{point:+.3f}   [{lo:+.3f}, {hi:+.3f}]',ha='center',transform=paired.transAxes,
                bbox=dict(facecolor='white',edgecolor='none',pad=2))
    for panel in (rank,paired):
        panel.set_axisbelow(True)
        panel.grid(axis='x',alpha=.16)
    fig.suptitle('Tail risk without imposed events',fontsize=15,fontweight='bold')
    return fig


def activity(summary):
    fig,axes = plt.subplots(2,2,figsize=(11.2,6.15),layout='constrained')
    labels = [label.split('. ')[0] for label in NAMES.values()]
    data = summary.set_index('policy').loc[list(NAMES)]
    for ax,(field,title,fmt) in zip(axes.flat,(
        ('calls_per_issue','Holdings layer consultations','.2f'),
        ('fills_per_issue','Executed nonzero fills','.2f'),
        ('turnover_per_issue','Traded stock value','.2f'),
        ('fees_per_issue','Fees on executed value','.4f'),
    )):
        v = data[field]
        bars = ax.barh(labels,v,height=.5,color=list(COLORS.values()))
        ax.invert_yaxis()
        ax.set_xlim(0,max(v)*1.24)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.bar_label(bars,labels=[f'{value:{fmt}}' for value in v],padding=4,fontsize=8.8)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.16)
    legend = [Line2D([],[],lw=6,color=COLORS[key],label=label) for key,label in NAMES.items()]
    # Reserve a dedicated row for the labels so repeatable exports have no overlap.
    fig.suptitle('Work and costs per 30-session issue',fontsize=15,fontweight='bold')
    axes[-1,0].legend(handles=legend,ncol=2,loc='upper left',bbox_to_anchor=(0,-.16),
                     frameon=False,fontsize=9)
    return fig


def timeline(trace,plan):
    f,axes = plt.subplots(5,1,figsize=(10.7,8.4),layout='constrained',sharex=True,
                          gridspec_kw={'height_ratios':[1.35,1,1,1,1]})
    p = trace[trace.policy.eq('final')]
    for _,session in p.groupby('session',sort=True):
        axes[0].plot(session.display_x,session.spot,color=INK,lw=1.9)
    open_x = 390+plan['gap_space']
    axes[0].plot([390,open_x],p.loc[p.display_x.isin([390,open_x]),'spot'],
                 color='#74838c',ls=':',lw=1.4)
    axes[0].set_ylabel('Stock price')
    axes[0].set_title(f'Common opening gap · history {plan["history"]}, issue {plan["issue"]}',
                      loc='left',fontweight='bold')
    low = min(trace.holding.min(),trace.actual_target.min())
    high = max(trace.filled_position.max(),trace.actual_target.max())
    span = max(high-low,.05)
    for ax,(key,label) in zip(axes[1:],NAMES.items()):
        sample = trace[trace.policy.eq(key)]
        fills = sample[sample.filled_qty.ne(0)]
        targets = sample[sample.called]
        ax.step(sample.display_x,sample.filled_position,where='post',color=COLORS[key],lw=1.8)
        ax.scatter(targets.display_x,targets.actual_target,marker='D',s=28,facecolor='white',
                   edgecolor=COLORS[key],zorder=4)
        ax.scatter(fills.display_x,fills.filled_position,marker='x',s=32,color=COLORS[key],zorder=5)
        ax.set_ylim(low-.09*span,high+.09*span)
        ax.set_ylabel('Shares')
        ax.set_title(label,loc='left',fontweight='bold',color=COLORS[key],fontsize=9,pad=2)
    for ax in axes:
        ax.grid(axis='y',alpha=.15)
        ax.axvspan(390,open_x,color='#dce6e9',alpha=.62,zorder=0)
        ax.axvline(390,color='#687e8d',ls='--',lw=.9)
        ax.axvline(open_x,color='#687e8d',ls='--',lw=.9)
    axes[-1].set_xticks([350,390,open_x,open_x+60,open_x+120,open_x+195],
                       ['350','Close\n390','Open\n0','60','120','195'])
    axes[-1].set_xlabel('Observed session minute · shaded gap separates the close and next open')
    handles = [Line2D([],[],color=INK,lw=2,label='Held shares'),
               Line2D([],[],color=INK,ls='',marker='D',mfc='white',label='Holdings layer target'),
               Line2D([],[],color=INK,ls='',marker='x',label='Executed fill')]
    axes[-1].legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.57),
                    frameon=False,fontsize=9)
    return f


def flow():
    fig,ax = plt.subplots(figsize=(9.6,5.9),layout='constrained')
    ax.set(xlim=(0,10),ylim=(0,8))
    ax.axis('off')

    def box(x,y,text,accent, width=3.7):
        area = FancyBboxPatch((x-width/2,y-.38),width,.76,boxstyle='round,pad=.05,rounding_size=.14',
                              facecolor=accent,edgecolor='#bdcbd1')
        ax.add_patch(area)
        ax.text(x,y,text,ha='center',va='center',fontsize=10,color=INK)

    def arrow(start,end):
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',lw=1.15,color='#607680'))

    ax.text(5,7.68,'D. Close-anchored adaptive',ha='center',fontsize=17,fontweight='bold',color=INK)
    box(2.55,6.9,'Intraday quote\nMinutes 0 to 389','#e4f1ef')
    box(7.45,6.9,'Eligible closing quote\nC1 to C29, minute 390','#f3eee9')
    box(2.55,5.8,'Real detector alert?\nNo scheduled-only alert','#e4f1ef')
    box(7.45,5.8,'Always consult\nBypass Gate 1','#f3eee9')
    box(2.55,4.7,'Gate 1 passes or\nsevere-move override','#e4f1ef')
    ax.text(2.55,3.92,'No alert or blocked route → hold',ha='center',fontsize=9,color='#52636e')
    box(5,3.3,'Holdings layer proposes target\nUse actual inventory','#e7eef4',4.45)
    box(5,2.18,'Gate 2 reviews proposed order\nCurrent book and time remaining','#e7eef4',4.45)
    box(2.55,1.02,'Accept → fill a nonzero change\nPay 0.1% of executed value','#e4f1ef')
    box(7.45,1.02,'Decline → hold current shares\nZero fill and fee','#f3eee9')
    for start,end in (
        ((2.55,6.51),(2.55,6.20)),((7.45,6.51),(7.45,6.20)),((2.55,5.40),(2.55,5.10)),
        ((3.78,4.31),(4.49,3.71)),((7.1,5.4),(5.62,3.71)),((5,2.90),(5,2.59)),
        ((4.6,1.78),(3.2,1.42)),((5.4,1.78),(6.8,1.42)),
    ):
        arrow(start,end)
    ax.text(5,.17,'C30 settles the expiring option. The next issue starts in a separate book.',
            ha='center',fontsize=9.5,color='#52636e')
    return fig


def render(graph,summary,pairs,trace,plan):
    graph.mkdir(exist_ok=True,parents=True)
    with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'four-policy-event-free'}):
        for name,fig in (('es95',risk(summary,pairs)),('activity',activity(summary)),
                         ('timeline',timeline(trace,plan)),('decision_flow',flow())):
            fig.savefig(graph/(name+'.png'),dpi=300)
            fig.savefig(graph/(name+'.svg'),metadata={'Date':None})
            plt.close(fig)
