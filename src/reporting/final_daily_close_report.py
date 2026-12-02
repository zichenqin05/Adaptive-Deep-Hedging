"""Audit, score and document the close-to-close experiment from saved results."""
from engine.paths import PROJECT_ROOT

import os
from pathlib import Path

import numpy as np
import pandas as pd

from long_horizon_analysis import (MEASURES, history_es95, read_json, read_table, reconcile_issues,
                                   reconcile_minute_ledger, save_json, save_table, tail)

NAMES = {'final':'Final adaptive DH','daily_close':'Original once-daily closing-price DH'}
WORK = ('entry_calls','entry_fills','entry_fee','minute_calls','scheduled_calls','off_schedule_proposals',
        'off_schedule_fills','close_calls_after_entry')
SOURCE = '../../Deep-Hedging-Implementation/scripts/general_nn.py'


def verify_ledgers(books, protocol, audit):
    c = protocol['contract']
    a = books[books.policy.eq('final')].sort_values(['issue','history'])
    d = books[books.policy.eq('daily_close')].sort_values(['issue','history'])
    equal = ['issue','history','entry_position','entry_fee','entry_fills','first_open','first_overnight_stock_gain']
    pd.testing.assert_frame_equal(a[equal].reset_index(drop=True),d[equal].reset_index(drop=True),check_exact=True)
    np.testing.assert_array_equal(books.entry_fee,abs(books.entry_position)*c['spot']*c['fee_rate'])
    np.testing.assert_array_equal(books.entry_fills,books.entry_position.ne(0).astype(int))
    np.testing.assert_array_equal(books.first_overnight_stock_gain,books.entry_position*(books.first_open-c['spot']))
    np.testing.assert_allclose(books.first_open,100*books.raw_open/books.raw_prior_close,atol=1e-12,rtol=0)
    continuity = a.sort_values(['history','issue'])
    lag = continuity.groupby('history').C30_variance.shift()
    np.testing.assert_array_equal(lag[lag.notna()],continuity.loc[lag.notna(),'C0_variance'])
    np.testing.assert_allclose(books.stock_gain,books.final_position*books.final_spot-books.signed_stock_spend,
                               atol=1e-10,rtol=0)
    np.testing.assert_allclose(books.loss,books.expiry_payoff-books.stock_gain+books.fees,atol=1e-10,rtol=0)
    assert books.entry_calls.eq(1).all() and d.calls.eq(c['days']).all()
    assert d.close_calls_after_entry.eq(c['days']-1).all() and d.minute_calls.eq(0).all()
    assert d.fills.le(c['days']).all() and d.proposals.eq(d.calls).all() and d.approvals.eq(d.calls).all()
    np.testing.assert_array_equal(a.minute_calls,a.scheduled_calls+a.off_schedule_proposals)
    assert a.scheduled_calls.eq(c['days']*len(protocol['schedule_minutes'])).all()
    np.testing.assert_array_equal(a.calls,a.entry_calls+a.minute_calls)
    np.testing.assert_array_equal(a.fills,a.entry_fills+a.scheduled_fills+a.off_schedule_fills)
    np.testing.assert_array_equal(a.scheduled_alert_calls,a.scheduled_alert_collisions)
    assert a.off_schedule_fills.sum()>0
    for row in audit['issue_audits']:
        section = a[a.issue.eq(row['issue'])]
        assert section.calls.sum()==row['adaptive_proposals'] and section.fills.sum()==row['adaptive_fills']


def verify_trace(trace, closes, protocol):
    pick = protocol['trace']
    assert trace.history.eq(pick['history']).all()
    next_open_x = 390+pick['overnight_plot_gap']
    span = np.r_[np.arange(pick['first_minute'],391),next_open_x+np.arange(pick['following_open_minutes'])]
    np.testing.assert_array_equal(trace.x,span)
    assert trace.x.is_monotonic_increasing and not trace.x.duplicated().any()
    reconcile_minute_ledger(trace,protocol['contract']['fee_rate'])
    scheduled = trace.minute.isin(protocol['schedule_minutes'])
    routed = trace.adaptive_review & (scheduled | trace.forced | trace.gate1_score.ge(protocol['thresholds']['gate1']))
    np.testing.assert_array_equal(trace.called,routed)
    np.testing.assert_array_equal(trace.approved,trace.gate2_score.ge(protocol['thresholds']['gate2']))
    p = trace[trace.called]
    np.testing.assert_array_equal(p.actual_target,p.dh_target)
    qty = (p.actual_target-p.holding).to_numpy()
    rate = protocol['contract']['fee_rate']
    np.testing.assert_array_equal(p.gate2_quantity.astype('float32'),qty.astype('float32'))
    np.testing.assert_array_equal(p.gate2_fee.astype('float32'),(abs(qty)*p.spot*rate).astype('float32'))
    mapping = closes.set_index('close_index')
    assert len(mapping)==31 and mapping.decision.sum()==30 and not mapping.loc[30,'decision']
    assert mapping.loc[30,'shares_traded']==0 and mapping.loc[30,'paid_fee']==0
    check_close = trace.minute.eq(390)
    assert check_close.sum()==1 and trace.loc[check_close,'daily_review'].all()
    assert not trace.loc[check_close,'called'].any()
    assert trace.loc[~check_close,'daily_shares_traded'].eq(0).all()
    assert trace.loc[~check_close,'daily_target'].isna().all()
    linked = mapping.loc[trace.daily_close_index]
    np.testing.assert_array_equal(linked.holding_after,trace.daily_holding)
    np.testing.assert_array_equal(linked.cash_after,trace.daily_cash)
    row = trace.loc[check_close].iloc[0]
    close = mapping.loc[row.daily_close_index]
    assert row.spot==close.closing_price and row.daily_target==close.target
    assert row.daily_shares_traded==close.shares_traded and row.daily_paid_fee==close.paid_fee
    opened = trace.loc[trace.day.eq(pick['day']+1) & trace.minute.eq(0)].iloc[0]
    assert opened.daily_holding==row.daily_holding and opened.spot==close.next_open
    np.testing.assert_allclose(opened.daily_gain_since_last_close,close.overnight_stock_gain,atol=1e-12,rtol=0)
    assert opened.holding==row.filled_position
    shock = trace.loc[trace.day.eq(pick['day']) & trace.minute.eq(pick['onset'])].index.item()
    jump = trace.loc[shock,'spot']/trace.loc[shock-1,'spot']-1
    assert jump==pick['observed_return'] and abs(jump)>=.18


def score(histories, protocol):
    wide,resampled = history_es95(histories,protocol,NAMES)
    resampled = (resampled['final']-resampled['daily_close']).rename('adaptive_minus_daily_close')
    lo,hi = np.quantile(resampled,[.025,.975])
    score = []
    per_issue = histories.groupby('policy')[list((*MEASURES[1:],*WORK))].mean()/protocol['issues']
    for key in NAMES:
        row = per_issue.loc[key]
        score.append(dict(policy=key, histories=protocol['histories'],tail_mass=len(wide)/20,
                          mean_cumulative_loss=wide[key].mean(),es95=tail(wide[key]),
                          **{f'{field}_per_issue':value for field,value in row.items()}))
    summary = pd.DataFrame(score)
    a,d = (summary.set_index('policy').loc[k] for k in NAMES)
    comp = dict(adaptive_es95=a.es95,daily_close_es95=d.es95,es95_difference=a.es95-d.es95,
                improvement_percent=100*(d.es95-a.es95)/d.es95,paired_lower=lo,paired_upper=hi,
                mean_loss_difference=a.mean_cumulative_loss-d.mean_cumulative_loss,
                hits_10_percent=bool(a.es95<=.9*d.es95),supports_improvement=bool(hi<0.),
                supports_deterioration=bool(lo>0.),
                fee_difference_per_issue=a.fees_per_issue-d.fees_per_issue,
                call_difference_per_issue=a.calls_per_issue-d.calls_per_issue)
    return summary,pd.DataFrame([comp]),resampled


def interpretation(row):
    if row.supports_improvement:
        return 'The paired interval supports lower tail risk for final adaptive DH in this simulation.'
    if row.supports_deterioration:
        return 'The paired interval supports higher tail risk for final adaptive DH in this simulation.'
    return 'The paired interval includes zero, so improvement remains uncertain in this simulation.'


def report(out, graph, log):
    protocol,audit,parity = (read_json(out/f'{key}.json') for key in ('manifest','replay_audit','parity'))
    books = reconcile_issues(out,protocol,audit,NAMES,('C0_variance','C30_variance'),anchor='raw_prior_close')
    verify_ledgers(books,protocol,audit)
    trace = read_table(out/'selected_trace.csv')
    verify_trace(trace,read_table(out/'selected_daily_closes.csv'),protocol)
    save_table(out/'contract_ledgers.csv',books)
    matched = read_table(out/'contract_ledgers.csv').groupby(['policy','history'],sort=True)
    histories = matched[[*MEASURES,*WORK]].sum().assign(issues=matched.size()).reset_index()
    assert histories.issues.eq(protocol['issues']).all()
    save_table(out/'history_ledgers.csv',histories)
    saved = read_table(out/'history_ledgers.csv')
    summary,comparison,bootstrap = score(saved,protocol)
    save_table(out/'scorecard.csv',summary)
    save_table(out/'comparison.csv',comparison)
    save_table(out/'paired_bootstrap.csv',bootstrap.rename_axis('draw_zero_based').reset_index())
    exact = read_table(out/'comparison.csv').iloc[0]
    np.testing.assert_allclose(read_table(out/'paired_bootstrap.csv').adaptive_minus_daily_close.quantile([.025,.975]),
                               [exact.paired_lower,exact.paired_upper],atol=1e-12,rtol=0)
    for key,s in saved.groupby('policy'):
        loss = np.sort(s.loss.to_numpy())[::-1]
        mass = len(loss)*.05
        count = int(mass)
        expected = (sum(loss[:count])+(mass-count)*loss[count])/mass
        np.testing.assert_allclose(summary.loc[summary.policy.eq(key),'es95'].item(),expected,atol=1e-10,rtol=0)
    assert parity['upstream_forward_holdings_fees_gains_losses']=='passed'
    save_json(out/'verification.json',dict(
        status='passed',manifest_sha256=audit['manifest_sha256'],histories=protocol['histories'],issues=protocol['issues'],
        settled_contract_ledgers=len(books),history_totals=len(saved),trace_rows=len(trace),
        shared_market_C0_inventory_fees_and_first_overnight='passed',C0_variance_and_close_continuity='passed',
        daily_30_targets_and_no_expiry_order='passed',adaptive_60_guaranteed_checks_plus_shared_entry='passed',
        coincident_alert_one_consultation='passed',terminal_fees_gains_cash_positions_payoffs='passed',
        readback_es95_bootstrap='passed',upstream_parity=parity['upstream_forward_holdings_fees_gains_losses'],
        frozen_hashes_and_fresh_seeds='passed',bootstrap_draws=protocol['bootstrap']['draws']))
    import matplotlib
    matplotlib.use('Agg')
    from final_daily_close_figures import render
    render(graph,summary,exact,trace,protocol['trace'])
    write_log(out,graph,log,protocol,audit,summary,exact,trace)


def write_log(out,graph,log,protocol,audit,summary,comparison,trace):
    def link(path, text):
        return f'[{text}]({Path(os.path.relpath(path,log.parent)).as_posix()})'

    a,d = (summary.set_index('policy').loc[k] for k in NAMES)
    delta = comparison
    pct = 'reached' if delta.hits_10_percent else 'did not reach'
    pick = protocol['trace']
    close = trace.loc[trace.minute.eq(390)].iloc[0]
    gap = trace.loc[trace.day.eq(pick['day']+1) & trace.minute.eq(0)].iloc[0]
    onset = trace.loc[trace.day.eq(pick['day']) & trace.minute.eq(pick['onset'])].iloc[0]
    note = [
        '# Final adaptive DH versus original once-daily closing-price DH','',
        f'**Final result.** Across {protocol["histories"]} paired synthetic histories, cumulative after-fee ES95 was '
        f'**{a.es95:.3f}** for adaptive versus **{d.es95:.3f}** for original once-daily closing-price DH. '
        f'Adaptive minus daily-close was **{delta.es95_difference:+.3f}** '
        f'with a paired 95% interval **[{delta.paired_lower:+.3f}, {delta.paired_upper:+.3f}]**. '
        f'The observed improvement was **{delta.improvement_percent:+.2f}%** and {pct} 10%. '
        +interpretation(delta)+' '+link(out/'comparison.csv','Exact comparison'),'',
        '| Strategy | Mean cumulative loss | Cumulative ES95 | Fees / issue | Turnover / issue | Fills / issue | DH calls / issue |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key, row in summary.set_index('policy').iterrows():
        note.append(f'| {NAMES[key]} | {row.mean_cumulative_loss:.3f} | {row.es95:.3f} | {row.fees_per_issue:.4f} | '
                    f'{row.turnover_per_issue:.2f} | {row.fills_per_issue:.2f} | {row.calls_per_issue:.2f} |')
    note += [
        '',f'Each history sums 17 separate, equal-notional issues of 30 close-to-close intervals. Loss is before premium. '
        f'Fees and turnover are in normalized stock-price units. ES95 averages the worst {a.tail_mass:.1f} histories of '
        f'probability mass and includes the fractional boundary. The interval uses 5,000 whole-history paired resamples. '
        +link(out/'paired_bootstrap.csv','Saved paired bootstrap draws'),'',
        '## Clock, inventory and costs','',
        f'Each book averages one shared-entry consultation and {a.entry_fills_per_issue:.2f} entry fills per issue '
        f'with an average entry fee of {a.entry_fee_per_issue:.4f}. Adaptive then consults at all '
        f'{a.scheduled_calls_per_issue:.0f} scheduled minute reviews plus {a.off_schedule_proposals_per_issue:.2f} '
        f'off-schedule reviews that route to DH. It averaged {a.off_schedule_fills_per_issue:.2f} off-schedule fills. '
        f'The daily hedge uses its remaining {d.close_calls_after_entry_per_issue:.0f} closing decisions. '
        +link(out/'scorecard.csv','Costs and workload'),'',
        f'Adaptive made {a.fills_per_issue:.2f} fills per issue versus {d.fills_per_issue:.2f}. Its average traded value '
        f'was {a.turnover_per_issue:.2f} versus {d.turnover_per_issue:.2f}, giving it lower fees under the same proportional rate.',
        '',
        'C0 is the close immediately before the first trading session of an issue. Both books start flat, use network 0 '
        'on the same observed C0 variance, execute the same initial target and carry the same stock into the first overnight '
        'move. This shared entry is a comparison convention. The simulated initial C0 price is 100 and its variance comes '
        'from the stationary regime distribution. The session after this first C0 includes the normal overnight move.', '',
        'The original daily strategy uses network j at the minute-390 price and observed variance of Cj through C29. '
        'The holding after Cj earns the close-to-close price move to Cj+1. Daily orders execute at the observed close by '
        'assumption. Adaptive follows its existing session-indexed networks and intraday time-to-expiry. Its detector starts '
        'empty on the first open and uses the actual prior close for the gap feature. Both use the same 0.1% fee on actual '
        'turnover. At C30 the old issue settles with a stock mark and no new trade or liquidation fee. A separate new '
        'issue can open there. '+link(out/'manifest.json','Locked clock, market law and hashes'),'',
        '## Main figures','',
        f'![Head-to-head risk]({Path(os.path.relpath(graph/"daily_close_outcomes.png",log.parent)).as_posix()})','',
        f'The bars show cumulative after-fee tail loss. The paired point is adaptive minus daily-close ES95 '
        f'({delta.es95_difference:+.3f}). A positive difference means higher adaptive tail loss. '
        +link(graph/'daily_close_outcomes.svg','Editable SVG')+' · '+link(out/'scorecard.csv','Source figures and costs'),'',
        f'![Common jump and positions]({Path(os.path.relpath(graph/"daily_close_trace.png",log.parent)).as_posix()})','',
        f'This price-only selection shows issue {pick["issue"]}, history {pick["history"]}. The stock jumped '
        f'{pick["observed_return"]:+.1%} at minute {pick["onset"]}. The original daily strategy held '
        f'{onset.daily_holding:.4f} shares through that quote and proposed {close.daily_target:.4f} at the actual close. '
        f'It held {gap.daily_holding:.4f} into the next opening quote. The shaded interval marks the overnight gap. '
        +link(graph/'daily_close_trace.svg','Editable SVG')+' · '+link(out/'selected_trace.csv','Plotted rows'),'',
        '## Verification and reproduction','',
        'The small-path test calls the upstream frozen forward pass and accounting directly. It compares all 30 holding '
        'targets, fills, fees, interval gains and terminal losses. Perturbing future prices and variances after C13 leaves '
        'every earlier daily decision unchanged. Each formal issue reconciles shared entry, the first overnight gain, '
        'continuity of prices and observed variances, execution and settlement. '
        +link(out/'parity_close_mapping.csv','Exact smoke mapping')+' · '+link(out/'parity.json','Upstream parity')+' · '
        +link(out/'verification.json','Formal verification')+' · '+link(out/'contract_ledgers.csv','Contract ledgers')+' · '
        +link(out/'history_ledgers.csv','History ledgers')+' · '
        +link(PROJECT_ROOT/SOURCE,'Upstream source'),
    ]
    note += ['',f'The formal replay took {audit["wall_seconds"]:.1f} seconds. Run from the project directory with '
             'the project requirements installed. For repeat experiments choose fresh output, figure and log paths.','',
             '```powershell',
             "$lab = (Resolve-Path '../..').Path",
             "$py = Join-Path $lab '.venv-demo/Scripts/python.exe'",
             "$env:PYTHONPATH = (Join-Path $lab 'tmp/step1-torch') + ';' + (Join-Path $lab 'tmp/step1-scipy') + ';' + (Join-Path $lab 'tmp/round3-deps')",
             '& $py -B -u src/final_daily_close.py run',
             '& $py -B src/long_horizon_notebook.py',
             '& $py -B -u src/final_daily_close.py report',
             '```','']
    notebook = out/'notebook_check.json'
    if notebook.is_file():
        check = read_json(notebook)
        note += [f'The research notebook ran all {check["code_cells"]} code cells in a clean kernel with '
                 f'{check["embedded_pngs"]} inline figures. '+link(notebook,'Notebook check'),'']
    note += ['## Conclusion','',
             interpretation(delta)+' This is the final once-daily closing-price comparison. The earlier twice-daily and '
             'static-control experiment uses different issue initialization and a different synthetic sample. '
             'The results describe a selected synthetic market law and simplified execution. '
             +link(log.parent/'15_final_round8.md','Earlier diagnostics')+' · '
             +link(PROJECT_ROOT/'Adaptive_Hedging_Research_Report.ipynb','Research notebook'),'']
    log.parent.mkdir(parents=True,exist_ok=True)
    log.write_text('\n'.join(note),encoding='utf-8')
