"""Reconcile the four-policy experiment and report paired tail risks."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from engine.paths import PROJECT_ROOT
from engine.replay import BREAKDOWN_COUNTS, TIMING_COUNTS
from reporting.long_horizon_analysis import (MEASURES, history_es95, read_json, read_table, reconcile_issues,
                                             reconcile_minute_ledger, save_json, save_table, tail)

NAMES = {'fixed_auto':'A. Fixed twice daily','daily_close':'B. Original daily close',
         'final':'C. Existing adaptive','close_anchored':'D. Close-anchored adaptive'}
CONTRASTS = (('D-B','close_anchored','daily_close'),('D-C','close_anchored','final'),('A-B','fixed_auto','daily_close'))
FIELDS = (*MEASURES[1:],'entry_calls','entry_fee','entry_fills',*TIMING_COUNTS,*BREAKDOWN_COUNTS,
          'minute_calls','close_calls_after_entry','stock_gain','overnight_stock_gain','intraday_stock_gain')


def compare(histories,protocol):
    wide,draws = history_es95(histories,protocol,NAMES)
    activity = histories.groupby('policy')[list(FIELDS)].mean()/protocol['issues']
    table = pd.DataFrame({'policy':list(NAMES),'histories':len(wide),'tail_mass':len(wide)/20,
                          'cumulative_es95':tail(wide.to_numpy().T),'mean_cumulative_loss':wide.mean().to_numpy()})
    table = table.join(activity.add_suffix('_per_issue'),on='policy')
    estimates = table.set_index('policy').cumulative_es95
    rows,paired = [],{}
    for name,left,right in CONTRASTS:
        reference = float(estimates[right])
        difference = float(estimates[left]-reference)
        paired[name] = draws[left]-draws[right]
        paired[name+'_improvement_pct'] = -100*paired[name]/draws[right]
        lo,hi = np.quantile(paired[name],[.025,.975])
        plo,phi = np.quantile(paired[name+'_improvement_pct'],[.025,.975])
        status = 'lower ES95' if hi<0 else 'higher ES95' if lo>0 else 'inconclusive'
        rows.append(dict(contrast=name,policy=left,comparator=right,es95_difference=difference,
                         improvement_pct=-100*difference/reference,paired_lower=lo,paired_upper=hi,
                         improvement_lower_pct=plo,improvement_upper_pct=phi,result=status))
    return table,pd.DataFrame(rows),pd.DataFrame(paired)


def verify(books,trace,closes,protocol):
    c = protocol['contract']
    a,b,c_adaptive,d = [books[books.policy.eq(key)].sort_values(['issue','history']) for key in NAMES]
    group = books.groupby(['issue','history'])
    for column in ('entry_position','entry_fee','entry_fills','first_open','first_overnight_stock_gain'):
        assert group[column].nunique().eq(1).all()
    np.testing.assert_array_equal(books.entry_fee,abs(books.entry_position)*c['spot']*c['fee_rate'])
    np.testing.assert_array_equal(books.first_overnight_stock_gain,books.entry_position*(books.first_open-c['spot']))
    ordered = a.sort_values(['history','issue'])
    prev_var = ordered.groupby('history').C30_variance.shift()
    np.testing.assert_array_equal(prev_var.dropna(),ordered.loc[prev_var.notna(),'C0_variance'])
    np.testing.assert_allclose(books.stock_gain,books.overnight_stock_gain+books.intraday_stock_gain,atol=1e-10,rtol=0)
    np.testing.assert_allclose(books.stock_gain,books.final_position*books.final_spot-books.signed_stock_spend,atol=1e-10,rtol=0)
    np.testing.assert_allclose(books.loss,books.expiry_payoff-books.stock_gain+books.fees,atol=1e-10,rtol=0)
    assert books.entry_calls.eq(1).all()
    assert (books.fills<=books.candidate_orders).all() and (books.candidate_orders<=books.calls).all()
    np.testing.assert_array_equal(books.calls,books.proposals)
    np.testing.assert_array_equal(books.calls,books.entry_calls+books.minute_calls+books.close_calls)
    np.testing.assert_array_equal(books.close_calls,books.close_approvals+books.close_declines)
    np.testing.assert_array_equal(books.fills,books.entry_fills+books.scheduled_fills+books.off_schedule_fills+books.close_fills)
    assert a.scheduled_calls.eq(60).all() and a.calls.eq(61).all() and a.off_schedule_proposals.eq(0).all()
    assert c_adaptive.scheduled_calls.eq(60).all() and c_adaptive.close_calls.eq(0).all()
    np.testing.assert_array_equal(c_adaptive.scheduled_alert_calls,c_adaptive.scheduled_alert_collisions)
    assert b.close_calls.eq(29).all() and b.calls.eq(30).all() and b.close_declines.eq(0).all()
    assert d.close_calls.eq(29).all() and d.scheduled_calls.eq(0).all()
    np.testing.assert_array_equal(d.minute_calls,d.intraday_alert_calls)
    np.testing.assert_array_equal(d.off_schedule_fills,d.intraday_alert_fills)

    assert trace.history.eq(protocol['trace']['history']).all()
    assert not trace.duplicated(['session','minute','policy']).any()
    by_tick = trace.groupby(['session','minute'])
    assert by_tick.size().eq(4).all() and by_tick.spot.nunique().eq(1).all()
    reconcile_minute_ledger(trace,c['fee_rate'])
    daily = trace[trace.policy.eq('daily_close')]
    anchored = trace[trace.policy.eq('close_anchored')]
    assert daily.called.eq(daily.minute.eq(390)).all() and daily.called.eq(daily.approved).all()
    close = daily[daily.minute.eq(390)].iloc[0]
    original = closes.set_index('close_index').loc[close.day+1]
    assert close.spot==original.closing_price and close.actual_target==original.target
    assert close.filled_position==original.holding_after and close.filled_qty==original.shares_traded
    assert len(closes)==31 and not closes.iloc[-1].decision and closes.iloc[-1].shares_traded==0
    d_close = anchored.minute.eq(390)
    assert anchored.loc[d_close,'called'].all()
    assert ((anchored.loc[~d_close,'why'] & 8)==0).all()
    assert anchored.loc[~d_close,'eligible'].eq(anchored.loc[~d_close,'why'].ne(0)).all()
    routed = anchored.eligible & (d_close | anchored.forced | anchored.gate1_score.ge(protocol['thresholds']['gate1']))
    np.testing.assert_array_equal(anchored.called,routed)
    np.testing.assert_array_equal(anchored.approved,anchored.called & anchored.gate2_score.ge(protocol['thresholds']['gate2']))
    proposals = anchored[anchored.called]
    quantity = proposals.actual_target-proposals.holding
    np.testing.assert_array_equal(proposals.gate2_quantity.astype('float32'),quantity.astype('float32'))
    np.testing.assert_array_equal(proposals.gate2_fee.astype('float32'),(quantity.abs()*proposals.spot*c['fee_rate']).astype('float32'))
    close_tick = anchored.loc[d_close].iloc[0]
    assert close_tick.spot==original.closing_price and close_tick.variance==original.variance
    assert close_tick.remaining==(c['days']-close_tick.day-1)*c['year_per_day']
    first_open = anchored.loc[anchored.minute.eq(0)].iloc[0]
    assert close_tick.filled_position==first_open.holding
    np.testing.assert_allclose(first_open.spot/close_tick.spot-1,protocol['trace']['opening_return'],atol=1e-14,rtol=0)


def report(out,graph,log):
    protocol,audit,regression,source_checks = (read_json(out/f'{name}.json') for name in
                                              ('manifest','replay_audit','regression','source_checks'))
    assert not any(protocol['imposed_events'].values()) and protocol['market']['daily_event_probability']==0
    assert regression['old_history_ledger_parity']=='passed' and regression['seed']==14101
    assert source_checks['D']['status']=='passed'
    books = reconcile_issues(out,protocol,audit,NAMES,('C0_variance','C30_variance'),anchor='raw_prior_close')
    trace = read_table(out/'selected_trace.csv')
    verify(books,trace,read_table(out/'selected_daily_closes.csv'),protocol)
    save_table(out/'contract_ledgers.csv',books)
    by_history = read_table(out/'contract_ledgers.csv').groupby(['policy','history'],sort=True)
    histories = by_history[['loss',*FIELDS]].sum().assign(issues=by_history.size()).reset_index()
    assert histories.issues.eq(protocol['issues']).all()
    save_table(out/'history_ledgers.csv',histories)
    histories = read_table(out/'history_ledgers.csv')
    summary,pairs,draws = compare(histories,protocol)
    for key,r in histories.groupby('policy'):
        loss = np.sort(r.loss.to_numpy())[-13:]
        np.testing.assert_allclose(summary.set_index('policy').loc[key,'cumulative_es95'],
                                   (loss.sum()-.2*loss[0])/12.8,atol=1e-11,rtol=0)
    save_table(out/'scorecard.csv',summary)
    save_table(out/'comparisons.csv',pairs)
    save_table(out/'paired_bootstrap.csv',draws.rename_axis('draw_zero_based').reset_index())
    saved = read_table(out/'paired_bootstrap.csv')
    for row in pairs.itertuples(index=False):
        np.testing.assert_allclose(saved[row.contrast].quantile([.025,.975]),
                                   [row.paired_lower,row.paired_upper],atol=1e-12,rtol=0)
        np.testing.assert_allclose(saved[row.contrast+'_improvement_pct'].quantile([.025,.975]),
                                   [row.improvement_lower_pct,row.improvement_upper_pct],atol=1e-12,rtol=0)
    save_json(out/'verification.json',dict(status='passed',histories_per_policy=protocol['histories'],
              ledger_rows=len(books),history_totals=len(histories),trace_rows=len(trace),
              zero_imposed_events=protocol['imposed_events'],archived_seed_14101_reconciled=True,
              pre_refactor_parity=source_checks['pre_refactor'],D_timing=source_checks['D'],
              shared_initial_inventory_fees_and_overnight='passed',fees_stock_gain_and_payoff='passed',
              scheduled_alert_closing_and_expiry_rules='passed',bootstrap_draws=protocol['bootstrap']['draws'],
              saved_ledger_scores_and_intervals='passed',locked_manifest_sha256=audit['manifest_sha256']))
    import matplotlib
    matplotlib.use('Agg')
    from reporting.four_policy_figures import render
    render(graph,summary,pairs,trace,protocol['trace'])
    write_log(out,graph,log,summary,pairs,protocol,regression,audit,trace)


def write_log(out,graph,log,summary,pairs,protocol,regression,audit,trace):
    def link(path,label):
        return f'[{label}]({Path(os.path.relpath(path,log.parent)).as_posix()})'

    def figure(stem,label,caption,source=None):
        png = Path(os.path.relpath(graph/(stem+'.png'),log.parent)).as_posix()
        refs = link(graph/(stem+'.svg'),'Editable SVG')
        if source:
            refs += ' · '+link(out/source,'Source data')
        return [f'![{label}]({png})','',caption+' '+refs,'']

    s = summary.set_index('policy')
    a,b,c,d = (s.loc[key] for key in NAMES)
    db,dc,ab = tuple(pairs.itertuples(index=False))
    lines = [
        '# Four policies on event-free Monte Carlo','',
        f'**Result.** D recorded {d.cumulative_es95:.3f} cumulative ES95 versus {b.cumulative_es95:.3f} for B '
        f'and {c.cumulative_es95:.3f} for C. D minus B was {db.es95_difference:+.3f} '
        f'[{db.paired_lower:+.3f}, {db.paired_upper:+.3f}] and D minus C was {dc.es95_difference:+.3f} '
        f'[{dc.paired_lower:+.3f}, {dc.paired_upper:+.3f}]. The paired results were **{db.result} versus B** '
        f'and **{dc.result} versus C**. '+link(out/'comparisons.csv','Paired estimates'),'',
        '## Four policy schedules','',
        '| Policy | Scheduled decisions after C0 | Other decisions |',
        '| --- | --- | --- |',
        '| A. Fixed twice daily | Consult at 0 and 195 and execute the holdings layer target. | Hold. |',
        '| B. Original daily close | Execute the holdings layer target at C1 through C29. | Hold. |',
        '| C. Existing adaptive | Consult at 0 and 195. Gate 2 approves or declines. | The detector, Gate 1 or severe-move override, holdings layer and Gate 2 handle alerts. |',
        '| D. Close-anchored adaptive | Consult at C1 through C29 using the closing quote and next daily network. Bypass Gate 1 and keep Gate 2. | The same adaptive alert route, including genuine alerts at 0 and 195. |','',
        'All policies execute the same C0 target and pay its separate fee. A and C have 60 additional scheduled consultations. '
        'B and D have 29 eligible closing consultations after entry. Intraday session k uses network k. Closing Cj uses '
        'network j, the observed price and variance at minute 390, and the actual holding. The closing Gate 2 score uses '
        'the current book and remaining time. Any recorded Gate 1 score at the close is diagnostic. '
        'Same-quote fills include decision closes. Each C30 settles the old issue '
        'without an expiry trade or liquidation fee. A new option starts separately. '+link(PROJECT_ROOT/'src/README.md','Source map'),'',
        '## Results','',
        f'{protocol["histories"]} independent synthetic histories on seed {protocol["seed"]} each contain 510 sessions '
        f'and 17 equal-notional issues. ES95 takes the average of the worst 5% of history sums with {a.tail_mass:.1f} '
        'histories of tail probability mass. Loss is after fees and before premium. Fees and turnover are normalized '
        'currency units per issue. Consultations and fills are counts per issue. The 5,000 paired draws resampled '
        'whole histories. '+link(out/'manifest.json','Locked manifest'),'',
        '| Policy | ES95 | Mean cumulative loss | Fees / issue | Turnover / issue | Fills / issue | Consultations / issue |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key,row in s.iterrows():
        lines.append(f'| {NAMES[key]} | {row.cumulative_es95:.3f} | {row.mean_cumulative_loss:.3f} | {row.fees_per_issue:.4f} | '
                     f'{row.turnover_per_issue:.2f} | {row.fills_per_issue:.2f} | {row.calls_per_issue:.2f} |')
    lines += ['', 'Positive percentage improvement means lower ES95 for the first policy. An interval crossing zero '
                    'leaves the comparison inconclusive.', '',
              '| Contrast | First minus second ES95 | Paired 95% interval | Improvement | Paired 95% interval for improvement |',
              '| --- | ---: | --- | ---: | --- |']
    for row in (db,dc,ab):
        lines.append(f'| {row.contrast} | {row.es95_difference:+.3f} | [{row.paired_lower:+.3f}, {row.paired_upper:+.3f}] | '
                     f'{row.improvement_pct:+.2f}% | [{row.improvement_lower_pct:+.2f}%, {row.improvement_upper_pct:+.2f}%] |')
    lines += ['', 'D versus C changes the consultation clock and its frequency. D versus B changes intraday opportunities '
              'and closing approval together. These are complete-policy comparisons. The test does not isolate the causal '
              'effect of a closing veto. '+link(out/'paired_bootstrap.csv','Paired draws'),'',
              '| Policy | Scheduled consultations after entry | Intraday alerts | Alert consultations | Fills on alerts | Close approvals | Close declines |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,row in [('final',c),('close_anchored',d)]:
        lines.append(f'| {NAMES[key]} | {row.scheduled_calls_per_issue+row.close_calls_per_issue:.2f} | {row.intraday_alerts_per_issue:.2f} | '
                     f'{row.intraday_alert_calls_per_issue:.2f} | {row.intraday_alert_fills_per_issue:.2f} | '
                     f'{row.close_approvals_per_issue:.2f} | {row.close_declines_per_issue:.2f} |')
    lines += ['', 'The activity table reports averages per issue. C can have a scheduled consultation and a genuine alert '
              'on the same quote. That quote consults once and appears in both categories. A candidate order is a requested '
              'nonzero change, recorded after consultation. An approval is a gate verdict and a fill is an executed nonzero change. '
              +link(out/'scorecard.csv','Detailed counts'),'',
              '| Policy | Overnight stock gain / issue | Intraday stock gain / issue | Total stock gain / issue |',
              '| --- | ---: | ---: | ---: |']
    for key,row in s.iterrows():
        lines.append(f'| {NAMES[key]} | {row.overnight_stock_gain_per_issue:+.4f} | {row.intraday_stock_gain_per_issue:+.4f} | {row.stock_gain_per_issue:+.4f} |')
    lines += ['', 'Gains are normalized currency per issue before fees. Overnight gain marks the shares in place after '
              'the prior close to the opening quote before any opening fill. Intraday gain covers the open through the close '
              'using actual inventory. These amounts describe executed books.', '', '## Figures','']
    lines += figure('es95','Tail comparison',
                    f'D recorded {d.cumulative_es95:.3f} against B’s {b.cumulative_es95:.3f}. The paired interval in the right panel compares their cumulative ES95 and marks zero for equal risk.','comparisons.csv')
    lines += figure('activity','Activity and fees',
                    f'D made {d.calls_per_issue:.2f} consultations and {d.fills_per_issue:.2f} fills per issue. Fees follow traded value, so counts alone do not determine costs.','scorecard.csv')
    e = protocol['trace']
    selected = trace.loc[trace.policy.eq('close_anchored') & trace.minute.eq(390)].iloc[0]
    lines += figure('timeline','Price and held shares',
                    f'The selected opening return is {e["opening_return"]:+.2%}. At the preceding close, D proposed '
                    f'{selected.actual_target:.4f} shares and carried {selected.filled_position:.4f} into the next open; crosses mark actual fills.','selected_trace.csv')
    lines += figure('decision_flow','Close-anchored decision flow',
                    'Both routes consult the same holdings layer and use Gate 2. The scheduled route uses minute 390 at '
                    'each of the 29 non-expiry closes, and an accepted zero-size change has zero fee.')
    lines += [
        '## Verification and reproduction','',
        f'All four realized calendar counts are zero. Seed 14101 is used only for regression. It reproduces '
        f'{regression["es95"]["daily_close"]:.6f} for B and {regression["es95"]["final"]:.6f} for C and reconciles '
        'their archived history ledgers. The pre-refactor traces agree for A, B and C. D passes quiet open and midday, '
        'opening-gap routing, repeated alerts, close acceptance and refusal, expiry, and causal-prefix fixtures. '
        +link(out/'verification.json','Verification')+' · '+link(out/'regression_history_ledgers.csv','Regression ledgers')+' · '
        +link(out/'pre_refactor','Pre-refactor fixture')+' · '+link(out/'D_timing_fixture.csv','D timing fixture'),'',
        f'Holdings layer SHA-256 `{protocol["weights"]["holdings_sha256"]}`. '
        f'Gate checkpoint SHA-256 `{protocol["weights"]["gates_sha256"]}`. '
        f'Executed with Python {protocol["versions"]["python"]} and PyTorch {protocol["versions"]["torch"]}. '
        f'Fresh replay took {audit["wall_seconds"]:.1f} seconds. '+link(out/'contract_ledgers.csv','Issue ledgers')
        +' · '+link(out/'history_ledgers.csv','History ledgers'),'',
        'Run in the project directory. Choose a fresh output directory for a replay. The captured fixture is included in '
        'the saved results and can be supplied with `--pre-refactor` when using a new output path.','',
        '```sh',
        'python -B -u src/four_policy_event_free.py check',
        'python -B -u src/four_policy_event_free.py regression',
        'python -B -u src/four_policy_event_free.py run',
        'python -B -u src/four_policy_event_free.py report',
        '```','',
        'The original daily-close comparison with imposed jumps and the earlier five-policy control retain their '
        'archived stress evidence. Natural gains, losses and reversals still occur in this experiment. '
        +link(PROJECT_ROOT/'result/final_daily_close/manifest.json','Archived daily-close stress run')+' · '
        +link(PROJECT_ROOT/'Adaptive_Hedging_Research.ipynb','Research notebook'),'',
    ]
    nb = out/'notebook_check.json'
    if nb.exists():
        checks = read_json(nb)
        lines += [f'The research notebook executed {checks["code_cells"]} code cells with {checks["embedded_pngs"]} '
                  'embedded figures in a fresh kernel. '+link(nb,'Notebook verification'),'']
    compatibility = out/'compatibility_checks.json'
    if compatibility.exists():
        checks = read_json(compatibility)
        lines += [f'All {checks["legacy_imports"]} archived import aliases resolved. The prior verification CLI '
                  'ran both as a file and a module. The archived five-policy smoke replay matched its saved accounts. '
                  +link(compatibility,'Compatibility checks'),'']
    lines += [
        'Preflight initially exposed a misplaced compatibility import, a float32 CSV comparison, and an alert at the '
        'opening minute counted under D’s schedule. These were corrected before the fresh formal run. '
        'The final required checks passed.','',
    ]
    log.parent.mkdir(exist_ok=True,parents=True)
    log.write_text('\n'.join(lines),encoding='utf8')
