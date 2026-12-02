"""Verify the five-policy accounts and produce the final comparison tables and log."""
from engine.paths import PROJECT_ROOT

import os
from pathlib import Path

import numpy as np
import pandas as pd

from long_horizon_analysis import (MEASURES, history_es95, read_json, read_table, reconcile_issues,
                                   reconcile_minute_ledger, save_json, save_table, tail)

NAMES = {
    'final': 'A · Final adaptive DH',
    'original': 'B · Original adaptive DH',
    'scheduled': 'C · Twice-daily DH with Gate 2',
    'fixed_auto': 'D · Fixed-clock DH, automatic fill',
    'static': 'E · Static DH hedge, hold to expiry',
}
TIMING = ('scheduled_reviews','scheduled_calls','scheduled_approvals','scheduled_fills',
          'scheduled_alert_collisions','scheduled_alert_calls','off_schedule_proposals','off_schedule_fills')
WORKLOAD = (*MEASURES[1:], *TIMING)


def verify_books(books, protocol):
    np.testing.assert_array_equal(books.calls, books.proposals)
    np.testing.assert_array_equal(books.calls, books.scheduled_calls+books.off_schedule_proposals)
    np.testing.assert_array_equal(books.fills, books.scheduled_fills+books.off_schedule_fills)
    assert books.scheduled_calls.le(books.scheduled_reviews).all()
    assert books.scheduled_approvals.le(books.scheduled_calls).all()
    assert books.scheduled_fills.le(books.scheduled_approvals).all()
    assert books.scheduled_alert_calls.le(books.scheduled_alert_collisions).all()
    assert books.scheduled_alert_calls.le(books.scheduled_calls).all()
    a,b,c,d,e = (books[books.policy.eq(name)] for name in NAMES)
    scheduled = 2*protocol['contract']['days']
    for frame in (a,b,c,d):
        assert frame.scheduled_reviews.eq(scheduled).all()
    for frame in (a,c,d):
        assert frame.scheduled_calls.eq(scheduled).all()
    for frame in (c,d):
        assert frame.calls.eq(scheduled).all() and frame.off_schedule_proposals.eq(0).all()
    assert e.calls.eq(1).all() and e.scheduled_calls.eq(1).all() and e.fills.le(1).all()
    assert e.off_schedule_fills.eq(0).all() and e.approvals.eq(1).all()
    np.testing.assert_array_equal(e.final_position,e.entry_position)
    np.testing.assert_allclose(e.turnover, abs(e.entry_position)*protocol['contract']['spot'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(e.final_cash, -e.entry_position*protocol['contract']['spot']-e.fees,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(d.approvals,d.calls)
    np.testing.assert_array_equal(a.scheduled_alert_calls,a.scheduled_alert_collisions)
    assert (a.scheduled_approvals < a.scheduled_calls).any()
    assert a.off_schedule_fills.sum()>0


def verify_trace(trace, protocol, books):
    pick = protocol['trace']
    assert trace.history.eq(pick['history']).all() and trace.issue.eq(pick['issue']).all()
    assert trace.day.eq(pick['day']).all() and not trace.duplicated(['policy','minute']).any()
    grouped = trace.groupby('minute')
    assert grouped.size().eq(len(NAMES)).all() and grouped.spot.nunique().eq(1).all()
    np.testing.assert_array_equal(grouped.size().index, np.arange(pick['first_minute'], pick['last_minute']+1))
    assert trace.minute.min()<pick['onset']<pick['scheduled_minute']<pick['reversal']<trace.minute.max()
    fixed_minute = trace.minute.isin(protocol['schedule_minutes'])
    adaptive = trace.policy.isin(['final','original'])
    entry = trace.day.eq(0) & trace.minute.eq(0)
    expected_review = np.select([adaptive,trace.policy.eq('static')], [trace.why.ne(0),entry], default=fixed_minute)
    np.testing.assert_array_equal(trace.eligible,expected_review)
    severe = adaptive & trace.eligible & trace.move.abs().ge(protocol['thresholds']['severe'])
    np.testing.assert_array_equal(trace.forced,severe)
    automatic = trace.policy.isin(['fixed_auto','static'])
    direct = fixed_minute & trace.policy.isin(['final','scheduled'])
    routed = trace.eligible & (automatic | direct | severe | trace.gate1_score.ge(protocol['thresholds']['gate1']))
    np.testing.assert_array_equal(trace.called,routed)
    np.testing.assert_array_equal(trace.dh_evaluated,routed)
    assert trace.loc[automatic,['gate1_score','gate2_score']].isna().all().all()
    p = trace[trace.called]
    np.testing.assert_array_equal(p.actual_target,p.dh_target)
    qty = p.actual_target-p.holding
    rate = protocol['contract']['fee_rate']
    np.testing.assert_array_equal(p.gate2_quantity.astype('float32'),qty.astype('float32'))
    np.testing.assert_array_equal(p.gate2_fee.astype('float32'),(abs(qty)*p.spot*rate).astype('float32'))
    np.testing.assert_array_equal(trace.approved,routed & (automatic | trace.gate2_score.ge(protocol['thresholds']['gate2'])))
    reconcile_minute_ledger(trace,rate)
    static_rows = trace[trace.policy.eq('static')]
    settled = books.loc[books.policy.eq('static') & books.issue.eq(pick['issue']) & books.history.eq(pick['history'])]
    assert static_rows.filled_position.eq(settled.entry_position.item()).all()
    return trace.assign(scheduled_quote=fixed_minute,detector_alert=adaptive & (trace.why & 7 != 0),
                        gate2_used=routed & ~automatic,filled=trace.filled_qty.ne(0))


def score(histories, protocol):
    wide, bootstrap = history_es95(histories,protocol,NAMES)
    total = histories.groupby('policy')[list(WORKLOAD)]
    means = total.mean()/protocol['issues']
    cost = means.add_suffix('_per_issue').join(total.sum().add_suffix('_total')).loc[list(NAMES)].reset_index()
    scores = pd.DataFrame(dict(policy=list(NAMES),histories=len(wide),tail_mass=len(wide)/20,
                               mean_cumulative_loss=wide.mean().to_numpy(),es95=tail(wide.to_numpy().T)))
    indexed = scores.set_index('policy')
    a = indexed.loc['final']
    paired = pd.DataFrame({f'final_minus_{key}':bootstrap['final']-bootstrap[key] for key in protocol['comparisons']})
    comparisons = []
    for key in protocol['comparisons']:
        comparator = indexed.loc[key]
        lo,hi = np.quantile(paired[f'final_minus_{key}'],[.025,.975])
        comparisons.append(dict(comparator=key, final_es95=a.es95, comparator_es95=comparator.es95,
                                difference=a.es95-comparator.es95, improvement_percent=100*(comparator.es95-a.es95)/comparator.es95,
                                paired_lower=lo, paired_upper=hi, mean_loss_difference=a.mean_cumulative_loss-comparator.mean_cumulative_loss,
                                fee_delta_per_issue=means.loc['final','fees']-means.loc[key,'fees'],
                                call_delta_per_issue=means.loc['final','calls']-means.loc[key,'calls'],
                                histories_a_lower=int((wide['final']<wide[key]).sum())))
    activity = ['policy','fees_per_issue','fills_per_issue','turnover_per_issue','calls_per_issue']
    return scores.merge(cost[activity],on='policy'), pd.DataFrame(comparisons), cost, paired


def outcomes(scores, comparisons, protocol):
    rows = comparisons.set_index('comparator')
    b,c = (rows.loc[x] for x in ('original','scheduled'))
    target = protocol['substantial_gain_vs_original']
    rules = dict(
        risk_reduction=bool(b.improvement_percent>=target['min_improvement_percent']),
        paired_uncertainty=bool(b.paired_upper<target['upper_bound_below']),
        fees=bool(b.fee_delta_per_issue<=target['fee_increase_max_per_issue']),
        calls=bool(b.call_delta_per_issue<=target['call_increase_max_per_issue']),
    )
    intraday = ('supported_lower_risk' if c.paired_upper < 0 else
                'supported_higher_risk' if c.paired_lower > 0 else 'inconclusive')
    return dict(final_design='final', lowest_observed_es95=scores.loc[scores.es95.idxmin(),'policy'],
                substantial_gain_vs_original=all(rules.values()), claim_checks=rules, extra_intraday_risk=intraday)


def intraday_text(decision):
    return {
        'supported_lower_risk': 'The extra intraday opportunities reduced measured cumulative tail loss on these simulated paths.',
        'supported_higher_risk': 'The extra intraday opportunities increased cumulative tail loss on these simulated paths.',
        'inconclusive': 'The paired interval crosses zero, so the test does not establish a tail-risk gain or deterioration from the extra intraday opportunities.',
    }[decision['extra_intraday_risk']]


def report(out, graph, log):
    protocol, audit, smoke = (read_json(out/f'{key}.json') for key in ('manifest','replay_audit','smoke'))
    assert all(row['exact_decisions']=='passed' and row['ledger']=='passed' for row in smoke['wrapper_parity'].values())
    legacy_file = out/'legacy_smoke/smoke.json'
    legacy = read_json(legacy_file) if legacy_file.is_file() else smoke
    legacy_parity = all(row.get('legacy_parity')=='passed' for row in legacy['wrapper_parity'].values())
    if legacy_file.is_file():
        assert legacy['seed']==protocol['smoke_seed']
        pd.testing.assert_frame_equal(read_table(out/'smoke_ledgers.csv'),
                                      read_table(legacy_file.with_name('smoke_ledgers.csv')),check_exact=True)
        assert legacy_parity
    books = reconcile_issues(out,protocol,audit,NAMES)
    verify_books(books,protocol)
    trace = verify_trace(read_table(out/'selected_trace.csv'),protocol,books)
    save_table(out/'trace_actions.csv',trace.rename(columns={'gate2_quantity':'order_quantity_float32',
                                                             'gate2_fee':'order_fee_float32'}))
    save_table(out/'contract_ledgers.csv',books)
    read_back = read_table(out/'contract_ledgers.csv').groupby(['policy','history'],sort=True)
    histories = read_back[[*MEASURES,*TIMING]].sum().assign(issues=read_back.size()).reset_index()
    assert histories.issues.eq(protocol['issues']).all()
    save_table(out/'history_ledgers.csv',histories)
    scores, comparisons, costs, paired = score(read_table(out/'history_ledgers.csv'),protocol)
    save_table(out/'scorecard.csv',scores)
    save_table(out/'comparisons.csv',comparisons)
    save_table(out/'costs.csv',costs)
    save_table(out/'paired_bootstrap.csv',paired.rename_axis('draw_zero_based').reset_index())
    paired_back = read_table(out/'paired_bootstrap.csv').drop(columns='draw_zero_based')
    np.testing.assert_allclose(paired_back.quantile([.025,.975]).to_numpy().T,
                               comparisons[['paired_lower','paired_upper']],atol=1e-12,rtol=0)
    for key, rows in histories.groupby('policy'):
        # Cross-check the sorted-tail implementation against the threshold/excess identity.
        values = rows.loss.to_numpy()
        mass = len(values)*.05
        pivot = np.partition(values,len(values)-int(np.ceil(mass)))[len(values)-int(np.ceil(mass))]
        expected = pivot+np.maximum(values-pivot,0.).sum()/mass
        np.testing.assert_allclose(scores.set_index('policy').loc[key,'es95'],expected,atol=1e-11,rtol=0)
    decision = outcomes(scores,comparisons,protocol)
    save_json(out/'decision.json',decision)
    save_json(out/'verification.json',dict(
        status='passed', manifest_sha256=audit['manifest_sha256'], histories_per_policy=protocol['histories'],
        matched_market_issues=len(books)//len(NAMES), settled_ledgers=len(books), history_totals=len(histories),
        frozen_hashes_and_fresh_seed='passed', shared_quote_hashes_and_issue_boundaries='passed',
        smoke_reproduces_round7_B_and_C='passed', A_60_scheduled_consultations_each_issue='passed',
        diagnostic_replay_cross_check_B_and_C='passed' if legacy_parity else 'not run',
        A_coincident_alert_and_schedule_single_consultation='passed', C_D_exact_60_total_each_issue='passed',
        E_one_consultation_and_unchanged_after_entry='passed', D_E_skip_learned_orders='passed',
        fees_cash_positions_payoffs='passed', selected_trace_routes_and_ledger='passed', selected_rows=len(trace),
        score_from_saved_histories_and_fractional_tail_identity='passed', paired_bootstrap_readback='passed',
        bootstrap_draws=protocol['bootstrap']['draws'], tail_mass=protocol['histories']/20))
    import matplotlib
    matplotlib.use('Agg')
    from final_round8_figures import render
    render(out,graph)
    write_log(out,graph,log,protocol,audit,smoke,scores,comparisons,costs,trace,decision)


def write_log(out, graph, log, protocol, audit, smoke, scores, comparisons, costs, trace, decision):
    def link(path, label):
        return f'[{label}]({Path(os.path.relpath(path,log.parent)).as_posix()})'

    score_rows = scores.set_index('policy')
    metrics = costs.set_index('policy')
    pair = comparisons.set_index('comparator')
    best_key = decision['lowest_observed_es95']
    best = score_rows.loc[best_key]
    a = score_rows.loc['final']
    c = pair.loc['scheduled']
    b = pair.loc['original']
    check = protocol['trace']['scheduled_minute']
    picked = trace.loc[trace.minute.eq(check) & trace.policy.eq('final')].iloc[0]
    twice = trace.loc[trace.minute.eq(check) & trace.policy.eq('scheduled')].iloc[0]
    action = 'filled' if picked.filled else ('approved a zero-size order' if picked.approved else 'declined the order')
    contrast = ('filled' if twice.filled else 'approved a zero-size order' if twice.approved else 'declined the order')
    verdict = 'met' if decision['substantial_gain_vs_original'] else 'missed'
    lines = [
        '# Round 8 · Final scheduled reviews and controls','',
        f'**Final design.** A guarantees two DH consultations per session and keeps the original adaptive intraday rules '
        f'and Gate 2. The lowest observed risk on the fresh sample was **{NAMES[best_key]}**, at **{best.es95:.3f}** cumulative ES95. '
        f'A recorded **{a.es95:.3f}**. A minus C was **{c.difference:+.3f}** '
        f'with paired 95% interval **[{c.paired_lower:+.3f}, {c.paired_upper:+.3f}]**. {intraday_text(decision)} '
        f'A {verdict} the substantial-gain criteria against original adaptive B. '+link(out/'decision.json','Recorded decisions'),
        '',
        'Five frozen policies shared 256 fresh synthetic histories of 510 sessions and 17 consecutive 30-session calls. '
        'The cumulative loss sums equal normalized issue notionals before premium and after fees. ES95 is the upper-tail average '
        'across complete histories, with 12.8 histories of tail mass. Each of 5,000 paired draws resamples whole matched histories. '
        +link(out/'manifest.json','Locked settings and example rule'), '',
        '| Policy | Cumulative ES95 | Mean cumulative loss | Fees per issue | Gross turnover per issue | Fills per issue | DH calls per issue |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key,row in score_rows.iterrows():
        lines.append(f'| {NAMES[key]} | {row.es95:.3f} | {row.mean_cumulative_loss:.3f} | {row.fees_per_issue:.4f} | '
                     f'{row.turnover_per_issue:.2f} | {row.fills_per_issue:.2f} | {row.calls_per_issue:.2f} |')
    lines += ['', '## Four paired comparisons', '',
              'Differences are A minus its comparator. Negative loss differences and positive improvements favor A. '
              'Improvement uses the comparator’s ES95 as the denominator. '
              +link(out/'comparisons.csv','Exact effects and costs')+' · '+link(out/'paired_bootstrap.csv','Saved paired draws'), '',
              '| Comparator | ES95 difference | Paired 95% interval | Improvement | Question |',
              '| --- | ---: | --- | ---: | --- |']
    questions = dict(fixed_auto='Full adaptive system against automatic execution at fixed times',
                     static='Full system against keeping the initial DH stock hedge to expiry',
                     scheduled='Extra intraday opportunities with the same two scheduled consultations and Gate 2',
                     original='Guaranteeing two consultations within the existing adaptive system')
    for key,row in pair.iterrows():
        lines.append(f'| {NAMES[key]} | {row.difference:+.3f} | [{row.paired_lower:+.3f}, {row.paired_upper:+.3f}] | '
                     f'{row.improvement_percent:+.2f}% | {questions[key]} |')
    lines += ['', '### Practical claim versus B', '',
              '| Prespecified condition | Observed | Verdict |', '| --- | ---: | --- |']
    for key, check_text, value in (
        ('risk_reduction','At least 10% lower cumulative ES95',f'{b.improvement_percent:+.2f}%'),
        ('paired_uncertainty','A-minus-B upper bound below zero',f'{b.paired_upper:+.3f}'),
        ('fees','Fee increase at most 0.02 per issue',f'{b.fee_delta_per_issue:+.4f}'),
        ('calls','DH call increase at most five per issue',f'{b.call_delta_per_issue:+.2f}'),
    ):
        lines.append(f'| {check_text} | {value} | {"Pass" if decision["claim_checks"][key] else "Miss"} |')

    activity_a, activity_b = (metrics.loc[key] for key in ('final','original'))
    scheduled_slots = int(activity_a.scheduled_calls_total)
    lines += ['', '## Reviews, orders and fills', '',
              f'A consulted DH at all {scheduled_slots:,} scheduled issue quotes. Gate 2 declined '
              f'{int(scheduled_slots-activity_a.scheduled_approvals_total):,} of those proposals. '
              f'A had {int(activity_a.scheduled_alert_collisions_total):,} coincident scheduled checks and detector alerts, '
              f'each with one consultation and one Gate 2 decision. B skipped '
              f'{int(scheduled_slots-activity_b.scheduled_calls_total):,} scheduled consultations. A recorded '
              f'{int(activity_a.scheduled_fills_total-activity_b.scheduled_fills_total):,} more scheduled fills than B. '
              f'A made {int(activity_a.off_schedule_proposals_total):,} off-schedule proposals, '
              f'with {int(activity_a.off_schedule_fills_total):,} resulting fills. '
              f'Compared with C, A spent {c.fee_delta_per_issue:+.4f} in fees and used {c.call_delta_per_issue:+.2f} '
              'actual DH calls per issue. '+link(out/'costs.csv','Detailed counts and means'), '',
              '| Policy | Scheduled calls | Scheduled fills | Off-schedule proposals | Off-schedule fills |',
              '| --- | ---: | ---: | ---: | ---: |']
    for key,row in metrics.iterrows():
        lines.append(f'| {NAMES[key]} | {int(row.scheduled_calls_total):,} | {int(row.scheduled_fills_total):,} | '
                     f'{int(row.off_schedule_proposals_total):,} | {int(row.off_schedule_fills_total):,} |')
    pick = protocol['trace']
    lines += ['', '## Figures for the paper and slides', '',
              f'![Outcomes and differences]({Path(os.path.relpath(graph/"policy_outcomes.png",log.parent)).as_posix()})','',
              f'The bars compare cumulative ES95 after fees on a common scale. The paired point-and-interval panel uses zero '
              f'for equal risk. Final A’s ES95 is {a.es95:.3f}. The comparison with C isolates the added intraday opportunities '
              'under the same scheduled consultations and order rule. '
              +link(graph/'policy_outcomes.svg','Editable SVG')+' · '+link(out/'scorecard.csv','Scorecard source'), '',
              f'![Aligned shock and holdings]({Path(os.path.relpath(graph/"shock_trace.png",log.parent)).as_posix()})','',
              f'The panels share minute on the horizontal axis and follow one price jump and reversal in issue {pick["issue"]}, '
              f'history {pick["history"]}. At minute {check}, A consulted for {picked.actual_target:.4f} shares and {action}. '
              f'A held {picked.filled_position:.4f} shares afterward. At that quote C also consulted, {contrast}, and held '
              f'{twice.filled_position:.4f}. The chart distinguishes detector alerts, target proposals '
              'and executed shares. E carries its opening hedge through the window. '
              +link(graph/'shock_trace.svg','Editable SVG')+' · '+link(out/'trace_actions.csv','Plotted trace source'), '',
              '## Accounting and verification', '',
              'The underlying stays continuous across issues. Every new book starts flat at an issue spot and strike of 100. '
              'The issue-open quote is its first detector reference. Later opens reference the previous close. A fee of 0.1% '
              'applies once to filled stock value. A zero-size order has zero fee. The position is marked at maturity and '
              'the call is cash-settled once. Closing stock is valued without a liquidation fee. D automatically executes the '
              'target at the two fixed times. E executes only its entry target, then holds the stock to expiry.', '',
              f'The {smoke["histories"]}-history smoke replay matched the existing B and C decisions and final books on the '
              f'same quotes. It included {smoke["scheduled_collision_rows"]:,} coincident checks and alerts in A. All '
              f'{len(NAMES)*protocol["issues"]*protocol["histories"]:,} final issue ledgers reconciled. The audit verified '
              '60 scheduled consultations for A, 60 total for C and D, one for E with constant post-entry holdings, and '
              'frozen hashes before and after the run. Scores and paired intervals were rebuilt from the saved history ledger. '
              +link(out/'verification.json','Machine-readable verification')+' · '+link(out/'contract_ledgers.csv','Contract ledgers')
              +' · '+link(out/'history_ledgers.csv','Matched history ledgers'), '',
              f'Smoke replay took {smoke["wall_seconds"]:.2f} seconds for the five-policy timed pass. The formal simulation and '
              f'ledger writing took {audit["wall_seconds"]:.1f} seconds. Run these commands from the project directory with '
              'the packages in requirements.txt. For a rerun supply fresh `--output`, `--graph` and `--log` paths.', '',
              '```powershell', 'python -B -u src/final_round8.py run',
              'python -B src/long_horizon_notebook.py', 'python -B -u src/final_round8.py report', '```','',
              'The Windows workspace used this environment. Substitute `& $round8Python` for `python` in the commands above.',
              '',
              '```powershell',
              "$lab = (Resolve-Path '../..').Path",
              "$round8Python = Join-Path $lab '.venv-demo/Scripts/python.exe'",
              "$env:PYTHONPATH = (Join-Path $lab 'tmp/step1-torch') + ';' + (Join-Path $lab 'tmp/step1-scipy') + ';' + (Join-Path $lab 'tmp/round3-deps')",
              '```','',
              'The report command reads the saved replay. '
              +link(PROJECT_ROOT/'Adaptive_Hedging_Research_Report.ipynb','Research notebook')]
    notebook = out/'notebook_check.json'
    if (out/'legacy_smoke/smoke.json').is_file():
        lines += ['', 'A separate smoke read-back also matched B and C to the original diagnostic replay on the '
                  'same quotes, including exact Gate 2 inputs, orders and ending accounts. '
                  +link(out/'legacy_smoke/smoke.json','Direct legacy replay check')]
    if notebook.is_file():
        verified = read_json(notebook)
        lines += ['', f'The saved notebook executed {verified["code_cells"]} code cells in a fresh kernel and embedded '
                  f'{verified["embedded_pngs"]} figures. '+link(notebook,'Notebook execution check')]
    lines += ['', '## Closing interpretation', '',
              f'A guarantees access to DH twice daily and can react at unscheduled quotes. It averaged {a.calls_per_issue:.2f} '
              f'actual DH calls and {a.fees_per_issue:.4f} in fees per issue. {NAMES[best_key]} led this synthetic sample. '
              'All estimates depend on the chosen market law and the frozen policies. The experiment uses simulated stock '
              'quotes, theoretical marks and simplified execution. It supplies no real-market or investable-return estimate.', '']
    log.parent.mkdir(parents=True,exist_ok=True)
    log.write_text('\n'.join(lines),encoding='utf-8')
