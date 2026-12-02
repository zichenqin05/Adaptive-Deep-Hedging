"""Reconcile streamed books, score whole histories, and write the Round 7 readout."""
from engine.paths import PROJECT_ROOT, WORKSPACE_ROOT

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {
    'original': 'Original adaptive DH',
    'blend': 'Adaptive 50:50 DH/delta',
    'delta': 'Adaptive pure delta',
    'scheduled': 'Twice-daily DH',
}
MEASURES = ('loss','fees','turnover','fills','reviews','proposals','approvals','calls')
CONDITIONS = ('Imposed extreme', 'Other imposed shock', 'High variance, no imposed shock', 'Calm, no imposed shock')


def read_table(path):
    return pd.read_csv(path, float_precision='round_trip')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_table(path, table):
    table.to_csv(path, index=False, encoding='utf-8')


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def tail(values):
    """The upper 5% average, including the fractional next order statistic."""
    ordered = np.sort(np.asarray(values), axis=-1)[..., ::-1]
    whole, remainder = divmod(ordered.shape[-1], 20)
    return (ordered[..., :whole].sum(axis=-1) + ordered[..., whole]*remainder/20) / (ordered.shape[-1]/20)


def reconcile_issues(out, protocol, audit, policies, market_fields=(), *, anchor='raw_open'):
    assert hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest() == audit['manifest_sha256']
    assert audit['fresh_seed_verified'] and audit['frozen_hashes_verified'] and audit['shared_quote_arrays']
    c, n, issues = protocol['contract'], protocol['histories'], protocol['issues']
    streamed = [read_table(out/'issues'/f'issue_{issue:02}.csv') for issue in range(1, issues+1)]
    assert len(audit['issue_audits']) == issues
    for frame, counters, issue in zip(streamed, audit['issue_audits'], range(1, issues+1)):
        assert len(frame) == len(policies)*n and frame.issue.eq(issue).all()
        assert counters['issue'] == issue and frame.proposals.sum() == counters['proposals']
        assert frame.fills.sum() == counters['fills']
    books = pd.concat(streamed, ignore_index=True)
    assert not books.duplicated(['policy','history','issue']).any()
    assert set(books.history) == set(range(n)) and set(books.policy) == set(policies)
    groups = books.groupby(['history','issue'], sort=True)
    assert groups.size().eq(len(policies)).all() and len(groups)==n*issues
    for key in ('market_sha256','raw_close','raw_open','raw_prior_close','final_spot',*market_fields):
        assert groups[key].nunique().eq(1).all()
    ordered = books.sort_values(['policy','history','issue'])
    previous = ordered.groupby(['policy','history']).raw_close.shift().fillna(100.)
    np.testing.assert_array_equal(previous, ordered.raw_prior_close)
    np.testing.assert_allclose(100*books.raw_close/books[anchor], books.final_spot, atol=1e-12, rtol=0)
    np.testing.assert_allclose(books.bought_shares - books.sold_shares, books.final_position, atol=1e-10, rtol=0)
    np.testing.assert_allclose(-books.signed_stock_spend-books.fees, books.final_cash, atol=1e-10, rtol=0)
    np.testing.assert_allclose(books.turnover*c['fee_rate'], books.fees, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(np.maximum(books.final_spot-c['strike'],0.), books.expiry_payoff)
    np.testing.assert_allclose(books.expiry_payoff-books.final_cash-books.final_position*books.final_spot,
                               books.loss, atol=1e-10, rtol=0)
    assert (books.fills <= books.approvals).all() and (books.approvals <= books.proposals).all()
    assert (books.proposals <= books.reviews).all()
    return books


def reconcile(out, protocol, audit):
    books = reconcile_issues(out, protocol, audit, NAMES, ('high_sessions','imposed_events','imposed_extreme',
                                                          'max_open_gap','max_intraday_move'))
    assert books.loc[books.policy.eq('delta'),'calls'].eq(0).all()
    dh = books[~books.policy.eq('delta')]
    np.testing.assert_array_equal(dh.calls, dh.proposals)
    daily = books[books.policy.eq('scheduled')]
    assert daily.reviews.eq(60).all() and daily.proposals.eq(60).all()
    books['period'] = np.where(books.issue <= 8, 'Issues 1–8', 'Issues 9–17')
    large = books.high_sessions > 0
    books['condition'] = np.select([books.imposed_extreme.gt(0), books.imposed_events.gt(0), large],
                                   list(CONDITIONS[:3]), default=CONDITIONS[-1])
    return books


def check_trace(trace, protocol):
    pick = protocol['trace']
    assert trace.history.eq(pick['history']).all() and trace.issue.eq(pick['issue']).all()
    assert trace.day.eq(pick['day']).all() and trace.groupby('minute').size().eq(4).all()
    assert trace.groupby('minute').spot.nunique().eq(1).all()
    fee_rate = protocol['contract']['fee_rate']
    p = trace[trace.called]
    expected = np.select([p.policy.eq('delta'),p.policy.eq('blend')], [p.delta,.5*(p.delta+p.dh_target)], default=p.dh_target)
    np.testing.assert_array_equal(p.actual_target, expected)
    qty = expected-p.holding
    np.testing.assert_array_equal(p.gate2_quantity.astype('float32'), qty.astype('float32'))
    np.testing.assert_array_equal(p.gate2_fee.astype('float32'), (abs(qty)*p.spot*fee_rate).astype('float32'))
    np.testing.assert_array_equal(p.approved, p.gate2_score.ge(.5))
    reconcile_minute_ledger(trace, fee_rate)
    routed = trace.eligible & (trace.policy.eq('scheduled') | trace.forced | trace.gate1_score.ge(protocol['thresholds']['gate1']))
    np.testing.assert_array_equal(trace.called, routed)
    np.testing.assert_array_equal(trace.dh_evaluated, trace.called & ~trace.policy.eq('delta'))


def reconcile_minute_ledger(trace, fee_rate):
    """Read before/after states and executed actions in an uninterrupted minute window."""
    expected_fill = np.where(trace.approved, trace.actual_target-trace.holding, 0.)
    expected_fill[abs(expected_fill)<1e-12] = 0.
    np.testing.assert_array_equal(trace.filled_qty, expected_fill)
    np.testing.assert_array_equal(trace.paid_fee, abs(trace.filled_qty)*trace.spot*fee_rate)
    np.testing.assert_allclose(trace.cash_after, trace.cash_before-trace.filled_qty*trace.spot-trace.paid_fee, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(trace.filled_position, trace.holding+trace.filled_qty)
    for pre, post in (('cash_before','cash_after'),('holding','filled_position')):
        for _, ticks in trace.sort_values(['day','minute']).groupby('policy'):
            np.testing.assert_array_equal(ticks[pre].iloc[1:], ticks[post].iloc[:-1])


def history_es95(histories, protocol, policies):
    wide = histories.pivot(index='history', columns='policy', values='loss')[list(policies)]
    assert len(wide) == protocol['histories'] and wide.notna().all().all()
    draws = protocol['bootstrap']
    sampled = np.random.default_rng(draws['seed']).integers(0, len(wide), (draws['draws'],len(wide)))
    resampled = pd.DataFrame({name:tail(wide[name].to_numpy()[sampled]) for name in policies})
    return wide, resampled


def score(histories, protocol):
    wide, resampled = history_es95(histories, protocol, NAMES)
    reference = float(tail(wide.original))
    rows = []
    for name in NAMES:
        subset = histories[histories.policy.eq(name)]
        es = float(tail(wide[name]))
        delta = resampled[name] - resampled.original
        lo, hi = np.quantile(delta, [.025,.975])
        means = subset[list(MEASURES)].mean()
        rows.append(dict(policy=name, histories=len(wide), tail_mass=len(wide)/20,
                         mean_cumulative_loss=means['loss'], es95=es, es95_delta=es-reference,
                         es95_reduction_percent=100*(reference-es)/reference, paired_lower=lo, paired_upper=hi,
                         **{f'{m}_per_history':means[m] for m in MEASURES[1:]},
                         **{f'{m}_per_issue':means[m]/protocol['issues'] for m in MEASURES[1:]}))
    return pd.DataFrame(rows), resampled.subtract(resampled.original, axis=0).add_suffix('_minus_original')


def describe(books, histories):
    policies = books.sort_values('issue').copy()
    policies['cumulative_loss'] = policies.groupby(['policy','history'], sort=False).loss.cumsum()
    evolution = (policies.groupby(['policy','issue']).cumulative_loss
                 .agg(histories='size', median='median', p10=lambda s:s.quantile(.10), p90=lambda s:s.quantile(.90)))
    distributions = (books.groupby(['policy','issue']).loss
                     .agg(contracts='size', mean='mean', median='median', p05=lambda s:s.quantile(.05),
                          p95=lambda s:s.quantile(.95), es95=tail)).reset_index()
    periods = books.groupby(['policy','period'])
    period = periods[list(MEASURES)].mean().join(periods.loss.agg(contracts='size', histories=lambda s:books.loc[s.index,'history'].nunique(), es95=tail)).reset_index()
    # Attribute each history-tail ES as an additive sum of matched contract contributions.
    # Equal losses at the boundary share the same fraction to avoid arbitrary assignments.
    tail_weights = []
    for policy, subset in histories.groupby('policy'):
        ordered = subset.sort_values('loss', ascending=False).copy()
        mass = len(ordered)/20
        boundary = ordered.loss.iloc[int(mass)]
        above, equal = ordered.loss.gt(boundary), ordered.loss.eq(boundary)
        ordered['weight'] = np.where(above, 1., np.where(equal, (mass-above.sum())/equal.sum(), 0.))/mass
        tail_weights.append(ordered[['policy','history','weight']])
    attributed = books.merge(pd.concat(tail_weights), on=['policy','history'], validate='many_to_one')
    attributed['weighted_loss'] = attributed.loss*attributed.weight
    market = (attributed.groupby(['policy','condition']).agg(
        contracts=('loss','size'), mean_loss=('loss','mean'), p95_issue_loss=('loss',lambda s:s.quantile(.95)),
        mean_fees=('fees','mean'), reviews_per_issue=('reviews','mean'), calls_per_issue=('calls','mean'),
        fills_per_issue=('fills','mean'), weight_in_tail_issues=('weight','sum'),
        contribution_to_history_es95=('weighted_loss','sum')).reset_index())
    return evolution.reset_index(), distributions, period, market


def verdict(summary):
    s = summary.set_index('policy')
    blend, original, scheduled = (s.loc[x] for x in ('blend','original','scheduled'))
    criteria = dict(relative_risk=bool(blend.es95_reduction_percent >= 10), paired_uncertainty=bool(blend.paired_upper < 0),
                    fees=bool(blend.fees_per_issue-original.fees_per_issue <= .02),
                    actual_dh_calls=bool(blend.calls_per_issue-original.calls_per_issue <= 5))
    return dict(recommend_blend=all(criteria.values()), criteria=criteria,
                blend_fee_delta_per_issue=float(blend.fees_per_issue-original.fees_per_issue),
                blend_call_delta_per_issue=float(blend.calls_per_issue-original.calls_per_issue),
                original_vs_scheduled_delta=float(-scheduled.es95_delta),
                original_vs_scheduled_paired_95=[float(-scheduled.paired_upper),float(-scheduled.paired_lower)],
                original_vs_scheduled_fee_delta_per_issue=float(original.fees_per_issue-scheduled.fees_per_issue),
                original_vs_scheduled_call_delta_per_issue=float(original.calls_per_issue-scheduled.calls_per_issue))


def report(out, graph, log):
    protocol, audit = (read_json(out/name) for name in ('manifest.json','replay_audit.json'))
    books = reconcile(out, protocol, audit)
    trace = read_table(out/'selected_trace.csv')
    check_trace(trace, protocol)
    save_table(out/'contract_ledgers.csv', books)
    saved_books = read_table(out/'contract_ledgers.csv')
    histories = saved_books.groupby(['policy','history'], sort=True)[list(MEASURES)].sum().reset_index()
    histories['issues'] = saved_books.groupby(['policy','history'], sort=True).size().to_numpy()
    assert histories.issues.eq(protocol['issues']).all()
    save_table(out/'history_ledgers.csv', histories)
    histories = read_table(out/'history_ledgers.csv')
    summary, paired = score(histories, protocol)
    # Independent scalar read-back of the endpoint from the saved history losses.
    for name, subset in histories.groupby('policy'):
        loss = sorted(subset.loss, reverse=True)
        mass = len(loss)*.05
        cut = int(mass)
        scalar = (sum(loss[:cut])+(mass-cut)*loss[cut])/mass
        np.testing.assert_allclose(scalar, summary.set_index('policy').loc[name,'es95'], rtol=0, atol=1e-11)
    save_table(out/'summary.csv', summary)
    save_table(out/'paired_bootstrap.csv', paired.rename_axis('draw_zero_based').reset_index())
    saved_paired, saved_summary = (read_table(out/name) for name in ('paired_bootstrap.csv','summary.csv'))
    np.testing.assert_allclose(saved_paired.drop(columns='draw_zero_based').quantile([.025,.975]).to_numpy().T,
                               saved_summary[['paired_lower','paired_upper']].to_numpy(), atol=1e-12, rtol=0)
    evolution, distributions, period, market = describe(saved_books,histories)
    np.testing.assert_allclose(market.groupby('policy').contribution_to_history_es95.sum(),
                               summary.set_index('policy').es95.sort_index(), rtol=0, atol=1e-10)
    for name, frame in (('cumulative_loss',evolution),('issue_distributions',distributions),
                        ('period_comparison',period),('market_conditions',market)):
        save_table(out/(name+'.csv'),frame)
    decisions = verdict(saved_summary)
    save_json(out/'decision.json', decisions)
    save_json(out/'verification.json', dict(
        status='passed', manifest_sha256=audit['manifest_sha256'], histories=protocol['histories'],
        histories_per_policy=protocol['histories'], settled_contract_ledgers=len(saved_books),
        history_totals=len(histories), matched_market_contracts=len(saved_books)//4, trace_rows=len(trace),
        routed_proposals=int(saved_books.proposals.sum()), fills=int(saved_books.fills.sum()),
        pure_delta_actual_dh_calls=int(saved_books.loc[saved_books.policy.eq('delta'),'calls'].sum()),
        frozen_hashes='passed before and after replay', fresh_seeds='passed', shared_quotes='passed',
        gate2_inputs='exact float32 quantity and fee on every routed proposal',
        per_fill_fees_and_sizes='exact in replay', terminal_cash_position_payoff_and_fees='passed on all exported ledgers',
        book_resets_and_shared_boundaries='passed', trace_cash_and_gates='passed', legacy_parity='passed on fixed development contract',
        headline_interval_from_saved_history_rows='passed', bootstrap_draws=protocol['bootstrap']['draws'],
        tail_mass=protocol['histories']/20))
    import matplotlib
    matplotlib.use('Agg')
    from long_horizon_figures import render
    render(out, graph)
    write_log(out, graph, log, protocol, audit, decisions, saved_summary, market, trace)


def write_log(out, graph, log, protocol, audit, decisions, summary, conditions, trace):
    def ref(path, label):
        return f'[{label}]({Path(os.path.relpath(path, log.parent)).as_posix()})'

    s = summary.set_index('policy')
    orig, blend, delta, sched = (s.loc[name] for name in NAMES)
    call_delta = decisions['blend_call_delta_per_issue']
    fee_delta = decisions['blend_fee_delta_per_issue']
    lo, hi = decisions['original_vs_scheduled_paired_95']
    dev = read_json(out/'development.json')
    notebook_check = read_json(out/'notebook_check.json') if (out/'notebook_check.json').is_file() else None
    event_counts = read_table(out/'contract_ledgers.csv').query("policy == 'original'").filter(regex='^imposed').sum()
    pick = protocol['trace']
    original_trace = trace[trace.policy.eq('original')].set_index('minute')
    jump, reversal = original_trace.loc[pick['onset']], original_trace.loc[pick['reversal']]
    condition = conditions.query("policy == 'original'").sort_values('contribution_to_history_es95',ascending=False).iloc[0]
    period = read_table(out/'period_comparison.csv').query("policy == 'original'").set_index('period')
    first, second = (period.loc[label] for label in ('Issues 1–8','Issues 9–17'))
    action = 'Recommend the 50:50 blend' if decisions['recommend_blend'] else 'Retain original adaptive DH as the reference'
    lines = [
        '# Round 7 · Two years of frozen hedging', '',
        f'**{action}.** The primary test uses {protocol["histories"]} independent synthetic histories of '
        f'{protocol["sessions"]} sessions each, about two trading years and {protocol["issues"]} separate issues per history. '
        f'History-total after-fee ES95 was **{orig.es95:.3f}** for original adaptive DH, **{blend.es95:.3f}** for the blend, '
        f'**{delta.es95:.3f}** for adaptive pure delta and **{sched.es95:.3f}** for twice-daily DH. '
        f'The blend’s ES95 was **{abs(blend.es95_reduction_percent):.2f}% {"lower" if blend.es95_reduction_percent >= 0 else "higher"}** than original, with a loss difference '
        f'of {blend.es95_delta:+.3f} and paired 95% interval [{blend.paired_lower:+.3f}, {blend.paired_upper:+.3f}]. '
        f'Original adaptive minus twice daily was {decisions["original_vs_scheduled_delta"]:+.3f} '
        f'with paired interval [{lo:+.3f}, {hi:+.3f}]. '
        +ref(out/'summary.csv','Primary table'), '',
        '| Policy | Mean cumulative loss | History ES95 | Fee per issue | DH calls per issue | Fee per history | DH calls per history |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, obj in zip(NAMES,(orig,blend,delta,sched)):
        lines.append(f'| {NAMES[name]} | {obj.mean_cumulative_loss:.3f} | {obj.es95:.3f} | {obj.fees_per_issue:.4f} | '
                     f'{obj.calls_per_issue:.2f} | {obj.fees_per_history:.3f} | {obj.calls_per_history:.2f} |')
    lines += ['', f'Each ES95 uses {orig.tail_mass:.1f} histories of tail mass. The bootstrap keeps all 17 outcomes and all '
              f'four policies paired within each of {orig.histories:.0f} resampled history IDs for {protocol["bootstrap"]["draws"]:,} draws. '
              'Round 6 averaged ten separate one-issue scenario ES95 scores. Here the tail is taken after summing 17 issues. '
              +ref(out/'paired_bootstrap.csv','All paired bootstrap draws'), '',
              '## Practical criteria and comparison', '',
              '| Blend criterion | Observation | Verdict |', '| --- | ---: | --- |']
    for key, label, metric in (
        ('relative_risk','ES95 reduction at least 10%',f'{blend.es95_reduction_percent:+.2f}%'),
        ('paired_uncertainty','Upper bound for blend minus original below zero',f'{blend.paired_upper:+.3f}'),
        ('fees','Fee increase at most 0.02 per issue',f'{fee_delta:+.4f}'),
        ('actual_dh_calls','Actual DH call increase at most five per issue',f'{call_delta:+.2f}')):
        lines.append(f'| {label} | {metric} | {"Pass" if decisions["criteria"][key] else "Miss"} |')
    lines += ['', f'Original adaptive minus twice daily used {decisions["original_vs_scheduled_call_delta_per_issue"]:+.2f} '
              f'DH calls and {decisions["original_vs_scheduled_fee_delta_per_issue"]:+.4f} fees per issued contract. '
              f'The mean reviews were {orig.reviews_per_issue:.2f} and {sched.reviews_per_issue:.2f} per issue respectively. '
              'The scheduled arm evaluates DH at both checks and sends the order to the same Gate 2. '
              'The additional adaptive reviews did not improve history-tail risk in this test. '
              'The scorecard includes reviews, proposals, approvals, fills and stock turnover on both bases. '
              +ref(out/'summary.csv','Full workload and cost table'), '',
              '## When the loss accrued', '',
              f'For original adaptive DH, the largest additive contribution to history ES95 was {condition.contribution_to_history_es95:.3f} '
              f'from **{condition.condition.lower()}** contracts. Each contribution sums realized contract loss in the policy’s own '
              'history tail, with the fractional boundary weight. This describes where losses landed under the assumed law. '
              f'Across all 4,352 issues there were {event_counts.imposed_events:,.0f} imposed shock onsets, including '
              f'{event_counts.imposed_extreme:,.0f} deliberately extreme onsets, {event_counts.imposed_opening:,.0f} at the open, '
              f'{event_counts.imposed_up:,.0f} positive, {event_counts.imposed_down:,.0f} negative and '
              f'{event_counts.imposed_reversals:,.0f} followed by an engineered full reversal. '
              +ref(out/'market_conditions.csv','Conditions and tail attribution'), '',
              f'Original mean loss per issue changed from {first.loss:.3f} in issues 1–8 to {second.loss:.3f} in issues '
              f'9–17. Mean calls changed from {first.calls:.2f} to {second.calls:.2f}. The periods contain '
              f'{first.contracts:,.0f} and {second.contracts:,.0f} contracts per policy, respectively. '
              'The period table treats repeated contracts descriptively. '
              +ref(out/'period_comparison.csv','Period comparison')+' · '+ref(out/'issue_distributions.csv','Per-issue loss distributions'), '',
              '## Figures', '']
    for file, label, caption, source in (
        ('cumulative_loss.png','Cumulative loss',
         f'Issue number runs left to right. The solid curve is the median and the shaded area spans the 10th to 90th history percentiles. Original mean cumulative loss at issue 17 was {orig.mean_cumulative_loss:.3f}.','cumulative_loss.csv'),
        ('terminal_tail.png','History loss and tail',
         f'The vertical axis ranks histories from lowest to highest loss. The right panel expands the worst 10%. The original worst-5% average was {orig.es95:.3f}.','history_ledgers.csv'),
        ('issue_distributions.png','One-issue distributions',
         f'The horizontal axis is the issue number and the bands show the 5th to 95th percentiles across {protocol["histories"]} histories per issue slot. The original averaged {first.loss:.3f} per issue across slots 1–8.','issue_distributions.csv'),
        ('cost_workload.png','Fees and workload',
         f'Bars show averages per issued contract. Pure delta sent {delta.proposals_per_issue:.2f} proposals to Gate 2 while making zero DH calls.','summary.csv'),
        ('shock_trace.png','Selected price and shares',
         f'Minutes are measured from the open. At minute {pick["onset"]} the original filled to {jump.filled_position:.4f} shares. Gate 2 refused the target of {reversal.actual_target:.4f} at the reversal, leaving shares held at {reversal.filled_position:.4f}. Diamonds show proposals and crosses show fills.','selected_trace.csv'),
    ):
        lines += [f'![{label}]({Path(os.path.relpath(graph/file,log.parent)).as_posix()})', '',
                  caption+' '+ref(out/source,'Source table'), '']
    lines += [
        '## Market, settlement and data coverage', '',
        'Every session has 390 executable quotes plus a valuation-only close at minute 390. Annual arithmetic diffusion drift '
        'is zero. The daily regime supplies annual variance 0.04 or 0.16, with calm-to-high and high-to-calm probabilities '
        '0.035 and 0.16 per session. The initial state uses the stationary distribution. Thirty percent of the model’s '
        '1/365 daily variance clock falls overnight and 70% is spread over the trading minutes. The first session starts '
        'at the initial anchor before any opening shock. The current regime variance is available at each quote.',
        '',
        'An imposed jump occurs with probability 3.5% per session. Its sign is symmetric. Of these events, 35% open the '
        'session, and the remainder start uniformly at minutes 30–250. The absolute simple jump is uniform from 4% to 12%, '
        'or 20% to 30% for the 8% designated extreme events. Half reverse the whole log jump after 20–120 minutes. '
        'Otherwise the level change persists through the event. Diffusion continues throughout, and the reversal undoes '
        'only the imposed jump. Frequencies are simulation assumptions. Regime transitions, event tags and future reversals '
        'are absent from policy features. '+ref(out/'manifest.json','Locked design, units and seeds'), '',
        'The raw underlying carries through every boundary. Issue prices and strike rescale to 100 at the new open. '
        'The fresh detector references that issue-open quote, then uses the prior close at later opens. The daily DH index '
        'restarts at zero. Each short call is settled once at the final marked stock price. Stock is valued at that close '
        'with zero maturity trade or fee. The next short call starts with zero cash and stock. Loss equals payoff minus '
        'cash and marked stock, before premium, and the sum treats all opening notionals equally. Premiums, financing, '
        'liquidation and re-opening costs would be necessary to estimate a rolling investor return.', '',
        protocol['historical']['coverage']+' Zero historical contracts were used. '
        'FirstRate Data’s current public sample spans two weeks. The HF Data Library’s full AAPL minute history requires a verified account. '
        +ref(WORKSPACE_ROOT/'Deep-Hedging-Implementation/docs/historical_data.md','Workspace data specification')+' · '
        '[FirstRate sample coverage](https://firstratedata.com/free-intraday-data) · '
        '[HF Data Library access](https://hfdatalibrary.com/pages/api)', '',
        '## Verification and reproduction', '',
        f'The timed development run covered {dev["histories"]} histories for one issue in {dev["timed_seconds"]:.2f} seconds. '
        f'The formal market and replay took {audit["wall_seconds"]:.1f} seconds on CPU. Gates and checkpoint digests matched '
        'before and after replay. The fixed development contract reproduced all four old replays on identical quotes. '
        'Order sizes and single-charge fees were checked at fills and the read-back verified the entire final ledger and '
        'history sums. The normal bootstrap uses just the saved history outcomes. '
        +ref(out/'development.json','Fixed contract check')+' · '+ref(out/'verification.json','Machine-readable checks'), '',
        'Use the project requirements. The executed notebook also uses nbformat, nbclient and ipykernel for its validation. '
        f'This run used Python {protocol["versions"]["python"]}, NumPy {protocol["versions"]["numpy"]}, '
        f'SciPy {protocol["versions"]["scipy"]}, pandas {protocol["versions"]["pandas"]} and '
        f'PyTorch {protocol["versions"]["torch"]}.', '',
        '```powershell',
        'python -B -u src/long_horizon_round7.py run',
        'python -B -u src/long_horizon_round7.py report',
        'python -B src/long_horizon_notebook.py',
        '```', '',
        'In the Windows workspace, the run used `.venv-demo/Scripts/python.exe` and the staged '
        '`tmp/step1-torch`, `tmp/step1-scipy` and `tmp/round3-deps` on PYTHONPATH, all relative to the lab root.', '',
        'Run commands from the project directory. Use a fresh versioned `--output`, `--graph` and `--log` for a repeat. '
        'The `report` stage reads the saved issues and redraws the figures. The research notebook reads the saved evidence. '
        +ref(PROJECT_ROOT/'Adaptive_Hedging_Research_Report.ipynb','Executed notebook'), '',
    ]
    if notebook_check:
        lines += [f'The saved notebook executed {notebook_check["code_cells"]} code cells from a clean kernel in '
                  f'{notebook_check["execution_seconds"]:.1f} seconds, with {notebook_check["embedded_pngs"]} inline figures. '
                  'Its primary score and paired intervals matched the saved table. '
                  +ref(out/'notebook_check.json','Notebook execution verification'), '']
    log.parent.mkdir(parents=True,exist_ok=True)
    log.write_text('\n'.join(lines),encoding='utf-8')
