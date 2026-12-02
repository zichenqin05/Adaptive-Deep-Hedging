"""Recompute paper statistics from archived ledgers without loading a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POLICIES = dict(A='fixed_auto', B='daily_close', C='final', D='close_anchored')
CONTRASTS = ('D-B', 'D-C', 'A-B')


def csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def es95(loss):
    # For 256 histories, use the worst 12 and 0.8 of the next worst.
    ranks = np.sort(loss, axis=-1)[..., ::-1]
    mass = ranks.shape[-1] * 0.05
    whole = int(mass)
    return (ranks[..., :whole].sum(axis=-1) + (mass - whole) * ranks[..., whole]) / mass


def audit_standard(folder):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    assert (manifest['seed'], manifest['histories'], manifest['issues'], manifest['sessions']) == (15101, 256, 17, 510)
    assert not any(manifest['imposed_events'].values()) and manifest['market']['daily_event_probability'] == 0
    assert manifest['bootstrap']['seed'] == 15102 and manifest['bootstrap']['draws'] == 5000
    contracts, histories = (csv(folder / f'{level}_ledgers.csv') for level in ('contract', 'history'))
    assert not contracts.duplicated(['policy', 'history', 'issue']).any()
    assert len(contracts) == 4 * 256 * 17 and contracts['issue'].nunique() == 17
    assert histories['issues'].eq(17).all()
    paired_contracts = contracts.groupby(['history', 'issue'])
    for field in ['market_sha256', 'raw_prior_close', 'raw_open', 'raw_close', 'entry_position', 'entry_fee', 'final_spot']:
        assert paired_contracts[field].nunique().eq(1).all(), field
    np.testing.assert_allclose(contracts.fees, .001 * contracts.turnover, atol=1e-12, rtol=0)
    np.testing.assert_allclose(contracts.loss, contracts.expiry_payoff + contracts.fees - contracts.stock_gain, atol=1e-10, rtol=0)
    metrics = ['loss', 'fees', 'turnover', 'fills', 'calls', 'close_calls', 'close_declines']
    totals = contracts.groupby(['policy', 'history'])[metrics].sum()
    np.testing.assert_allclose(totals, histories.set_index(['policy', 'history']).sort_index()[metrics], atol=1e-8, rtol=0)

    wide = histories.pivot(index='history', columns='policy', values='loss')[list(POLICIES.values())]
    np.testing.assert_array_equal(wide.index, np.arange(256))
    loss = wide.to_numpy().T
    estimates = dict(zip(POLICIES, es95(loss)))
    indices = np.random.default_rng(15102).integers(0, 256, size=(5000, 256))
    bootstrap = dict(zip(POLICIES, es95(loss[:, indices])))
    stored = csv(folder / 'paired_bootstrap.csv')
    np.testing.assert_array_equal(stored.draw_zero_based, np.arange(5000))
    comparisons = csv(folder / 'comparisons.csv').set_index('contrast')
    pairs = {}
    for contrast in CONTRASTS:
        left, right = contrast.split('-')
        draws = bootstrap[left] - bootstrap[right]
        difference = estimates[left] - estimates[right]
        lower, upper = np.quantile(draws, [.025, .975])
        np.testing.assert_allclose(draws, stored[contrast], atol=1e-11, rtol=0)
        np.testing.assert_allclose(-100 * draws / bootstrap[right], stored[contrast + '_improvement_pct'], atol=1e-11, rtol=0)
        np.testing.assert_allclose([difference, lower, upper], comparisons.loc[contrast, ['es95_difference', 'paired_lower', 'paired_upper']].to_numpy(float), atol=1e-11, rtol=0)
        pairs[contrast] = dict(difference=difference, lower=lower, upper=upper,
                               reduction_percent=-100 * difference / estimates[right])

    scorecard = csv(folder / 'scorecard.csv').set_index('policy')
    activity = histories.groupby('policy')[metrics[1:]].mean() / 17
    np.testing.assert_allclose(activity, scorecard.loc[activity.index, [field + '_per_issue' for field in metrics[1:]]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(list(estimates.values()), scorecard.loc[list(POLICIES.values()), 'cumulative_es95'], atol=1e-11, rtol=0)
    trace = csv(folder / 'selected_trace.csv')
    assert trace.history.eq(manifest['trace']['history']).all()
    selected = trace.loc[(trace.day.eq(4) & trace.minute.eq(390)) | (trace.day.eq(5) & trace.minute.eq(0))]
    example = {}
    for label, policy in POLICIES.items():
        close, opening = selected.loc[selected.policy.eq(policy)].sort_values('day').to_dict('records')
        example[label] = dict(close=close['filled_position'], opening=opening['filled_position'],
                              opening_called=opening['called'], opening_filled=opening['filled_qty'])
    return dict(es95=estimates, comparisons=pairs, activity=activity.rename(index={v:k for k,v in POLICIES.items()}).to_dict('index'),
                example=example, history_count=256, contracts_per_history=17, tail_mass=12.8, bootstrap_draws=5000)


def audit_stress(root):
    folder = root / 'result/final_daily_close'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    assert (manifest['seed'], manifest['sessions'], manifest['issues']) == (14101, 510, 17)
    ledger = csv(folder / 'history_ledgers.csv')
    wide = ledger.pivot(index='history', columns='policy', values='loss')
    assert list(wide) == ['daily_close', 'final'] and len(wide) == 256 and ledger.issues.eq(17).all()
    estimates = es95(wide.to_numpy().T)
    protocol = manifest['bootstrap']
    indices = np.random.default_rng(protocol['seed']).integers(0, len(wide), size=(protocol['draws'], len(wide)))
    draws = np.diff(es95(wide.to_numpy().T[:, indices]), axis=0)[0]
    reference = csv(folder / 'comparison.csv').iloc[0]
    np.testing.assert_allclose([estimates[1], estimates[0], *np.quantile(draws, [.025, .975])],
                               reference[['adaptive_es95', 'daily_close_es95', 'paired_lower', 'paired_upper']].to_numpy(float), atol=1e-11, rtol=0)
    daily = csv(root / 'graph/overleaf_80s/adaptive_stress_paired_days.csv')
    rises = daily.loc[daily.scenario.eq('gradual_rise')]
    falls = daily.loc[daily.scenario.eq('gradual_fall')]
    assert len(rises) == 52 and rises.return_pct.gt(10).all()
    assert len(falls) == 53 and falls.return_pct.lt(-10).all()
    fields = ['existing_loss', 'close_anchored_loss', 'difference']
    return dict(jumps=reference[['adaptive_es95', 'daily_close_es95', 'es95_difference', 'paired_lower', 'paired_upper']].to_dict(),
                rising_days=rises[fields].mean().to_dict(), falling_days=falls[fields].mean().to_dict())


def plot_comparisons(comparisons, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.65, 2.18), layout='constrained')
    ax.axvline(0, color='#64727A', linewidth=1, linestyle='--')
    for index, name in enumerate(CONTRASTS):
        values = comparisons[name]
        mid, lo, hi = (values[key] for key in ('difference', 'lower', 'upper'))
        color = ['#1A6171', '#40505A', '#9B4F31'][index]
        ax.errorbar(mid, index, xerr=[[mid-lo], [hi-mid]], color=color,
                    fmt='o', markersize=5, linewidth=2, capsize=3)
        ax.text(4.5, index, f'{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]', va='center', fontsize=9, color='#263D48')
    ax.set(xlim=(-12, 13.6), ylim=(2.55, -.55), yticks=range(3),
           yticklabels=['D minus B', 'D minus C', 'A minus B'], xticks=[-12, -8, -4, 0, 4],
           xlabel='Difference in cumulative ES95 (normalized units per 17-contract history)')
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.spines['bottom'].set_bounds(-12, 4)
    ax.tick_params(axis='y', length=0, pad=9)
    fig.savefig(output, facecolor='white')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', type=Path, help='Optional output path for the paired intervals figure')
    args = parser.parse_args()
    standard = audit_standard(ROOT / 'result/four_policy_event_free')
    print(json.dumps(dict(standard=standard, stress=audit_stress(ROOT)), indent=2))
    if args.figure:
        plot_comparisons(standard['comparisons'], args.figure)
