"""Run the state-source by objective experiment on disjoint synthetic paths."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn

from diagnostic_market import FAMILIES, SCENARIOS, Market
from diagnostic_models import Repair, arrays, load_repair
from diagnostic_replay import EXTRA, STATE, audit, replay
from market import MINUTES, expected_shortfall, mark_and_delta
from policy import DecisionNet, Teacher
from round3_labels import label_batches, simulate
from run_pilot import DEFAULT_TEACHER, ROOT

R2 = ROOT / 'result/gate_diagnostics'
ARMS = {'A': ('original', 'hour'), 'B': ('mixed', 'hour'),
        'C': ('original', 'expiry'), 'D': ('mixed', 'expiry')}
FIT_SEEDS = (8401, 8402)
GRID = (0.35, 0.50, 0.65, 0.80)
TIE = 0.001
FEE_LIMIT = 0.02
CALL_LIMIT = 5
SPLITS = {'train': ([8101, 8102], 8), 'validation': ([8201, 8202], 12),
          'heldout': ([8301, 8302, 8303, 8304], 24)}

class Round3Market(Market):
    splits = SPLITS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def save_csv(frame, path):
    opts = {'method': 'gzip', 'compresslevel': 1} if path.suffix == '.gz' else None
    frame.to_csv(path, index=False, compression=opts)


def historical(out):
    keys = ['scenario','seed','path','day','minute']
    cols = keys + ['called','approved','benefit','actual_target','holding','gate2_score',
                   'spot','cash_before','cash_after','filled_position','paid_fee']
    own = pd.read_csv(R2/'heldout/decisions_finalist.csv.gz', usecols=cols).query('called')
    base = pd.read_csv(R2/'heldout/decisions_A.csv.gz', usecols=cols).query('called')
    score = pd.read_csv(R2/'heldout_candidate_scores.csv.gz', usecols=keys+['replay_mlp_decision'])
    fixed = base.merge(score, on=keys, validate='one_to_one')
    assert len(fixed) == len(base)
    def regret(frame, yes):
        return float(np.where(yes, (-frame.benefit).clip(lower=0), frame.benefit.clip(lower=0)).mean())
    example = own.query("scenario=='gradual_fall' and seed==6101 and path==11 and day==20").sort_values('minute')
    sell_refusal = ~example.approved & (example.actual_target < example.holding)
    counts = [int(sell_refusal.sum()), int((sell_refusal & (example.benefit > TIE)).sum())]
    fixed_cost, own_cost = regret(fixed, fixed.replay_mlp_decision), regret(own, own.approved)
    assert counts == [49,47] and round(fixed_cost,6)==0.001350 and round(own_cost,6)==0.029827
    save_csv(example, out/'historical_case.csv')
    save_json(out/'historical.json', dict(sells_declined=counts[0], material_beneficial=counts[1],
              fixed_cost=fixed_cost, own_cost=own_cost))


def run(split, dh, base, cut, name, repair=None, *, capture=False, timeline=False, scheduled=False, check=True):
    start = time.perf_counter()
    market = Round3Market(dh.contract, split)
    rows, paths = replay(market, dh, base, cut, 'scheduled' if scheduled else 'adaptive', repair,
                         capture_states=capture, paired_timeline=timeline)
    if check:
        audit(rows, paths, dh.contract)
    rows['variant'] = paths['variant'] = name
    rows['proposal'] = rows.actual_target
    rows['proposed_change'] = rows.proposal - rows.holding
    rows['estimated_fee'] = abs(rows.proposed_change) * rows.spot * dh.contract.fee_rate
    print(f'{split} {name}: {len(paths)} accounts and {len(rows)} quote records in {time.perf_counter()-start:.1f}s',
          flush=True)
    return rows, paths


def strata(rows, split, collector):
    rows = rows.loc[rows.called].copy()
    rows['split'] = split
    rows['collector'] = collector
    rows['expiry_band'] = pd.cut(rows.day, [-1,9,19,29], labels=['early','middle','late'])
    rows['review_type'] = np.where((rows.reason & 8) != 0, 'scheduled', 'alert_only')
    rows['state_id'] = (rows[['split','collector','scenario','seed','path','day','minute']]
                        .astype(str).agg('/'.join, axis=1))
    return rows


def sample_sources(original, finalist, per_stratum, seed):
    keys = ['scenario','expiry_band','review_type']
    rng = np.random.default_rng(seed)
    right = dict(tuple(finalist.groupby(keys, observed=True)))
    only, mixed = [], []
    for key, group in original.groupby(keys, observed=True):
        # Preserve half the original states as exact matches across the two sources.
        n = min(per_stratum//2, len(group)//2, len(right.get(key, ())))
        if n:
            left = group.sample(n=2*n, random_state=rng)
            other = right[key].sample(n=n, random_state=rng)
            only.append(left)
            mixed.extend([left.iloc[:n], other])
    return pd.concat(only, ignore_index=True), pd.concat(mixed, ignore_index=True)


def lock_and_label(out, dh, base, cut, collector, identities):
    out.mkdir(parents=True, exist_ok=False)
    identity = dict(version='3.0', splits=SPLITS, scenarios=SCENARIOS, families=FAMILIES,
                    scenario_weights={s:0.1 for s in SCENARIOS}, arms=ARMS, fit_seeds=FIT_SEEDS,
                    thresholds=GRID, fee_increase_limit=FEE_LIMIT, call_increase_limit=CALL_LIMIT,
                    adoption='Upper paired 95% interval below zero for ES95; fee and DH call limits must also pass.',
                    validation='Lowest fee-inclusive mean scenario ES95 among workload- and fee-feasible thresholds. If an arm has no feasible threshold, score its lowest-ES95 threshold for attribution only. Choose a feasible deployment challenger on validation.',
                    market_seed_streams='seed/family/stream as in Round 2; siblings share parents',
                    features=STATE+EXTRA, **identities)
    save_json(out/'design.json', identity)
    historical(out)
    groups = {}
    memberships = []
    for split in SPLITS:
        market = Round3Market(dh.contract, split)
        market.check_design()
        info = market.info.copy()
        info['split'] = split
        memberships.append(info)
    membership = pd.concat(memberships,ignore_index=True)
    assert membership.groupby(['family','seed','path']).split.nunique().max()==1
    save_csv(membership, out/'split_membership.csv')
    for split in ('train','validation'):
        for name, repair in [('original',None),('refusal_prone',collector)]:
            rows, paths = run(split,dh,base,cut,name,repair,capture=True)
            groups[split,name] = strata(rows,split,name)
            if split=='validation' and name=='original':
                save_csv(paths,out/'validation_reference.csv')
    original, mixed = sample_sources(groups['train','original'],groups['train','refusal_prone'],8,8511)
    assert len(original)==len(mixed) and mixed.collector.eq('original').mean()==0.5
    keys = ['scenario','expiry_band','review_type']
    pd.testing.assert_series_equal(original.groupby(keys,observed=True).size(),
                                   mixed.groupby(keys,observed=True).size())
    checks_a, checks_b = sample_sources(groups['validation','original'],groups['validation','refusal_prone'],2,8512)
    precision = (pd.concat([checks_a,checks_b]).drop_duplicates('state_id')
                 .groupby(['scenario','expiry_band'],observed=True).sample(n=1,random_state=8513))
    state_sets = pd.concat([original,mixed,precision]).drop_duplicates('state_id').reset_index(drop=True)
    state_sets['state_num'] = np.arange(len(state_sets))
    ids = state_sets.set_index('state_id').state_num
    for arm,(source,label) in ARMS.items():
        frame = original if source=='original' else mixed
        groups[arm] = pd.DataFrame(dict(arm=arm,state_id=frame.state_id,
                                       state_num=ids.loc[frame.state_id].to_numpy()))
    arms = pd.concat([groups[arm] for arm in ARMS],ignore_index=True)
    assert arms.query("arm=='A'").state_id.tolist()==arms.query("arm=='C'").state_id.tolist()
    assert arms.query("arm=='B'").state_id.tolist()==arms.query("arm=='D'").state_id.tolist()
    save_csv(state_sets,out/'states.csv')
    save_csv(arms,out/'arm_states.csv')
    # A timed development pilot determines the continuation budget before any model fit.
    probe = state_sets.query("split=='train'").sample(n=20,random_state=8514)
    start = time.perf_counter()
    probe_labels = simulate(probe,dh,base,cut,0.5,96,8520)
    elapsed = time.perf_counter()-start
    save_csv(probe_labels,out/'timed_development_batch.csv')
    draws = 128 if elapsed < 12 else 96
    manifest = dict(identity, train_states_per_arm=len(original), train_union=int((state_sets.split=='train').sum()),
                    validation_precision_states=len(precision), draws=draws, tail_mass=0.05*draws,
                    precision_draws=4*draws, benchmark_states=len(probe),
                    benchmark_draws=96, benchmark_seconds=elapsed, state_sample_seeds=[8511,8512,8513,8514],
                    continuation_seeds=[8531,8532], epochs=40, batch_size=64, learning_rate=0.003,
                    python=platform.python_version(), torch=str(torch.__version__), scipy=scipy.__version__,
                    numpy=np.__version__, pandas=pd.__version__)
    save_json(out/'manifest.json',manifest)
    labels = label_batches(state_sets,dh,base,cut,0.5,draws,8531)
    save_csv(labels,out/'labels.csv')
    high = label_batches(state_sets.query("split=='validation'"),dh,base,cut,0.5,4*draws,8532)
    low = labels[labels.state_num.isin(high.state_num)]
    precision_checks = low.merge(high,on='state_num',suffixes=('_base','_repeat'),validate='one_to_one')
    save_csv(precision_checks,out/'label_precision.csv')


def fit_models(out):
    states = pd.read_csv(out/'states.csv',float_precision='round_trip')
    members = pd.read_csv(out/'arm_states.csv')
    labels = pd.read_csv(out/'labels.csv',float_precision='round_trip')
    merged = members.merge(states,on=['state_id','state_num'],validate='many_to_one').merge(labels,on='state_num',validate='many_to_one')
    assert merged.split.eq('train').all()
    fit_stats = []
    for arm,(_,label) in ARMS.items():
        frame = merged.query('arm == @arm')
        x, extra = map(torch.from_numpy,arrays(frame))
        y = torch.from_numpy(frame[f'{label}_benefit'].gt(0).to_numpy(dtype='float32',copy=True))
        assert 0 < y.sum() < len(y)
        fit_stats.append(dict(arm=arm, objective=label, states=len(y), positive=int(y.sum()),
                              near_tie=int(frame[f'{label}_benefit'].abs().le(TIE).sum())))
        weights = []
        for seed in FIT_SEEDS:
            torch.manual_seed(seed)
            net = DecisionNet()
            opt = torch.optim.Adam([*net.encoder.parameters(),*net.order.parameters()],lr=0.003)
            for prefix,data in [('state',x),('proposal',extra)]:
                getattr(net,prefix+'_mean').copy_(data.mean(0))
                getattr(net,prefix+'_scale').copy_(data.std(0).clamp_min(1e-5))
            for _ in range(40):
                for ids in torch.randperm(len(y)).split(64):
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        net.order_logits(net.encode(x[ids]),extra[ids]), y[ids])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            weights.append(net.state_dict())
        torch.save(weights,out/f'arm_{arm}.pt')
    save_csv(pd.DataFrame(fit_stats),out/'fit_label_counts.csv')


def check_last_quote(out, dh, base, cut):
    """Use an independent ledger identity to check both actions at the last tradable minute."""
    c = dh.contract
    spot, variance = 100.25, c.variance
    holding, target, cash = 0.45, 0.70, -44.25
    mark, delta = mark_and_delta(spot, variance, c.year_per_day/MINUTES, c.strike)
    one = pd.DataFrame([dict(state_num=0, day=c.days-1, minute=MINUTES-1, spot=spot,
                             variance=variance, holding=holding, cash_before=cash, actual_target=target,
                             review_value=cash+holding*spot-mark, mismatch_band=np.floor((delta-holding)/0.15))])
    draws, seed = 128, 8570
    pair = simulate(one,dh,base,cut,0.5,draws,seed).iloc[0]
    rng = np.random.default_rng([seed,0])
    z = rng.standard_normal((MINUTES,draws))[-1]
    vol = np.sqrt(variance*c.year_per_day/MINUTES)
    terminal = spot*np.exp(-vol**2/2+vol*z)
    payoff = np.maximum(terminal-c.strike,0)
    fee = abs(target-holding)*spot*c.fee_rate
    hold = expected_shortfall(payoff-cash-holding*terminal)
    trade = expected_shortfall(payoff-cash+(target-holding)*spot+fee-target*terminal)
    np.testing.assert_allclose(pair[['hour_hold','expiry_hold']].to_numpy(),hold,atol=1e-11)
    np.testing.assert_allclose(pair[['hour_trade','expiry_trade']].to_numpy(),trade,atol=1e-11)
    save_json(out/'last_quote_check.json',dict(draws=draws,seed=seed,fee=fee,hold_es95=float(hold),
                                              trade_es95=float(trade),status='passed'))


def repair_for(out, arm, cut, seed_index=None):
    models = []
    for weights in torch.load(out/f'arm_{arm}.pt',weights_only=True,map_location='cpu'):
        net = DecisionNet()
        net.load_state_dict(weights,strict=True)
        models.append(net.eval().requires_grad_(False))
    if seed_index is not None:
        models = [models[seed_index]]
    return Repair('replay_mlp',2,cut,None,models)


def measures(paths):
    return dict(es95=float(np.mean([expected_shortfall(x.loss.to_numpy()) for _,x in paths.groupby('scenario')])),
                fees=float(paths.fees.mean()), calls=float(paths.calls.mean()), fills=float(paths.fills.mean()))


def select(out, dh, base, cut):
    choice = out/'selection.json'
    if choice.exists():
        raise FileExistsError(choice)
    check_last_quote(out,dh,base,cut)
    fit_models(out)
    ref = measures(pd.read_csv(out/'validation_reference.csv'))
    grid = []
    for arm in ARMS:
        for threshold in GRID:
            _, paths = run('validation',dh,base,cut,arm,repair_for(out,arm,threshold))
            m = measures(paths)
            feasible = m['fees']-ref['fees']<=FEE_LIMIT and m['calls']-ref['calls']<=CALL_LIMIT
            grid.append(dict(arm=arm,threshold=threshold,feasible=feasible,**m))
            save_csv(paths,out/f'validation_{arm}_{threshold:.2f}.csv')
    table = pd.DataFrame(grid).sort_values(['es95','fees','calls','threshold','arm'])
    save_csv(table,out/'validation_grid.csv')
    chosen = {}
    for arm in ARMS:
        group = table[table.arm==arm]
        pick = group[group.feasible].head(1) if group.feasible.any() else group.head(1)
        chosen[arm] = pick.iloc[0].to_dict()
    eligible = table[table.feasible]
    challenger = None if eligible.empty else eligible.iloc[0].arm
    save_json(choice,dict(reference=ref,arms=chosen,challenger=challenger,
              input_sha256={f:digest(out/f) for f in ('manifest.json','arm_states.csv','states.csv','labels.csv')},
              model_sha256={a:digest(out/f'arm_{a}.pt') for a in ARMS}))


def holdout(out,dh,base,cut):
    choice = json.loads((out/'selection.json').read_text(encoding='utf-8'))
    assert all(digest(out/f'arm_{a}.pt')==choice['model_sha256'][a] for a in ARMS)
    assert all(digest(out/f)==h for f,h in choice['input_sha256'].items())
    folder = out/'heldout'
    folder.mkdir(exist_ok=True)
    for name in ['original','scheduled',*ARMS]:
        tag = folder/f'paths_{name}.csv'
        if tag.exists():
            continue
        replacement = repair_for(out,name,choice['arms'][name]['threshold']) if name in ARMS else None
        rows,paths = run('heldout',dh,base,cut,name,replacement,timeline=True,scheduled=name=='scheduled')
        save_csv(rows,folder/f'decisions_{name}.csv.gz')
        save_csv(paths,tag)
    for arm in ARMS:
        for i,seed in enumerate(FIT_SEEDS):
            tag = folder/f'fit_{arm}_{seed}.csv'
            if not tag.exists():
                _,paths = run('heldout',dh,base,cut,arm,repair_for(out,arm,choice['arms'][arm]['threshold'],i))
                save_csv(paths,tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['labels','select','heldout','report'])
    parser.add_argument('--output',type=Path,default=ROOT/'result/gate2_round3')
    parser.add_argument('--graph',type=Path,default=ROOT/'graph/gate2_round3')
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--checkpoint',type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((R2/'protocol.json').read_text(encoding='utf-8'))
    checkpoint = a.checkpoint or a.dh_root/'results/single_call_option/ours_stock/experiment.pt'
    old = ROOT/'result/pilot/decision.pt'
    assert digest(old)==protocol['decision_sha256'] and digest(checkpoint)==protocol['dh_sha256']
    dh = Teacher(a.dh_root,checkpoint)
    base = DecisionNet()
    base.load_state_dict(torch.load(old,weights_only=True,map_location='cpu')['state_dict'])
    base.eval().requires_grad_(False)
    cut = protocol['frozen_thresholds'][0]
    identities = dict(dh_sha256=digest(checkpoint), original_sha256=digest(old),
                      collector_sha256=digest(R2/'replay_mlp.pt'), collector_threshold=0.57, gate1_threshold=cut)
    if a.stage=='labels':
        lock_and_label(a.output,dh,base,cut,load_repair(R2,base),identities)
    else:
        manifest = json.loads((a.output/'manifest.json').read_text(encoding='utf-8'))
        assert all(manifest[k]==v for k,v in identities.items())
        if a.stage=='select':
            select(a.output,dh,base,cut)
        elif a.stage=='heldout':
            holdout(a.output,dh,base,cut)
        else:
            from round3_report import report
            report(a.output,a.graph,dh,base)

if __name__=='__main__':
    main()
