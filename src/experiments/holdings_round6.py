"""Compare frozen DH, a fixed midpoint, and current call delta on matched markets."""
import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from diagnostic_market import SCENARIOS
from diagnostic_replay import STATE, audit, replay
from gate2_round3 import digest, save_csv, save_json
from gate2_round5 import read_json
from market import Contract
from round4_market import ClockMarket, Round4Background
from round4_stats import BOOT_DRAWS, BOOT_SEED, comparison, scenario_estimates
from round5_precision import load_frozen
from run_pilot import DEFAULT_TEACHER, ROOT

SPLITS = {'smoke': ([11001],2), 'final': ([11101,11102,11103,11104],28)}
WEIGHTS = {'original': 0., 'blend': .5, 'delta': 1.}
POLICY_NAMES = {'original': 'Original DH', 'blend': '50:50 blend', 'delta': 'Pure delta'}
GATE2_CUTOFF = .50
RISK_LIMIT = 10.
FEE_LIMIT = .02
CALL_LIMIT = 5


class Background(Round4Background):
    splits = SPLITS


class Market(ClockMarket):
    splits = SPLITS
    background_type = Background

    def __init__(self, contract, split):
        super().__init__(contract, split)
        self.timeline = self.timeline[-1:]


class DeltaContract:
    """Deliberately fail on any DH call from the pure-delta policy."""
    def __init__(self, contract):
        self.contract = contract

    def propose(self, *_):
        raise AssertionError('Pure delta attempted to evaluate the DH network')


def read_csv(path):
    return pd.read_csv(path,float_precision='round_trip')


def get_config(args):
    anchor = read_json(ROOT/'result/gate2_round5/manifest.json')
    copy = ROOT/'decision_round1_copy.pt'
    original = args.original or (copy if copy.exists() else ROOT/'result/pilot/decision.pt')
    checkpoint = args.checkpoint or args.dh_root/'results/single_call_option/ours_stock/experiment.pt'
    return dict(original=str(original.resolve()),checkpoint=str(checkpoint.resolve()),dh_root=str(args.dh_root.resolve()),
                original_sha256=anchor['original_sha256'],dh_sha256=anchor['dh_sha256'],review_cut=anchor['review_cutoff'])


@torch.inference_mode()
def verify_order_inputs(rows, paths, contract, gates, policy, dh):
    """Read exact recorded Gate 2 inputs and independently repeat the order calculation."""
    audit(rows,paths,contract)
    assert not rows.duplicated(['account','day','minute']).any()
    assert np.isfinite(rows.loc[rows.called,'gate2_score']).all()
    proposals = rows.loc[rows.called]
    no_proposals = rows.loc[~rows.called]
    assert no_proposals[['actual_target','dh_target','gate2_quantity','gate2_fee','gate2_score']].isna().all().all()
    sd = np.sqrt(np.maximum(proposals.variance*proposals.remaining,1e-15))
    delta = ndtr(np.log(proposals.spot/contract.strike)/sd + .5*sd)
    np.testing.assert_array_equal(delta,proposals.delta_target)
    if policy == 'delta':
        assert not rows.dh_evaluated.any() and paths.calls.eq(0).all()
        assert proposals.dh_target.isna().all()
        target = delta
    else:
        assert proposals.dh_evaluated.all()
        np.testing.assert_array_equal(paths.proposals,paths.calls)
        for day,group in proposals.groupby('day',sort=False):
            recomputed = dh.propose(day,group.spot.to_numpy(),group.variance.to_numpy(),group.holding.to_numpy())
            np.testing.assert_allclose(group.dh_target,recomputed,atol=1e-12,rtol=0)
        target = proposals.dh_target.to_numpy()
        if policy == 'blend':
            target = .5*(target+delta)
    np.testing.assert_array_equal(proposals.actual_target,target)
    qty = target-proposals.holding
    inputs = np.column_stack([qty,abs(qty)*proposals.spot*contract.fee_rate]).astype('float32')
    seen = proposals[['gate2_quantity','gate2_fee']].to_numpy(dtype='float32',copy=True)
    np.testing.assert_array_equal(inputs,seen)
    state = proposals[STATE].to_numpy(dtype='float32',copy=True)
    score = gates.order_logits(gates.encode(torch.from_numpy(state)),torch.from_numpy(seen)).sigmoid().numpy()
    # Re-encoding only the routed states changes float32 GEMM batching.
    np.testing.assert_allclose(score,proposals.gate2_score,atol=1e-6,rtol=0)
    np.testing.assert_array_equal(proposals.approved,proposals.gate2_score.ge(GATE2_CUTOFF))
    return len(proposals),float(np.max(abs(score-proposals.gate2_score)))


def collect(split,dh,gates,cut,policy):
    participant = DeltaContract(dh.contract) if policy=='delta' else dh
    frame,paths = replay(Market(dh.contract,split),participant,gates,cut,'adaptive',delta_weight=WEIGHTS[policy])
    frame['variant'] = paths['variant'] = policy
    return frame,paths


def smoke(out,dh,gates,cut):
    legacy_rows,legacy_paths = replay(Market(dh.contract,'smoke'),dh,gates,cut,'adaptive')
    checks = {}
    leg_columns = ['account','day','minute','holding','actual_target','approved','filled_qty','paid_fee','filled_position','cash_after']
    path_columns = ['loss','fees','fills','calls','reviews','final_cash','final_position','final_spot']
    for policy in WEIGHTS:
        rows,paths = collect('smoke',dh,gates,cut,policy)
        n,score_error = verify_order_inputs(rows,paths,dh.contract,gates,policy,dh)
        if policy == 'original':
            pd.testing.assert_frame_equal(rows[leg_columns],legacy_rows[leg_columns],check_exact=True)
            pd.testing.assert_frame_equal(paths[path_columns],legacy_paths[path_columns],check_exact=True)
        checks[policy] = dict(paths=len(paths),routed_proposals=n,actual_dh_calls=int(paths.calls.sum()),
                              max_float32_gate2_score_error=score_error)
        print(f'Smoke {policy}: {n} audited proposals and {int(paths.calls.sum())} actual DH calls',flush=True)
    save_json(out/'smoke.json',dict(legacy_exact_trade_fee_terminal_parity=True,
                                   midpoint_and_gate2_features_match=True,**checks))


def lock(out, config, contract):
    market = Market(contract,'final')
    market.verify_design()
    for path,name in [(ROOT/'result/gate_diagnostics/protocol.json','splits'),
                      (ROOT/'result/gate2_round3/manifest.json','splits'),
                      (ROOT/'result/gate2_round4/manifest.json','splits'),
                      (ROOT/'result/gate2_round5/manifest.json','splits')]:
        prior = {seed for block in read_json(path)[name].values() for seed in block[0]}
        assert prior.isdisjoint(set(SPLITS['final'][0])|set(SPLITS['smoke'][0]))
    assert set(SPLITS['final'][0]).isdisjoint(SPLITS['smoke'][0])
    trace = market.info.iloc[market.timeline[0]]
    assert trace.clock=='spans' and trace.branch=='full' and trace.direction=='up' and trace.magnitude==.30
    save_csv(market.info,out/'parent_accounts.csv')
    data = dict(experiment='Round 6 holdings target comparison',version='6.0',
                model_hashes={key:config[key] for key in ('original_sha256','dh_sha256')},
                contract=vars(contract),delta_weights=WEIGHTS,gate1_cutoff=config['review_cut'],
                gate2_cutoff=GATE2_CUTOFF,seed_blocks=SPLITS,schedule_minutes=[0,195],
                market='Round 4 balanced clocks, both directions and shared persistent, half and full branches',
                scenario_weights={s:.1 for s in SCENARIOS},
                bootstrap=dict(draws=BOOT_DRAWS,seed=BOOT_SEED,unit='whole parent within seed, matched across policies, clocks and siblings'),
                decision=dict(relative_es95_reduction_min_percent=RISK_LIMIT,paired_upper_must_be_below=0.,
                              fee_delta_max=FEE_LIMIT,actual_dh_call_delta_max=CALL_LIMIT),
                trace=dict(rule='first 30 percent up-shock spanning minute 195, full-reversal sibling',
                           seed=int(trace.seed),path=int(trace.path),account=int(trace.account),day=int(trace.event_day),
                           initial_minute=int(trace.shock_minute),fork_minute=int(trace.fork_minute)),
                account_manifest_sha256=digest(out/'parent_accounts.csv'),
                versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=str(torch.__version__)))
    save_json(out/'manifest.json',data)
    return digest(out/'manifest.json')


def run(out, config, dh, gates):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh Round 6 output directory for a repeated run')
    out.mkdir(parents=True,exist_ok=True)
    cut = config['review_cut']
    smoke(out,dh,gates,cut)
    manifest_hash = lock(out,config,dh.contract)
    checks = {}
    for policy in WEIGHTS:
        if digest(out/'manifest.json') != manifest_hash:
            raise ValueError('Locked manifest changed')
        rows,paths = collect('final',dh,gates,cut,policy)
        save_csv(paths,out/f'paths_{policy}.csv')
        save_csv(rows,out/f'decisions_{policy}.csv.gz')
        saved_paths = read_csv(out/f'paths_{policy}.csv')
        saved_rows = read_csv(out/f'decisions_{policy}.csv.gz')
        n,score_error = verify_order_inputs(saved_rows,saved_paths,dh.contract,gates,policy,dh)
        checks[policy] = dict(accounts=len(paths),proposals=n,actual_dh_calls=int(saved_paths.calls.sum()),
                              order_rows=len(saved_rows),max_float32_gate2_score_error=score_error,
                              ledger_and_gate2_audit='passed')
        print(f'Final {policy}: {len(paths)} accounts, {n} proposals and {int(saved_paths.calls.sum())} actual DH calls',flush=True)
    save_json(out/'checks.json',dict(smoke='passed',pre_fork_parity='passed within each policy',
                                    manifest_sha256=manifest_hash,accounts=checks))


def score(out):
    manifest = read_json(out/'manifest.json')
    checks = read_json(out/'checks.json')
    assert digest(out/'manifest.json')==checks['manifest_sha256']
    assert digest(out/'parent_accounts.csv')==manifest['account_manifest_sha256']
    parent = read_csv(out/'parent_accounts.csv')
    contract = Contract(**manifest['contract'])
    paths = {policy:read_csv(out/f'paths_{policy}.csv') for policy in WEIGHTS}
    ref = paths['original']
    facts = []
    for policy,records in paths.items():
        columns = ['account','parent','scenario','clock','branch','seed','path']
        pd.testing.assert_frame_equal(records[columns],parent[columns])
        rows = read_csv(out/f'decisions_{policy}.csv.gz')
        audit(rows,records,contract)
        if policy=='delta':
            assert records.calls.eq(0).all() and not rows.dh_evaluated.any()
        table = scenario_estimates(records)
        for scenario,group in records.groupby('scenario'):
            row = table[table.scenario.eq(scenario)].iloc[0]
            assert group.parent.nunique()==112
            worst = sorted(group.loss.to_numpy(),reverse=True)
            mass = len(worst)*.05
            whole = int(mass)
            es = (sum(worst[:whole])+(mass-whole)*worst[whole])/mass
            np.testing.assert_allclose(es,row.es95,atol=1e-10,rtol=0)
        table['proposal_mean'] = table.scenario.map(records.groupby('scenario').proposals.mean())
        facts.append(table.assign(policy=policy))
    details = pd.concat(facts,ignore_index=True)
    comparisons = pd.DataFrame([dict(policy=p,**comparison(x,ref)) for p,x in paths.items()])
    comparisons['proposals'] = comparisons.policy.map(details.groupby('policy').proposal_mean.mean())
    comparisons['risk_reduction_percent'] = -100*comparisons.delta/comparisons.reference_es95
    selected = comparisons[comparisons.policy.eq('blend')].iloc[0]
    criteria = dict(relative_risk=bool(selected.risk_reduction_percent>=RISK_LIMIT),
                    paired_uncertainty=bool(selected.high<0.),
                    fees=bool(selected.fee_delta<=FEE_LIMIT),dh_calls=bool(selected.call_delta<=CALL_LIMIT))
    save_csv(details,out/'scenario_comparison.csv')
    save_csv(comparisons,out/'terminal_comparisons.csv')
    save_json(out/'decision.json',dict(recommend_blend=all(criteria.values()),criteria=criteria,
                                     independent_tail_checks=len(details),paired_accounts=len(ref)))
    return details,comparisons,criteria


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['run','report'])
    parser.add_argument('--original',type=Path)
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'result/holdings_round6')
    parser.add_argument('--graph',type=Path,default=ROOT/'graph/holdings_round6')
    parser.add_argument('--log',type=Path,default=ROOT/'sol_logs/11_holdings_round6.md')
    args = parser.parse_args()
    if args.stage=='run':
        config = get_config(args)
        dh,gates = load_frozen(config)
        run(args.output,config,dh,gates)
    details,comparisons,criteria = score(args.output)
    from round6_report import write_report
    write_report(args.output,args.graph,args.log,details,comparisons,criteria)

if __name__=='__main__':
    main()
