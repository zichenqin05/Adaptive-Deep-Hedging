"""Qualify the expiry labels before fitting, selection or final policy evaluation."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from diagnostic_models import Repair
from diagnostic_replay import EXTRA, STATE, audit, replay
from gate2_round3 import CALL_LIMIT, FEE_LIMIT, digest, save_csv, save_json
from gate2_round4 import GRID, attach_ids, event_snapshots, fit, save_run
from market import Contract
from policy import DecisionNet
from round3_labels import simulate
from round4_market import ClockMarket, Round4Background
from round4_stats import comparison, local_stats, scenario_estimates
from round5_precision import (FALLBACK, INITIAL, LAWS, TRAIN_STREAM, audit_precision,
                              load_frozen, qualify, read_csv, score_panel, smoke)
from run_pilot import DEFAULT_TEACHER, ROOT

R4 = ROOT/'result/gate2_round4'
SPLITS = {'training': ([10101,10102],24), 'precision': ([10201,10202],32),
          'validation': ([10301,10302],20), 'final': ([10401,10402,10403,10404],28)}
RESERVE = {**SPLITS,'training':([10101,10102,10103,10104],24)}
FIT_SEEDS = (9501, 9502)
TRAIN_SIZE = 480


class Background(Round4Background):
    splits = SPLITS


class Market(ClockMarket):
    splits = SPLITS
    background_type = Background


class ReserveBackground(Background):
    splits = RESERVE


class ReserveMarket(Market):
    splits = RESERVE
    background_type = ReserveBackground


class ShortTrainingStratum(ValueError):
    pass


def frozen_config(args):
    anchor=read_json(R4/'manifest.json')
    copy=ROOT/'decision_round1_copy.pt'
    original=Path(args.original or (copy if copy.is_file() else ROOT/'result/pilot/decision.pt')).resolve()
    checkpoint=Path(args.checkpoint or args.dh_root/'results/single_call_option/ours_stock/experiment.pt').resolve()
    return dict(original=str(original),checkpoint=str(checkpoint),dh_root=str(args.dh_root.resolve()),
                original_sha256=anchor['original_sha256'],dh_sha256=anchor['dh_sha256'],
                review_cut=anchor['gate1_threshold'])


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def state_keys(frame):
    ids=(frame.state_id.map(lambda x: int.from_bytes(hashlib.sha256(x.encode()).digest()[:8],'little'))
         .to_numpy(dtype=np.uint64))
    assert frame.state_id.is_unique and np.unique(ids).size==len(frame)
    return frame.assign(state_num=ids).sort_values('state_id').reset_index(drop=True)


def replay_policy(split, dh, gates, cut, name, repair=None, *, paths_only=False, market_type=Market):
    start=time.perf_counter()
    market=market_type(dh.contract,split)
    rows,paths=replay(market,dh,gates,cut,'scheduled' if name=='scheduled' else 'adaptive',
                      repair,capture_states=True,paths_only=paths_only)
    paths['variant']=name
    if rows is not None:
        rows['variant']=name
        rows['proposal']=rows.actual_target
        rows['proposed_change']=rows.proposal-rows.holding
        rows['estimated_fee']=abs(rows.proposed_change)*rows.spot*dh.contract.fee_rate
        attach_ids(rows,split)
        audit(rows,paths,dh.contract)
    print(f'{split} {name}: {len(paths)} accounts in {time.perf_counter()-start:.1f}s',flush=True)
    return rows,paths


def proposal_pool(rows):
    keys=['parent','day','minute',*STATE,*EXTRA,'spot','cash_before','review_value','mismatch_band']
    return rows.loc[rows.called & rows.proposed_change.abs().ge(1e-12)].drop_duplicates(keys)


def training_states(rows):
    pool=proposal_pool(rows)
    triggered=pool.minute.ne(0) & pool.observed_return.abs().ge(.0075)
    rng=np.random.default_rng(10503)
    groups=[]
    for direction,sign in [('up',1),('down',-1)]:
        group=pool[triggered & pool.observed_return.mul(sign).gt(0)]
        if len(group)<60:
            raise ShortTrainingStratum(f'Training has fewer than 60 distinct {direction} intraday alerts')
        groups.append(group.sample(n=60,random_state=rng).assign(stratum=f'intraday {direction}'))
    ordinary=pool[~triggered]
    for scheduled,label in [(True,'ordinary scheduled'),(False,'ordinary alert')]:
        group=ordinary[((ordinary.reason&8)!=0)==scheduled]
        if len(group)<180:
            raise ShortTrainingStratum(f'Training has fewer than 180 distinct {label} proposals')
        groups.append(group.sample(n=180,random_state=rng).assign(stratum=label))
    picked=state_keys(pd.concat(groups,ignore_index=True))
    assert len(picked)==TRAIN_SIZE
    return picked


def precision_states(rows):
    pool=proposal_pool(rows)
    shocks=event_snapshots(rows).query('called and minute != 0')
    shocks=shocks[shocks.observed_return.abs().ge(.0075)&shocks.proposed_change.abs().ge(1e-12)]
    rng=np.random.default_rng(10504)
    chosen,used=[],set()
    for (direction,clock),group in shocks.groupby(['direction','clock'],sort=True):
        eligible=group[~group.parent.isin(used)].drop_duplicates('parent')
        picked=eligible.sample(n=10,random_state=rng)
        used.update(picked.parent)
        chosen.append(picked.assign(stratum=f'shock {direction} {clock}'))
    plain=pool[pool.scenario.isin(['quiet','choppy']) & pool.observed_return.abs().lt(.0075)]
    for scheduled,label in [(True,'ordinary scheduled'),(False,'ordinary alert')]:
        group=plain[(((plain.reason&8)!=0)==scheduled)&~plain.parent.isin(used)]
        # Draw parents uniformly first so repeated reviews cannot dominate selection.
        parents=pd.Series(group.parent.unique()).sample(n=20,random_state=rng)
        picked=group[group.parent.isin(parents)].groupby('parent',sort=True).sample(n=1,random_state=rng)
        used.update(picked.parent)
        chosen.append(picked.assign(stratum=label))
    panel=state_keys(pd.concat(chosen,ignore_index=True))
    assert len(panel)==80 and panel.parent.nunique()==80
    return panel


def prepare(out, config, dh, gates, workers):
    if (out/'manifest.json').exists():
        raise FileExistsError('The formal panel already exists. Reuse it or choose a versioned output.')
    out.mkdir(exist_ok=True,parents=True)
    cut=config['review_cut']
    market_type=Market
    rows,base=replay_policy('training',dh,gates,cut,'original')
    try:
        training=training_states(rows)
    except ShortTrainingStratum as e:
        print(f'{e}. Collecting the predeclared reserve training parents.',flush=True)
        market_type=ReserveMarket
        rows,base=replay_policy('training',dh,gates,cut,'original',market_type=market_type)
        training=training_states(rows)
    save_run(out,'training','original',rows,base)
    save_csv(training,out/'training_states.csv')
    rows,base=replay_policy('precision',dh,gates,cut,'original')
    save_run(out,'precision','original',rows,base)
    save_csv(precision_states(rows),out/'precision_states.csv')
    memberships=[]
    for split in SPLITS:
        market=market_type(dh.contract,split)
        market.verify_design()
        memberships.append(market.info.assign(split=split))
    paths=pd.concat(memberships,ignore_index=True)
    assert paths.groupby('parent').split.nunique().eq(1).all()
    save_csv(paths,out/'split_accounts.csv')
    bench=pd.concat([g.sort_values('day').head(1) for _,g in training.groupby('stratum')])
    tick=time.perf_counter()
    result=simulate(bench,dh,gates,config['review_cut'],.5,384,10505,branch_law=True,round5=True)
    import psutil
    process=psutil.Process()
    memory=process.memory_info()
    save_csv(result,out/'timing_scores.csv')
    save_json(out/'timing.json',dict(seconds=time.perf_counter()-tick,states=len(bench),
                                    draws_per_state=384,workers=workers,batch_limit_draws=6144,
                                    resident_bytes=memory.rss,peak_working_set_bytes=getattr(memory,'peak_wset',None),
                                    protocol='CPU, one Torch compute thread per worker'))
    # Check real-model score invariance before starting the full precision jobs.
    paired=simulate(bench,dh,gates,cut,.5,19,10506,branch_law=True,round5=True)
    individual=pd.concat([simulate(bench.iloc[[i]],dh,gates,cut,.5,19,10506,branch_law=True,round5=True)
                          for i in range(len(bench)-1,-1,-1)],ignore_index=True)
    cols=['expiry_hold','expiry_trade','expiry_benefit','sensitivity_benefit']
    np.testing.assert_allclose(paired.set_index('state_num').sort_index()[cols],
                               individual.set_index('state_num').sort_index()[cols],rtol=0,atol=1e-9)
    manifest=dict(version='5.0',splits=market_type.splits,reserve_training_seeds=[10103,10104],
                  fit_seeds=FIT_SEEDS,training_state_seed=10503,
                  precision_state_seed=10504,initial=INITIAL,fallback=FALLBACK,
                  training_stream=TRAIN_STREAM,workers=workers,material_band=.001,
                  max_total_flips=8,max_material_flips=4,
                  depth_probs=[1/3]*3,delay_probs=[1/3]*3,depths=[0.,.5,1.],delays=[12,27,46],
                  sensitivity_depth_probs=[.5,.25,.25],branch_trigger=.0075,
                  thresholds=GRID,fee_delta_limit=FEE_LIMIT,call_delta_limit=CALL_LIMIT,
                  feature_columns=STATE+EXTRA,weights='Round 4 ten scenario weights, 0.1 each',
                  final_example='First 30 percent up-shock parent spanning a check, persistent sibling',
                  bootstrap=dict(policy_draws=2500,policy_seed=9601,precision_draws=4000,precision_seed=10531),
                  dh_contract=vars(dh.contract),python=platform.python_version(),torch=str(torch.__version__),
                  numpy=np.__version__,pandas=pd.__version__,
                  original_sha256=config['original_sha256'],dh_sha256=config['dh_sha256'],
                  original_gate2_cutoff=.5,review_cutoff=config['review_cut'],real_model_batch_parity_n=len(bench),
                  files={f:digest(out/f) for f in ('training_states.csv','precision_states.csv',
                                                    'split_accounts.csv','timing.json')})
    save_json(out/'manifest.json',manifest)


def check_manifest(out,config):
    manifest=read_json(out/'manifest.json')
    for field in ('original_sha256','dh_sha256'):
        if manifest[field]!=config[field]:
            raise ValueError('Input hashes do not match the locked protocol')
    for file,hashed in manifest['files'].items():
        if digest(out/file)!=hashed:
            raise ValueError(f'Locked file changed: {file}')
    return manifest


def precision(out,config,manifest):
    if (out/'budget.json').exists():
        raise FileExistsError('The precision decision is already locked')
    file=out/'precision_states.csv'
    panel=read_csv(file)
    x=score_panel(config,file,out/'precision_draws',INITIAL,manifest['workers'],keep_draws=True)
    initial,flags=qualify(panel,x,'initial',tuple(INITIAL))
    def all_pass(table):
        return table.query("stratum=='all' and kind=='repeatability'").passes.eq(True).all()
    reports=[initial]
    flags_tables=[flags]
    selected=384 if all_pass(initial) else None
    if selected is None:
        y=score_panel(config,file,out/'precision_draws',FALLBACK,manifest['workers'],keep_draws=True)
        secondary,more_flags=qualify(panel,y,'fallback',tuple(FALLBACK))
        selected=1536 if all_pass(secondary) else None
        reports.append(secondary)
        flags_tables.append(more_flags)
        x=pd.concat([x,y[y.replicate.ne('1536-R')]],ignore_index=True)
    save_csv(x,out/'precision_scores.csv')
    table=pd.concat(reports,ignore_index=True)
    save_csv(table,out/'precision_comparisons.csv')
    save_csv(pd.concat(flags_tables,ignore_index=True),out/'precision_flags.csv')
    audited=audit_precision(out,panel,Contract(**manifest['dh_contract']))
    save_json(out/'budget.json',dict(selected=selected,precision_pass=selected is not None,
              final_phase=reports[-1].phase.iloc[0],estimates_audited=audited,
              manifest_sha256=digest(out/'manifest.json'),compared_sha256=digest(out/'precision_comparisons.csv')))
    print(f'Precision decision: {selected}',flush=True)


def fitted_gate(out,law,threshold,seed_index=None):
    states=torch.load(out/f'{law}.pt',weights_only=True,map_location='cpu')
    selected=states if seed_index is None else [states[seed_index]]
    models=[]
    for weights in selected:
        model=DecisionNet()
        model.load_state_dict(weights,strict=True)
        models.append(model.eval().requires_grad_(False))
    return Repair('replay_mlp',2,threshold,None,models)


def fit_and_validate(out,config,dh,gates,manifest):
    status=read_json(out/'budget.json')
    if status['selected'] is None:
        raise ValueError('Precision failed, so fitting is closed')
    assert status['manifest_sha256']==digest(out/'manifest.json')
    assert status['compared_sha256']==digest(out/'precision_comparisons.csv')
    if (out/'selection.json').exists():
        raise FileExistsError('Selection already recorded')
    file=out/'training_states.csv'
    base=read_csv(file)
    scores=score_panel(config,file,out/'train_scores',{'train':(status['selected'],TRAIN_STREAM)},
                       manifest['workers'],keep_draws=False).merge(base[['state_num','state_id','stratum']],on='state_num')
    pivot=scores.pivot(index='state_num',columns='law',values='expiry_benefit')
    save_csv(scores,out/'training_scores.csv')
    save_json(out/'training_targets.json',dict(states=len(base),changed=int(((pivot.Branch>0)!=(pivot.Diffusion>0)).sum()),
        near_ties={k:int(pivot[k].abs().le(.001).sum()) for k in LAWS}))
    for law in LAWS:
        train=base.merge(scores[scores.law.eq(law)][['state_num','expiry_benefit']],on='state_num')
        fit(train,'expiry_benefit',out/f'{law}.pt')
    cut=config['review_cut']
    observed={}
    for name in ('original','scheduled'):
        path=out/'validation'/f'paths_{name}.csv'
        if path.is_file():
            observed[name]=read_csv(path)
        else:
            rows,paths=replay_policy('validation',dh,gates,cut,name)
            save_run(out,'validation',name,rows,paths)
            observed[name]=paths
    ref=observed['original']
    grid=[]
    for law in LAWS:
        for threshold in GRID:
            tag=f'{law}_{threshold:.3f}'
            path=out/'validation'/f'paths_{tag}.csv'
            if path.is_file():
                paths=read_csv(path)
            else:
                _,paths=replay_policy('validation',dh,gates,cut,tag,fitted_gate(out,law,threshold),paths_only=True)
                save_run(out,'validation',tag,None,paths)
            result=comparison(paths,ref,boot=False)
            feasible=result['fee_delta']<=FEE_LIMIT and result['call_delta']<=CALL_LIMIT
            if feasible and result['delta']<0:
                result=comparison(paths,ref)
            grid.append(dict(law=law,threshold=threshold,feasible=feasible,**result))
    table=pd.DataFrame(grid).sort_values(['es95','fees','calls','threshold','law'])
    for key in ('low','high'):
        if key not in table:
            table[key]=np.nan
    table['eligible']=table.feasible & table.high.lt(0)
    save_csv(table,out/'validation_grid.csv')
    chosen={}
    for law in LAWS:
        group=table[table.law.eq(law)]
        preferred=group[group.eligible] if group.eligible.any() else (group[group.feasible] if group.feasible.any() else group)
        chosen[law]=float(preferred.iloc[0].threshold)
    candidate=None if not table.eligible.any() else table[table.eligible].iloc[0][['law','threshold']].to_dict()
    save_json(out/'selection.json',dict(candidate=candidate,cutoffs=chosen,
        weights={law:digest(out/f'{law}.pt') for law in LAWS},budget_hash=digest(out/'budget.json'),
        grid_hash=digest(out/'validation_grid.csv'),manifest_hash=digest(out/'manifest.json')))
    print('Locked replacement candidate:',candidate,flush=True)


def final(out,config,dh,gates):
    choice=read_json(out/'selection.json')
    for k,f in [('budget_hash','budget.json'),('grid_hash','validation_grid.csv'),('manifest_hash','manifest.json')]:
        assert digest(out/f)==choice[k]
    cut=config['review_cut']
    for law,h in choice['weights'].items():
        assert digest(out/f'{law}.pt')==h
    all_paths={}
    local=[]
    alert=[]
    results=out/'final'
    for name in ('original','scheduled',*LAWS):
        f=results/f'paths_{name}.csv'
        if f.is_file():
            paths=read_csv(f)
            rows=read_csv(results/f'decisions_{name}.csv.gz')
        else:
            policy=None if name not in LAWS else fitted_gate(out,name,choice['cutoffs'][name])
            rows,paths=replay_policy('final',dh,gates,cut,name,policy)
            save_run(out,'final',name,rows,paths)
            rows,paths=read_csv(results/f'decisions_{name}.csv.gz'),read_csv(f)
        audit(rows,paths,dh.contract)
        all_paths[name]=paths
        local.extend(local_stats(rows,paths,dh.contract,name))
        alert.append(rows.loc[rows.sample_timeline&rows.branch.eq('persistent')])
    save_csv(pd.concat(alert),out/'alert_trace.csv')
    save_csv(pd.DataFrame(local),out/'own_account_errors.csv')
    ref=all_paths['original']
    rows=[dict(policy=name,benchmark='original',**comparison(paths,ref)) for name,paths in all_paths.items()]
    rows.append(dict(policy='Branch',benchmark='Diffusion',**comparison(all_paths['Branch'],all_paths['Diffusion'])))
    seed_rows=[]
    for law in LAWS:
        for i,seed in enumerate(FIT_SEEDS):
            tag=f'{law}_seed{seed}'
            path=results/f'paths_{tag}.csv'
            if path.is_file():
                paths=read_csv(path)
            else:
                _,paths=replay_policy('final',dh,gates,cut,tag,fitted_gate(out,law,choice['cutoffs'][law],i),paths_only=True)
                save_run(out,'final',tag,None,paths)
            seed_rows.append(dict(law=law,seed=seed,threshold=choice['cutoffs'][law],**comparison(paths,ref)))
    save_csv(pd.DataFrame(seed_rows),out/'fit_seed_sensitivity.csv')
    save_csv(pd.DataFrame(rows),out/'terminal_comparisons.csv')
    save_csv(pd.concat([scenario_estimates(paths).assign(policy=name) for name,paths in all_paths.items()]),
             out/'terminal_scenarios.csv')
    candidate=choice['candidate']
    promote=False
    if candidate:
        item=next(r for r in rows if r['benchmark']=='original' and r['policy']==candidate['law'])
        promote=bool(item['high']<0 and item['fee_delta']<=FEE_LIMIT and item['call_delta']<=CALL_LIMIT)
    save_json(out/'deployment.json',dict(candidate=candidate,promote=promote,
                                       active=candidate['law'] if promote else 'original',final_ledgers_audited=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','prepare','precision','validate','final','report','run'])
    parser.add_argument('--original',type=Path)
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'result/gate2_round5')
    parser.add_argument('--graph',type=Path,default=ROOT/'graph/gate2_round5')
    parser.add_argument('--log',type=Path,default=ROOT/'sol_logs/09_gate2_round5.md')
    parser.add_argument('--workers',type=int,choices=range(1,9),default=min(4,os.cpu_count() or 1))
    args=parser.parse_args()
    out=args.output
    if args.stage=='smoke':
        checks=smoke()
        out.mkdir(exist_ok=True,parents=True)
        save_json(out/'engineering_checks.json',checks)
        print(checks)
        return
    if args.stage=='report':
        from round5_report import report
        report(out,args.graph,args.log)
        return
    config=frozen_config(args)
    dh,gates=load_frozen(config)
    if args.stage=='prepare' or (args.stage=='run' and not (out/'manifest.json').exists()):
        prepare(out,config,dh,gates,args.workers)
    manifest=check_manifest(out,config)
    if args.stage=='precision' or (args.stage=='run' and not (out/'budget.json').exists()):
        precision(out,config,manifest)
    if args.stage=='validate' or (args.stage=='run' and read_json(out/'budget.json')['precision_pass'] and
                                  not (out/'selection.json').exists()):
        fit_and_validate(out,config,dh,gates,manifest)
    if args.stage=='final' or (args.stage=='run' and (out/'selection.json').exists() and
                               not (out/'deployment.json').exists()):
        final(out,config,dh,gates)
    if args.stage=='run':
        from round5_report import report
        report(out,args.graph,args.log)

if __name__=='__main__':
    main()
