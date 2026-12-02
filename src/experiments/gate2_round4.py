"""Four stages for the event-clock and one-order experiment."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from diagnostic_market import SCENARIOS
from diagnostic_models import Repair, arrays
from diagnostic_replay import EXTRA, STATE, audit, local_reference, replay
from gate2_round3 import CALL_LIMIT, FEE_LIMIT, TIE, digest, repair_for, save_csv, save_json
from policy import DecisionNet, Teacher
from round3_labels import simulate
from round4_market import BRANCHES, CLOCKS, SPLITS, ClockMarket
from run_pilot import DEFAULT_TEACHER, ROOT

R2 = ROOT/'result/gate_diagnostics'
R3 = ROOT/'result/gate2_round3'
GRID = (.35,.40,.45,.475,.50,.525,.55,.60,.65)
FIT_SEEDS = (9501,9502)
TRAIN_SIZE = 480
ENRICHED_SEVERE = 120
BOOT_DRAWS = 2500
BOOT_SEED = 9601
REPEAT_SIGN_LIMIT = .10
MATERIAL_SIGN_LIMIT = .05

def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def policy(out, name, threshold, base, fit_index=None):
    if name == 'threshold':
        return Repair('frozen',2,threshold,base)
    if name == 'round3_B':
        return repair_for(R3,'B',threshold,fit_index)
    bundle = torch.load(out/f'{name}.pt',weights_only=True,map_location='cpu')
    if fit_index is not None:
        bundle = [bundle[fit_index]]
    networks = []
    for weights in bundle:
        net = DecisionNet()
        net.load_state_dict(weights,strict=True)
        networks.append(net.eval().requires_grad_(False))
    return Repair('replay_mlp',2,threshold,None,networks)


def run(split, dh, base, cut, name, repair=None, *, action=None, paths_only=False):
    start = time.perf_counter()
    market = ClockMarket(dh.contract,split)
    rows, paths = replay(market,dh,base,cut,'scheduled' if name=='scheduled' else 'adaptive',repair,
                         capture_states=True,event_action=action,paths_only=paths_only)
    paths['variant'] = name
    if rows is not None:
        rows['variant'] = name
        rows['proposal'] = rows.actual_target
        rows['proposed_change'] = rows.proposal-rows.holding
        rows['estimated_fee'] = abs(rows.proposed_change)*rows.spot*dh.contract.fee_rate
        audit(rows,paths,dh.contract)
    print(f'{split} {name}: {len(paths)} paths in {time.perf_counter()-start:.1f} s',flush=True)
    return rows,paths


def event_snapshots(rows):
    return rows.loc[(rows.clock!='none')&(rows.branch=='persistent')&(rows.day==rows.event_day)&
                    (rows.minute==rows.shock_minute)].copy()


def save_run(out,split,name,rows,paths):
    folder = out/split
    folder.mkdir(exist_ok=True)
    if rows is not None:
        save_csv(rows,folder/f'decisions_{name}.csv.gz')
    save_csv(paths,folder/f'paths_{name}.csv')


def sample_training(rows, contract):
    # Treat sibling copies of an observable decision as one candidate.
    key = ['parent','clock','day','minute',*STATE,*EXTRA]
    pool = rows[rows.called].drop_duplicates(key)
    rng = np.random.default_rng(9503)
    ordinary = pool.sample(n=TRAIN_SIZE,random_state=rng).copy()
    common = ordinary[~ordinary.forced].sample(n=TRAIN_SIZE-ENRICHED_SEVERE,random_state=rng)
    severe = pool[pool.forced].sample(n=ENRICHED_SEVERE,random_state=rng)
    enriched = pd.concat([common,severe],ignore_index=True)
    union = pd.concat([ordinary,enriched]).drop_duplicates('state_id').reset_index(drop=True)
    union['state_num'] = np.arange(len(union))
    a,b = local_reference(union,contract,1024)
    union['hour_benefit'] = a-b
    members = pd.concat([f[['state_id']].assign(sampler=n) for f,n in ((ordinary,'ordinary'),(enriched,'enriched'))])
    assert members.groupby('sampler').size().eq(TRAIN_SIZE).all()
    return union,members


def monte_carlo(rows, dh, base, cut, draws, seed, branch, size=32):
    blocks=[]
    for start in range(0,len(rows),size):
        data = rows.iloc[start:start+size]
        now=time.perf_counter()
        blocks.append(simulate(data,dh,base,cut,.5,draws,seed,branch_law=branch))
        print(f'Label stream {seed}, branch={branch}, {start+len(data)}/{len(rows)} at {draws} draws in {time.perf_counter()-now:.1f}s',flush=True)
    return pd.concat(blocks,ignore_index=True)


def attach_ids(rows,split):
    rows['state_id'] = (rows[['parent','clock','branch','day','minute']].astype(str).agg('/'.join,axis=1)
                        .radd(split+'/'))


def historical(out):
    counts={}
    info=read(R3/'split_membership.csv')
    hist=info.query("split=='heldout' and scenario in ['rally_reversal','selloff_recovery']").copy()
    hist['fork']=hist.shock_minute+hist.delay
    for name in ('scheduled','original','A'):
        rows=pd.read_csv(R3/'heldout'/f'decisions_{name}.csv.gz',
                         usecols=['scenario','seed','path','day','minute','filled_qty'])
        x=rows[rows.filled_qty.ne(0)].merge(hist,on=['scenario','seed','path'])
        n=x.query('day==event_day and minute>=shock_minute and minute<fork')[['scenario','seed','path']].drop_duplicates().shape[0]
        counts[name]=n
    assert counts=={'scheduled':0,'original':112,'A':155}
    train=read(R3/'arm_states.csv').merge(read(R3/'states.csv'),on=['state_id','state_num'])
    assert int(train.query("arm=='A'").forced.sum())==4
    p=read(R3/'label_precision_signs.csv')
    assert int(p.expiry_sign_change.sum())==7
    save_json(out/'historical.json',dict(temporary_parents=len(hist),interval_fill_counts=counts,
                                       A_severe=4,A_states=480,expiry_sign_changes=7,repeats=len(p)))


def prepare(out,dh,base,cut,identity,draws=None):
    out.mkdir(parents=True,exist_ok=False)
    design=dict(version='4.0',splits={k:v for k,v in SPLITS.items() if k!='smoke'},
                weights={s:.1 for s in SCENARIOS},clock_weights={k:.5 for k in CLOCKS},
                reversal_depth_weights={'half':.5,'full':.5},branch_label_probabilities={k:1/3 for k in BRANCHES},
                label_duration_probabilities={str(k):1/3 for k in (12,27,46)},fit_seeds=FIT_SEEDS,
                thresholds=GRID,fee_limit=FEE_LIMIT,calls_limit=CALL_LIMIT,near_tie=TIE,
                sign_limits={'any':REPEAT_SIGN_LIMIT,'outside_band_both':MATERIAL_SIGN_LIMIT},
                seed_ordinary_enriched=9503,seed_precision_sample=9504,bootstrap_seed=BOOT_SEED,
                bootstrap_draws=BOOT_DRAWS,features=STATE+EXTRA,**identity,
                selection='validation: smallest ES95 among cost-feasible candidates with paired upper 95% bound below zero. If none, keep the frozen original.',
                example='first seed/path with a designed 30% up shock spanning a check, all three siblings.',
                deployment='one locked candidate, paired upper 95% bound below zero, fee <= +0.02 and DH calls <= +5.')
    save_json(out/'design.json',design)
    historical(out)
    membership=[]
    for split in ('development','validation','final'):
        market=ClockMarket(dh.contract,split)
        market.verify_design()
        membership.append(market.info.assign(split=split))
    shared=pd.concat(membership,ignore_index=True)
    assert shared.groupby('parent').split.nunique().eq(1).all() and all(shared.seed.ge(9101))
    save_csv(shared,out/'split_accounts.csv')
    dev, paths=run('development',dh,base,cut,'original')
    attach_ids(dev,'development')
    save_run(out,'development','original',dev,paths)
    states,members=sample_training(dev,dh.contract)
    save_csv(states,out/'sampler_states.csv')
    save_csv(members,out/'sampler_members.csv')
    probe=event_snapshots(dev).query('called').sample(n=10,random_state=9505).assign(state_num=np.arange(10))
    before=time.perf_counter()
    smoke=simulate(probe,dh,base,cut,.5,96,9520,branch_law=True)
    elapsed=time.perf_counter()-before
    save_csv(smoke,out/'timed_development_labels.csv')
    base_draws=draws if draws is not None else (128 if elapsed<8 else 96)
    high_draws=4*base_draws
    manifest=dict(design,timed_states=10,timings_draws=96,timed_seconds=elapsed,base_draws=base_draws,
                  precision_cap=high_draws,final_decision_stream=9533,precision_draw_streams=[9531,9532],
                  branch_law_trigger='current intraday absolute quote return at or above 0.0075',
                  versions=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                                scipy=scipy.__version__,pandas=pd.__version__))
    save_json(out/'manifest.json',manifest)
    val,val_paths=run('validation',dh,base,cut,'original')
    attach_ids(val,'validation')
    save_run(out,'validation','original',val,val_paths)
    shock=event_snapshots(val).query('called').groupby(['direction','clock']).sample(n=6,random_state=9504)
    rest=val.query("called and not forced").sample(n=8,random_state=9506)
    p=pd.concat([shock,rest],ignore_index=True)
    p['state_num']=np.arange(len(p))
    save_csv(p,out/'precision_states.csv')
    precision_labels(out, p, dh, base, cut, manifest)


def precision_labels(out, p, dh, base, cut, manifest, *, reuse_diffusion=False):
    base_draws,high_draws=manifest['base_draws'],manifest['precision_cap']
    repeated=[]
    for law,aware in [('diffusion',False),('branch',True)]:
        if law=='diffusion' and reuse_diffusion:
            repeated.append(read(out/'label_repeats.csv').query("law=='diffusion'"))
            continue
        lo=monte_carlo(p,dh,base,cut,base_draws,9531,aware)
        hi=monte_carlo(p,dh,base,cut,high_draws,9532,aware)
        for label,x in [('base',lo),('repeat',hi)]:
            repeated.append(x.assign(law=law,budget=label))
    save_csv(pd.concat(repeated),out/'label_repeats.csv')
    pair=pd.concat(repeated).pivot(index='state_num',columns=['law','budget'],values='expiry_benefit')
    table={}
    for name in ('diffusion','branch'):
        a,b=pair[name]['base'],pair[name]['repeat']
        flips=(a>0)!=(b>0)
        material=flips & (abs(a)>TIE) & (abs(b)>TIE)
        table[name]=dict(n=len(a),sign_flips=int(flips.sum()),material_flips=int(material.sum()),
                         near_ties_base=int((abs(a)<=TIE).sum()),near_ties_repeat=int((abs(b)<=TIE).sum()),
                         mean_abs_difference=float(abs(a-b).mean()),
                         passed=bool(flips.mean()<=REPEAT_SIGN_LIMIT and material.mean()<=MATERIAL_SIGN_LIMIT))
    a,b=pair['diffusion']['repeat'],pair['branch']['repeat']
    table['between_laws_high']=dict(n=len(a),sign_flips=int(((a>0)!=(b>0)).sum()),
                                   material_flips=int(((a*b<0)&(abs(a)>TIE)&(abs(b)>TIE)).sum()))
    save_json(out/'precision_decision.json',table)
    print(json.dumps(table,indent=2),flush=True)


def fit(training, label, path):
    state,proposal=map(torch.from_numpy,arrays(training))
    targets=torch.from_numpy(training[label].gt(0).to_numpy(dtype='float32',copy=True))
    assert 0<targets.sum()<len(training)
    ensemble=[]
    for seed in FIT_SEEDS:
        torch.manual_seed(seed)
        net=DecisionNet()
        for prefix,values in [('state',state),('proposal',proposal)]:
            getattr(net,prefix+'_mean').copy_(values.mean(0))
            getattr(net,prefix+'_scale').copy_(values.std(0).clamp_min(1e-5))
        optimizer=torch.optim.Adam([*net.encoder.parameters(),*net.order.parameters()],lr=.003)
        for _ in range(40):
            for idx in torch.randperm(len(targets)).split(64):
                logits=net.order_logits(net.encode(state[idx]),proposal[idx])
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,targets[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        ensemble.append(net.state_dict())
    torch.save(ensemble,path)


def validation(out,dh,base,cut):
    from round4_stats import clock_comparison, comparison, local_stats
    if (out/'selection.json').exists():
        raise FileExistsError(out/'selection.json')
    states=read(out/'sampler_states.csv')
    members=read(out/'sampler_members.csv')
    for name, ids in members.groupby('sampler',sort=False):
        fit(ids.merge(states,on='state_id',validate='one_to_one'),'hour_benefit',out/f'{name}.pt')
    precision=json.loads((out/'precision_decision.json').read_text(encoding='utf-8'))
    names=['threshold','round3_B','ordinary','enriched']
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    if all(precision[l]['passed'] for l in ('diffusion','branch')):
        same=members.query("sampler=='ordinary'").merge(states,on='state_id',validate='one_to_one')
        for law in ('diffusion','branch'):
            labels=monte_carlo(same,dh,base,cut,manifest['base_draws'],9531,law=='branch')
            save_csv(labels,out/f'expiry_fit_labels_{law}.csv')
            fit(same.merge(labels,on='state_num',validate='one_to_one'),'expiry_benefit',out/f'{law}.pt')
            names.append(law)
    ref=read(out/'validation/paths_original.csv')
    frozen_policies={'original':ref}
    for name,repair in [('A',repair_for(R3,'A',.35)),('scheduled',None)]:
        _,paths=run('validation',dh,base,cut,name,repair,paths_only=True)
        save_run(out,'validation',name,None,paths)
        frozen_policies[name]=paths
    clock,gaps=clock_comparison(frozen_policies)
    save_csv(clock,out/'validation_clock_cells.csv')
    save_csv(gaps,out/'validation_clock_contrasts.csv')
    records=[]
    for name in names:
        for threshold in GRID:
            tag=f'{name}_{threshold:.3f}'
            path=out/'validation'/f'paths_{tag}.csv'
            if path.exists():
                paths=read(path)
            else:
                _,paths=run('validation',dh,base,cut,tag,policy(out,name,threshold,base),paths_only=True)
                save_run(out,'validation',tag,None,paths)
            m=comparison(paths,ref,boot=False)
            feasible=m['fee_delta']<=FEE_LIMIT and m['call_delta']<=CALL_LIMIT
            records.append(dict(policy=name,threshold=threshold,feasible=feasible,**m))
    table=pd.DataFrame(records).sort_values(['delta','threshold','policy'])
    save_csv(table,out/'validation_grid.csv')
    chosen=[]
    log=local_stats(read(out/'validation/decisions_original.csv.gz'),ref,dh.contract,'original')
    for name in names:
        rows=table[table.policy==name]
        best=(rows[rows.feasible] if rows.feasible.any() else rows).iloc[0]
        t=float(best.threshold)
        f,p=run('validation',dh,base,cut,name,policy(out,name,t,base))
        save_run(out,'validation',name,f,p)
        log.extend(local_stats(f,p,dh.contract,name))
        detail=dict(policy=name,threshold=t,feasible=bool(best.feasible),**comparison(p,ref))
        if name!='threshold':
            for i, seed in enumerate(FIT_SEEDS if name!='round3_B' else [8401,8402]):
                tag=f'{name}_seed{seed}'
                _,per_seed=run('validation',dh,base,cut,tag,policy(out,name,t,base,i),paths_only=True)
                save_run(out,'validation',tag,None,per_seed)
                for metric,value in comparison(per_seed,ref,boot=False).items():
                    detail[f'{metric}_seed{seed}']=value
        chosen.append(detail)
    summary=pd.DataFrame(chosen).sort_values(['delta','policy'])
    save_csv(summary,out/'validation_choices.csv')
    save_csv(pd.DataFrame(log),out/'validation_gate_errors.csv')
    winner=summary[summary.feasible & summary.high.lt(0)]
    candidate=None if winner.empty else winner.iloc[0][['policy','threshold']].to_dict()
    save_json(out/'selection.json',dict(candidate=candidate,fit_hashes={p.stem:digest(p) for p in out.glob('*.pt')},
                                       manifest_sha256=digest(out/'manifest.json'),
                                       precision_passed=all(precision[l]['passed'] for l in ('diffusion','branch'))))
    print('Frozen candidate:',candidate,flush=True)


def final(out,dh,base,cut):
    frozen=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    assert digest(out/'manifest.json')==frozen['manifest_sha256']
    assert all(digest(out/f'{k}.pt')==h for k,h in frozen['fit_hashes'].items())
    folder=out/'final'
    frozen_policies={'original':None,'A':repair_for(R3,'A',.35),'scheduled':None}
    c=frozen['candidate']
    if c:
        frozen_policies['candidate']=policy(out,c['policy'],c['threshold'],base)
    for name,repair in frozen_policies.items():
        if not (folder/f'paths_{name}.csv').exists():
            rows,paths=run('final',dh,base,cut,name,repair)
            save_run(out,'final',name,rows,paths)
    for clone in ('wait','trade'):
        tag=f'clone_{clone}'
        if not (folder/f'paths_{tag}.csv').exists():
            rows,paths=run('final',dh,base,cut,tag,action=clone)
            save_run(out,'final',tag,rows,paths)
    saved=read(folder/'decisions_original.csv.gz')
    snapshots=event_snapshots(saved)
    attach_ids(snapshots,'final')
    snapshots['state_num']=np.arange(len(snapshots))
    save_csv(snapshots,out/'shock_snapshots.csv')
    if not (out/'decision_time_labels.csv').exists():
        manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        called=snapshots[snapshots.called & snapshots.proposed_change.abs().ge(1e-12)]
        cache=out/'decision_time_batches'
        cache.mkdir(exist_ok=True)
        parts=[]
        for start in range(0,len(called),32):
            path=cache/f'batch_{start:04d}.csv'
            if not path.exists():
                block=monte_carlo(called.iloc[start:start+32],dh,base,cut,manifest['base_draws'],9533,True)
                save_csv(block,path)
            parts.append(read(path))
        save_csv(pd.concat(parts,ignore_index=True),out/'decision_time_labels.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','prepare','refresh-precision','validate','final','report'])
    parser.add_argument('--output',type=Path,default=ROOT/'result/gate2_round4')
    parser.add_argument('--graph',type=Path,default=ROOT/'graph/gate2_round4')
    parser.add_argument('--dh-root',type=Path,default=DEFAULT_TEACHER)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--draws',type=int,choices=(96,128),
                        help='Reuse a recorded continuation budget during prepare')
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=args.output
    checkpoint=args.checkpoint or args.dh_root/'results/single_call_option/ours_stock/experiment.pt'
    if args.stage=='report':
        # Read-back audit needs the contract and saved accounts only.
        manifest_path=out/'manifest.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        frozen=json.loads((out/'selection.json').read_text(encoding='utf-8'))
        assert digest(manifest_path)==frozen['manifest_sha256']
        assert digest(checkpoint)==manifest['dh_sha256']
        assert all(digest(out/f'{k}.pt')==h for k,h in frozen['fit_hashes'].items())
        from round4_report import report
        report(out,args.graph,Teacher(args.dh_root,checkpoint).contract)
        return
    r2=json.loads((R2/'protocol.json').read_text(encoding='utf-8'))
    r3=json.loads((R3/'selection.json').read_text(encoding='utf-8'))
    original=ROOT/'result/pilot/decision.pt'
    identity=dict(original_sha256=digest(original),dh_sha256=digest(checkpoint),
                  A_sha256=digest(R3/'arm_A.pt'),B_sha256=digest(R3/'arm_B.pt'),
                  gate1_threshold=r2['frozen_thresholds'][0],A_threshold=.35,original_threshold=.5)
    assert identity['original_sha256']==r2['decision_sha256'] and identity['dh_sha256']==r2['dh_sha256']
    assert all(identity[f'{v}_sha256']==r3['model_sha256'][v] for v in ('A','B'))
    dh=Teacher(args.dh_root,checkpoint)
    base=DecisionNet()
    base.load_state_dict(torch.load(original,weights_only=True,map_location='cpu')['state_dict'],strict=True)
    base.eval().requires_grad_(False)
    cut=identity['gate1_threshold']
    if args.stage=='smoke':
        ClockMarket(dh.contract,'smoke').verify_design()
        for action in (None,'wait','trade'):
            run('smoke',dh,base,cut,str(action),action=action)
    elif args.stage=='prepare':
        prepare(out,dh,base,cut,identity,args.draws)
    else:
        manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        assert all(manifest[k]==v for k,v in identity.items())
        if args.stage=='refresh-precision':
            if (out/'selection.json').exists():
                raise FileExistsError('Selection is already locked')
            manifest['branch_law_trigger']='current intraday absolute quote return at or above 0.0075'
            manifest['example']='first seed/path with a designed 30% up shock spanning a check, all three siblings.'
            save_json(out/'manifest.json',manifest)
            precision_labels(out,read(out/'precision_states.csv'),dh,base,cut,manifest,reuse_diffusion=True)
        elif args.stage=='validate':
            validation(out,dh,base,cut)
        elif args.stage=='final':
            final(out,dh,base,cut)

if __name__=='__main__':
    main()
