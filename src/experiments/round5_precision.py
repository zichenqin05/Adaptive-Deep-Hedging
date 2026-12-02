"""Round 5 paired-draw jobs, qualification and an independent evidence audit."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from gate2_round3 import digest, save_csv, save_json
from market import Contract, MINUTES, expected_shortfall
from policy import DecisionNet, Teacher
from round3_labels import round5_weights, simulate, strata_round5, weighted_es95

TIE = .001
INITIAL = {'384-A': (384, 10511), '384-B': (384, 10512), '1536-R': (1536, 10513)}
FALLBACK = {'1536-R': INITIAL['1536-R'], '1536-B': (1536, 10514), '3072-R': (3072, 10515)}
TRAIN_STREAM = 10521
LAWS = ('Diffusion', 'Branch')

def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', dtype={'state_num': 'uint64'})


def load_frozen(config):
    original, checkpoint = (Path(config[key]) for key in ('original', 'checkpoint'))
    if digest(original) != config['original_sha256'] or digest(checkpoint) != config['dh_sha256']:
        raise ValueError('A supplied checkpoint differs from the frozen digest')
    torch.set_num_threads(1)
    dh = Teacher(config['dh_root'], checkpoint)
    gates = DecisionNet()
    gates.load_state_dict(torch.load(original,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    return dh, gates.eval().requires_grad_(False)


def identity_inputs(config, panel, law, replicate, draws, seed):
    return dict(law=law, replicate=replicate, draws=draws, seed=seed, panel_sha256=digest(panel),
                **{k:config[k] for k in ('original_sha256','dh_sha256')})


def _worker_init(config):
    global _FROZEN
    _FROZEN = (*load_frozen(config),config['review_cut'])


def _worker_job(rows, stem, law, draws, seed, evidence, identity):
    dh, gates, cut = _FROZEN
    start=time.perf_counter()
    result=simulate(rows,dh,gates,cut,.5,draws,seed,branch_law=law=='Branch',round5=True,return_draws=evidence)
    if evidence:
        scores,raw=result
        np.savez_compressed(stem.with_suffix('.npz'),**raw)
    else:
        scores=result
    save_csv(scores,stem.with_suffix('.csv'))
    save_json(stem.with_suffix('.json'),identity)
    return stem.name,len(rows),time.perf_counter()-start


def score_panel(config, panel, output, plans, workers, *, keep_draws):
    rows=read_csv(panel).sort_values('state_id')
    output.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for name,(draws,seed) in plans.items():
        block=max(2, min(20, 6144//draws))
        for law in LAWS:
            target=output/name/law
            target.mkdir(parents=True,exist_ok=True)
            for start in range(0,len(rows),block):
                ids=rows.iloc[start:start+block]
                stem=target/f'{start:04d}'
                identity=identity_inputs(config,panel,law,name,draws,seed)
                identity['state_nums']=[int(x) for x in ids.state_num]
                done=stem.with_suffix('.json')
                if done.exists():
                    import json
                    if (json.loads(done.read_text(encoding='utf-8'))!=identity or
                            not stem.with_suffix('.csv').is_file() or
                            (keep_draws and not stem.with_suffix('.npz').is_file())):
                        raise ValueError(f'Score evidence mismatch in {stem}')
                    continue
                tasks.append((ids,stem,law,draws,seed,keep_draws,identity))
    if tasks:
        with ProcessPoolExecutor(max_workers=workers,initializer=_worker_init,initargs=(config,)) as pool:
            futures={pool.submit(_worker_job,*task):task for task in tasks}
            for future in as_completed(futures):
                stem,n,elapsed=future.result()
                task=futures[future]
                print(f'{task[1].parent.parent.name}/{task[2]}/{stem}: {n} states, {elapsed:.1f}s',flush=True)
    frames=[]
    for name in plans:
        for law in LAWS:
            x=pd.concat([read_csv(p) for p in sorted((output/name/law).glob('*.csv'))],ignore_index=True)
            assert x.state_num.is_unique and set(x.state_num)==set(rows.state_num)
            frames.append(x.assign(replicate=name,law=law))
    return pd.concat(frames,ignore_index=True)


def qualify(panel,scores,phase,plans):
    left,right,reference=plans
    comparisons=[(left,right),(left,reference),(right,reference)]
    groups,points=[],[]
    orient=panel[['state_num','state_id','parent','seed','stratum']].set_index('state_num')
    assert len(panel)==80 and panel.parent.nunique()==80
    for law in LAWS:
        subset=scores[scores.law.eq(law)].set_index(['replicate','state_num'])
        tasks=[('repeatability',a,b,subset.loc[a,'expiry_benefit'],subset.loc[b,'expiry_benefit'])
               for a,b in comparisons]
        for tag in plans:
            table=subset.loc[tag]
            tasks.append(('weight sensitivity',tag,tag+'-alternate',table.expiry_benefit,table.sensitivity_benefit))
        for kind,a,b,x,y in tasks:
            frame=orient.assign(score_left=x,score_right=y)
            assert frame[['score_left','score_right']].notna().all().all()
            frame['near_left']=abs(frame.score_left)<=TIE
            frame['near_right']=abs(frame.score_right)<=TIE
            frame['flip']=frame.score_left.gt(0)!=frame.score_right.gt(0)
            frame['material_flip']=frame.flip & ~frame.near_left & ~frame.near_right
            frame['signed_difference']=frame.score_left-frame.score_right
            frame['law'],frame['left'],frame['right'],frame['kind'],frame['phase']=law,a,b,kind,phase
            points.append(frame.reset_index())
            for stratum,g in [('all',frame),*frame.groupby('stratum',sort=True)]:
                rng=np.random.default_rng(10531)
                totals=np.zeros((3,4000))
                for _,block in g.groupby(['stratum','seed'],sort=True):
                    n=len(block)
                    sample=rng.integers(n,size=(4000,n))
                    cols=block[['flip','material_flip','signed_difference']].to_numpy(dtype=float)
                    totals+=cols[sample].sum(axis=1).T
                ci=np.quantile(totals/len(g),[.025,.975],axis=1)
                n=len(g)
                flip,material=int(g.flip.sum()),int(g.material_flip.sum())
                passes=(flip<=8 and material<=4) if stratum=='all' and kind=='repeatability' else None
                groups.append(dict(phase=phase,law=law,kind=kind,left=a,right=b,stratum=stratum,n=n,
                  flips=flip,material_flips=material,near_left=int(g.near_left.sum()),near_right=int(g.near_right.sum()),
                  flip_rate=flip/n,material_rate=material/n,delta_mean=g.signed_difference.mean(),
                  flip_low=ci[0,0],flip_high=ci[1,0],material_low=ci[0,1],material_high=ci[1,1],
                  delta_low=ci[0,2],delta_high=ci[1,2],passes=passes))
    return pd.DataFrame(groups),pd.concat(points,ignore_index=True)


def audit_precision(out,panel,contract):
    """Recompute each saved tail by walking its ordered draws and reconnect the cash ledger."""
    saved=read_csv(out/'precision_scores.csv').set_index(['replicate','law','state_num'])
    by_state=panel.set_index('state_num')
    counts=[]
    for path in sorted((out/'precision_draws').glob('*/*/*.npz')):
        replicate,law=path.parent.parent.name,path.parent.name
        with np.load(path,allow_pickle=False) as raw:
            spot=raw['terminal_spot']
            draws=spot.shape[1]
            loss=np.stack([raw['loss_wait'],raw['loss_trade']])
            cash,hold=raw['cash'],raw['position']
            fees=raw['fees']
            correct=np.maximum(spot-contract.strike,0)[None,:,:]-cash-hold*spot
            np.testing.assert_allclose(loss,correct,rtol=0,atol=1e-10)
            keys=raw['state_num']
            states=by_state.loc[keys]
            fee=abs(states.actual_target-states.holding)*states.spot*contract.fee_rate
            np.testing.assert_allclose(raw['initial_trade_fee'],np.broadcast_to(fee.to_numpy()[:,None],spot.shape),rtol=0,atol=1e-12)
            assert (fees>=0).all() and (fees[1]>=raw['initial_trade_fee']-1e-12).all()
            def manual(values,wts):
                mass=0.05
                total=0.
                for value,weight in sorted(zip(values,wts),key=lambda p:p[0],reverse=True):
                    used=min(mass,weight)
                    total+=used*value
                    mass-=used
                    if mass<=1e-15:
                        break
                return total/.05
            for i,key in enumerate(keys):
                expected=saved.loc[(replicate,law,key)]
                for ch,weights,column in [('primary',raw['weight'][i],'expiry_benefit'),
                                          ('alternate',raw['sensitivity_weight'][i],'sensitivity_benefit')]:
                    a,b=(manual(loss[j,i],weights) for j in range(2))
                    np.testing.assert_allclose(a-b,expected[column],rtol=0,atol=1e-10)
                    if ch=='primary':
                        np.testing.assert_allclose([a,b],expected[['expiry_hold','expiry_trade']].to_numpy(dtype=float),
                                                   rtol=0,atol=1e-10)
                for cell in np.unique(raw['cell'][i]):
                    mask=raw['cell'][i]==cell
                    count=int(mask.sum())
                    weights=raw['weight'][i,mask]
                    alternate=raw['sensitivity_weight'][i,mask]
                    probability=1. if cell<0 else 1/9
                    alt_probability=1. if cell<0 else (.5,.25,.25)[cell//3]/3
                    np.testing.assert_allclose(weights,probability/count,rtol=0,atol=1e-15)
                    np.testing.assert_allclose(alternate,alt_probability/count,rtol=0,atol=1e-15)
                    counts.append(dict(replicate=replicate,law=law,state_num=int(key),cell=int(cell),
                                       depth=None if cell<0 else (0.,.5,1.)[cell//3],
                                       delay=None if cell<0 else (12,27,46)[cell%3],
                                       count=count,probability=probability,weight_per_draw=probability/count,
                                       alternate_probability=alt_probability,
                                       alternate_weight_per_draw=alt_probability/count))
    cells=pd.DataFrame(counts)
    sizes=cells.groupby(['replicate','law','state_num'])['count'].sum()
    pd.testing.assert_series_equal(sizes,saved['draws'].sort_index(),check_names=False)
    save_csv(cells,out/'precision_cells.csv')
    return len(saved)


def smoke():
    """Exercise estimator and ledger identities without making a frozen-policy claim."""
    torch.set_num_threads(1)
    assert abs(weighted_es95([1,4,5],[.88,.08,.04])-4.8)<1e-12
    values=np.random.default_rng(55).normal(size=(2,23))
    np.testing.assert_allclose(weighted_es95(values,np.ones(23)/23),expected_shortfall(values),atol=1e-14)
    cells,counts=strata_round5(19)
    np.testing.assert_allclose(np.bincount(cells,weights=round5_weights(cells,counts)),np.ones(9)/9)
    class DH:
        contract=Contract(100.,100.,.04,2,1/252,.001)
        def propose(self, day, spot, variance, position):
            return position
    dh=DH()
    gates=DecisionNet().eval()
    frame=pd.DataFrame([
        dict(state_num=781,day=0,minute=MINUTES-3,spot=101.,variance=.04,holding=.5,
             cash_before=-49.,actual_target=.5,review_value=0.,mismatch_band=0.,observed_return=.02),
        dict(state_num=127,day=1,minute=MINUTES-1,spot=101.,variance=.04,holding=.5,
             cash_before=-49.,actual_target=.8,review_value=0.,mismatch_band=0.,observed_return=.0001),
        dict(state_num=901,day=1,minute=MINUTES-26,spot=103.,variance=.04,holding=.2,
             cash_before=-20.,actual_target=.6,review_value=0.,mismatch_band=0.,observed_return=.03)])
    base,raw=simulate(frame,dh,gates,0.,0.,19,10111,branch_law=True,round5=True,return_draws=True)
    assert base.set_index('state_num').expiry_benefit.loc[781]==0
    end=np.flatnonzero(raw['state_num']==127)[0]
    s=raw['terminal_spot'][end]
    hold=np.maximum(s-100,0)+49-.5*s
    fees=abs(.8-.5)*101.*.001
    trade=np.maximum(s-100,0)+49+(.8-.5)*101.+fees-.8*s
    np.testing.assert_allclose(raw['loss_wait'][end],hold,rtol=0,atol=1e-12)
    np.testing.assert_allclose(raw['loss_trade'][end],trade,rtol=0,atol=1e-12)
    np.testing.assert_allclose(raw['fees'][1,end],fees,rtol=0,atol=1e-12)
    separate=[]
    for _,state in frame.iloc[::-1].iterrows():
        # Keep the source integer columns rather than coercing them through iterrows.
        one=frame.loc[frame.state_num.eq(int(state.state_num))]
        separate.append(simulate(one,dh,gates,0.,0.,19,10111,branch_law=True,round5=True))
    pd.testing.assert_frame_equal(base.sort_values('state_num').reset_index(drop=True),
                                  pd.concat(separate).sort_values('state_num').reset_index(drop=True))
    one=frame.query('state_num==127')
    diffusion=simulate(one,dh,gates,0.,0.,19,10111,round5=True)
    pd.testing.assert_frame_equal(diffusion,base[base.state_num.eq(127)].reset_index(drop=True))
    return dict(weighted_tail='passed',equal_weight_tail='passed',cell_probability='passed',
                zero_size='passed',last_quote_and_once_only_fee='passed',stable_batch_and_order='passed',
                untriggered_law_parity='passed',scope='engineering smoke with deterministic holdings fixture')
