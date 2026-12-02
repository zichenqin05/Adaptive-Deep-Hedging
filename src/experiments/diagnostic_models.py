"""Fit on replay states, calibrate on independent paths and freeze one repair."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn

from diagnostic_market import CRITERIA
from diagnostic_replay import STATE, EXTRA
from policy import DecisionNet

def load_decisions(out,split,variant='A'):
    return pd.read_csv(out/split/f'decisions_{variant}.csv.gz',float_precision='round_trip')

def arrays(df):
    return (df[STATE].to_numpy(dtype='float32',copy=True),df[EXTRA].to_numpy(dtype='float32',copy=True))

class Repair:
    def __init__(self,name,gate,cut,base,models=None,logistic=None):
        self.name,self.gate,self.cut=name,gate,cut
        self.models=models if models is not None else [base]
        self.logistic=logistic

    @torch.inference_mode()
    def score(self,state,extra=None):
        if self.name=='logistic':
            x=state if self.gate==1 else np.column_stack([state,extra])
            mean,scale,coef,intercept=self.logistic
            return expit(((x-mean)/scale)@coef+intercept)
        x=torch.from_numpy(state)
        preds=[]
        for net in self.models:
            enc=net.encode(x)
            logit=(net.review(enc).flatten() if self.gate==1 else
                   net.order_logits(enc,torch.from_numpy(extra)))
            preds.append(logit.sigmoid().numpy())
        return np.mean(preds,axis=0)

def train_models(train,gate):
    x,extra=arrays(train)
    y=(train.benefit.to_numpy()>0).astype('float32')
    design=np.asarray(x if gate==1 else np.column_stack([x,extra]),dtype='float64')
    mu,scale=design.mean(0),np.maximum(design.std(0),1e-5)
    design=(design-mu)/scale
    def objective(w):
        z=design@w[:-1]+w[-1]
        error=expit(z)-y
        val=np.mean(np.logaddexp(0,z)-y*z)+0.0005*(w[:-1]@w[:-1])
        grad=np.r_[design.T@error/len(y)+0.001*w[:-1],error.mean()]
        return val,grad
    fitted=minimize(objective,np.zeros(design.shape[1]+1),jac=True,method='L-BFGS-B')
    if not fitted.success: raise RuntimeError(fitted.message)
    logistic=[mu,scale,fitted.x[:-1],fitted.x[-1]]
    x,extra,y=map(torch.from_numpy,(x,extra,y))
    models=[]
    for seed in [7101,7102]:
        torch.manual_seed(seed)
        net=DecisionNet()
        for prefix,data in [('state',x),('proposal',extra)]:
            getattr(net,prefix+'_mean').copy_(data.mean(0))
            getattr(net,prefix+'_scale').copy_(data.std(0).clamp_min(1e-5))
        opt=torch.optim.Adam(net.parameters(),lr=0.003)
        criterion=nn.BCEWithLogitsLoss()
        for _ in range(20):
            for ids in torch.randperm(len(y)).split(128):
                enc=net.encode(x[ids])
                objective=criterion(net.review(enc).flatten(),y[ids])+criterion(net.order_logits(enc,extra[ids]),y[ids])
                opt.zero_grad()
                objective.backward()
                opt.step()
        models.append(net.eval().requires_grad_(False))
    return logistic,models

def errors(gate,selected,benefit):
    miss=np.where(~selected & (benefit>0),benefit,0.)
    harm=np.where(selected & (benefit<0),-benefit,0.) if gate==2 else np.zeros(len(benefit))
    return miss,harm

def select(out,base,cutoff):
    if (out/'selection.json').exists(): raise FileExistsError('Selection already frozen')
    tr=load_decisions(out,'train').query('eligible').copy()
    va=load_decisions(out,'validation').query('eligible').copy()
    missed1=tr.loc[~tr.called,'benefit'].clip(lower=0).sum()
    m,h=errors(2,tr.approved.to_numpy(),tr.benefit.to_numpy())
    penalty2=(m+h)[tr.called].sum()
    gate=1 if missed1>penalty2 else 2
    cutoff=cutoff if gate==1 else 0.5
    logistic,models=train_models(tr,gate)
    np.savez(out/'logistic.npz',mean=logistic[0],scale=logistic[1],coef=logistic[2],intercept=logistic[3])
    torch.save([m.state_dict() for m in models],out/'replay_mlp.pt')
    subset=va if gate==1 else va.loc[va.called]
    x,extra=arrays(subset)
    grid=np.unique(np.r_[np.arange(1,100)/100,cutoff])
    rate=float(va.called.mean())
    candidates=[]
    for name in ('frozen','recalibrated','logistic','replay_mlp'):
        model=Repair(name,gate,cutoff,base,models if name=='replay_mlp' else None,logistic)
        score=model.score(x,extra)
        for cut in ([cutoff] if name=='frozen' else grid):
            selected=score>=cut
            if gate==1: selected |= subset.forced.to_numpy()
            miss,harm=errors(gate,selected,subset.benefit.to_numpy())
            candidates.append(dict(candidate=name,gate=gate,cutoff=cut,rows=len(subset),
                     approval_or_route_rate=selected.mean(),missed_benefit=miss.sum(),
                     harmful_approval=harm.sum(),error_per_review=(miss+harm).mean(),
                     comparable=(gate==2 or abs(selected.mean()-rate)<=CRITERIA['gate1_workload_fraction_tolerance'])))
    scores=pd.DataFrame(candidates)
    scores.to_csv(out/'validation_grid.csv',index=False)
    best=(scores[scores.comparable].sort_values(['error_per_review','candidate','cutoff'])
          .drop_duplicates('candidate'))
    winner=best[best.candidate!='frozen'].iloc[0]
    data=dict(gate=gate,gate1_train_penalty=float(missed1),gate2_train_penalty=float(penalty2),
              train_opportunities=len(tr),validation_relevant_rows=len(subset),finalist=winner.candidate,
              cutoffs=dict(zip(best.candidate,best.cutoff)),validation_scores=dict(zip(best.candidate,best.error_per_review)))
    (out/'selection.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(data,indent=2))

def load_repair(out,base,name=None):
    spec=json.loads((out/'selection.json').read_text())
    name=name or spec['finalist']
    logistic=None
    models=None
    if name=='logistic':
        with np.load(out/'logistic.npz') as d: logistic=[d[k] for k in ('mean','scale','coef','intercept')]
    if name=='replay_mlp':
        models=[]
        for weights in torch.load(out/'replay_mlp.pt',weights_only=True):
            net=DecisionNet()
            net.load_state_dict(weights)
            models.append(net.eval().requires_grad_(False))
    return Repair(name,spec['gate'],spec['cutoffs'][name],base,models,logistic)
