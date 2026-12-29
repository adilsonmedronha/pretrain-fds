"""Exploratory supervised fine-tuning of the existing SSL Transformer.

Core Dock linear-probe results remain untouched. This extension initializes the
same per-seed SSL checkpoint, trains a linear head plus Transformer on labels,
selects LR/epoch at c=120, then evaluates c=180 after recording the freeze.
"""
from __future__ import annotations
import copy, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from .encoder import Encoder, clean_events
from .tabular_features import FEATURE_COLS, features
from .baselines import nested_entity_subset
from .operations import atomic_json, now
from .protocol import Protocol, load_development, mature_targets

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/experiments/transformer-finetune'
SEEDS=(0,1,2); FRACTIONS=(.1,.5,1.0); LR_PAIRS=((1e-4,1e-3),(1e-5,1e-3),(1e-4,3e-4),(1e-5,3e-4))
EPOCHS=12; BATCH=64; DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def prep(encoder, events, keys, tab, y=None):
    e=clean_events(events,float(keys.corte.max()))
    grouped={int(k):g for k,g in e.groupby('entity_id',sort=False)}
    seq=[]
    for row in keys.itertuples(index=False):
        h=grouped[int(row.entity_id)]
        h=h.loc[h.ts<=row.corte]
        n,c=encoder.tokenizer.encode(h)
        seq.append((n[-encoder.config.context:],c[-encoder.config.context:]))
    return seq, np.asarray(tab,dtype=np.float32), (None if y is None else np.asarray(y,dtype=np.float32))

def batch_pool(encoder, seqs, tab, tab_mu, tab_sd, z_mu, z_sd, device):
    n=max(2,max(len(x[0]) for x in seqs)); bn=np.zeros((len(seqs),n,3),np.float32)
    bc=np.zeros((len(seqs),n,3),np.int64); valid=np.zeros((len(seqs),n),bool)
    for i,(num,cat) in enumerate(seqs):
        k=len(num);bn[i,:k]=num;bc[i,:k]=cat;valid[i,:k]=True
    bn=torch.as_tensor(bn,device=device);bc=torch.as_tensor(bc,device=device);valid=torch.as_tensor(valid,device=device)
    z=encoder.model.pool(bn,bc,valid)
    t=(torch.as_tensor(tab,device=device)-tab_mu)/tab_sd
    z=(z-z_mu)/z_sd
    return torch.cat([t,z],dim=1)

def infer(encoder, head, seqs, tab, normalizers):
    tab_mu,tab_sd,z_mu,z_sd=normalizers;encoder.model.eval();head.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(seqs),BATCH):
            x=batch_pool(encoder,seqs[start:start+BATCH],tab[start:start+BATCH],tab_mu,tab_sd,z_mu,z_sd,encoder.device)
            out.extend(torch.sigmoid(head(x).flatten()).cpu().numpy())
    return np.asarray(out)

def fit_epochs(encoder, head, seqs, tab, y, normalizers, *, lr_enc,lr_head,epochs,seed,validation=None):
    torch.manual_seed(seed);np.random.seed(seed)
    optimizer=torch.optim.AdamW([{'params':encoder.model.parameters(),'lr':lr_enc},
                                 {'params':head.parameters(),'lr':lr_head}],weight_decay=.01)
    best={'ap':-1.,'epoch':0,'encoder':None,'head':None}
    history=[];order_rng=np.random.default_rng(seed)
    for epoch in range(1,epochs+1):
        encoder.model.train();head.train();order=order_rng.permutation(len(y));losses=[]
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH]
            x=batch_pool(encoder,[seqs[i] for i in ix],tab[ix],*normalizers,encoder.device)
            target=torch.as_tensor(y[ix],device=encoder.device)
            loss=F.binary_cross_entropy_with_logits(head(x).flatten(),target)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(encoder.model.parameters(),1.0);optimizer.step();losses.append(float(loss.detach()))
        row={'epoch':epoch,'train_loss':float(np.mean(losses))}
        if validation:
            ap=average_precision_score(validation['y'],infer(encoder,head,validation['seqs'],validation['tab'],normalizers))
            row['validation_ap']=float(ap)
            if ap>best['ap']:
                best={'ap':float(ap),'epoch':epoch,'encoder':copy.deepcopy(encoder.model.state_dict()),'head':copy.deepcopy(head.state_dict())}
        history.append(row)
    return best,history

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    data=load_development(ROOT,Protocol(decision=180),generator_seed=0)
    dev=data.targets.reset_index(drop=True);train=dev.loc[dev.corte<120].reset_index(drop=True);val=dev.loc[dev.corte==120].reset_index(drop=True)
    tab_frame=features(data.events,data.confirmed_history,dev[['entity_id','corte']])
    tab=tab_frame[FEATURE_COLS].to_numpy(np.float32)
    # Keep key alignment explicit: tab_frame preserves dev key order.
    val_ix=np.flatnonzero(dev.corte.to_numpy()==120);train_ix=np.flatnonzero(dev.corte.to_numpy()<120)
    progress={'status':'running','started_at':now(),'device':DEVICE,'completed':0,'total':9,'stage':'prepare','jobs':[]}
    atomic_json(OUT/'progress.json',progress)
    all_seed=[]
    for seed in SEEDS:
        base=Encoder.load(ROOT/'artifacts/experiments/encoders'/f'full-s{seed}'/'encoder.pt',device=DEVICE)
        seq_all,tab_all,y_all=prep(base,data.events,dev[['entity_id','corte']],tab,dev.y.to_numpy())
        # c=120 remains the only selection set; all tuning alternatives see identical rows.
        val_data={'seqs':[seq_all[i] for i in val_ix],'tab':tab_all[val_ix],'y':y_all[val_ix]}
        for fraction in FRACTIONS:
            job=f'ssl-transformer-tabular-finetune-s{seed}-f{fraction:g}';t0=time.perf_counter()
            subset=nested_entity_subset(train,fraction,1000+seed)
            tr_ix=subset.index.to_numpy()
            if subset.y.nunique()<2 or subset.y.value_counts().min()<5:
                raise RuntimeError(f'Inviável sem resampling: {job}')
            frozen_z=base.embed(data.events,dev.loc[train_ix,['entity_id','corte']])
            train_rows=dev.loc[train_ix].reset_index(drop=True)
            selected_local=np.flatnonzero(train_rows.entity_id.isin(subset.entity_id.unique()))
            z_train=frozen_z[selected_local];tab_train=tab_all[train_ix][selected_local]
            tab_mu=tab_train.mean(0);tab_sd=np.maximum(tab_train.std(0),1e-6)
            z_mu=z_train.mean(0);z_sd=np.maximum(z_train.std(0),1e-6)
            norm=(torch.tensor(tab_mu,device=DEVICE),torch.tensor(tab_sd,device=DEVICE),torch.tensor(z_mu,device=DEVICE),torch.tensor(z_sd,device=DEVICE))
            tr_seqs=[seq_all[train_ix[i]] for i in selected_local];tr_tab=tab_all[train_ix][selected_local];tr_y=train_rows.iloc[selected_local].y.to_numpy(np.float32)
            candidates=[]
            for candidate,(lr_enc,lr_head) in enumerate(LR_PAIRS):
                model=copy.deepcopy(base);head=nn.Linear(len(FEATURE_COLS)+128,1).to(DEVICE)
                result,hist=fit_epochs(model,head,tr_seqs,tr_tab,tr_y,norm,lr_enc=lr_enc,lr_head=lr_head,
                    epochs=EPOCHS,seed=seed*100+candidate,validation=val_data)
                candidates.append({'lr_encoder':lr_enc,'lr_head':lr_head,'best_epoch':result['epoch'],'validation_ap':result['ap'],'encoder_state':result['encoder'],'head_state':result['head'],'history':hist})
                del model,head
            best=max(candidates,key=lambda x:x['validation_ap']);
            # Refit from the same all-unlabeled SSL checkpoint using all mature cuts.
            refit=nested_entity_subset(dev,fraction,1000+seed);refit_mask=dev.entity_id.isin(refit.entity_id.unique()).to_numpy();refit_ix=np.flatnonzero(refit_mask)
            refit_z=base.embed(data.events,dev.loc[refit_ix,['entity_id','corte']]);refit_tab=tab_all[refit_ix]
            mu_t=refit_tab.mean(0);sd_t=np.maximum(refit_tab.std(0),1e-6);mu_z=refit_z.mean(0);sd_z=np.maximum(refit_z.std(0),1e-6)
            normal=(torch.tensor(mu_t,device=DEVICE),torch.tensor(sd_t,device=DEVICE),torch.tensor(mu_z,device=DEVICE),torch.tensor(sd_z,device=DEVICE))
            final=copy.deepcopy(base);head=nn.Linear(len(FEATURE_COLS)+128,1).to(DEVICE)
            refit_seqs=[seq_all[i] for i in refit_ix];refit_tab=tab_all[refit_ix];refit_y=dev.iloc[refit_ix].y.to_numpy(np.float32)
            before={k:v.detach().clone() for k,v in final.model.state_dict().items()}
            fit_epochs(final,head,refit_seqs,refit_tab,refit_y,normal,lr_enc=best['lr_encoder'],lr_head=best['lr_head'],epochs=best['best_epoch'],seed=seed+505)
            changed=any(not torch.equal(before[k],v) for k,v in final.model.state_dict().items())
            if not changed:raise AssertionError('Fine-tuning não atualizou encoder.')
            all_seed.append({'seed':seed,'fraction':fraction,'model':'transformer_ssl_finetune_tabular','validation_ap':best['validation_ap'],'selected_epoch':best['best_epoch'],'lr_encoder':best['lr_encoder'],'lr_head':best['lr_head'],'n_train':len(subset),'n_refit':len(refit),'encoder_updated':changed,'seconds':time.perf_counter()-t0,'history':best['history'],'refit_train_loss':None})
            all_seed[-1]['state']=None
            progress['completed']+=1;progress['jobs'].append({k:v for k,v in all_seed[-1].items() if k not in ('history','state')});progress['updated_at']=now();atomic_json(OUT/'progress.json',progress)
            atomic_json(OUT/f'predictions-s{seed}-f{fraction:g}.json',{'validation_key_hash':None})
            del final,head
            if torch.cuda.is_available():torch.cuda.empty_cache()
        # hold the final test pass until the full selection grid for this seed is frozen
    # Save tuning metadata first. Test predictions are evaluated only after all selections are locked.
    selections=[{k:v for k,v in x.items() if k not in ('history','state')} for x in all_seed]
    atomic_json(OUT/'selections.json',{'protocol':'c60/90 train, c120 selection, c60/90/120 refit; pretrained full SSL Transformer; tabular+128D; fine-tune encoder and linear head','test_tuning':False,'historical_test_access':True,'selections':selections})
    # New frozen final test evaluation: historical test was already viewed in the prior study.
    labels=pd.read_csv(ROOT/'dados/rotulos_eventos.csv')
    raw_events=pd.read_csv(ROOT/'dados/eventos.csv')
    targets=mature_targets(raw_events,labels,Protocol(decision=231),cuts=(180,)).reset_index(drop=True)
    keys=targets[['entity_id','corte']]
    tab_test=features(raw_events,data.confirmed_history,keys)[FEATURE_COLS].to_numpy(np.float32)
    test_preds=[]
    for seed in SEEDS:
        base=Encoder.load(ROOT/'artifacts/experiments/encoders'/f'full-s{seed}'/'encoder.pt',device=DEVICE)
        seq_all,_,_=prep(base,raw_events,keys,tab_test,None)
        for fraction in FRACTIONS:
            job=next(x for x in all_seed if x['seed']==seed and x['fraction']==fraction)
            # Reconstruct the selected head/encoder by refitting with frozen choices.
            dev= data.targets.reset_index(drop=True);refit=nested_entity_subset(dev,fraction,1000+seed);ix=np.flatnonzero(dev.entity_id.isin(refit.entity_id.unique()).to_numpy())
            tab_dev=features(data.events,data.confirmed_history,dev[['entity_id','corte']])[FEATURE_COLS].to_numpy(np.float32)
            z=base.embed(data.events,dev.loc[ix,['entity_id','corte']]);t=tab_dev[ix]
            mu_t=t.mean(0);sd_t=np.maximum(t.std(0),1e-6);mu_z=z.mean(0);sd_z=np.maximum(z.std(0),1e-6)
            normal=(torch.tensor(mu_t,device=DEVICE),torch.tensor(sd_t,device=DEVICE),torch.tensor(mu_z,device=DEVICE),torch.tensor(sd_z,device=DEVICE))
            final=copy.deepcopy(base);head=nn.Linear(len(FEATURE_COLS)+128,1).to(DEVICE)
            seq_dev,_,_=prep(base,data.events,dev.loc[ix,['entity_id','corte']],tab_dev[ix],dev.iloc[ix].y.to_numpy())
            fit_epochs(final,head,seq_dev,tab_dev[ix],dev.iloc[ix].y.to_numpy(np.float32),normal,lr_enc=job['lr_encoder'],lr_head=job['lr_head'],epochs=job['selected_epoch'],seed=seed+505)
            probs=infer(final,head,seq_all,tab_test,normal)
            test_preds.append({'seed':seed,'fraction':fraction,'ap':float(average_precision_score(targets.y,probs)),'probability':probs.tolist(),'entity_id':targets.entity_id.astype(int).tolist(),'y':targets.y.astype(int).tolist()})
    results=[]
    for fraction in FRACTIONS:
        rows=[r for r in test_preds if r['fraction']==fraction]
        vals=np.array([r['ap'] for r in rows]);results.append({'model':'transformer_ssl_finetune_tabular','fraction':fraction,'split':'test','n_seeds':len(rows),'n_test':len(targets),'average_precision':{'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'seed_values':vals.tolist()},'seeds':rows})
    atomic_json(OUT/'summary.json',{'ready':True,'updated_at':now(),'status':'completed','device':DEVICE,'protocol':'c60/90 downstream train; c120 LR/epoch selection; c60/90/120 refit; c180 evaluation. Transformer SSL checkpoint per seed; tabular+embedding; encoder fine-tuned with y.','historical_test_access':True,'comparison_not_independent_confirmation':True,'groups':results,'selections':selections})
    progress.update(status='completed',stage='done',updated_at=now());atomic_json(OUT/'progress.json',progress)
    print(json.dumps({'ready':True,'results':[{k:v for k,v in r.items() if k!='seeds'} for r in results]},indent=2))

if __name__=='__main__': main()
