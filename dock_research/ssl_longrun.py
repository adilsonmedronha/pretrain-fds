"""Longer SSL Transformer run: up to 250 epochs with validation-loss patience.

This is a separate, exploratory branch; it preserves the frozen 30-epoch
artifacts and selects training length only on the unlabeled 80/20 split.
"""
from __future__ import annotations
import os, json, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .encoder import Encoder, EncoderConfig, atomic_torch_save
from .operations import atomic_json, now
from .protocol import Protocol, load_development, mature_targets, file_digest, snapshot_keys
from .baselines import nested_entity_subset, metrics
from .experiment import build_probe, C_GRID
from .tabular_features import features, FEATURE_COLS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/experiments/ssl-longrun-v1'
SEEDS=(0,1,2); FRACTIONS=(.1,.5,1.); MAX_EPOCHS=250; PATIENCE=20; MIN_DELTA=1e-5

def fit_early(enc, events, directory, progress, jid):
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'selection-checkpoint.pt'
    optimizer=torch.optim.AdamW(enc.model.parameters(),lr=enc.config.learning_rate,weight_decay=enc.config.weight_decay)
    start=0; best=float('inf'); best_epoch=0; stale=0; history=[]; best_state=copy.deepcopy(enc.model.state_dict())
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=enc.device,weights_only=False)
        if state['seed']!=enc.seed or state['config']!=enc.config.__dict__:
            raise RuntimeError('Checkpoint long-run incompatível; preservado e interrompido.')
        enc.model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        start=state['next_epoch'];best=state['best'];best_epoch=state['best_epoch'];stale=state['stale'];history=state['history'];best_state=state['best_state']
    sequences=enc.sequences(events);val_set=set(map(int,enc.validation_entities))
    train_ids=[int(e) for e,x in sequences.items() if int(e) not in val_set and len(x[0])>1]
    val_ids=[int(e) for e in enc.validation_entities if int(e) in sequences and len(sequences[int(e)][0])>1]
    for epoch in range(start,MAX_EPOCHS):
        torch.manual_seed(enc.seed*10000+epoch)
        if enc.device.startswith('cuda'):torch.cuda.manual_seed_all(enc.seed*10000+epoch)
        tick=time.perf_counter();order=np.random.default_rng(enc.seed*10000+epoch).permutation(train_ids)
        report={};
        for phase,ids in [('train',order),('validation',val_ids)]:
            enc.model.train(phase=='train');total=np.zeros(4);tokens=0
            with torch.set_grad_enabled(phase=='train'):
                for off in range(0,len(ids),enc.config.batch_size):
                    b=enc.batch([sequences[int(e)] for e in ids[off:off+enc.config.batch_size]])
                    loss,parts,count=enc.model.objective(*b)
                    if not torch.isfinite(loss):raise RuntimeError(f'Non-finite loss {jid} epoch {epoch+1}')
                    if phase=='train':
                        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(enc.model.parameters(),1.);optimizer.step()
                    total+=parts.detach().cpu().numpy()*count;tokens+=count
            report[f'{phase}_loss']=float(total.sum()/tokens)
            for name,value in zip(('mcc','channel','value','gap'),total/tokens):report[f'{phase}_{name}']=float(value)
        improved=report['validation_loss'] < best-MIN_DELTA
        if improved:
            best=report['validation_loss'];best_epoch=epoch+1;best_state=copy.deepcopy(enc.model.state_dict());stale=0
        else:stale+=1
        report.update(epoch=epoch+1,epoch_seconds=time.perf_counter()-tick,improved=improved,stale_epochs=stale)
        history.append(report)
        atomic_torch_save({'seed':enc.seed,'config':enc.config.__dict__,'next_epoch':epoch+1,'model':enc.model.state_dict(),
          'optimizer':optimizer.state_dict(),'best':best,'best_epoch':best_epoch,'best_state':best_state,'stale':stale,'history':history,
          'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if enc.device.startswith('cuda') else []},checkpoint)
        progress['jobs'][jid]={'status':'running','stage':'select-epoch','epoch':epoch+1,'max_epochs':MAX_EPOCHS,'best_epoch':best_epoch,
          'best_validation_loss':best,'stale_epochs':stale,'patience':PATIENCE,'latest':report,'elapsed_seconds':sum(x['epoch_seconds'] for x in history)}
        progress['updated_at']=now();atomic_json(OUT/'progress.json',progress)
        if stale>=PATIENCE:break
    enc.model.load_state_dict(best_state);enc.model.eval();enc.history=history
    enc.save(directory/'encoder-validation-best.pt')
    return best_epoch,best,history

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    data=load_development(ROOT,Protocol(decision=180),generator_seed=0)
    progress={'status':'running','started_at':now(),'device':'cuda' if torch.cuda.is_available() else 'cpu',
      'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'min_delta':MIN_DELTA,'jobs':{},'completed':0,'total':3}
    atomic_json(OUT/'progress.json',progress);configs=[]
    for seed in SEEDS:
        jid=f'full-s{seed}';directory=OUT/'encoders'/jid;done=directory/'complete.json'
        if done.exists():
            cfg=json.loads(done.read_text());configs.append(cfg);progress['completed']+=1;continue
        enc=Encoder(seed=seed,variant='full',epochs=MAX_EPOCHS).initialize(data.events,180)
        selected,best_loss,history=fit_early(enc,data.events,directory,progress,jid)
        # Reinitialize tokenizer and Transformer, then use every unlabeled event through c=180.
        final=Encoder(seed=seed,variant='full',epochs=MAX_EPOCHS).initialize_all_unlabeled(data.events,180)
        def cb(row):
            progress['jobs'][jid].update(stage='refit-100%',refit_epoch=row['epoch'],refit_epochs=selected,
              refit_train_loss=row['train_loss'],gradient_entities=row['gradient_entities'])
            progress['updated_at']=now();atomic_json(OUT/'progress.json',progress)
        final.fit_all_unlabeled(data.events,selected,180,directory=directory/'final-refit',callback=cb)
        final.history=history;final.save(directory/'encoder.pt')
        cfg={'seed':seed,'variant':'full','max_epochs':MAX_EPOCHS,'patience':PATIENCE,'min_delta':MIN_DELTA,
          'selected_epoch':selected,'best_validation_loss':best_loss,'stopped_at_epoch':len(history),
          'stopped_by_patience':len(history)<MAX_EPOCHS,'ssl_validation_entities':len(enc.validation_entities),
          'ssl_gradient_entities':int(data.events.entity_id.nunique()),'ssl_gradient_events':len(data.events),
          'label_columns_used':[],'selected_from':'80/20 entity split, unlabeled next-event validation loss',
          'final_refit_epochs':selected,'final_refit_entities':int(data.events.entity_id.nunique()),
          'final_refit_events':len(data.events),'final_refit_validation_entities':0,
          'selection_history':history,'refit_history':final.refit_history,'device':final.device}
        atomic_json(directory/'config.json',cfg);atomic_json(directory/'complete.json',{k:v for k,v in cfg.items() if k not in ('selection_history','refit_history')})
        configs.append(cfg);progress['completed']+=1;progress['jobs'][jid].update(status='completed',selected_epoch=selected,stopped_at_epoch=len(history));progress['updated_at']=now();atomic_json(OUT/'progress.json',progress)
        del enc,final
        if torch.cuda.is_available():torch.cuda.empty_cache()
    # Generate embeddings and probes after all training choices are frozen.
    dev=data.targets.reset_index(drop=True);tab=features(data.events,data.confirmed_history,dev[['entity_id','corte']])[FEATURE_COLS].to_numpy()
    raw_events=pd.read_csv(ROOT/'dados/eventos.csv')
    test_keys=snapshot_keys(raw_events,(180,)).reset_index(drop=True)
    test_tab=features(raw_events,data.confirmed_history,test_keys)[FEATURE_COLS].to_numpy()
    selections=[];groups=[]
    for seed in SEEDS:
        enc=Encoder.load(OUT/'encoders'/f'full-s{seed}'/'encoder.pt')
        z_dev=enc.embed(data.events,dev[['entity_id','corte']]);z_test=enc.embed(raw_events,test_keys)
        x_dev=np.concatenate([tab,z_dev],axis=1);x_test=np.concatenate([test_tab,z_test],axis=1)
        for fraction in FRACTIONS:
            train=dev.loc[dev.corte<120];subset=nested_entity_subset(train,fraction,1000+seed)
            train_ix=subset.index.to_numpy();val_ix=np.flatnonzero(dev.corte.to_numpy()==120)
            if subset.y.nunique()<2 or subset.y.value_counts().min()<5:raise RuntimeError('Combinação inviável sem resampling.')
            candidates=[]
            for c in C_GRID:
                m=build_probe(c,seed).fit(x_dev[train_ix],subset.y.to_numpy())
                ap=metrics(dev.iloc[val_ix].y,m.predict_proba(x_dev[val_ix])[:,1])['average_precision']
                candidates.append({'C':c,'validation_ap':ap})
            chosen=max(candidates,key=lambda r:r['validation_ap']);refit=nested_entity_subset(dev,fraction,1000+seed)
            model=build_probe(chosen['C'],seed).fit(x_dev[refit.index],refit.y.to_numpy())
            pred=model.predict_proba(x_test)[:,1]
            group={'seed':seed,'fraction':fraction,'C':chosen['C'],'selected_validation_ap':chosen['validation_ap'],
              'validation_candidates':candidates,'n_train':len(subset),'n_refit':len(refit),
              'entity_id':test_keys.entity_id.astype(int).tolist(),'corte':test_keys.corte.astype(int).tolist(),'probability':pred.tolist()}
            selections.append(group)
            progress['probe_completed']=len(selections);progress['probe_total']=9;progress['stage']='downstream-probe';progress['updated_at']=now();atomic_json(OUT/'progress.json',progress)
    # Freeze all new choices/artifacts before final targets are recorded in the branch manifest.
    atomic_json(OUT/'freeze.json',{'frozen_at':now(),'selection_cut':120,'test_cut':180,'test_tuning':False,
      'historical_test_access_before_this_branch':True,'selected_epochs':{f'full-s{x["seed"]}':x['selected_epoch'] for x in configs},
      'seeds':list(SEEDS),'fractions':list(FRACTIONS),'max_epochs':MAX_EPOCHS,'patience':PATIENCE})
    # Open c=180 targets only after all epoch, C, and model choices have been frozen.
    labels=pd.read_csv(ROOT/'dados/rotulos_eventos.csv')
    test_targets=mature_targets(raw_events,labels,Protocol(decision=231),cuts=(180,)).reset_index(drop=True)
    test=test_keys.merge(test_targets[['entity_id','corte','y']],on=['entity_id','corte'],how='left',validate='one_to_one')
    if test.y.isna().any():raise AssertionError('Target c180 desalinhado após freeze.')
    for group in selections:group['test']=metrics(test.y,np.asarray(group['probability']))
    for fraction in FRACTIONS:
        vals=[x for x in selections if x['fraction']==fraction];ap=np.array([x['test']['average_precision'] for x in vals])
        groups.append({'model':'SSL250_full_tabular_frozen','fraction':fraction,'split':'test','n_seeds':len(vals),
          'average_precision':{'mean':float(ap.mean()),'sd':float(ap.std(ddof=1)),'seed_values':ap.tolist()},'seeds':vals})
    summary={'ready':True,'updated_at':now(),'status':'completed','max_epochs':MAX_EPOCHS,'patience':PATIENCE,
      'min_delta':MIN_DELTA,'protocol':'same 80/20 SSL split for epoch selection; full-data unlabeled refit; frozen logistic probe; c120 selects C; c180 test; 10/50/100%.',
      'historical_test_access':True,'independent_confirmation':False,'ssl_configs':[{k:v for k,v in x.items() if k not in ('selection_history','refit_history')} for x in configs],
      'groups':groups,'selections':selections}
    atomic_json(OUT/'summary.json',summary);progress.update(status='completed',stage='done',updated_at=now());atomic_json(OUT/'progress.json',progress)
    print(json.dumps({'epochs':[(x['seed'],x['selected_epoch'],x['stopped_at_epoch']) for x in configs],
      'AP':[(g['fraction'],g['average_precision']['mean'],g['average_precision']['sd']) for g in groups]},indent=2))

if __name__=='__main__':main()
