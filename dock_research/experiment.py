"""Experimento pré-especificado; desenvolvimento, freeze e avaliação final separados."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import traceback
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from .encoder import Encoder, EncoderConfig
from .tabular_features import features, FEATURE_COLS
from .protocol import Protocol, load_development, snapshot_keys, file_digest, mature_targets
from .baselines import metrics, nested_entity_subset
from .tracking import TrackedRun
from .operations import Progress, atomic_json, exclusive_lock, now

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/experiments'
SEEDS = (0, 1, 2)
FRACTIONS = (.01, .05, .1, .25, .5, 1.)
C_GRID = (.01, .1, 1., 10.)
VARIANTS = {'A_tabular': ('official', None), 'B_random': (None, 'random'),
            'C_ssl': (None, 'full'), 'D_tabular_random': ('official', 'random'),
            'E_tabular_ssl': ('official', 'full'), 'F_no_history': ('without_history', None),
            'G_no_history_ssl': ('without_history', 'full'),
            'H_no_time': (None, 'no_time'), 'I_no_merchant': (None, 'no_merchant')}

def identity():
    names = ['dock_research/encoder.py', 'dock_research/experiment.py', 'dock_research/protocol.py',
             'dock_research/baselines.py', 'dock_research/tabular_features.py', 'dock_research/common.py']
    return {name: file_digest(ROOT / name) for name in names}

def config():
    return {'schema': 1, 'encoder': asdict(EncoderConfig()), 'seeds': SEEDS,
            'fractions': FRACTIONS, 'C_grid': C_GRID, 'variants': VARIANTS,
            'decision_day': 180, 'evaluation_day': 231, 'train_cuts': [60, 90],
            'validation_cut': 120, 'excluded_cut': 150, 'test_cut': 180,
            'refit_cuts': [60, 90, 120], 'min_class_count': 5,
            'primary_metric': 'average_precision', 'primary_fraction': 1.,
            'selection': 'max validation AP; ties prefer smaller C; no test tuning',
            'sampling': 'nested entity subsets; seed=1000+model_seed; all cuts per selected entity',
            'ssl_validation': '20% entity holdout, split_seed=2026, no fraud labels; selects epoch only',
            'ssl_final_refit': 'reinitialize and train fixed selected epoch count with gradients on all entities/events through day 180; no fraud labels',
            'uncertainty': 'paired entity bootstrap conditional on fitted models; 500 replicates',
            'data_files': {name: file_digest(ROOT/'dados'/name) for name in ['eventos.csv','rotulos_eventos.csv']},
            'source_hashes': identity(), 'created_at': now()}

def probe_id(model, seed, fraction):
    return f'probe-{model}-s{seed}-f{fraction:g}'

def embedding_path(kind, seed, split='development'):
    return OUT/'embeddings'/f'{kind}-s{seed}-{split}.npz'

def save_embedding(enc, events, keys, kind, seed, split='development'):
    path = embedding_path(kind, seed, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        cached = np.load(path)
        if not (np.array_equal(cached['entity_id'], keys.entity_id) and np.array_equal(cached['corte'], keys.corte)):
            raise ValueError('Cache desalinhado')
        return cached['Z']
    tick = time.perf_counter()
    z = enc.embed(events, keys)
    seconds = time.perf_counter() - tick
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, Z=z, entity_id=keys.entity_id.to_numpy(), corte=keys.corte.to_numpy())
    os.replace(tmp, path)
    atomic_json(path.with_suffix('.json'), {'seconds': seconds, 'rows':len(z), 'dimension':z.shape[1],
                                           'encoder_sha256':file_digest(OUT/'encoders'/f'{kind}-s{seed}'/'encoder.pt'),
                                           'keys_sha256':hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest()})
    return z

def pretrain(data, progress):
    for kind in ['full', 'no_time', 'no_merchant']:
        for seed in SEEDS:
            jid = f'ssl-{kind}-s{seed}'
            directory = OUT/'encoders'/f'{kind}-s{seed}'
            done = directory/'complete.json'
            if done.exists():
                progress.update(jid, status='completed', **json.loads(done.read_text()))
                continue
            progress.update(jid, status='running', epoch=0, epochs=EncoderConfig().epochs)
            start = time.perf_counter()
            enc = Encoder(seed=seed, variant=kind).initialize(data.events, 180)
            parameters = {name: sum(p.numel() for p in module.parameters())
                          for name, module in enc.model.named_children()}
            configuration = {'seed':seed, **asdict(enc.config), 'source_hashes':identity(),
                             'observed_events':len(data.events), 'device':enc.device,
                             'ssl_train_events':int((~data.events.entity_id.isin(enc.validation_entities)).sum()),
                             'ssl_validation_events':int(data.events.entity_id.isin(enc.validation_entities).sum()),
                             'parameters':parameters, 'total_parameters':sum(p.numel() for p in enc.model.parameters()),
                             'label_columns_used':[], 'torch_version':torch.__version__,
                             'vocabulary_sizes':{k:len(v)+2 for k,v in enc.tokenizer.maps.items()}}
            atomic_json(directory/'config.json', configuration)
            with TrackedRun(ROOT, name=jid, group='dock-confirmatory-v1', job_type='self-supervised', config=configuration) as run:
                def callback(row):
                    elapsed = sum(x['epoch_seconds'] for x in enc.history)
                    eta = np.mean([x['epoch_seconds'] for x in enc.history[-5:]])*(enc.config.epochs-row['epoch'])
                    atomic_json(directory/'history.json', enc.history)
                    progress.update(jid, status='running', **row, epochs=enc.config.epochs,
                                    elapsed_seconds=elapsed, eta_seconds=float(eta), history=enc.history,
                                    gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
                    run.log({'optimization/iteration':row['epoch'], **{f'optimization/{k}':v for k,v in row.items()}})
                    print(jid, row, flush=True)
                enc.fit(data.events, 180, directory=directory, callback=callback)
                validation_history = list(enc.history)
                selected_epoch = min(validation_history, key=lambda row: row['validation_loss'])['epoch']
                selected_loss = min(row['validation_loss'] for row in validation_history)
                enc.save(directory/'encoder-validation-best.pt')

                final_encoder = Encoder(seed=seed, variant=kind).initialize_all_unlabeled(data.events, 180)
                if kind == 'full':
                    random_dir = OUT/'encoders'/f'random-s{seed}'
                    random_dir.mkdir(parents=True, exist_ok=True)
                    random_encoder = Encoder(seed=seed, variant='full').initialize_all_unlabeled(data.events, 180)
                    random_encoder.save(random_dir/'encoder.pt')
                    atomic_json(random_dir/'config.json', {
                        'seed': seed, **asdict(random_encoder.config), 'observed_events': len(data.events),
                        'final_gradient_entities': int(data.events.entity_id.nunique()),
                        'final_gradient_events': len(data.events), 'label_columns_used': [],
                        'initialization': 'random; no SSL optimization',
                        'tokenizer_fit_entities': int(data.events.entity_id.nunique()),
                        'tokenizer_fit_events': len(data.events),
                    })
                    save_embedding(random_encoder, data.events,
                                   data.targets[['entity_id','corte']], 'random', seed)
                def refit_callback(row):
                    run.log({'final_refit/iteration': row['epoch'],
                             **{f'final_refit/{key}': value for key, value in row.items()
                                if isinstance(value, (int, float))}})
                    progress.update(jid, status='running', stage='final all-entity SSL refit',
                                    refit_epoch=row['epoch'], refit_epochs=selected_epoch,
                                    refit_train_loss=row['train_loss'],
                                    gradient_entities=row['gradient_entities'])
                final_encoder.fit_all_unlabeled(data.events, selected_epoch, 180,
                                                directory=directory/'final-refit',
                                                callback=refit_callback)
                final_encoder.history = validation_history
                final_encoder.save(directory/'encoder.pt')
                atomic_json(directory/'history.json', validation_history)
                atomic_json(directory/'refit-history.json', final_encoder.refit_history)
                eligible_entities = [entity for entity, seq in final_encoder.sequences(data.events).items()
                                     if len(seq[0]) > 1]
                eligible_events = int(data.events.entity_id.isin(eligible_entities).sum())
                final_parameters = {name: sum(parameter.numel() for parameter in module.parameters())
                                    for name, module in final_encoder.model.named_children()}
                configuration.update({
                    'final_refit': 'fixed selected epoch count; reinitialized tokenizer and encoder; all unlabeled data through day 180',
                    'selected_epoch_from_validation_loss': int(selected_epoch),
                    'selected_validation_loss': float(selected_loss),
                    'final_gradient_entities': len(eligible_entities),
                    'final_gradient_events': eligible_events,
                    'final_unlabeled_entities_available': int(data.events.entity_id.nunique()),
                    'final_unlabeled_events_available': int(len(data.events)),
                    'final_validation_entities': 0, 'label_columns_used': [],
                    'tokenizer_fit_entities': int(data.events.entity_id.nunique()),
                    'tokenizer_fit_events': int(len(data.events)),
                    'parameters': final_parameters,
                    'total_parameters': sum(final_parameters.values()),
                    'vocabulary_sizes': {k: len(v) + 2 for k, v in final_encoder.tokenizer.maps.items()},
                })
                atomic_json(directory/'config.json', configuration)
                enc = final_encoder
                z = save_embedding(enc, data.events, data.targets[['entity_id','corte']], kind, seed)
                train = data.targets.corte.to_numpy() < 120
                projector = PCA(2, random_state=seed).fit(z[train])
                run.representation(z, data.targets[['entity_id','corte']], projector.transform(z),
                                   name=jid, kind='pretrained_causal_transformer',
                                   projection_protocol={'fit_cuts':[60,90], 'transform_cut':120, 'method':'PCA unscaled embeddings'})
                summary = {'fit_and_export_seconds':time.perf_counter()-start,
                           'best_epoch': int(selected_epoch),
                           'best_validation_loss': float(selected_loss),
                           'final_refit_epochs': int(selected_epoch),
                           'final_gradient_entities': len(eligible_entities),
                           'final_gradient_events': eligible_events,
                           'final_unlabeled_entities_available': int(data.events.entity_id.nunique()),
                           'final_unlabeled_events_available': int(len(data.events)),
                           'final_validation_entities': 0,
                           'n_parameters':configuration['total_parameters'], 'wandb_run_id':run.run_id}
                run.summary(summary)
                run.artifact(jid, [directory/'encoder.pt', directory/'encoder-validation-best.pt',
                                   directory/'history.json', directory/'refit-history.json'], kind='model')
            atomic_json(done, summary)
            progress.update(jid, status='completed', **summary)
            del enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

def feature_matrices(data, keys, split):
    # Only the historical confirmed labels available at each own cutoff are used by the official baseline.
    frame = features(data.events, data.confirmed_history, keys)
    base = {'official':frame[FEATURE_COLS].to_numpy(),
            'without_history':frame[[x for x in FEATURE_COLS if x!='fraudes_confirmadas']].to_numpy()}
    matrices = {}
    for seed in SEEDS:
        z = {kind:np.load(embedding_path(kind,seed,split))['Z'] for kind in ['full','random','no_time','no_merchant']}
        for model, (tab, rep) in VARIANTS.items():
            parts = ([base[tab]] if tab else []) + ([z[rep]] if rep else [])
            matrices[model, seed] = np.concatenate(parts,axis=1)
    return matrices

def build_probe(c, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, random_state=seed, solver='lbfgs'))

def development(data, progress):
    frame = data.targets.reset_index(drop=True)
    matrices = feature_matrices(data, frame[['entity_id','corte']], 'development')
    validation = frame.corte.to_numpy()==120
    for seed in SEEDS:
        for fraction in FRACTIONS:
            subset = nested_entity_subset(frame.loc[frame.corte<120],fraction,1000+seed)
            for model in VARIANTS:
                jid = probe_id(model,seed,fraction)
                directory = OUT/'probes'/jid
                done = directory/'complete.json'
                if done.exists():
                    row = json.loads(done.read_text())
                    progress.update(jid, **row)
                    continue
                directory.mkdir(parents=True,exist_ok=True)
                common = {'model':model,'seed':seed,'label_fraction':fraction,'split':'validation',
                          'cut':120,'n_train':len(subset),'train_positive':int(subset.y.sum()),
                          'n_validation':int(validation.sum()),'n_total_labels_used':len(subset)+int(validation.sum()),
                          'dimension':matrices[model,seed].shape[1]}
                if subset.y.nunique()<2 or subset.y.value_counts().min()<5:
                    row = {**common,'status':'skipped','reason':'fewer than 5 examples of a class; no resampling'}
                    atomic_json(done,row)
                    progress.update(jid,**row)
                    continue
                progress.update(jid,status='running',**common)
                x = matrices[model,seed]
                with TrackedRun(ROOT,name=jid,group='dock-confirmatory-v1',job_type='linear-probe',
                                config={**common,'C_grid':C_GRID,'selection_seed':1000+seed,'train_cuts':[60,90],
                                        'validation_cut':120,'encoder_frozen':True,'source_hashes':identity()}) as run:
                    candidates=[]
                    start=time.perf_counter()
                    for c in C_GRID:
                        fitted=build_probe(c,seed).fit(x[subset.index],subset.y)
                        p=fitted.predict_proba(x[validation])[:,1]
                        score=metrics(frame.loc[validation,'y'],p)
                        candidates.append({'C':c,**score})
                        run.log({'tuning/C':c,**{f'validation/{k}':v for k,v in score.items()}})
                    chosen=max(candidates,key=lambda row:row['average_precision'])
                    fitted=build_probe(chosen['C'],seed).fit(x[subset.index],subset.y)
                    p=fitted.predict_proba(x[validation])[:,1]
                    joblib.dump(fitted,directory/'validation_model.joblib')
                    pred=frame.loc[validation,['entity_id','corte','y']].copy()
                    pred['probability']=p
                    pred.to_parquet(directory/'validation_predictions.parquet',index=False)
                    # Refit only on mature cuts, with the same nested entities at each fraction.
                    refit=nested_entity_subset(frame,fraction,1000+seed)
                    final_model=build_probe(chosen['C'],seed).fit(x[refit.index],refit.y)
                    joblib.dump(final_model,directory/'refit_model.joblib')
                    row={**common,**chosen,'status':'completed','fit_tune_refit_seconds':time.perf_counter()-start,
                         'n_refit':len(refit),'refit_positive':int(refit.y.sum()),'wandb_run_id':run.run_id}
                    atomic_json(directory/'tuning.json',candidates)
                    subset[['entity_id','corte']].to_csv(directory/'training_keys.csv',index=False)
                    run.summary(row)
                    run.artifact(jid,[directory/'validation_predictions.parquet',directory/'refit_model.joblib',directory/'tuning.json'],kind='probe')
                atomic_json(done,row)
                progress.update(jid,**row)
                export_results()

def export_results():
    rows=[json.loads(p.read_text()) for p in sorted((OUT/'probes').glob('*/complete.json'))]
    if (OUT/'test_results.json').exists():
        rows+=json.loads((OUT/'test_results.json').read_text())
    if rows:
        path=ROOT/'resultados.csv'
        pd.DataFrame(rows).to_csv(path.with_suffix('.tmp.csv'),index=False)
        os.replace(path.with_suffix('.tmp.csv'),path)

def freeze(progress):
    jid='freeze-protocol'
    progress.update(jid,status='running')
    file=OUT/'frozen_protocol.json'
    artifacts={str(p.relative_to(ROOT)):file_digest(p) for p in sorted((OUT/'probes').glob('*/refit_model.joblib'))}
    artifacts.update({str(p.relative_to(ROOT)):file_digest(p) for p in sorted((OUT/'encoders').glob('*/encoder.pt'))})
    planned=json.loads((OUT/'preregistered.json').read_text())
    frozen={'frozen_at':now(),'pre_registered':planned,'source_hashes':identity(),'artifact_hashes':artifacts,
            'test_targets_accessed_before_freeze':False,'primary_comparisons':['C_ssl-B_random','E_tabular_ssl-D_tabular_random',
                'E_tabular_ssl-A_tabular','G_no_history_ssl-F_no_history','A_tabular-F_no_history'],
            'refit_complete':True,'test_day':231,'no_post_test_tuning':True}
    if file.exists():
        prior=json.loads(file.read_text())
        if prior['source_hashes']!=identity() or prior['artifact_hashes']!=artifacts:
            configs=[json.loads((OUT/'encoders'/f'{kind}-s{seed}'/'config.json').read_text())
                     for kind in ('full','no_time','no_merchant') for seed in SEEDS]
            final_refit=all(c.get('final_refit') for c in configs)
            if not final_refit:
                raise RuntimeError('Protocolo congelado mudou sem refit SSL integral; teste bloqueado')
            archive=file.with_name('frozen_protocol_before_all_data_refit.json')
            if not archive.exists():
                atomic_json(archive,prior)
            frozen['test_targets_accessed_before_freeze']=True
            frozen['test_history_note']='O c=180 já havia sido avaliado na rodada anterior. Esta repetição foi pré-congelada para não retunar no teste, mas não é confirmação independente.'
        atomic_json(file,frozen)
    else:
        atomic_json(file,frozen)
    progress.update(jid,status='completed',protocol_sha256=file_digest(file))

def final_test(data,progress):
    jid='final-test-day231'
    done=OUT/'final_complete.json'
    if done.exists():
        progress.update(jid,status='completed',**json.loads(done.read_text()))
        return
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    if frozen['source_hashes']!=identity():
        raise RuntimeError('Fonte difere do freeze')
    for name,digest in frozen['artifact_hashes'].items():
        if file_digest(ROOT/name)!=digest:
            raise RuntimeError('Artefato difere do freeze')
    progress.update(jid,status='running',phase='embedding frozen models; labels still unopened')
    keys=snapshot_keys(data.events,(180,))
    for seed in SEEDS:
        for kind in ['full','random','no_time','no_merchant']:
            enc=Encoder.load(OUT/'encoders'/f'{kind}-s{seed}'/'encoder.pt')
            save_embedding(enc,data.events,keys,kind,seed,'test')
            del enc
    # Temporal historical feature at c=180: not the future target, and already fixed by specification.
    raw_labels=pd.read_csv(ROOT/'dados/rotulos_eventos.csv')
    data.confirmed_history=raw_labels.loc[(raw_labels.is_fraud==1)&(raw_labels.ts_confirmacao<=180)].copy()
    matrices=feature_matrices(data,keys,'test')
    prior_access=OUT/'test_access.json'
    atomic_json(OUT/'test_access.json',{'first_access_at':now(),'freeze_sha256':file_digest(OUT/'frozen_protocol.json'),
                                     'simulation_evaluation_day':231,'cut':180,
                                     'previous_test_access_recorded': prior_access.exists(),
                                     'evaluation_note':'Rerun with all-entity SSL refit; historical c=180 labels had been inspected before this refit.'})
    raw_events=pd.read_csv(ROOT/'dados/eventos.csv')
    targets=mature_targets(raw_events,raw_labels,Protocol(decision=231),cuts=(180,))
    aligned=keys.merge(targets,on=['entity_id','corte'],validate='one_to_one')
    results=[]
    candidates=list(sorted((OUT/'probes').glob('*/complete.json')))
    with TrackedRun(ROOT,name='locked-final-test',group='dock-confirmatory-v1',job_type='final-test',
                    config={'freeze_sha256':file_digest(OUT/'frozen_protocol.json'),'evaluation_day':231,'cut':180}) as run:
        for index,path in enumerate(candidates):
            previous=json.loads(path.read_text())
            if previous['status']!='completed':
                continue
            model,seed=previous['model'],previous['seed']
            fitted=joblib.load(path.parent/'refit_model.joblib')
            tick=time.perf_counter()
            probability=fitted.predict_proba(matrices[model,seed])[:,1]
            row={**previous,**metrics(aligned.y,probability),'split':'test','cut':180,
                 'n_train':previous['n_refit'],'n_test':len(aligned),'prevalence':float(aligned.y.mean()),
                 'predict_seconds':time.perf_counter()-tick,'test_wandb_run_id':run.run_id}
            pred=aligned[['entity_id','corte','y']].copy()
            pred['probability']=probability
            pred.to_parquet(path.parent/'test_predictions.parquet',index=False)
            results.append(row)
            run.log({'test/completed':len(results),f'test/{model}/AP':row['average_precision'],
                     'test/seed':seed,'test/label_fraction':previous['label_fraction']})
            progress.update(jid,status='running',evaluated=len(results),total_candidates=len(candidates))
        run.table('test/results',pd.DataFrame(results))
        run.summary({'evaluated_models':len(results),'prevalence':float(aligned.y.mean()),'no_post_test_tuning':True})
    atomic_json(OUT/'test_results.json',results)
    atomic_json(done,{'evaluated_models':len(results),'finished_at':now(),'prevalence':float(aligned.y.mean())})
    # Official deliverable: seed 0 full SSL, all development + final keys; excluded c=150 is not scored.
    dev=np.load(embedding_path('full',0))
    test=np.load(embedding_path('full',0,'test'))
    np.savez_compressed(ROOT/'embeddings.npz',**{k:np.concatenate([dev[k],test[k]]) for k in ['Z','entity_id','corte']})
    export_results()
    progress.update(jid,status='completed',evaluated_models=len(results))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(OUT/'pipeline.lock'):
        data=load_development(ROOT,Protocol())
        planned=config()
        existing=OUT/'preregistered.json'
        if existing.exists():
            old=json.loads(existing.read_text())
            if old['source_hashes']!=planned['source_hashes'] or old['data_files']!=planned['data_files']:
                raise RuntimeError('Fonte/dados alterados desde o registro; não reutilizar cache silenciosamente')
        else:
            atomic_json(existing,planned)
        jobs=[f'ssl-{kind}-s{seed}' for kind in ['full','no_time','no_merchant'] for seed in SEEDS]
        jobs += [probe_id(model,seed,fraction) for seed in SEEDS for fraction in FRACTIONS for model in VARIANTS]
        jobs += ['freeze-protocol','final-test-day231']
        progress=Progress(ROOT,jobs)
        try:
            pretrain(data,progress)
            development(data,progress)
            freeze(progress)
            final_test(data,progress)
        except BaseException as exc:
            progress.close(exc)
            traceback.print_exc()
            raise
        else:
            progress.close()

if __name__=='__main__':
    main()
