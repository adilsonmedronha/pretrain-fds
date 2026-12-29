"""Exporta evidência medida para o relatório. Não treina nem seleciona modelos."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.calibration import calibration_curve
from .operations import atomic_json, now

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/experiments'
LABELS={'A_tabular':'Tabular completo','B_random':'Random encoder','C_ssl':'SSL encoder',
        'D_tabular_random':'Tabular + Random','E_tabular_ssl':'Tabular + SSL',
        'F_no_history':'Tabular sem fraude','G_no_history_ssl':'Sem fraude + SSL',
        'H_no_time':'SSL sem tempo','I_no_merchant':'SSL sem merchant'}

def histogram(values,bins=35,transform=None):
    values=np.asarray(values)
    if transform=='log1p':values=np.log1p(values)
    counts,edges=np.histogram(values,bins=bins)
    return [{'x0':float(a),'x1':float(b),'n':int(c)} for a,b,c in zip(edges[:-1],edges[1:],counts)]

def data_summary():
    e=pd.read_csv(ROOT/'dados/eventos.csv')
    total=len(e)
    e=e.loc[e.ts<=180].sort_values(['entity_id','ts','event_id'])
    merchants=e.merchant.value_counts()
    counts=e.groupby('entity_id').size()
    gaps=e.groupby('entity_id').ts.diff().dropna()
    return {'synthetic':True,'total_events_240':total,'observed_events':len(e),'entities':int(e.entity_id.nunique()),
            'entity_ids':sorted(e.entity_id.unique().tolist()),'mean_value':float(e.valor.mean()),
            'median_value':float(e.valor.median()),'mean_sequence':float(counts.mean()),'max_sequence':int(counts.max()),
            'cardinalities':{'mcc':int(e.mcc.nunique()),'merchant':int(e.merchant.nunique()),'canal':int(e.canal.nunique())},
            'cut_counts':{str(c):int((e.ts<=c).sum()) for c in [60,90,120,150,180]},
            'histograms':{'length':histogram(counts),'value':histogram(e.valor,transform='log1p'),
                          'gap':histogram(gaps,transform='log1p')},
            'channels':[{'channel':int(k),'n':int(v)} for k,v in e.canal.value_counts().sort_index().items()],
            'merchants':[{'rank':i+1,'count':int(v)} for i,v in enumerate(merchants)],
            'merchant_rare_fraction':float((merchants<=5).mean()),'merchant_rare_event_fraction':float(merchants[merchants<=5].sum()/len(e)),
            'mcc_frequency':[{'mcc':int(k),'n':int(v)} for k,v in e.mcc.value_counts().sort_index().items()]}

def projector_exports():
    events=pd.read_csv(ROOT/'dados/eventos.csv')
    behavior=[]
    for c in [60,90,120]:
        e=events.loc[events.ts<=c]
        g=e.groupby('entity_id')
        f=pd.DataFrame({'activity':g.size(),'recency':c-g.ts.max(),'diversity':g.mcc.nunique(),
                        'mean_value':g.valor.mean(),'channel':g.canal.mean(),
                        'mcc':g.mcc.agg(lambda s:int(s.mode().iloc[0]))}).reset_index()
        f['corte']=c
        behavior.append(f)
    behavior=pd.concat(behavior,ignore_index=True)
    for kind in ['full','random']:
        file=OUT/'embeddings'/f'{kind}-s0-development.npz'
        if not file.exists():continue
        saved=np.load(file)
        z=saved['Z']
        keys=pd.DataFrame({'entity_id':saved['entity_id'],'corte':saved['corte']})
        metadata=keys.merge(behavior,on=['entity_id','corte'],validate='one_to_one',sort=False)
        train=keys.corte.to_numpy()<120
        pca=PCA(2,random_state=0).fit(z[train])
        xy=pca.transform(z)
        singular=np.linalg.svd(z[train]-z[train].mean(0),compute_uv=False)**2
        probability=singular/singular.sum()
        rank=float(np.exp(-(probability[probability>0]*np.log(probability[probability>0])).sum()))
        for method,coords in [('pca',xy)]:
            rows=metadata.copy()
            rows['x'],rows['y']=coords[:,0],coords[:,1]
            atomic_json(OUT/f'explorer-{kind}-{method}.json',{'kind':kind,'method':method,'seed':0,
                'fit_cuts':[60,90],'transform_cut':120,'original_dimension':z.shape[1],
                'explained_variance':pca.explained_variance_ratio_.tolist(),'effective_rank':rank,
                'points':rows.to_dict('records')})
        # Input for isolated UMAP environment; no test representations enter visualization.
        atomic_json(OUT/f'explorer-{kind}-metadata.json',metadata.to_dict('records'))

def results_export():
    file=ROOT/'resultados.csv'
    if not file.exists():return {'groups':[],'paired':[],'curves':[],'runs':[]}
    all_rows=pd.read_csv(file)
    rows=all_rows.loc[all_rows.status=='completed'].copy()
    groups=[]
    predictions={}
    bootstrap={}
    for (split,fraction,model),g in rows.groupby(['split','label_fraction','model'],sort=True):
        group={'split':split,'fraction':fraction,'model':model,'label':LABELS[model],
               'n_seeds':len(g),'n_train':int(g.n_train.iloc[0]),'dimension':int(g.dimension.iloc[0]),
               'seeds':g[['seed','average_precision','roc_auc','brier','log_loss','C']].to_dict('records')}
        for metric in ['average_precision','roc_auc','brier','log_loss']:
            group[metric]={'mean':float(g[metric].mean()),'sd':float(g[metric].std(ddof=1)) if len(g)>1 else None}
        if fraction==1:
            frames=[]
            for seed in sorted(g.seed):
                path=OUT/'probes'/f'probe-{model}-s{seed}-f1'/f'{split}_predictions.parquet'
                frames.append(pd.read_parquet(path).sort_values('entity_id'))
            y=frames[0].y.to_numpy()
            for p in frames:
                assert np.array_equal(p.entity_id,frames[0].entity_id) and np.array_equal(p.y,y)
            scores=np.stack([p.probability for p in frames])
            predictions[split,model]=(y,scores)
            rng=np.random.default_rng(2026)
            draws=[]
            for _ in range(500):
                sample=rng.integers(0,len(y),len(y))
                draws.append(float(np.mean([average_precision_score(y[sample],s[sample]) for s in scores])))
            bootstrap[split,model]=np.array(draws)
            group['average_precision']['ci95']=np.quantile(draws,[.025,.975]).tolist()
            group['prevalence']=float(y.mean())
        groups.append(group)
    pairs=[('C_ssl','B_random'),('E_tabular_ssl','D_tabular_random'),('E_tabular_ssl','A_tabular'),
           ('G_no_history_ssl','F_no_history'),('A_tabular','F_no_history'),
           ('H_no_time','C_ssl'),('I_no_merchant','C_ssl')]
    paired=[]
    for split in rows.split.unique():
        for a,b in pairs:
            if (split,a) not in bootstrap or (split,b) not in bootstrap:continue
            delta=bootstrap[split,a]-bootstrap[split,b]
            ma=next(g['average_precision']['mean'] for g in groups if g['split']==split and g['model']==a and g['fraction']==1)
            mb=next(g['average_precision']['mean'] for g in groups if g['split']==split and g['model']==b and g['fraction']==1)
            ya,pa=predictions[split,a];yb,pb=predictions[split,b]
            assert np.array_equal(ya,yb)
            seed_delta=[float(average_precision_score(ya,x)-average_precision_score(ya,y)) for x,y in zip(pa,pb)]
            paired.append({'split':split,'a':a,'b':b,'delta':ma-mb,'ci95':np.quantile(delta,[.025,.975]).tolist(),
                           'seed_deltas':seed_delta,'bootstrap_replicates':500,'fraction':1})
    curves=[]
    for (split,model),(y,scores) in predictions.items():
        probability=scores[0]
        precision,recall,_=precision_recall_curve(y,probability)
        fpr,tpr,_=roc_curve(y,probability)
        observed,predicted=calibration_curve(y,probability,n_bins=10,strategy='quantile')
        indices=np.unique(np.linspace(0,len(recall)-1,min(200,len(recall))).astype(int))
        curves.append({'split':split,'model':model,'seed':0,'fraction':1,
                       'pr':[{'x':float(recall[i]),'y':float(precision[i])} for i in indices],
                       'roc':[{'x':float(x),'y':float(y)} for x,y in zip(fpr,tpr)],
                       'calibration':[{'x':float(x),'y':float(y)} for x,y in zip(predicted,observed)]})
    return {'groups':groups,'paired':paired,'curves':curves,'runs':all_rows.to_dict('records'),
            'ci_method':'500 paired entity bootstrap replicates; conditional on these fitted models/seeds; no training or tuning uncertainty',
            'validation_caveat':'C escolhido no mesmo corte 120: métricas de desenvolvimento têm otimismo de seleção.'}

def main():
    summary={'ready':True,'updated_at':now(),'labels':LABELS,'data':data_summary(),
             'protocol':{'decision':180,'maturity_delay':51,'horizon':30,'train':[60,90],'validation':120,
                         'excluded':150,'test':180,'evaluation_day':231},
             'results':results_export(),'ssl':[],
             'freeze':json.loads((OUT/'frozen_protocol.json').read_text()) if (OUT/'frozen_protocol.json').exists() else None}
    for path in sorted((OUT/'encoders').glob('*/config.json')):
        directory=path.parent
        config=json.loads(path.read_text())
        history=json.loads((directory/'history.json').read_text()) if (directory/'history.json').exists() else []
        refit_history=json.loads((directory/'refit-history.json').read_text()) if (directory/'refit-history.json').exists() else []
        summary['ssl'].append({'id':directory.name,'config':config,'history':history,
                                'refit_history':refit_history,
                                'complete':(directory/'complete.json').exists()})
    atomic_json(OUT/'research.json',summary)
    projector_exports()
    print('Exportado',len(summary['results']['groups']),'grupos; teste congelado:',bool(summary['freeze']))

if __name__=='__main__':main()
