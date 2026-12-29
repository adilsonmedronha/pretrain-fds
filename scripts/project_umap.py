"""Execute no ambiente .venv-visuals: projeções ajustadas apenas em c=60,90."""
import os
os.environ['NUMBA_NUM_THREADS']='4'
from pathlib import Path
import json
import numpy as np
from umap import UMAP

root=Path(__file__).resolve().parents[1]
out=root/'artifacts/experiments'
for kind in ['random','full']:
    z=np.load(out/'embeddings'/f'{kind}-s0-development.npz')
    mask=z['corte']<120
    model=UMAP(n_components=2,n_neighbors=30,min_dist=.15,metric='cosine',random_state=42,transform_seed=42,n_jobs=1,
               compatibility_layout=True)
    xy=np.zeros((len(mask),2),dtype=np.float32)
    xy[mask]=model.fit_transform(z['Z'][mask])
    xy[~mask]=model.transform(z['Z'][~mask])
    metadata=json.loads((out/f'explorer-{kind}-metadata.json').read_text())
    for p,(x,y) in zip(metadata,xy):p.update(x=float(x),y=float(y))
    result={'kind':kind,'method':'umap','seed':0,'fit_cuts':[60,90],'transform_cut':120,
            'original_dimension':128,'parameters':model.get_params(),'points':metadata}
    destination=out/f'explorer-{kind}-umap.json'
    temporary=destination.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(result,ensure_ascii=False,default=str))
    os.replace(temporary,destination)
    print(kind,'UMAP concluído',flush=True)
