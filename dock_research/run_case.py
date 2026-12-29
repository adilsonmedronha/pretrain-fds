"""Entrada completa: experimentos persistíveis, cache, freeze e teste final controlado."""
import argparse
from pathlib import Path


def main(dados='dados', decisao=180, analysis_only=False):
    root=Path(__file__).resolve().parents[1]
    if decisao!=180:
        raise ValueError('O protocolo pré-especificado deste case fixa decisão=180.')
    if (root/dados).resolve()!=(root/'dados').resolve():
        raise ValueError('Esta reprodução usa dados/ e seu generation_manifest.json.')
    if not analysis_only:
        from dock_research.experiment import main as experiment
        experiment()
    from dock_research.publish import main as publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dados',default='dados')
    p.add_argument('--decisao',type=int,default=180)
    p.add_argument('--analysis-only',action='store_true')
    args=p.parse_args()
    main(args.dados,args.decisao,args.analysis_only)
