#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

mode="${1:-reproduce}"
venv_python="$PWD/.venv/bin/python"

if [[ "$mode" == "serve" ]]; then
  exec "$PWD/run_presentation"
fi

if [[ ! -x "$venv_python" ]]; then
  echo 'Ambiente ausente. Execute ./setup_environment.sh primeiro.' >&2
  exit 1
fi
export WANDB_MODE=offline
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ ! -s dados/eventos.csv || ! -s dados/rotulos_eventos.csv ]]; then
  "$venv_python" -m dock_research.generate_data --seed 0 --saida dados
fi

reproduce() {
  "$venv_python" -m dock_research.run_case --dados dados --decisao 180
  "$venv_python" -m dock_research.transformer_finetune
  "$venv_python" -m dock_research.ssl_longrun
  "$venv_python" -m dock_research.coles_study
  "$venv_python" scripts/project_umap.py
}

case "$mode" in
  all)
    reproduce
    exec "$PWD/run_presentation"
    ;;
  reproduce)
    reproduce
    ;;
  *)
    echo 'Uso: ./run.sh [reproduce|serve]' >&2
    exit 2
    ;;
esac
