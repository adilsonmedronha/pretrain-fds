# Dock RS01 - Adilson Medronha

## Dependências
```bash
./setup_environment.sh # cria .venv e instala dependências
```

## Relatório **(Site)** local: `http://127.0.0.1:8765/`.
```bash
./run_presentation  # abre a apresentacao; não instala pacotes nem treina
```

## Reprodução
```bash
./run.sh reproduce   # reproduz os experimentos, sem reinstalar pacotes
```




Relatório científico em PDF (`AdilsonMedronha_report.pdf`) entregue separadamente, fora deste repositório.

O código Python da pesquisa fica em `dock_research/`; utilitários executáveis ficam em `scripts/`.

O projeto usa dados sintéticos com seed fixa e tracking W&B offline. O challenge exige declarar uso de assistência de programação; ela foi utilizada no desenvolvimento e revisão do código. Protocolo e resultados são artefatos do projeto e devem ser revalidados pela equipe receptora.
