# Dock RS01 · Fraud Detection

Pesquisa sobre o valor do histórico transacional para antecipar fraude e o custo de aprender representações auto-supervisionadas.

## Apresentação

Relatório interativo local, servido apenas em `127.0.0.1:8765`:

```bash
./run_presentation
```

Abra [http://127.0.0.1:8765/](http://127.0.0.1:8765/) no navegador.

## Relatório científico

- [Relatório em PDF](AdilsonMedronha_report.pdf)
- [Análise adicional do CoLES/PTLS](reports/COLES_PTLS.md)

## Reprodução

Crie o ambiente e instale as dependências:

```bash
./setup_environment.sh
```

Reproduza os experimentos:

```bash
./run.sh reproduce
```

## Estrutura

- `dock_research/` — código de dados, encoders, baselines e experimentos.
- `site/` — apresentação interativa e visualizações.
- `dados/` — dados sintéticos usados no case.
- `artifacts/` — resultados e representações exportados pelos experimentos.
- `scripts/` — utilitários de apoio.
- `resultados.csv` — resultados tabulares consolidados.

Os dados do case são sintéticos, gerados com seed fixa. O tracking W&B é configurado para modo offline. O uso de assistência de programação está declarado conforme exigido pelo challenge. Resultados e protocolo devem ser revalidados pela equipe receptora antes de uso operacional.
