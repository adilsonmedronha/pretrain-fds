# Case tecnico 01 - Representacao e pre-treino

## Contexto
Este case utiliza sequencias sinteticas de eventos financeiros. Cada evento possui:

- `valor`: variavel continua;
- `mcc`: categoria de menor cardinalidade;
- `merchant`: categoria de alta cardinalidade;
- `ts`: tempo continuo e irregular;
- `canal`: indicador de canal.

Experiencia previa em fraude nao e necessaria.

Para cada data de referencia `c`:

- a representacao da amostra pode usar somente eventos com `ts <= c`;
- o target indica se a entidade tera alguma fraude em `(c, c + 30]`;
- devido ao atraso de confirmacao, o target fica completamente maduro em `c + 51`.

A data de decisao e 180. O encoder pode ser pre-treinado uma unica vez com eventos **nao rotulados** disponiveis ate o dia 180. No downstream, somente amostras cujos rotulos ja estavam disponiveis no dia 180 podem ser usadas para treino ou tuning. Assim, os cortes 60, 90 e 120 sao elegiveis. O corte 180 e o teste final e so pode ser avaliado quando seus rotulos estiverem maduros, no dia 231. O corte 150 nao pode orientar a selecao do modelo congelado no dia 180.

O encoder compartilhado e considerado um artefato pre-treinado na data de decisao. Ainda assim, `Encoder.embed()` deve ser estritamente point-in-time: para cada linha `(entity_id, corte)`, nao pode usar eventos posteriores ao respectivo corte.

## O desafio
Construa um encoder de eventos com pre-treino auto-supervisionado, sem utilizar rotulos, e demonstre experimentalmente se a representacao aprendida ajuda em uma tarefa de classificacao com poucos rotulos.

Voce deve:

1. definir a representacao de valor, MCC, merchant, tempo e canal;
2. implementar `Encoder.fit()` e `Encoder.embed()` em PyTorch;
3. escolher e justificar um objetivo auto-supervisionado, por exemplo mascarado, autoregressivo ou contrastivo;
4. treinar uma linear probe com os embeddings congelados;
5. comparar o encoder pre-treinado com:
   - o mesmo encoder sem pre-treino;
   - o baseline tabular fornecido;
6. executar pelo menos duas ablacoes do seu desenho;
7. utilizar pelo menos tres sementes nas comparacoes principais e reportar incerteza;
8. discutir resultados negativos, limites e possiveis atalhos na representacao.

A arquitetura e livre. Transformer, GRU/LSTM, convolucao temporal, pooling aprendido ou outra abordagem sao aceitos, desde que a escolha seja justificada. CPU e suficiente e GPU nao e obrigatoria.

## Regras de informacao
### Pre-treino
`Encoder.fit(eventos, ate_ts=180)`:

- pode usar eventos com `ts <= 180`;
- nao pode usar `is_fraud`, `y`, `ts_confirmacao` nem features derivadas desses rotulos;
- deve ser auto-supervisionado.

### Embeddings
`Encoder.embed(eventos, amostras)` deve retornar uma matriz NumPy `(n_amostras, d)`, alinhada as linhas de `amostras`. Cada vetor pode usar somente os eventos da entidade com `ts <= corte`.

### Downstream
A probe e o tuning downstream podem usar apenas amostras com `rotulo_disponivel_em <= 180`. O teste final e o corte 180 e nao pode ser usado para selecao, tuning ou calibracao.

O baseline tabular possui uma feature operacional de fraudes historicas ja confirmadas. Isso e permitido no baseline quando a confirmacao estava disponivel ate o corte. O pre-treino do encoder, contudo, deve permanecer sem rotulos.

## Material fornecido
- `gerar_dados.py`: gera `eventos.csv` e `rotulos_eventos.csv`;
- `comum.py`: define amostras, target e maturacao dos rotulos;
- `features_tabulares.py`: oferece o baseline tabular point-in-time;
- `encoder.py`: contrato da classe a implementar;
- `rodar_case.py`: ponto de entrada a completar ou ajustar.

## Como iniciar
```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python gerar_dados.py --seed 0 --saida dados
python rodar_case.py --dados dados --decisao 180
```

O comando `rodar_case.py` so funcionara depois que `Encoder` for implementado.

## Saidas obrigatorias
### `embeddings.npz`
Deve conter:

- `Z`: matriz `(n_amostras, d)`;
- `entity_id`: chave da entidade;
- `corte`: data de referencia.

### `resultados.csv`
Deve registrar, no minimo:

- modelo ou variante;
- semente;
- split ou corte avaliado;
- metricas escolhidas;
- configuracao necessaria para interpretar o experimento.

## Entregaveis
1. Repositorio executavel com README de reproducao.
2. `encoder.py` implementado.
3. `rodar_case.py` completo ou um ponto de entrada equivalente claramente documentado.
4. `embeddings.npz` e `resultados.csv`.
5. Relatorio de ate 4 paginas com decisoes, protocolo, resultados, ablacoes, incerteza, limitacoes e o que nao funcionou.
6. Apresentacao tecnica de 45 a 60 minutos, incluindo execucao a partir de um repositorio limpo.

## Esforco esperado
O nucleo obrigatorio foi desenhado para aproximadamente **6 a 8 horas**. Nao e necessario explorar todas as extensoes possiveis. Priorize corretude, evidencia e clareza.

## Extensoes opcionais
- diagnostico de colapso ou de atalhos, por exemplo variancia dos embeddings e campos derivaveis;
- combinacao entre embeddings e features tabulares;
- plano de escalabilidade para 1.000 vezes mais dados e sequencias com milhares de eventos.

## Regras gerais
- Todos os dados sao sinteticos. Nao use dados de empregadores atuais ou anteriores.
- Documentacao, literatura e assistentes de codigo podem ser utilizados. Declare no README onde foram usados.
- Voce deve conseguir explicar e executar cada parte da entrega.
- O processo gerador e visivel de proposito. O objetivo nao e adivinha-lo, mas avaliar representacao, pre-treino e evidencia experimental.
- Um resultado em que o pre-treino nao supera os baselines e valido, desde que bem sustentado.
