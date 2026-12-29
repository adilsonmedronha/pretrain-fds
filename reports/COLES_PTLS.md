# CoLES / PTLS no case RS01

## Pergunta

O histórico de transações acrescenta às features tabulares informação para prever fraude nos próximos 30 dias? O acréscimo permanece após comparar encoders aleatórios e pré-treinados, e compensa custo de treino adicional?

## Protocolo

- 2.000 entidades sintéticas; uma amostra supervisionada é entidade × corte. O alvo é `y=1` quando há fraude em `(c, c+30]`; ele só amadurece em `c+51` (janela de 30 dias e atraso de confirmação de 21 dias).
- Encoder: implementação PTLS `TrxEncoder` + `RnnSeqEncoder` GRU, uma camada, saída 128D; máximo de 128 eventos em `embed()`. Valor: `log1p(valor)`; MCC, merchant e canal: embeddings categóricos (merchant raro vira UNK); tempo: `log1p(Δt)` e dia normalizados.
- CoLES pré-treinado sem rótulos de fraude nos eventos até o dia 180. Split por entidade 1.600/400 para pré-treino/validação não supervisionada; seeds 0, 1, 2.
- Downstream: treino em cortes 60/90, validação em 120, refit em 60/90/120 e teste histórico em 180. Orçamentos de 10%, 50% e 100% são subconjuntos aninhados de entidades por seed, idênticos entre braços. 100% corresponde a 2.000 entidades e 6.000 linhas de refit (três cortes por entidade).
- Hiperparâmetros escolhidos em c=120, no seed 0 e orçamento completo; congelados para os outros seeds/orçamentos. Para fine-tuning, LR do encoder foi menor que o LR da cabeça. Todos os 108 modelos PyTorch verificaram o estado: encoder igual no probing; encoder e cabeça atualizados no treino conjunto.
- A regressão logística atual é reportada como referência separada. Para comparar probing e fine-tuning, ambos usam a mesma cabeça `Linear(d,1)` com `BCEWithLogitsLoss`; apenas o encoder muda de congelado para treinável.
- AP é a métrica principal. Os IC95% de ΔAP usam bootstrap pareado por entidade, 500 réplicas, aplicadas às predições dos três seeds. São condicionais aos modelos ajustados e não incorporam incerteza de retuning, regeneração do corpus ou múltiplos contrastes.

## Resultados no orçamento de 100%

| Braço | Entrada | AP média | SD entre seeds |
|---|---|---:|---:|
| Tabular completo legado (A) | 12 features | 0,2943 | 0,0000 |
| Tabular sem fraude histórica legado (F) | 11 features | 0,2451 | 0,0000 |
| Random + probing (PyTorch) | tabular + embedding | 0,2594 | 0,0192 |
| Random + supervised (PyTorch) | tabular + embedding | 0,2247 | 0,0095 |
| CoLES SSL + probing | embedding | 0,2082 | 0,0040 |
| CoLES SSL + probing | tabular + embedding | 0,2743 | 0,0059 |
| CoLES SSL + fine-tuning | tabular + embedding | 0,2509 | 0,0087 |
| Random + regressão logística | tabular + embedding | 0,2917 | 0,0045 |
| CoLES + regressão logística | tabular + embedding | 0,2844 | 0,0109 |

As três seeds do baseline tabular legado produziram a mesma AP agregada; os contrastes ainda usam as predições individuais de cada seed e o pareamento por entidade.

No teste histórico, 201 de 2.000 entidades foram positivas (prevalência 10,05%); uma previsão aleatória tem AP esperada aproximadamente nessa prevalência.

### Contrastes pareados

- **Pré-treino, embedding isolado:** CoLES − random = `+0,0028` AP, IC95% `[-0,0234; 0,0251]`; inconclusivo.
- **Pré-treino, tabular + embedding:** `+0,0148`, IC95% `[-0,0135; 0,0422]`; inconclusivo. O resultado não sustenta ganho consistente do objetivo CoLES sobre o encoder aleatório neste teste.
- **Tabular acrescentado ao embedding CoLES:** `+0,0661`, IC95% `[0,0356; 0,1073]`. Há complementaridade no comparativo embedding-only → híbrido, mas o híbrido (0,2743) ainda fica abaixo do tabular completo A (0,2943): híbrido − A = `−0,0200`, IC95% `[-0,0366; -0,0037]`.
- **Fine-tuning CoLES vs probing, híbrido:** `−0,0233`, IC95% `[-0,0543; 0,0039]`; inconclusivo e numericamente desfavorável ao fine-tuning. Atualizar pesos não garantiu melhor AP.
- **Cabeça linear PyTorch vs regressão logística, CoLES + tabular:** PyTorch − logística = `−0,0101`, IC95% `[-0,0190; -0,0016]`. Portanto, o tipo de cabeça altera o resultado; a regressão logística continua necessária como referência.
- **CoLES + logística vs tabular A:** `−0,0099`, IC95% `[-0,0229; 0,0028]`; também não demonstra ganho sobre o baseline.

As curvas de 10%, 50% e 100%, seeds individuais e os demais regimes/entradas estão no site e em `artifacts/coles-ptls-v1/results.csv`. O teste c=180 já havia sido aberto no estudo anterior: os valores acima são avaliação retrospectiva pareada na mesma realização, não uma confirmação independente.

## Custo e conclusão

O encoder tem **151.424 parâmetros**. Com a cabeça, são 151.553 parâmetros para embedding-only, 151.565 para tabular completo + embedding, e 151.564 para tabular sem fraude + embedding. O pré-treino demorou em média **21,57 s por seed**, compartilhado entre inputs, frações e probing/fine-tuning daquele seed. No híbrido a 100%, os fits downstream mediram em média 10,26 s para CoLES probing e 20,28 s para fine-tuning; esse tempo inclui tuning e refit, mas não deve ser somado repetidamente ao pré-treino compartilhado.

**Decisão para este corpus:** não adotar CoLES como substituto do baseline tabular. O encoder representa sequências, mas o ganho de pré-treino sobre random é incerto, o híbrido PTLS fica abaixo de A e o fine-tuning não mostrou benefício. O resultado positivo mais claro é a complementaridade entre o embedding e as features tabulares em relação ao embedding isolado — não uma superioridade sobre o tabular existente. O próximo experimento deveria aumentar o número/diversidade de entidades ou validar em uma realização sintética independente antes de uma recomendação de produção.

## Implementação e referência

O pipeline usa APIs/componentes oficiais PTLS `ColesDataset`, `SampleSlices`, `CoLESModule`, `TrxEncoder`, `RnnSeqEncoder`, `SeqToTargetDataset` e `SequenceToTarget`. Foi usada a versão 0.6.0, compatível com o PyTorch 2.10 do ambiente; a versão atual do repositório impõe uma faixa de PyTorch incompatível com esse ambiente.

- [PTLS — repositório oficial](https://github.com/pytorch-lifestream/pytorch-lifestream)
- [Tutorial oficial PTLS de fine-tuning CoLES](https://github.com/pytorch-lifestream/pytorch-lifestream/blob/main/tutorials/notebooks/coles-finetune.ipynb)
- [CoLES: contrastive learning for event sequences](https://arxiv.org/abs/2002.08232)

Artefatos brutos, checkpoints, logs, configuração, curvas de validação e predições encontram-se em `artifacts/coles-ptls-v1/`. Reexecução/retomada: `bash scripts/coles_ptls.sh resume`; progresso: `bash scripts/coles_ptls.sh status`.
