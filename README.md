# TCC — Classificação de Lesões de Pele (HAM10000)

Repositório com os notebooks Kaggle do Trabalho de Conclusão de Curso (Engenharia de Computação, UFPA – Campus Tucuruí), que compara três arquiteturas de redes neurais (MobileNetV2, ResNet50V2 e EfficientNetV2-S) na triagem binária (benigno/maligno) de lesões dermatoscópicas do HAM10000, a partir de um pipeline em três estágios com segmentação por U-Net.

Parte deste trabalho foi aceita no **ERAD/ERAMIA-NO2 2026** com o artigo *"Segmentação U-Net e Classificação de Lesões de Pele: Comparação de Arquiteturas"*. A pasta `05_rastreabilidade_artigo/` reúne os notebooks que reproduzem cada número do artigo.

## Resumo da metodologia

1. **Estágio 1 – Segmentação.** U-Net (entrada 128×128×3, filtros 64/128/256, entropia cruzada binária, Adam, até 15 épocas com `EarlyStopping`) treinada apenas com a partição de treino. IoU de validação do melhor *checkpoint*: **79,07%** (reavaliação no Módulo 10; o log de treino mostra 0,7933).
2. **Estágio 2 – Triagem binária.** As sete classes são agrupadas em Maligno (`mel`, `bcc`, `akiec`) e Benigno (`nv`, `bkl`, `vasc`, `df`): 8.061 benignas e 1.954 malignas.
3. **Estágio 3 – Classificação.** Três arquiteturas sob o mesmo protocolo (transfer learning + fine-tuning, pesos de classe, TTA com imagem original e espelhamentos horizontal e vertical).

**Particionamento.** Treino (7.991), validação (1.025) e teste (999) por `lesion_id` (`GroupShuffleSplit`, semente 42). O HAM10000 não fornece identificador de paciente; o agrupamento por lesão evita que imagens da mesma lesão apareçam em conjuntos diferentes, mas **não garante separação por paciente**. Esse split foi confirmado por uma auditoria de vazamento no meio do desenvolvimento (ver `02_treino_inicial_e_auditoria/`).

**Origem da ROI (limitação importante).** A ROI é a máscara aplicada à imagem, com o fundo zerado.
- Treino e validação: ROI com a máscara **predita pela U-Net** (dataset `tcc-dataset-recortado`, gerado no Módulo 1).
- **Teste:** ROI com as **máscaras de especialista** (dataset `HAM10000_Recortado_Gabarito`, dentro de `0-dados-modulo-1`).

Portanto, os resultados de teste refletem segmentação ideal e não o pipeline de ponta a ponta. A avaliação com ROIs preditas pela U-Net e a ablação sem ROI (imagem inteira) ficam como trabalhos futuros.

## Resultados principais (teste, n = 999, 181 malignas, TTA, limiar 0,5)

IC de 95% por *bootstrap* (2.000 reamostragens, semente 42) sorteando lesões (`lesion_id`).

| Arquitetura | Acurácia | Recall (maligno) | Precision (maligno) | F1 (maligno) | AUC |
|---|---|---|---|---|---|
| EfficientNetV2-S | 75,18% | 76,24% [68,4–83,6] | 40,23% | 52,67% | 0,857 [0,820–0,891] |
| MobileNetV2 | 81,08% | 69,61% [61,4–77,7] | 48,46% | 57,14% | 0,854 [0,819–0,884] |
| ResNet50V2 | 78,58% | 77,90% [70,0–85,1] | 44,76% | 56,85% | 0,878 [0,844–0,908] |

Diferença pareada de revocação, ResNet50V2 − EfficientNetV2-S: +1,7 p.p. (IC 95%: −5,9 a 8,5), **não distinguível de zero**; ResNet50V2 − MobileNetV2: +8,3 p.p. (IC 95%: 0,5 a 14,8). Resultados de uma única partição e uma única semente, sem validação externa.

## Estrutura do repositório

### `01_preparacao_dados/`
Análise exploratória (EDA), split seguro por `lesion_id`, treinamento da U-Net e geração do dataset recortado (treino e validação).

### `02_treino_inicial_e_auditoria/`
Primeira rodada de treino e a descoberta do vazamento de dados.
- Estudo ablativo + Grad-CAM (transfer learning puro vs. fine-tuning).
- Teste de McNemar original. Usa o split **com vazamento**, mantido por transparência; seus resultados **não são usados** no artigo.
- Auditoria de vazamento (sobreposição de `lesion_id` entre treino e teste), que motivou o retreinamento completo.

### `03_retreino_seguro/`
Retreinamento de todos os modelos sob o split corrigido, com protocolo padronizado: comparação de arquiteturas, retreino da EfficientNetV2-S, retreino da MobileNetV2 e ResNet50V2, e geração das predições finais com TTA (`predicoes_modelos_seguros.npz`).

### `04_resultados_finais/`
Apêndice, matrizes de confusão, curvas ROC e validação estatística (McNemar) das primeiras análises finais.

### `05_rastreabilidade_artigo/`
Notebooks que reproduzem cada número do artigo, **sem retreinar nada**.

| Notebook | O que faz | Datasets de entrada |
|---|---|---|
| `m-dulo-8.ipynb` | Correlação de Pearson entre as probabilidades das 7 classes (modelo multiclasse ResNet50V2, teste n = 999). Complementar, não entra no artigo. | `0-dados-modulo-1`, `tcc-multi7-pesos` |
| `m-dulo-9-rastreabilidade-das-m-tricas-do-artigo.ipynb` | Métricas com TTA (Tabela 1), matrizes de confusão, curvas ROC, McNemar e contagem de parâmetros (2,60M / 24,11M / 20,68M). | `tcc-predicoes-numpy` |
| `m-dulo-10-rastreabilidade-unet-tabela2.ipynb` | IoU de validação da U-Net (0,7907), tamanhos do split (7.991/1.025/999), contagem por classe (Tabela 2) e conferência de MD5 dos checkpoints da U-Net. | `0-dados-modulo-1`, dataset de segmentação, `skin-cancer-mnist-ham10000`, modelo `meu-modelo-unet` |
| `m-dulo-11.ipynb` | Grad-CAM de um melanoma e um nevo nas três arquiteturas, com seleção rastreável dos casos. Não entra no artigo (falta de espaço). | `0-dados-modulo-1`, `tcc-pesos-finais-seguros` |
| `m-dulo-12-intervalos-de-confian-a-bootstrap-e.ipynb` | ICs de 95% por *bootstrap* (por imagem e por lesão) e diferenças pareadas entre arquiteturas, a partir das predições salvas. | `tcc-predicoes-numpy`, `0-dados-modulo-1` |

### `experimentos_preliminares_descartados/`
Experimentos exploratórios anteriores à metodologia final. Não fazem parte do pipeline oficial nem dos resultados do artigo. O notebook que gera `HAM10000_Recortado_Gabarito` (recorte com as máscaras de especialista) está aqui.

## Como reproduzir

1. Anexe os datasets de cada notebook (tabelas acima e abaixo) no Kaggle.
2. Rode em ordem: `01` → `02` (opcional, histórico) → `03` → `04` → `05`.
3. Para apenas conferir os números do artigo, os notebooks de `05_rastreabilidade_artigo/` rodam em segundos usando as predições e os pesos já salvos.

## Datasets

### Fontes originais
- [HAM10000 — Skin Cancer MNIST (Kaggle)](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [HAM10000 — Segmentation and Classification (Kaggle)](https://www.kaggle.com/datasets/surajghuwalewala/ham1000-segmentation-and-classification) (máscaras de especialista)

### Dados derivados (gerados neste trabalho)
- [tcc-dataset-recortado](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-dataset-recortado): ROI de treino e validação, pela U-Net.
- [0-dados-modulo-1](https://www.kaggle.com/datasets/beatrizsilvademelo/0-dados-modulo-1): split por `lesion_id` e `HAM10000_Recortado_Gabarito` (ROI de teste com máscaras de especialista).
- [tcc-pesos-finais-seguros](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-pesos-finais-seguros): pesos das três arquiteturas.
- [tcc-predicoes-numpy](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-predicoes-numpy): predições finais com TTA.
- [tcc-multi7-pesos](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-multi7-pesos/data): pesos do modelo multiclasse (Módulo 8).

Os dados de imagem e os pesos **não** estão neste repositório, apenas nos datasets do Kaggle acima.
