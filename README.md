# TCC — Classificação de Lesões de Pele (HAM10000)

Repositório com os notebooks Kaggle utilizados no desenvolvimento do Trabalho de Conclusão de
Curso, que compara três arquiteturas de redes neurais (MobileNetV2, ResNet50V2 e
EfficientNetV2-S) na classificação binária (benigno/maligno) e multiclasse (7 categorias) de
lesões dermatoscópicas do dataset HAM10000.

## Resumo da metodologia

O split treino/validação/teste é **patient-safe**: agrupado por `lesion_id`
(`GroupShuffleSplit`), garantindo que imagens da mesma lesão nunca apareçam em conjuntos
diferentes. Essa exigência foi confirmada por uma auditoria de vazamento de dados conduzida no
meio do desenvolvimento (ver pasta `02_treino_inicial_e_auditoria/`), depois que uma versão
anterior do split (não agrupada por paciente) apresentou sobreposição de lesões entre treino e
teste. Todos os modelos usados nos resultados finais foram retreinados (ou reavaliados) sob o
split corrigido, com `class_weight` para lidar com o desbalanceamento de classes e o mesmo
protocolo de treino em duas fases (transfer learning + fine-tuning, com `EarlyStopping` e
`ModelCheckpoint`) entre as três arquiteturas, para manter a comparação justa.

## Estrutura do repositório

### `01_preparacao_dados/`
Análise exploratória do dataset (EDA) e construção do split seguro por `lesion_id`
(treino/validação/teste), usado como base por todos os notebooks seguintes.

### `02_treino_inicial_e_auditoria/`
Primeira rodada de treinamento e a descoberta do problema de vazamento de dados.
- **Estudo ablativo + Grad-CAM**: comparação entre transfer learning puro e fine-tuning isolado
  por arquitetura, com primeiras visualizações de Grad-CAM.
- **Teste estatístico (original)**: teste de McNemar sobre a primeira rodada de modelos.
  ⚠️ Este notebook usa o split **com vazamento de dados** — mantido no repositório por
  transparência metodológica, mas seus resultados **não são usados** no artigo.
- **Auditoria de vazamento**: notebook que identifica e confirma a sobreposição de `lesion_id`
  entre treino e teste no split usado até então, motivando o retreinamento completo.

### `03_retreino_seguro/`
Retreinamento de todos os modelos sob o split corrigido, com protocolo padronizado.
- Comparação de arquiteturas (versão corrigida, pós-auditoria)
- Retreino da EfficientNetV2-S com `class_weight`
- Retreino de MobileNetV2 e ResNet50V2 com `class_weight` (mesmo protocolo)
- Geração das predições finais (com TTA — original + flip horizontal + flip vertical) usadas
  no teste de McNemar

### `04_resultados_finais/`
Resultados e visualizações usados diretamente no artigo.
- Apêndice: matriz de correlação de Pearson entre classes, avaliação binária com TTA,
  avaliação multiclasse
- Matrizes de confusão e curvas ROC finais das três arquiteturas
- Validação estatística (teste de McNemar), Grad-CAM e matrizes de confusão finais

### `experimentos_preliminares_descartados/`
Experimentos exploratórios anteriores à definição da metodologia final — não fazem parte do
pipeline oficial nem dos resultados do artigo.
- Classificação multiclasse com EfficientNetB0 (prova de conceito de que transfer learning
  funciona no dataset; checkpoint não preservado)
- Treinamento exploratório da EfficientNetV2-S com split aleatório (anterior à adoção do
  split patient-safe)

## Dataset

### Fontes originais
- [HAM10000 — Skin Cancer MNIST (Kaggle)](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [HAM10000 — Segmentation and Classification (Kaggle)](https://www.kaggle.com/datasets/surajghuwalewala/ham1000-segmentation-and-classification)

### Dados derivados (gerados neste trabalho)
- [tcc-dataset-recortado](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-dataset-recortado) — imagens recortadas/segmentadas usadas no treino e avaliação
- [0-dados-modulo-1](https://www.kaggle.com/datasets/beatrizsilvademelo/0-dados-modulo-1) — split patient-safe (treino/validação/teste, agrupado por `lesion_id`)
- [tcc-pesos-finais-seguros](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-pesos-finais-seguros) — pesos treinados das três arquiteturas (split seguro + `class_weight`)
- [tcc-predicoes-numpy](https://www.kaggle.com/datasets/beatrizsilvademelo/tcc-predicoes-numpy) — predições finais (com TTA) usadas na validação estatística (McNemar)
