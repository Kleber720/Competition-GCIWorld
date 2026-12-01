# Contexto do Projeto: In-Class Competition - Home Credit Default Risk (GCI Global 2026)

## 1. Objetivo e Métrica
- **Tarefa:** Prever a probabilidade de inadimplência (`TARGET` = 1) de clientes em empréstimos bancários usando os dados tabulares fornecidos.
- **Métrica de Avaliação:** ROC-AUC (Area Under the Receiver Operating Characteristic Curve).
- **Arquivos de Entrada (`input/`):** `train.csv`, `test.csv`, `sample_submission.csv`.
- **Dicionário de Dados:** `HomeCredit_columns_description.xlsx` (ou `.csv`).

## 2. Regras Obrigatórias da Competição (ESTRITO CUMPRIMENTO)
1. **Proibição de Dados Externos:** Utilizar EXCLUSIVAMENTE os arquivos em `input/train.csv` e `input/test.csv`.
2. **Proibição de Hand-Labeling:** Todas as previsões devem ser geradas automaticamente por modelos de Machine Learning. É estritamente proibido aplicar regras manuais pós-predição para alterar valores do teste.
3. **Reprodutibilidade:** Fixar sementes aleatórias (`SEED = 42`) em todas as bibliotecas (NumPy, Random, LightGBM, XGBoost, CatBoost, Optuna, etc.).
4. **Citação de Fontes:** Caso utilize trechos de código de notebooks públicos como referência, documentar explicitamente a fonte em comentários/markdown.
5. **Entregáveis Finais (Requisito Honors/Outstanding):**
   - `output/submission.csv` no formato exato de `sample_submission.csv` (`SK_ID_CURR,TARGET`).
   - Arquivo `.zip` contendo o notebook final reproduzível (usando a lógica com `zipfile` presente no final do `tutorial.ipynb`).

## 3. Arquitetura do Notebook
O desenvolvimento deve ser feito de forma modular no notebook, seguindo estas etapas:
1. **Setup & Reprodutibilidade:** Imports, fixação de `SEED = 42`, suporte para rodar tanto localmente quanto no Google Colab (ajustando o diretório de trabalho) e função de redução de memória RAM (`reduce_mem_usage`).
2. **Loading & EDA:** Carregamento de `train.csv` e `test.csv`, verificação de nulos, tipos de dados e análise do dicionário de colunas.
3. **Preprocessing & Feature Engineering:** Tratamento de variáveis categóricas, criação de razões financeiras (ex: crédito/renda, anuidade/crédito, dias trabalhados/idade) e interações relevantes.
4. **Validation & Model Training:** Validação cruzada estratificada (`StratifiedKFold`, 5 ou 10 folds) avaliando ROC-AUC Out-of-Fold (OOF). Treinamento de modelos GBDT (LightGBM, XGBoost, CatBoost) e tuning com Optuna.
5. **Ensemble & Inference:** Combinação (blending/averaging) das previsões OOF e de teste dos melhores modelos.
6. **Submission & Packaging:** Validação de formato (sem NaNs, linhas exatas do `test.csv`), exportação para `output/submission.csv` e geração automática do `.zip` do notebook.

# 🛑 REGRAS DE OURO E RESTRIÇÕES ABSOLUTAS DO AGENTE (CUMPRIMENTO OBRIGATÓRIO)

1. **PROIBIÇÃO DE CÓDIGO DA INTERNET / EXTERNO SEM AVISO PRÉVIO:**
   - Se em algum momento você (o agente) sugerir, adaptar ou planejar utilizar qualquer trecho de código, snippet ou solução inspirada em notebooks públicos, repositórios externos, fóruns (Kaggle) ou sites da internet, **VOCÊ DEVE ME AVISAR ANTES DE ESCREVER O CÓDIGO**.
   - Apresente a origem da ideia, explique o que o código faz e espere a minha aprovação explícita. O objetivo é garantir que toda citação seja devidamente documentada no notebook, conforme exigido pelas regras do curso (GCI), evitando qualquer risco de penalização ou reprovação por plágio/não-citação.

2. **PROIBIÇÃO DE DADOS EXTERNOS:**
   - Utilize estritamente os arquivos contidos na pasta `input/` (`train.csv`, `test.csv`, `sample_submission.csv`). Nenhum dado externo pode ser introduzido no pipeline de machine learning.

3. **PROIBIÇÃO DE HAND-LABELING:**
   - Todas as previsões do conjunto de teste devem ser geradas de forma 100% automatizada por modelos preditivos. É proibido aplicar regras manuais, substituições arbitrárias ou correções baseadas em inspeção visual no arquivo de submissão final.

4. **REPRODUTIBILIDADE RIGOROSA:**
   - Mantenha a semente global fixa (`SEED = 42`) em todas as etapas estocásticas (splits, modelos, inicializações, Optuna).