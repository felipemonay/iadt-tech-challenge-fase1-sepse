# Tech Challenge — Fase 1: Suporte ao Diagnóstico de Sepse em UTI

Sistema inteligente de suporte ao diagnóstico para um hospital universitário, usando Machine Learning sobre dados estruturados de prontuário de UTI para classificar pacientes quanto ao desenvolvimento de **sepse**.

> ⚕️ **Aviso**: Protótipo educacional/de pesquisa. Não use clinicamente sem validação prospectiva e aprovação regulatória (ANVISA/FDA).

## Links de Entrega

- **Repositório Git**: <https://github.com/felipemonay/iadt-tech-challenge-fase1-sepse>
- **Vídeo de demonstração (≤ 15 min)**: _<a inserir antes da entrega>_
- **Relatório técnico em PDF**: [`notebook.pdf`](notebook.pdf) (gerado a partir do notebook executado)

---

## Dataset

**PhysioNet/Computing in Cardiology Challenge 2019** — registros horários de sinais vitais e exames laboratoriais de ~40.336 pacientes de UTI.

- Página oficial: <https://physionet.org/content/challenge-2019/1.0.0/>
- Requer cadastro gratuito em physionet.org e aceite do termo de uso.

### Download

A partir do diretório raiz do projeto:

```bash
wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/
```

Alternativamente, há uma célula no notebook (`EXECUTAR_DOWNLOAD = True`) que baixa via `requests` autenticando com usuário/senha do PhysioNet.

Estrutura final esperada:

```
physionet.org/files/challenge-2019/1.0.0/training/
├── training_setA/   # ~20.336 .psv (Hospital A)
└── training_setB/   # ~20.000 .psv (Hospital B)
```

---

## Estrutura do Projeto

```
tc_sepse/
├── notebook.ipynb              # Pipeline completo: EDA → Pré-proc → Modelos → Threshold/Calibração/Fairness → SHAP
├── src/tc_sepse/               # Pacote Python (features, inferência, API)
│   ├── features.py             # Lista canônica + agregação paciente-nível
│   ├── inference.py            # Carregamento do modelo + predição
│   └── api.py                  # FastAPI service (/health, /predict, /predict/psv)
├── tests/                      # Smoke tests (pytest)
├── model_xgb_sepsis.joblib     # Pipeline treinado serializado
├── thresholds.json             # Thresholds operacionais (amarelo/vermelho) + métricas no test
├── requirements.txt            # Dependências pinadas
├── pyproject.toml              # Config do pacote + pytest
├── Dockerfile                  # Multi-stage: alvos `notebook` e `serve`
├── docker-compose.yml          # Orquestração API (+ notebook como dev profile)
├── Makefile                    # install / test / serve / docker-*
├── MODEL_CARD.md               # Documentação do modelo (uso, métricas, vieses)
├── LICENSE                     # MIT + aviso de uso médico
├── README.md                   # Este arquivo
├── patients.parquet            # Cache do dataset agregado (gerado na 1ª execução)
└── physionet.org/              # Dados brutos (não versionado)
```

---

## Como Executar

### Opção 1 — Ambiente virtual local (notebook)

```bash
make install                       # cria .venv e instala dependências
source .venv/bin/activate
jupyter notebook notebook.ipynb
```

### Opção 2 — Docker (notebook OU API)

```bash
# Notebook (Jupyter na porta 8888)
make docker-notebook

# API REST de inferência (FastAPI na porta 8000)
make docker-serve
# ou via compose:
docker compose up api
```

Acesse o link `http://127.0.0.1:8888/?token=...` (notebook) ou `http://localhost:8000/docs` (API Swagger UI).

> Os dados em `physionet.org/` são montados via volume; o cache `patients.parquet` é persistido no host.

### Opção 3 — API local sem Docker

```bash
make serve                         # uvicorn em http://localhost:8000
# Em outro terminal:
curl http://localhost:8000/health
```

Exemplo de chamada `/predict/psv` com linhas horárias do PhysioNet:

```bash
curl -X POST http://localhost:8000/predict/psv \
  -H "Content-Type: application/json" \
  -d '{"rows":[{"HR":92,"O2Sat":97,"Temp":38.1,"SBP":110,"MAP":75,"DBP":60,"Resp":22,"Age":68,"Gender":1,"Unit1":1,"Unit2":0,"HospAdmTime":-2,"ICULOS":1}],"threshold":0.3}'
```

Para obter explicabilidade SHAP no payload (top-K features que mais contribuíram para a predição):

```bash
curl -X POST 'http://localhost:8000/predict/psv?' \
  -H "Content-Type: application/json" \
  -d '{"rows":[{"HR":92,"O2Sat":97,"Temp":38.1,"SBP":110,"MAP":75,"DBP":60,"Resp":22,"Age":68,"Gender":1,"Unit1":1,"Unit2":0,"HospAdmTime":-2,"ICULOS":1}],"threshold":0.3,"explain":true,"top_k":5}'
```

### Testes

```bash
make test                          # pytest -q
```

---

## Fluxo do Notebook

1. **Setup** — imports, configuração, download opcional
2. **Carregamento** — leitura dos `.psv` e agregação 1 linha/paciente (cache parquet)
3. **EDA** — descritivas, balanceamento, missingness, distribuições por classe, correlação
4. **Pré-processamento** — `ColumnTransformer` (imputação por mediana + StandardScaler + OneHot)
5. **Modelagem** — Regressão Logística e XGBoost com `GridSearchCV` estratificado (5 folds)
6. **Avaliação** — métricas (Accuracy, Precision, Recall, F1, ROC-AUC), matrizes de confusão, curvas ROC e Precision-Recall, baseline `DummyClassifier`
7. **Otimização do ponto de operação** *(novo)* — threshold via curva PR (máx F2 e recall ≥ 0.90), calibração isotônica + Brier + reliability diagram, IC 95 % bootstrap, análise de fairness por subgrupo
8. **Interpretabilidade** — feature importance + SHAP global e local (TP e FN)
9. **Conclusão crítica** — uso prático, limitações, LGPD/ANVISA, próximos passos

---

## Estratégias-chave

| Etapa | Decisão | Justificativa |
|---|---|---|
| **Janela de agregação** | `WINDOW="pre_onset_6h"` (positivos: até `t_sepse − LEAD_HOURS`) | Garante por construção lead time clínico real de 6 h — toda feature é observável antes do diagnóstico |
| `LEAD_HOURS` | `6` (configurável) | Tempo mínimo útil para intervenção clínica (antibioticoterapia, fluidos) |
| Agregação | Estatísticas (`mean/min/max/std/last/pct_missing`) por paciente | Mantém problema tabular (Fase 1) |
| Imputação numérica | Mediana | Robusta a outliers fisiológicos extremos |
| Imputação categórica | Moda | Categorias `Gender`, `Unit1`, `Unit2` |
| Escalonamento | `StandardScaler` | Necessário para Regressão Logística |
| Desbalanceamento | `class_weight='balanced'` (LR) e `scale_pos_weight` (XGB) | Sepse em ~7–8 % dos pacientes |
| **Split** | `SPLIT_STRATEGY="hospital"` — train+val=setA, test=setB | Mede generalização entre instituições, não dentro do mesmo pool |
| Threshold | Tunado em conjunto de **validação** (20 % do setA), não no teste | Sem data dipping |
| **Operação dual** | 🟡 amarelo (recall ≥ 0,90 em val → triagem) e 🔴 vermelho (precisão ≥ 0,70 em val → acionamento de equipe) — persistidos em `thresholds.json` | Permite uso clínico em dois níveis de alerta |
| Métrica primária | Recall ≥ 0,90 + ROC-AUC | Falsos negativos têm custo clínico muito maior |
| Validação | `StratifiedKFold(5)` no `GridSearchCV` | Estimativa robusta de hiperparâmetros |
| **Calibração** | Isotônica (`CalibratedClassifierCV`) + Brier score + reliability diagram | XGB com `scale_pos_weight` produz probabilidades enviesadas |
| **IC 95 %** | Bootstrap estratificado por classe, 1000 reamostragens × 3 seeds | Preserva prevalência; reporta variabilidade real |
| **Fairness** | `MetricFrame` (gênero, faixa etária, unidade) + mitigação `ThresholdOptimizer` (`equalized_odds`) | Audita e mitiga gap de recall entre subgrupos |
| **Explicabilidade** | SHAP global (beeswarm) + local (waterfall TP/FN) + exposto na API (`?explain=true`) | Atende GDPR Art. 22 / direito à explicação |

---

## Modelos

- **Regressão Logística** — baseline interpretável, fornece probabilidades calibradas, padrão em medicina clínica.
- **XGBoost** — gradient boosting, captura interações não-lineares; venceu várias edições do PhysioNet Challenge.

---

## Limitações Conhecidas

1. **Apenas 2 hospitais (EUA)** — sem evidência de generalização para Brasil.
2. **Estudo retrospectivo** — sem validação prospectiva nem registro ANVISA/SaMD.
3. **Qualidade do rótulo `SepsisLabel`**: definição Sepsis-3 retrospectiva é debatida na literatura.
4. **Missingness severo** (>50 % em lactato/troponina) provavelmente MNAR (viés de prescrição).
5. **Modelo tabular**: agregação estatística perde *trajetória*; LSTM/Transformer captariam melhor.
6. **Mitigação de fairness aplicada apenas em faixa etária**; gênero/unidade ainda não.

---

## Entregáveis (Tech Challenge Fase 1)

- [x] Notebook Jupyter com pipeline completo
- [x] `requirements.txt`
- [x] `Dockerfile` (multi-stage: notebook + API de inferência)
- [x] `docker-compose.yml`
- [x] `README.md` com instruções de execução
- [x] `MODEL_CARD.md` com uso pretendido, métricas e vieses
- [x] `LICENSE` (MIT + aviso de uso médico)
- [x] Pacote Python `src/tc_sepse/` + API FastAPI + smoke tests `pytest`
- [x] Análise de threshold tuning, calibração isotônica, IC 95 % bootstrap e fairness
- [x] Discussão crítica de uso prático
- [x] Relatório técnico em PDF (`notebook.pdf`)
- [ ] Vídeo de demonstração (até 15 min, YouTube/Vimeo) — *a gravar*

---

## Referências

- Singer M et al. *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)*. JAMA 2016;315(8):801–810.
- Reyna MA et al. *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. Crit Care Med 2020.
