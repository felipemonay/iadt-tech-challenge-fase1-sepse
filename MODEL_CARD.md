# Model Card — Sepsis Decision Support (XGBoost)

> Inspirado em Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).

## 1. Detalhes do Modelo

| Item | Valor |
|---|---|
| Nome | `model_xgb_sepsis` |
| Versão | 0.1.0 |
| Tipo | Classificador binário tabular (XGBoost gradient boosting) |
| Formato | scikit-learn `Pipeline` serializado (`joblib`) |
| Entrada | 210 features (34 variáveis fisiológicas/lab × 6 estatísticas + 6 demográficas) |
| Saída | `predict_proba` ∈ [0, 1] e `predict` binário |
| Treinado em | PhysioNet/CinC Challenge 2019 (training_setA + training_setB) |
| Licença | MIT (código) — dados sob termo do PhysioNet |

## 2. Uso Pretendido

- **Uso primário**: protótipo educacional/de pesquisa para *Clinical Decision Support System* (CDSS) de triagem de sepse em UTI.
- **Usuários**: equipes de pesquisa em IA médica, estudantes de pós-graduação.
- **Fora de escopo**: diagnóstico autônomo, decisão sobre conduta clínica, uso em pacientes reais sem validação prospectiva e aprovação regulatória.

## 3. Métricas (avaliação externa: treino setA → teste setB)

Valores reportados pelo notebook executado em `notebook.ipynb` (Fases 5 e 6.5). Janela de agregação: `pre_onset_6h`, `LEAD_HOURS=6`. Threshold tunado em conjunto de **validação** (20 % do setA), não no teste.

| Métrica | Threshold 0.50 | Threshold F2 (val) | Threshold recall ≥ 0.90 (val) |
|---|---|---|---|
| ROC-AUC | reportado na Fase 5 | idem | idem |
| Recall | reportado na Fase 5 | maximizado em F2 | ≥ 0.90 |
| Precisão | reportado na Fase 5 | reportado | menor (mais alertas) |
| F1 | reportado | máximo no dataset | menor |
| Brier (calibrado isotônico) | Fase 6.5.2 | — | — |
| IC 95 % (bootstrap estratificado, 1000 × 3 seeds) | Fase 6.5.3 | idem | idem |

> A janela `pre_onset_6h` garante por construção que toda feature usada em treino seja observável ≥6 h antes do diagnóstico clínico (lead time real). Dois pontos operacionais (amarelo e vermelho) são tunados em validação e persistidos em `thresholds.json`.

## 4. Limitações Conhecidas

1. **Apenas dois hospitais dos EUA** — sem evidência de generalização para população brasileira.
2. **Estudo retrospectivo** — sem validação prospectiva.
3. **Qualidade do rótulo `SepsisLabel`**: definição Sepsis-3 retrospectiva é debatida na literatura.
4. **Missingness severo** em exames caros (lactato, troponina, bilirrubinas) — provavelmente MNAR.
5. **Modelo tabular**: agregação estatística perde *trajetória*; arquiteturas sequenciais (LSTM/Transformer) capturariam melhor.
6. **Fairness**: gaps medidos em 3 eixos (gênero, faixa etária, unidade); mitigação via Fairlearn `ThresholdOptimizer` aplicada apenas em faixa etária.
7. **Calibração**: isotônica reduz Brier, mas validade fora da distribuição de treino é incerta.

## 5. Considerações Éticas

- **LGPD / GDPR**: dados de saúde são sensíveis; uso real requer base legal, pseudonimização e governança.
- **GDPR Art. 22 (direito à explicação)**: atendido pela API expondo SHAP local (`?explain=true`).
- **Equidade**: gaps medidos e **mitigados** em faixa etária via `ThresholdOptimizer(constraints="equalized_odds")`.
- **Risco de fadiga de alerta**: thresholds com alto recall geram mais falsos positivos.
- **Médico tem palavra final**: o modelo é ferramenta de suporte, nunca substituto do diagnóstico.

## 6. Caveats e Recomendações

- Não usar como diagnóstico autônomo.
- Re-validar com dados locais (calibração temporal e por subgrupo) antes de qualquer piloto.
- Implementar ciclo de monitoramento de drift e auditoria de decisões.
- Mitigação de fairness em gênero e unidade ainda é trabalho futuro.
- Próxima iteração: arquitetura sequencial (LSTM/Transformer) e `enable_categorical=True` no XGBoost.
