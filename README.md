# XAI — Auditoría de un modelo de scoring crediticio

Práctica B4-T2 (MIAX): construcción, auditoría y optimización de un modelo de concesión de crédito bajo dos escenarios de coste, con un pipeline completo de tratamiento de datos, modelado y explicabilidad (XAI).

**Dataset:** [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) — 105.000 clientes, variable objetivo `SeriousDlqin2yrs` (impago grave a 2 años), desbalanceo ~93/7.

**Integrantes:** [Nombre 1], [Nombre 2]

---

## Índice

1. [Objetivo](#objetivo)
2. [Estructura del repositorio](#estructura-del-repositorio)
3. [Tratamiento de datos](#1-tratamiento-de-datos)
4. [Análisis exploratorio](#2-análisis-exploratorio)
5. [Modelado](#3-modelado)
6. [Auditoría XAI](#4-auditoría-xai)
7. [Resultados de producción](#5-resultados-de-producción)
8. [Reflexión final](#reflexión-final)
9. [Cómo ejecutar](#cómo-ejecutar)

---

## Objetivo

Construir un modelo de scoring crediticio evaluado bajo dos matrices de coste:

- **Escenario 1:** Coste FP = Coste FN = 1 (costes simétricos) → `cs_produccion1.csv`
- **Escenario 2:** Coste FP = 1, Coste FN = 10 (penaliza fuertemente conceder crédito a un moroso) → `cs_produccion2.csv`

La evaluación se reparte al 50% entre el coste promedio obtenido en producción y la calidad del análisis/auditoría/explicabilidad.

## Estructura del repositorio

```
├── 01_EDA.ipynb                  # Calidad de datos: NaNs, outliers, códigos centinela
├── 02_analisis_descriptivo.ipynb # Correlaciones, PCA, UMAP, clustering
├── 03_modelado.ipynb             # Baseline, ensembles, Optuna, umbrales de coste
├── 04_auditoria_xai.ipynb        # Subrogados, SHAP, contrafactuales (DiCE)
├── 05_produccion.ipynb           # Pipeline aplicado a cs_produccion + export final
├── cs_produccion1.csv            # Predicciones finales, Escenario 1
├── cs_produccion2.csv            # Predicciones finales, Escenario 2
├── resumen_practica.tex          # Memoria en LaTeX
├── figs/                         # Gráficos exportados desde los notebooks (ver README)
└── README.md
```

---

## 1. Tratamiento de datos

*(Notebook: `01_EDA.ipynb`)*

Se identificaron y trataron varios problemas de calidad de datos, cada uno justificado con evidencia cuantitativa antes de decidir el tratamiento:

| Variable | Problema | Tratamiento |
|---|---|---|
| `age` | 1 registro con `age=0` | Eliminado (caso único) |
| `RevolvingUtilizationOfUnsecuredLines` | Valores hasta 22.198 (rango teórico [0,~1]) | Flag de extremo + winsorización p99.5 |
| Variables de morosidad (30-59/60-89/90 días) | Código centinela 96/98 en 188 registros, tasa de mora 54% vs 6.6% | Flag único `flag_delinq_sentinel` + cap a 10 |
| `DebtRatio` | Hasta 329.664; 93% coincide con `MonthlyIncome` ausente | NaN si ingreso no fiable + cap p99 en el resto |
| `MonthlyIncome` | ~20% NaN, missingness **MNAR** (depende de `age`) | Flag `flag_income_missing` + imputación **PMM** (Predictive Mean Matching) para modelos que exigen matriz completa |
| `NumberOfDependents` | 2.6% NaN, MNAR leve | Moda condicionada a tramo de edad |

![Tratamiento RevolvingUtilizationOfUnsecuredLines](figs/revolving_utilization_treatment.png)
*Boxplot comparativo antes/después del tratamiento de `RevolvingUtilizationOfUnsecuredLines` (Celda 10, `01_EDA.ipynb`)*

![Imputación PMM MonthlyIncome](figs/monthly_income_pmm.png)
*Comparación de densidades KDE original vs imputación PMM de `MonthlyIncome` (Celda 53, `01_EDA.ipynb`) — la pieza visual más fuerte de esta sección, muestra por qué se descartó tanto la imputación simple como el `IterativeImputer` con Random Forest.*

**Estrategia dual de representación:** el modelo principal usa las variables originales con **NaN nativo** (el propio patrón de ausencia es señal de riesgo real, MNAR); los modelos que exigen matriz completa (subrogado lineal, contrafactuales, PCA, clustering) usan las versiones imputadas (`_pmm`, `_capped`).

---

## 2. Análisis exploratorio

*(Notebook: `02_analisis_descriptivo.ipynb`)*

- **Effect size y Mutual Information:** ambos métodos, de fundamentos matemáticos distintos, coinciden en el mismo ranking de variables dominantes (`RevolvingUtilization`, variables de morosidad histórica).

![Ranking effect size](figs/effect_size_ranking.png)
*Ranking de effect-size por variable (Celda 8, `02_analisis_descriptivo.ipynb`)*

![Ranking mutual information](figs/mutual_information_ranking.png)
*Ranking de Mutual Information (Celda 11, `02_analisis_descriptivo.ipynb`)*

- **PCA vs UMAP:** PCA lineal necesita 6 componentes para el 80% de varianza, con separación de clases pobre. UMAP revela estructura en "islas" (por la baja cardinalidad de las variables de conteo), sin que el riesgo forme agrupaciones naturales.

![PCA vs UMAP](figs/pca_vs_umap.png)
*Comparación lado a lado PCA vs UMAP coloreada por target (Celda 17, `02_analisis_descriptivo.ipynb`)*

- **Clustering (K-Means):** redescubre de forma no supervisada el mismo grupo de código centinela (n=193, tasa de mora 54.4%) ya identificado manualmente — validación cruzada entre EDA manual y clustering automático.

![Clusters K-Means sobre UMAP](figs/kmeans_clusters_umap.png)
*Clusters K-Means proyectados sobre UMAP + tabla de perfil por clúster (Celdas 19-20, `02_analisis_descriptivo.ipynb`)*

---

## 3. Modelado

*(Notebook: `03_modelado.ipynb`)*

| Modelo | AUC (test) | Coste Escenario 1 | Coste Escenario 2 |
|---|---|---|---|
| Árbol de decisión (baseline) | 0.8348 | 0.0654 (umbral 0.95) | 0.3488 (umbral 0.67) |
| Random Forest | 0.8664 | 0.0641 (umbral 0.93) | 0.3341 (umbral 0.58) |
| **Gradient Boosting** | **0.8698** | **0.0631** (umbral 0.94) | **0.3298** (umbral 0.59) |

Validación de robustez con 10 semillas + cross-validation de 5 folds: la ventaja de GB sobre RF es consistente en dirección pero de magnitud menor que la desviación estándar del muestreo (empate técnico antes del tuning).

**Optimización con Optuna** (40 trials, TPE sampler, objetivo = coste del Escenario 2 vía CV out-of-fold): mejora modesta pero coherente con la escasa estructura oculta adicional detectada en el EDA.

- Gradient Boosting optimizado: coste = **0.3286**
- Random Forest optimizado: coste = 0.3311

**Modelo final:** `HistGradientBoostingClassifier` (soporta NaN nativo, preservando la señal MNAR).

![Curvas ROC comparadas](figs/roc_curves_comparison.png)
*Curvas ROC comparadas de los 3 modelos (Celda 12, `03_modelado.ipynb`)*

![Coste vs umbral por escenario](figs/cost_vs_threshold.png)
*Coste promedio vs umbral, por escenario (Celda 8, `03_modelado.ipynb`) — pieza clave para explicar por qué el umbral óptimo difiere tanto entre escenarios.*

---

## 4. Auditoría XAI

*(Notebook: `04_auditoria_xai.ipynb`)*

### Modelos subrogados

| Subrogado | Fidelidad (accuracy) | Fidelidad (AUC) | AUC vs. target real |
|---|---|---|---|
| Árbol de decisión | 0.9414 | 0.9328 | 0.7970 |
| **Regresión logística** | **0.9543** | **0.9891** | **0.8616** |
| *Modelo caja negra (ref.)* | — | — | *0.8704* |

**Hallazgo clave:** la regresión logística, totalmente transparente, queda a menos de un punto de AUC del modelo de caja negra — argumento de peso para priorizar interpretabilidad en scoring crediticio.

![Árbol subrogado](figs/surrogate_tree.png)
*Árbol subrogado visualizado (Celda 8, `04_auditoria_xai.ipynb`)*

![Coeficientes regresión logística subrogada](figs/logreg_coefficients.png)
*Coeficientes de la regresión logística subrogada (Celda 6, `04_auditoria_xai.ipynb`)*

### SHAP global y local

![SHAP summary plot](figs/shap_summary_plot.png)
*Summary plot de SHAP (Celda 10, `04_auditoria_xai.ipynb`) — gráfico central de la auditoría.*

![SHAP dependence plot age](figs/shap_dependence_age.png)
*Dependence plot de `age` (Celda 12, `04_auditoria_xai.ipynb`) — relación en forma de **U** (riesgo alto en jóvenes y en mayores de 80, mínimo en 65-70 años).*

![SHAP waterfall cliente frontera](figs/shap_waterfall_frontera.png)
*Waterfall plot del cliente en zona frontera (Celda 19, `04_auditoria_xai.ipynb`) — decisión distinta según el escenario de coste.*

### Contrafactuales (DiCE)

Generados sobre el modelo de caja negra real (no sobre un proxy) con la librería DiCE (método genético), aplicando dos restricciones metodológicas:

1. **No se permite variar variables imputadas/sintéticas** (`MonthlyIncome`, `DebtRatio`) para clientes con `flag_income_missing=1`, evitando pedir al cliente que modifique un dato que no es realmente suyo.
2. **Rangos de variación acotados a valores de negocio plausibles** (`permitted_range`), basados en los caps ya calculados en el EDA — sin esta restricción, el algoritmo propone valores imposibles (p. ej. `RevolvingUtilizationOfUnsecuredLines = 1009.9`).

**Caso de estudio: cliente índice 16013 (mal pagador claro, denegado)**

| Variable | Valor original |
|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | 1.0 |
| `age` | 37 |
| `NumberOfTime30-59DaysPastDueNotWorse` | 0 |
| `DebtRatio` | 0.194 |
| `MonthlyIncome` | 12.000 |
| `NumberOfOpenCreditLinesAndLoans` | 1 |
| `NumberOfTimes90DaysLate` | 3 |
| `NumberRealEstateLoansOrLines` | 0 |
| `NumberOfTime60-89DaysPastDueNotWorse` | 1 |
| `NumberOfDependents` | 2 |
| **Probabilidad de impago predicha** | **0.9423** |

*Primer intento (sin restringir `NumberOfOpenCreditLinesAndLoans`):* el algoritmo propuso bajar esta variable a 0, contradiciendo el propio análisis SHAP (que identifica 0-5 líneas de crédito como zona de **mayor** riesgo, no menor) — un contrafactual matemáticamente válido pero poco defendible de cara al cliente.

*Versión corregida (`cf_malo_v2`)*, acotando `NumberOfOpenCreditLinesAndLoans` al rango `[2, 30]` y priorizando parsimonia (`sparsity_weight`, `proximity_weight`):

| Contrafactual | RevolvingUtilization | DebtRatio | NumberOfOpenCreditLinesAndLoans | NumberOfTimes90DaysLate | Resultado |
|---|---|---|---|---|---|
| 1 | 0.1 | 0.2 | 2.0 | 0.0 | Aprobado |
| 2 | 0.0 | 0.3 | 2.0 | 0.0 | Aprobado |
| 3 | 0.0 | 0.0 | 2.0 | 0.0 | Aprobado |

*(El resto de variables —`age`, `NumberOfTime30-59DaysPastDueNotWorse`, `MonthlyIncome`, `NumberRealEstateLoansOrLines`, `NumberOfTime60-89DaysPastDueNotWorse`, `NumberOfDependents`— no necesitó cambiar en ninguno de los tres contrafactuales.)*

**Explicación accionable resultante:** el modelo indica que, manteniendo el resto de su perfil intacto, este cliente sería aprobado si (a) redujera su utilización de crédito revolving prácticamente a cero, (b) rebajara su ratio de endeudamiento, y sobre todo (c) **regularizara sus impagos de 90+ días** (de 3 a 0) — esta última es la palanca más determinante, coherente con que `NumberOfTimes90DaysLate` es una de las variables con mayor peso en el ranking SHAP global. Es una explicación honesta y accionable: no depende de ningún valor imputado ni de variables no controlables por el cliente (`age` se mantuvo fija en todos los contrafactuales).

![Contrafactual cliente mal pagador](figs/counterfactual_mal_pagador.png)
*Contrafactual del cliente "mal pagador" (`cf_malo_v2`, `04_auditoria_xai.ipynb`).*

---

## 5. Resultados de producción

*(Notebook: `05_produccion.ipynb`)*

| Escenario | Aprobados | Denegados |
|---|---|---|
| Escenario 1 | 44.234 | 766 (1.70%) |
| Escenario 2 | 37.120 | 7.880 (17.51%) |

Se verificó ausencia de *covariate shift* entre `cs_construccion` y `cs_produccion` (probabilidad media predicha: 0.3149 vs 0.3138; distribuciones de variables clave equivalentes).

![Distribución de probabilidades en producción](figs/production_probability_distribution.png)
*Histograma de probabilidades en producción con ambos umbrales marcados (Celda 12, `05_produccion.ipynb`)*

![Matrices de confusión de referencia](figs/production_confusion_matrices.png)
*Matrices de confusión de referencia por escenario (Celda 14, `05_produccion.ipynb`)*

---

## Reflexión final

- El criterio de coste del **Escenario 1** tiene una limitación relevante en poblaciones muy desbalanceadas: minimizar errores totales con costes simétricos favorece la clase mayoritaria hasta casi replicar un clasificador trivial. El **Escenario 2** corrige este efecto.
- La **ganancia de complejidad del modelo es marginal**: una regresión logística transparente casi iguala al Gradient Boosting en AUC real.
- El **EDA y el XAI se retroalimentan**: las variables más predictivas coinciden entre effect-size, mutual information, estructura del árbol y SHAP; el modelo redescubre de forma autónoma umbrales de negocio ya identificados manualmente.
- Tratar el missingness como **señal (MNAR)** en vez de ruido, evitando imputación ciega en el modelo principal, mejoró la trazabilidad de toda la auditoría posterior.

---

## Cómo ejecutar

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell
pip install pandas numpy scikit-learn matplotlib seaborn scipy statsmodels shap umap-learn optuna dice-ml ipykernel jupyter openpyxl
python -m ipykernel install --user --name=venv_xai --display-name "Python (venv_xai)"
```

Ejecutar los notebooks en orden (`01` → `05`).