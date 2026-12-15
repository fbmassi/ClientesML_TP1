# Presentación · TP1 Machine Learning — Churn de Clientes (Grupo 8)

Guion de la exposición oral, diapositiva por diapositiva. **Duración objetivo:** ~12 minutos (3 integrantes, ~4 min c/u) más demostración y preguntas.

**Idioma / Language:** [🇦🇷 Español](#español) · [🇬🇧 English (B2)](#english-b2)

> Este archivo es el guion de la exposición. El **informe final** está en [`entregables/`](entregables/) (Word y PDF). La guía del proyecto y la reproducción, en [`README_proyecto.md`](README_proyecto.md); la app interactiva en [`app/`](app/).

---

# Español

## Speaker 1 — Problema, datos y preparación (diapos 1–5)

### Diapositiva 1 — Introducción y objetivo
**Puntos:** Clasificación de bajas (Churn) · aprendizaje supervisado · clasificación binaria · comparación de modelos.
**Guion:** Clasificamos si un cliente de una empresa de telecomunicaciones abandonó el servicio o permaneció, usando su perfil, los servicios contratados y la facturación. Es aprendizaje **supervisado** (conocemos las etiquetas) y **clasificación binaria** (baja o permanencia). El objetivo fue comparar varios modelos y determinar cuál es el más adecuado.

### Diapositiva 2 — Dataset seleccionado
**Puntos:** Dataset Cliente · 7.043 clientes · 21 columnas · 19 predictoras · 73,46 % permanencia · 26,54 % bajas.
**Guion:** Elegimos el dataset Cliente porque es un problema de negocio concreto, tiene volumen suficiente y combina variables numéricas y categóricas. Son 7.043 clientes y 21 columnas: 19 predictoras, 1 identificador y la variable objetivo `Churn`. Hay un **desbalance** (≈73 % permanece, ≈27 % se va) que fue clave para elegir las métricas.

### Diapositiva 3 — Análisis exploratorio (EDA)
**Puntos:** Antigüedad · cargo mensual · tipo de contrato · asociación entre variables · distribución por clase.
**Guion:** Quienes se dan de baja tienen **menos antigüedad** (media 18 meses vs 38) y **cargos mensuales más altos**. El **tipo de contrato** es muy relevante: el contrato mensual tiene ≈43 % de bajas y el de dos años menos del 3 %. Son **asociaciones** descriptivas, no relaciones causales.

### Diapositiva 4 — Limpieza y preprocesamiento
**Puntos:** 11 faltantes en TotalCharges · imputación mediana/moda · one-hot · estandarización · exclusión del ID · prevención de *data leakage*.
**Guion:** `TotalCharges` tenía 11 valores vacíos que convertimos en ausentes e imputamos con la **mediana**. Las categóricas: imputación por **moda** y **one-hot encoding** (sin imponer un orden artificial). Estandarizamos las numéricas para la logística y las redes (Random Forest no lo necesita). Excluimos el identificador y usamos **pipelines**, de modo que las transformaciones se ajustan solo con el entrenamiento → sin fuga de información.

### Diapositiva 5 — Ingeniería de características
**Puntos:** Cantidad de servicios · indicador de pago automático · codificación ordinal del contrato · experimentos complementarios.
**Guion:** Exploramos tres características derivadas: cantidad de servicios contratados, un indicador de pago automático y una versión ordinal del contrato. Son **experimentos posteriores**, independientes de la selección original, porque se hicieron después de observar el test; no se incorporan al pipeline final.

## Speaker 2 — Modelos y entrenamiento (diapos 6–10)

### Diapositiva 6 — Metodología de entrenamiento
**Puntos:** 80 % desarrollo (5.634) · 20 % prueba (1.409) · validación cruzada estratificada 3 folds · 8 configuraciones · 24 ajustes · semilla 42.
**Guion:** Hicimos dos divisiones. Primero un corte **estratificado 80/20** (desarrollo / prueba), que conserva el 26,5 % de bajas en ambas partes; el test se aparta hasta el final. Dentro del desarrollo aplicamos **validación cruzada de 3 folds**: entrenamos con dos tercios y validamos con uno, rotando (2/3–1/3, no 80/20). Probamos 2 configuraciones por modelo → 8 en total, 24 ajustes; nos quedamos con la mejor de cada modelo y la reentrenamos con todo el desarrollo. La **semilla 42** fija el azar para que los resultados sean reproducibles.

### Diapositiva 7 — Regresión logística
**Puntos:** Clasificador binario · sigmoide · umbral 0,5 · regularización L2 · C: 0,1 y 1.
**Guion:** A pesar del nombre es un **clasificador**: combina las variables con pesos y aplica una **sigmoide** que da una probabilidad entre 0 y 1; si supera 0,5, predice baja. Usamos **regularización L2** para controlar la complejidad; la controla el hiperparámetro **C** (inverso de la fuerza: C más chico, más freno y menos sobreajuste), y probamos 0,1 y 1. Es simple, rápida e **interpretable**, aunque su frontera es lineal.

### Diapositiva 8 — Random Forest
**Puntos:** Conjunto de árboles · 200 árboles · profundidad 8 o sin límite · mín. 5 por hoja · relaciones no lineales.
**Guion:** Es un **conjunto de árboles** entrenados con muestras aleatorias de datos y subconjuntos aleatorios de variables; por eso cada árbol es distinto. Para clasificar, **promedia las probabilidades de los 200 árboles** (no elige uno solo). Comparamos profundidad 8 contra sin límite, con mínimo 5 por hoja. Su fuerte: captura **relaciones no lineales e interacciones** que la logística no ve; a cambio es menos transparente.

### Diapositiva 9 — Redes neuronales (MLP)
**Puntos:** Perceptrón multicapa · arquitectura 46-32-1 · arquitectura 46-32-16-1 · ReLU en ocultas · sigmoide en salida.
**Guion:** Son neuronas en capas: cada una combina los valores anteriores con pesos y aplica una activación; la información fluye hacia adelante. Entran las **46 variables** (del one-hot más las numéricas); las capas ocultas usan **ReLU**, que introduce la **no linealidad** (sin ella, por más capas, la red sería equivalente a un modelo lineal), y la salida usa **sigmoide** para dar la probabilidad de baja. Comparamos una capa (32) contra dos (32 y 16) para ver si más capacidad mejora la generalización.

### Diapositiva 10 — Entrenamiento de las redes
**Puntos:** Forward pass · entropía cruzada · backpropagation · Adam · learning rate 0,001 · batch 64 · 300 épocas · alpha 0,001 y 0,01.
**Guion:** Es un ciclo que se repite: el **forward pass** calcula la predicción; la **entropía cruzada** mide el error; **backpropagation** obtiene los gradientes de cada peso; y **Adam** ajusta los pesos, con una **tasa de aprendizaje** de 0,001 (pasos chicos), de a **lotes de 64**, y una pasada completa por los datos es una **época** (tope 300). Comparamos dos niveles de **regularización** (alpha 0,001 y 0,01) para controlar el sobreajuste.

## Speaker 3 — Evaluación, resultados y conclusiones (diapos 11–15)

### Diapositiva 11 — Métricas de evaluación
**Puntos:** Accuracy · precision · recall · F1-score · F1-macro.
**Guion:** El accuracy engaña con clases desbalanceadas: un modelo que siempre predice permanencia saca ≈73 % sin detectar ninguna baja. Por eso usamos **precision** (cuántas alertas son correctas), **recall** (cuántas bajas detectamos) y, como **criterio de selección**, el **F1-macro**, que da la misma importancia a ambas clases.

### Diapositiva 12 — Comparación de modelos
| Modelo | F1-macro CV | Accuracy test | F1-macro test |
|---|---:|---:|---:|
| Regresión logística | 0,7325 | 80,55 % | 0,7376 |
| Random Forest | 0,7239 | 80,06 % | 0,7205 |
| MLP 1 capa | 0,7054 | 76,72 % | 0,6815 |
| MLP 2 capas | 0,6860 | 75,37 % | 0,6887 |

**Guion:** La **logística** obtuvo el mayor F1-macro de validación cruzada (0,7325) y por eso fue la elegida **antes** de abrir el test. En el test final dio **80,55 % de accuracy** y **F1-macro 0,7376**. Random Forest fue competitivo (incluso mejor en ROC-AUC y average precision), pero mantenemos el criterio fijado de antemano. Las redes rindieron por debajo.

### Diapositiva 13 — Matriz de confusión (Logística)
**Puntos:** TN 926 · FP 109 · FN 165 · TP 209 · recall de bajas 55,88 %.
**Guion:** De las **374 bajas reales** del test, el modelo detectó **209** y se le escaparon **165**; además marcó como baja a **109** clientes que se quedaron. El desempeño general es bueno, pero queda una parte importante de bajas sin detectar. En un uso real habría que pesar el **costo** de cada tipo de error.

### Diapositiva 14 — Sobreajuste y convergencia
| Modelo | Brecha entrenamiento–validación |
|---|---:|
| Regresión logística | 0,0050 |
| Random Forest | 0,0441 |
| MLP 1 capa | 0,0897 |
| MLP 2 capas | 0,1727 |

**Guion:** Medimos la **brecha** entre entrenamiento y validación: las redes mostraron las mayores, sobre todo la de dos capas (0,17) → **sobreajuste**. Que la pérdida de entrenamiento baje no implica mejor generalización. Ambas redes llegaron al tope de **300 épocas sin converger**. Más complejidad no garantiza mejores resultados fuera de entrenamiento.

### Diapositiva 15 — Conclusiones y limitaciones
**Modelo recomendado: Regresión logística** — mayor F1-macro de CV · accuracy 80,55 % · menor sobreajuste · simple e interpretable · bajo costo computacional.
**Limitaciones:** búsqueda limitada de hiperparámetros · ausencia de información temporal · necesita validación adicional para uso real.
**Guion:** Elegimos la logística por su mejor rendimiento según nuestro criterio, su menor brecha de sobreajuste, su bajo costo y su interpretabilidad — es la **Navaja de Ockham**: no conviene un modelo más complejo si uno simple resuelve igual o mejor. Como limitación, el dataset no tiene fechas ni horizonte, así que no afirmamos anticipación futura. Desarrollamos además una notebook reproducible y una app en Streamlit. ¡Muchas gracias!

### Demostración
Mostrar la notebook ya ejecutada (carga y descripción, gráficos del EDA, configuraciones, resultados de validación y prueba, matrices y curvas de pérdida) y, opcionalmente, la app Streamlit con resultados ya calculados. **No reentrenar** durante la exposición.

---

# English (B2)

## Speaker 1 — Problem, data and preparation (slides 1–5)

### Slide 1 — Introduction and goal
**Points:** Customer churn classification · supervised learning · binary classification · model comparison.
**Script:** We classify whether a telecom customer left the service or stayed, using their profile, contracted services and billing. It is **supervised learning** (we know the labels) and **binary classification** (churn or stay). The goal was to compare several models and find the most suitable one.

### Slide 2 — Chosen dataset
**Points:** Cliente dataset · 7,043 customers · 21 columns · 19 predictors · 73.46 % stay · 26.54 % churn.
**Script:** We chose the Cliente dataset because it is a real business problem, it has enough records, and it mixes numeric and categorical variables. It has 7,043 customers and 21 columns: 19 predictors, 1 ID and the target `Churn`. There is a **class imbalance** (≈73 % stay, ≈27 % leave) that was key for choosing the metrics.

### Slide 3 — Exploratory data analysis (EDA)
**Points:** Tenure · monthly charges · contract type · association between variables · distribution by class.
**Script:** Customers who churn have **lower tenure** (18 months on average vs 38) and **higher monthly charges**. The **contract type** matters a lot: month-to-month contracts show about 43 % churn, while two-year contracts show less than 3 %. These are descriptive **associations**, not causal relationships.

### Slide 4 — Cleaning and preprocessing
**Points:** 11 missing values in TotalCharges · median/mode imputation · one-hot encoding · standardization · ID excluded · leakage prevention.
**Script:** `TotalCharges` had 11 empty values; we turned them into missing values and filled them with the **median**. For categorical variables we used **mode** imputation and **one-hot encoding** (no artificial order). We standardized the numeric variables for logistic regression and the networks (Random Forest does not need it). We removed the ID and used **pipelines**, so transformations are fit only on the training data → no data leakage.

### Slide 5 — Feature engineering
**Points:** Number of services · automatic-payment flag · ordinal contract encoding · complementary experiments.
**Script:** We explored three derived features: the number of contracted services, an automatic-payment flag, and an ordinal version of the contract. They are **later experiments**, separate from the original selection, because they were done after looking at the test set; they are not part of the final pipeline.

## Speaker 2 — Models and training (slides 6–10)

### Slide 6 — Training methodology
**Points:** 80 % development (5,634) · 20 % test (1,409) · stratified 3-fold cross-validation · 8 configurations · 24 fits · seed 42.
**Script:** We made two splits. First a **stratified 80/20** split (development / test) that keeps the 26.5 % churn rate in both parts; the test is set aside until the end. Inside development we use **3-fold cross-validation**: we train on two thirds and validate on one, rotating (2/3–1/3, not 80/20). We tried 2 configurations per model → 8 in total, 24 fits; we keep the best per model and refit it on all development. **Seed 42** fixes the randomness so results are reproducible.

### Slide 7 — Logistic regression
**Points:** Binary classifier · sigmoid · threshold 0.5 · L2 regularization · C: 0.1 and 1.
**Script:** Despite its name it is a **classifier**: it combines the variables with weights and applies a **sigmoid** that returns a probability between 0 and 1; above 0.5 it predicts churn. We use **L2 regularization** to control complexity, set by the hyperparameter **C** (the inverse of the strength: a smaller C means more braking and less overfitting), and we tried 0.1 and 1. It is simple, fast and **interpretable**, although its decision boundary is linear.

### Slide 8 — Random Forest
**Points:** Ensemble of trees · 200 trees · max depth 8 or none · min 5 samples per leaf · non-linear relationships.
**Script:** It is an **ensemble of trees** trained on random samples of data and random subsets of variables, so each tree is different. To classify, it **averages the probabilities of the 200 trees** (it does not pick one). We compared depth 8 against no limit, with a minimum of 5 per leaf. Its strength: it captures **non-linear relationships and interactions** that logistic regression cannot; in exchange it is less transparent.

### Slide 9 — Neural networks (MLP)
**Points:** Multilayer perceptron · architecture 46-32-1 · architecture 46-32-16-1 · ReLU in hidden layers · sigmoid in output.
**Script:** They are neurons in layers: each one combines the previous values with weights and applies an activation; information flows forward. The input is the **46 variables** (one-hot plus numeric); the hidden layers use **ReLU**, which adds the **non-linearity** (without it, no matter how many layers, the network would be the same as a linear model), and the output uses a **sigmoid** to give the churn probability. We compared one layer (32) against two (32 and 16) to see if more capacity improves generalization.

### Slide 10 — Training the networks
**Points:** Forward pass · cross-entropy · backpropagation · Adam · learning rate 0.001 · batch 64 · 300 epochs · alpha 0.001 and 0.01.
**Script:** It is a loop that repeats: the **forward pass** computes the prediction; **cross-entropy** measures the error; **backpropagation** gets the gradients of each weight; and **Adam** updates the weights, with a **learning rate** of 0.001 (small steps), in **batches of 64**, and one full pass over the data is one **epoch** (up to 300). We compared two levels of **regularization** (alpha 0.001 and 0.01) to control overfitting.

## Speaker 3 — Evaluation, results and conclusions (slides 11–15)

### Slide 11 — Evaluation metrics
**Points:** Accuracy · precision · recall · F1-score · macro-F1.
**Script:** Accuracy is misleading with imbalanced classes: a model that always predicts "stay" gets about 73 % without detecting any churn. So we also use **precision** (how many alerts are correct), **recall** (how many real churns we detect) and, as the **selection criterion**, **macro-F1**, which gives equal weight to both classes.

### Slide 12 — Model comparison
| Model | Macro-F1 CV | Test accuracy | Macro-F1 test |
|---|---:|---:|---:|
| Logistic regression | 0.7325 | 80.55 % | 0.7376 |
| Random Forest | 0.7239 | 80.06 % | 0.7205 |
| MLP 1 layer | 0.7054 | 76.72 % | 0.6815 |
| MLP 2 layers | 0.6860 | 75.37 % | 0.6887 |

**Script:** **Logistic regression** got the highest cross-validation macro-F1 (0.7325), so it was chosen **before** opening the test. On the final test it reached **80.55 % accuracy** and **macro-F1 0.7376**. Random Forest was competitive (even better in ROC-AUC and average precision), but we keep the criterion set in advance. The networks performed below.

### Slide 13 — Confusion matrix (Logistic)
**Points:** TN 926 · FP 109 · FN 165 · TP 209 · churn recall 55.88 %.
**Script:** Out of the **374 real churns** in the test, the model detected **209** and missed **165**; it also flagged **109** customers who actually stayed. Overall performance is good, but a meaningful share of churns is still missed. In a real use case we would weigh the **cost** of each type of error.

### Slide 14 — Overfitting and convergence
| Model | Train–validation gap |
|---|---:|
| Logistic regression | 0.0050 |
| Random Forest | 0.0441 |
| MLP 1 layer | 0.0897 |
| MLP 2 layers | 0.1727 |

**Script:** We measured the **gap** between training and validation: the networks showed the largest ones, especially the two-layer one (0.17) → **overfitting**. A falling training loss does not mean better generalization. Both networks reached the **300-epoch limit without converging**. More complexity does not guarantee better results on unseen data.

### Slide 15 — Conclusions and limitations
**Recommended model: Logistic regression** — highest CV macro-F1 · 80.55 % accuracy · least overfitting · simple and interpretable · low computational cost.
**Limitations:** limited hyperparameter search · no temporal information · needs further validation for real use.
**Script:** We chose logistic regression for its best performance under our criterion, its smallest overfitting gap, its low cost and its interpretability — this is **Occam's razor**: a more complex model is not worth it if a simple one solves the problem as well or better. As a limitation, the dataset has no dates or horizon, so we do not claim future prediction. We also built a reproducible notebook and a Streamlit app. Thank you!

### Demo
Show the already-run notebook (data loading and description, EDA charts, model configurations, validation and test results, confusion matrices and loss curves) and, optionally, the Streamlit app with pre-computed results. **Do not retrain** during the presentation.
