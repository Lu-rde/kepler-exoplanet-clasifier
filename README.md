# 🪐 Kepler Objects of Interest (KOI) — Exoplanet Classifier

Clasificador de aprendizaje automático (*Machine Learning*) entrenado con datos reales del telescopio espacial **Kepler** (NASA Exoplanet Archive) para distinguir exoplanetas confirmados de falsos positivos a partir de parámetros físicos y observacionales del tránsito y de la estrella anfitriona.

---

## 1. Planteamiento del problema

El telescopio espacial **Kepler** detecta candidatos a exoplanetas mediante el **método de tránsito**, midiendo caídas periódicas en el brillo de una estrella cuando un cuerpo pasa por delante de ella desde nuestra línea de visión. Sin embargo, no toda caída de flujo luminoso corresponde a un planeta: sistemas binarios eclipsantes, variabilidad estelar o ruido instrumental pueden producir señales similares (*False Positives*).

El objetivo de este proyecto es construir un modelo capaz de aprender los patrones físicos de los tránsitos reales frente a las falsas alarmas, priorizando una **alta *Precision*** para minimizar el desperdicio de recursos observacionales en falsos positivos y aplicar posteriormente el filtro sobre señales aún sin confirmar (`CANDIDATE`).

---

## 2. Dataset y selección de variables

Se parte de la tabla oficial **Cumulative KOI** (*Kepler Objects of Interest*, 9.564 registros y 49 columnas):

* **`CONFIRMED` (`1`):** 2.748 exoplanetas confirmados.
* **`FALSE POSITIVE` (`0`):** 4.839 falsas alarmas descartadas.
* **`CANDIDATE`:** 1.977 señales aún sin confirmar (apartadas del entrenamiento/evaluación para realizar inferencia final sobre ellas).

### Criterios de limpieza
* **Identificadores eliminados:** `kepid`, `kepoi_name` y `kepler_name`, ya que no aportan información física generalizable.
* **Incertidumbres eliminadas:** columnas de margen de error superior e inferior (`_err1`, `_err2`) para mantener un espacio de características limpio y centrado en las magnitudes físicas principales.
* **Sin atajos de catálogo:** se excluyeron etiquetas y puntuaciones previas derivadas del propio pipeline de disposición (`koi_pdisposition`, `koi_score`) para obligar al modelo a clasificar apoyándose únicamente en parámetros físicos.

### Variables físicas utilizadas (`X`)
| Variable | Descripción física |
| :--- | :--- |
| `koi_period` | Periodo orbital del objeto (días) |
| `koi_impact` | Parámetro de impacto del tránsito |
| `koi_duration` | Duración del tránsito (horas) |
| `koi_depth` | Profundidad del tránsito ($\text{ppm}$, relacionada con $(R_p/R_*)^2$) |
| `koi_prad` | Radio planetario estimado ($R_\oplus$) |
| `koi_teq` | Temperatura de equilibrio del planeta ($\text{K}$) |
| `koi_insol` | Flujo de insolación recibido ($S_\oplus$) |
| `koi_model_snr` | Relación señal-ruido del ajuste del tránsito (`SNR`) |
| `koi_steff` | Temperatura efectiva de la estrella anfitriona ($\text{K}$) |
| `koi_slogg` | Gravedad superficial estelar ($\log_{10}(\text{cm/s}^2)$) |
| `koi_srad` | Radio de la estrella anfitriona ($R_\odot$) |

---

## 3. Metodología y Pipeline

1. **División estratificada (`train_test_split`):** 80 % entrenamiento (6.069 registros) y 20 % prueba (1.518 registros), manteniendo idéntica proporción de clases ($\approx 36{,}2\,\%$ confirmados).
2. **Preprocesado sin *data leakage*:** los valores faltantes (`NaN`, ~3,4 % en variables de ajuste) se imputan mediante la **mediana** calculada exclusivamente sobre el conjunto de entrenamiento dentro de un `Pipeline` de `scikit-learn`.
3. **Modelo:** `RandomForestClassifier` (`n_estimators=100`, `random_state=42`), elegido por su capacidad para capturar relaciones no lineales y umbrales físicos sin requerir escalado de variables.

---

## 4. Resultados y ajuste del umbral de decisión

En un contexto de seguimiento astronómico, investigar un falso positivo consume tiempo de telescopio y análisis. Por ello se evaluó el compromiso (*trade-off*) entre **Precision** y **Recall** ajustando el umbral de probabilidad (`predict_proba`):

| Umbral de decisión | Precision | Recall | Falsos Positivos (FP) | Falsos Negativos (FN) |
| :---: | :---: | :---: | :---: | :---: |
| `0.50` (base) | 0.9042 | 0.9091 | 53 | 50 |
| `0.60` | 0.9304 | 0.8509 | 35 | 82 |
| **`0.70` (seleccionado)** | **0.9438** | **0.7636** | **25** | **130** |
| `0.80` | 0.9657 | 0.6655 | 13 | 184 |

Al elevar el umbral a **`0.70`**, las falsas alarmas se reducen a menos de la mitad respecto al modelo base (de 53 a 25), alcanzando una **precisión del 94,38 %**.

### Matriz de Confusión
![Matriz de Confusión](matriz_confusion.png)

### Importancia de variables físicas
![Importancia de variables físicas](importancia_variables.png)

Los parámetros más determinantes para el bosque aleatorio son la **relación señal-ruido (`koi_model_snr`, 16,15 %)**, el **radio planetario estimado (`koi_prad`, 15,97 %)** y el **periodo orbital (`koi_period`, 11,69 %)**, seguidos de la profundidad y el parámetro de impacto del tránsito, lo que es coherente con los criterios astrofísicos para descartar binarias eclipsantes y detecciones espurias.

---

## 5. Estructura del proyecto

```text
kepler-exoplanet-classifier/
├── exoplanet-table.csv         # Dataset KOI Cumulative (NASA Exoplanet Archive)
├── preprocess.py               # Limpieza, pipeline, evaluación e inferencia
├── matriz_confusion.png        # Matriz de confusión con umbral seleccionado
├── importancia_variables.png   # Ranking de variables físicas del Random Forest
└── README.md