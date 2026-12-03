from sklearn.model_selection import train_test_split
import pandas as pd

# 1. Cargar datos
df = pd.read_csv("exoplanet-table.csv", comment="#")

print("Dimensiones originales:", df.shape)
print(df["koi_disposition"].value_counts(dropna=False))

# 2. Separar filas con etiqueta conocida (CONFIRMED / FALSE POSITIVE) y CANDIDATE
df_known = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
df_candidates = df[df["koi_disposition"] == "CANDIDATE"].copy()

# 3. Variable objetivo y (0 = FALSE POSITIVE, 1 = CONFIRMED)
y = df_known["koi_disposition"].map({"FALSE POSITIVE": 0, "CONFIRMED": 1})
print("\nConteo de y:")
print(y.value_counts(dropna=False))

# 4. Seleccionar columnas físicas de entrada X (sin IDs ni incertidumbres _err1/_err2)
columnas_fisicas = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
]

X = df_known[columnas_fisicas].copy()

print("\nTipos de datos en X:")
print(X.dtypes)

print("\nValores NaN por columna en X:")
print(X.isna().sum())

# 5. Dividir en entrenamiento (80%) y prueba (20%) manteniendo proporción de clases
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nDimensiones de X_train:", X_train.shape)
print("Dimensiones de X_test:", X_test.shape)
print("Proporción de confirmados (1) en train:", y_train.mean().round(4))
print("Proporción de confirmados (1) en test:", y_test.mean().round(4))

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# 6. Crear Pipeline: imputación por mediana + Random Forest
model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# 7. Entrenar el modelo solo con los datos de entrenamiento
model.fit(X_train, y_train)

# 8. Predecir sobre el conjunto de prueba (nunca visto durante el entrenamiento)
y_pred = model.predict(X_test)

print("\nPrimeras 10 predicciones en test:", y_pred[:10])
print("Primeras 10 etiquetas reales en test:", y_test.values[:10])

from sklearn.metrics import confusion_matrix, precision_score, recall_score
import pandas as pd

# 9. Métricas en el conjunto de prueba
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\nMatriz de confusión (filas = real [0, 1], columnas = predicho [0, 1]):")
print(cm)
print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

# 10. Importancia de variables físicas en el Random Forest
importancias = pd.Series(
    model.named_steps["rf"].feature_importances_, index=X.columns
).sort_values(ascending=False)

print("\nImportancia de variables físicas:")
print(importancias.round(4))

# 11. Probar distintos umbrales de probabilidad para subir la Precision
probs = model.predict_proba(X_test)[:, 1]
umbrales = [0.50, 0.60, 0.70, 0.80]

print("\n--- Comparativa por umbral de decisión ---")
for umbral in umbrales:
    y_pred_umbral = (probs >= umbral).astype(int)
    prec = precision_score(y_test, y_pred_umbral)
    rec = recall_score(y_test, y_pred_umbral)
    cm_u = confusion_matrix(y_test, y_pred_umbral)
    falsos_positivos = cm_u[0, 1]
    falsos_negativos = cm_u[1, 0]
    print(
        f"Umbral {umbral:.2f} -> Precision: {prec:.4f} | Recall: {rec:.4f} | "
        f"FP: {falsos_positivos} | FN: {falsos_negativos}"
    )

# 12. Aplicar el modelo a los CANDIDATE (casos sin confirmar)
umbral_elegido = 0.70

X_candidates = df_candidates[columnas_fisicas].copy()
probs_candidates = model.predict_proba(X_candidates)[:, 1]
pred_candidates = (probs_candidates >= umbral_elegido).astype(int)

resultados_candidates = pd.DataFrame({
    "kepoi_name": df_candidates["kepoi_name"].values,
    "prob_confirmado": probs_candidates,
    "prediccion": pred_candidates,
}).sort_values(by="prob_confirmado", ascending=False)

n_marcados = (pred_candidates == 1).sum()
print(f"\n--- Candidatos evaluados (total: {len(resultados_candidates)}) ---")
print(f"Marcados como exoplaneta probable (umbral {umbral_elegido:.2f}): {n_marcados}")
print("\nTop 10 candidatos con mayor probabilidad:")
print(resultados_candidates.head(10).to_string(index=False))

import matplotlib.pyplot as plt
import numpy as np

# 13. Gráfica 1: Matriz de confusión con el umbral elegido
y_pred_final = (probs >= umbral_elegido).astype(int)
cm_final = confusion_matrix(y_test, y_pred_final)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm_final, cmap="Blues")
ax.figure.colorbar(im, ax=ax)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicho: 0 (FP)", "Predicho: 1 (Conf.)"])
ax.set_yticklabels(["Real: 0 (FP)", "Real: 1 (Conf.)"])
ax.set_title(f"Matriz de Confusión (umbral = {umbral_elegido:.2f})")

for i in range(2):
    for j in range(2):
        color = "white" if cm_final[i, j] > cm_final.max() / 2 else "black"
        ax.text(j, i, str(cm_final[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig("matriz_confusion.png", dpi=300)
plt.close()

# 14. Gráfica 2: Importancia de variables físicas
importancias_ord = importancias.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(importancias_ord.index, importancias_ord.values, color="#2b6cb0")
ax.set_xlabel("Importancia relativa en el Random Forest")
ax.set_title("Variables físicas más relevantes para clasificar KOIs")
ax.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("importancia_variables.png", dpi=300)
plt.close()

print("\nGráficas guardadas: 'matriz_confusion.png' y 'importancia_variables.png'")