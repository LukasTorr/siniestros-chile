"""RQ2. ¿Qué tan bien anticipan distintos algoritmos si un siniestro será grave o fatal?

Compara cinco clasificadores en las mismas condiciones:
    - misma partición 80/20 estratificada que 03_modelos.py (semilla 42), así el conjunto
      de prueba es idéntico al que usa la app;
    - ajuste de hiperparámetros con validación cruzada de 3 pliegues sobre una muestra
      estratificada de 100 mil siniestros de entrenamiento (métrica: AUC-PR);
    - validación cruzada de 5 pliegues sobre todo el entrenamiento con la mejor configuración;
    - evaluación final, una sola vez, sobre el conjunto de prueba, con intervalos bootstrap.

Además:
    - umbral de decisión elegido con las predicciones fuera de pliegue (no con la prueba);
    - análisis de errores por tipo de siniestro, zona y franja horaria;
    - dos controles: con y sin la causa (fuga de información) y validación temporal
      (entrena 2020–2023, prueba 2024–2025).

Entrada : data/processed/siniestros_limpio.csv
Salidas : resultados/rq2_*.csv | rq2_resumen.json, visualizaciones/rq2_*.png
Tiempo  : unos 25 minutos con 8 núcleos.

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (ParameterGrid, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "resultados", RAIZ / "visualizaciones"
FIG.mkdir(exist_ok=True)
SEMILLA = 42
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
t0 = time.time()

d = pd.read_csv(RAIZ / "data" / "processed" / "siniestros_limpio.csv", low_memory=False)
d = d[d["ubicacion_via"] != "Sin dato"].copy()

# Mismas variables que 03_modelos.py: solo lo que se sabe al momento del siniestro.
# Fuera quedan los conteos de víctimas (definen la clase) y la causa (la asigna Carabineros después).
CAT = ["zona", "tipo_via", "franja_horaria", "dia_semana", "tipo", "ubicacion_via", "region"]
NUM = ["hora", "mes_num", "fin_de_semana", "atropello", "bicicleta", "motocicleta"]


def matriz(df, cat=CAT):
    return pd.get_dummies(df[cat], dtype=np.uint8).join(df[NUM].astype(float))


X = matriz(d)
y = d["grave_o_fatal"].values
X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, d.index, test_size=0.2, stratify=y, random_state=SEMILLA)
peso = (y_tr == 0).sum() / (y_tr == 1).sum()  # ~9: cuántos negativos hay por cada positivo
print(f"entrenamiento {len(y_tr):,} | prueba {len(y_te):,} | peso clase positiva {peso:.2f}")

# Todos los modelos compensan el desbalance de la misma forma: pesando la clase positiva.
MODELOS = {
    "Regresión logística": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        {"logisticregression__C": [0.1, 1.0]}),
    "Árbol de decisión": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEMILLA),
        {"max_depth": [6, 10, 14], "min_samples_leaf": [50, 200]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEMILLA),
        {"max_depth": [12, 20], "min_samples_leaf": [10, 50], "max_features": ["sqrt"]}),
    "XGBoost": (
        XGBClassifier(n_estimators=300, tree_method="hist", scale_pos_weight=peso,
                      eval_metric="aucpr", n_jobs=-1, random_state=SEMILLA),
        {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}),
    "Gradient boosting (HGB)": (
        HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=SEMILLA),
        {"learning_rate": [0.05, 0.08], "max_leaf_nodes": [31, 63]}),
}

# ---------------------------------------------------------------------------
# 1. Ajuste de hiperparámetros: CV 3 pliegues sobre una muestra de 100 mil
# ---------------------------------------------------------------------------
_, X_aj, _, y_aj = train_test_split(X_tr, y_tr, test_size=100_000, stratify=y_tr, random_state=SEMILLA)
cv3 = StratifiedKFold(3, shuffle=True, random_state=SEMILLA)
ajuste, mejores = [], {}
for nombre, (est, grilla) in MODELOS.items():
    for params in ParameterGrid(grilla):
        m = clone(est).set_params(**params)
        p = cross_val_predict(m, X_aj, y_aj, cv=cv3, method="predict_proba")[:, 1]
        ajuste.append({"modelo": nombre, "parametros": json.dumps(params), "auc_pr": average_precision_score(y_aj, p)})
    fil = [a for a in ajuste if a["modelo"] == nombre]
    mejor = max(fil, key=lambda a: a["auc_pr"])
    mejores[nombre] = json.loads(mejor["parametros"])
    print(f"[{time.time() - t0:5.0f}s] {nombre}: mejor {mejores[nombre]} AUC-PR {mejor['auc_pr']:.4f}")
pd.DataFrame(ajuste).to_csv(RES / "rq2_ajuste.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------------
# 2. Validación cruzada 5 pliegues sobre todo el entrenamiento
# ---------------------------------------------------------------------------
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
filas_cv, oof = [], {}
for nombre, (est, _) in MODELOS.items():
    m = clone(est).set_params(**mejores[nombre])
    p_oof = np.zeros(len(y_tr))
    for k, (a, b) in enumerate(cv5.split(X_tr, y_tr)):
        mk = clone(m).fit(X_tr.iloc[a], y_tr[a])
        p = mk.predict_proba(X_tr.iloc[b])[:, 1]
        p_oof[b] = p
        pred = (p >= 0.5).astype(int)
        filas_cv.append({"modelo": nombre, "pliegue": k + 1,
                         "auc_pr": average_precision_score(y_tr[b], p), "auc_roc": roc_auc_score(y_tr[b], p),
                         "recall": recall_score(y_tr[b], pred), "precision": precision_score(y_tr[b], pred),
                         "f1": f1_score(y_tr[b], pred)})
    oof[nombre] = p_oof
    print(f"[{time.time() - t0:5.0f}s] CV5 {nombre} listo")
cv = pd.DataFrame(filas_cv)
cv.to_csv(RES / "rq2_cv_pliegues.csv", index=False, encoding="utf-8")
cv_res = cv.groupby("modelo").agg(["mean", "std"]).drop(columns="pliegue")
cv_res.columns = [f"{a}_{b}" for a, b in cv_res.columns]
print(cv_res.round(4).to_string())

# Umbral que maximiza F1 en las predicciones fuera de pliegue (nunca se mira la prueba)
umbrales = {}
for nombre, p in oof.items():
    pr, rc, th = precision_recall_curve(y_tr, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    umbrales[nombre] = float(th[np.argmax(f1)])

# ---------------------------------------------------------------------------
# 3. Evaluación final en prueba (una sola vez) con intervalos bootstrap
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEMILLA)
boot = [rng.integers(0, len(y_te), len(y_te)) for _ in range(300)]
filas_te, curvas, probas, finales = [], [], {}, {}
for nombre, (est, _) in MODELOS.items():
    m = clone(est).set_params(**mejores[nombre]).fit(X_tr, y_tr)
    finales[nombre] = m
    p = m.predict_proba(X_te)[:, 1]
    probas[nombre] = p
    ap_b = [average_precision_score(y_te[i], p[i]) for i in boot]
    for etiqueta, u in (("0,5", 0.5), ("F1 máx. (CV)", umbrales[nombre])):
        pred = (p >= u).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        filas_te.append({"modelo": nombre, "umbral": etiqueta, "valor_umbral": round(u, 3),
                         "auc_pr": average_precision_score(y_te, p),
                         "auc_pr_ic_inf": np.percentile(ap_b, 2.5), "auc_pr_ic_sup": np.percentile(ap_b, 97.5),
                         "auc_roc": roc_auc_score(y_te, p), "recall": tp / (tp + fn), "precision": tp / (tp + fp),
                         "f1": f1_score(y_te, pred), "especificidad": tn / (tn + fp),
                         "vp": tp, "fp": fp, "fn": fn, "vn": tn})
    fpr, tpr, _ = roc_curve(y_te, p)
    pr, rc, _ = precision_recall_curve(y_te, p)
    for curva, xs, ys in (("ROC", fpr, tpr), ("PR", rc, pr)):
        sel = np.unique(np.linspace(0, len(xs) - 1, 300).astype(int))  # 300 puntos bastan para graficar
        curvas += [{"modelo": nombre, "curva": curva, "x": xs[i], "y": ys[i]} for i in sel]
    print(f"[{time.time() - t0:5.0f}s] prueba {nombre}: AUC-PR {average_precision_score(y_te, p):.4f}")
te = pd.DataFrame(filas_te)
te.to_csv(RES / "rq2_prueba.csv", index=False, encoding="utf-8")
pd.DataFrame(curvas).to_csv(RES / "rq2_curvas.csv", index=False, encoding="utf-8")
print(te.round(4).to_string())

# Diferencia pareada de AUC-PR entre el mejor modelo y cada uno de los demás
orden = te[te.umbral == "0,5"].sort_values("auc_pr", ascending=False)["modelo"].tolist()
mejor = orden[0]
dif = []
for nombre in orden[1:]:
    ds = [average_precision_score(y_te[i], probas[mejor][i]) - average_precision_score(y_te[i], probas[nombre][i])
          for i in boot]
    dif.append({"mejor": mejor, "contra": nombre, "diferencia": float(np.mean(ds)),
                "ic_inf": float(np.percentile(ds, 2.5)), "ic_sup": float(np.percentile(ds, 97.5))})
pd.DataFrame(dif).to_csv(RES / "rq2_diferencias.csv", index=False, encoding="utf-8")
print(pd.DataFrame(dif).round(4).to_string())

# ---------------------------------------------------------------------------
# 4. Análisis de errores del mejor modelo (umbral 0,5)
# ---------------------------------------------------------------------------
t = d.loc[idx_te, ["tipo", "zona", "franja_horaria"]].copy()
t["real"], t["pred"] = y_te, (probas[mejor] >= 0.5).astype(int)
err = []
for var in ["tipo", "zona", "franja_horaria"]:
    for val, g in t.groupby(var):
        vp = ((g.real == 1) & (g.pred == 1)).sum()
        err.append({"variable": var, "valor": val, "casos": len(g), "pct_grave": g.real.mean(),
                    "recall": vp / max(g.real.sum(), 1), "precision": vp / max(g.pred.sum(), 1),
                    "pct_alertas": g.pred.mean()})
err = pd.DataFrame(err)
err.to_csv(RES / "rq2_errores.csv", index=False, encoding="utf-8")
print(err.round(3).to_string())

# ---------------------------------------------------------------------------
# 5. Controles: causa (fuga de información) y validación temporal, con el modelo HGB
# ---------------------------------------------------------------------------
hgb = clone(MODELOS["Gradient boosting (HGB)"][0]).set_params(**mejores["Gradient boosting (HGB)"])
Xc = matriz(d, CAT + ["causa"])
m = clone(hgb).fit(Xc.loc[idx_tr], y_tr)
pc = m.predict_proba(Xc.loc[idx_te])[:, 1]
con_causa = {"auc_pr": average_precision_score(y_te, pc), "auc_roc": roc_auc_score(y_te, pc),
             "recall": recall_score(y_te, (pc >= 0.5).astype(int))}

antes, despues = d["anio"] <= 2023, d["anio"] >= 2024
m = clone(hgb).fit(X[antes], y[antes])
pt = m.predict_proba(X[despues])[:, 1]
temporal = {"n_train": int(antes.sum()), "n_test": int(despues.sum()),
            "auc_pr": average_precision_score(y[despues], pt), "auc_roc": roc_auc_score(y[despues], pt),
            "recall": recall_score(y[despues], (pt >= 0.5).astype(int)),
            "precision": precision_score(y[despues], (pt >= 0.5).astype(int)),
            "tasa_grave_test": float(y[despues].mean())}
print("con causa:", con_causa, "\ntemporal:", temporal)

resumen = {"n_train": int(len(y_tr)), "n_test": int(len(y_te)), "tasa_base": float(y.mean()),
           "n_variables": int(X.shape[1]), "mejores_parametros": mejores, "umbrales_cv": umbrales,
           "mejor_modelo": mejor, "con_causa_hgb": con_causa, "temporal_hgb": temporal,
           "segundos": round(time.time() - t0)}
with open(RES / "rq2_resumen.json", "w", encoding="utf-8") as f:
    json.dump(resumen, f, ensure_ascii=False, indent=2, default=float)

# ---------------------------------------------------------------------------
# 6. Figuras para el informe
# ---------------------------------------------------------------------------
COL = {"Regresión logística": "#718096", "Árbol de decisión": "#38a169", "Random Forest": "#805ad5",
       "XGBoost": "#c53030", "Gradient boosting (HGB)": "#2b6cb0"}
cu = pd.DataFrame(curvas)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for nombre in MODELOS:
    r = cu[(cu.modelo == nombre) & (cu.curva == "ROC")]
    ax[0].plot(r.x, r.y, color=COL[nombre], lw=1.6,
               label=f"{nombre} ({te[(te.modelo == nombre) & (te.umbral == '0,5')].auc_roc.iloc[0]:.3f})")
    r = cu[(cu.modelo == nombre) & (cu.curva == "PR")]
    ax[1].plot(r.x, r.y, color=COL[nombre], lw=1.6,
               label=f"{nombre} ({te[(te.modelo == nombre) & (te.umbral == '0,5')].auc_pr.iloc[0]:.3f})")
ax[0].plot([0, 1], [0, 1], ls="--", color="#a0aec0", lw=1)
ax[1].axhline(y_te.mean(), ls="--", color="#a0aec0", lw=1)
ax[0].set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos (recall)", title="Curva ROC (AUC)")
ax[1].set(xlabel="Recall", ylabel="Precisión", title="Curva precisión-recall (AUC-PR)")
for a in ax:
    a.legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "rq2_curvas.png", dpi=200)

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6))
for a, nombre in zip(ax, [mejor, "Regresión logística"]):
    cm = confusion_matrix(y_te, (probas[nombre] >= 0.5).astype(int))
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No grave", "Grave/fatal"],
          yticklabels=["No grave", "Grave/fatal"], xlabel="Predicho", ylabel="Real", title=nombre)
fig.tight_layout()
fig.savefig(FIG / "rq2_matrices.png", dpi=200)

e = err[err.variable == "tipo"].sort_values("recall")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(e.valor, e.recall, color="#2b6cb0", label="Recall (graves detectados)")
ax.barh(e.valor, e.precision, color="#dd6b20", height=0.4, label="Precisión (alertas correctas)")
ax.set(xlim=(0, 1), xlabel="Proporción")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "rq2_errores_tipo.png", dpi=200)
print(f"listo en {time.time() - t0:.0f}s")
