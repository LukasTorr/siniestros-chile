"""RQ4. ¿Qué características de las personas se asocian con morir o quedar grave,
y cómo cambian según las condiciones del siniestro?

Unidad de análisis: la persona involucrada (CONASET 2020–2024; la base de personas no tiene 2025), sin los conductores dados
a la fuga, cuya consecuencia real se desconoce.

    1. Tablas de riesgo: % muerto o grave por tipo de usuario, edad, sexo y rol, cruzadas con
       zona y franja horaria, con intervalos de Wilson y riesgo relativo frente al ocupante de
       vehículo liviano.
    2. Clasificación (regresión logística, árbol de decisión, Random Forest y gradient boosting)
       con partición por siniestro: las personas de un mismo siniestro quedan todas en
       entrenamiento o todas en prueba, para que el modelo no "vea" el siniestro de antemano.
    3. Importancia por permutación agrupada en variables de la persona y del siniestro.
    4. Árbol de profundidad 4 como resumen legible de los perfiles de riesgo.
    5. Reglas de asociación (FP-Growth) con consecuente "Muerto o grave".

Entrada : data/processed/personas_limpio.csv (02b_limpieza_personas.py)
Salidas : resultados/rq4_*.csv | rq4_resumen.json, visualizaciones/rq4_*.png
Tiempo  : unos 20 minutos con 8 núcleos. Con --reusar se leen los modelos ya evaluados
          (rq4_ajuste, rq4_prueba, rq4_importancia) y solo se rehacen los pasos 4 y 5.

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from itertools import combinations
from pathlib import Path
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no imprime ≠ ni ≥

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "resultados", RAIZ / "visualizaciones"
FIG.mkdir(exist_ok=True)
SEMILLA = 42
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
t0 = time.time()

p = pd.read_csv(RAIZ / "data" / "processed" / "personas_limpio.csv", low_memory=False)
p = p[(p["dado_a_la_fuga"] == 0) & (p["ubicacion_via"] != "Sin dato")].copy()
p["dia"] = np.where(pd.to_datetime(p["fecha"]).dt.dayofweek >= 5, "Fin de semana", "Día hábil")
y = p["muerto_o_grave"].values
print(f"personas {len(p):,} | siniestros {p.id_accidente.nunique():,} | muerto o grave {y.mean():.2%}")

PERSONA = ["tipo_usuario", "rol", "sexo", "grupo_edad"]
SINIESTRO = ["zona", "franja_horaria", "dia", "tipo_siniestro", "ubicacion_via", "region"]

# ---------------------------------------------------------------------------
# 1. Tablas de riesgo con intervalos de Wilson
# ---------------------------------------------------------------------------


def wilson(k, n, z=1.96):
    f = k / n
    c = (f + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - m, c + m


def tabla(por):
    g = p.groupby(por)["muerto_o_grave"].agg(personas="size", graves="sum").reset_index()
    g["pct"] = g["graves"] / g["personas"]
    g["ic_inf"], g["ic_sup"] = wilson(g["graves"], g["personas"])
    return g


ref = p.loc[p.tipo_usuario == "Vehículo liviano", "muerto_o_grave"].mean()
riesgo = []
for var in PERSONA:
    t = tabla([var]).rename(columns={var: "valor"}).assign(variable=var)
    riesgo.append(t)
riesgo = pd.concat(riesgo)
riesgo["riesgo_relativo_vs_liviano"] = riesgo["pct"] / ref
riesgo.to_csv(RES / "rq4_riesgo.csv", index=False, encoding="utf-8")
print(riesgo.round(3).to_string(index=False))

cruces = []
for cond in ["zona", "franja_horaria", "tipo_siniestro", "dia"]:
    for var in ["tipo_usuario", "grupo_edad"]:
        t = tabla([var, cond]).rename(columns={var: "valor", cond: "condicion_valor"})
        cruces.append(t.assign(variable=var, condicion=cond))
cruces = pd.concat(cruces)
cruces = cruces[cruces["personas"] >= 100]  # con menos casos el porcentaje no es confiable
cruces.to_csv(RES / "rq4_cruces.csv", index=False, encoding="utf-8")
z = cruces[(cruces.variable == "tipo_usuario") & (cruces.condicion == "zona")] \
    .pivot(index="valor", columns="condicion_valor", values="pct")
z["razon_rural_urbana"] = z["Rural"] / z["Urbana"]
print(z.round(3))

# ---------------------------------------------------------------------------
# 2. Clasificación con partición por siniestro
# ---------------------------------------------------------------------------
X = pd.get_dummies(p[PERSONA + SINIESTRO], dtype=np.uint8)
grupos = p["id_accidente"].values
sgk = StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA)
tr, te = next(sgk.split(X, y, grupos))  # un pliegue (20%) queda como prueba
X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y[tr], y[te], grupos[tr]
assert not set(g_tr) & set(grupos[te])
print(f"entrenamiento {len(tr):,} | prueba {len(te):,} | variables {X.shape[1]}")
origen = {c: next(v for v in PERSONA + SINIESTRO if c.startswith(v + "_")) for c in X.columns}

MODELOS = {
    "Regresión logística": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
                            {"logisticregression__C": [0.1, 1.0]}),
    "Árbol de decisión": (DecisionTreeClassifier(class_weight="balanced", random_state=SEMILLA),
                          {"max_depth": [6, 10, 14], "min_samples_leaf": [100, 500]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", n_jobs=-1,
                                             random_state=SEMILLA),
                      {"max_depth": [12, 20], "min_samples_leaf": [20, 100]}),
    "Gradient boosting (HGB)": (HistGradientBoostingClassifier(max_iter=300, class_weight="balanced",
                                                               random_state=SEMILLA),
                                {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63]}),
}

REUSAR = "--reusar" in sys.argv and (RES / "rq4_importancia.csv").exists()
if REUSAR:
    aj = pd.read_csv(RES / "rq4_ajuste.csv")
    mejores = {m: json.loads(g.loc[g.auc_pr.idxmax(), "parametros"]) for m, g in aj.groupby("modelo")}
    prueba = pd.read_csv(RES / "rq4_prueba.csv")
    imp = pd.read_csv(RES / "rq4_importancia.csv")
    mejor = prueba.sort_values("auc_pr", ascending=False)["modelo"].iloc[0]
    rng = np.random.default_rng(SEMILLA)
else:
    # ajuste: CV de 3 pliegues por siniestro sobre una muestra de 150 mil personas de entrenamiento
    rng = np.random.default_rng(SEMILLA)
    sin_tr = np.unique(g_tr)
    muestra = np.isin(g_tr, rng.choice(sin_tr, int(len(sin_tr) * 150_000 / len(tr)), replace=False))
    Xa, ya, ga = X_tr[muestra], y_tr[muestra], g_tr[muestra]
    cv3 = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEMILLA).split(Xa, ya, ga))
    mejores, ajuste = {}, []
    for nombre, (est, grilla) in MODELOS.items():
        for params in ParameterGrid(grilla):
            pr = np.zeros(len(ya))
            for a, b in cv3:
                pr[b] = clone(est).set_params(**params).fit(Xa.iloc[a], ya[a]).predict_proba(Xa.iloc[b])[:, 1]
            ajuste.append({"modelo": nombre, "parametros": json.dumps(params), "auc_pr": average_precision_score(ya, pr)})
        mejor = max((a for a in ajuste if a["modelo"] == nombre), key=lambda a: a["auc_pr"])
        mejores[nombre] = json.loads(mejor["parametros"])
        print(f"[{time.time() - t0:5.0f}s] {nombre}: {mejores[nombre]} AUC-PR {mejor['auc_pr']:.4f}")
    pd.DataFrame(ajuste).to_csv(RES / "rq4_ajuste.csv", index=False, encoding="utf-8")

    # validación cruzada de 5 pliegues por siniestro sobre todo el entrenamiento
    cv5 = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(X_tr, y_tr, g_tr))
    filas = []
    for nombre, (est, _) in MODELOS.items():
        for k, (a, b) in enumerate(cv5):
            pr = clone(est).set_params(**mejores[nombre]).fit(X_tr.iloc[a], y_tr[a]).predict_proba(X_tr.iloc[b])[:, 1]
            pred = (pr >= 0.5).astype(int)
            filas.append({"modelo": nombre, "pliegue": k + 1, "auc_pr": average_precision_score(y_tr[b], pr),
                          "auc_roc": roc_auc_score(y_tr[b], pr), "recall": recall_score(y_tr[b], pred),
                          "precision": precision_score(y_tr[b], pred), "f1": f1_score(y_tr[b], pred)})
        print(f"[{time.time() - t0:5.0f}s] CV5 {nombre}")
    cv = pd.DataFrame(filas)
    cv.to_csv(RES / "rq4_cv_pliegues.csv", index=False)
    print(cv.groupby("modelo").agg(["mean", "std"]).drop(columns="pliegue").round(4).to_string())

    # evaluación final en prueba
    boot = [rng.integers(0, len(y_te), len(y_te)) for _ in range(300)]
    finales, filas = {}, []
    for nombre, (est, _) in MODELOS.items():
        m = clone(est).set_params(**mejores[nombre]).fit(X_tr, y_tr)
        finales[nombre] = m
        pr = m.predict_proba(X_te)[:, 1]
        pred = (pr >= 0.5).astype(int)
        ap = [average_precision_score(y_te[i], pr[i]) for i in boot]
        filas.append({"modelo": nombre, "auc_pr": average_precision_score(y_te, pr),
                      "auc_pr_ic_inf": np.percentile(ap, 2.5), "auc_pr_ic_sup": np.percentile(ap, 97.5),
                      "auc_roc": roc_auc_score(y_te, pr), "recall": recall_score(y_te, pred),
                      "precision": precision_score(y_te, pred), "f1": f1_score(y_te, pred)})
    prueba = pd.DataFrame(filas)
    prueba.to_csv(RES / "rq4_prueba.csv", index=False, encoding="utf-8")
    print(prueba.round(4).to_string(index=False))
    mejor = prueba.sort_values("auc_pr", ascending=False)["modelo"].iloc[0]

    # ---------------------------------------------------------------------------
    # 3. Importancia por permutación agrupada (mejor modelo, 30 mil personas de prueba)
    # ---------------------------------------------------------------------------
    i = rng.choice(len(y_te), 30_000, replace=False)
    pi = permutation_importance(finales[mejor], X_te.iloc[i], y_te[i], scoring="average_precision",
                                n_repeats=5, random_state=SEMILLA, n_jobs=-1)
    imp = pd.DataFrame({"columna": X.columns, "importancia": pi.importances_mean})
    imp["variable"] = imp["columna"].map(origen)
    imp = imp.groupby("variable")["importancia"].sum().sort_values(ascending=False).reset_index()
    imp["grupo"] = np.where(imp["variable"].isin(PERSONA), "Persona", "Siniestro")
    imp.to_csv(RES / "rq4_importancia.csv", index=False, encoding="utf-8")
    print(imp.round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Árbol de profundidad 4: perfiles legibles (cada hoja es un perfil)
# ---------------------------------------------------------------------------
arbol = DecisionTreeClassifier(max_depth=4, min_samples_leaf=500, random_state=SEMILLA).fit(X_tr, y_tr)
tr_ = arbol.tree_
nombres = list(X.columns)
perfiles = []


def recorrer(nodo, condiciones):
    if tr_.children_left[nodo] == -1:
        n = int(tr_.n_node_samples[nodo])
        perfiles.append({"perfil": " y ".join(condiciones) or "Todos", "personas_entrenamiento": n,
                         "pct_muerto_o_grave": float(tr_.value[nodo][0][1] / tr_.value[nodo][0].sum())})
        return
    c = nombres[tr_.feature[nodo]]
    var = origen[c]
    val = c[len(var) + 1:]
    recorrer(tr_.children_left[nodo], condiciones + [f"{var} ≠ {val}"])
    recorrer(tr_.children_right[nodo], condiciones + [f"{var} = {val}"])


recorrer(0, [])
perfiles = pd.DataFrame(perfiles).sort_values("pct_muerto_o_grave", ascending=False)
pr = arbol.predict_proba(X_te)[:, 1]
arbol_auc = {"auc_pr": average_precision_score(y_te, pr), "auc_roc": roc_auc_score(y_te, pr)}
perfiles.to_csv(RES / "rq4_perfiles_arbol.csv", index=False, encoding="utf-8")
print(perfiles.head(8).round(3).to_string(index=False), arbol_auc)

# ---------------------------------------------------------------------------
# 5. Reglas de asociación sobre personas
# ---------------------------------------------------------------------------
G = "Muerto o grave"
# "Peatón" es a la vez tipo de usuario y rol: se deja solo como usuario para no duplicar reglas
rol = p["rol"].where(p["rol"] != "Peatón")
items = pd.DataFrame({"u": "Usuario: " + p["tipo_usuario"].str.lower(), "r": "Rol: " + rol.str.lower(),
                      "s": "Sexo: " + p["sexo"].str.lower(), "e": "Edad: " + p["grupo_edad"],
                      "z": "Zona " + p["zona"].str.lower(), "f": p["franja_horaria"], "d": p["dia"],
                      "t": "Tipo: " + p["tipo_siniestro"].str.lower(), "l": "Lugar: " + p["ubicacion_via"].str.lower()})
trans = pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)
trans[G] = y.astype(bool)
fr = fpgrowth(trans, min_support=0.001, use_colnames=True, max_len=4)
sop = dict(zip(fr["itemsets"], fr["support"]))
base = y.mean()
reglas = []
for s, v in sop.items():
    if G in s and len(s) > 1:
        a = s - {G}
        conf = v / sop[a]
        sub = max([base] + [sop[frozenset(c) | {G}] / sop[frozenset(c)]
                            for k in range(1, len(a)) for c in combinations(a, k)])
        reglas.append({"antecedente": " + ".join(sorted(a)), "n_items": len(a), "soporte": v,
                       "casos": round(v * len(trans)), "confianza": conf, "lift": conf / base,
                       "mejora": conf / sub - 1})
reglas = pd.DataFrame(reglas).sort_values("lift", ascending=False)
sel = reglas[(reglas.lift >= 1.5) & (reglas.mejora >= 0.10)]
reglas.to_csv(RES / "rq4_reglas.csv", index=False, encoding="utf-8")
print(f"reglas personas: {len(reglas)} | lift>=1.5 y no redundantes: {len(sel)}")
print(sel.head(15).round(3).to_string(index=False))

with open(RES / "rq4_resumen.json", "w", encoding="utf-8") as f:
    json.dump({"personas": int(len(p)), "siniestros": int(p.id_accidente.nunique()), "tasa_base": float(base),
               "n_train": int(len(tr)), "n_test": int(len(te)), "n_variables": int(X.shape[1]),
               "mejores_parametros": mejores, "mejor_modelo": mejor, "arbol_prof4": arbol_auc,
               "reglas_total": int(len(reglas)), "reglas_seleccionadas": int(len(sel)),
               "pct_vehiculo_liviano": float(ref), "segundos": round(time.time() - t0)},
              f, ensure_ascii=False, indent=2, default=float)

# Figuras ----------------------------------------------------------------------
u = cruces[(cruces.variable == "tipo_usuario") & (cruces.condicion == "zona")]
orden = u.groupby("valor")["pct"].max().sort_values().index
fig, ax = plt.subplots(figsize=(7, 3.8))
for k, (zona, col) in enumerate((("Urbana", "#2b6cb0"), ("Rural", "#dd6b20"))):
    s = u[u.condicion_valor == zona].set_index("valor").reindex(orden)
    pos = np.arange(len(orden)) + (k - 0.5) * 0.38
    ax.barh(pos, s.pct, height=0.38, color=col, label=zona,
            xerr=[s.pct - s.ic_inf, s.ic_sup - s.pct], error_kw={"lw": 0.8})
ax.set_yticks(np.arange(len(orden)), orden)
ax.set(xlabel="% muerto o grave")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "rq4_usuario_zona.png", dpi=200)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh(imp.variable[::-1], imp.importancia[::-1],
        color=["#dd6b20" if g == "Persona" else "#2b6cb0" for g in imp.grupo[::-1]])
ax.set(xlabel="Caída en AUC-PR al desordenar la variable", title=f"Importancia ({mejor})")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#dd6b20", label="De la persona"), Patch(color="#2b6cb0", label="Del siniestro")],
          frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "rq4_importancia.png", dpi=200)
print(f"listo en {time.time() - t0:.0f}s")
