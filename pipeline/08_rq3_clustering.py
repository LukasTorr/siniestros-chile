"""RQ3. ¿Qué perfiles de comunas se distinguen? Validación del clustering de 03_modelos.py.

    1. Métricas internas para k = 2..8 con K-Means y con clustering jerárquico (Ward):
       silueta, Davies-Bouldin y Calinski-Harabasz.
    2. Acuerdo entre K-Means y Ward con k = 4 (índice de Rand ajustado, ARI).
    3. Estabilidad por bootstrap (100 remuestreos): ARI con la solución original y
       Jaccard por grupo (Hennig, 2007). Un grupo con Jaccard < 0,6 se considera inestable.
    4. Sensibilidad al mínimo de siniestros por comuna (50, 100 y 200).

Entrada : resultados/comunas_clusters.csv (perfil y grupo de cada comuna),
          data/processed/siniestros_limpio.csv (solo para el punto 4)
Salidas : resultados/rq3_*.csv | rq3_resumen.json, visualizaciones/rq3_*.png

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "resultados", RAIZ / "visualizaciones"
FIG.mkdir(exist_ok=True)
SEMILLA, K = 42, 4
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
VARS = ["pct_grave", "pct_rural", "pct_noche", "pct_atropello", "pct_moto", "pct_curva"]

com = pd.read_csv(RES / "comunas_clusters.csv")


def estandarizar(c):
    return StandardScaler().fit_transform(c[VARS].assign(log_n=np.log10(c["siniestros"])))


Z = estandarizar(com)
ref = com["grupo"].values

# 1. Métricas internas ---------------------------------------------------------
filas = []
for k in range(2, 9):
    for metodo, et in (("K-Means", KMeans(k, n_init=20, random_state=SEMILLA).fit_predict(Z)),
                       ("Ward", AgglomerativeClustering(k, linkage="ward").fit_predict(Z))):
        filas.append({"k": k, "metodo": metodo, "silueta": silhouette_score(Z, et),
                      "davies_bouldin": davies_bouldin_score(Z, et),
                      "calinski_harabasz": calinski_harabasz_score(Z, et)})
met = pd.DataFrame(filas)

# 3. Estabilidad por bootstrap (para cada k, para justificar la elección) -----------
rng = np.random.default_rng(SEMILLA)
estab, jacc = [], []
for k in range(2, 9):
    base_k = KMeans(k, n_init=20, random_state=SEMILLA).fit_predict(Z)
    aris = []
    for b in range(100):
        i = rng.integers(0, len(Z), len(Z))
        km = KMeans(k, n_init=10, random_state=b).fit(Z[i])
        et = km.predict(Z)
        aris.append(adjusted_rand_score(base_k, et))
        if k == K:
            dentro = np.unique(i)
            for g in range(K):
                a = set(dentro[ref[dentro] == g])
                mejor = max(len(a & set(dentro[et[dentro] == h])) / max(len(a | set(dentro[et[dentro] == h])), 1)
                            for h in range(K))
                jacc.append({"grupo": g, "remuestreo": b, "jaccard": mejor})
    estab.append({"k": k, "ari_medio": np.mean(aris), "ari_p5": np.percentile(aris, 5)})
estab = pd.DataFrame(estab)
met = met.merge(estab, on="k", how="left")
met.loc[met.metodo == "Ward", ["ari_medio", "ari_p5"]] = np.nan
met.to_csv(RES / "rq3_metricas_k.csv", index=False)
print(met.round(3).to_string(index=False))

jac = pd.DataFrame(jacc).groupby("grupo")["jaccard"].agg(["mean", "min"]).reset_index()
nombres = com.drop_duplicates("grupo").set_index("grupo")["nombre_grupo"]
jac["nombre_grupo"] = jac["grupo"].map(nombres)
jac.to_csv(RES / "rq3_jaccard.csv", index=False, encoding="utf-8")
print(jac.round(3).to_string(index=False))

# 2. Acuerdo K-Means vs Ward con k = 4 ----------------------------------------------
ward = AgglomerativeClustering(K, linkage="ward").fit_predict(Z)
ari_ward = adjusted_rand_score(ref, ward)
cont = pd.crosstab(com["nombre_grupo"], ward, rownames=["K-Means"], colnames=["Ward"])
cont.to_csv(RES / "rq3_kmeans_vs_ward.csv", encoding="utf-8")
print("ARI K-Means vs Ward:", round(ari_ward, 3))
print(cont)

# 4. Sensibilidad al mínimo de siniestros -------------------------------------------
d = pd.read_csv(RAIZ / "data" / "processed" / "siniestros_limpio.csv", low_memory=False,
                usecols=["id", "region", "comuna", "hora", "zona", "ubicacion_via", "grave_o_fatal",
                         "fallecidos", "atropello", "motocicleta"])
d = d[d["ubicacion_via"] != "Sin dato"]
c = d.assign(noche=d["hora"].isin(list(range(0, 6)) + list(range(18, 24))).astype(int),
             rural=(d["zona"] == "Rural").astype(int), curva=(d["ubicacion_via"] == "Tramo en curva").astype(int))
todas = c.groupby(["region", "comuna"]).agg(
    siniestros=("id", "size"), pct_grave=("grave_o_fatal", "mean"), pct_rural=("rural", "mean"),
    pct_noche=("noche", "mean"), pct_atropello=("atropello", "mean"), pct_moto=("motocicleta", "mean"),
    pct_curva=("curva", "mean")).reset_index()
sens = []
for minimo in [50, 100, 200]:
    cm = todas[todas["siniestros"] >= minimo].copy()
    cm["g"] = KMeans(K, n_init=20, random_state=SEMILLA).fit_predict(estandarizar(cm))
    j = com[["comuna", "region", "grupo"]].merge(cm, on=["comuna", "region"])
    sens.append({"minimo_siniestros": minimo, "comunas": len(cm),
                 "ari_con_original": adjusted_rand_score(j["grupo"], j["g"]),
                 "comunas_comparadas": len(j)})
sens = pd.DataFrame(sens)
sens.to_csv(RES / "rq3_sensibilidad.csv", index=False)
print(sens.round(3).to_string(index=False))

perfil = com.groupby("nombre_grupo").agg(comunas=("comuna", "size"), siniestros_mediana=("siniestros", "median"),
                                         **{v: (v, "mean") for v in VARS}).reset_index()
perfil.to_csv(RES / "rq3_perfil.csv", index=False, encoding="utf-8")

k4 = met[(met.k == K) & (met.metodo == "K-Means")].iloc[0]
with open(RES / "rq3_resumen.json", "w", encoding="utf-8") as f:
    json.dump({"comunas": len(com), "k": K, "silueta_k4": k4.silueta, "davies_bouldin_k4": k4.davies_bouldin,
               "calinski_k4": k4.calinski_harabasz, "ari_bootstrap_k4": k4.ari_medio,
               "ari_kmeans_ward": ari_ward, "jaccard": jac.set_index("nombre_grupo")["mean"].to_dict()},
              f, ensure_ascii=False, indent=2, default=float)

# Figuras ------------------------------------------------------------------------
km = met[met.metodo == "K-Means"]
wd = met[met.metodo == "Ward"]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].plot(km.k, km.silueta, "o-", color="#2b6cb0", label="K-Means")
ax[0].plot(wd.k, wd.silueta, "s--", color="#dd6b20", label="Ward")
ax[0].set(title="Silueta (más alto es mejor)", xlabel="k")
ax[0].legend(frameon=False)
ax[1].plot(km.k, km.davies_bouldin, "o-", color="#2b6cb0")
ax[1].plot(wd.k, wd.davies_bouldin, "s--", color="#dd6b20")
ax[1].set(title="Davies-Bouldin (más bajo es mejor)", xlabel="k")
ax[2].plot(km.k, km.ari_medio, "o-", color="#2b6cb0")
ax[2].fill_between(km.k, km.ari_p5, km.ari_medio, color="#2b6cb0", alpha=.15)
ax[2].set(title="Estabilidad bootstrap (ARI)", xlabel="k", ylim=(0, 1))
for a in ax:
    a.axvline(K, color="#a0aec0", ls=":")
fig.tight_layout()
fig.savefig(FIG / "rq3_metricas.png", dpi=200)

fig, ax = plt.subplots(figsize=(9, 3.4))
dendrogram(linkage(Z, "ward"), truncate_mode="lastp", p=30, ax=ax, color_threshold=None,
           above_threshold_color="#2b6cb0", no_labels=True)
ax.set(ylabel="Distancia (Ward)", title="Dendrograma de las 300 comunas (últimas 30 uniones)")
fig.tight_layout()
fig.savefig(FIG / "rq3_dendrograma.png", dpi=200)
