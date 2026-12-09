"""RQ1. ¿Qué combinaciones de condiciones se asocian con siniestros graves o fatales?

Complementa a 03_modelos.py (que genera resultados/reglas.csv para la app) con:
    1. Sensibilidad a los umbrales: cuántas reglas aparecen con distintos soportes y lift.
    2. Selección de reglas relevantes: se descartan las redundantes (una regla larga se queda
       solo si su confianza supera en al menos 10% a la de todas sus versiones más cortas)
       y las triviales (la causa «imprudencia del peatón» implica un atropello).
    3. Estabilidad temporal: las reglas se minan por separado en 2020–2022 y 2023–2025
       y se compara su lift.

Entrada : data/processed/siniestros_limpio.csv
Salidas : resultados/rq1_sensibilidad.csv | rq1_seleccion.csv | rq1_estabilidad.csv | rq1_resumen.json
          visualizaciones/rq1_*.png

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from itertools import combinations
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "resultados", RAIZ / "visualizaciones"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
G = "Grave o fatal"

d = pd.read_csv(RAIZ / "data" / "processed" / "siniestros_limpio.csv", low_memory=False)
d = d[d["ubicacion_via"] != "Sin dato"].copy()
d["dia"] = np.where(d["fin_de_semana"] == 1, "Fin de semana", "Día hábil")


def transacciones(df):
    """Mismos ítems que 03_modelos.py."""
    items = pd.DataFrame({
        "Zona": "Zona " + df["zona"].str.lower(), "Franja": df["franja_horaria"].astype(str),
        "Día": df["dia"], "Tipo": "Tipo: " + df["tipo"].str.lower(),
        "Lugar": "Lugar: " + df["ubicacion_via"].str.lower(), "Causa": "Causa: " + df["causa"].str.lower()})
    t = pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)
    t[G] = df["grave_o_fatal"].astype(bool).values
    t["Motocicleta"] = df["motocicleta"].astype(bool).values
    t["Bicicleta"] = df["bicicleta"].astype(bool).values
    return t


def reglas_grave(t, soporte, max_len=4):
    """Reglas A -> Grave o fatal con su soporte, confianza y lift, más el diccionario de soportes."""
    fr = fpgrowth(t, min_support=soporte, use_colnames=True, max_len=max_len)
    sop = dict(zip(fr["itemsets"], fr["support"]))
    base = t[G].mean()
    filas = []
    for s, v in sop.items():
        if G in s and len(s) > 1:
            a = s - {G}
            conf = v / sop[a]
            filas.append({"antecedente": a, "soporte": v, "confianza": conf, "lift": conf / base})
    return pd.DataFrame(filas), sop, base


t = transacciones(d)
N = len(t)

# 1. Sensibilidad -------------------------------------------------------------
sens = []
for s in [0.001, 0.002, 0.005, 0.01, 0.02]:
    r, _, _ = reglas_grave(t, s)
    for lift in [1.0, 1.5, 2.0, 3.0]:
        sens.append({"soporte_min": s, "casos_min": round(s * N), "lift_min": lift,
                     "reglas": int((r["lift"] >= lift).sum())})
    print(f"soporte {s}: {len(r)} reglas con consecuente grave")
sens = pd.DataFrame(sens)
sens.to_csv(RES / "rq1_sensibilidad.csv", index=False)
print(sens.pivot(index="soporte_min", columns="lift_min", values="reglas"))

# 2. Selección (soporte 0,2%, el mismo de la app) -------------------------------
r, sop, base = reglas_grave(t, 0.002)
r = r[r["lift"] >= 1.0].copy()


def conf_max_subreglas(a):
    """Mayor confianza entre las reglas con un antecedente más corto (incluida la tasa base)."""
    mejor = base
    for k in range(1, len(a)):
        for sub in combinations(a, k):
            sub = frozenset(sub)
            mejor = max(mejor, sop[sub | {G}] / sop[sub])
    return mejor


r["conf_sub"] = r["antecedente"].apply(conf_max_subreglas)
r["mejora"] = r["confianza"] / r["conf_sub"] - 1
r["trivial"] = r["antecedente"].apply(lambda a: any("peatón" in i for i in a))
r["no_redundante"] = r["mejora"] >= 0.10
sel = r[(r["lift"] >= 1.5) & r["no_redundante"] & ~r["trivial"]].sort_values("lift", ascending=False)
pasos = {"reglas_lift_mayor_1": int(len(r)), "lift_mayor_1_5": int((r.lift >= 1.5).sum()),
         "y_no_redundantes": int(((r.lift >= 1.5) & r.no_redundante).sum()), "y_no_triviales": int(len(sel))}
print(pasos)
salida = sel.assign(antecedente=sel["antecedente"].apply(lambda a: " + ".join(sorted(a))),
                    n_items=sel["antecedente"].apply(len), casos=(sel["soporte"] * N).round().astype(int))
salida = salida[["antecedente", "n_items", "soporte", "casos", "confianza", "lift", "mejora"]]
salida.to_csv(RES / "rq1_seleccion.csv", index=False, encoding="utf-8")
print(salida.head(20).round(3).to_string(index=False))

# 3. Estabilidad temporal -------------------------------------------------------
periodos = {"2020–2022": d["anio"] <= 2022, "2023–2025": d["anio"] >= 2023}
por = {}
for nombre, mask in periodos.items():
    rp, _, _ = reglas_grave(transacciones(d[mask]), 0.002)
    rp["antecedente"] = rp["antecedente"].apply(lambda a: " + ".join(sorted(a)))
    por[nombre] = rp.set_index("antecedente")
comun = por["2020–2022"].join(por["2023–2025"], lsuffix="_1", rsuffix="_2", how="inner")
rho = spearmanr(comun["lift_1"], comun["lift_2"]).statistic
top = por["2020–2022"].query("lift >= 1.5").sort_values("lift", ascending=False).head(50).index
siguen = comun.reindex(top)["lift_2"]
estab = {"reglas_periodo_1": len(por["2020–2022"]), "reglas_periodo_2": len(por["2023–2025"]),
         "reglas_en_ambos": len(comun), "spearman_lift": float(rho),
         "top50_p1_presentes_en_p2": int(siguen.notna().sum()),
         "top50_p1_con_lift_1_5_en_p2": int((siguen >= 1.5).sum()),
         "dif_media_abs_confianza": float((comun["confianza_1"] - comun["confianza_2"]).abs().mean())}
print(estab)
comun.reset_index()[["antecedente", "soporte_1", "confianza_1", "lift_1", "soporte_2", "confianza_2", "lift_2"]] \
    .to_csv(RES / "rq1_estabilidad.csv", index=False, encoding="utf-8")

with open(RES / "rq1_resumen.json", "w", encoding="utf-8") as f:
    json.dump({"transacciones": N, "tasa_base": float(base), "items": int(t.shape[1]),
               "seleccion": pasos, "estabilidad": estab}, f, ensure_ascii=False, indent=2)

# Figuras -----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for lift, c in zip([1.0, 1.5, 2.0, 3.0], ["#a0aec0", "#2b6cb0", "#dd6b20", "#c53030"]):
    s = sens[sens.lift_min == lift]
    ax.plot(s.soporte_min * 100, s.reglas, marker="o", color=c, label=f"lift ≥ {lift:g}")
ax.set(xscale="log", yscale="log", xlabel="Soporte mínimo (%)", ylabel="Reglas → grave o fatal")
ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0,1", "0,2", "0,5", "1", "2"])
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "rq1_sensibilidad.png", dpi=200)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.scatter(comun["lift_1"], comun["lift_2"], s=8, alpha=.5, color="#2b6cb0")
m = max(comun["lift_1"].max(), comun["lift_2"].max()) * 1.05
ax.plot([0, m], [0, m], ls="--", color="#a0aec0")
ax.set(xlabel="Lift 2020–2022", ylabel="Lift 2023–2025", title=f"ρ de Spearman = {rho:.2f}")
fig.tight_layout()
fig.savefig(FIG / "rq1_estabilidad.png", dpi=200)
