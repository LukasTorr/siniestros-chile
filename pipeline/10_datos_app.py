"""Prepara versiones livianas de las bases limpias para el módulo de exploración de la app.

La base limpia completa pesa 128 MB (siniestros) y 190 MB (personas), demasiado para GitHub.
Aquí se guardan solo las columnas que usa la app, como parquet comprimido con columnas
categóricas: ambas bases completas, sin muestreo, en unos pocos MB.

Entradas : data/processed/siniestros_limpio.csv, personas_limpio.csv, bitacora_*.json
Salidas  : resultados/app_siniestros.parquet, app_personas.parquet, calidad.json

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from pathlib import Path
import json

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROC, RES = RAIZ / "data" / "processed", RAIZ / "resultados"

S = ["anio", "mes_num", "dia_semana", "fin_de_semana", "hora", "hora_redondeada", "franja_horaria", "region",
     "comuna", "zona", "tipo_via", "tipo", "causa", "causa_indeterminada", "ubicacion_via", "atropello",
     "bicicleta", "motocicleta", "fallecidos", "les_graves", "total_lesionados", "gravedad", "grave_o_fatal",
     "coord_dudosa"]
P = ["anio", "region", "zona", "franja_horaria", "tipo_siniestro", "rol", "sexo", "edad", "grupo_edad",
     "tipo_usuario", "servicio", "dado_a_la_fuga", "consecuencia", "muerto_o_grave"]


def compacto(df):
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("category")
        elif df[c].dtype.kind in "iu" and df[c].max() < 127 and df[c].min() >= -128:
            df[c] = df[c].astype("int8")
        elif df[c].dtype.kind in "iu":
            df[c] = df[c].astype("int16" if df[c].max() < 32000 else "int32")
    return df


s = compacto(pd.read_csv(PROC / "siniestros_limpio.csv", usecols=S, low_memory=False))
# mismas personas que el análisis RQ4: fuera las 13 sin lugar de la vía (los dados a la fuga quedan
# para la exploración y la app los excluye en la página de personas)
p = pd.read_csv(PROC / "personas_limpio.csv", usecols=P + ["ubicacion_via"], low_memory=False)
p = compacto(p[p["ubicacion_via"] != "Sin dato"].drop(columns="ubicacion_via"))
s.to_parquet(RES / "app_siniestros.parquet", compression="zstd", index=False)
p.to_parquet(RES / "app_personas.parquet", compression="zstd", index=False)

calidad = {"siniestros": json.load(open(PROC / "bitacora_limpieza.json", encoding="utf-8")),
           "personas": json.load(open(PROC / "bitacora_personas.json", encoding="utf-8"))}
with open(RES / "calidad.json", "w", encoding="utf-8") as f:
    json.dump(calidad, f, ensure_ascii=False, indent=2)
for n in ["app_siniestros.parquet", "app_personas.parquet"]:
    print(n, f"{(RES / n).stat().st_size / 1e6:.1f} MB")
