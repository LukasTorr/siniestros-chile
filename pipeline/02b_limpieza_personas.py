"""Limpieza de la base de personas involucradas (CONASET, 2020-2024) y cruce con los siniestros.

Entradas:
    data/raw/personas_conaset_2020_2024.csv           una fila por persona
    data/raw/siniestros_idaccidente_2020_2024.csv     siniestros con el mismo IdAccidente (puente)
    data/processed/siniestros_limpio.csv              base de siniestros ya limpia (02_limpieza.py)
Salidas:
    data/processed/personas_limpio.csv
    data/processed/bitacora_personas.json

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW, PROC = RAIZ / "data" / "raw", RAIZ / "data" / "processed"
bitacora: dict = {}

p = pd.read_csv(RAW / "personas_conaset_2020_2024.csv", low_memory=False)
puente = pd.read_csv(RAW / "siniestros_idaccidente_2020_2024.csv", low_memory=False)
geo = pd.read_csv(PROC / "siniestros_limpio.csv", low_memory=False)
bitacora["personas_originales"] = len(p)
bitacora["siniestros_en_puente"] = len(puente)

# ----------------------------------------------------------------------------
# 1. Registros vacíos: sin calidad, sexo, edad ni tipo de vehículo. No se pueden usar.
# ----------------------------------------------------------------------------
vacios = p["Calidad"].isna() & p["Sexo"].isna() & p["Edad"].isna()
bitacora["registros_vacios_eliminados"] = int(vacios.sum())
p = p[~vacios].copy()

# ----------------------------------------------------------------------------
# 2. Duplicados. Hay filas idénticas, pero la base no trae un identificador de
#    persona: dos pasajeros del mismo sexo, edad y resultado en un mismo siniestro
#    son legítimos. Se conservan y solo se informan.
# ----------------------------------------------------------------------------
bitacora["filas_identicas_conservadas"] = int(p.drop(columns="ObjectId").duplicated().sum())

# ----------------------------------------------------------------------------
# 3. Edad
#    999 es el código de "no se informa". También se anulan edades imposibles:
#    más de 100 años y conductores de vehículos motorizados menores de 10.
# ----------------------------------------------------------------------------
edad = p["Edad"].astype(float)
bitacora["edad_no_informada_999"] = int((edad == 999).sum())
motorizado = ~p["Categoria_CONASET"].isin(["Bicicleta", "Peatón"])
imposible = ((edad > 100) & (edad != 999)) | ((p["Calidad"] == "CONDUCTOR") & motorizado & (edad < 10))
bitacora["edad_imposible_anulada"] = int(imposible.sum())
edad = edad.where((edad != 999) & ~imposible)
p["edad"] = edad
p["edad_informada"] = edad.notna().astype(int)
p["grupo_edad"] = pd.cut(edad, bins=[-1, 14, 29, 44, 59, 200],
                         labels=["0-14", "15-29", "30-44", "45-59", "60 y más"]).astype(str)
p.loc[edad.isna(), "grupo_edad"] = "No informada"

# ----------------------------------------------------------------------------
# 4. Rol, sexo y tipo de usuario
# ----------------------------------------------------------------------------
p["rol"] = p["Calidad"].str.capitalize().replace({"Peaton": "Peatón"})
p["sexo"] = p["Sexo"].str.capitalize()
p["vehiculo"] = p["Categoria_CONASET"]
p["dado_a_la_fuga"] = ((p["vehiculo"] == "Dado a la fuga")
                       | (p["Servicio"] == "DADO A LA FUGA")).astype(int)
bitacora["dados_a_la_fuga"] = int(p["dado_a_la_fuga"].sum())

usuario = {
    "Peatón": "Peatón", "Bicicleta": "Ciclista", "Motocicleta": "Motociclista",
    "Patín motorizado": "Motociclista", "Automóvil": "Vehículo liviano",
    "Camioneta": "Vehículo liviano", "Jeep": "Vehículo liviano", "Furgón": "Vehículo liviano",
    "Camión": "Vehículo pesado", "Bus/Taxibus": "Vehículo pesado", "Minibus": "Vehículo pesado",
}
p["tipo_usuario"] = p["vehiculo"].map(usuario).fillna("Otro / desconocido")

servicio = p["Servicio"].fillna("NO APLICA")
grupos_servicio = {
    "PARTICULAR": "Particular", "TRANSPORTE PRIVADO": "Particular",
    "TAXI COLEC. URBANO": "Transporte público", "LOC. COLEC. URBANA": "Transporte público",
    "TAXI BASICO": "Transporte público", "LOC. COLEC. URBANO": "Transporte público",
    "SERV.INTERURBANO": "Transporte público", "LOC. COLEC. RURAL": "Transporte público",
    "TAXI COLEC. RURAL": "Transporte público", "RED MOVILIDAD (R.M.)": "Transporte público",
    "SERV.INTERNACIONAL": "Transporte público", "TRANSP. ESCOLAR": "Transporte público",
    "CARGA NORMAL": "Carga", "CARGA PELIGROSA": "Carga",
    "CARABINEROS": "Emergencia o fiscal", "FISCAL": "Emergencia o fiscal",
    "SALUD": "Emergencia o fiscal", "BOMBEROS": "Emergencia o fiscal",
    "DADO A LA FUGA": "Dado a la fuga", "NO APLICA": "No aplica (peatón)",
}
p["servicio"] = servicio.map(grupos_servicio).fillna("Otro")

# ----------------------------------------------------------------------------
# 5. Consecuencia para la persona (cada persona tiene un solo resultado: se verificó
#    que fallecidos + lesionado nunca suma más de 1)
# ----------------------------------------------------------------------------
assert ((p["Fallecidos"] + p["Lesionados_total"]) <= 1).all()
p["consecuencia"] = np.select(
    [p["Fallecidos"] == 1, p["Graves"] == 1, p["Menos_Graves"] == 1, p["Leves"] == 1],
    ["Fallecido", "Grave", "Menos grave", "Leve"], default="Ileso")
p["muerto_o_grave"] = ((p["Fallecidos"] == 1) | (p["Graves"] == 1)).astype(int)
bitacora["consecuencia_personas"] = p["consecuencia"].value_counts().to_dict()

# ----------------------------------------------------------------------------
# 6. Datos del siniestro desde la tabla puente (fecha, hora, comuna, zona, tipo, causa)
# ----------------------------------------------------------------------------
puente["fecha"] = pd.to_datetime(puente["Fecha"], format="%d-%m-%Y").dt.strftime("%Y-%m-%d")
puente["hm"] = puente["Hora"].astype(str).str[:5]
puente = puente.rename(columns={"IdAccidente": "Idaccidente", "COMUNA_DPA": "comuna",
                                "REGION_DPA": "region", "Hora_aprox": "hora"})
p = p.merge(puente[["Idaccidente", "fecha", "hm", "hora", "region", "comuna"]],
            on="Idaccidente", how="left", validate="many_to_one")
assert p["fecha"].notna().all()
p["zona"] = p["Zona"].str.capitalize()
p["tipo_siniestro"] = (p["Tipo__CONASET_"].str.capitalize()
                       .replace({"Colision": "Colisión", "Caida": "Caída"}))
p["causa_siniestro"] = p["Causa__CONASET_"].str.capitalize()
p["franja_horaria"] = pd.cut(p["hora"], bins=[-1, 5, 11, 17, 23],
                             labels=["Madrugada (0-5)", "Mañana (6-11)",
                                     "Tarde (12-17)", "Noche (18-23)"]).astype(str)

# ----------------------------------------------------------------------------
# 7. Enlace con la base de siniestros georreferenciada.
#    Entre 2020 y 2024 el ID de la base de siniestros es el mismo IdAccidente de la
#    base de personas (en 2025 CONASET cambió la numeración, pero personas no tiene
#    2025). Se une directo por ese número. Se verificó que la fecha, la comuna y las
#    víctimas coinciden en el 99,4% de los pares.
# ----------------------------------------------------------------------------
g = geo[geo["anio"] <= 2024]
enlace = g[["id", "fecha", "comuna", "fallecidos", "les_graves",
            "ubicacion_via", "tipo_via", "lat", "lon"]].rename(columns={"id": "Idaccidente"})
chequeo = enlace.merge(puente[["Idaccidente", "fecha", "comuna", "Fallecidos", "Graves"]],
                       on="Idaccidente", suffixes=("", "_p"))
bitacora["pct_pares_consistentes"] = round(
    ((chequeo["fecha"] == chequeo["fecha_p"]) & (chequeo["comuna"] == chequeo["comuna_p"])
     & (chequeo["fallecidos"] == chequeo["Fallecidos"])
     & (chequeo["les_graves"] == chequeo["Graves"])).mean() * 100, 1)
enlace = enlace[["Idaccidente", "ubicacion_via", "tipo_via", "lat", "lon"]]
enlace["id_siniestro_geo"] = enlace["Idaccidente"]
bitacora["siniestros_puente_enlazados"] = int(enlace["Idaccidente"].isin(puente["Idaccidente"]).sum())
bitacora["pct_siniestros_enlazados"] = round(bitacora["siniestros_puente_enlazados"] / len(puente) * 100, 1)
bitacora["comunas_sin_siniestros_georreferenciados"] = sorted(
    set(puente["comuna"]) - set(geo["comuna"]))

p = p.merge(enlace, on="Idaccidente", how="left")
p["ubicacion_via"] = p["ubicacion_via"].fillna("Sin enlace")
p["tipo_via"] = p["tipo_via"].fillna("Sin enlace")
bitacora["pct_personas_enlazadas"] = round(p["id_siniestro_geo"].notna().mean() * 100, 1)

# ----------------------------------------------------------------------------
# 8. Salida
# ----------------------------------------------------------------------------
final = p[[
    "Idaccidente", "id_siniestro_geo", "Año", "fecha", "hora", "franja_horaria",
    "region", "comuna", "zona", "tipo_via", "ubicacion_via", "lat", "lon",
    "tipo_siniestro", "causa_siniestro",
    "rol", "sexo", "edad", "edad_informada", "grupo_edad",
    "vehiculo", "tipo_usuario", "servicio", "dado_a_la_fuga",
    "consecuencia", "muerto_o_grave",
]].rename(columns={"Idaccidente": "id_accidente", "Año": "anio"})
final.to_csv(PROC / "personas_limpio.csv", index=False, encoding="utf-8")

bitacora["personas_finales"] = len(final)
bitacora["columnas_finales"] = final.shape[1]
(PROC / "bitacora_personas.json").write_text(
    json.dumps(bitacora, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
print(json.dumps(bitacora, ensure_ascii=False, indent=2, default=int))
