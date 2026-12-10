"""App de visualización interactiva de los resultados de minería de datos.

Ejecutar desde la carpeta del repositorio:
    streamlit run app.py

Autores: Lukas Torres y Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá (2026).
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import streamlit as st

RES = Path(__file__).resolve().parent / "resultados"
NARANJO, AZUL = "#dd6b20", "#2b6cb0"
st.set_page_config(page_title="Siniestros de tránsito en Chile", page_icon="🚦", layout="wide")


@st.cache_data
def cargar():
    reglas = pd.read_csv(RES / "reglas.csv")
    test = pd.read_csv(RES / "clasificacion_test.csv")
    com = pd.read_csv(RES / "comunas_clusters.csv")
    met = json.load(open(RES / "clasificacion_metricas.json", encoding="utf-8"))
    return reglas, test, com, met


@st.cache_resource
def modelo():
    m = joblib.load(RES / "modelo_gb.joblib")
    return m["modelo"], m["columnas"], shap.TreeExplainer(m["modelo"])


@st.cache_resource  # se comparte sin copiar: las tablas solo se leen, nunca se modifican
def cargar_bases():
    s = pd.read_parquet(RES / "app_siniestros.parquet")
    p = pd.read_parquet(RES / "app_personas.parquet")
    for df in (s, p):  # las columnas categóricas se pasan a texto para filtrar sin sorpresas
        for c in df.select_dtypes("category"):
            df[c] = df[c].astype("string[pyarrow]")
    return s, p


def leer(nombre):
    """Lee un resultado opcional; devuelve None si el script que lo genera no se ha ejecutado."""
    ruta = RES / nombre
    if not ruta.exists():
        return None
    return json.load(open(ruta, encoding="utf-8")) if ruta.suffix == ".json" else pd.read_csv(ruta)


def pct(v, dec=0):
    return f"{v * 100:.{dec}f}%".replace(".", ",")


def miles(v):
    return f"{v:,.0f}".replace(",", ".")


reglas, test, com, met = cargar()
BASE = met["tasa_base_grave"]

st.sidebar.title("🚦 Siniestros de tránsito")
PAGINAS = ["Inicio", "Exploración de los datos", "Condiciones de riesgo (reglas)",
           "Predicción de gravedad (clasificación)", "Personas: quién termina grave",
           "Tipos de comunas (clustering)", "Gravedad por comuna (regresión)", "Conclusiones"]
# ?p=exploracion | reglas | clasificacion | personas | clustering | regresion | conclusiones
CLAVES = ["inicio", "exploracion", "reglas", "clasificacion", "personas", "clustering", "regresion", "conclusiones"]
atajo = CLAVES.index(st.query_params.get("p", "inicio")) if st.query_params.get("p", "inicio") in CLAVES else 0
pagina = st.sidebar.radio("Ir a", PAGINAS, index=atajo)
st.sidebar.caption("Datos: CONASET, siniestros 2020–2025 y personas 2020–2024 (partes de Carabineros). "
                   "Los resultados muestran asociaciones, no causas.")
st.sidebar.caption("Lukas Torres · Cristian Gutiérrez · Minería de Datos, Universidad de Tarapacá")

# =============================================================================
if pagina == "Inicio":
    st.title("¿Qué hace que un siniestro de tránsito termine en muerte?")
    st.write("Entre 2020 y 2025 Carabineros registró 435 mil siniestros de tránsito en Chile. Murieron 8.829 "
             "personas y casi 42 mil quedaron con lesiones graves. Esta aplicación muestra, en lenguaje simple, "
             "lo que encontraron distintas técnicas de minería de datos al buscar **qué condiciones hacen que un "
             "siniestro termine en muerte o lesiones graves**.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Siniestros analizados", "435.407")
    c2.metric("Personas involucradas", "769.109")
    c3.metric("Terminan graves o fatales", pct(BASE))
    c4.metric("Comunas agrupadas", f"{len(com)}")

    st.subheader("El problema")
    st.write("La mayoría de los siniestros solo deja daños materiales, pero uno de cada diez termina con un "
             "fallecido o un lesionado grave, y ese 10% no se reparte de forma pareja: la zona rural tiene el 22% "
             "de los siniestros y el 64% de los muertos; los peatones son el 4% de los involucrados y el 26% de los "
             "fallecidos. Las estadísticas oficiales muestran cada factor por separado. Aquí buscamos qué pasa "
             "cuando se **combinan**, que es lo que sirve para decidir dónde fiscalizar o qué tramos intervenir.")

    st.subheader("Las preguntas que responde")
    st.markdown("""
| | Pregunta | Dónde verla |
|---|---|---|
| RQ1 | ¿Qué combinaciones de condiciones (hora, día, zona, lugar, tipo y causa) se asocian con siniestros graves o fatales? | Condiciones de riesgo |
| RQ2 | ¿Qué tan bien pueden distintos algoritmos anticipar si un siniestro será grave, con lo que se sabe al momento? | Predicción de gravedad |
| RQ3 | ¿Qué perfiles de comunas se distinguen según el volumen, la gravedad y el tipo de sus siniestros? | Tipos de comunas · Gravedad por comuna |
| RQ4 | ¿Qué características de las personas (edad, sexo, rol, vehículo) se asocian con morir o quedar grave, y cómo cambian según las condiciones? | Personas |
""")
    st.subheader("Objetivo")
    st.write("Descubrir los factores, patrones y perfiles asociados a la gravedad de los siniestros de tránsito en "
             "Chile entre 2020 y 2025, aplicando minería de datos a los registros de CONASET, y ponerlos a "
             "disposición de la ciudadanía en esta aplicación.")
    st.subheader("Fuentes de datos")
    st.markdown("""
| Base | Unidad | Periodo | Registros tras la limpieza |
|---|---|---|---|
| Siniestros individuales (CONASET) | Siniestro | 2020–2025 | 435.407 |
| Personas y vehículos involucrados (CONASET) | Persona | 2020–2024 | 769.109 |

Ambas vienen de los partes de Carabineros y se publican en el portal de datos abiertos de CONASET
([mapas-conaset.opendata.arcgis.com](https://mapas-conaset.opendata.arcgis.com/)). CONASET advierte que la información es
referencial. Solo se cuentan los fallecidos dentro de las 48 horas posteriores al siniestro.
""")
    st.info("**Cómo leer los porcentajes:** «grave o fatal» significa que el siniestro dejó al menos una persona "
            "fallecida o con lesiones graves. En promedio, uno de cada diez siniestros lo es. Todos los resultados "
            "son asociaciones: muestran qué condiciones van juntas, no prueban que una cause la otra.")

# =============================================================================
elif pagina == "Exploración de los datos":
    st.title("¿Cómo son los datos?")
    st.write("Antes de aplicar cualquier técnica conviene mirar los datos. Use los filtros para explorar "
             "un subconjunto: todos los gráficos y cifras de esta página se recalculan.")
    s_all, p_all = cargar_bases()
    f1, f2, f3 = st.columns(3)
    anios = f1.multiselect("Año", sorted(s_all["anio"].unique()), placeholder="Todos")
    regiones = f2.multiselect("Región", sorted(s_all["region"].unique()), placeholder="Todas")
    zonas = f3.multiselect("Zona", ["Urbana", "Rural"], placeholder="Ambas")

    def filtrar(df):
        m = pd.Series(True, index=df.index)
        if anios:
            m &= df["anio"].isin(anios)
        if regiones:
            m &= df["region"].isin(regiones)
        if zonas:
            m &= df["zona"].isin(zonas)
        return df[m]

    s, p = filtrar(s_all), filtrar(p_all)
    if s.empty:
        st.warning("No hay siniestros con esos filtros.")
        st.stop()
    tab_s, tab_p, tab_c = st.tabs(["Siniestros", "Personas involucradas", "Calidad de los datos"])

    with tab_s:
        c = st.columns(4)
        c[0].metric("Siniestros", miles(len(s)))
        c[1].metric("Fallecidos", miles(s["fallecidos"].sum()))
        c[2].metric("Lesionados graves", miles(s["les_graves"].sum()))
        c[3].metric("% grave o fatal", pct(s["grave_o_fatal"].mean(), 1))

        st.subheader("Distribución de la clase que se quiere predecir")
        orden_g = ["Sin lesionados", "Leve", "Menos grave", "Grave", "Fatal"]
        g = s["gravedad"].value_counts().reindex(orden_g).fillna(0).reset_index()
        g.columns = ["gravedad", "siniestros"]
        fig = px.bar(g, x="gravedad", y="siniestros", color="gravedad", text=g["siniestros"].map(miles),
                     color_discrete_sequence=["#cbd5e0", "#90cdf4", "#f6ad55", "#dd6b20", "#c53030"],
                     labels={"gravedad": "Peor consecuencia del siniestro", "siniestros": "Siniestros"})
        fig.update_layout(showlegend=False, height=330)
        st.plotly_chart(fig, width="stretch")
        st.caption("Las dos barras de la derecha forman la clase «grave o fatal». Es una clase minoritaria, "
                   "por eso los modelos se evalúan con métricas que no se dejan engañar por el desbalance.")

        st.subheader("¿Cuándo y dónde son más graves?")
        var = st.selectbox("Ver el % grave o fatal según...",
                           ["hora", "dia_semana", "mes_num", "anio", "tipo", "ubicacion_via", "causa", "zona",
                            "region"],
                           format_func=lambda v: {"hora": "Hora del día", "dia_semana": "Día de la semana",
                                                  "mes_num": "Mes", "anio": "Año", "tipo": "Tipo de siniestro",
                                                  "ubicacion_via": "Lugar de la vía", "causa": "Causa",
                                                  "zona": "Zona", "region": "Región"}[v])
        r = s.groupby(var).agg(siniestros=("grave_o_fatal", "size"), pct=("grave_o_fatal", "mean")).reset_index()
        if var == "dia_semana":
            dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
            r[var] = pd.Categorical(r[var], dias, ordered=True)
            r = r.sort_values(var)
        elif var in ("hora", "mes_num", "anio"):
            r = r.sort_values(var)
        else:
            r = r.sort_values("pct")
        horizontal = var in ("tipo", "ubicacion_via", "causa", "region")
        fig = make_subplots(specs=[[{"secondary_y": True}]]) if not horizontal else None
        if horizontal:
            fig = px.bar(r, y=var, x="pct", orientation="h", hover_data={"siniestros": ":,"},
                         labels={"pct": "% grave o fatal", var: ""})
            fig.update_traces(marker_color=AZUL)
            fig.add_vline(x=s["grave_o_fatal"].mean(), line_dash="dash", line_color=NARANJO,
                          annotation_text="promedio")
            fig.update_layout(xaxis_tickformat=".0%", height=max(330, 26 * len(r)))
        else:
            fig.add_bar(x=r[var].astype(str), y=r["siniestros"], name="Siniestros", marker_color="#cbd5e0")
            fig.add_scatter(x=r[var].astype(str), y=r["pct"], name="% grave o fatal", mode="lines+markers",
                            line=dict(color=NARANJO, width=3), secondary_y=True)
            fig.update_yaxes(title_text="Siniestros", secondary_y=False)
            fig.update_yaxes(title_text="% grave o fatal", tickformat=".0%", secondary_y=True)
            fig.update_layout(height=360, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        st.subheader("Hora y día combinados")
        h = s.pivot_table(index="dia_semana", columns="hora", values="grave_o_fatal", aggfunc="mean")
        h = h.reindex(["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"])
        fig = px.imshow(h, color_continuous_scale="OrRd", aspect="auto",
                        labels={"x": "Hora", "y": "", "color": "% grave"})
        fig.update_layout(height=330, coloraxis_colorbar_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Cada celda es el % de siniestros graves o fatales en ese día y hora. La madrugada del fin "
                   "de semana concentra los colores más oscuros.")

        st.subheader("Relación entre atributos")
        st.write("Asociación entre pares de atributos medida con la V de Cramér (0 = independientes, "
                 "1 = uno determina al otro). Sirve para ver qué variables cuentan la misma historia.")
        cols_v = ["grave_o_fatal", "zona", "tipo_via", "franja_horaria", "tipo", "ubicacion_via", "causa",
                  "atropello", "motocicleta", "bicicleta", "fin_de_semana"]
        muestra = s[cols_v].sample(min(len(s), 60_000), random_state=42)

        def cramer(a, b):
            t = pd.crosstab(a, b).values
            if min(t.shape) < 2:
                return 0.0
            n = t.sum()
            esp = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
            chi2 = ((t - esp) ** 2 / esp).sum()
            return float(np.sqrt(chi2 / n / (min(t.shape) - 1)))

        v = pd.DataFrame([[cramer(muestra[a], muestra[b]) for b in cols_v] for a in cols_v],
                         index=cols_v, columns=cols_v)
        fig = px.imshow(v.round(2), text_auto=True, color_continuous_scale="Blues", zmin=0, zmax=1)
        fig.update_layout(height=520, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Calculado sobre una muestra aleatoria de hasta 60 mil siniestros. Atropello y tipo de "
                   "siniestro están casi perfectamente asociados porque describen lo mismo; zona y tipo de vía "
                   "también, aunque no coinciden en un 5% de los casos.")

    with tab_p:
        c = st.columns(4)
        c[0].metric("Personas", miles(len(p)))
        c[1].metric("Fallecidas", miles((p["consecuencia"] == "Fallecido").sum()))
        sin_fuga = p[p["dado_a_la_fuga"] == 0]
        c[2].metric("% muerto o grave", pct(sin_fuga["muerto_o_grave"].mean(), 1),
                    help="Sin contar a los conductores que se dieron a la fuga, cuyo estado se desconoce.")
        c[3].metric("Edad no informada", pct(p["edad"].isna().mean(), 1))
        var = st.selectbox("Ver el % muerto o grave según...",
                           ["tipo_usuario", "rol", "grupo_edad", "sexo", "servicio", "tipo_siniestro"],
                           format_func=lambda v: {"tipo_usuario": "Tipo de usuario", "rol": "Rol",
                                                  "grupo_edad": "Grupo de edad", "sexo": "Sexo",
                                                  "servicio": "Servicio del vehículo",
                                                  "tipo_siniestro": "Tipo de siniestro"}[v])
        r = sin_fuga.groupby(var).agg(personas=("muerto_o_grave", "size"),
                                      pct=("muerto_o_grave", "mean")).reset_index().sort_values("pct")
        fig = px.bar(r, y=var, x="pct", orientation="h", hover_data={"personas": ":,"},
                     text=r["pct"].map(lambda v: pct(v, 1)), labels={"pct": "% muerto o grave", var: ""})
        fig.update_traces(marker_color=NARANJO)
        fig.update_layout(xaxis_tickformat=".0%", height=max(300, 45 * len(r)))
        st.plotly_chart(fig, width="stretch")
        st.subheader("Edad de las personas involucradas")
        # se agrupa antes de graficar: así el gráfico no carga cientos de miles de puntos
        h = (p.dropna(subset=["edad"]).assign(edad=lambda d: (d["edad"] // 2 * 2).astype(int))
             .groupby(["edad", "rol"], observed=True).size().reset_index(name="personas"))
        fig = px.bar(h, x="edad", y="personas", color="rol",
                     color_discrete_sequence=["#2b6cb0", "#38a169", "#dd6b20"],
                     labels={"edad": "Edad", "personas": "Personas", "rol": ""})
        fig.update_layout(height=330, bargap=0.05)
        st.plotly_chart(fig, width="stretch")
        st.caption("La edad falta en el 11,5% de los registros, casi siempre de conductores ilesos. "
                   "No se imputó: esa falta no es al azar.")

    with tab_c:
        cal = leer("calidad.json")
        st.write("Problemas encontrados en las bases originales y qué se hizo con cada uno. "
                 "El detalle completo y su justificación están en el informe.")
        st.dataframe(pd.DataFrame([
            ["Siniestros", "Registros duplicados (mismo siniestro ingresado dos veces)",
             miles(cal["siniestros"]["duplicados_logicos_eliminados"]), "Eliminados"],
            ["Siniestros", "Columnas de dirección casi vacías (hasta 81%)", "6 columnas", "Eliminadas: el lugar ya está en las coordenadas"],
            ["Siniestros", "Lugar de la vía con 207 valores desordenados", "207 → 9", "Normalizado y agrupado"],
            ["Siniestros", "Horas anotadas «en punto»", f"{cal['siniestros']['pct_horas_en_punto']}%".replace(".", ","),
             "Marcadas; se trabaja con hora entera y franjas"],
            ["Siniestros", "Coordenadas a más de 100 km de su comuna", miles(cal["siniestros"]["coordenadas_dudosas"]),
             "Coordenada anulada; el registro se conserva"],
            ["Personas", "Registros completamente vacíos", miles(cal["personas"]["registros_vacios_eliminados"]), "Eliminados"],
            ["Personas", "Edad no informada (código 999)", miles(cal["personas"]["edad_no_informada_999"]),
             "Vacía, sin imputar; categoría «No informada»"],
            ["Personas", "Conductores dados a la fuga", miles(cal["personas"]["dados_a_la_fuga"]),
             "Marcados y excluidos de los modelos"],
            ["Personas", "Filas idénticas", miles(cal["personas"]["filas_identicas_conservadas"]),
             "Conservadas: son personas distintas"],
        ], columns=["Base", "Problema", "Magnitud", "Decisión"]), width="stretch", hide_index=True)
        st.subheader("Valores faltantes en la base limpia")
        nul = pd.concat([s_all.isna().mean().rename("Siniestros"), p_all.isna().mean().rename("Personas")], axis=1)
        nul = nul[(nul.fillna(0) > 0).any(axis=1)]
        st.dataframe((nul * 100).round(1).fillna("—").astype(str).replace(r"^(\d.*)$", r"\1%", regex=True),
                     width="stretch")
        st.caption("Fuera de la edad, las bases limpias no tienen faltantes en las variables que usan los modelos.")

# =============================================================================
elif pagina == "Condiciones de riesgo (reglas)":
    st.title("¿Qué combinaciones de condiciones hacen más grave un siniestro?")
    st.write(f"Cada fila dice: **si se dan estas condiciones**, el siniestro termina grave o fatal en "
             f"cierto porcentaje de los casos. Como referencia, el promedio nacional es **{BASE:.0%}**.")
    c1, c2, c3 = st.columns(3)
    min_veces = c1.slider("Mostrar solo si el riesgo es al menos ... veces el promedio", 1.0, 7.0, 2.0, 0.5)
    min_casos = c2.slider("Casos mínimos que respaldan la regla", 800, 5000, 1000, 100)
    ocultar = c3.checkbox("Ocultar reglas obvias (imprudencia del peatón)", value=True,
                          help="«Imprudencia del peatón» implica un atropello, así que esas reglas no aportan información nueva.")
    items = sorted({i for a in reglas["antecedente"] for i in a.split(" + ")})
    contiene = st.multiselect("Que incluya estas condiciones (opcional)", items)

    f = reglas[(reglas["lift"] >= min_veces) & (reglas["casos"] >= min_casos)]
    if ocultar:
        f = f[~f["antecedente"].str.contains("peatón")]
    for it in contiene:
        f = f[f["antecedente"].str.split(" + ", regex=False).apply(lambda s: it in s)]
    f = f.sort_values("lift", ascending=False)
    st.caption(f"{len(f)} reglas cumplen los filtros.")

    tabla = pd.DataFrame({
        "Si ocurre...": f["antecedente"].str.replace(" + ", " · ", regex=False),
        "...es grave o fatal en": (f["confianza"] * 100).round(0).astype(int).astype(str) + "%",
        "Veces el promedio": f["lift"].round(1),
        "Siniestros que la respaldan": f["casos"],
    })
    st.dataframe(tabla, width="stretch", hide_index=True, height=360)

    if len(f):
        fig = px.bar(f.head(15).iloc[::-1], x="confianza", y="antecedente", orientation="h",
                     text=f.head(15).iloc[::-1]["lift"].map(lambda v: f"×{v:.1f}"),
                     labels={"confianza": "% grave o fatal", "antecedente": ""})
        fig.update_traces(marker_color=AZUL)
        fig.add_vline(x=BASE, line_dash="dash", line_color=NARANJO, annotation_text="promedio")
        fig.update_layout(xaxis_tickformat=".0%", height=520)
        st.plotly_chart(fig, width="stretch")

    sel, r1 = leer("rq1_seleccion.csv"), leer("rq1_resumen.json")
    if sel is not None:
        st.subheader("Lo esencial: las reglas que aportan información nueva")
        st.write("Muchas reglas repiten lo mismo con una condición extra que no cambia nada. Aquí quedan solo las "
                 "que superan al menos en un 10% a todas sus versiones más cortas, sin las obvias "
                 f"(«imprudencia del peatón»). De {r1['seleccion']['reglas_lift_mayor_1']} reglas quedan "
                 f"**{r1['seleccion']['y_no_triviales']}**.")
        st.dataframe(pd.DataFrame({
            "Si ocurre...": sel["antecedente"].str.replace(" + ", " · ", regex=False),
            "...es grave o fatal en": sel["confianza"].map(lambda v: pct(v)),
            "Veces el promedio": sel["lift"].round(1),
            "Siniestros que la respaldan": sel["casos"]}), width="stretch", hide_index=True, height=300)
        with st.expander("¿Cómo sabemos que estas reglas son confiables?"):
            e = r1["estabilidad"]
            st.markdown(f"""
- **Umbrales:** una regla necesita al menos un 0,2% de los siniestros (unos 870 casos) para aparecer. Con 0,1% aparecen
  muchas reglas sobre muy pocos casos; con 1% solo sobreviven las combinaciones obvias.
- **Estabilidad en el tiempo:** minamos las reglas por separado en 2020–2022 y en 2023–2025. Aparecen {e['reglas_en_ambos']}
  reglas en ambos periodos, y el orden de su riesgo es prácticamente el mismo (correlación de Spearman
  {e['spearman_lift']:.2f}). De las 50 reglas más fuertes del primer periodo, {e['top50_p1_con_lift_1_5_en_p2']} siguen
  siendo al menos 1,5 veces el promedio en el segundo. Los patrones no son una casualidad de un año en particular.
""".replace("0.99", "0,99"))
            sens = leer("rq1_sensibilidad.csv")
            if sens is not None:
                tb = sens.pivot(index="casos_min", columns="lift_min", values="reglas")
                tb.columns = [f"lift ≥ {c:g}".replace(".", ",") for c in tb.columns]
                tb.index.name = "Casos mínimos"
                st.write("Cantidad de reglas según los umbrales:")
                st.dataframe(tb, width="stretch")

# =============================================================================
elif pagina == "Predicción de gravedad (clasificación)":
    st.title("¿Se puede anticipar si un siniestro será grave?")
    st.write("Un modelo (gradient boosting) estima, para cada siniestro, la probabilidad de que termine "
             "grave o fatal, usando solo lo que se sabe al momento: lugar, hora, tipo y vehículos involucrados. "
             "Se evaluó con 87 mil siniestros que no vio durante el entrenamiento.")

    prueba2, curvas2, res2 = leer("rq2_prueba.csv"), leer("rq2_curvas.csv"), leer("rq2_resumen.json")
    if prueba2 is not None:
        with st.expander("**¿Por qué este modelo? Comparación de cinco algoritmos**", expanded=False):
            st.write("Probamos cinco algoritmos con los mismos datos, la misma partición y el mismo trato del "
                     "desbalance. Los parámetros de cada uno se ajustaron con validación cruzada sobre el "
                     "entrenamiento, y la prueba se usó una sola vez al final.")
            t = prueba2[prueba2["umbral"] == "0,5"].sort_values("auc_pr", ascending=False)
            st.dataframe(pd.DataFrame({
                "Algoritmo": t["modelo"],
                "AUC-PR (IC 95%)": [f"{a:.3f} ({b:.3f}–{c:.3f})".replace(".", ",") for a, b, c in
                                    zip(t.auc_pr, t.auc_pr_ic_inf, t.auc_pr_ic_sup)],
                "AUC-ROC": t["auc_roc"].round(3), "Graves detectados (recall)": t["recall"].map(pct),
                "Alertas correctas (precisión)": t["precision"].map(pct)}), width="stretch", hide_index=True)
            st.caption("AUC-PR resume qué tan bien el modelo ordena los siniestros graves por sobre los demás. Un "
                       f"modelo al azar obtendría {pct(BASE, 0)} (la proporción de graves), uno perfecto 1. Se usa en "
                       "vez de la exactitud porque con clases desbalanceadas un modelo que dice siempre «no grave» "
                       "acertaría el 90% sin servir para nada.")
            cu = st.radio("Curva", ["Precisión-recall", "ROC"], horizontal=True)
            c = curvas2[curvas2["curva"] == ("PR" if cu == "Precisión-recall" else "ROC")]
            fig = px.line(c, x="x", y="y", color="modelo",
                          labels={"x": "Recall" if cu == "Precisión-recall" else "Falsos positivos",
                                  "y": "Precisión" if cu == "Precisión-recall" else "Recall", "modelo": ""})
            fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
            if res2:
                tm = res2["temporal_hgb"]
                st.write(f"**Prueba en el futuro:** entrenado solo con 2020–2023 y probado en 2024–2025, el modelo "
                         f"logra un AUC-PR de {tm['auc_pr']:.3f} y detecta el {pct(tm['recall'])} de los graves: "
                         "rinde igual con años que no vio.".replace(".", ",", 1))

    umbral = st.slider("Marcar como grave si la probabilidad supera...", 0.1, 0.9, 0.5, 0.05,
                       help="Un umbral bajo detecta más siniestros graves, pero da más falsas alarmas.")
    pred = np.where(test["probabilidad"] >= umbral, "Grave o fatal", "No grave")
    real = test["real"]
    vp = int(((pred == "Grave o fatal") & (real == "Grave o fatal")).sum())
    fn = int(((pred == "No grave") & (real == "Grave o fatal")).sum())
    fp = int(((pred == "Grave o fatal") & (real == "No grave")).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Graves detectados", f"{vp / (vp + fn):.0%}", help="Recall")
    c2.metric("Alertas que eran graves", f"{vp / max(vp + fp, 1):.0%}", help="Precisión")
    c3.metric("Graves que se le escaparon", f"{fn:,}".replace(",", "."))

    m = pd.crosstab(pd.Series(real, name="Real"), pd.Series(pred, name="Predicho"))
    m = m.reindex(index=["No grave", "Grave o fatal"], columns=["No grave", "Grave o fatal"], fill_value=0)
    fig = px.imshow(m, color_continuous_scale="Blues",
                    labels={"x": "Lo que predijo el modelo", "y": "Lo que realmente pasó", "color": "casos"})
    fig.update_traces(text=m.map(lambda v: f"{v:,}".replace(",", ".")).values, texttemplate="%{text}",
                      textfont_size=18)
    fig.update_layout(height=360, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Explorar casos")
    tipo_caso = st.radio("Ver", ["Errores: graves no detectados", "Errores: falsas alarmas",
                                 "Aciertos: graves detectados", "Todos los graves reales"], horizontal=True)
    filtro = {"Errores: graves no detectados": (real == "Grave o fatal") & (pred == "No grave"),
              "Errores: falsas alarmas": (real == "No grave") & (pred == "Grave o fatal"),
              "Aciertos: graves detectados": (real == "Grave o fatal") & (pred == "Grave o fatal"),
              "Todos los graves reales": real == "Grave o fatal"}[tipo_caso]
    casos = test[filtro].copy()
    reg = st.selectbox("Región", ["Todas"] + sorted(casos["region"].unique()))
    if reg != "Todas":
        casos = casos[casos["region"] == reg]
    vista = casos[["id", "fecha", "hora", "comuna", "zona", "tipo", "ubicacion_via", "motocicleta",
                   "probabilidad", "real"]].sort_values("probabilidad", ascending=False)
    st.dataframe(vista.head(300), width="stretch", hide_index=True, height=280)

    st.subheader("¿Por qué el modelo decidió eso?")
    if len(vista):
        elegido = st.selectbox("Elija un siniestro por su ID", vista["id"].head(300))
        fila = test[test["id"] == elegido].iloc[0]
        gb, columnas, expl = modelo()
        cat = ["zona", "tipo_via", "franja_horaria", "dia_semana", "tipo", "ubicacion_via", "region"]
        num = ["hora", "mes_num", "fin_de_semana", "atropello", "bicicleta", "motocicleta"]
        x = pd.get_dummies(fila[cat].to_frame().T, dtype=np.uint8).join(
            fila[num].to_frame().T.astype(float)).reindex(columns=columnas, fill_value=0)
        sv = expl.shap_values(x)[0]
        aporte = pd.Series(sv, index=columnas)
        aporte = aporte[x.iloc[0].values != 0].sort_values(key=abs, ascending=False).head(8)[::-1]
        prefijos = {"tipo_via_": "Vía: ", "tipo_": "Tipo: ", "zona_": "Zona: ", "ubicacion_via_": "Lugar: ",
                    "franja_horaria_": "Franja: ", "dia_semana_": "Día: ", "region_": "Región: "}
        simples = {"hora": f"Hora: {int(fila['hora'])}", "mes_num": f"Mes: {int(fila['mes_num'])}",
                   "motocicleta": "Hay una moto", "bicicleta": "Hay una bicicleta",
                   "atropello": "Es atropello", "fin_de_semana": "Fin de semana"}

        def legible(c):
            if c in simples:
                return simples[c]
            for p, t in prefijos.items():
                if c.startswith(p):
                    return t + c[len(p):]
            return c
        aporte.index = [legible(c) for c in aporte.index]
        fig = go.Figure(go.Bar(x=aporte.values, y=aporte.index, orientation="h",
                               marker_color=[NARANJO if v > 0 else AZUL for v in aporte.values]))
        fig.update_layout(height=380, xaxis_title="← baja el riesgo · sube el riesgo →",
                          title=f"Probabilidad estimada: {fila['probabilidad']:.0%} · resultado real: {fila['real']}")
        st.plotly_chart(fig, width="stretch")
        st.caption("Barras naranjas: características que hicieron que el modelo viera este siniestro como más "
                   "grave. Azules: las que bajaron su estimación. Calculado con SHAP.")

elif pagina == "Gravedad por comuna (regresión)":
    reg = json.load(open(RES / "regresion_modelo.json", encoding="utf-8"))
    rc = pd.read_csv(RES / "regresion_comunas.csv")
    VARS = reg["variables"]
    st.title("¿Qué hace que en algunas comunas los siniestros sean más graves?")
    st.write("Una **regresión lineal** estima el % de siniestros graves o fatales de cada comuna a partir de "
             "cinco características de sus siniestros. Sirve para ver **cuánto pesa cada una** y qué comunas "
             "tienen más gravedad de la que se esperaría por su perfil.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Comunas analizadas", reg["n_comunas"])
    c2.metric("Diferencias que explica el modelo", f"{reg['r2_validacion_cruzada']:.0%}",
              help="R² en validación cruzada: qué parte de las diferencias entre comunas explica el modelo. "
                   "El resto depende de factores que no están en los datos.")
    c3.metric("Error típico", f"± {reg['mae_validacion_cruzada'] * 100:.1f} pts".replace(".", ","),
              help="Error absoluto medio en validación cruzada, en puntos porcentuales.")

    st.subheader("1. Una característica a la vez")
    var = st.selectbox("Comparar el % grave o fatal con...", list(VARS), format_func=lambda v: VARS[v])
    a, b = np.polyfit(rc[var], rc["pct_grave"], 1)[::-1]
    resaltar = st.multiselect("Resaltar comunas", sorted(rc["comuna"]), max_selections=5)
    fig = px.scatter(rc, x=var, y="pct_grave", size="siniestros", size_max=22, hover_name="comuna",
                     color=np.where(rc["comuna"].isin(resaltar), "Seleccionada", "Comuna"),
                     color_discrete_map={"Comuna": "#90cdf4", "Seleccionada": NARANJO},
                     hover_data={"region": True, "siniestros": True},
                     labels={var: f"% {VARS[var].lower()}", "pct_grave": "% grave o fatal", "color": ""})
    xs = np.linspace(rc[var].min(), rc[var].max(), 50)
    fig.add_scatter(x=xs, y=a + b * xs, mode="lines", line=dict(color="#1a202c", width=3), name="Tendencia")
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=440, legend_title="")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Tendencia: cada 10 puntos más de «{VARS[var].lower()}», el % grave o fatal cambia "
               f"{b * 10:+.1f} puntos. Cada punto es una comuna; el tamaño indica cuántos siniestros tiene.".replace(".", ",", 1))

    st.subheader("2. Todas juntas: ¿cuánto pesa cada una?")
    sd = pd.Series(reg["desviaciones"])
    ef = (pd.Series(reg["coeficientes"]) * sd * 100).rename(
        index={v: f"{VARS[v]} (±{sd[v] * 100:.0f} pts)" for v in VARS}).sort_values()
    fig = go.Figure(go.Bar(x=ef.values, y=ef.index, orientation="h", marker_color=NARANJO,
                           text=[f"+{v:.1f} pts".replace(".", ",") for v in ef.values], textposition="outside"))
    fig.update_layout(height=320, xaxis_title="Cambio en el % grave o fatal si la comuna estuviera una diferencia "
                                              "típica por encima del promedio en...",
                      xaxis_range=[0, ef.max() * 1.3])
    st.plotly_chart(fig, width="stretch")
    st.caption("Cada barra muestra el efecto de esa característica manteniendo las demás iguales. Entre paréntesis, "
               "cuánto suele variar entre comunas (por ejemplo, la ruralidad varía ±29 puntos y la noche solo ±4). "
               "Comparar «10 puntos más» de cada una sería engañoso, porque 10 puntos más de noche es un cambio "
               "que casi ninguna comuna tiene.")

    st.subheader("3. Simulador")
    st.write("Elija una comuna y mueva las características para ver cuánto cambiaría su gravedad estimada.")
    base_com = st.selectbox("Comuna de partida", sorted(rc["comuna"]),
                            index=sorted(rc["comuna"]).index("Arica") if "Arica" in set(rc["comuna"]) else 0)
    fila = rc[rc["comuna"] == base_com].iloc[0]
    cols = st.columns(len(VARS))
    valores = {v: cols[i].slider(VARS[v], 0, 100, int(round(fila[v] * 100)), key=f"sim_{v}") / 100
               for i, v in enumerate(VARS)}
    # el perfil actual se calcula con los mismos valores redondeados que muestran los deslizadores
    est_orig = reg["intercepto"] + sum(reg["coeficientes"][v] * round(fila[v] * 100) / 100 for v in VARS)
    est_nuevo = reg["intercepto"] + sum(reg["coeficientes"][v] * valores[v] for v in VARS)
    d1, d2, d3 = st.columns(3)
    d1.metric("% grave real de la comuna", f"{fila['pct_grave']:.1%}".replace(".", ","))
    d2.metric("Estimado con su perfil actual", f"{est_orig:.1%}".replace(".", ","))
    d3.metric("Estimado con los cambios", f"{est_nuevo:.1%}".replace(".", ","),
              (f"{(est_nuevo - est_orig) * 100:+.1f} pts".replace(".", ",") if abs(est_nuevo - est_orig) >= 0.0005 else None), delta_color="inverse")
    st.caption("Es una estimación de un modelo simple: indica asociaciones, no garantiza que cambiar una "
               "característica cambie la gravedad.")

    st.subheader("4. Comunas más graves de lo esperado")
    st.write("Diferencia entre la gravedad real y la que el modelo esperaba por su perfil. Las de arriba "
             "merecen una revisión: algo que el modelo no ve las hace más graves.")
    minimo = st.slider("Solo comunas con al menos ... siniestros", 100, 3000, 500, 100,
                       help="En comunas con pocos siniestros el porcentaje varía mucho por azar.")
    tabla = rc[rc["siniestros"] >= minimo].sort_values("residuo", ascending=False).head(15)
    st.dataframe(pd.DataFrame({
        "Comuna": tabla["comuna"], "Región": tabla["region"], "Siniestros": tabla["siniestros"],
        "% grave real": (tabla["pct_grave"] * 100).round(1), "% esperado": (tabla["predicho"] * 100).round(1),
        "Diferencia (pts)": (tabla["residuo"] * 100).round(1)}),
        width="stretch", hide_index=True, height=300)

# =============================================================================
elif pagina == "Tipos de comunas (clustering)":
    st.title("¿Qué tipos de comunas hay según sus siniestros?")
    st.write("Agrupamos 300 comunas con al menos 100 siniestros según seis características de sus "
             "siniestros y la cantidad total que registran. "
             "Elija un grupo para ver qué lo distingue.")
    grupos = ["Urbanas de alto volumen", "Intermedias con más atropellos",
              "Rurales con más siniestros de noche", "Rurales con curvas (las más letales)"]
    colores = dict(zip(grupos, ["#2b6cb0", "#38a169", "#dd6b20", "#c53030"]))
    g = st.selectbox("Grupo", grupos, index=3)
    sel = com[com["nombre_grupo"] == g]
    prom = com[["pct_grave", "pct_rural", "pct_noche", "pct_atropello", "pct_moto", "pct_curva"]].mean()
    c = st.columns(4)
    c[0].metric("Comunas", len(sel))
    c[1].metric("% grave o fatal", f"{sel.pct_grave.mean():.1%}",
                f"{(sel.pct_grave.mean() - prom.pct_grave) * 100:+.1f} pts vs promedio", delta_color="inverse")
    c[2].metric("% en zona rural", f"{sel.pct_rural.mean():.0%}")
    c[3].metric("% en curva", f"{sel.pct_curva.mean():.0%}")

    etiquetas = {"pct_grave": "Grave o fatal", "pct_rural": "Rural", "pct_noche": "De noche",
                 "pct_atropello": "Atropellos", "pct_moto": "Con moto", "pct_curva": "En curva"}
    comp = pd.DataFrame({"Este grupo": sel[list(etiquetas)].mean(), "Promedio de las comunas": prom}).rename(index=etiquetas)
    fig = px.bar(comp.reset_index(), x="index", y=["Este grupo", "Promedio de las comunas"], barmode="group",
                 color_discrete_sequence=[colores[g], "#a0aec0"], labels={"index": "", "value": "%", "variable": ""})
    fig.update_layout(yaxis_tickformat=".0%", height=380)
    st.plotly_chart(fig, width="stretch")

    mapa = com.dropna(subset=["lat", "lon"]).query("lon > -80").assign(
        seleccion=lambda x: np.where(x.nombre_grupo == g, g, "Otros grupos"))
    fig = px.scatter_geo(mapa, lat="lat", lon="lon", color="seleccion",
                         color_discrete_map={g: colores[g], "Otros grupos": "#cbd5e0"}, hover_name="comuna",
                         height=800)
    fig.update_geos(fitbounds="locations", projection_type="mercator", showcountries=True, countrycolor="#b0b0b0", showland=True, landcolor="#f2f0eb", showocean=True, oceancolor="#e8f1f8", showlakes=False, resolution=50)
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    fig.update_layout(legend_title="", legend=dict(orientation="h", y=-0.02),
                      margin=dict(l=0, r=0, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.write("Comunas del grupo, de más a menos siniestros:")
    st.dataframe(sel.sort_values("siniestros", ascending=False)[["comuna", "region", "siniestros"]]
                 .assign(**{"% grave o fatal": (sel["pct_grave"] * 100).round(1)}),
                 width="stretch", hide_index=True, height=260)

    r3, jac = leer("rq3_resumen.json"), leer("rq3_jaccard.csv")
    if r3:
        with st.expander("¿Qué tan firmes son estos grupos?"):
            st.write("Repetimos el agrupamiento 100 veces con muestras distintas de comunas y medimos cuánto se "
                     "parece cada grupo al original (índice de Jaccard: 1 = idéntico; sobre 0,75 el grupo es firme; "
                     "bajo 0,6 no es confiable).")
            j = jac.sort_values("mean", ascending=False)
            fig = px.bar(j, x="mean", y="nombre_grupo", orientation="h", text=j["mean"].round(2),
                         labels={"mean": "Jaccard promedio", "nombre_grupo": ""}, range_x=[0, 1])
            fig.add_vline(x=0.6, line_dash="dash", line_color=NARANJO, annotation_text="umbral 0,6")
            fig.update_traces(marker_color=AZUL)
            fig.update_layout(height=280)
            st.plotly_chart(fig, width="stretch")
            st.markdown(f"""
- Las **urbanas de alto volumen** son un grupo muy firme: aparecen casi siempre igual.
- Los grupos rurales se **mezclan entre sí** con frecuencia. La diferencia entre «rurales con curvas» y
  «rurales de noche» es real en promedio, pero varias comunas están en el límite y pueden caer en uno u otro.
- Un método distinto (clustering jerárquico de Ward) coincide moderadamente con estos grupos
  (índice de Rand ajustado {r3['ari_kmeans_ward']:.2f}).
- Por eso conviene leer los grupos como **perfiles generales**, no como una clasificación exacta de cada comuna.
""".replace("0.", "0,"))

# =============================================================================
elif pagina == "Personas: quién termina grave":
    st.title("¿Quién termina muerto o grave en un siniestro?")
    st.write("Aquí la unidad es la **persona** involucrada, no el siniestro: 737 mil personas entre 2020 y 2024. "
             "Se excluyen los conductores que se dieron a la fuga, porque no se sabe cómo quedaron.")
    _, p_all = cargar_bases()
    p = p_all[p_all["dado_a_la_fuga"] == 0]
    prom = p["muerto_o_grave"].mean()

    st.subheader("1. Elija las condiciones del siniestro")
    c1, c2, c3 = st.columns(3)
    zona = c1.selectbox("Zona", ["Todas", "Urbana", "Rural"])
    franja = c2.selectbox("Franja horaria", ["Todas"] + sorted(p["franja_horaria"].unique()))
    tipo = c3.selectbox("Tipo de siniestro", ["Todos"] + sorted(p["tipo_siniestro"].unique()))
    por = st.radio("Comparar según", ["tipo_usuario", "grupo_edad", "sexo", "rol"], horizontal=True,
                   format_func={"tipo_usuario": "Tipo de usuario", "grupo_edad": "Edad", "sexo": "Sexo",
                                "rol": "Rol"}.get)
    f = p
    if zona != "Todas":
        f = f[f["zona"] == zona]
    if franja != "Todas":
        f = f[f["franja_horaria"] == franja]
    if tipo != "Todos":
        f = f[f["tipo_siniestro"] == tipo]
    r = f.groupby(por).agg(personas=("muerto_o_grave", "size"), pct=("muerto_o_grave", "mean")).reset_index()
    r = r[r["personas"] >= 100].sort_values("pct")
    if r.empty:
        st.warning("Hay muy pocas personas con esas condiciones para calcular porcentajes confiables.")
    else:
        fig = px.bar(r, y=por, x="pct", orientation="h", text=r["pct"].map(lambda v: pct(v, 1)),
                     hover_data={"personas": ":,"}, labels={"pct": "% muerto o grave", por: ""})
        fig.update_traces(marker_color=NARANJO)
        fig.add_vline(x=prom, line_dash="dash", line_color=AZUL, annotation_text=f"promedio general {pct(prom, 1)}",
                      annotation_position="top right", annotation_yshift=14)
        fig.update_layout(xaxis_tickformat=".0%", height=max(280, 50 * len(r)), margin={"t": 40})
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Calculado con {miles(len(f))} personas. Solo se muestran grupos con al menos 100 personas.")

    cruces = leer("rq4_cruces.csv")
    if cruces is not None:
        st.subheader("2. El mismo usuario, en otra condición")
        cond = st.selectbox("Condición", ["zona", "franja_horaria", "dia", "tipo_siniestro"],
                            format_func={"zona": "Zona", "franja_horaria": "Franja horaria",
                                         "dia": "Día hábil o fin de semana", "tipo_siniestro": "Tipo de siniestro"}.get)
        c = cruces[(cruces["variable"] == "tipo_usuario") & (cruces["condicion"] == cond)]
        fig = px.bar(c, x="valor", y="pct", color="condicion_valor", barmode="group",
                     error_y=c["ic_sup"] - c["pct"], error_y_minus=c["pct"] - c["ic_inf"],
                     labels={"valor": "", "pct": "% muerto o grave", "condicion_valor": ""})
        fig.update_layout(yaxis_tickformat=".0%", height=400, legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Las líneas finas son intervalos de confianza del 95%: si dos barras tienen intervalos que no se "
                   "tocan, la diferencia no es casualidad.")

    prueba4, imp4, perf4, reg4, r4 = (leer("rq4_prueba.csv"), leer("rq4_importancia.csv"),
                                      leer("rq4_perfiles_arbol.csv"), leer("rq4_reglas.csv"), leer("rq4_resumen.json"))
    if prueba4 is not None:
        st.subheader("3. ¿Pesa más quién es la persona o cómo fue el siniestro?")
        st.write(f"Entrenamos cuatro modelos para estimar si una persona terminará muerta o grave. Las personas de un "
                 f"mismo siniestro quedaron siempre juntas en entrenamiento o en prueba, para que el modelo no "
                 f"aprendiera de un siniestro que después tenía que evaluar. El mejor fue **{r4['mejor_modelo']}**.")
        t = prueba4.sort_values("auc_pr", ascending=False)
        st.dataframe(pd.DataFrame({"Algoritmo": t["modelo"], "AUC-PR": t["auc_pr"].round(3),
                                   "AUC-ROC": t["auc_roc"].round(3), "Graves detectados": t["recall"].map(pct),
                                   "Alertas correctas": t["precision"].map(pct)}), width="stretch", hide_index=True)
        nombres = {"tipo_usuario": "Tipo de usuario", "rol": "Rol", "sexo": "Sexo", "grupo_edad": "Edad",
                   "zona": "Zona", "franja_horaria": "Franja horaria", "dia": "Día", "tipo_siniestro": "Tipo de siniestro",
                   "ubicacion_via": "Lugar de la vía", "region": "Región"}
        i = imp4.assign(variable=imp4["variable"].map(nombres)).sort_values("importancia")
        fig = px.bar(i, x="importancia", y="variable", color="grupo", orientation="h",
                     color_discrete_map={"Persona": NARANJO, "Siniestro": AZUL},
                     labels={"importancia": "Cuánto empeora el modelo si se desordena la variable", "variable": "",
                             "grupo": "Característica de la"})
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")

        st.subheader("4. Los perfiles de mayor riesgo")
        st.write("Un árbol de decisión pequeño resume los datos en perfiles fáciles de leer:")
        pf = perf4.head(8)
        st.dataframe(pd.DataFrame({"Perfil": pf["perfil"].str.replace("tipo_usuario", "usuario")
                                   .str.replace("tipo_siniestro", "tipo").str.replace("_", " "),
                                   "% muerto o grave": pf["pct_muerto_o_grave"].map(lambda v: pct(v, 1)),
                                   "Personas": pf["personas_entrenamiento"]}), width="stretch", hide_index=True)
    if reg4 is not None:
        sel4 = reg4[(reg4["lift"] >= 1.5) & (reg4["mejora"] >= 0.10)].head(20)
        st.subheader("5. Combinaciones de riesgo (reglas de asociación)")
        st.dataframe(pd.DataFrame({"Si la persona...": sel4["antecedente"].str.replace(" + ", " · ", regex=False),
                                   "...termina muerta o grave en": sel4["confianza"].map(pct),
                                   "Veces el promedio": sel4["lift"].round(1), "Personas": sel4["casos"]}),
                     width="stretch", hide_index=True, height=320)

# =============================================================================
elif pagina == "Conclusiones":
    st.title("Conclusiones")
    st.write("Una respuesta por pregunta, con el número que la respalda y cuánto se puede confiar en ella. "
             "Todos los resultados son asociaciones: indican dónde se concentra la gravedad, no qué la causa.")

    st.subheader("RQ1 · Las combinaciones más peligrosas")
    c1, c2, c3 = st.columns(3)
    c1.metric("Atropello en zona rural", "61,5%", "6,1 veces el promedio", delta_color="off")
    c2.metric("Moto en zona rural", "44,2%", "4,4 veces el promedio", delta_color="off")
    c3.metric("Moto en la madrugada", "43,8%", "4,4 veces el promedio", delta_color="off")
    st.write("Las condiciones pesan más juntas que por separado: un atropello solo es grave en el 32% de los "
             "casos y la zona rural sola en el 17%, pero juntos llegan al 61,5%. Las reglas se repiten casi "
             "iguales en 2020–2022 y en 2023–2025 (correlación de Spearman 0,99), así que no son un accidente "
             "de un periodo.")

    st.subheader("RQ2 · Qué tan bien se puede anticipar la gravedad")
    st.write("Gradient boosting y XGBoost empatan (AUC-PR 0,35; el azar sería 0,10) y superan por poco a la "
             "regresión logística (0,32). El resultado se mantiene al probar con años que el modelo no vio. "
             "El límite está en los datos: el parte no registra velocidad, cinturón ni casco, y por eso los "
             "choques se predicen mal. **Sirve para priorizar zonas y condiciones, no para decidir sobre un "
             "siniestro individual.**")

    st.subheader("RQ3 · Tipos de comunas")
    st.write("Las comunas se ordenan en urbanas (9,2% grave), intermedias con más atropellos (13,1%), rurales "
             "con más siniestros de noche (14,2%) y rurales con curvas (16,8%). Las urbanas son un grupo firme; "
             "las intermedias y las rurales nocturnas, un patrón razonable; las rurales con curvas no se repiten "
             "bien al remuestrear y deben tomarse como tentativas. El porcentaje de siniestros rurales explica por "
             "sí solo la mayor parte de la diferencia de gravedad entre comunas.")

    st.subheader("RQ4 · Las personas")
    c1, c2, c3 = st.columns(3)
    c1.metric("Motociclistas", "26,8%", "muerto o grave", delta_color="off")
    c2.metric("Peatones", "26,6%", "muerto o grave", delta_color="off")
    c3.metric("Ocupantes de auto", "3,6%", "muerto o grave", delta_color="off")
    st.write("Peatones y motociclistas tienen siete veces el riesgo de quien va en un auto. Un peatón atropellado "
             "en zona rural muere o queda grave en el 57,5% de los casos. La zona rural duplica el riesgo de los "
             "usuarios vulnerables y lo multiplica por cinco para los ocupantes de vehículos. Los mayores de 60 "
             "y los menores de 15 están más expuestos que los adultos.")

    st.subheader("Qué sugieren estos resultados")
    st.markdown("""
- **Rutas rurales con peatones:** cruces seguros, iluminación y bermas en los tramos donde se concentran los atropellos.
- **Motociclistas fuera de la ciudad y de madrugada:** fiscalización de velocidad y campañas dirigidas.
- **Comunas que se salen de lo esperado:** las que tienen más gravedad de la que predice su perfil (por ejemplo, Casablanca) son candidatas a revisión en terreno.
""")
    st.subheader("Limitaciones")
    st.markdown("""
- Los resultados son asociaciones, no causas.
- El parte no registra velocidad real, cinturón, casco ni alcohol medido.
- Solo cuenta como fallecido quien muere dentro de las 48 horas; la base de personas llega hasta 2024.
- No hay datos de exposición (kilómetros recorridos), así que se compara gravedad, no riesgo por viaje.
""")
