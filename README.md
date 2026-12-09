# ¿Qué hace que un siniestro de tránsito termine en muerte?

Aplicación web que muestra, en lenguaje simple, los resultados de cuatro técnicas de minería de datos aplicadas a 435 mil siniestros de tránsito registrados en Chile entre 2020 y 2025 y a 737 mil personas involucradas entre 2020 y 2024.

- **Condiciones de riesgo (reglas de asociación):** qué combinaciones de lugar, hora y tipo de siniestro hacen más probable una muerte o una lesión grave.
- **Predicción de gravedad (clasificación):** qué tan bien un modelo anticipa los siniestros graves, en qué se equivoca y por qué marcó un caso como grave.
- **Tipos de comunas (clustering):** grupos de comunas con un perfil de siniestralidad parecido.
- **Gravedad por comuna (regresión):** qué características de una comuna van de la mano con siniestros más graves, con un simulador.
- **Personas:** quién termina muerto o grave según su tipo de usuario, edad, sexo y rol, y cómo cambia con la zona y la hora.
- **Exploración y conclusiones:** filtros por año, región y zona, calidad de los datos y respuesta a cada pregunta.

Proyecto del curso Minería de Datos, Universidad de Tarapacá. Lukas Torres y Cristian Gutiérrez.

## Datos

CONASET, *Siniestros individuales 2020–2025* y *Base de persona y vehículo 2020–2024*, a partir de los partes de Carabineros de Chile (https://mapas-conaset.opendata.arcgis.com/). La información es referencial. Los resultados muestran asociaciones, no causas.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Aplicación Streamlit |
| `resultados/` | Resultados de los algoritmos que usa la app: reglas, predicciones, métricas, grupos de comunas, modelo entrenado, importancia de variables y valores SHAP |
| `pipeline/01_descarga.py` | Descarga las bases desde el servicio ArcGIS de CONASET |
| `pipeline/02_limpieza.py` | Limpia la base de siniestros → `data/processed/siniestros_limpio.csv` |
| `pipeline/03_modelos.py` | Reglas de asociación (FP-Growth), clasificación (gradient boosting) y clustering (K-Means) → `resultados/` |
| `pipeline/04_visualizaciones.py` | Figuras PNG y vistas HTML → `visualizaciones/`. También agrega a `comunas_clusters.csv` el nombre de cada grupo, que usa la app |
| `pipeline/02b_limpieza_personas.py` | Limpia la base de personas y la une con los siniestros → `data/processed/personas_limpio.csv` |
| `pipeline/05_regresion.py` | Regresión lineal por comuna (scikit-learn y Yellowbrick) → `resultados/regresion_*` y figuras |
| `pipeline/06_rq2_comparacion.py` | RQ2: compara cinco clasificadores con CV, prueba, bootstrap y prueba temporal → `resultados/rq2_*` |
| `pipeline/07_rq1_reglas.py` | RQ1: sensibilidad al soporte, reglas no redundantes y estabilidad entre periodos → `resultados/rq1_*` |
| `pipeline/08_rq3_clustering.py` | RQ3: métricas internas, Ward, Jaccard por grupo y sensibilidad → `resultados/rq3_*` |
| `pipeline/09_rq4_personas.py` | RQ4: riesgo con intervalos de Wilson, clasificación por siniestro y reglas sobre personas → `resultados/rq4_*` |
| `pipeline/10_datos_app.py` | Versiones comprimidas de las bases para la exploración en la app → `resultados/app_*.parquet` |

Las carpetas `data/` y `visualizaciones/` no se suben al repositorio: la base limpia pesa 128 MB, y ambas se regeneran con los scripts.

## Ver la aplicación

Requiere Python 3.13. La carpeta `resultados/` ya trae todo lo necesario.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproducir los resultados

Desde la raíz del repositorio y en este orden (`04` necesita lo que genera `03`, y `05` lo que genera `04`):

```bash
pip install -r requirements-pipeline.txt
python pipeline/01_descarga.py              # las tres bases: siniestros, personas y tabla puente
python pipeline/02_limpieza.py
python pipeline/02b_limpieza_personas.py
python pipeline/03_modelos.py
python pipeline/04_visualizaciones.py
python pipeline/05_regresion.py
python pipeline/06_rq2_comparacion.py
python pipeline/07_rq1_reglas.py
python pipeline/08_rq3_clustering.py
python pipeline/09_rq4_personas.py
python pipeline/10_datos_app.py
```

Tiempos aproximados con 8 núcleos: la descarga de siniestros, unos 10 minutos (las otras dos bases suman algo más); `03` 3 minutos, `06` 9 minutos, `09` 25 minutos y el resto menos de 2 minutos cada uno. `09_rq4_personas.py --reusar` vuelve a generar perfiles, reglas y figuras sin reentrenar los modelos. Los algoritmos usan una semilla fija (42), así que los resultados coinciden con los de `resultados/`.
