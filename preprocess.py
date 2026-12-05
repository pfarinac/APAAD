import glob
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 0. CARGA DE DATOS 
archivos = sorted(glob.glob("default/datasets/StormEvents_details-*.csv"))
df = pd.concat([pd.read_csv(f, low_memory=False) for f in archivos], ignore_index=True)

# Analisis de los datos
print("=== 1. FORMA Y TAMAÑO DEL DATASET ===")
print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}")

print("\n=== TIPOS DE DATOS ===")
print(df.dtypes.value_counts())

print("\n=== TOP 15 COLUMNAS CON MÁS VALORES NULOS (%) ===")
nulos_pct = (df.isna().mean() * 100).round(2)
print(nulos_pct[nulos_pct > 0].sort_values(ascending=False).head(15))

# Función auxiliar para parsear daños (K, M, B) antes de revisar outliers
def parsear_danos(valor):
    if pd.isna(valor):
        return np.nan
    s = str(valor).strip().upper()
    if s in ("", "0", "0.00K"):
        return 0.0
    multiplicador = 1.0
    if s.endswith("K"):
        multiplicador, s = 1e3, s[:-1]
    elif s.endswith("M"):
        multiplicador, s = 1e6, s[:-1]
    elif s.endswith("B"):
        multiplicador, s = 1e9, s[:-1]
    try:
        return float(s) * multiplicador
    except ValueError:
        return np.nan

df["DANOS_PROPIEDAD_USD"] = df["DAMAGE_PROPERTY"].apply(parsear_danos)
df["DANOS_CULTIVOS_USD"] = df["DAMAGE_CROPS"].apply(parsear_danos)
df["DANOS_USD"] = df["DANOS_PROPIEDAD_USD"].fillna(0) + df["DANOS_CULTIVOS_USD"].fillna(0)
df.loc[df["DANOS_PROPIEDAD_USD"].isna() & df["DANOS_CULTIVOS_USD"].isna(), "DANOS_USD"] = np.nan

# Detección de outliers mediante rango intercuartílico (IQR)
print("\n=== DETECCIÓN DE OUTLIERS (MÉTODO IQR) ===")
for col in ["DANOS_USD", "MAGNITUDE", "INJURIES_DIRECT", "DEATHS_DIRECT"]:
    serie = df[col].dropna()
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    lim_sup = q3 + 1.5 * iqr
    n_outliers = (serie > lim_sup).sum()
    print(f"{col}: Q1={q1:.2f}, Mediana={serie.median():.2f}, Q3={q3:.2f}, "
          f"Límite sup={lim_sup:.2f} -> {n_outliers} outliers ({n_outliers/len(serie)*100:.1f}%)")



# 2. TRATAMIENTO DE VALORES FALTANTES (3 estrategias justificadas)

# Estrategia A (Regla de dominio): extraer traspaso de tornados antes de borrar columnas casi vacías
es_tornado = df["EVENT_TYPE"].str.strip().str.upper() == "TORNADO"
df["TRASPASO"] = np.where(
    ~es_tornado, "No aplica",
    np.where(df["TOR_OTHER_CZ_STATE"].notna(), "Sí", "No")
)

# Estrategia B (Eliminación): descartar filas sin ID/tipo y columnas con >90% de nulos
df = df.dropna(subset=["EVENT_ID", "EVENT_TYPE"]).drop_duplicates(subset=["EVENT_ID"]).copy()
cols_eliminar = [c for c in ["TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS",
                             "TOR_OTHER_CZ_NAME", "DATA_SOURCE"] if c in df.columns]
df.drop(columns=cols_eliminar, inplace=True)

# Estrategia C (Categoría especial en categóricas + mediana por grupo en numéricas)
df["FLOOD_CAUSE"] = df["FLOOD_CAUSE"].fillna("No aplica")
df["TOR_F_SCALE"] = df["TOR_F_SCALE"].fillna("No aplica")
df["SOURCE"] = df["SOURCE"].fillna("Desconocido")
df["MAGNITUDE_TYPE"] = df["MAGNITUDE_TYPE"].fillna("N/A")

# Víctimas vacías -> 0 (regla de dominio NOAA)
for col_vic in ["DEATHS_DIRECT", "DEATHS_INDIRECT", "INJURIES_DIRECT", "INJURIES_INDIRECT"]:
    df[col_vic] = df[col_vic].fillna(0).astype(int)
df["MORTALIDAD"] = df["DEATHS_DIRECT"] + df["DEATHS_INDIRECT"]
df["HERIDOS"] = df["INJURIES_DIRECT"] + df["INJURIES_INDIRECT"]

# Imputar MAGNITUDE con la mediana de cada tipo de evento (y 0 si ese tipo nunca mide magnitud)
df["MAGNITUDE"] = df.groupby("EVENT_TYPE")["MAGNITUDE"].transform(
    lambda x: x.fillna(x.median())
).fillna(0.0)

# Imputar DANOS_USD nulo con 0 para análisis numérico (conservando flag de dato reportado)
df["DANOS_REPORTADOS"] = df["DANOS_USD"].notna()
df["DANOS_USD"] = df["DANOS_USD"].fillna(0.0)



# 3. TRANSFORMACIONES ADICIONALES
# 3a. Limpieza de texto simple (trim y normalización de mayúsculas)
for col_txt in ["EVENT_TYPE", "STATE", "CZ_NAME", "WFO", "SOURCE"]:
    df[col_txt] = df[col_txt].astype(str).str.strip().str.upper()
df["EVENT_NARRATIVE"] = df["EVENT_NARRATIVE"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()

# Fechas y duración en minutos
df["FECHA_INICIO_DT"] = pd.to_datetime(df["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
df["FECHA_FIN_DT"] = pd.to_datetime(df["END_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
df["DURACION_MIN"] = ((df["FECHA_FIN_DT"] - df["FECHA_INICIO_DT"]).dt.total_seconds() / 60).clip(lower=0).fillna(0)
df["MES"] = df["FECHA_INICIO_DT"].dt.month.fillna(0).astype(int)
df["ANIO"] = df["FECHA_INICIO_DT"].dt.year.fillna(0).astype(int)

# 3b. Agrupación / reducción de categorías (discretización de daños y macro-categoría de evento)
df["NIVEL_DANO"] = pd.cut(
    df["DANOS_USD"],
    bins=[-1, 0, 10_000, 250_000, np.inf],
    labels=["Sin daños", "Bajo", "Medio", "Alto"]
).astype(str)

def agrupar_evento(ev):
    if any(k in ev for k in ["TORNADO", "THUNDERSTORM", "HAIL", "LIGHTNING", "WIND"]):
        return "Convectivo y Viento"
    if any(k in ev for k in ["FLOOD", "RAIN", "DEBRIS"]):
        return "Inundación y Lluvia"
    if any(k in ev for k in ["WINTER", "SNOW", "ICE", "BLIZZARD", "COLD", "FROST", "FREEZE"]):
        return "Invernal y Frío"
    if any(k in ev for k in ["HEAT", "DROUGHT", "WILDFIRE", "DUST"]):
        return "Térmico, Sequía e Incendios"
    if any(k in ev for k in ["MARINE", "SURF", "RIP", "HURRICANE", "TROPICAL", "STORM SURGE"]):
        return "Marino y Costero"
    return "Otros"

df["MACRO_EVENTO"] = df["EVENT_TYPE"].apply(agrupar_evento)

# 3c. Codificación ordinal de Escala EF (-1 si no aplica, 0 a 5 según intensidad)
mapa_ef = {"EF0": 0, "EF1": 1, "EF2": 2, "EF3": 3, "EF4": 4, "EF5": 5}
df["ESCALA_EF_COD"] = df["TOR_F_SCALE"].map(mapa_ef).fillna(-1).astype(int)

# 3d. Estandarización (Z-score) sobre variables numéricas clave
scaler = StandardScaler()
df["DANOS_LOG"] = np.log1p(df["DANOS_USD"])  # reduce asimetría extrema antes de estandarizar
df[["DANOS_LOG_STD", "DURACION_MIN_STD", "MAGNITUDE_STD"]] = scaler.fit_transform(
    df[["DANOS_LOG", "DURACION_MIN", "MAGNITUDE"]]
).round(4)


# 4. EXPORTACIÓN A JSON CON DOCUMENTOS ANIDADOS PARA MONGODB (TAREA 2)

documentos = []
for row in df.itertuples(index=False):
    doc = {
        "_id": int(row.EVENT_ID),
        "episode_id": None if pd.isna(row.EPISODE_ID) else int(row.EPISODE_ID),
        "tiempo": {
            "inicio": None if pd.isna(row.FECHA_INICIO_DT) else row.FECHA_INICIO_DT.strftime("%Y-%m-%dT%H:%M:%S"),
            "fin": None if pd.isna(row.FECHA_FIN_DT) else row.FECHA_FIN_DT.strftime("%Y-%m-%dT%H:%M:%S"),
            "anio": int(row.ANIO),
            "mes": int(row.MES),
            "duracion_min": float(row.DURACION_MIN)
        },
        "localizacion": {
            "state_fips": str(row.STATE_FIPS).zfill(2),
            "estado": row.STATE,
            "cz_type": str(row.CZ_TYPE),
            "cz_fips": str(row.CZ_FIPS).zfill(3),
            "zona": row.CZ_NAME,
            "wfo": row.WFO,
            "coordenadas": None if pd.isna(row.BEGIN_LAT) or pd.isna(row.BEGIN_LON) else {
                "type": "Point",
                "coordinates": [float(row.BEGIN_LON), float(row.BEGIN_LAT)]  # formato GeoJSON
            }
        },
        "evento": {
            "tipo": row.EVENT_TYPE,
            "macro_categoria": row.MACRO_EVENTO,
            "fuente": row.SOURCE,
            "magnitud": float(row.MAGNITUDE),
            "tipo_magnitud": row.MAGNITUDE_TYPE,
            "escala_ef": row.TOR_F_SCALE,
            "escala_ef_cod": int(row.ESCALA_EF_COD),
            "causa_inundacion": row.FLOOD_CAUSE,
            "traspaso": row.TRASPASO,
            "narrativa": row.EVENT_NARRATIVE if row.EVENT_NARRATIVE else None
        },
        "impacto": {
            "mortalidad": int(row.MORTALIDAD),
            "heridos": int(row.HERIDOS),
            "danos_usd": float(row.DANOS_USD),
            "nivel_dano": row.NIVEL_DANO,
            "danos_reportados": bool(row.DANOS_REPORTADOS)
        },
        "features_ml": {
            "danos_log_std": float(row.DANOS_LOG_STD),
            "duracion_min_std": float(row.DURACION_MIN_STD),
            "magnitude_std": float(row.MAGNITUDE_STD)
        }
    }
    documentos.append(doc)

with open("noaa_storm_events.json", "w", encoding="utf-8") as f:
    json.dump(documentos, f, ensure_ascii=False, indent=2, allow_nan=False)

print(f"\nExportados {len(documentos)} documentos válidos a 'noaa_storm_events.json'.")