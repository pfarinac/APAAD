import json
import numpy as np
import pandas as pd
import argparse
from pathlib import Path

# 0. CARGA DE DATOS
parser = argparse.ArgumentParser()
parser.add_argument("--datasets", type=Path, default=Path("default/datasets"))
args = parser.parse_args()
archivos = sorted(args.datasets.glob("StormEvents_details-*.csv"))
if not archivos:
    raise SystemExit(f"No hay CSV de NOAA en {args.datasets.resolve()}")
df = pd.concat([pd.read_csv(f, low_memory=False)
               for f in archivos], ignore_index=True)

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
df["DANOS_USD"] = df["DANOS_PROPIEDAD_USD"].fillna(
    0) + df["DANOS_CULTIVOS_USD"].fillna(0)
df.loc[df["DANOS_PROPIEDAD_USD"].isna() & df["DANOS_CULTIVOS_USD"].isna(),
       "DANOS_USD"] = np.nan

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
df = df.dropna(subset=["EVENT_ID", "EVENT_TYPE"]
               ).drop_duplicates(subset=["EVENT_ID"]).copy()
cols_eliminar = [c for c in ["TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS",
                             "TOR_OTHER_CZ_NAME", "DATA_SOURCE"] if c in df.columns]
df = df.drop(columns=cols_eliminar)

# Estrategia C (Categoría especial en categóricas)
df["SOURCE"] = df["SOURCE"].fillna("Desconocido")
# FLOOD_CAUSE, TOR_F_SCALE y MAGNITUDE_TYPE no se rellenan: su nulo significa "no aplica" a ese
# tipo de evento y el campo se omite del documento.

# Víctimas vacías -> 0 (regla de dominio NOAA)
for col_vic in ["DEATHS_DIRECT", "DEATHS_INDIRECT", "INJURIES_DIRECT", "INJURIES_INDIRECT"]:
    df[col_vic] = df[col_vic].fillna(0).astype(int)
df["MORTALIDAD"] = df["DEATHS_DIRECT"] + df["DEATHS_INDIRECT"]
df["HERIDOS"] = df["INJURIES_DIRECT"] + df["INJURIES_INDIRECT"]

# MAGNITUDE: no se imputa. Sus 27.170 nulos son tipos de evento que nunca la miden (no aplica).

# DANOS_USD: no se imputa. Nulo = daño no informado; "0.00K" sí es un cero informado.
df["DANOS_REPORTADOS"] = df["DANOS_USD"].notna()


# 3. TRANSFORMACIONES ADICIONALES
# 3a. Limpieza de texto simple (trim y normalización de mayúsculas)
for col_txt in ["EVENT_TYPE", "STATE", "CZ_NAME", "WFO", "SOURCE"]:
    df[col_txt] = df[col_txt].astype(str).str.strip().str.upper()
df["EVENT_NARRATIVE"] = df["EVENT_NARRATIVE"].fillna(
    "").str.replace(r"\s+", " ", regex=True).str.strip()

# CZ_TYPE: 2 filas (zonas de Arizona) traen '5' en lugar de 'Z'; se recodifican a 'Z'
df["CZ_TYPE"] = df["CZ_TYPE"].astype(
    str).str.strip().str.upper().replace({"5": "Z"})

# Fechas y duración en minutos
df["FECHA_INICIO_DT"] = pd.to_datetime(
    df["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
df["FECHA_FIN_DT"] = pd.to_datetime(
    df["END_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
df["DURACION_MIN"] = ((df["FECHA_FIN_DT"] - df["FECHA_INICIO_DT"]
                       ).dt.total_seconds() / 60).clip(lower=0).fillna(0)
df["MES"] = df["FECHA_INICIO_DT"].dt.month.fillna(0).astype(int)
df["ANIO"] = df["FECHA_INICIO_DT"].dt.year.fillna(0).astype(int)

# 3b. Agrupación / reducción de categorías (discretización de daños y macro-categoría de evento)
df["NIVEL_DANO"] = pd.cut(
    df["DANOS_USD"],
    bins=[-1, 0, 10_000, 250_000, np.inf],
    labels=["Sin daños", "Bajo", "Medio", "Alto"]
)


def agrupar_evento(ev):
    if any(k in ev for k in ["WINTER", "SNOW", "ICE", "BLIZZARD", "COLD", "FROST", "FREEZE"]):
        return "Invernal y Frío"
    if any(k in ev for k in ["TORNADO", "THUNDERSTORM", "HAIL", "LIGHTNING", "WIND"]):
        return "Convectivo y Viento"
    if any(k in ev for k in ["FLOOD", "RAIN", "DEBRIS"]):
        return "Inundación y Lluvia"
    if any(k in ev for k in ["HEAT", "DROUGHT", "WILDFIRE", "DUST"]):
        return "Térmico, Sequía e Incendios"
    if any(k in ev for k in ["MARINE", "SURF", "RIP", "HURRICANE", "TROPICAL", "STORM SURGE"]):
        return "Marino y Costero"
    return "Otros"


df["MACRO_EVENTO"] = df["EVENT_TYPE"].apply(agrupar_evento)

# 3c. Codificación ordinal de Escala EF (0 a 5 según intensidad)
mapa_ef = {"EF0": 0, "EF1": 1, "EF2": 2, "EF3": 3, "EF4": 4, "EF5": 5}
# NaN si no es tornado o la escala es EFU (desconocida)
df["ESCALA_EF_COD"] = df["TOR_F_SCALE"].map(mapa_ef)

# 3d. Región derivada del estado
REGIONES = {
    "Noreste": ["CONNECTICUT", "MAINE", "MASSACHUSETTS", "NEW HAMPSHIRE", "NEW JERSEY",
                "NEW YORK", "PENNSYLVANIA", "RHODE ISLAND", "VERMONT"],
    "Medio Oeste": ["ILLINOIS", "INDIANA", "IOWA", "KANSAS", "MICHIGAN", "MINNESOTA",
                    "MISSOURI", "NEBRASKA", "NORTH DAKOTA", "OHIO", "SOUTH DAKOTA", "WISCONSIN"],
    "Sur": ["ALABAMA", "ARKANSAS", "DELAWARE", "DISTRICT OF COLUMBIA", "FLORIDA", "GEORGIA",
            "KENTUCKY", "LOUISIANA", "MARYLAND", "MISSISSIPPI", "NORTH CAROLINA", "OKLAHOMA",
            "SOUTH CAROLINA", "TENNESSEE", "TEXAS", "VIRGINIA", "WEST VIRGINIA"],
    "Oeste": ["ALASKA", "ARIZONA", "CALIFORNIA", "COLORADO", "HAWAII", "IDAHO", "MONTANA",
              "NEVADA", "NEW MEXICO", "OREGON", "UTAH", "WASHINGTON", "WYOMING"],
}
ESTADO_A_REGION = {e: r for r, estados in REGIONES.items() for e in estados}

# sin región (NaN) si el estado no está en el mapeo
df["REGION"] = df["STATE"].map(ESTADO_A_REGION)


# 4. EXPORTACIÓN A JSON CON DOCUMENTOS ANIDADOS PARA MONGODB (TAREA 2)

documentos = []
for row in df.itertuples(index=False):
    doc = {
        "_id": int(row.EVENT_ID),
        "episode_id": None if pd.isna(row.EPISODE_ID) else int(row.EPISODE_ID),
        "tiempo": {
            "inicio": None if pd.isna(row.FECHA_INICIO_DT) else {"$date": row.FECHA_INICIO_DT.strftime("%Y-%m-%dT%H:%M:%SZ")},
            "fin": None if pd.isna(row.FECHA_FIN_DT) else {"$date": row.FECHA_FIN_DT.strftime("%Y-%m-%dT%H:%M:%SZ")},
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
        },
        "evento": {
            "tipo": row.EVENT_TYPE,
            "macro_categoria": row.MACRO_EVENTO,
            "fuente": row.SOURCE,
            "traspaso": row.TRASPASO,
        },
        "impacto": {
            "mortalidad": int(row.MORTALIDAD),
            "heridos": int(row.HERIDOS),
            "danos_reportados": bool(row.DANOS_REPORTADOS)
        }
    }
    if pd.notna(row.MAGNITUDE):
        doc["evento"]["magnitud"] = float(row.MAGNITUDE)
    if row.DANOS_REPORTADOS:
        doc["impacto"]["danos_usd"] = float(row.DANOS_USD)
        doc["impacto"]["nivel_dano"] = str(row.NIVEL_DANO)
    if pd.notna(row.REGION):
        doc["localizacion"]["region"] = row.REGION
    if pd.notna(row.BEGIN_LAT) and pd.notna(row.BEGIN_LON):
        doc["localizacion"]["coordenadas"] = {
            "type": "Point",  # formato GeoJSON: [longitud, latitud]
            "coordinates": [float(row.BEGIN_LON), float(row.BEGIN_LAT)]
        }
    if pd.notna(row.MAGNITUDE_TYPE):
        doc["evento"]["tipo_magnitud"] = row.MAGNITUDE_TYPE
    if pd.notna(row.TOR_F_SCALE):
        doc["evento"]["escala_ef"] = row.TOR_F_SCALE
    if pd.notna(row.ESCALA_EF_COD):
        doc["evento"]["escala_ef_cod"] = int(row.ESCALA_EF_COD)
    if pd.notna(row.FLOOD_CAUSE):
        doc["evento"]["causa_inundacion"] = row.FLOOD_CAUSE
    if row.EVENT_NARRATIVE:
        doc["evento"]["narrativa"] = row.EVENT_NARRATIVE

    documentos.append(doc)

with open("noaa_storm_events.json", "w", encoding="utf-8") as f:
    json.dump(documentos, f, ensure_ascii=False, indent=2, allow_nan=False)

print(
    f"\nExportados {len(documentos)} documentos válidos a 'noaa_storm_events.json'.")
