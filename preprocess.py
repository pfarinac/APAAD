"""Práctica 2 APAAD (NOAA Storm Events). Tarea 1, segunda parte: preprocesado y exportación.

Limpia y transforma los datos del CSV y los exporta a noaa_storm_events.json (un documento
por línea) para cargarlos en MongoDB. El análisis exploratorio está en analisis_exploratorio.py.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

# Lectura del CSV y constantes compartidas con el análisis exploratorio
from analisis_exploratorio import CARPETA, DATASETS, TIPOS_MAGNITUD_VIENTO, cargar_datos


# 2. Tratamiento de faltantes y transformaciones
def preprocesar(df):
    print("\n=== 2. Limpieza y transformación ===")

    # Descartar ID/tipo ausente o ID repetido
    # (EVENT_ID es la clave de cada registro y será el _id en MongoDB, así que no puede faltar ni repetirse)
    tipo = df["EVENT_TYPE"].astype("string").str.strip().str.upper()
    sin_clave = df["EVENT_ID"].isna() | tipo.fillna("").eq("")
    duplicados = df.loc[~sin_clave, "EVENT_ID"].duplicated().sum()
    df = df.loc[~sin_clave].drop_duplicates(subset="EVENT_ID").copy()
    print(f"Filas descartadas por ID/tipo ausente: {sin_clave.sum()}")
    print(f"Filas descartadas por ID duplicado: {duplicados}")

    # extraer el traspaso antes de retirar las columnas casi vacías.
    es_tornado = tipo.loc[df.index].eq("TORNADO")
    tiene_continuacion = df["TOR_OTHER_CZ_STATE"].astype("string").fillna("").str.strip().ne("")
    # np.where anidado: si no es tornado -> "No aplica"; si es tornado -> "Sí" o "No" según la continuación
    df["TRASPASO"] = np.where(
        ~es_tornado, "No aplica",
        np.where(tiene_continuacion, "Sí", "No"),
    )
    print(f"Tornados sin continuación registrada: {(es_tornado & ~tiene_continuacion).sum()}")
    print(f"Tornados con continuación registrada: {(es_tornado & tiene_continuacion).sum()}")
    cols_eliminar = ["TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS", "TOR_OTHER_CZ_NAME"]
    print("Nulos en las columnas de continuación retiradas:")
    print(df[cols_eliminar].isna().sum().to_string())
    df = df.drop(columns=cols_eliminar)

    # Categoría especial para la fuente; los nulos de campos específicos se conservan.
    # Un texto vacío cuenta como nulo, por eso se cambia "" por pd.NA antes de contar
    df["SOURCE"] = df["SOURCE"].astype("string").str.strip().replace("", pd.NA)
    print(f"Fuentes sustituidas por DESCONOCIDO: {df['SOURCE'].isna().sum()}")
    df["SOURCE"] = df["SOURCE"].fillna("Desconocido")
    victimas = ["DEATHS_DIRECT", "DEATHS_INDIRECT", "INJURIES_DIRECT", "INJURIES_INDIRECT"]
    print(f"Celdas de víctimas ausentes: {df[victimas].isna().sum().sum()}")
    # Víctimas totales = directas + indirectas
    df["MORTALIDAD"] = df["DEATHS_DIRECT"] + df["DEATHS_INDIRECT"]
    df["HERIDOS"] = df["INJURIES_DIRECT"] + df["INJURIES_INDIRECT"]
    # True si hay al menos un importe de daños; distingue un 0 informado de un dato ausente
    df["DANOS_REPORTADOS"] = df["DANOS_USD"].notna()

    # Limpieza de texto y recodificación de tipo de zona.
    for col_txt in ["EVENT_TYPE", "STATE", "CZ_NAME", "WFO", "SOURCE", "CZ_TYPE"]:
        df[col_txt] = df[col_txt].astype("string").str.strip().str.upper().replace("", pd.NA)
    # r"\s+" es cualquier grupo de espacios, tabuladores o saltos de línea: se deja en un solo espacio
    df["EVENT_NARRATIVE"] = df["EVENT_NARRATIVE"].fillna(
        "").str.replace(r"\s+", " ", regex=True).str.strip()
    # Algunos registros traen el tipo de zona como 5 en vez de Z
    df["CZ_TYPE"] = df["CZ_TYPE"].replace({"5": "Z"})

    # Agrupación de daños y tipos, escala ordinal y región del script original.
    # pd.cut discretiza: (-1, 0] Sin daños, (0, 10.000] Bajo, (10.000, 250.000] Medio, más de 250.000 Alto.
    # Si no hay importe, el nivel queda vacío.
    df["NIVEL_DANO"] = pd.cut(
        df["DANOS_USD"], bins=[-1, 0, 10_000, 250_000, np.inf],
        labels=["Sin daños", "Bajo", "Medio", "Alto"],
    )
    df["MACRO_EVENTO"] = df["EVENT_TYPE"].apply(agrupar_evento)
    # Codificación ordinal de la escala EF. EFU (intensidad desconocida) no está en el mapa y queda vacío.
    mapa_ef = {"EF0": 0, "EF1": 1, "EF2": 2, "EF3": 3, "EF4": 4, "EF5": 5}
    df["ESCALA_EF_COD"] = df["TOR_F_SCALE"].map(mapa_ef)
    # Los estados que no están en REGIONES (áreas marinas, territorios) quedan sin región
    df["REGION"] = df["STATE"].map(ESTADO_A_REGION)
    # La unidad depende del fenómeno: nudos para viento y pulgadas para granizo
    df["UNIDAD_MAGNITUD"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[df["MAGNITUDE_TYPE"].isin(TIPOS_MAGNITUD_VIENTO), "UNIDAD_MAGNITUD"] = "nudos"
    df.loc[df["EVENT_TYPE"].isin(["HAIL", "MARINE HAIL"]), "UNIDAD_MAGNITUD"] = "pulgadas"

    # Cuántos de los dos importes (propiedad y cultivos) tiene cada registro: 0, 1 o 2
    componentes = df[["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD"]].notna().sum(axis=1)
    print(f"Daños sin importe informado: {componentes.eq(0).sum()}")
    print(f"Daños con un solo componente informado: {componentes.eq(1).sum()}")
    print(f"Daños con ambos componentes informados: {componentes.eq(2).sum()}")
    print(f"Importe disponible igual a cero: {df['DANOS_USD'].eq(0).sum()}")
    print(f"Localizaciones sin región asignada: {df['REGION'].isna().sum()}")
    print(f"Eventos MARINE clasificados como Marino y Costero: {df['EVENT_TYPE'].str.startswith('MARINE ').sum()}")
    preparar_fechas(df)
    return df


# 3. Reglas de agrupación, localización y fechas
def agrupar_evento(ev):
    # Evaluar primero los tipos marinos que también mencionan viento o granizo.
    if ev.startswith("MARINE "):
        return "Marino y Costero"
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


# Las cuatro regiones del censo de EE. UU.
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
# Diccionario inverso, estado -> región, para usarlo con map
ESTADO_A_REGION = {e: r for r, estados in REGIONES.items() for e in estados}


def preparar_fechas(df):
    # Formato de NOAA, por ejemplo 15-JAN-26 11:00:00. Lo que no se pueda leer queda como NaT (errors="coerce")
    formato = "%d-%b-%y %H:%M:%S"
    inicio_local = pd.to_datetime(df["BEGIN_DATE_TIME"], format=formato, errors="coerce")
    fin_local = pd.to_datetime(df["END_DATE_TIME"], format=formato, errors="coerce")
    zona = df["CZ_TIMEZONE"].str.strip().str.upper()
    # NOAA indica el desfase en el código de la zona. GST10 corresponde a Guam (UTC+10).
    # La expresión regular coge el número del final del código: EST-5 -> -5, CST-6 -> -6
    horas = zona.str.extract(r"([+-]\d{1,2})$", expand=False).replace({None: pd.NA})
    horas = pd.to_numeric(horas.mask(zona.eq("GST10"), 10), errors="coerce")
    desfase = pd.to_timedelta(horas, unit="h")
    # Hora UTC = hora local - desfase. Ej.: 11:00 en EST-5 son 16:00 UTC
    df["INICIO_UTC"] = (inicio_local - desfase).dt.tz_localize("UTC")
    df["FIN_UTC"] = (fin_local - desfase).dt.tz_localize("UTC")
    # Año y mes con la hora local, para que los recuentos mensuales coincidan con los del CSV
    df["ANIO"] = inicio_local.dt.year
    df["MES"] = inicio_local.dt.month
    # Duración en minutos; si sale negativa (fin antes que inicio) se deja vacía
    minutos = (fin_local - inicio_local).dt.total_seconds() / 60
    df["DURACION_MIN"] = minutos.where(minutos >= 0)
    df["ZONA_NOAA"] = zona
    print(f"Zonas sin desfase interpretable: {horas.isna().sum()}")
    print(f"Fechas UTC ausentes (inicio, fin): {df['INICIO_UTC'].isna().sum()}, {df['FIN_UTC'].isna().sum()}")
    print(f"Duraciones negativas omitidas: {(minutos < 0).sum()}")


# 4. Exportación a MongoDB
def fecha_json(fecha):
    # {"$date": ...} es JSON extendido: mongoimport lo guarda como fecha BSON y no como texto
    return {"$date": fecha.strftime("%Y-%m-%dT%H:%M:%SZ")} if pd.notna(fecha) else None


def documento(row):
    # Se conserva un documento por evento y los cuatro bloques de Diego.
    # A partir de aquí solo añadimos un campo si tiene valor (pd.notna),
    # así los nulos no aparecen en MongoDB y el documento solo tiene lo que se sabe del evento.
    doc = {
        "_id": int(row.EVENT_ID),
        "episode_id": None if pd.isna(row.EPISODE_ID) else int(row.EPISODE_ID),
        "tiempo": {
            "inicio": fecha_json(row.INICIO_UTC),
            "fin": fecha_json(row.FIN_UTC),
        },
        "localizacion": {},
        "evento": {
            "tipo": row.EVENT_TYPE,
            "macro_categoria": row.MACRO_EVENTO,
            "fuente": row.SOURCE,
            "traspaso": row.TRASPASO,
        },
        "impacto": {"danos_reportados": bool(row.DANOS_REPORTADOS)},
    }

    tiempo = doc["tiempo"]
    if pd.notna(row.ANIO):
        tiempo.update(anio=int(row.ANIO), mes=int(row.MES))
    if pd.notna(row.DURACION_MIN):
        tiempo["duracion_min"] = float(row.DURACION_MIN)
    if pd.notna(row.ZONA_NOAA):
        tiempo["zona_noaa"] = row.ZONA_NOAA

    localizacion = doc["localizacion"]
    campos = {
        "estado": row.STATE, "cz_type": row.CZ_TYPE, "zona": row.CZ_NAME,
        "wfo": row.WFO, "region": row.REGION,
    }
    localizacion.update({clave: valor for clave, valor in campos.items() if pd.notna(valor)})
    if pd.notna(row.STATE_FIPS):
        localizacion["state_fips"] = str(row.STATE_FIPS).strip().zfill(2)
    if pd.notna(row.CZ_FIPS):
        localizacion["cz_fips"] = str(row.CZ_FIPS).strip().zfill(3)
    if pd.notna(row.BEGIN_LAT) and pd.notna(row.BEGIN_LON):
        # Punto GeoJSON: el orden es [longitud, latitud], al revés de lo habitual
        if -90 <= row.BEGIN_LAT <= 90 and -180 <= row.BEGIN_LON <= 180:
            localizacion["coordenadas"] = {
                "type": "Point",
                "coordinates": [float(row.BEGIN_LON), float(row.BEGIN_LAT)],
            }

    evento = doc["evento"]
    if pd.notna(row.MAGNITUDE_TYPE):
        evento["tipo_magnitud"] = row.MAGNITUDE_TYPE
    if pd.notna(row.TOR_F_SCALE):
        evento["escala_ef"] = row.TOR_F_SCALE
    if pd.notna(row.FLOOD_CAUSE):
        evento["causa_inundacion"] = row.FLOOD_CAUSE
    if pd.notna(row.ESCALA_EF_COD):
        evento["escala_ef_cod"] = int(row.ESCALA_EF_COD)
    if pd.notna(row.MAGNITUDE):
        evento["magnitud"] = float(row.MAGNITUDE)
        if pd.notna(row.UNIDAD_MAGNITUD):
            evento["unidad_magnitud"] = row.UNIDAD_MAGNITUD
    if row.EVENT_NARRATIVE:
        evento["narrativa"] = row.EVENT_NARRATIVE

    impacto = doc["impacto"]
    if pd.notna(row.MORTALIDAD):
        impacto["mortalidad"] = int(row.MORTALIDAD)
    if pd.notna(row.HERIDOS):
        impacto["heridos"] = int(row.HERIDOS)
    # Si no hay ningún importe, se omiten los daños y el nivel (no ponemos un 0 falso)
    if row.DANOS_REPORTADOS:
        impacto["danos_usd"] = float(row.DANOS_USD)
        if pd.notna(row.DANOS_PROPIEDAD_USD):
            impacto["danos_propiedad_usd"] = float(row.DANOS_PROPIEDAD_USD)
        if pd.notna(row.DANOS_CULTIVOS_USD):
            impacto["danos_cultivos_usd"] = float(row.DANOS_CULTIVOS_USD)
        impacto["nivel_dano"] = str(row.NIVEL_DANO)
    return doc


def exportar(df, destino):
    # Escribir primero en un temporal para conservar el fichero anterior si falla la exportación.
    with TemporaryDirectory(dir=destino.parent) as carpeta_temporal:
        temporal = Path(carpeta_temporal) / destino.name
        with temporal.open("w", encoding="utf-8") as salida:
            # Un documento por línea (JSON Lines): mongoimport lo lee sin --jsonArray
            for row in df.itertuples(index=False):
                texto = json.dumps(documento(row), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                salida.write(texto + "\n")
        temporal.replace(destino)
    print(f"\n=== 3. Exportación ===\n{len(df)} documentos en {destino.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", type=Path, default=DATASETS,
        help="Carpeta de CSV de NOAA (por defecto, datasets junto al script).",
    )
    parser.add_argument("--salida", type=Path, default=CARPETA / "noaa_storm_events.json")
    args = parser.parse_args()
    exportar(preprocesar(cargar_datos(args.datasets)), args.salida)


if __name__ == "__main__":
    main()
