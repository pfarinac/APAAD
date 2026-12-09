
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


CARPETA = Path(__file__).resolve().parent
DATASETS = CARPETA / "datasets"
TIPOS_MAGNITUD_VIENTO = ["EG", "ES", "MG", "MS"]


# 0. Carga del CSV
def leer_csv(carpeta):
    # usamos tormEvents_details-ftp_v1.0_d2026_c20261119.csv
    archivos = sorted(carpeta.glob("StormEvents_details-*.csv"))
    if not archivos:
        raise SystemExit(f"No hay CSV StormEvents_details-*.csv en {carpeta.resolve()}")
    print("Archivos NOAA:", ", ".join(archivo.name for archivo in archivos))
    tipos = {"EVENT_ID": "Int64", "EPISODE_ID": "Int64", "STATE_FIPS": "string", "CZ_FIPS": "string"}
    return pd.concat(
        [pd.read_csv(archivo, dtype=tipos, low_memory=False) for archivo in archivos],
        ignore_index=True,
    )


# 1. Análisis exploratorio
def parsear_danos(valor):
    if pd.isna(valor):
        return np.nan
    s = str(valor).strip().upper()
    if not s:
        return np.nan
    if s in ("0", "0.00K"):
        return 0.0
    multiplicador = 1.0
    if s.endswith("K"):
        multiplicador, s = 1e3, s[:-1]
    elif s.endswith("M"):
        multiplicador, s = 1e6, s[:-1]
    elif s.endswith("B"):
        multiplicador, s = 1e9, s[:-1]
    try:
        importe = float(s) * multiplicador
        return importe if np.isfinite(importe) and importe >= 0 else np.nan
    except ValueError:
        return np.nan


def mostrar_extremos(nombre, serie):
    valores = serie.dropna()
    if valores.empty:
        print(f"{nombre}: sin datos")
        return
    q1, q3 = valores.quantile([0.25, 0.75])
    amplitud = q3 - q1
    inferior, superior = q1 - 1.5 * amplitud, q3 + 1.5 * amplitud
    extremos = ((valores < inferior) | (valores > superior)).sum()
    print(f"{nombre}: n={len(valores)}, Q1={q1:.2f}, mediana={valores.median():.2f}, "
          f"Q3={q3:.2f}, límites=[{inferior:.2f}, {superior:.2f}], "
          f"extremos={extremos} ({extremos / len(valores):.1%})")


def analizar_datos(df):
    print("\n=== 1. Análisis exploratorio ===")
    columnas_auxiliares = ["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD", "DANOS_USD"]
    original = df.drop(columns=columnas_auxiliares)
    print(f"Filas: {len(original)} | Columnas del CSV: {len(original.columns)}")
    nulos = original.isna().sum()
    resumen = pd.DataFrame({
        "tipo": original.dtypes.astype(str),
        "nulos": nulos,
        "% nulos": (100 * nulos / len(original)).round(2),
    })
    print(resumen.sort_values("nulos", ascending=False).to_string())
    print("\nPosibles valores extremos por rango intercuartílico")
    tipo = df["EVENT_TYPE"].str.strip().str.upper()
    viento = df["MAGNITUDE_TYPE"].isin(TIPOS_MAGNITUD_VIENTO)
    granizo = tipo.isin(["HAIL", "MARINE HAIL"])
    mostrar_extremos("Daños informados (USD)", df["DANOS_USD"])
    mostrar_extremos("Magnitud del viento (nudos)", df.loc[viento, "MAGNITUDE"])
    mostrar_extremos("Magnitud del granizo (pulgadas)", df.loc[granizo, "MAGNITUDE"])
    mostrar_extremos("Heridos directos", df["INJURIES_DIRECT"])
    mostrar_extremos("Fallecidos directos", df["DEATHS_DIRECT"])


# 2. Tratamiento de faltantes y transformaciones
def preprocesar(df):
    print("\n=== 2. Limpieza y transformación ===")

    # Descartar ID/tipo ausente o ID repetido
    tipo = df["EVENT_TYPE"].astype("string").str.strip().str.upper()
    sin_clave = df["EVENT_ID"].isna() | tipo.fillna("").eq("")
    duplicados = df.loc[~sin_clave, "EVENT_ID"].duplicated().sum()
    df = df.loc[~sin_clave].drop_duplicates(subset="EVENT_ID").copy()
    print(f"Filas descartadas por ID/tipo ausente: {sin_clave.sum()}")
    print(f"Filas descartadas por ID duplicado: {duplicados}")

    # extraer el traspaso antes de retirar las columnas casi vacías.
    es_tornado = tipo.loc[df.index].eq("TORNADO")
    tiene_continuacion = df["TOR_OTHER_CZ_STATE"].astype("string").fillna("").str.strip().ne("")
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
    df["SOURCE"] = df["SOURCE"].astype("string").str.strip().replace("", pd.NA)
    print(f"Fuentes sustituidas por DESCONOCIDO: {df['SOURCE'].isna().sum()}")
    df["SOURCE"] = df["SOURCE"].fillna("Desconocido")
    victimas = ["DEATHS_DIRECT", "DEATHS_INDIRECT", "INJURIES_DIRECT", "INJURIES_INDIRECT"]
    print(f"Celdas de víctimas ausentes: {df[victimas].isna().sum().sum()}")
    df["MORTALIDAD"] = df["DEATHS_DIRECT"] + df["DEATHS_INDIRECT"]
    df["HERIDOS"] = df["INJURIES_DIRECT"] + df["INJURIES_INDIRECT"]
    df["DANOS_REPORTADOS"] = df["DANOS_USD"].notna()

    # Limpieza de texto y recodificación de tipo de zona.
    for col_txt in ["EVENT_TYPE", "STATE", "CZ_NAME", "WFO", "SOURCE", "CZ_TYPE"]:
        df[col_txt] = df[col_txt].astype("string").str.strip().str.upper().replace("", pd.NA)
    df["EVENT_NARRATIVE"] = df["EVENT_NARRATIVE"].fillna(
        "").str.replace(r"\s+", " ", regex=True).str.strip()
    df["CZ_TYPE"] = df["CZ_TYPE"].replace({"5": "Z"})

    # Agrupación de daños y tipos, escala ordinal y región del script original.
    df["NIVEL_DANO"] = pd.cut(
        df["DANOS_USD"], bins=[-1, 0, 10_000, 250_000, np.inf],
        labels=["Sin daños", "Bajo", "Medio", "Alto"],
    )
    df["MACRO_EVENTO"] = df["EVENT_TYPE"].apply(agrupar_evento)
    mapa_ef = {"EF0": 0, "EF1": 1, "EF2": 2, "EF3": 3, "EF4": 4, "EF5": 5}
    df["ESCALA_EF_COD"] = df["TOR_F_SCALE"].map(mapa_ef)
    df["REGION"] = df["STATE"].map(ESTADO_A_REGION)
    df["UNIDAD_MAGNITUD"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[df["MAGNITUDE_TYPE"].isin(TIPOS_MAGNITUD_VIENTO), "UNIDAD_MAGNITUD"] = "nudos"
    df.loc[df["EVENT_TYPE"].isin(["HAIL", "MARINE HAIL"]), "UNIDAD_MAGNITUD"] = "pulgadas"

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


def preparar_fechas(df):
    formato = "%d-%b-%y %H:%M:%S"
    inicio_local = pd.to_datetime(df["BEGIN_DATE_TIME"], format=formato, errors="coerce")
    fin_local = pd.to_datetime(df["END_DATE_TIME"], format=formato, errors="coerce")
    zona = df["CZ_TIMEZONE"].str.strip().str.upper()
    # NOAA indica el desfase en el código de la zona. GST10 corresponde a Guam (UTC+10).
    horas = zona.str.extract(r"([+-]\d{1,2})$", expand=False).replace({None: pd.NA})
    horas = pd.to_numeric(horas.mask(zona.eq("GST10"), 10), errors="coerce")
    desfase = pd.to_timedelta(horas, unit="h")
    df["INICIO_UTC"] = (inicio_local - desfase).dt.tz_localize("UTC")
    df["FIN_UTC"] = (fin_local - desfase).dt.tz_localize("UTC")
    df["ANIO"] = inicio_local.dt.year
    df["MES"] = inicio_local.dt.month
    minutos = (fin_local - inicio_local).dt.total_seconds() / 60
    df["DURACION_MIN"] = minutos.where(minutos >= 0)
    df["ZONA_NOAA"] = zona
    print(f"Zonas sin desfase interpretable: {horas.isna().sum()}")
    print(f"Fechas UTC ausentes (inicio, fin): {df['INICIO_UTC'].isna().sum()}, {df['FIN_UTC'].isna().sum()}")
    print(f"Duraciones negativas omitidas: {(minutos < 0).sum()}")


# 4. Exportación a MongoDB
def fecha_json(fecha):
    return {"$date": fecha.strftime("%Y-%m-%dT%H:%M:%SZ")} if pd.notna(fecha) else None


def documento(row):
    # Se conserva un documento por evento y los cuatro bloques de Diego.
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
            for row in df.itertuples(index=False):
                texto = json.dumps(documento(row), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                salida.write(texto + "\n")
        temporal.replace(destino)
    print(f"\n=== 3. Exportación ===\n{len(df)} documentos en {destino.name}")


# Tarea 4. Modelo opcional a partir de MongoDB
def evaluar_clasificador(modelo, entradas, etiquetas):
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix,
        f1_score, precision_score, recall_score,
    )

    predicciones = modelo.predict(entradas)
    puntuaciones = modelo.predict_proba(entradas)[:, 1]
    return {
        "exactitud": float(accuracy_score(etiquetas, predicciones)),
        "precision": float(precision_score(etiquetas, predicciones, zero_division=0)),
        "sensibilidad": float(recall_score(etiquetas, predicciones, zero_division=0)),
        "f1": float(f1_score(etiquetas, predicciones, zero_division=0)),
        "precision_promedio_ap": float(average_precision_score(etiquetas, puntuaciones)),
        "matriz_confusion": confusion_matrix(etiquetas, predicciones, labels=[0, 1]).tolist(),
    }


def entrenar_modelo(uri, salida):
    """Tarea 4: clasifica daños altos a partir de eventos almacenados en MongoDB."""
    from joblib import dump
    from pymongo import MongoClient
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    variables = ["evento.tipo", "localizacion.estado", "localizacion.cz_type"]
    umbral = 250_000
    periodo = {"tiempo.anio": 2026, "tiempo.mes": {"$gte": 1, "$lte": 8}}
    filtro = {
        **periodo,
        "impacto.danos_propiedad_usd": {"$type": "number"},
        "impacto.danos_cultivos_usd": {"$type": "number"},
    }
    campos = dict.fromkeys(variables + ["tiempo.mes", "episode_id", "impacto.danos_usd"], 1)
    campos["_id"] = 0

    with MongoClient(uri, serverSelectionTimeoutMS=5000) as cliente:
        eventos = cliente.get_default_database(default="noaa_p2").eventos
        nombre_coleccion = eventos.full_name
        total_periodo = eventos.count_documents(periodo)
        datos = pd.json_normalize(list(eventos.find(filtro, campos).sort("_id", 1)))

    if datos.empty:
        raise SystemExit("No hay datos de enero a agosto de 2026 con ambos importes. Carga MongoDB primero.")

    # El importe solo define la etiqueta y queda fuera de las variables del modelo.
    datos["dano_alto"] = datos["impacto.danos_usd"].gt(umbral)
    prueba = datos.loc[datos["tiempo.mes"].ge(6)]
    candidatos_entreno = datos.loc[datos["tiempo.mes"].le(5)]
    episodios_prueba = prueba["episode_id"].dropna().unique()
    comunes = candidatos_entreno["episode_id"].isin(episodios_prueba)
    entreno = candidatos_entreno.loc[~comunes]

    y_entreno = entreno["dano_alto"].astype(int)
    y_prueba = prueba["dano_alto"].astype(int)
    if y_entreno.nunique() != 2 or y_prueba.nunique() != 2:
        raise SystemExit("El entrenamiento y la prueba necesitan ejemplos de las dos clases.")

    x_entreno, x_prueba = entreno[variables], prueba[variables]
    modelo = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    referencia = DummyClassifier(strategy="most_frequent")
    modelo.fit(x_entreno, y_entreno)
    referencia.fit(x_entreno, y_entreno)

    resultados = {
        "origen": f"MongoDB {nombre_coleccion}",
        "daño_alto_si_supera_usd": umbral,
        "variables": variables,
        "filas_periodo": total_periodo,
        "filas_con_ambos_importes": len(datos),
        "filas_excluidas_por_cobertura": total_periodo - len(datos),
        "filas_entrenamiento_excluidas_por_episodio_compartido": int(comunes.sum()),
        "entrenamiento_enero_mayo": {"filas": len(entreno), "positivos": int(y_entreno.sum())},
        "prueba_junio_agosto": {"filas": len(prueba), "positivos": int(y_prueba.sum())},
        "referencia_clase_mayoritaria": evaluar_clasificador(referencia, x_prueba, y_prueba),
        "regresion_logistica_balanceada": evaluar_clasificador(modelo, x_prueba, y_prueba),
    }
    dump({"modelo": modelo, "variables": variables, "umbral_dano_usd": umbral}, salida, compress=3)
    print(json.dumps(resultados, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", type=Path, default=DATASETS,
        help="Carpeta de CSV de NOAA (por defecto, datasets junto al script).",
    )
    parser.add_argument("--salida", type=Path, default=CARPETA / "noaa_storm_events.json")
    parser.add_argument("--entrenar", action="store_true", help="Ejecutar la Tarea 4 desde MongoDB.")
    parser.add_argument("--mongo-uri", default="mongodb://127.0.0.1:27027/noaa_p2")
    parser.add_argument("--modelo-salida", type=Path, default=CARPETA / "modelo_danos.joblib")
    args = parser.parse_args()
    if args.entrenar:
        entrenar_modelo(args.mongo_uri, args.modelo_salida)
        return
    df = leer_csv(args.datasets)
    df["DANOS_PROPIEDAD_USD"] = df["DAMAGE_PROPERTY"].apply(parsear_danos)
    df["DANOS_CULTIVOS_USD"] = df["DAMAGE_CROPS"].apply(parsear_danos)
    df["DANOS_USD"] = df[["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD"]].sum(axis=1, min_count=1)
    analizar_datos(df)
    exportar(preprocesar(df), args.salida)


if __name__ == "__main__":
    main()
