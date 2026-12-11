"""Práctica 2 APAAD (NOAA Storm Events). Tarea 1, primera parte: análisis exploratorio.

Lee el CSV de NOAA y muestra su tamaño, el tipo y los nulos de cada columna y los posibles
valores extremos por rango intercuartílico. Las funciones de lectura las reutilizan
preprocess.py y apendice_eda/eda_figuras.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CARPETA = Path(__file__).resolve().parent
DATASETS = CARPETA / "datasets"
# Códigos de MAGNITUDE_TYPE que indican viento (ráfaga o sostenido, estimado o medido)
TIPOS_MAGNITUD_VIENTO = ["EG", "ES", "MG", "MS"]


# 0. Carga del CSV
def leer_csv(carpeta):
    # usamos StormEvents_details-ftp_v1.0_d2026_c20261119.csv
    archivos = sorted(carpeta.glob("StormEvents_details-*.csv"))
    if not archivos:
        raise SystemExit(f"No hay CSV StormEvents_details-*.csv en {carpeta.resolve()}")
    print("Archivos NOAA:", ", ".join(archivo.name for archivo in archivos))
    # Int64 (con mayúscula) es el entero de pandas que admite nulos.
    # Los FIPS se leen como texto para no perder los ceros a la izquierda (01 no es 1).
    tipos = {"EVENT_ID": "Int64", "EPISODE_ID": "Int64", "STATE_FIPS": "string", "CZ_FIPS": "string"}
    # Si hubiera varios CSV, se juntan en un único DataFrame
    return pd.concat(
        [pd.read_csv(archivo, dtype=tipos, low_memory=False) for archivo in archivos],
        ignore_index=True,
    )


# Conversión de los daños a dólares
def parsear_danos(valor):
    # Pasa textos como "1.5K" o "2M" a dólares (K = miles, M = millones, B = miles de millones).
    # Vacío -> NaN (no informado). "0.00K" -> 0 (cero informado). No es lo mismo.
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
    # Si el texto no es un número válido o sale negativo, lo tratamos como no informado
    try:
        importe = float(s) * multiplicador
        return importe if np.isfinite(importe) and importe >= 0 else np.nan
    except ValueError:
        return np.nan


def cargar_datos(carpeta):
    # Lee el CSV y añade los daños en dólares (propiedad, cultivos y total)
    df = leer_csv(carpeta)
    df["DANOS_PROPIEDAD_USD"] = df["DAMAGE_PROPERTY"].apply(parsear_danos)
    df["DANOS_CULTIVOS_USD"] = df["DAMAGE_CROPS"].apply(parsear_danos)
    # min_count=1: si falta un importe se suma el otro; si faltan los dos, el total queda vacío (no 0)
    df["DANOS_USD"] = df[["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD"]].sum(axis=1, min_count=1)
    return df


# Análisis exploratorio
def mostrar_extremos(nombre, serie):
    # Método IQR: lo que queda fuera de [Q1 - 1,5·IQR, Q3 + 1,5·IQR] es un posible atípico.
    # Solo los contamos; no se eliminan porque pueden ser eventos reales.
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
    # Quitamos las columnas de daños que calculamos nosotros para describir solo las 51 del CSV
    columnas_auxiliares = ["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD", "DANOS_USD"]
    original = df.drop(columns=columnas_auxiliares)
    print(f"Filas: {len(original)} | Columnas del CSV: {len(original.columns)}")
    # Tabla con el tipo de cada columna, sus nulos y el porcentaje que representan
    nulos = original.isna().sum()
    resumen = pd.DataFrame({
        "tipo": original.dtypes.astype(str),
        "nulos": nulos,
        "% nulos": (100 * nulos / len(original)).round(2),
    })
    print(resumen.sort_values("nulos", ascending=False).to_string())
    print("\nPosibles valores extremos por rango intercuartílico")
    # MAGNITUDE mezcla viento (nudos) y granizo (pulgadas), así que se analizan por separado
    tipo = df["EVENT_TYPE"].str.strip().str.upper()
    viento = df["MAGNITUDE_TYPE"].isin(TIPOS_MAGNITUD_VIENTO)
    granizo = tipo.isin(["HAIL", "MARINE HAIL"])
    mostrar_extremos("Daños informados (USD)", df["DANOS_USD"])
    mostrar_extremos("Magnitud del viento (nudos)", df.loc[viento, "MAGNITUDE"])
    mostrar_extremos("Magnitud del granizo (pulgadas)", df.loc[granizo, "MAGNITUDE"])
    mostrar_extremos("Heridos directos", df["INJURIES_DIRECT"])
    mostrar_extremos("Fallecidos directos", df["DEATHS_DIRECT"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", type=Path, default=DATASETS,
        help="Carpeta de CSV de NOAA (por defecto, datasets junto al script).",
    )
    args = parser.parse_args()
    analizar_datos(cargar_datos(args.datasets))


if __name__ == "__main__":
    main()
