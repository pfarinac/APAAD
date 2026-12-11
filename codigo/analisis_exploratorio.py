"""Práctica 2 APAAD (NOAA Storm Events). Tarea 1: análisis exploratorio del CSV."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# El código está en codigo/; el CSV va en datasets/ y las salidas en resultados/
RAIZ = Path(__file__).resolve().parent.parent
DATASETS = RAIZ / "datasets"
RESULTADOS = RAIZ / "resultados"
# Códigos de MAGNITUDE_TYPE de viento
TIPOS_MAGNITUD_VIENTO = ["EG", "ES", "MG", "MS"]


# 0. Carga del CSV
def leer_csv(carpeta):
    # usamos StormEvents_details-ftp_v1.0_d2026_c20261119.csv
    archivos = sorted(carpeta.glob("StormEvents_details-*.csv"))
    if not archivos:
        raise SystemExit(f"No hay CSV StormEvents_details-*.csv en {carpeta.resolve()}")
    print("Archivos NOAA:", ", ".join(archivo.name for archivo in archivos))
    # FIPS como texto para no perder los ceros a la izquierda
    tipos = {"EVENT_ID": "Int64", "EPISODE_ID": "Int64", "STATE_FIPS": "string", "CZ_FIPS": "string"}
    return pd.concat(
        [pd.read_csv(archivo, dtype=tipos, low_memory=False) for archivo in archivos],
        ignore_index=True,
    )


# Función auxiliar para parsear daños (K, M, B) a dólares
def parsear_danos(valor):
    # Vacío -> NaN (no informado); 0.00K -> 0 (cero informado)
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


def cargar_datos(carpeta):
    df = leer_csv(carpeta)
    df["DANOS_PROPIEDAD_USD"] = df["DAMAGE_PROPERTY"].apply(parsear_danos)
    df["DANOS_CULTIVOS_USD"] = df["DAMAGE_CROPS"].apply(parsear_danos)
    # min_count=1: si faltan los dos importes el total queda vacío
    df["DANOS_USD"] = df[["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD"]].sum(axis=1, min_count=1)
    return df


# 1. Análisis exploratorio
def mostrar_extremos(nombre, serie):
    # Detección de outliers mediante rango intercuartílico (IQR)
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
    # MAGNITUDE mezcla viento (nudos) y granizo (pulgadas)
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
        help="Carpeta de CSV de NOAA (por defecto, datasets/).",
    )
    args = parser.parse_args()
    analizar_datos(cargar_datos(args.datasets))


if __name__ == "__main__":
    main()
