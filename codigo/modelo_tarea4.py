"""Práctica 2 APAAD (NOAA Storm Events). Tarea 4 (opcional): modelo que predice si un evento causará daños, con los datos de MongoDB."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"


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
    from joblib import dump
    from pymongo import MongoClient
    from sklearn.compose import make_column_transformer
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    # No se usan los importes ni las víctimas, que son consecuencias del evento
    categoricas = ["evento.tipo", "evento.fuente", "localizacion.estado", "localizacion.cz_type"]
    numericas = ["magnitud", "log_duracion"]
    variables = categoricas + numericas
    periodo = {"tiempo.anio": 2026, "tiempo.mes": {"$gte": 1, "$lte": 8}}
    # Solo eventos con los dos importes informados
    filtro = {
        **periodo,
        "impacto.danos_propiedad_usd": {"$type": "number"},
        "impacto.danos_cultivos_usd": {"$type": "number"},
    }
    campos = dict.fromkeys(categoricas + [
        "evento.magnitud", "tiempo.duracion_min", "tiempo.mes", "episode_id", "impacto.danos_usd",
    ], 1)
    campos["_id"] = 0

    # Lectura desde MongoDB; json_normalize aplana los subdocumentos en columnas
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as cliente:
        eventos = cliente.get_default_database(default="noaa_p2").eventos
        nombre_coleccion = eventos.full_name
        total_periodo = eventos.count_documents(periodo)
        datos = pd.json_normalize(list(eventos.find(filtro, campos).sort("_id", 1)))

    if datos.empty:
        raise SystemExit("No hay datos de enero a agosto de 2026 con ambos importes. Carga MongoDB primero.")

    # Etiqueta: 1 si el evento causó daños
    datos["con_danos"] = datos["impacto.danos_usd"].gt(0)
    # Sin magnitud -> 0; logaritmo de la duración por su asimetría
    magnitud = datos["evento.magnitud"] if "evento.magnitud" in datos else pd.Series(0.0, index=datos.index)
    datos["magnitud"] = magnitud.fillna(0)
    datos["log_duracion"] = np.log1p(datos["tiempo.duracion_min"].fillna(0).clip(lower=0))
    datos[categoricas] = datos[categoricas].fillna("DESCONOCIDO")

    # Partición temporal: entrenamiento enero-mayo y prueba junio-agosto
    prueba = datos.loc[datos["tiempo.mes"].ge(6)]
    candidatos_entreno = datos.loc[datos["tiempo.mes"].le(5)]
    # Episodios compartidos fuera del entrenamiento (data leakage)
    episodios_prueba = prueba["episode_id"].dropna().unique()
    comunes = candidatos_entreno["episode_id"].isin(episodios_prueba)
    entreno = candidatos_entreno.loc[~comunes]

    y_entreno = entreno["con_danos"].astype(int)
    y_prueba = prueba["con_danos"].astype(int)
    if y_entreno.nunique() != 2 or y_prueba.nunique() != 2:
        raise SystemExit("El entrenamiento y la prueba necesitan ejemplos de las dos clases.")

    x_entreno, x_prueba = entreno[variables], prueba[variables]
    # One-Hot para las categóricas y estandarización (Z-score) para las numéricas
    modelo = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), categoricas),
            (StandardScaler(), numericas),
        ),
        LogisticRegression(max_iter=2000),
    )
    # Referencia: siempre predice la clase mayoritaria
    referencia = DummyClassifier(strategy="most_frequent")
    modelo.fit(x_entreno, y_entreno)
    referencia.fit(x_entreno, y_entreno)

    resultados = {
        "origen": f"MongoDB {nombre_coleccion}",
        "etiqueta": "con_danos (danos_usd > 0)",
        "variables": variables,
        "filas_periodo": total_periodo,
        "filas_con_ambos_importes": len(datos),
        "filas_excluidas_por_cobertura": total_periodo - len(datos),
        "filas_entrenamiento_excluidas_por_episodio_compartido": int(comunes.sum()),
        "entrenamiento_enero_mayo": {"filas": len(entreno), "positivos": int(y_entreno.sum())},
        "prueba_junio_agosto": {"filas": len(prueba), "positivos": int(y_prueba.sum())},
        "referencia_clase_mayoritaria": evaluar_clasificador(referencia, x_prueba, y_prueba),
        "regresion_logistica": evaluar_clasificador(modelo, x_prueba, y_prueba),
    }
    dump({"modelo": modelo, "variables": variables}, salida, compress=3)
    print(json.dumps(resultados, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 27027: puerto de mongo_p2.sh (27017 en un MongoDB normal)
    parser.add_argument("--mongo-uri", default="mongodb://127.0.0.1:27027/noaa_p2")
    parser.add_argument("--modelo-salida", type=Path, default=RESULTADOS / "modelo_danos.joblib")
    args = parser.parse_args()
    entrenar_modelo(args.mongo_uri, args.modelo_salida)


if __name__ == "__main__":
    main()
