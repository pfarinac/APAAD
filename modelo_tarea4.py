"""Práctica 2 APAAD (NOAA Storm Events). Tarea 4 (opcional): modelo de aprendizaje.

Entrena en Python un clasificador de daños altos leyendo los datos ya cargados en MongoDB
(primero hay que ejecutar preprocess.py y cargar el JSON con mongo_p2.sh).
"""
import argparse
import json
from pathlib import Path

import pandas as pd


CARPETA = Path(__file__).resolve().parent


# Tarea 4. Modelo opcional a partir de MongoDB
def evaluar_clasificador(modelo, entradas, etiquetas):
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix,
        f1_score, precision_score, recall_score,
    )

    # predict da la clase (0/1); predict_proba la probabilidad de daño alto, que usa la AP
    predicciones = modelo.predict(entradas)
    puntuaciones = modelo.predict_proba(entradas)[:, 1]
    # exactitud: aciertos totales | precisión: de los marcados como daño alto, cuántos lo eran
    # sensibilidad: de los daños altos reales, cuántos detecta | AP: resumen de la curva precisión-sensibilidad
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
    # Los import van aquí para que el preprocesado normal no necesite sklearn ni pymongo
    from joblib import dump
    from pymongo import MongoClient
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    # Variables que se conocen al registrar el evento (no usamos el importe, que es lo que se quiere predecir)
    variables = ["evento.tipo", "localizacion.estado", "localizacion.cz_type"]
    # Mismo umbral que el nivel de daño Alto de la Tarea 1
    umbral = 250_000
    periodo = {"tiempo.anio": 2026, "tiempo.mes": {"$gte": 1, "$lte": 8}}
    # $type "number": solo eventos con los dos importes informados; sin ellos no sabemos si el daño fue alto
    filtro = {
        **periodo,
        "impacto.danos_propiedad_usd": {"$type": "number"},
        "impacto.danos_cultivos_usd": {"$type": "number"},
    }
    # Proyección: solo traemos de MongoDB los campos que hacen falta
    campos = dict.fromkeys(variables + ["tiempo.mes", "episode_id", "impacto.danos_usd"], 1)
    campos["_id"] = 0

    # Leemos los documentos de MongoDB con pymongo y json_normalize los aplana en columnas
    # ("evento.tipo", "localizacion.estado", ...) para tener un DataFrame
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as cliente:
        eventos = cliente.get_default_database(default="noaa_p2").eventos
        nombre_coleccion = eventos.full_name
        total_periodo = eventos.count_documents(periodo)
        datos = pd.json_normalize(list(eventos.find(filtro, campos).sort("_id", 1)))

    if datos.empty:
        raise SystemExit("No hay datos de enero a agosto de 2026 con ambos importes. Carga MongoDB primero.")

    # El importe solo define la etiqueta y queda fuera de las variables del modelo.
    datos["dano_alto"] = datos["impacto.danos_usd"].gt(umbral)
    # Partición temporal: entrenamos con enero-mayo y probamos con junio-agosto,
    # como si el modelo se usara después con eventos nuevos
    prueba = datos.loc[datos["tiempo.mes"].ge(6)]
    candidatos_entreno = datos.loc[datos["tiempo.mes"].le(5)]
    # Un episodio que cruza de mayo a junio quedaría en las dos partes; lo quitamos del
    # entrenamiento para evitar fuga de datos (data leakage)
    episodios_prueba = prueba["episode_id"].dropna().unique()
    comunes = candidatos_entreno["episode_id"].isin(episodios_prueba)
    entreno = candidatos_entreno.loc[~comunes]

    y_entreno = entreno["dano_alto"].astype(int)
    y_prueba = prueba["dano_alto"].astype(int)
    if y_entreno.nunique() != 2 or y_prueba.nunique() != 2:
        raise SystemExit("El entrenamiento y la prueba necesitan ejemplos de las dos clases.")

    x_entreno, x_prueba = entreno[variables], prueba[variables]
    # One-hot: una columna 0/1 por categoría. handle_unknown="ignore" evita un error si en la
    # prueba aparece un estado o tipo que no estaba en el entrenamiento.
    # class_weight="balanced": da más peso a la clase rara (daño alto, menos del 1 %) en vez
    # de hacer undersampling u oversampling.
    # El pipeline hace que el encoder se ajuste solo con el entrenamiento.
    modelo = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    # Referencia: siempre predice la clase mayoritaria (sin daño alto), para comparar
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
    # Se guarda el modelo entrenado (modelo_danos.joblib) para poder cargarlo después con joblib.load
    dump({"modelo": modelo, "variables": variables, "umbral_dano_usd": umbral}, salida, compress=3)
    print(json.dumps(resultados, ensure_ascii=False, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 27027 es el puerto del servidor que arranca mongo_p2.sh; con un MongoDB normal, usar 27017
    parser.add_argument("--mongo-uri", default="mongodb://127.0.0.1:27027/noaa_p2")
    parser.add_argument("--modelo-salida", type=Path, default=CARPETA / "modelo_danos.joblib")
    args = parser.parse_args()
    entrenar_modelo(args.mongo_uri, args.modelo_salida)


if __name__ == "__main__":
    main()
