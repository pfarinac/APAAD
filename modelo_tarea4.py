"""Práctica 2 APAAD (NOAA Storm Events). Tarea 4 (opcional): modelo de aprendizaje.

Entrena en Python un clasificador que predice si un evento causará daños, leyendo los datos ya cargados en MongoDB
(primero hay que ejecutar preprocess.py y cargar el JSON con carga_mongodb.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CARPETA = Path(__file__).resolve().parent


# Tarea 4. Modelo opcional a partir de MongoDB
def evaluar_clasificador(modelo, entradas, etiquetas):
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix,
        f1_score, precision_score, recall_score,
    )

    # predict da la clase (0/1); predict_proba la probabilidad de que haya daños, que usa la AP
    predicciones = modelo.predict(entradas)
    puntuaciones = modelo.predict_proba(entradas)[:, 1]
    # exactitud: aciertos totales | precisión: de los eventos marcados con daños, cuántos los tuvieron
    # sensibilidad: de los eventos con daños reales, cuántos detecta | AP: resumen de la curva precisión-sensibilidad
    return {
        "exactitud": float(accuracy_score(etiquetas, predicciones)),
        "precision": float(precision_score(etiquetas, predicciones, zero_division=0)),
        "sensibilidad": float(recall_score(etiquetas, predicciones, zero_division=0)),
        "f1": float(f1_score(etiquetas, predicciones, zero_division=0)),
        "precision_promedio_ap": float(average_precision_score(etiquetas, puntuaciones)),
        "matriz_confusion": confusion_matrix(etiquetas, predicciones, labels=[0, 1]).tolist(),
    }

def entrenar_modelo(uri, salida):
    """Tarea 4: predice si un evento causará daños a partir de eventos almacenados en MongoDB."""
    from joblib import dump
    from pymongo import MongoClient
    from sklearn.compose import make_column_transformer
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    # Variables que describen el evento (no usamos los importes, que es lo que se quiere predecir,
    # ni las víctimas, que dependen de las mismas consecuencias)
    categoricas = ["evento.tipo", "evento.fuente", "localizacion.estado", "localizacion.cz_type"]
    numericas = ["magnitud", "log_duracion"]
    variables = categoricas + numericas
    periodo = {"tiempo.anio": 2026, "tiempo.mes": {"$gte": 1, "$lte": 8}}
    # $type "number": solo eventos con los dos importes informados; si falta alguno no sabemos
    # con seguridad si hubo daños
    filtro = {
        **periodo,
        "impacto.danos_propiedad_usd": {"$type": "number"},
        "impacto.danos_cultivos_usd": {"$type": "number"},
    }
    # Proyección: solo traemos de MongoDB los campos que hacen falta
    campos = dict.fromkeys(categoricas + [
        "evento.magnitud", "tiempo.duracion_min", "tiempo.mes", "episode_id", "impacto.danos_usd",
    ], 1)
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

    # Etiqueta: 1 si el evento causó daños (más de 0 USD). El importe solo sirve para construirla.
    datos["con_danos"] = datos["impacto.danos_usd"].gt(0)
    # Faltantes: los eventos sin magnitud (inundaciones, tornados...) se quedan con 0.
    # La duración es muy asimétrica, así que usamos su logaritmo (log(1 + minutos)).
    magnitud = datos["evento.magnitud"] if "evento.magnitud" in datos else pd.Series(0.0, index=datos.index)
    datos["magnitud"] = magnitud.fillna(0)
    datos["log_duracion"] = np.log1p(datos["tiempo.duracion_min"].fillna(0).clip(lower=0))
    datos[categoricas] = datos[categoricas].fillna("DESCONOCIDO")

    # Partición temporal: entrenamos con enero-mayo y probamos con junio-agosto,
    # como si el modelo se usara después con eventos nuevos
    prueba = datos.loc[datos["tiempo.mes"].ge(6)]
    candidatos_entreno = datos.loc[datos["tiempo.mes"].le(5)]
    # Un episodio que cruza de mayo a junio quedaría en las dos partes; lo quitamos del
    # entrenamiento para evitar fuga de datos (data leakage)
    episodios_prueba = prueba["episode_id"].dropna().unique()
    comunes = candidatos_entreno["episode_id"].isin(episodios_prueba)
    entreno = candidatos_entreno.loc[~comunes]

    y_entreno = entreno["con_danos"].astype(int)
    y_prueba = prueba["con_danos"].astype(int)
    if y_entreno.nunique() != 2 or y_prueba.nunique() != 2:
        raise SystemExit("El entrenamiento y la prueba necesitan ejemplos de las dos clases.")

    x_entreno, x_prueba = entreno[variables], prueba[variables]
    # One-Hot Encoding para las categóricas (no tienen orden); handle_unknown="ignore" evita un
    # error si en la prueba aparece una categoría nueva. Las numéricas se estandarizan
    # (media 0 y desviación 1) para que la escala no pese en la regresión logística.
    # El pipeline hace que el encoder y el escalado se ajusten solo con el entrenamiento.
    modelo = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), categoricas),
            (StandardScaler(), numericas),
        ),
        LogisticRegression(max_iter=2000),
    )
    # Referencia: siempre predice la clase mayoritaria (sin daños), para comparar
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
    # Se guarda el modelo entrenado (modelo_danos.joblib) para poder cargarlo después con joblib.load
    dump({"modelo": modelo, "variables": variables}, salida, compress=3)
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
