"""Práctica 2 APAAD (NOAA Storm Events). Tarea 2: carga del JSON en MongoDB con mongoimport y comprobación con pymongo."""
import argparse
import shutil
import subprocess
from pathlib import Path

from pymongo import MongoClient


RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"


def cargar(uri, fichero):
    # Busca mongoimport en el PATH
    mongoimport = shutil.which("mongoimport")
    if mongoimport is None:
        raise SystemExit("No se encuentra mongoimport. Instala MongoDB Database Tools y añádelo al PATH.")
    # upsert: si se repite la carga no se duplican documentos
    subprocess.run(
        [mongoimport, "--uri", uri, "--collection", "eventos", "--file", str(fichero),
         "--mode", "upsert", "--stopOnError"],
        check=True,
    )


def verificar(uri, fichero):
    with open(fichero, encoding="utf-8") as f:
        lineas = sum(1 for linea in f if linea.strip())
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as cliente:
        eventos = cliente.get_default_database().eventos
        total = eventos.count_documents({})
        print("Líneas del JSON:", lineas)
        print("Documentos en MongoDB:", total)
        print("Inicios con tipo fecha:", eventos.count_documents({"tiempo.inicio": {"$type": "date"}}))
        print("Fines con tipo fecha:", eventos.count_documents({"tiempo.fin": {"$type": "date"}}))
        print("Registros sin daños informados:", eventos.count_documents({"impacto.danos_reportados": False}))
    if total != lineas:
        raise SystemExit("El total de documentos no coincide con el JSON.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 27027: puerto de mongo_p2.sh (27017 en un MongoDB normal)
    parser.add_argument("--mongo-uri", default="mongodb://127.0.0.1:27027/noaa_p2")
    parser.add_argument("--json", type=Path, default=RESULTADOS / "noaa_storm_events.json")
    parser.add_argument("--solo-verificar", action="store_true", help="No carga, solo comprueba la colección.")
    args = parser.parse_args()
    if not args.solo_verificar:
        cargar(args.mongo_uri, args.json)
    verificar(args.mongo_uri, args.json)


if __name__ == "__main__":
    main()
