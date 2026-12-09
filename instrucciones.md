

# terminal 1 : dejarlo abierta para hacer consultas y entrenamiento
# 1. Arrancar MongoDB

MONGOD="../practica_appad/mongodb/mongodb-macos-aarch64--8.0.38/bin/mongod" \
  bash mongo_p2.sh iniciar

# Cargar los eventos
# terminal 2
### Este comando lee noaa_storm_events.json, carga los eventos en noaa_p2.eventos y comprueba el recuento al terminar. tee muestra la salida en pantalla y también la guarda en verificacion_mongodb.txt, así ya generas uno de los archivos de la entrega.

**poner donde este vuestro zip de mongodb**
MONGOSH="../practica_appad/mongodb/mongosh-2.14.3-darwin-arm64/bin/mongosh" \
MONGOIMPORT="../practica_appad/mongodb/mongodb-database-tools-macos-arm64-100.20.1/bin/mongoimport" \
  bash mongo_p2.sh cargar 2>&1 | tee verificacion_mongodb.txt

**tiene que salir 63151 document(s) imported successfully. 0 document(s) failed to import**


# Ejecutar las 4 consultas:
**poned vuestra ruta**
MONGOSH="../practica_appad/mongodb/mongosh-2.14.3-darwin-arm64/bin/mongosh" \
  bash mongo_p2.sh consultas > resultados_consultas.json




## abrir consola 

bash mongo_p2.sh consola

## ejecutar consultas en la consola

load("consultas.js")

## salir 

poner exit 

