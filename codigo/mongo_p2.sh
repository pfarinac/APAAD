
# Arranca, carga y comprueba la base de datos local de la práctica.
set -euo pipefail

proyecto="$(cd "$(dirname "$0")" && pwd -P)"
datos="$proyecto/.mongodb"
json="$proyecto/../resultados/noaa_storm_events.json"
puerto="${APAAD_MONGO_PORT:-27027}"
uri="mongodb://127.0.0.1:$puerto/noaa_p2"
mongo_local="$proyecto/../../practica_appad/mongodb"
mongod="${MONGOD:-$(command -v mongod || printf '%s' "$mongo_local/mongodb-macos-aarch64--8.0.38/bin/mongod")}"
mongosh="${MONGOSH:-$(command -v mongosh || printf '%s' "$mongo_local/mongosh-2.14.3-darwin-arm64/bin/mongosh")}"
mongoimport="${MONGOIMPORT:-$(command -v mongoimport || printf '%s' "$mongo_local/mongodb-database-tools-macos-arm64-100.20.1/bin/mongoimport")}"

verificar_servidor() {
    local ruta_servidor
    ruta_servidor="$("$mongosh" "$uri" --quiet --eval '
        print(db.adminCommand({ getCmdLineOpts: 1 }).parsed.storage.dbPath)
    ')" || {
        printf 'Arranca MongoDB con bash mongo_p2.sh iniciar en otra terminal.\n' >&2
        return 1
    }
    if [[ "$ruta_servidor" != "$datos" ]]; then
        printf 'El servidor del puerto %s no utiliza %s.\n' "$puerto" "$datos" >&2
        return 1
    fi
}

verificar_carga() {
    local esperados
    esperados="$(awk 'NF { total++ } END { print total + 0 }' "$json")"
    "$mongosh" "$uri" --quiet --eval "
        const eventos = db.getCollection('eventos');
        const total = eventos.countDocuments({});
        printjson({
            base: db.getName(),
            coleccion: eventos.getName(),
            esperados: $esperados,
            documentos: total,
            fechas_inicio_bson: eventos.countDocuments({ 'tiempo.inicio': { \$type: 'date' } }),
            fechas_fin_bson: eventos.countDocuments({ 'tiempo.fin': { \$type: 'date' } }),
            danos_sin_informar: eventos.countDocuments({ 'impacto.danos_reportados': false }),
            marinos: eventos.countDocuments({ 'evento.tipo': /^MARINE /, 'evento.macro_categoria': 'Marino y Costero' }),
            ejemplo: eventos.findOne({ _id: 1318326 }, { 'evento.narrativa': 0 })
        });
        if (total !== $esperados) {
            print('El total de documentos no coincide con el JSON.');
            quit(1);
        }
    "
}

case "${1:-}" in
    iniciar)
        mkdir -p "$datos"
        exec "$mongod" --dbpath "$datos" --bind_ip 127.0.0.1 --port "$puerto"
        ;;
    cargar)
        verificar_servidor
        "$mongoimport" --uri "$uri" --collection eventos --file "$json" --mode upsert --stopOnError
        verificar_carga
        ;;
    verificar)
        verificar_servidor
        verificar_carga
        ;;
    consultas)
        verificar_servidor
        exec "$mongosh" "$uri" --quiet --file "$proyecto/consultas.js"
        ;;
    consola)
        verificar_servidor
        exec "$mongosh" "$uri"
        ;;
    *)
        printf 'Uso: bash mongo_p2.sh {iniciar|cargar|verificar|consultas|consola}\n' >&2
        exit 2
        ;;
esac
