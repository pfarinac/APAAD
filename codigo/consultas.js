// Ejecutar en mongosh conectado a noaa_p2.

// 3.1 Regiones más afectadas
// Queríamos saber qué regiones son las más afectadas, no solo dónde hay más registros.
// El Oeste tuvo 6.976 registros, pero 280 fallecidos y 3.467 millones de dólares en daños.
// El Sur tuvo 25.790 registros, 155 fallecidos y 458 millones.
// Los 2.944 registros sin región (áreas marinas y territorios) quedan fuera.
const regiones = db.eventos.aggregate([
  { $match: { "localizacion.region": { $exists: true } } },
  { $group: {
      _id: "$localizacion.region",
      eventos: { $sum: 1 },
      fallecidos: { $sum: "$impacto.mortalidad" },
      heridos: { $sum: "$impacto.heridos" },
      danos_usd: { $sum: "$impacto.danos_usd" },
      danos_altos: { $sum: { $cond: [
        { $eq: ["$impacto.nivel_dano", "Alto"] }, 1, 0] } }
  } },
  { $sort: { danos_usd: -1 } }
]).toArray();

// 3.2 Evolución mensual de eventos y fallecidos
// Comparamos dos medidas por mes.
// Julio tuvo más registros, 11.884, y enero tuvo más fallecidos, 111.
// El mes que encabeza el recuento de eventos es distinto del que encabeza la mortalidad.
const meses = db.eventos.aggregate([
  { $group: {
      _id: { anio: "$tiempo.anio", mes: "$tiempo.mes" },
      eventos: { $sum: 1 },
      fallecidos: { $sum: "$impacto.mortalidad" }
  } },
  { $sort: { "_id.anio": 1, "_id.mes": 1 } },
  { $project: { _id: 0, anio: "$_id.anio", mes: "$_id.mes",
                eventos: 1, fallecidos: 1 } }
]).toArray();

// 3.3 Eventos con mayores daños
// El evento con más daños informados fue una inundación repentina en Hawái, con 1.010 millones de dólares.
// De ese total, 1.000 millones corresponden a propiedades y 10 millones a cultivos.
// La consulta ordena por el importe disponible en el fichero.
const mayoresDanos = db.eventos.aggregate([
  { $match: { "impacto.danos_reportados": true,
              "impacto.danos_usd": { $gt: 0 } } },
  { $sort: { "impacto.danos_usd": -1, _id: 1 } },
  { $limit: 5 },
  { $project: {
      tipo: "$evento.tipo", estado: "$localizacion.estado",
      usd: "$impacto.danos_usd",
      propiedad_usd: "$impacto.danos_propiedad_usd",
      cultivos_usd: "$impacto.danos_cultivos_usd"
  } }
]).toArray();

// 3.4 Tornados: víctimas por escala EF y traspaso
// En los registros EF3 hubo dos grupos de 11.
// El grupo sin continuación registrada sumó 116 heridos y el grupo con continuación registrada sumó 49.
// La consulta describe lo que ocurrió en esos grupos. Para saber si el traspaso influye en el número de heridos haría falta otro análisis.
const tornados = db.eventos.aggregate([
  { $match: { "evento.tipo": "TORNADO" } },
  { $group: {
      _id: {
        escala: { $ifNull: ["$evento.escala_ef", "Sin dato"] },
        traspaso: "$evento.traspaso"
      },
      registros: { $sum: 1 },
      fallecidos: { $sum: "$impacto.mortalidad" },
      heridos: { $sum: "$impacto.heridos" }
  } },
  { $sort: { "_id.escala": 1, "_id.traspaso": 1 } },
  { $project: { _id: 0,
      escala: "$_id.escala", traspaso: "$_id.traspaso",
      registros: 1, fallecidos: 1, heridos: 1 } }
]).toArray();

print(JSON.stringify({ regiones, meses, mayoresDanos, tornados }, null, 2));

// _id en la salida: en las consultas con $group,
// _id es el nombre del grupo, como Oeste o { anio: 2026, mes: 7 }.
// Cuando el _id es compuesto, el último $project lo aplana en campos para leer mejor la salida.
// En el ranking de daños, cada fila sigue siendo un evento individual,
// así que _id es el identificador del evento, como 1317872 para la inundación de Hawái.
