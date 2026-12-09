// Ejecutar en mongosh conectado a noaa_p2.



//Queríamos saber qué estados o áreas tenían más registros en el periodo estudiado. 
// Texas quedó primero con 4.265, seguido de Illinois con 3.215. 
// Contamos registros de NOAA. 
// Un mismo episodio meteorológico puede generar varios registros si afecta a distintas zonas
const estados = db.eventos.aggregate([
  { $group: { _id: "$localizacion.estado", eventos: { $sum: 1 } } },
  { $sort: { eventos: -1, _id: 1 } },
  { $limit: 5 }
]).toArray();

// Comparamos dos medidas por mes. 
// Julio tuvo más registros, 11.884, y enero tuvo más fallecidos, 111. 
// El mes que encabeza el recuento de eventos es distinto del que encabeza la mortalidad
const meses = db.eventos.aggregate([
  { $group: {
      _id: { anio: "$tiempo.anio", mes: "$tiempo.mes" },
      eventos: { $sum: 1 },
      fallecidos: { $sum: "$impacto.mortalidad" }
  } },
  { $sort: { "_id.anio": 1, "_id.mes": 1 } }
]).toArray();

// El evento con más daños informados fue una inundación repentina en Hawái, con 1.010 millones de dólares. 
// De ese total, 1.000 millones corresponden a propiedades y 10 millones a cultivos.
//  La consulta ordena por el importe disponible en el fichero».
const mayoresDanos = db.eventos.aggregate([
  { $match: { "impacto.danos_reportados": true,
              "impacto.danos_usd": { $gt: 0 } } },
  { $sort: { "impacto.danos_usd": -1, _id: 1 } },
  { $limit: 5 },
  { $project: {
      tipo: "$evento.tipo", estado: "$localizacion.estado",
      usd: "$impacto.danos_usd",
      propiedad_usd: { $ifNull: ["$impacto.danos_propiedad_usd", null] },
      cultivos_usd: { $ifNull: ["$impacto.danos_cultivos_usd", null] }
  } }
]).toArray();

// En los registros EF3 hubo dos grupos de 11. 
// El grupo sin continuación registrada sumó 116 heridos y el grupo con continuación registrada sumó 49. 
// La consulta describe lo que ocurrió en esos grupos. Para saber si el traspaso influye en el número de heridos haría falta otro análisis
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
  { $sort: { "_id.escala": 1, "_id.traspaso": 1 } }
]).toArray();

print(JSON.stringify({ estados, meses, mayoresDanos, tornados }, null, 2));


// id en la salida: en las consultas con $group,
//  _id es el nombre del grupo, como TEXAS o { anio: 2026, mes: 7 }. 
// En el ranking de daños, cada fila sigue siendo un evento individual, 
// así que _id es el identificador del evento, como 1317872 para la inundación de Hawái