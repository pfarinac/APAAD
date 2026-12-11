# Práctica 2 APAAD: NOAA Storm Events en MongoDB

Preprocesado en Python, carga en MongoDB, consultas con el pipeline de agregación y un modelo de aprendizaje opcional sobre los eventos de NOAA Storm Events de enero a agosto de 2026.

## Estructura

```
codigo/        scripts, consultas y notebook
resultados/    JSON cargado en MongoDB, modelo entrenado y salidas de cada paso
datasets/      CSV de NOAA (no se sube al repositorio)
```

| Fichero | Qué hace | Tarea |
|---|---|---|
| `codigo/analisis_exploratorio.py` | Análisis exploratorio del CSV: tamaño, tipos, nulos y atípicos por IQR | 1 |
| `codigo/preprocess.py` | Limpieza, transformación y exportación a `resultados/noaa_storm_events.json` | 1 |
| `codigo/apendice_eda/eda_figuras.py` | Gráficas del estudio exploratorio (figuras A1 a A6 del apéndice) | 1 (apéndice) |
| `codigo/carga_mongodb.py` | Carga el JSON con mongoimport y comprueba la carga con pymongo (cualquier sistema) | 2 |
| `codigo/mongo_p2.sh` | Arranca un MongoDB propio de la práctica, carga el JSON y lanza las consultas (Mac y Linux) | 2 y 3 |
| `codigo/consultas.js` | Las cuatro consultas con el pipeline de agregación | 3 |
| `codigo/modelo_tarea4.py` | Modelo de aprendizaje que lee los datos de MongoDB con pymongo | 4 (opcional) |
| `codigo/practica2.ipynb` | Notebook que ejecuta todo lo anterior en orden | todas |
| `resultados/noaa_storm_events.json` | Datos ya preprocesados, un documento por línea, listos para MongoDB | 2 |
| `resultados/modelo_danos.joblib` | Modelo entrenado de la Tarea 4 | 4 |
| `resultados/resultados_*.json/txt`, `resultados/verificacion_mongodb.txt` | Salidas guardadas de cada paso | |

Los scripts buscan el CSV en `datasets/` y escriben en `resultados/` por defecto, así que se pueden lanzar desde cualquier carpeta. Los comandos de abajo se ejecutan desde la raíz del repositorio.

En Windows, para que las tildes salgan bien al guardar la salida en un fichero con `>`, ejecuta antes `$env:PYTHONIOENCODING="utf-8"` (PowerShell) o `set PYTHONIOENCODING=utf-8` (CMD).

## Antes de empezar

1. **Python** (probado con 3.14) y las librerías:

   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Mac y Linux
   pip install pandas numpy pymongo scikit-learn joblib matplotlib seaborn jupyter
   ```

   `requirements.txt` tiene las versiones con las que empezamos. Con Python 3.12 o superior puede que no se instalen exactamente esas, y en ese caso basta con el `pip install` de arriba.

2. **El CSV**: `StormEvents_details-ftp_v1.0_d2026_c20261119.csv` en la carpeta `datasets/` de la raíz del repositorio. Git no lo sube (`*.csv` está en `.gitignore`).

3. **MongoDB**: el servidor (`mongod`), `mongosh` y MongoDB Database Tools (`mongoimport`), con los tres en el PATH. Hay dos formas de tener un servidor arrancado:
   - Un MongoDB instalado como servicio, que escucha en el puerto **27017**.
   - El servidor propio de la práctica con `bash codigo/mongo_p2.sh iniciar`, que escucha en el puerto **27027** y guarda los datos en `codigo/.mongodb/`.

   En los comandos de abajo, `URI` es `mongodb://127.0.0.1:27017/noaa_p2` o `mongodb://127.0.0.1:27027/noaa_p2` según el caso.

## Opción 1: todo con el notebook

Funciona igual en Windows, Mac y Linux.

```
python -m jupyter notebook codigo/practica2.ipynb
```

En la celda de configuración se ajustan `DATASETS` y `MONGO_URI`. Después, Run → Run All Cells (tarda unos 2 minutos). El notebook ejecuta en orden `analisis_exploratorio.py`, `apendice_eda/eda_figuras.py`, `preprocess.py`, `carga_mongodb.py`, `consultas.js` (con mongosh) y `modelo_tarea4.py`.

Si los datos ya estaban cargados, mongoimport dice "0 document(s) imported". No es un error: no había nada que cambiar, y la celda siguiente confirma los 63.151 documentos.

## Opción 2: paso a paso con los scripts

### Tarea 1. Análisis exploratorio y preprocesado

Análisis exploratorio (tamaño, tipos, nulos y atípicos por IQR):

```
python codigo/analisis_exploratorio.py > resultados/resultados_analisis_exploratorio.txt
```

Limpieza, transformación y exportación a `resultados/noaa_storm_events.json`:

```
python codigo/preprocess.py > resultados/resultados_preprocesado.txt
```

Las gráficas del apéndice:

```
python codigo/apendice_eda/eda_figuras.py --datasets datasets --salida codigo/apendice_eda
```

### Tarea 2. Carga en MongoDB

Con el script de carga, en cualquier sistema (importa con mongoimport y comprueba el recuento y las fechas con pymongo):

```
python codigo/carga_mongodb.py --mongo-uri URI
```

Con `--solo-verificar` solo hace la comprobación. También se puede lanzar mongoimport a mano:

```
mongoimport --uri URI --collection eventos --file resultados/noaa_storm_events.json --mode upsert
```

`--mode upsert` hace que, si se repite la carga, se actualicen los documentos con el mismo `_id` en vez de duplicarlos.

En Mac y Linux, con el servidor propio de la práctica (dos terminales):

```
# Terminal 1: deja el servidor abierto
bash codigo/mongo_p2.sh iniciar

# Terminal 2: carga y comprueba el recuento
bash codigo/mongo_p2.sh cargar 2>&1 | tee resultados/verificacion_mongodb.txt
```

Si los ejecutables no están en el PATH, se indican con `MONGOD=...`, `MONGOSH=...` y `MONGOIMPORT=...` delante del comando. `mongo_p2.sh` comprueba que el servidor sea el suyo, así que no funciona con un MongoDB instalado como servicio. En ese caso, usa mongoimport directamente.

También se puede importar desde **MongoDB Compass**: conectar al servidor, crear la base `noaa_p2` con la colección `eventos` y, dentro de la colección, usar Add Data → Import JSON or CSV file con `resultados/noaa_storm_events.json`. Compass reconoce el formato de un documento por línea y convierte los `$date` en fechas (probado: 63.151 documentos y las mismas consultas).

### Tarea 3. Consultas

Las consultas se pueden ejecutar de varias formas:

- **Con mongosh desde la terminal**, guardando la salida:

  ```
  mongosh URI --quiet --file codigo/consultas.js > resultados/resultados_consultas.json
  ```

  En Mac y Linux, con el servidor propio: `bash codigo/mongo_p2.sh consultas > resultados/resultados_consultas.json`.

- **Dentro de la consola de mongosh**:

  ```
  mongosh URI          # o: bash codigo/mongo_p2.sh consola
  load("codigo/consultas.js")
  exit
  ```

- **En MongoDB Compass**, como en las capturas de la memoria: abrir `noaa_p2.eventos` → pestaña Aggregations → TEXT, pegar el array del pipeline de cada consulta (lo que va dentro de `aggregate(...)` en `codigo/consultas.js`) y pulsar Run.

- **Con el notebook**: celda de la Tarea 3.

### Tarea 4. Modelo (opcional)

Con los datos ya cargados en MongoDB:

```
python codigo/modelo_tarea4.py --mongo-uri URI
```

Muestra las métricas por pantalla y guarda el modelo en `resultados/modelo_danos.joblib`. Para guardar también las métricas:

```
python codigo/modelo_tarea4.py --mongo-uri URI > resultados/resultados_modelo.json
```

El modelo entrenado se puede cargar después con:

```python
from joblib import load
modelo = load("resultados/modelo_danos.joblib")["modelo"]
```
