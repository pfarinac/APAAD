# Apéndice: estudio exploratorio de los datos (EDA) de NOAA Storm Events 2026.
# Genera las figuras PNG del apéndice y un resumen con las cifras que se citan en el texto.
# Uso: python eda_figuras.py --datasets <carpeta con el CSV> --salida <carpeta de figuras>
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # sin ventana: solo guardamos los PNG
import matplotlib.pyplot as plt
import seaborn as sns

# Reutilizamos las funciones de preprocess.py para que las cifras coincidan con la memoria.
# preprocess.py está en la carpeta de arriba (este script va aparte, en apendice_eda/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preprocess as pp

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", type=Path, required=True)
ap.add_argument("--salida", type=Path, required=True)
args = ap.parse_args()
args.salida.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)
resumen = {}

def guardar(nombre):
    plt.tight_layout()
    plt.savefig(args.salida / nombre, dpi=150)
    plt.close()

# Datos en bruto (antes de limpiar) y datos ya preprocesados.
crudo = pp.leer_csv(args.datasets)
crudo["DANOS_PROPIEDAD_USD"] = crudo["DAMAGE_PROPERTY"].apply(pp.parsear_danos)
crudo["DANOS_CULTIVOS_USD"] = crudo["DAMAGE_CROPS"].apply(pp.parsear_danos)
crudo["DANOS_USD"] = crudo[["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD"]].sum(axis=1, min_count=1)
df = pp.preprocesar(crudo.copy())

# A1. Porcentaje de nulos por columna (solo las que tienen alguno).
nulos = (100 * crudo.drop(columns=["DANOS_PROPIEDAD_USD", "DANOS_CULTIVOS_USD", "DANOS_USD"]).isna().mean())
nulos = nulos[nulos > 0].sort_values()
plt.figure(figsize=(7, 6))
colores = ["#c0392b" if v > 90 else "#e67e22" if v > 30 else "#2980b9" for v in nulos]
plt.barh(nulos.index, nulos.values, color=colores)
plt.xlabel("% de valores nulos")
plt.title("Valores nulos por columna del CSV")
for i, v in enumerate(nulos.values):
    plt.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=7)
guardar("A1_nulos_por_columna.png")
resumen["columnas_con_nulos"] = int(len(nulos))
resumen["columnas_mas_90"] = int((nulos > 90).sum())

# A2. Balance de clases: eventos por macrocategoría y top 15 de tipos.
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
macro = df["MACRO_EVENTO"].value_counts()
ax[0].barh(macro.index[::-1], macro.values[::-1], color="#2980b9")
ax[0].set_title("Registros por macrocategoría")
ax[0].set_xlabel("Registros")
tipos = df["EVENT_TYPE"].value_counts().head(15)
ax[1].barh(tipos.index[::-1], tipos.values[::-1], color="#16a085")
ax[1].set_title("15 tipos de evento más frecuentes")
ax[1].set_xlabel("Registros")
guardar("A2_balance_tipos_evento.png")
resumen["macro"] = macro.to_dict()
resumen["top_tipos"] = tipos.head(5).to_dict()
resumen["n_tipos"] = int(df["EVENT_TYPE"].nunique())

# A3. Distribución de daños: muy asimétrica, por eso se usa escala logarítmica.
danos = df["DANOS_USD"].dropna()
positivos = danos[danos > 0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
nivel = df["NIVEL_DANO"].astype("string").fillna("Sin informar").value_counts()
orden = [c for c in ["Sin informar", "Sin daños", "Bajo", "Medio", "Alto"] if c in nivel]
ax[0].bar(orden, nivel[orden].values, color=["#95a5a6", "#bdc3c7", "#f1c40f", "#e67e22", "#c0392b"][-len(orden):])
ax[0].set_title("Registros por nivel de daño")
ax[0].set_ylabel("Registros")
for i, c in enumerate(orden):
    ax[0].text(i, nivel[c], f"{nivel[c]:,}".replace(",", "."), ha="center", va="bottom", fontsize=8)
ax[1].hist(np.log10(positivos), bins=40, color="#8e44ad")
ax[1].set_title("Daños > 0 USD (escala log10)")
ax[1].set_xlabel("log10(daños en USD)")
ax[1].set_ylabel("Registros")
guardar("A3_distribucion_danos.png")
resumen["nivel_dano"] = nivel.to_dict()
resumen["danos_media"] = float(danos.mean()); resumen["danos_mediana"] = float(danos.median())
resumen["danos_pos_mediana"] = float(positivos.median()); resumen["danos_max"] = float(danos.max())
resumen["pct_alto_sobre_informados"] = float(100 * (danos > 250_000).mean())

# A4. Boxplots de magnitud (viento y granizo por separado por tener unidades distintas).
viento = df.loc[df["MAGNITUDE_TYPE"].isin(pp.TIPOS_MAGNITUD_VIENTO), "MAGNITUDE"].dropna()
granizo = df.loc[df["EVENT_TYPE"].isin(["HAIL", "MARINE HAIL"]), "MAGNITUDE"].dropna()
fig, ax = plt.subplots(1, 3, figsize=(11, 4))
ax[0].boxplot(viento, vert=True, flierprops=dict(marker=".", markersize=3, alpha=0.4))
ax[0].set_title("Viento (nudos)"); ax[0].set_xticks([])
ax[1].boxplot(granizo, vert=True, flierprops=dict(marker=".", markersize=3, alpha=0.4))
ax[1].set_title("Granizo (pulgadas)"); ax[1].set_xticks([])
dur = df["DURACION_MIN"].dropna()
ax[2].boxplot(np.log10(dur + 1), vert=True, flierprops=dict(marker=".", markersize=3, alpha=0.4))
ax[2].set_title("Duración (log10 de minutos + 1)"); ax[2].set_xticks([])
fig.suptitle("Diagramas de caja: valores atípicos según el criterio IQR")
guardar("A4_boxplots_magnitud_duracion.png")
resumen["viento_desc"] = viento.describe().round(2).to_dict()
resumen["granizo_desc"] = granizo.describe().round(2).to_dict()
resumen["duracion_mediana"] = float(dur.median()); resumen["duracion_max_dias"] = float(dur.max() / 1440)

# A5. Matriz de correlación entre variables numéricas (Spearman, robusta a valores extremos).
num = pd.DataFrame({
    "fallecidos": df["MORTALIDAD"], "heridos": df["HERIDOS"],
    "daños_prop": df["DANOS_PROPIEDAD_USD"], "daños_cult": df["DANOS_CULTIVOS_USD"],
    "magnitud": df["MAGNITUDE"], "duración": df["DURACION_MIN"],
    "escala_EF": df["ESCALA_EF_COD"], "latitud": df["BEGIN_LAT"], "longitud": df["BEGIN_LON"],
})
corr = num.corr(method="spearman")
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
plt.title("Correlación de Spearman entre variables numéricas")
guardar("A5_matriz_correlacion.png")
resumen["corr"] = corr.round(2).to_dict()

# A6. Patrón temporal: registros por mes y por hora de inicio.
hora = (pd.to_numeric(crudo["BEGIN_TIME"], errors="coerce") // 100)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mes = df["MES"].value_counts().sort_index()
nombres = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago"]
ax[0].bar([nombres[m - 1] for m in mes.index], mes.values, color="#2980b9")
ax0b = ax[0].twinx()
fall = df.groupby("MES")["MORTALIDAD"].sum()
ax0b.plot([nombres[m - 1] for m in fall.index], fall.values, color="#c0392b", marker="o")
ax0b.set_ylabel("Fallecidos", color="#c0392b"); ax0b.grid(False)
ax[0].set_title("Registros (barras) y fallecidos (línea) por mes")
ax[0].set_ylabel("Registros")
h = hora.value_counts().sort_index()
ax[1].bar(h.index, h.values, color="#16a085")
ax[1].set_title("Registros por hora local de inicio")
ax[1].set_xlabel("Hora"); ax[1].set_xticks(range(0, 24, 2))
guardar("A6_patron_temporal.png")
resumen["hora_pico"] = int(h.idxmax()); resumen["hora_min"] = int(h.idxmin())

# Tabla de estadísticos descriptivos para el texto.
desc = num[["fallecidos", "heridos", "daños_prop", "magnitud", "duración"]].describe().T.round(2)
desc.to_csv(args.salida / "estadisticos_descriptivos.csv")
resumen["describe"] = desc.to_dict()
(args.salida / "resumen_eda.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1, default=str))
print("Figuras guardadas en", args.salida)
