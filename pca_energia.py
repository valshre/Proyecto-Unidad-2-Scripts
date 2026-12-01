# -*- coding: utf-8 -*-
"""
03_pca_energia.py  -  Estabilidad de red eléctrica (smart_grid_energy_clean.db)

La base NO trae etiqueta (E-17 del reporte). Se define a partir de corriente_a (hipótesis por confirmar con el docente):
    Clase 2  Sobrecarga crítica : corriente_a >  UMBRAL_CRITICO_A   (94.3 A, propuesto en el reporte)
    Clase 1  Carga elevada      : UMBRAL_ELEVADO_A < corriente_a <= UMBRAL_CRITICO_A   (63 A ~ media + 1 desv. est.)
    Clase 0  Carga nominal      : corriente_a <= UMBRAL_ELEVADO_A
=> FUGA DIRECTA: corriente_a NO puede ser predictora en la Fase 3 (sí se usa en el PCA descriptivo, que no predice).
   consumo_kwh tiene r = 0.80 con corriente_a: se conserva pero se mide su dependencia en la Fase 3 (ablación).

Qué hace:
  1. Une lecturas + subestaciones + clima (clima promediado por zona y hora, como decidió E-15) y crea la etiqueta.
  2. Parte 60/20/20 de forma TEMPORAL por hora_idx (train = primeras horas, test = últimas).
  3. Verifica fugas.  4. PCA con train (a) sobre las 4 variables físicas y (b) ampliado.
  5. Guarda energia_modelado.db y el informe .docx.

Uso: python 03_pca_energia.py --db smart_grid_energy_clean.db --salida salidas_energia --max-filas 1500000
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from utils_proyecto import (SEED, COLORES, ensure_dir, leer_sql, guardar_tablas, split_temporal, chequeo_fugas,
                            ajustar_pca, tabla_varianza, tabla_loadings, figuras_pca, separacion_por_pc,
                            Informe, guardar_manifest, pct)

# ------------------------- SUPUESTOS EDITABLES (confirmar con el docente) -------------------------
UMBRAL_CRITICO_A = 94.3     # E-02/E-17 del reporte
UMBRAL_ELEVADO_A = 63.0     # media (45.07) + 1 desv. est. (17.82) ~ 62.9 A   <- supuesto propio
PALABRA_ZONA_INDUSTRIAL = "industrial"
# ---------------------------------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="smart_grid_energy_clean.db")
ap.add_argument("--salida", default="salidas_energia")
ap.add_argument("--max-filas", type=int, default=1_500_000, help="0 = todas las lecturas")
args = ap.parse_args()
OUT = ensure_dir(args.salida)
FIG = ensure_dir(os.path.join(OUT, "figuras"))

# ---------------------------------------------------------------------------------------
# 1. Lectura y unión
# ---------------------------------------------------------------------------------------
print("Leyendo lecturas...")
n_total = leer_sql(args.db, "SELECT COUNT(*) AS n FROM lecturas_medidores")["n"][0]
k = 1 if args.max_filas in (0, None) else max(1, int(np.ceil(n_total / args.max_filas)))
lec = leer_sql(args.db, f"""
    SELECT lectura_id, substation_id, zona, hora_idx, voltaje_v_num, corriente_a, factor_potencia, consumo_kwh
    FROM lecturas_medidores WHERE lectura_id % {k} = 0""")
sub = leer_sql(args.db, "SELECT substation_id, zona AS zona_sub, capacidad_mw, anio_instalacion FROM subestaciones")
clima = leer_sql(args.db, """
    SELECT LOWER(TRIM(zona)) AS zona, hora_idx, AVG(temperatura_c) AS temperatura_c,
           AVG(humedad_pct) AS humedad_pct, AVG(velocidad_viento) AS velocidad_viento
    FROM telemetria_clima WHERE zona IS NOT NULL GROUP BY LOWER(TRIM(zona)), hora_idx""")
print(f"  {len(lec):,} lecturas (1 de cada {k}) de {n_total:,}")

df = lec.merge(sub, on="substation_id", how="left")
df["zona"] = df["zona"].astype("string").str.strip().str.lower().fillna(df["zona_sub"].astype("string").str.lower())
df = df.drop(columns="zona_sub").merge(clima, on=["zona", "hora_idx"], how="left")
df["hora_dia"] = df["hora_idx"] % 24             # SUPUESTO: hora_idx sin fecha de origen (E-16)
df["dia_semana"] = (df["hora_idx"] // 24) % 7
zonas = sorted(df["zona"].dropna().unique())
zona_ind = next((z for z in zonas if PALABRA_ZONA_INDUSTRIAL in z), None)

# Etiqueta
sin_corr = int(df["corriente_a"].isna().sum())
df = df[df["corriente_a"].notna()].copy()       # sin corriente no se puede etiquetar (se documenta, no se imputa)
df["clase"] = np.where(df["corriente_a"] > UMBRAL_CRITICO_A, 2, np.where(df["corriente_a"] > UMBRAL_ELEVADO_A, 1, 0))
df["potencia_aparente_kva"] = df["voltaje_v_num"] * df["corriente_a"] / 1000
df["potencia_activa_kw"] = df["potencia_aparente_kva"] * df["factor_potencia"]
print("  distribución de clases:", df["clase"].value_counts(normalize=True).sort_index().round(4).to_dict())

# ---------------------------------------------------------------------------------------
# 2. Partición temporal
# ---------------------------------------------------------------------------------------
df["split"] = split_temporal(df["hora_idx"].values)
cuenta = (df.groupby("split")["clase"].value_counts(normalize=True).unstack().round(5)
          .join(df.groupby("split").agg(lecturas=("clase", "size"), hora_min=("hora_idx", "min"),
                                         hora_max=("hora_idx", "max"))).reindex(["train", "val", "test"]).reset_index())
cuenta.columns = [f"% clase {c}" if isinstance(c, (int, np.integer)) else str(c) for c in cuenta.columns]
eventos = df.groupby("split")["clase"].apply(lambda s: int((s == 2).sum())).reindex(["train", "val", "test"])

# ---------------------------------------------------------------------------------------
# 3. Fugas
# ---------------------------------------------------------------------------------------
NUM_MODELO = ["voltaje_v_num", "factor_potencia", "consumo_kwh", "temperatura_c", "humedad_pct",
              "velocidad_viento", "capacidad_mw", "anio_instalacion", "hora_dia", "dia_semana"]
CAT_MODELO = ["zona"]
fugas = chequeo_fugas(df, NUM_MODELO + ["corriente_a", "potencia_aparente_kva", "potencia_activa_kw"], "clase")
r_cons = float(df.loc[df.split == "train", ["corriente_a", "consumo_kwh"]].corr().iloc[0, 1])
dup = int(df["lectura_id"].duplicated().sum())
verif = pd.DataFrame([
    {"verificación": "lectura_id duplicados", "resultado": dup, "esperado": 0, "estado": "OK" if dup == 0 else "ALERTA"},
    {"verificación": "corriente_a como predictora (define la etiqueta)", "resultado": "EXCLUIDA", "esperado": "excluida",
     "estado": "OK (se excluye de los modelos)"},
    {"verificación": "corr(consumo_kwh, corriente_a) en train", "resultado": round(r_cons, 3), "esperado": "< 0.90",
     "estado": "Revisar: proxy parcial" if r_cons > 0.75 else "OK"},
    {"verificación": "eventos de clase 2 en train / val / test", "resultado": " / ".join(f"{eventos[s]:,}" for s in eventos.index),
     "esperado": "> 100 en cada uno", "estado": "OK" if (eventos > 100).all() else "Pocos eventos"},
])

# ---------------------------------------------------------------------------------------
# 4. PCA (a) físico: voltaje, corriente, FP, temperatura  y  (b) ampliado
# ---------------------------------------------------------------------------------------
print("Ajustando PCA con train...")
FIS = ["voltaje_v_num", "corriente_a", "factor_potencia", "temperatura_c"]
AMP = ["voltaje_v_num", "corriente_a", "factor_potencia", "temperatura_c", "consumo_kwh", "humedad_pct",
       "velocidad_viento", "capacidad_mw", "anio_instalacion", "hora_dia"]
y = df["clase"].values
sp = df["split"].values
res = ajustar_pca(df, FIS, sp, [])
res2 = ajustar_pca(df, AMP, sp, [])
var_tab, load_tab = tabla_varianza(res), tabla_loadings(res)
sep_tab = separacion_por_pc(res, y, sp, par_clases=(0, 1))
var2, load2 = tabla_varianza(res2), tabla_loadings(res2)
NC = {0: "Nominal (0)", 1: "Elevada (1)", 2: "Crítica (2)"}
figs = figuras_pca(res, y, NC, FIG, "energia", sp, par_clases=(0, 1))
figs2 = figuras_pca(res2, y, NC, FIG, "energia_ampliado", sp, par_clases=(0, 1))
for fg in figs2[:2]:
    fg["titulo"] = "(PCA ampliado, 10 variables) " + fg["titulo"]

# combinaciones físicas: ¿qué magnitud separa mejor nominal de elevada?  (prueba, clases 0 vs 1)
te = (df["split"] == "test") & df["clase"].isin([0, 1])
comb = []
for c, desc in [("corriente_a", "corriente (A)"), ("potencia_aparente_kva", "V·I (potencia aparente, kVA)"),
                ("potencia_activa_kw", "V·I·FP (potencia activa, kW)"), ("consumo_kwh", "consumo (kWh)"),
                ("voltaje_v_num", "voltaje (V)"), ("factor_potencia", "factor de potencia"),
                ("temperatura_c", "temperatura (°C)")]:
    m = te & df[c].notna()
    a = roc_auc_score(df.loc[m, "clase"] == 1, df.loc[m, c])
    comb.append({"magnitud": desc, "AUC_nominal_vs_elevada": round(max(a, 1 - a), 4),
                 "sentido": "mayor en elevada" if a >= .5 else "menor en elevada"})
comb = pd.DataFrame(comb).sort_values("AUC_nominal_vs_elevada", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(comb["magnitud"][::-1], comb["AUC_nominal_vs_elevada"][::-1], color=COLORES[0])
ax.axvline(0.5, color="k", lw=0.8, ls="--")
ax.set(xlim=(0.45, 1.0), xlabel="AUC (0.5 = no separa, 1 = separa perfecto)",
       title="Magnitudes físicas: separación entre carga nominal y elevada (prueba)")
f = os.path.join(FIG, "energia_combinaciones_fisicas.png")
fig.savefig(f)
plt.close(fig)
figs.append({"archivo": f, "titulo": "Separación nominal vs elevada por magnitud física",
             "texto": (f"Compara qué tan bien cada magnitud, por sí sola, distingue la carga nominal de la elevada "
                       f"(AUC en el conjunto de prueba). La mejor es {comb.iloc[0]['magnitud']} con AUC = "
                       f"{comb.iloc[0]['AUC_nominal_vs_elevada']:.3f}. Como la etiqueta se define con la corriente, "
                       "las magnitudes que dependen de ella (potencia aparente y activa) también separan bien; "
                       "voltaje, factor de potencia y temperatura quedan cerca de 0.5. Esta separación es "
                       "consecuencia de cómo se definió la clase, no un hallazgo independiente.")})
guardar_manifest(figs + figs2[:2], os.path.join(OUT, "figuras_manifest.json"))

# ---------------------------------------------------------------------------------------
# 5. BD de modelado
# ---------------------------------------------------------------------------------------
meta = {"problema": "energia", "target": "clase", "class_names": {"0": "nominal", "1": "elevada", "2": "crítica"},
        "features_num": NUM_MODELO, "features_cat": CAT_MODELO, "log_cols": [],
        "excluidas": ["corriente_a (define la etiqueta: fuga directa)", "lectura_id, substation_id, hora_idx (identificadores / índice)",
                      "potencia_aparente_kva y potencia_activa_kw (se calculan con corriente_a)"],
        "split": "60/20/20 temporal por hora_idx", "pca_cols": FIS,
        "umbral_critico_a": UMBRAL_CRITICO_A, "umbral_elevado_a": UMBRAL_ELEVADO_A,
        "zona_industrial": zona_ind, "zonas": zonas, "submuestreo_k": k, "n_total_bd": int(n_total),
        "lecturas_sin_corriente_descartadas": sin_corr}
pcs = pd.DataFrame(res["scores"].astype("float32"), columns=[f"PC{i + 1}" for i in range(res["scores"].shape[1])])
pcs.insert(0, "lectura_id", df["lectura_id"].values)
pcs["split"] = df["split"].values
ruta_db = os.path.join(OUT, "energia_modelado.db")
cols_ds = ["lectura_id", "substation_id", "hora_idx", "split", "clase", "corriente_a"] + NUM_MODELO + CAT_MODELO
guardar_tablas(ruta_db, {
    "dataset_modelo": df[cols_ds].astype({"zona": "object"}),
    "pca_scores": pcs, "pca_varianza": var_tab, "pca_loadings": load_tab, "pca_separacion": sep_tab,
    "pca_amp_varianza": var2, "pca_amp_loadings": load2, "combinaciones_fisicas": comb,
    "fugas_univariado": fugas, "particion": cuenta,
    "meta": pd.DataFrame({"clave": ["json"], "valor": [json.dumps(meta, ensure_ascii=False)]}),
})
joblib.dump({"imputer": res["imp"], "scaler": res["sc"], "pca": res["pca"], "cols": FIS},
            os.path.join(OUT, "energia_pca_artefactos.joblib"))

# ---------------------------------------------------------------------------------------
# 6. Informe .docx
# ---------------------------------------------------------------------------------------
ev = res["pca"].explained_variance_ratio_
inf = Informe("Análisis de Componentes Principales — Estabilidad de red eléctrica",
              "Base: smart_grid_energy_clean.db · Objetivo: clase de carga definida a partir de corriente_a")
inf.h1("1. Qué se hizo y por qué")
inf.p("La base no trae una etiqueta de estabilidad. Siguiendo la propuesta del reporte (E-17), se define a partir "
      "de la corriente:")
inf.bullets([f"Clase 2 — Sobrecarga crítica: corriente_a > {UMBRAL_CRITICO_A} A.",
             f"Clase 1 — Carga elevada: {UMBRAL_ELEVADO_A} A < corriente_a ≤ {UMBRAL_CRITICO_A} A "
             "(63 A es la media + 1 desviación estándar; es un supuesto propio, por confirmar).",
             f"Clase 0 — Carga nominal: corriente_a ≤ {UMBRAL_ELEVADO_A} A."])
inf.p(f"Las {sin_corr:,} lecturas sin corriente (nulos) no se pueden etiquetar y se descartan; no se imputan.")
inf.h2("Unión de tablas")
inf.p("lecturas_medidores se une con subestaciones (capacidad_mw, anio_instalacion) y con telemetria_clima "
      "promediada por zona y hora (decisión E-15, porque hay ~6 estaciones por zona y hora).")
inf.h2("Partición")
inf.p("Es temporal por hora_idx: el 60% de las horas más tempranas es entrenamiento, el siguiente 20% validación y "
      "el último 20% prueba. Así el modelo nunca ve el futuro de una subestación. (hora_idx no tiene fecha de "
      "origen, por lo que hora_dia y dia_semana son aproximaciones.)")
inf.tabla(cuenta, decimales=5)
inf.p(f"Eventos de sobrecarga crítica (clase 2): train {eventos['train']:,}, validación {eventos['val']:,}, "
      f"prueba {eventos['test']:,}. Es una clase rara, por lo que en la Fase 3 se ponderará en el entrenamiento "
      "(nunca en validación ni prueba).")

inf.h1("2. Verificación de fugas de información")
inf.bullets([
    "corriente_a define la etiqueta: usarla como predictora sería fuga directa. Se usa solo en el PCA "
    "descriptivo, que no predice nada.",
    "La potencia aparente (V·I) y la activa (V·I·FP) se calculan con la corriente, por lo que también quedan "
    "fuera de los modelos.",
    f"consumo_kwh tiene r = {r_cons:.2f} con la corriente. No se calcula con ella, pero es un proxy parcial; se "
    "conserva y en la Fase 3 se mide cuánto cae el desempeño al quitarlo.",
])
inf.tabla(verif, decimales=3)
inf.tabla(fugas, decimales=4)
inf.p("El AUC de corriente_a (y de las potencias) debe ser casi 1: es la confirmación numérica de que son la "
      "etiqueta disfrazada. Las demás variables deben quedar cerca de 0.5 salvo consumo_kwh.", cursiva=True)

inf.h1("3. PCA sobre las variables físicas (voltaje, corriente, factor de potencia, temperatura)")
inf.p(f"PC1 explica {ev[0]:.1%}, PC2 {ev[1]:.1%}, PC3 {ev[2]:.1%} y PC4 {ev[3]:.1%}. Con solo 4 variables casi "
      "independientes entre sí (|r| < 0.01 entre ellas según la Fase 2), se espera que ningún componente domine.")
inf.tabla(var_tab, decimales=4)
for fg in figs:
    inf.figura(fg["archivo"], fg["titulo"], fg["texto"])
inf.h2("Cargas (loadings)")
inf.tabla(load_tab, decimales=3)
inf.h2("Separación nominal vs elevada por componente")
inf.tabla(sep_tab, decimales=4)
inf.h2("Magnitudes físicas")
inf.tabla(comb, decimales=4)

inf.h1("4. PCA ampliado (10 variables)")
inf.p(f"Se repite con 10 variables (se agregan consumo, humedad, viento, capacidad, año de instalación y hora del "
      f"día). PC1 explica {res2['pca'].explained_variance_ratio_[0]:.1%} y los 5 primeros "
      f"{res2['pca'].explained_variance_ratio_[:5].sum():.1%}.")
for fg in figs2[:2]:
    inf.figura(fg["archivo"], fg["titulo"], fg["texto"])
inf.tabla(load2, decimales=3)

inf.h1("5. Conclusiones para el entrenamiento")
inf.bullets([
    "La separación entre nominal y elevada la aporta la corriente (y lo que se calcula con ella). Los modelos de "
    "la Fase 3 no pueden usar la corriente, así que su desempeño dependerá de consumo_kwh y de señales débiles.",
    "El PCA de variables casi independientes no comprime: el valor de este análisis es mostrar que no hay una "
    "'combinación física dominante' oculta, no reducir dimensiones (Pregunta 8).",
    "La clase crítica es rara; se evaluará con recall y precisión por clase, no con exactitud.",
    f"Zona industrial detectada: {zona_ind if zona_ind else 'NO DETECTADA (revisar PALABRA_ZONA_INDUSTRIAL). Zonas: ' + ', '.join(zonas)}.",
])
ruta_doc = inf.guardar(os.path.join(OUT, "Reporte_PCA_Energia.docx"))
print("Listo.\n  BD de modelado:", ruta_db, "\n  Informe:", ruta_doc)