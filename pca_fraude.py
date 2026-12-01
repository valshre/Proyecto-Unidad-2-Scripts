# -*- coding: utf-8 -*-
"""
01_pca_fraude.py  -  Detección de fraude (fintech_fraud_clean.db)

Qué hace:
  1. Lee la BD limpia, une transacciones + clientes + comercios y construye variables.
  2. Parte 60/20/20 POR CLIENTE (ningún cliente aparece en dos conjuntos -> sin fuga entre train y test).
  3. Verifica fugas (AUC univariado, duplicados, solapamiento de clientes, riesgo_historico vs fraude real).
  4. Ajusta imputer + escalador + PCA SOLO con train y proyecta val/test.
  5. Guarda la BD de modelado  (fraude_modelado.db)  que usará la Fase 3 y un informe .docx con gráficas explicadas.

Uso:
  python 01_pca_fraude.py --db fintech_fraud_clean.db --salida salidas_fraude --max-filas 1000000
  (--max-filas 0 usa las 4.2 M de transacciones; con 1 M el análisis es estadísticamente equivalente y mucho más rápido)
"""
import argparse
import os
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from utils_proyecto import (SEED, COLORES, ensure_dir, leer_sql, guardar_tablas, split_por_grupo,
                            chequeo_fugas, ajustar_pca, tabla_varianza, tabla_loadings, figuras_pca,
                            separacion_por_pc, Informe, guardar_manifest, pct)

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="fintech_fraud_clean.db")
ap.add_argument("--salida", default="salidas_fraude")
ap.add_argument("--max-filas", type=int, default=1_000_000,
                help="Máximo de transacciones a usar (submuestreo determinista por tx_id). 0 = todas.")
args = ap.parse_args()
OUT = ensure_dir(args.salida)
FIG = ensure_dir(os.path.join(OUT, "figuras"))

# ---------------------------------------------------------------------------------------
# 1. Lectura y construcción de variables
# ---------------------------------------------------------------------------------------
print("Leyendo transacciones...")
n_total = leer_sql(args.db, "SELECT COUNT(*) AS n FROM transacciones")["n"][0]
k = 1 if args.max_filas in (0, None) else max(1, int(np.ceil(n_total / args.max_filas)))
tx = leer_sql(args.db, f"""
    SELECT tx_id, client_id, merchant_id, monto, moneda, dispositivo, intentos_pin, is_fraud,
           CAST(strftime('%H', timestamp) AS INTEGER) AS hora,
           CAST(strftime('%w', timestamp) AS INTEGER) AS dia_semana
    FROM transacciones WHERE tx_id % {k} = 0""")
cli = leer_sql(args.db, "SELECT client_id, edad, ingreso_anual, score_buro, antiguedad_meses, segmento FROM clientes")
com = leer_sql(args.db, "SELECT merchant_id, categoria_mcc, pais, riesgo_historico FROM comercios")
print(f"  {len(tx):,} transacciones (1 de cada {k}) de {n_total:,}")

df = tx.merge(cli, on="client_id", how="left").merge(com, on="merchant_id", how="left")
df["ratio_monto_ingreso"] = np.where((df["ingreso_anual"] > 0) & df["monto"].notna(),
                                     df["monto"] / df["ingreso_anual"], np.nan)
df["es_madrugada"] = df["hora"].between(1, 5).astype(int)      # hipótesis del reporte: 1 a 5 h
df["hora_sin"] = np.sin(2 * np.pi * df["hora"] / 24)
df["hora_cos"] = np.cos(2 * np.pi * df["hora"] / 24)
for c in ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]:
    df[c] = df[c].astype("string").str.strip().str.lower()

# ---------------------------------------------------------------------------------------
# 2. Partición 60/20/20 por cliente
# ---------------------------------------------------------------------------------------
df["split"] = split_por_grupo(df["client_id"].values)
cuenta = df.groupby("split").agg(filas=("is_fraud", "size"), fraudes=("is_fraud", "sum"),
                                 prevalencia=("is_fraud", "mean"), clientes=("client_id", "nunique")
                                 ).reindex(["train", "val", "test"]).reset_index()

# ---------------------------------------------------------------------------------------
# 3. Verificaciones anti-fuga
# ---------------------------------------------------------------------------------------
NUM_PCA = ["monto", "intentos_pin", "hora_sin", "hora_cos", "es_madrugada", "ingreso_anual", "score_buro",
           "antiguedad_meses", "edad", "riesgo_historico", "ratio_monto_ingreso"]
LOG_PCA = ["monto", "ingreso_anual", "ratio_monto_ingreso"]

fugas = chequeo_fugas(df, NUM_PCA, "is_fraud")
solap = len(set(df.loc[df.split == "train", "client_id"]) & set(df.loc[df.split == "test", "client_id"]))
dup_tx = int(df["tx_id"].duplicated().sum())

# riesgo_historico vs tasa de fraude REAL por comercio (solo train): si fuera casi 1, sería fuga del objetivo
m = (df[df.split == "train"].groupby("merchant_id")
     .agg(n=("is_fraud", "size"), tasa=("is_fraud", "mean"), rh=("riesgo_historico", "first")))
m = m[(m["n"] >= 30) & m["rh"].notna()]
corr_rh = float(np.corrcoef(m["rh"], m["tasa"])[0, 1]) if len(m) > 10 else np.nan

verif = pd.DataFrame([
    {"verificación": "tx_id duplicados en el dataset", "resultado": dup_tx, "esperado": 0,
     "estado": "OK" if dup_tx == 0 else "ALERTA"},
    {"verificación": "clientes presentes en train Y test", "resultado": solap, "esperado": 0,
     "estado": "OK" if solap == 0 else "ALERTA"},
    {"verificación": "corr(riesgo_historico, tasa de fraude real por comercio, train)",
     "resultado": round(corr_rh, 3), "esperado": "< 0.90",
     "estado": "OK" if not (corr_rh >= 0.9) else "ALERTA: posible fuga del objetivo"},
    {"verificación": "variables con AUC univariado >= 0.90", "resultado": int((fugas.AUC_univariado >= 0.9).sum()),
     "esperado": 0, "estado": "OK" if (fugas.AUC_univariado >= 0.9).sum() == 0 else "ALERTA"},
])

# ---------------------------------------------------------------------------------------
# 4. PCA (ajustado solo con train)
# ---------------------------------------------------------------------------------------
print("Ajustando PCA con train...")
res = ajustar_pca(df, NUM_PCA, df["split"].values, LOG_PCA)
var_tab, load_tab = tabla_varianza(res), tabla_loadings(res)
sep_tab = separacion_por_pc(res, df["is_fraud"].values, df["split"].values)
figs = figuras_pca(res, df["is_fraud"].values, {0: "legítima", 1: "fraude"}, FIG, "fraude", df["split"].values)

# ---- figura extra: tasa de fraude por componente (cuantiles) -> muestra relación no lineal ----
te = (df["split"] == "test").values
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for j in range(3):
    s = pd.Series(res["scores"][te, j])
    q = pd.qcut(s, 20, duplicates="drop")
    tasa = df.loc[te, "is_fraud"].groupby(q.values, observed=True).mean() * 100
    ax[j].plot(range(len(tasa)), tasa.values, marker="o", color=COLORES[0])
    ax[j].set(title=f"PC{j + 1}", xlabel="vigésimo de PC (menor → mayor)")
ax[0].set_ylabel("% de fraude")
fig.suptitle("Tasa de fraude a lo largo de cada componente (prueba)", fontweight="bold")
f = os.path.join(FIG, "fraude_pca_tasa_por_componente.png")
fig.savefig(f)
plt.close(fig)
rng_tasa = []
for j in range(3):
    s = pd.Series(res["scores"][te, j])
    tasa = df.loc[te, "is_fraud"].groupby(pd.qcut(s, 20, duplicates="drop").values, observed=True).mean()
    rng_tasa.append((tasa.min(), tasa.max()))
figs.append({"archivo": f, "titulo": "Tasa de fraude a lo largo de PC1, PC2 y PC3",
             "texto": ("Se divide cada componente en 20 tramos de igual tamaño y se calcula el % de fraude en "
                       "cada uno. Una línea plana significa que el componente no ordena el riesgo; una curva "
                       "que sube solo en los extremos (forma de U o de codo) delata una relación no lineal que "
                       f"la regresión lineal no capta. Rango de fraude por tramo — PC1: {pct(rng_tasa[0][0])} a "
                       f"{pct(rng_tasa[0][1])}; PC2: {pct(rng_tasa[1][0])} a {pct(rng_tasa[1][1])}; PC3: "
                       f"{pct(rng_tasa[2][0])} a {pct(rng_tasa[2][1])}. La prevalencia general es "
                       f"{pct(df['is_fraud'].mean(), 2)}.")})
guardar_manifest(figs, os.path.join(OUT, "figuras_manifest.json"))

# ---------------------------------------------------------------------------------------
# 5. BD de modelado
# ---------------------------------------------------------------------------------------
NUM_MODELO = ["monto", "intentos_pin", "hora", "dia_semana", "es_madrugada", "edad", "ingreso_anual", "score_buro",
              "antiguedad_meses", "riesgo_historico", "ratio_monto_ingreso"]
CAT_MODELO = ["moneda", "dispositivo", "segmento", "categoria_mcc", "pais"]
meta = {"problema": "fraude", "target": "is_fraud", "class_names": {"0": "legítima", "1": "fraude"},
        "features_num": NUM_MODELO, "features_cat": CAT_MODELO,
        "log_cols": ["monto", "ingreso_anual", "ratio_monto_ingreso"],
        "excluidas": ["tx_id", "client_id", "merchant_id (identificadores)"],
        "split": "60/20/20 por client_id (hash)", "pca_cols": NUM_PCA,
        "submuestreo_k": k, "n_total_bd": int(n_total)}
pcs = pd.DataFrame(res["scores"].astype("float32"), columns=[f"PC{i + 1}" for i in range(res["scores"].shape[1])])
pcs.insert(0, "tx_id", df["tx_id"].values)
pcs["split"] = df["split"].values
cols_ds = ["tx_id", "client_id", "merchant_id", "split", "is_fraud"] + NUM_MODELO + CAT_MODELO
ruta_db = os.path.join(OUT, "fraude_modelado.db")
print("Guardando BD de modelado...")
guardar_tablas(ruta_db, {
    "dataset_modelo": df[cols_ds].astype({c: "object" for c in CAT_MODELO}),
    "pca_scores": pcs,
    "pca_varianza": var_tab, "pca_loadings": load_tab, "pca_separacion": sep_tab,
    "fugas_univariado": fugas, "particion": cuenta,
    "meta": pd.DataFrame({"clave": ["json"], "valor": [json.dumps(meta, ensure_ascii=False)]}),
})
joblib.dump({"imputer": res["imp"], "scaler": res["sc"], "pca": res["pca"], "cols": NUM_PCA, "log_cols": LOG_PCA},
            os.path.join(OUT, "fraude_pca_artefactos.joblib"))

# ---------------------------------------------------------------------------------------
# 6. Informe .docx
# ---------------------------------------------------------------------------------------
ev = res["pca"].explained_variance_ratio_
inf = Informe("Análisis de Componentes Principales — Detección de fraude",
              "Base: fintech_fraud_clean.db · Objetivo: is_fraud · Proyecto Parcial 2, Fase 3")
inf.h1("1. Qué se hizo y por qué")
inf.p("Se construyó una tabla de modelado a nivel transacción uniendo transacciones, clientes y comercios (la "
      "BD ya viene sin duplicados, ver Fase 1). Se derivaron la hora, la marca de madrugada (1 a 5 h) y la "
      "razón monto/ingreso. Después se partió en 60% entrenamiento, 20% validación y 20% prueba.")
inf.bullets([
    "La partición se hace por cliente: todas las transacciones de un mismo cliente quedan en el mismo conjunto, "
    "para que el modelo no pueda 'reconocer' a un cliente visto en entrenamiento.",
    "La imputación (mediana), el escalado (z-score) y el PCA se ajustan únicamente con entrenamiento; validación "
    "y prueba solo se transforman. Ajustarlos con todos los datos sería una fuga de información.",
    "monto, ingreso_anual y la razón monto/ingreso se pasan por log(1+x) antes de escalar porque son muy "
    "asimétricas y unos pocos valores enormes dominarían la varianza.",
    "Los nulos (~6-7%) no se eliminan: se imputan con la mediana de train solo para el PCA. Los modelos de la "
    "Fase 3 tratan los nulos por su cuenta (XGBoost los maneja de forma nativa).",
    f"Submuestreo: se usa 1 de cada {k} transacciones (determinista por tx_id) de {n_total:,}."
    if k > 1 else "Se usan todas las transacciones.",
])
inf.h2("Tamaño de cada partición")
inf.tabla(cuenta, decimales=4)
inf.p("La prevalencia de fraude debe ser parecida en los tres conjuntos; si lo es, la partición por cliente no "
      "alteró la proporción de la clase minoritaria.", cursiva=True)

inf.h1("2. Verificación de fugas de información")
inf.p("Antes de entrenar se revisó que ninguna variable 'delate' la respuesta. Se calcula el AUC de cada "
      "variable por sí sola contra is_fraud (solo en train): 0.5 = no informa, 1.0 = predice perfecto. Un AUC "
      "individual mayor a 0.90 casi siempre significa fuga.")
inf.tabla(verif, decimales=3)
inf.tabla(fugas, decimales=4)
mx = fugas.iloc[0]
inf.p(f"La variable individual más informativa es {mx['variable']} (AUC = {mx['AUC_univariado']:.3f}). "
      + ("Está por debajo de 0.75, así que ninguna variable resuelve el problema sola; esto es consistente con "
         "que el fraude dependa de combinaciones de variables." if mx["AUC_univariado"] < 0.75 else
         "Conviene revisarla: es una señal muy fuerte para una sola variable."))
inf.p("Nota: las categóricas (moneda, dispositivo, segmento, categoria_mcc, pais) no entran en el AUC "
      "univariado; se evalúan dentro de los modelos. Los umbrales usados en la limpieza (por ejemplo, monto "
      "> 2,791) se calcularon con toda la base; aquí no se usan como variable, solo como referencia.", cursiva=True)

inf.h1("3. Resultados del PCA")
inf.p(f"Se aplicó el PCA a {len(NUM_PCA)} variables numéricas estandarizadas. PC1 explica {ev[0]:.1%}, PC2 "
      f"{ev[1]:.1%} y PC3 {ev[2]:.1%}; los 5 primeros acumulan {ev[:5].sum():.1%}.")
inf.tabla(var_tab, decimales=4)
for fg in figs:
    inf.figura(fg["archivo"], fg["titulo"], fg["texto"])
inf.h2("Cargas (loadings)")
inf.tabla(load_tab, decimales=3)

inf.h1("4. Conclusiones para el entrenamiento")
mejor = sep_tab.sort_values("eta2_clase", ascending=False).iloc[0]
inf.bullets([
    f"El mejor componente para separar fraude es {mejor['componente']} con η² = {mejor['eta2_clase']:.3f}; "
    "un valor tan bajo significa que el fraude no se concentra en las direcciones de mayor varianza.",
    "Por eso el PCA aquí sirve para describir la estructura de los datos, no como entrada de los modelos: la "
    "Fase 3 entrena con las variables originales (más categóricas), donde sí vive la señal.",
    "Si la señal fuera lineal, la Regresión Logística bastaría; la comparación contra XGBoost y la Red Neuronal "
    "(Pregunta 2) mide cuánto se gana al capturar interacciones.",
    "Para evaluar con desbalance (~6% de fraude) se usarán PR-AUC, recall y tasa de falsos positivos; la "
    "exactitud global no es informativa.",
])
ruta_doc = inf.guardar(os.path.join(OUT, "Reporte_PCA_Fraude.docx"))
print("Listo.\n  BD de modelado:", ruta_db, "\n  Informe:", ruta_doc)