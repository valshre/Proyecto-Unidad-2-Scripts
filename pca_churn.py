# -*- coding: utf-8 -*-
"""
02_pca_churn.py  -  Abandono de clientes (ecommerce_churn_ltv_clean.db)

Qué hace:
  1. Agrega sesiones y órdenes a nivel usuario (tasa_rebote, duracion_promedio_sesion, dias_envio_promedio,
     tasa_devoluciones, etc.) y las une a la tabla usuarios.
  2. Parte 60/20/20 estratificada por riesgo_abandono (una fila = un usuario).
  3. Verifica fugas (el reporte ya marcó las variables de comportamiento como posible fuga: C-13).
  4. Ajusta imputer + escalador + PCA SOLO con train.
  5. Guarda churn_modelado.db y un informe .docx con gráficas explicadas.

Uso:  python 02_pca_churn.py --db ecommerce_churn_ltv_clean.db --salida salidas_churn
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from utils_proyecto import (SEED, COLORES, ensure_dir, leer_sql, guardar_tablas, split_estratificado,
                            chequeo_fugas, ajustar_pca, tabla_varianza, tabla_loadings, figuras_pca,
                            separacion_por_pc, Informe, guardar_manifest, pct)

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="ecommerce_churn_ltv_clean.db")
ap.add_argument("--salida", default="salidas_churn")
args = ap.parse_args()
OUT = ensure_dir(args.salida)
FIG = ensure_dir(os.path.join(OUT, "figuras"))

# ---------------------------------------------------------------------------------------
# 1. Agregación a nivel usuario (AVG ignora los nulos; no se imputa nada aquí)
# ---------------------------------------------------------------------------------------
print("Agregando sesiones y órdenes por usuario...")
us = leer_sql(args.db, "SELECT user_id, edad, canal_adquisicion, suscripcion_prime, riesgo_abandono, ltv FROM usuarios")
ses = leer_sql(args.db, """
    SELECT user_id, AVG(rebote) AS tasa_rebote, AVG(duracion_seg) AS duracion_promedio_sesion,
           AVG(paginas_vistas) AS paginas_promedio_sesion, COUNT(*) AS n_sesiones,
           AVG(CASE WHEN dispositivo_os IS NULL THEN NULL
                    WHEN LOWER(TRIM(dispositivo_os)) IN ('android','ios') THEN 1.0 ELSE 0.0 END) AS pct_sesiones_movil
    FROM sesiones_web GROUP BY user_id""")
ords = leer_sql(args.db, """
    SELECT user_id, AVG(dias_envio) AS dias_envio_promedio, AVG(devuelto) AS tasa_devoluciones,
           AVG(calificacion_estrellas) AS calificacion_promedio, AVG(total_pagado) AS gasto_promedio_orden,
           COUNT(*) AS n_ordenes
    FROM ordenes_compra GROUP BY user_id""")
df = us.merge(ses, on="user_id", how="left").merge(ords, on="user_id", how="left")
# Usuarios sin sesiones / sin órdenes: el CONTEO es 0 (ausencia real, C-15); los promedios quedan nulos.
df["n_sesiones"] = df["n_sesiones"].fillna(0)
df["n_ordenes"] = df["n_ordenes"].fillna(0)
df["canal_adquisicion"] = df["canal_adquisicion"].astype("string").str.strip().str.lower()
df["riesgo_abandono"] = df["riesgo_abandono"].astype(int)

# ---------------------------------------------------------------------------------------
# 2. Partición 60/20/20 estratificada
# ---------------------------------------------------------------------------------------
df["split"] = split_estratificado(df["riesgo_abandono"].values)
cuenta = (df.groupby("split")["riesgo_abandono"].value_counts(normalize=True).unstack().round(4)
          .join(df.groupby("split").size().rename("usuarios")).reindex(["train", "val", "test"]).reset_index())
cuenta.columns = [str(c) if not isinstance(c, int) else f"% clase {c}" for c in cuenta.columns]

# ---------------------------------------------------------------------------------------
# 3. Fugas
# ---------------------------------------------------------------------------------------
NUM_MODELO = ["edad", "suscripcion_prime", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio_sesion",
              "pct_sesiones_movil", "dias_envio_promedio", "tasa_devoluciones", "calificacion_promedio",
              "gasto_promedio_orden", "n_ordenes", "n_sesiones"]
CAT_MODELO = ["canal_adquisicion"]
LOG_COLS = ["gasto_promedio_orden", "n_ordenes", "n_sesiones", "duracion_promedio_sesion"]
fugas = chequeo_fugas(df, NUM_MODELO + ["ltv"], "riesgo_abandono")
dup_u = int(df["user_id"].duplicated().sum())
corr_tab = (df[df.split == "train"][NUM_MODELO + ["riesgo_abandono"]].corr(method="spearman")["riesgo_abandono"]
            .drop("riesgo_abandono").round(3).sort_values(key=np.abs, ascending=False).rename("Spearman con riesgo")
            .reset_index().rename(columns={"index": "variable"}))
verif = pd.DataFrame([
    {"verificación": "user_id duplicados", "resultado": dup_u, "esperado": 0, "estado": "OK" if dup_u == 0 else "ALERTA"},
    {"verificación": "variables con AUC univariado >= 0.90", "resultado": int((fugas.AUC_univariado >= 0.9).sum()),
     "esperado": 0, "estado": "OK" if (fugas.AUC_univariado >= 0.9).sum() == 0 else "ALERTA"},
    {"verificación": "variables con AUC univariado 0.75-0.90", "resultado": int(((fugas.AUC_univariado >= .75) & (fugas.AUC_univariado < .9)).sum()),
     "esperado": 0, "estado": "Revisar" if ((fugas.AUC_univariado >= .75) & (fugas.AUC_univariado < .9)).sum() else "OK"},
])

# ---------------------------------------------------------------------------------------
# 4. PCA
# ---------------------------------------------------------------------------------------
print("Ajustando PCA con train...")
res = ajustar_pca(df, NUM_MODELO, df["split"].values, LOG_COLS)
var_tab, load_tab = tabla_varianza(res), tabla_loadings(res)
y = df["riesgo_abandono"].values
sep_tab = separacion_por_pc(res, y, df["split"].values, par_clases=(1, 2))
NC = {0: "Riesgo bajo (0)", 1: "Riesgo medio (1)", 2: "Riesgo alto (2)"}
figs = figuras_pca(res, y, NC, FIG, "churn", df["split"].values, par_clases=(1, 2))

# figura extra: centro de cada clase en PC1..PC5  (muestra dónde se mueve cada nivel de riesgo)
te = (df["split"] == "test").values
S = res["scores"][:, :5]
cent = pd.DataFrame({NC[k]: S[te & (y == k)].mean(axis=0) for k in [0, 1, 2]},
                    index=[f"PC{i + 1}" for i in range(5)])
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.27
for i, k in enumerate([0, 1, 2]):
    ax.bar(np.arange(5) + (i - 1) * w, cent[NC[k]].values, width=w, color=COLORES[i], label=NC[k])
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(5))
ax.set_xticklabels(cent.index)
ax.set(ylabel="Puntaje medio en el componente", title="Posición media de cada clase en los 5 primeros componentes (prueba)")
ax.legend()
f = os.path.join(FIG, "churn_pca_centroides.png")
fig.savefig(f)
plt.close(fig)
j = int(np.argmax(np.abs(cent[NC[2]] - cent[NC[1]]).values))
figs.append({"archivo": f, "titulo": "Posición media de cada nivel de riesgo en PC1–PC5",
             "texto": ("Cada barra es el puntaje promedio de los usuarios de una clase en un componente. Si las "
                       "tres barras de un componente son iguales, ese componente no distingue el riesgo; si "
                       "escalan de bajo a alto, el componente ordena el riesgo. El componente donde más se "
                       f"separan el riesgo medio y el alto es PC{j + 1} (diferencia de medias = "
                       f"{abs(cent[NC[2]].iloc[j] - cent[NC[1]].iloc[j]):.2f} desviaciones). Este es el espacio "
                       "latente con el que la Pregunta 5 entrena Regresión Logística y XGBoost con solo 5 componentes.")})
guardar_manifest(figs, os.path.join(OUT, "figuras_manifest.json"))

# ---------------------------------------------------------------------------------------
# 5. BD de modelado
# ---------------------------------------------------------------------------------------
meta = {"problema": "churn", "target": "riesgo_abandono", "class_names": {"0": "bajo", "1": "medio", "2": "alto"},
        "features_num": NUM_MODELO, "features_cat": CAT_MODELO, "log_cols": LOG_COLS,
        "excluidas": ["user_id (identificador)", "ltv (se calcula con total_pagado; posible fuga y 17.6% nulo)"],
        "split": "60/20/20 estratificado por riesgo_abandono", "pca_cols": NUM_MODELO}
pcs = pd.DataFrame(res["scores"].astype("float32"), columns=[f"PC{i + 1}" for i in range(res["scores"].shape[1])])
pcs.insert(0, "user_id", df["user_id"].values)
pcs["split"] = df["split"].values
ruta_db = os.path.join(OUT, "churn_modelado.db")
guardar_tablas(ruta_db, {
    "dataset_modelo": df[["user_id", "split", "riesgo_abandono", "ltv"] + NUM_MODELO + CAT_MODELO].astype({"canal_adquisicion": "object"}),
    "pca_scores": pcs, "pca_varianza": var_tab, "pca_loadings": load_tab, "pca_separacion": sep_tab,
    "fugas_univariado": fugas, "particion": cuenta,
    "meta": pd.DataFrame({"clave": ["json"], "valor": [json.dumps(meta, ensure_ascii=False)]}),
})
joblib.dump({"imputer": res["imp"], "scaler": res["sc"], "pca": res["pca"], "cols": NUM_MODELO, "log_cols": LOG_COLS},
            os.path.join(OUT, "churn_pca_artefactos.joblib"))

# ---------------------------------------------------------------------------------------
# 6. Informe .docx
# ---------------------------------------------------------------------------------------
ev = res["pca"].explained_variance_ratio_
inf = Informe("Análisis de Componentes Principales — Abandono de clientes",
              "Base: ecommerce_churn_ltv_clean.db · Objetivo: riesgo_abandono (0 bajo, 1 medio, 2 alto)")
inf.h1("1. Qué se hizo y por qué")
inf.p("La unidad de análisis es el usuario. Las sesiones y las órdenes se resumen por usuario con promedios "
      "(tasa de rebote, duración y páginas por sesión, días de envío, tasa de devoluciones, calificación, gasto "
      "por orden) y conteos. Se parte en 60/20/20 estratificado para conservar la proporción de las tres clases.")
inf.bullets([
    "Los promedios ignoran los nulos; un usuario sin órdenes o sin sesiones conserva sus promedios en nulo y "
    "su conteo en 0 (ausencia real, no error de captura, ver C-15 del reporte).",
    "Imputación (mediana), escalado y PCA se ajustan solo con entrenamiento.",
    "duracion_promedio_sesion, gasto_promedio_orden y los conteos se transforman con log(1+x) por su asimetría.",
    "LTV queda fuera de las variables del modelo: se construye sumando total_pagado y tiene 17.6% de nulos; "
    "sirve como referencia, pero usarlo como predictor mezclaría información del mismo comportamiento de compra.",
])
inf.h2("Tamaño y balance de cada partición")
inf.tabla(cuenta, decimales=4)

inf.h1("2. Verificación de fugas de información")
inf.p("El reporte de la Fase 1 (C-13) ya marcó que las clases de riesgo se separan mucho por días de envío, "
      "calificación, devolución, duración, páginas y rebote, y que falta la definición con la que se construyó "
      "la etiqueta. Aquí se mide cuán fuerte es cada variable por sí sola (AUC univariado, one-vs-rest, en train).")
inf.tabla(verif, decimales=3)
inf.tabla(fugas, decimales=4)
inf.h3("Correlación de Spearman con riesgo_abandono (train)")
inf.tabla(corr_tab, decimales=3)
mx = fugas.iloc[0]
inf.p(f"La variable individualmente más fuerte es {mx['variable']} (AUC = {mx['AUC_univariado']:.3f}). "
      "Si varias variables de comportamiento tienen AUC alto a la vez, es probable que la etiqueta se haya "
      "generado a partir de ellas (por ejemplo, con una regla o una puntuación). Eso no invalida el análisis: "
      "las preguntas 4 y 5 piden justamente medir qué variables separan los niveles de riesgo. Pero conviene "
      "decir en el reporte que un desempeño muy alto puede reflejar la regla que generó la etiqueta y no "
      "capacidad predictiva sobre abandono real.")

inf.h1("3. Resultados del PCA")
inf.p(f"PCA sobre {len(NUM_MODELO)} variables estandarizadas. PC1 explica {ev[0]:.1%}, PC2 {ev[1]:.1%}, PC3 "
      f"{ev[2]:.1%}, PC4 {ev[3]:.1%} y PC5 {ev[4]:.1%}. Los 5 primeros componentes acumulan {ev[:5].sum():.1%} "
      "de la varianza (dato para la Pregunta 5).")
inf.tabla(var_tab, decimales=4)
for fg in figs:
    inf.figura(fg["archivo"], fg["titulo"], fg["texto"])
inf.h2("Cargas (loadings)")
inf.tabla(load_tab, decimales=3)
inf.h2("Separación de clases por componente")
inf.tabla(sep_tab, decimales=4)

inf.h1("4. Conclusiones para el entrenamiento")
inf.bullets([
    f"Con 5 componentes se conserva {ev[:5].sum():.1%} de la varianza; lo que falte hasta 100% es información "
    "que los modelos entrenados solo con componentes no verán (Pregunta 5).",
    "El PCA ordena por varianza, no por relación con el riesgo; por eso un componente de baja varianza puede ser "
    "el que mejor separa las clases (ver figura de separación).",
    "Variables medidas en escalas distintas (segundos, páginas, proporciones) se estandarizaron; sin eso la "
    "duración dominaría el primer componente solo por su unidad.",
    "Se entrenará con las variables originales y, aparte, con los 5 primeros componentes para cuantificar la "
    "degradación de Macro F1 en Regresión Logística frente a XGBoost.",
])
ruta_doc = inf.guardar(os.path.join(OUT, "Reporte_PCA_Churn.docx"))
print("Listo.\n  BD de modelado:", ruta_db, "\n  Informe:", ruta_doc)