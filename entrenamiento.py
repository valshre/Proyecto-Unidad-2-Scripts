# -*- coding: utf-8 -*-
"""
04_fase3_entrenamiento.py  -  Fase 3: entrenamiento, épocas y resultados (las 3 bases)

Requiere haber corrido antes 01_pca_fraude.py, 02_pca_churn.py y 03_pca_energia.py (usa sus *_modelado.db).

Modelos por problema (partición 60/20/20 ya guardada en la BD de modelado; preprocesamiento ajustado SOLO con train):
  - Regresión Logística      max_iter = 300 (rango pedido 150-300), curva por checkpoints de iteraciones
  - XGBoost                  n_estimators = 1000 (techo), learning_rate = 0.05, early stopping (50) sobre validación
  - Red Neuronal (backprop)  mínimo 50 épocas, hasta 100, paciencia 15 después de la época 50; se conserva la mejor época

Salida: Reporte_Fase3.docx  (1. entrenamiento y resultados, 2. gráficas del PCA explicadas, 3. las 9 preguntas)

Uso:
  python 04_fase3_entrenamiento.py --dir-fraude salidas_fraude --dir-churn salidas_churn --dir-energia salidas_energia
  (para una prueba rápida:  --epocas-min 3 --epocas-max 6 --arboles 60)
"""
import argparse
import copy
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import xgboost as xgb

from utils_proyecto import (SEED, COLORES, ensure_dir, leer_sql, Informe, cargar_manifest, wilson, pct)

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--dir-fraude", default="salidas_fraude")
ap.add_argument("--dir-churn", default="salidas_churn")
ap.add_argument("--dir-energia", default="salidas_energia")
ap.add_argument("--salida", default="salidas_fase3")
ap.add_argument("--problemas", nargs="+", default=["fraude", "churn", "energia"], choices=["fraude", "churn", "energia"])
ap.add_argument("--epocas-min", type=int, default=50)
ap.add_argument("--epocas-max", type=int, default=100)
ap.add_argument("--paciencia", type=int, default=15)
ap.add_argument("--arboles", type=int, default=1000)
ap.add_argument("--lr-iter", type=int, default=300)
ap.add_argument("--muestra-eval", type=int, default=250_000, help="filas para calcular las curvas de pérdida")
ap.add_argument("--capas", type=int, nargs="+", default=[128, 64])
args = ap.parse_args()
OUT = ensure_dir(args.salida)
FIG = ensure_dir(os.path.join(OUT, "figuras"))
MODELOS = ["Regresión Logística", "XGBoost", "Red Neuronal"]
CORTO = {"Regresión Logística": "LR", "XGBoost": "XGB", "Red Neuronal": "RN"}
COL_M = {"Regresión Logística": COLORES[0], "XGBoost": COLORES[1], "Red Neuronal": COLORES[3]}
DIRS = {"fraude": args.dir_fraude, "churn": args.dir_churn, "energia": args.dir_energia}
DBS = {"fraude": "fraude_modelado.db", "churn": "churn_modelado.db", "energia": "energia_modelado.db"}


def tic():
    return time.time()


def ll_fila(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def guardar_fig(fig, nombre):
    f = os.path.join(FIG, nombre)
    fig.savefig(f)
    plt.close(fig)
    return f


# =======================================================================================
# Carga y preprocesamiento (todo se ajusta con train)
# =======================================================================================
def cargar(problema):
    db = os.path.join(DIRS[problema], DBS[problema])
    df = leer_sql(db, "SELECT * FROM dataset_modelo")
    meta = json.loads(leer_sql(db, "SELECT valor FROM meta")["valor"][0])
    for c in meta["features_cat"]:
        df[c] = df[c].fillna("desconocido").astype(str).str.lower()
    return db, df, meta


def _log1p(X):
    return np.log1p(np.clip(X, 0, None))


def preparar(df, meta):
    num, cat, logc = meta["features_num"], meta["features_cat"], meta["log_cols"]
    tr, va, te = (np.where(df["split"].values == s)[0] for s in ("train", "val", "test"))
    num_log = [c for c in num if c in logc]
    num_lin = [c for c in num if c not in logc]
    ohe = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    trans = []
    if num_log:
        trans.append(("nl", Pipeline([("i", SimpleImputer(strategy="median")), ("l", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                                      ("s", StandardScaler())]), num_log))
    trans.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num_lin))
    trans.append(("c", ohe(), cat))
    lineal = ColumnTransformer(trans, sparse_threshold=0).fit(df.iloc[tr])
    arbol = ColumnTransformer([("n", "passthrough", num), ("c", ohe(), cat)], sparse_threshold=0).fit(df.iloc[tr])
    Xl = {s: lineal.transform(df.iloc[i]).astype(np.float32) for s, i in zip(("train", "val", "test"), (tr, va, te))}
    Xt = {s: arbol.transform(df.iloc[i]).astype(np.float32) for s, i in zip(("train", "val", "test"), (tr, va, te))}
    y = {s: df[meta["target"]].values[i].astype(int) for s, i in zip(("train", "val", "test"), (tr, va, te))}
    return {"idx": {"train": tr, "val": va, "test": te}, "Xl": Xl, "Xt": Xt, "y": y,
            "nombres_l": list(lineal.get_feature_names_out()), "nombres_t": list(arbol.get_feature_names_out()),
            "num": num, "cat": cat}


def pesos_suaves(y, K):
    """Pesos ~ sqrt(n_max / n_clase). Solo para entrenar (nunca para evaluar)."""
    cnt = np.bincount(y, minlength=K).astype(float)
    wc = np.sqrt(cnt.max() / np.maximum(cnt, 1))
    return wc


# =======================================================================================
# Entrenamiento de los tres modelos
# =======================================================================================
def _sub(n, m, rng):
    return np.arange(n) if n <= m else np.sort(rng.choice(n, m, replace=False))


def entrenar_lr(P, K, wc, rng):
    Xtr, ytr, Xva, yva = P["Xl"]["train"], P["y"]["train"], P["Xl"]["val"], P["y"]["val"]
    itr, iva = _sub(len(ytr), args.muestra_eval, rng), _sub(len(yva), args.muestra_eval, rng)
    labels = np.arange(K)
    checks = sorted(set([5, 10, 20, 30, 50, 75, 100, 150, 200, 250, args.lr_iter]))
    checks = [c for c in checks if c <= args.lr_iter]
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1, warm_start=True)
    sw = wc[ytr] if wc is not None else None
    hist = {"iter": [], "train": [], "val": []}
    prev = 0
    t0 = tic()
    for c in checks:
        lr.set_params(max_iter=c - prev)
        lr.fit(Xtr, ytr, sample_weight=sw)
        prev = c
        hist["iter"].append(c)
        hist["train"].append(log_loss(ytr[itr], lr.predict_proba(Xtr[itr]), labels=labels))
        hist["val"].append(log_loss(yva[iva], lr.predict_proba(Xva[iva]), labels=labels))
    v = np.array(hist["val"])
    rel = np.abs(np.diff(v)) / v[:-1]
    conv = next((hist["iter"][i + 1] for i in range(len(rel)) if rel[i] < 1e-3), None)
    info = {"max_iter": args.lr_iter, "iter_convergencia": conv, "seg": tic() - t0,
            "convergio": conv is not None}
    return lr, hist, info


def entrenar_xgb(P, K, wc, rng):
    Xtr, ytr, Xva, yva = P["Xt"]["train"], P["y"]["train"], P["Xt"]["val"], P["y"]["val"]
    itr, iva = _sub(len(ytr), args.muestra_eval, rng), _sub(len(yva), args.muestra_eval, rng)
    m = XGBClassifier(n_estimators=args.arboles, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", n_jobs=-1, random_state=SEED, early_stopping_rounds=50,
                      eval_metric="logloss" if K == 2 else "mlogloss")
    sw = wc[ytr] if wc is not None else None
    t0 = tic()
    m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xtr[itr], ytr[itr]), (Xva[iva], yva[iva])], verbose=False)
    ev = m.evals_result()
    k0 = list(ev["validation_0"].keys())[0]
    hist = {"train": ev["validation_0"][k0], "val": ev["validation_1"][k0]}
    n_real = len(hist["val"])
    info = {"techo": args.arboles, "lr": 0.05, "mejor_iter": int(m.best_iteration) + 1, "arboles_entrenados": n_real,
            "paro_temprano": n_real < args.arboles, "seg": tic() - t0}
    return m, hist, info


def entrenar_nn(P, K, wc, rng, etiqueta=""):
    Xtr, ytr, Xva, yva = P["Xl"]["train"], P["y"]["train"], P["Xl"]["val"], P["y"]["val"]
    itr, iva = _sub(len(ytr), args.muestra_eval, rng), _sub(len(yva), args.muestra_eval, rng)
    labels = np.arange(K)
    mlp = MLPClassifier(hidden_layer_sizes=tuple(args.capas), activation="relu", solver="adam", alpha=0.0,
                        batch_size=1024, learning_rate_init=1e-3, random_state=SEED)
    idx_cl = [np.where(ytr == k)[0] for k in range(K)]
    hist = {"epoca": [], "train": [], "val": []}
    best, best_ep, best_val = None, 0, np.inf
    t0 = tic()
    for ep in range(1, args.epocas_max + 1):
        if wc is not None:        # sobremuestreo suave de clases raras SOLO en train
            extra = [rng.choice(idx_cl[k], int(len(idx_cl[k]) * (wc[k] - 1)), replace=True)
                     for k in range(K) if wc[k] > 1 and len(idx_cl[k])]
            idx = np.concatenate([np.arange(len(ytr))] + extra)
        else:
            idx = np.arange(len(ytr))
        mlp.partial_fit(Xtr[idx], ytr[idx], classes=labels)
        lt = log_loss(ytr[itr], mlp.predict_proba(Xtr[itr]), labels=labels)
        lv = log_loss(yva[iva], mlp.predict_proba(Xva[iva]), labels=labels)
        hist["epoca"].append(ep)
        hist["train"].append(lt)
        hist["val"].append(lv)
        if lv < best_val:
            best_val, best_ep = lv, ep
            best = ([c.copy() for c in mlp.coefs_], [b.copy() for b in mlp.intercepts_])
        if ep % 5 == 0 or ep == 1:
            print(f"      {etiqueta} época {ep:3d}  train={lt:.4f}  val={lv:.4f}  mejor={best_ep}  ({tic() - t0:.0f}s)")
        if ep >= args.epocas_min and ep - best_ep >= args.paciencia:
            break
    mlp.coefs_, mlp.intercepts_ = best
    info = {"epocas_min": args.epocas_min, "epocas_max": args.epocas_max, "epocas_corridas": len(hist["epoca"]),
            "mejor_epoca": best_ep, "paciencia": args.paciencia, "seg": tic() - t0,
            "cumple_min": len(hist["epoca"]) >= min(args.epocas_min, args.epocas_max)}
    return mlp, hist, info


# =======================================================================================
# Métricas
# =======================================================================================
def metricas(y, P, K):
    out = {}
    if K == 2:
        p = P[:, 1]
        pred = (p >= 0.5).astype(int)
        out.update({"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
                    "F1 (umbral .5)": f1_score(y, pred), "Precisión (.5)": precision_score(y, pred, zero_division=0),
                    "Recall (.5)": recall_score(y, pred), "Log-loss": log_loss(y, P, labels=[0, 1])})
    else:
        pred = P.argmax(1)
        out.update({"Macro F1": f1_score(y, pred, average="macro"), "Exactitud": (pred == y).mean(),
                    "ROC-AUC (macro OvR)": roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(K))),
                    "Log-loss": log_loss(y, P, labels=list(range(K)))})
        rc = recall_score(y, pred, average=None, labels=list(range(K)), zero_division=0)
        pr = precision_score(y, pred, average=None, labels=list(range(K)), zero_division=0)
        for k in range(K):
            out[f"Recall clase {k}"] = rc[k]
            out[f"Precisión clase {k}"] = pr[k]
    return out


def entrenar_problema(problema):
    print(f"\n===== {problema.upper()} =====")
    db, df, meta = cargar(problema)
    K = len(meta["class_names"])
    nombres = {int(k): v for k, v in meta["class_names"].items()}
    P = preparar(df, meta)
    wc = pesos_suaves(P["y"]["train"], K) if problema == "energia" else None
    rng = np.random.default_rng(SEED)
    print(f"  filas train/val/test: {len(P['y']['train']):,} / {len(P['y']['val']):,} / {len(P['y']['test']):,}  "
          f"| variables: {P['Xl']['train'].shape[1]}")
    R = {"problema": problema, "db": db, "df": df, "meta": meta, "K": K, "nombres": nombres, "P": P, "wc": wc,
         "modelos": {}, "hist": {}, "info": {}, "prob": {}}
    print("  Regresión Logística...")
    R["modelos"]["Regresión Logística"], R["hist"]["Regresión Logística"], R["info"]["Regresión Logística"] = \
        entrenar_lr(P, K, wc, rng)
    print("  XGBoost...")
    R["modelos"]["XGBoost"], R["hist"]["XGBoost"], R["info"]["XGBoost"] = entrenar_xgb(P, K, wc, rng)
    print("  Red Neuronal...")
    R["modelos"]["Red Neuronal"], R["hist"]["Red Neuronal"], R["info"]["Red Neuronal"] = entrenar_nn(P, K, wc, rng, problema)
    for m in MODELOS:
        X = "Xt" if m == "XGBoost" else "Xl"
        R["prob"][m] = {s: R["modelos"][m].predict_proba(P[X][s]) for s in ("val", "test")}
    filas = []
    for m in MODELOS:
        for s in ("val", "test"):
            filas.append({"modelo": m, "conjunto": s, **metricas(P["y"][s], R["prob"][m][s], K)})
    R["metricas"] = pd.DataFrame(filas)
    return R


# =======================================================================================
# Figuras de entrenamiento
# =======================================================================================
def fig_curvas(R):
    h, info = R["hist"], R["info"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    a = ax[0]
    a.plot(h["Regresión Logística"]["iter"], h["Regresión Logística"]["train"], marker="o", color=COLORES[0], label="train")
    a.plot(h["Regresión Logística"]["iter"], h["Regresión Logística"]["val"], marker="o", color=COLORES[2], label="validación")
    a.set(title="Regresión Logística", xlabel="Iteraciones del optimizador (lbfgs)", ylabel="Log-loss")
    if info["Regresión Logística"]["iter_convergencia"]:
        a.axvline(info["Regresión Logística"]["iter_convergencia"], color="k", ls=":", lw=1)
    a.legend()
    a = ax[1]
    a.plot(h["XGBoost"]["train"], color=COLORES[0], label="train")
    a.plot(h["XGBoost"]["val"], color=COLORES[2], label="validación")
    a.axvline(info["XGBoost"]["mejor_iter"] - 1, color="k", ls=":", lw=1)
    a.set(title="XGBoost (lr = 0.05)", xlabel="Número de árboles", ylabel="Log-loss")
    a.legend()
    a = ax[2]
    a.plot(h["Red Neuronal"]["epoca"], h["Red Neuronal"]["train"], color=COLORES[0], label="train")
    a.plot(h["Red Neuronal"]["epoca"], h["Red Neuronal"]["val"], color=COLORES[2], label="validación")
    a.axvline(info["Red Neuronal"]["mejor_epoca"], color="k", ls=":", lw=1)
    a.axvline(info["Red Neuronal"]["epocas_min"], color=COLORES[1], ls="--", lw=1)
    a.set(title="Red Neuronal (backpropagation)", xlabel="Época", ylabel="Log-loss")
    a.legend()
    f = guardar_fig(fig, f"{R['problema']}_curvas_entrenamiento.png")
    il, ix, inn = info["Regresión Logística"], info["XGBoost"], info["Red Neuronal"]
    txt = (f"Cada panel muestra cómo baja el error (log-loss) de entrenamiento y validación mientras el modelo "
           f"aprende; la línea punteada negra marca el punto óptimo. Regresión Logística: la pérdida de validación "
           + (f"se estabiliza hacia la iteración {il['iter_convergencia']} (cambio < 0.1% entre checkpoints), dentro del "
              f"tope de {il['max_iter']}. " if il["iter_convergencia"] else
              f"seguía bajando al llegar al tope de {il['max_iter']} iteraciones; el modelo no terminó de converger. ")
           + f"XGBoost: la mejor iteración es el árbol {ix['mejor_iter']} de un techo de {ix['techo']}; "
           + (f"se detuvo a los {ix['arboles_entrenados']} árboles porque la validación no mejoró en 50 rondas. "
              if ix["paro_temprano"] else "llegó al techo sin detenerse, conviene subirlo. ")
           + f"Red Neuronal: el mínimo de validación está en la época {inn['mejor_epoca']}; se entrenaron "
           f"{inn['epocas_corridas']} épocas (mínimo exigido {inn['epocas_min']}, línea naranja). "
           f"Si después del óptimo la curva de validación sube mientras la de entrenamiento sigue bajando, el "
           f"modelo está sobreajustando.")
    return f, txt


def fig_metricas(R):
    mt = R["metricas"]
    K = R["K"]
    clave = "PR-AUC" if K == 2 else "Macro F1"
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.35
    for i, s in enumerate(["val", "test"]):
        v = [mt[(mt.modelo == m) & (mt.conjunto == s)][clave].values[0] for m in MODELOS]
        b = ax.bar(np.arange(3) + (i - 0.5) * w, v, w, color=[COL_M[m] for m in MODELOS], alpha=1 if s == "test" else 0.5,
                   edgecolor="k", linewidth=0.4, label="prueba" if s == "test" else "validación")
        for x, val in zip(np.arange(3) + (i - 0.5) * w, v):
            ax.text(x, val, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(MODELOS)
    ax.set(ylabel=clave, title=f"{clave} por modelo (barra clara = validación, oscura = prueba)")
    f = guardar_fig(fig, f"{R['problema']}_metricas.png")
    t = mt[mt.conjunto == "test"].set_index("modelo")[clave]
    mejor = t.idxmax()
    txt = (f"Compara los tres modelos con {clave}"
           + (" (área bajo la curva Precision-Recall: la métrica adecuada cuando el fraude es ~6% y la exactitud engaña)."
              if K == 2 else " (promedio del F1 de cada clase, sin favorecer a la más grande).")
           + f" En prueba el mejor es {mejor} ({t[mejor]:.3f}); Regresión Logística {t['Regresión Logística']:.3f}, "
             f"XGBoost {t['XGBoost']:.3f}, Red Neuronal {t['Red Neuronal']:.3f}. La diferencia entre validación y "
             f"prueba debe ser pequeña; si fuera grande indicaría sobreajuste al ajustar sobre validación.")
    return f, txt


def fig_curvas_roc_pr(R):
    y = R["P"]["y"]["test"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in MODELOS:
        p = R["prob"][m]["test"][:, 1]
        pr, rc, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(rc, pr, color=COL_M[m], label=f"{m} (PR-AUC {average_precision_score(y, p):.3f})")
        ax[1].plot(fpr, tpr, color=COL_M[m], label=f"{m} (AUC {roc_auc_score(y, p):.3f})")
    ax[0].axhline(y.mean(), color="k", ls=":", lw=1)
    ax[0].set(xlabel="Recall", ylabel="Precisión", title="Curva Precision-Recall (prueba)")
    ax[1].plot([0, 1], [0, 1], "k:", lw=1)
    ax[1].set(xlabel="Tasa de falsos positivos", ylabel="Recall", title="Curva ROC (prueba)", xlim=(0, 0.3))
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    f = guardar_fig(fig, f"{R['problema']}_pr_roc.png")
    txt = (f"Izquierda: Precision-Recall; la línea punteada es la prevalencia de fraude ({pct(y.mean(), 2)}), el "
           f"rendimiento de un clasificador que no sabe nada. Cuanto más arriba y a la derecha, mejor. Derecha: ROC "
           f"(solo se muestra hasta 30% de falsos positivos, que es la zona operativa). Una curva que se pega a la "
           f"esquina superior izquierda captura mucho fraude con pocos clientes legítimos bloqueados.")
    return f, txt


def fig_confusion(R):
    K = R["K"]
    y = R["P"]["y"]["test"]
    nm = [R["nombres"][k] for k in range(K)]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a, m in zip(ax, MODELOS):
        pred = R["prob"][m]["test"].argmax(1)
        cm = confusion_matrix(y, pred, labels=list(range(K)))
        cmn = cm / cm.sum(1, keepdims=True).clip(1)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        a.grid(False)
        for i in range(K):
            for j in range(K):
                a.text(j, i, f"{cmn[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                       color="white" if cmn[i, j] > 0.5 else "black")
        a.set_xticks(range(K))
        a.set_yticks(range(K))
        a.set_xticklabels(nm)
        a.set_yticklabels(nm)
        a.set(title=m, xlabel="Predicción", ylabel="Real")
    f = guardar_fig(fig, f"{R['problema']}_confusion.png")
    t = R["metricas"][R["metricas"].conjunto == "test"].set_index("modelo")
    rc = ", ".join(f"{CORTO[m]} {t.loc[m, f'Recall clase {K - 1}']:.1%}" for m in MODELOS)
    txt = (f"Matrices de confusión en prueba, normalizadas por fila: cada fila es la clase real y muestra qué % se "
           f"predijo en cada clase (entre paréntesis, el conteo). La diagonal son los aciertos. Recall de la clase "
           f"más grave ({nm[-1]}): {rc}. Los errores fuera de la diagonal vecina (por ejemplo, predecir 'bajo' "
           f"cuando era 'alto') son los más costosos.")
    return f, txt


def fig_importancia(R):
    m = R["modelos"]["XGBoost"]
    nombres = R["P"]["nombres_t"]
    imp = pd.Series(m.get_booster().get_score(importance_type="gain"))
    imp.index = [nombres[int(i[1:])] if i.startswith("f") and i[1:].isdigit() else i for i in imp.index]
    imp = imp.sort_values(ascending=False).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([i.split("__")[-1] for i in imp.index], imp.values, color=COLORES[1])
    ax.set(xlabel="Ganancia promedio (gain)", title="XGBoost: variables más usadas para dividir")
    f = guardar_fig(fig, f"{R['problema']}_importancia.png")
    top = [i.split("__")[-1] for i in imp.index[::-1][:3]]
    txt = (f"Mide cuánto mejora el modelo cada vez que XGBoost divide con una variable (ganancia promedio). Las más "
           f"influyentes son {', '.join(top)}. Es importancia dentro del modelo, no causalidad; variables "
           f"correlacionadas se reparten el crédito.")
    return f, txt


def tabla_criterios(R):
    i = R["info"]
    return pd.DataFrame([
        {"modelo": "Regresión Logística", "criterio pedido": "150 a 300 iteraciones máximas",
         "configurado": f"max_iter = {i['Regresión Logística']['max_iter']}",
         "resultado": (f"estabilizó en ~{i['Regresión Logística']['iter_convergencia']} iteraciones"
                       if i["Regresión Logística"]["iter_convergencia"] else "no estabilizó en el tope"),
         "cumple": "Sí" if 150 <= i["Regresión Logística"]["max_iter"] <= 300 else "No"},
        {"modelo": "XGBoost", "criterio pedido": "techo 800-1,000 árboles, learning_rate = 0.05",
         "configurado": f"n_estimators = {i['XGBoost']['techo']}, learning_rate = 0.05, early stopping = 50",
         "resultado": f"mejor árbol: {i['XGBoost']['mejor_iter']} ({i['XGBoost']['arboles_entrenados']} entrenados)",
         "cumple": "Sí" if 800 <= i["XGBoost"]["techo"] <= 1000 else "No (techo modificado)"},
        {"modelo": "Red Neuronal", "criterio pedido": "mínimo 50 épocas hasta encontrar el óptimo",
         "configurado": f"mín. {i['Red Neuronal']['epocas_min']}, máx. {i['Red Neuronal']['epocas_max']}, "
                        f"paciencia {i['Red Neuronal']['paciencia']}, capas {tuple(args.capas)}",
         "resultado": f"óptimo en la época {i['Red Neuronal']['mejor_epoca']} ({i['Red Neuronal']['epocas_corridas']} corridas)",
         "cumple": "Sí" if i["Red Neuronal"]["epocas_corridas"] >= 50 else "No (prueba rápida)"},
    ])


# =======================================================================================
# PREGUNTAS - FRAUDE
# =======================================================================================
def q1_umbral(R):
    y_va, y_te = R["P"]["y"]["val"], R["P"]["y"]["test"]
    filas, ref = [], []
    sel = {}
    for m in MODELOS:
        pv, pt = R["prob"][m]["val"][:, 1], R["prob"][m]["test"][:, 1]
        fpr, tpr, thr = roc_curve(y_va, pv, drop_intermediate=False)
        ok = (tpr >= 0.80) & (fpr < 0.015)
        t_alto = thr[tpr >= 0.80].max() if (tpr >= 0.80).any() else np.nan
        t_bajo = thr[fpr < 0.015].min() if (fpr < 0.015).any() else np.nan
        if ok.any():
            t = thr[ok].max()
            factible = True
        else:
            cand = np.where(tpr >= 0.80)[0]
            t = thr[cand[np.argmin(fpr[cand])]]
            factible = False
        sel[m] = t
        for nombre, thv in [("elegido en validación", t), ("0.65", 0.65), ("0.82", 0.82)]:
            pred = pt >= thv
            rec = (pred & (y_te == 1)).sum() / (y_te == 1).sum()
            fp = (pred & (y_te == 0)).sum() / (y_te == 0).sum()
            prec = (pred & (y_te == 1)).sum() / max(pred.sum(), 1)
            (filas if nombre.startswith("elegido") else ref).append(
                {"modelo": m, "umbral": round(float(thv), 4), "regla": nombre,
                 "recall (prueba)": rec, "FPR (prueba)": fp, "precisión (prueba)": prec,
                 "cumple ≥80% y <1.5%": "Sí" if (rec >= 0.80 and fp < 0.015) else "No"})
        filas[-1]["ventana factible (val)"] = (f"[{t_bajo:.3f}, {t_alto:.3f}]" if factible else "no existe")
        filas[-1]["factible"] = factible
    tab, tab_ref = pd.DataFrame(filas), pd.DataFrame(ref)
    pr_val = {m: average_precision_score(y_va, R["prob"][m]["val"][:, 1]) for m in MODELOS}
    mejor = max(pr_val, key=pr_val.get)
    fila = tab[tab.modelo == mejor].iloc[0]
    # figura
    g = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m in MODELOS:
        pt = R["prob"][m]["test"][:, 1]
        rec = np.array([((pt >= t) & (y_te == 1)).sum() / (y_te == 1).sum() for t in g])
        fp = np.array([((pt >= t) & (y_te == 0)).sum() / (y_te == 0).sum() for t in g])
        ax[0].plot(g, rec * 100, color=COL_M[m], label=m)
        ax[1].plot(g, np.maximum(fp * 100, 1e-3), color=COL_M[m], label=m)
        ax[0].plot(sel[m], ((pt >= sel[m]) & (y_te == 1)).sum() / (y_te == 1).sum() * 100, "o", color=COL_M[m])
        ax[1].plot(sel[m], max(((pt >= sel[m]) & (y_te == 0)).sum() / (y_te == 0).sum() * 100, 1e-3), "o", color=COL_M[m])
    ax[0].axhline(80, color="k", ls="--", lw=1)
    ax[1].axhline(1.5, color="k", ls="--", lw=1)
    for a in ax:
        a.axvline(0.65, color="#7F7F7F", ls=":", lw=1)
        a.axvline(0.82, color="#7F7F7F", ls=":", lw=1)
        a.set_xlabel("Umbral de probabilidad")
    ax[0].set(ylabel="% de fraude capturado (recall)", title="Recall vs umbral (prueba)")
    ax[1].set(ylabel="% de legítimos bloqueados (FPR, escala log)", title="Falsos positivos vs umbral (prueba)", yscale="log",
              ylim=(0.01, 100))
    ax[0].legend()
    f = guardar_fig(fig, "fraude_q1_umbral.png")
    txt = ("Izquierda: a medida que sube el umbral se captura menos fraude (la línea discontinua marca la meta de "
           "80%). Derecha: a medida que sube el umbral se bloquean menos clientes legítimos (la línea discontinua "
           "marca el tope de 1.5%). Los círculos son el umbral elegido en validación para cada modelo (el más "
           "alto que aún captura ≥80%). Las líneas punteadas grises son los umbrales de ejemplo 0.65 y 0.82.")
    if fila["factible"]:
        resp = (f"Sí existe un umbral operativo. Con {mejor} (el de mayor PR-AUC en validación), un umbral de "
                f"{fila['umbral']:.3f} captura {fila['recall (prueba)']:.1%} del fraude real con "
                f"{fila['FPR (prueba)']:.2%} de clientes legítimos bloqueados en el conjunto de prueba "
                f"(ventana factible en validación: {fila['ventana factible (val)']}). ")
    else:
        resp = (f"Con {mejor} no existe un umbral que cumpla las dos condiciones a la vez: para capturar ≥80% del "
                f"fraude se necesita un umbral de {fila['umbral']:.3f}, que bloquea {fila['FPR (prueba)']:.2%} de "
                f"legítimos en prueba (supera 1.5%). ")
    r65 = tab_ref[(tab_ref.modelo == mejor) & (tab_ref.regla == "0.65")].iloc[0]
    r82 = tab_ref[(tab_ref.modelo == mejor) & (tab_ref.regla == "0.82")].iloc[0]
    resp += (f"Los umbrales de ejemplo con {mejor}: 0.65 → recall {r65['recall (prueba)']:.1%}, FPR "
             f"{r65['FPR (prueba)']:.2%} ({'cumple' if r65['cumple ≥80% y <1.5%'] == 'Sí' else 'no cumple'}); 0.82 → "
             f"recall {r82['recall (prueba)']:.1%}, FPR {r82['FPR (prueba)']:.2%} "
             f"({'cumple' if r82['cumple ≥80% y <1.5%'] == 'Sí' else 'no cumple'}). El umbral se eligió con "
             "validación y se reportó en prueba, para no ajustarlo sobre los mismos datos con que se evalúa.")
    return {"respuesta": resp, "tablas": [("Umbral elegido por modelo (selección en validación, medición en prueba)", tab.drop(columns=["factible"])),
                                          ("Umbrales de referencia 0.65 y 0.82", tab_ref)],
            "figuras": [(f, "Recall y falsos positivos según el umbral", txt)]}


def _segmentos(R):
    df, P = R["df"], R["P"]
    tr, te = P["idx"]["train"], P["idx"]["test"]
    d_tr, d_te = df.iloc[tr], df.iloc[te]
    q90 = d_tr["monto"].quantile(0.90)
    tasa_mcc = d_tr.groupby("categoria_mcc")["is_fraud"].agg(["mean", "size"])
    tasa_mcc = tasa_mcc[(tasa_mcc["size"] >= 500) & (tasa_mcc.index != "desconocido")].sort_values("mean", ascending=False)
    mcc_alto = list(tasa_mcc.index[:2])

    def feats(d):
        a = (d["monto"] >= q90).fillna(False).astype(int).values
        m = d["hora"].between(1, 5).astype(int).values if "hora" in d else d["es_madrugada"].values
        c = d["categoria_mcc"].isin(mcc_alto).astype(int).values
        return a, m, c
    return q90, mcc_alto, tasa_mcc, feats(d_tr), feats(d_te), feats(df.iloc[P["idx"]["val"]])


def q2_no_linealidad(R):
    P, y_te = R["P"], R["P"]["y"]["test"]
    q90, mcc_alto, tasa_mcc, f_tr, f_te, f_va = _segmentos(R)
    pr = {m: average_precision_score(y_te, R["prob"][m]["test"][:, 1]) for m in MODELOS}
    # LR + interacciones explícitas
    def con_int(X, f):
        a, m, c = f
        extra = np.column_stack([a, m, c, a * m, a * c, m * c, a * m * c]).astype(np.float32)
        return np.hstack([X, extra])
    lri = LogisticRegression(max_iter=args.lr_iter, C=1.0)
    lri.fit(con_int(P["Xl"]["train"], f_tr), P["y"]["train"])
    p_lri = lri.predict_proba(con_int(P["Xl"]["test"], f_te))[:, 1]
    pr["LR + interacciones explícitas"] = average_precision_score(y_te, p_lri)
    base = y_te.mean()
    lr_, xg_, nn_ = pr["Regresión Logística"], pr["XGBoost"], pr["Red Neuronal"]
    cierre = (pr["LR + interacciones explícitas"] - lr_) / (xg_ - lr_) if xg_ > lr_ else np.nan
    tab = pd.DataFrame([{"modelo": k, "PR-AUC (prueba)": v, "mejora absoluta vs LR": v - lr_,
                         "mejora relativa vs LR": (v / lr_ - 1) if lr_ > 0 else np.nan,
                         "veces sobre la prevalencia": v / base} for k, v in pr.items()])
    # celdas de interacción
    a, m, c = f_te
    pl, px, pn = (R["prob"][k]["test"][:, 1] for k in MODELOS)
    cel = []
    gap_total = (ll_fila(y_te, pl) - ll_fila(y_te, px)).sum()
    for av in (0, 1):
        for mv in (0, 1):
            for cv in (0, 1):
                k = (a == av) & (m == mv) & (c == cv)
                if k.sum() == 0:
                    continue
                g = (ll_fila(y_te[k], pl[k]) - ll_fila(y_te[k], px[k])).sum()
                cel.append({"monto alto": "sí" if av else "no", "madrugada (1-5 h)": "sí" if mv else "no",
                            "MCC de alto riesgo": "sí" if cv else "no", "n (prueba)": int(k.sum()),
                            "% de los datos": k.mean(), "fraude real": y_te[k].mean(),
                            "prob. media LR": pl[k].mean(), "prob. media XGB": px[k].mean(),
                            "% de la brecha de error LR–XGB": g / gap_total if gap_total > 0 else np.nan})
    cel = pd.DataFrame(cel)
    triple = cel[(cel["monto alto"] == "sí") & (cel["madrugada (1-5 h)"] == "sí") & (cel["MCC de alto riesgo"] == "sí")]
    # interacciones de XGBoost
    pares = None
    try:
        X = P["Xt"]["test"]
        sub = np.random.default_rng(SEED).choice(len(X), min(8000, len(X)), replace=False)
        bst = R["modelos"]["XGBoost"].get_booster()
        inter = bst.predict(xgb.DMatrix(X[sub]), pred_interactions=True)[:, :-1, :-1]
        nm = P["nombres_t"]
        orig = []
        for n in nm:
            base_n = n.split("__", 1)[1]
            for cc in P["cat"]:
                if base_n.startswith(cc + "_"):
                    base_n = cc
            orig.append(base_n)
        M = np.abs(inter).mean(0)
        agg = {}
        for i in range(len(nm)):
            for j in range(i + 1, len(nm)):
                if orig[i] != orig[j]:
                    key = tuple(sorted((orig[i], orig[j])))
                    agg[key] = agg.get(key, 0) + 2 * M[i, j]
        pares = pd.Series(agg).sort_values(ascending=False).head(8)
    except Exception as e:  # noqa
        print("   (aviso) no se pudieron calcular interacciones de XGBoost:", e)
    # figuras
    figs = []
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, col in zip(list(pr.keys()), [COLORES[0], COLORES[1], COLORES[3], COLORES[4]]):
        if k == "LR + interacciones explícitas":
            p = p_lri
        else:
            p = R["prob"][k]["test"][:, 1]
        pp, rr, _ = precision_recall_curve(y_te, p)
        ax.plot(rr, pp, color=col, label=f"{k} ({pr[k]:.3f})", ls="--" if "+" in k else "-")
    ax.axhline(base, color="k", ls=":", lw=1)
    ax.set(xlabel="Recall", ylabel="Precisión", title="Curva Precision-Recall: lineal vs no lineal (prueba)")
    ax.legend(fontsize=8)
    f = guardar_fig(fig, "fraude_q2_pr.png")
    figs.append((f, "Curvas Precision-Recall de los modelos", (
        f"PR-AUC en prueba: LR {lr_:.3f}, XGBoost {xg_:.3f}, Red Neuronal {nn_:.3f}; la línea punteada es la "
        f"prevalencia ({base:.3f}). La línea discontinua es una Regresión Logística a la que se le agregaron a mano "
        f"las interacciones monto alto × madrugada × MCC de riesgo: {pr['LR + interacciones explícitas']:.3f}.")))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    for cv, a_ in zip((0, 1), ax):
        Mx = np.zeros((2, 2))
        Nx = np.zeros((2, 2), int)
        for i, av in enumerate((0, 1)):
            for j, mv in enumerate((0, 1)):
                k = (a == av) & (m == mv) & (c == cv)
                Mx[i, j] = y_te[k].mean() * 100 if k.sum() else np.nan
                Nx[i, j] = k.sum()
        im = a_.imshow(Mx, cmap="OrRd", vmin=0, vmax=max(np.nanmax(Mx), 1))
        a_.grid(False)
        for i in range(2):
            for j in range(2):
                a_.text(j, i, f"{Mx[i, j]:.1f}%\n(n={Nx[i, j]:,})", ha="center", va="center", fontsize=9)
        a_.set_xticks([0, 1])
        a_.set_xticklabels(["no madrugada", "madrugada"])
        a_.set_yticks([0, 1])
        a_.set_yticklabels(["monto normal", "monto alto"])
        a_.set_title("MCC de alto riesgo" if cv else "otros MCC")
    f = guardar_fig(fig, "fraude_q2_heatmap.png")
    tr_ = triple.iloc[0] if len(triple) else None
    figs.append((f, "Tasa de fraude por combinación de monto, horario y giro", (
        f"Tasa real de fraude (prueba) según monto alto (≥ percentil 90 de train = {q90:,.0f}), madrugada (1–5 h) y "
        f"giro MCC de alto riesgo ({', '.join(mcc_alto)}, los dos con mayor fraude en train). Si el riesgo "
        f"fuera aditivo, la celda con los tres factores sería la suma de los efectos individuales; el color más "
        f"intenso en la esquina de 'monto alto + madrugada' dentro de los MCC de riesgo indica un efecto "
        f"multiplicativo."
        + (f" La combinación de los tres factores tiene {tr_['fraude real']:.1%} de fraude real (n = {tr_['n (prueba)']:,}), "
           f"frente a {base:.1%} en general; LR le asigna {tr_['prob. media LR']:.1%} en promedio y XGBoost "
           f"{tr_['prob. media XGB']:.1%}." if tr_ is not None else ""))))
    if pares is not None and len(pares):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.barh([" × ".join(k) for k in pares.index][::-1], pares.values[::-1], color=COLORES[1])
        ax.set(xlabel="Magnitud media de la interacción (|SHAP interaction|)", title="Interacciones más fuertes aprendidas por XGBoost")
        f = guardar_fig(fig, "fraude_q2_interacciones.png")
        figs.append((f, "Interacciones que XGBoost usa para predecir", (
            f"Valores de interacción SHAP calculados por XGBoost sobre una muestra de prueba: miden cuánto cambia la "
            f"predicción por el efecto conjunto de dos variables más allá de la suma de sus efectos separados. Las "
            f"más fuertes: {', '.join(' × '.join(k) for k in pares.index[:3])}.")))
    resp = (f"El PR-AUC pasa de {lr_:.3f} (Regresión Logística) a {xg_:.3f} con XGBoost "
            f"({xg_ - lr_:+.3f}, {(xg_ / lr_ - 1) * 100:+.1f}%) y a {nn_:.3f} con la Red Neuronal "
            f"({nn_ - lr_:+.3f}, {(nn_ / lr_ - 1) * 100:+.1f}%). ")
    if tr_ is not None:
        resp += (f"La interacción monto alto + madrugada + MCC de riesgo reúne solo {tr_['% de los datos']:.2%} de las "
                 f"transacciones pero concentra {tr_['% de la brecha de error LR–XGB']:.1%} de la diferencia de error "
                 f"(log-loss) entre LR y XGBoost. ")
    if not np.isnan(cierre):
        resp += (f"Al darle esas interacciones explícitas a la Regresión Logística, su PR-AUC sube a "
                 f"{pr['LR + interacciones explícitas']:.3f} y cierra {cierre:.0%} de la brecha con XGBoost: "
                 f"{'la mayor parte de la brecha se explica por esas interacciones' if cierre >= 0.5 else 'esas interacciones explican solo una parte; el resto viene de otras no linealidades'}. ")
    if pares is not None and len(pares):
        resp += f"Interacciones más fuertes en XGBoost: {', '.join(' × '.join(k) for k in pares.index[:3])}."
    return {"respuesta": resp, "tablas": [("PR-AUC en prueba", tab),
                                          ("Fraude y error por combinación de factores (prueba)", cel)], "figuras": figs}


def q3_ruido(R):
    h = R["hist"]["Red Neuronal"]
    ep, tl, vl = np.array(h["epoca"]), np.array(h["train"]), np.array(h["val"])
    b = int(vl.argmin())
    div = None
    for e in range(b + 1, len(vl) - 2):
        if vl[e] > vl[b] and vl[e + 1] > vl[b] and vl[e + 2] > vl[b] and tl[e + 2] < tl[b]:
            div = int(ep[e])
            break
    if div is None and b + 1 < len(vl):
        # divergencia aún no confirmada: ¿la validación ya está por encima del mínimo y train sigue bajando?
        if vl[-1] > vl[b] and tl[-1] < tl[b]:
            div = int(ep[b + 1])
    gap = vl - tl
    tab = pd.DataFrame({"época": ep, "train_loss": tl, "val_loss": vl, "brecha (val − train)": gap})
    tab_vis = tab[(tab["época"] % 5 == 0) | (tab["época"] == ep[b]) | (tab["época"] == ep[-1])].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(ep, tl, color=COLORES[0], label="train_loss")
    ax[0].plot(ep, vl, color=COLORES[2], label="val_loss")
    ax[0].axvline(ep[b], color="k", ls=":", label=f"mínimo val_loss (época {int(ep[b])})")
    if div is not None:
        ax[0].axvline(div, color=COLORES[1], ls="--", label=f"divergencia (época {div})")
        ax[0].axvspan(div, ep[-1], color=COLORES[1], alpha=0.1)
    ax[0].set(xlabel="Época", ylabel="Log-loss", title="Red Neuronal: train vs validación")
    ax[0].legend(fontsize=8)
    ax[1].plot(ep, gap, color=COLORES[4])
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(ep[b], color="k", ls=":")
    ax[1].set(xlabel="Época", ylabel="val_loss − train_loss", title="Brecha de generalización")
    f = guardar_fig(fig, "fraude_q3_ruido.png")
    descenso = (tl[b] - tl[-1]) / tl[b] if tl[b] > 0 else np.nan
    aumento = (vl[-1] - vl[b]) / vl[b]
    txt = (f"Izquierda: error de entrenamiento y de validación por época. Mientras ambas bajan, la red aprende patrones "
           f"generales; cuando la validación sube y el entrenamiento sigue bajando, la red empieza a memorizar, y "
           f"con ~1.5% de etiquetas invertidas lo que memoriza es ruido. El mínimo de val_loss ocurre en la época "
           f"{int(ep[b])}"
           + (f" y la divergencia se confirma desde la época {div}, la sombreada." if div is not None else
              "; no se observó una divergencia sostenida dentro de las épocas corridas.")
           + f" Derecha: la brecha val − train; su crecimiento es la medida del sobreajuste (en la época {int(ep[-1])}: "
             f"{gap[-1]:.4f}, frente a {gap[b]:.4f} en el óptimo).")
    if div is not None:
        resp = (f"La red alcanza su mínimo de validación en la época {int(ep[b])} (val_loss = {vl[b]:.4f}) y comienza a "
                f"sobreajustar el ruido en la época {div}: desde ahí val_loss queda por encima de su mínimo durante "
                f"3 épocas seguidas mientras train_loss sigue bajando. Al final ({int(ep[-1])} épocas) el error de "
                f"entrenamiento bajó {descenso:.1%} respecto al óptimo mientras el de validación subió "
                f"{aumento:.1%}. La época a usar en producción es la {int(ep[b])} (se conservó ese estado de la red).")
    else:
        resp = (f"En {int(ep[-1])} épocas no se observó una divergencia sostenida: el mínimo de val_loss está en la "
                f"época {int(ep[b])} y el entrenamiento se detuvo por paciencia. Con esta arquitectura y el volumen "
                f"de datos, la red todavía no sobreajusta el ruido de etiquetas de forma medible; para provocarlo "
                f"habría que aumentar capacidad (más neuronas) o seguir entrenando.")
    return {"respuesta": resp, "tablas": [("Pérdida por época (cada 5 épocas y en el óptimo)", tab_vis)],
            "figuras": [(f, "Divergencia entre train_loss y val_loss", txt)]}


# =======================================================================================
# PREGUNTAS - CHURN
# =======================================================================================
def q4_transicion(R):
    df, P = R["df"], R["P"]
    te, tr, va = P["idx"]["test"], P["idx"]["train"], P["idx"]["val"]
    d = df.iloc[te]
    y = d["riesgo_abandono"].values
    cand = [c for c in ["tasa_rebote", "duracion_promedio_sesion", "paginas_promedio_sesion", "dias_envio_promedio",
                        "tasa_devoluciones", "calificacion_promedio"] if c in d.columns]
    filas = []
    for c in cand:
        x = d[c].values.astype(float)
        r = {"variable": c}
        for nombre, (a, b) in {"AUC 1 vs 2": (1, 2), "AUC 0 vs 1": (0, 1)}.items():
            mk = np.isin(y, [a, b]) & ~np.isnan(x)
            auc = roc_auc_score(y[mk] == b, x[mk])
            r[nombre] = max(auc, 1 - auc)
            if nombre == "AUC 1 vs 2":
                r["sentido (1 → 2)"] = "sube" if auc >= .5 else "baja"
                r["mediana clase 1"] = np.nanmedian(x[y == 1])
                r["mediana clase 2"] = np.nanmedian(x[y == 2])
        filas.append(r)
    tab = pd.DataFrame(filas).sort_values("AUC 1 vs 2", ascending=False).reset_index(drop=True)
    # modelo dedicado 1 vs 2 + importancia por permutación
    Xt, ytr_all = P["Xt"], P["y"]
    mt = np.isin(ytr_all["train"], [1, 2])
    mv = np.isin(ytr_all["val"], [1, 2])
    mte = np.isin(ytr_all["test"], [1, 2])
    mod = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, tree_method="hist", n_jobs=-1,
                        random_state=SEED, early_stopping_rounds=30, eval_metric="logloss")
    mod.fit(Xt["train"][mt], (ytr_all["train"][mt] == 2).astype(int),
            eval_set=[(Xt["val"][mv], (ytr_all["val"][mv] == 2).astype(int))], verbose=False)
    Xs, ys = Xt["test"][mte], (ytr_all["test"][mte] == 2).astype(int)
    if len(Xs) > 40000:
        s = np.random.default_rng(SEED).choice(len(Xs), 40000, replace=False)
        Xs, ys = Xs[s], ys[s]
    auc0 = roc_auc_score(ys, mod.predict_proba(Xs)[:, 1])
    nom = P["nombres_t"]
    grupos = {}
    for i, n in enumerate(nom):
        base = n.split("__", 1)[1]
        for cc in P["cat"]:
            if base.startswith(cc + "_"):
                base = cc
        grupos.setdefault(base, []).append(i)
    rng = np.random.default_rng(SEED)
    imp = {}
    for g, cols in grupos.items():
        caidas = []
        for _ in range(3):
            Xp = Xs.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, cols] = Xs[perm][:, cols]
            caidas.append(auc0 - roc_auc_score(ys, mod.predict_proba(Xp)[:, 1]))
        imp[g] = float(np.mean(caidas))
    imp = pd.Series(imp).sort_values(ascending=False)
    tab_imp = pd.DataFrame({"variable": imp.index, "caída de AUC al permutarla": imp.values}).head(10)
    # figuras
    figs = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    t2 = tab.sort_values("AUC 1 vs 2")
    yy = np.arange(len(t2))
    ax[0].barh(yy + 0.2, t2["AUC 1 vs 2"], 0.4, color=COLORES[2], label="medio (1) vs alto (2)")
    ax[0].barh(yy - 0.2, t2["AUC 0 vs 1"], 0.4, color=COLORES[1], label="bajo (0) vs medio (1)")
    ax[0].set_yticks(yy)
    ax[0].set_yticklabels(t2["variable"])
    ax[0].axvline(0.5, color="k", ls=":", lw=1)
    ax[0].set(xlim=(0.45, 1), xlabel="AUC univariado (0.5 = no separa)", title="Poder de separación por variable (prueba)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].barh(imp.index[:8][::-1], imp.values[:8][::-1], color=COLORES[3])
    ax[1].set(xlabel="Caída del AUC al permutar la variable", title="Modelo dedicado medio vs alto (XGBoost)")
    f = guardar_fig(fig, "churn_q4_variables.png")
    top = tab.iloc[0]
    figs.append((f, "Qué variables distinguen riesgo medio de riesgo alto", (
        f"Izquierda: AUC de cada variable sola para distinguir riesgo medio de alto (rojo) y bajo de medio (naranja); "
        f"0.5 es azar y 1 es separación perfecta. Derecha: cuánto empeora un modelo XGBoost entrenado solo con usuarios "
        f"de riesgo medio y alto (AUC base {auc0:.3f}) si se desordena una variable; mide el aporte conjunto, no solo "
        f"individual. La variable que más separa individualmente es {top['variable']} (AUC {top['AUC 1 vs 2']:.3f}).")))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    nombres4 = [c for c in ["tasa_rebote", "duracion_promedio_sesion", "dias_envio_promedio", "tasa_devoluciones"] if c in d.columns]
    for a_, c in zip(ax, nombres4):
        datos = [d.loc[d["riesgo_abandono"] == k, c].dropna().values for k in (0, 1, 2)]
        bp = a_.boxplot(datos, showfliers=False, patch_artist=True, tick_labels=["0", "1", "2"])
        for p_, col in zip(bp["boxes"], COLORES):
            p_.set_facecolor(col)
            p_.set_alpha(0.7)
        a_.set(title=c, xlabel="riesgo_abandono")
    f = guardar_fig(fig, "churn_q4_boxplots.png")
    figs.append((f, "Distribución de las variables clave por nivel de riesgo", (
        "Cada caja resume el 50% central de los usuarios de la clase (la línea es la mediana; no se dibujan los "
        "valores extremos). Si las cajas de las clases 1 y 2 casi no se traslapan, la variable distingue bien "
        "entre riesgo medio y alto; un traslape grande significa poco poder de separación.")))
    cuatro = tab[tab["variable"].isin(["tasa_rebote", "duracion_promedio_sesion", "dias_envio_promedio", "tasa_devoluciones"])]
    orden4 = ", ".join(f"{r['variable']} (AUC {r['AUC 1 vs 2']:.3f})" for _, r in cuatro.iterrows())
    resp = (f"Entre las variables propuestas, el orden de poder de separación entre riesgo medio (1) y alto (2) es: "
            f"{orden4}. La que mejor discrimina de todas las agregadas es {top['variable']} (AUC {top['AUC 1 vs 2']:.3f}); "
            f"para la transición bajo→medio la mejor es {tab.sort_values('AUC 0 vs 1', ascending=False).iloc[0]['variable']} "
            f"(AUC {tab['AUC 0 vs 1'].max():.3f}). En el modelo dedicado, la variable cuya eliminación más daña el AUC "
            f"es {imp.index[0]} (−{imp.iloc[0]:.3f}). Precaución: el reporte marcó estas variables como posible fuga "
            f"(la etiqueta pudo generarse a partir de ellas), por lo que un poder de separación muy alto describe la "
            f"regla de la base más que una causa real del abandono.")
    return {"respuesta": resp, "tablas": [("Poder de separación por variable (prueba)", tab),
                                          ("Importancia por permutación, medio vs alto", tab_imp)], "figuras": figs}


def _barrido_pca(R, pcs, ks):
    P = R["P"]
    out = []
    for k in ks:
        cols = [f"PC{i + 1}" for i in range(k)]
        Xtr, Xva, Xte = (pcs.iloc[P["idx"][s]][cols].values.astype(np.float32) for s in ("train", "val", "test"))
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=args.lr_iter).fit(sc.transform(Xtr), P["y"]["train"])
        f_lr = f1_score(P["y"]["test"], lr.predict(sc.transform(Xte)), average="macro")
        xg = XGBClassifier(n_estimators=min(300, args.arboles), learning_rate=0.1, max_depth=6, tree_method="hist",
                           n_jobs=-1, random_state=SEED, early_stopping_rounds=20, eval_metric="mlogloss")
        xg.fit(Xtr, P["y"]["train"], eval_set=[(Xva, P["y"]["val"])], verbose=False)
        out.append({"componentes": k, "Macro F1 LR": f_lr, "Macro F1 XGB": f1_score(P["y"]["test"], xg.predict(Xte), average="macro")})
    return pd.DataFrame(out)


def q5_pca(R):
    P = R["P"]
    pcs_all = leer_sql(R["db"], "SELECT * FROM pca_scores")
    pcs = R["df"][["user_id"]].merge(pcs_all, on="user_id", how="left")
    var = leer_sql(R["db"], "SELECT * FROM pca_varianza")
    v5 = float(var["varianza_acumulada"].iloc[4])
    cols = [f"PC{i + 1}" for i in range(5)]
    Xtr, Xva, Xte = (pcs.iloc[P["idx"][s]][cols].values.astype(np.float32) for s in ("train", "val", "test"))
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=args.lr_iter, C=1.0).fit(sc.transform(Xtr), P["y"]["train"])
    xg = XGBClassifier(n_estimators=args.arboles, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                       tree_method="hist", n_jobs=-1, random_state=SEED, early_stopping_rounds=50, eval_metric="mlogloss")
    xg.fit(Xtr, P["y"]["train"], eval_set=[(Xva, P["y"]["val"])], verbose=False)
    yt = P["y"]["test"]
    f5 = {"Regresión Logística": f1_score(yt, lr.predict(sc.transform(Xte)), average="macro"),
          "XGBoost": f1_score(yt, xg.predict(Xte), average="macro")}
    mt = R["metricas"][R["metricas"].conjunto == "test"].set_index("modelo")["Macro F1"]
    full = {k: float(mt[k]) for k in ("Regresión Logística", "XGBoost")}
    tab = pd.DataFrame([{"modelo": k, "Macro F1 (todas las variables)": full[k], "Macro F1 (5 componentes)": f5[k],
                         "degradación (puntos de F1)": full[k] - f5[k],
                         "degradación relativa": (full[k] - f5[k]) / full[k]} for k in f5])
    ks = [k for k in (1, 2, 3, 5, 8, int(len(var))) if k <= len(var)]
    ks = sorted(set(ks))
    barr = _barrido_pca(R, pcs, ks)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    cum = var["varianza_acumulada"].values * 100
    ax[0].plot(range(1, len(cum) + 1), cum, marker="o", color=COLORES[0])
    ax[0].axvline(5, color=COLORES[2], ls="--")
    ax[0].axhline(v5 * 100, color=COLORES[2], ls=":", lw=1)
    ax[0].set(xlabel="Componentes", ylabel="% de varianza acumulada", title=f"Los 5 primeros explican {v5:.1%}")
    ax[1].plot(barr["componentes"], barr["Macro F1 LR"], marker="o", color=COLORES[0], label="Regresión Logística")
    ax[1].plot(barr["componentes"], barr["Macro F1 XGB"], marker="o", color=COLORES[1], label="XGBoost")
    ax[1].axvline(5, color=COLORES[2], ls="--", lw=1)
    ax[1].set(xlabel="Número de componentes usados", ylabel="Macro F1 (prueba)", title="Macro F1 al entrenar solo con componentes")
    ax[1].legend()
    f = guardar_fig(fig, "churn_q5_pca.png")
    txt = (f"Izquierda: varianza acumulada del PCA (ajustado con train); la línea roja marca el corte en 5 "
           f"componentes. Derecha: Macro F1 en prueba de cada modelo entrenado únicamente con los primeros k "
           f"componentes (XGBoost del barrido con 300 árboles y tasa 0.1 para acelerar; el punto de k = 5 de la "
           f"tabla usa la configuración completa). Si una curva sube rápido y se aplana, pocos componentes bastan; "
           f"si sigue subiendo, cada componente adicional aporta información.")
    d_lr, d_xg = full["Regresión Logística"] - f5["Regresión Logística"], full["XGBoost"] - f5["XGBoost"]
    resp = (f"Los primeros 5 componentes principales explican {v5:.1%} de la varianza del comportamiento del cliente. "
            f"Entrenando solo con ellos, el Macro F1 de la Regresión Logística pasa de {full['Regresión Logística']:.3f} "
            f"a {f5['Regresión Logística']:.3f} (−{d_lr:.3f}, {d_lr / full['Regresión Logística']:.1%}) y el de XGBoost de "
            f"{full['XGBoost']:.3f} a {f5['XGBoost']:.3f} (−{d_xg:.3f}, {d_xg / full['XGBoost']:.1%}). "
            f"{'La Regresión Logística se degrada más que XGBoost' if d_lr > d_xg else 'XGBoost se degrada más que la Regresión Logística'}"
            f" (diferencia de {abs(d_lr - d_xg):.3f} puntos); con 5 componentes la brecha XGBoost − LR es "
            f"{f5['XGBoost'] - f5['Regresión Logística']:+.3f} frente a {full['XGBoost'] - full['Regresión Logística']:+.3f} "
            f"con todas las variables.")
    return {"respuesta": resp, "tablas": [("Macro F1 con todas las variables vs 5 componentes (prueba)", tab),
                                          ("Barrido por número de componentes", barr)], "figuras": [(f, "Impacto del espacio latente (PCA)", txt)]}


def q6_canal(R):
    df, P = R["df"], R["P"]
    te = P["idx"]["test"]
    mt = R["metricas"][R["metricas"].conjunto == "val"].set_index("modelo")["Macro F1"]
    mejor = mt.idxmax()
    pred = R["prob"][mejor]["test"].argmax(1)
    d = df.iloc[te].copy()
    d["pred"] = pred
    d["canal"] = d["canal_adquisicion"].replace({"desconocido": "sin_canal"})
    filas = []
    for ch, g in d[d["riesgo_abandono"] == 2].groupby("canal"):
        n, fn = len(g), int((g["pred"] != 2).sum())
        lo, hi = wilson(fn, n)
        filas.append({"canal": ch, "usuarios clase 2 (prueba)": n, "falsos negativos": fn, "tasa FN": fn / n,
                      "IC95 inferior": lo, "IC95 superior": hi, "FN predichos como 1": int((g["pred"] == 1).sum()),
                      "FN predichos como 0": int((g["pred"] == 0).sum())})
    tab = pd.DataFrame(filas).sort_values("tasa FN", ascending=False).reset_index(drop=True)
    tres = tab[tab["canal"].isin(["social_ads", "paid_search", "organico"])]
    peor, peor3 = tab.iloc[0], (tres.iloc[0] if len(tres) else None)
    ct = np.array([[r["falsos negativos"], r["usuarios clase 2 (prueba)"] - r["falsos negativos"]] for _, r in tab.iterrows()])
    pval = stats.chi2_contingency(ct)[1] if len(ct) > 1 and ct.min() >= 0 else np.nan
    fig, ax = plt.subplots(figsize=(8, 4.2))
    t2 = tab.sort_values("tasa FN")
    err = np.array([t2["tasa FN"] - t2["IC95 inferior"], t2["IC95 superior"] - t2["tasa FN"]])
    col = [COLORES[2] if c in ("social_ads", "paid_search", "organico") else "#7F7F7F" for c in t2["canal"]]
    ax.barh(t2["canal"], t2["tasa FN"] * 100, xerr=err * 100, color=col, capsize=3)
    for i, v in enumerate(t2["tasa FN"] * 100):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set(xlabel="Tasa de falsos negativos en clase 2 (%)", title=f"Riesgo alto no detectado por canal ({mejor})")
    f = guardar_fig(fig, "churn_q6_canal.png")
    txt = (f"Entre los usuarios que realmente son de riesgo alto (clase 2) en prueba, qué porcentaje el modelo {mejor} "
           f"NO detecta, por canal de adquisición. Las barras de error son intervalos de confianza de 95% (Wilson); si "
           f"se traslapan, la diferencia entre canales puede ser azar. Rojo = los tres canales de la pregunta. "
           f"Prueba chi-cuadrada entre canales: p = {pval:.3g}.")
    resp = (f"Con {mejor} (el mejor Macro F1 en validación), el canal con mayor tasa de falsos negativos en abandono alto es "
            f"{peor['canal']} ({peor['tasa FN']:.1%}, IC95 {peor['IC95 inferior']:.1%}–{peor['IC95 superior']:.1%}, "
            f"n = {peor['usuarios clase 2 (prueba)']:,}). "
            + (f"Entre los tres canales de la pregunta el más alto es {peor3['canal']} ({peor3['tasa FN']:.1%}). "
               if peor3 is not None else "")
            + f"La diferencia entre canales {'es estadísticamente significativa' if pval < 0.05 else 'no es estadísticamente significativa'} "
              f"(chi-cuadrada p = {pval:.3g}); "
            + ("sugiere reglas de retención diferenciadas para ese canal." if pval < 0.05 else
               "por lo que no hay evidencia sólida para reglas diferenciadas por canal más allá de la general."))
    return {"respuesta": resp, "tablas": [(f"Falsos negativos de la clase 2 por canal (modelo {mejor}, prueba)", tab)],
            "figuras": [(f, "Falsos negativos por canal de adquisición", txt)]}


# =======================================================================================
# PREGUNTAS - ENERGÍA
# =======================================================================================
def q7_sobrecarga(R):
    df, P, meta = R["df"], R["P"], R["meta"]
    te = P["idx"]["test"]
    d = df.iloc[te].reset_index(drop=True)
    y = d["clase"].values
    zi = meta.get("zona_industrial")
    aviso = ""
    if zi:
        mk = ((d["temperatura_c"] > 30) & (d["zona"] == zi)).values
    else:
        mk = (d["temperatura_c"] > 30).values
        aviso = " (AVISO: no se detectó zona industrial; se usaron todas las zonas)"
    filas = []
    for m in MODELOS:
        pred = R["prob"][m]["test"].argmax(1)
        for nombre, s in [("T > 30 °C en zona industrial" if zi else "T > 30 °C (todas las zonas)", mk), ("todas las lecturas de prueba", np.ones(len(d), bool))]:
            tp = int(((pred == 2) & (y == 2) & s).sum())
            fn = int(((pred != 2) & (y == 2) & s).sum())
            fp = int(((pred == 2) & (y != 2) & s).sum())
            rl, rh = wilson(tp, tp + fn)
            pl_, ph = wilson(tp, tp + fp)
            filas.append({"modelo": m, "subconjunto": nombre, "lecturas": int(s.sum()), "eventos clase 2": tp + fn,
                          "TP": tp, "FN": fn, "FP": fp, "Recall": tp / (tp + fn) if tp + fn else np.nan,
                          "Recall IC95": f"{rl:.2f}–{rh:.2f}" if tp + fn else "n/d",
                          "Precisión": tp / (tp + fp) if tp + fp else np.nan,
                          "Precisión IC95": f"{pl_:.2f}–{ph:.2f}" if tp + fp else "n/d"})
    tab = pd.DataFrame(filas)
    sub = tab[tab["subconjunto"].str.startswith("T >")]
    nn = sub[sub.modelo == "Red Neuronal"].iloc[0]
    nn_all = tab[(tab.modelo == "Red Neuronal") & (tab.subconjunto.str.startswith("todas"))].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, met, ic in zip(ax, ["Recall", "Precisión"], ["Recall IC95", "Precisión IC95"]):
        vals = list(sub[met].values) + [nn_all[met]]
        etiq = [CORTO[m] for m in sub["modelo"]] + ["RN (todas)"]
        cols = [COL_M[m] for m in sub["modelo"]] + ["#7F7F7F"]
        a_.bar(etiq, np.nan_to_num(vals), color=cols)
        for i, v in enumerate(vals):
            a_.text(i, 0 if np.isnan(v) else v, "n/d" if np.isnan(v) else f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        a_.set(ylim=(0, 1.05), title=f"{met} de la clase crítica")
    f = guardar_fig(fig, "energia_q7_sobrecarga.png")
    txt = (f"Recall (de las sobrecargas reales, cuántas detecta el modelo) y precisión (de las que el modelo anuncia, "
           f"cuántas son reales) para la clase 2 en lecturas con temperatura > 30 °C"
           f"{' en zona ' + zi if zi else ''}{aviso}. La barra gris es la Red Neuronal sobre todas las lecturas de prueba, "
           f"como referencia. Con pocos eventos reales los porcentajes son inestables: ver los intervalos de la tabla.")
    resp = (f"En lecturas con temperatura > 30 °C{' en zona ' + zi if zi else ''}{aviso}, la Red Neuronal detecta "
            f"{nn['TP']} de {nn['eventos clase 2']} sobrecargas críticas reales (Recall = "
            f"{'n/d' if np.isnan(nn['Recall']) else f'{nn['Recall']:.1%}'}, IC95 {nn['Recall IC95']}) con una precisión de "
            f"{'n/d' if np.isnan(nn['Precisión']) else f'{nn['Precisión']:.1%}'} (IC95 {nn['Precisión IC95']}); hubo {nn['FP']} "
            f"falsas alarmas. En todo el conjunto de prueba su Recall es "
            f"{nn_all['Recall']:.1%} y su precisión {nn_all['Precisión']:.1%}. La definición de la clase 2 usa la "
            f"corriente, que el modelo no ve; su capacidad de anticipar depende de consumo_kwh y de señales débiles, "
            f"por lo que no debe leerse como una detección independiente de la corriente.")
    return {"respuesta": resp, "tablas": [("Recall y precisión de la clase 2 (prueba)", tab)], "figuras": [(f, "Sobrecarga crítica con temperatura > 30 °C", txt)]}


def q8_loadings(R):
    db = R["db"]
    load = leer_sql(db, "SELECT * FROM pca_loadings")
    var = leer_sql(db, "SELECT * FROM pca_varianza")
    sep = leer_sql(db, "SELECT * FROM pca_separacion")
    comb = leer_sql(db, "SELECT * FROM combinaciones_fisicas")
    colauc = [c for c in sep.columns if c.startswith("AUC")][0]
    jb = int(sep[colauc].values.argmax())
    pc = sep["componente"].iloc[jb]
    L = load.set_index("variable")[pc]
    orden = L.abs().sort_values(ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(sep["componente"], sep[colauc], color=[COLORES[2] if i == jb else COLORES[0] for i in range(len(sep))])
    ax[0].axhline(0.5, color="k", ls=":", lw=1)
    ax[0].set(ylim=(0.45, 1), ylabel="AUC nominal vs elevada", title="Separación por componente")
    ax[1].barh(L.index[::-1], L.values[::-1], color=[COLORES[2] if v > 0 else COLORES[0] for v in L.values[::-1]])
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set(xlabel="carga (loading)", title=f"Composición de {pc}")
    f = guardar_fig(fig, "energia_q8_loadings.png")
    txt = (f"Izquierda: qué tan bien cada componente separa la carga nominal de la elevada (AUC); el mejor es {pc} "
           f"(AUC = {sep[colauc].iloc[jb]:.3f}). Derecha: de qué variables físicas está hecho ese componente; "
           f"barras del mismo signo se suman en el componente, de signo opuesto se restan.")
    tabs = [("Cargas del PCA físico", load), ("Varianza explicada", var), ("Separación por componente", sep),
            ("Magnitudes físicas por separación", comb)]
    comb_top = comb.iloc[0]
    dom = ", ".join(f"{v} ({L[v]:+.2f})" for v in orden.index[:2])
    ev1 = var["varianza_explicada"].iloc[0]
    resp = (f"El componente que mejor separa carga nominal de elevada es {pc} (AUC = {sep[colauc].iloc[jb]:.3f}) y "
            f"está dominado por {dom}. "
            + ("Es una combinación en la que " + " y ".join(
                f"{v} {'suma' if L[v] > 0 else 'resta'}" for v in orden.index[:2]) + ". " if len(orden) >= 2 else "")
            + f"Aun así, {pc} explica {var['varianza_explicada'].iloc[jb]:.1%} de la varianza total y el primer componente solo "
              f"{ev1:.1%}: las cuatro variables son casi independientes y no existe una combinación dominante que concentre "
              f"la varianza. Entre las magnitudes físicas, la que mejor separa es {comb_top['magnitud']} (AUC = "
              f"{comb_top['AUC_nominal_vs_elevada']:.3f}). Como la clase se define con la corriente, la separación la "
              f"aporta la corriente (y la potencia V·I, que la contiene); voltaje, factor de potencia y temperatura "
              f"aportan poco por sí solos.")
    return {"respuesta": resp, "tablas": tabs, "figuras": [(f, "Cargas del componente que separa nominal de elevada", txt)]}


def q9_infraestructura(R):
    df, P = R["df"], R["P"]
    te = P["idx"]["test"]
    mv = R["metricas"][R["metricas"].conjunto == "val"].set_index("modelo")["Macro F1"]
    mejor = mv.idxmax()
    d = df.iloc[te].reset_index(drop=True)
    d["pred"] = R["prob"][mejor]["test"].argmax(1)
    d["antigua"] = d["anio_instalacion"] < 2005
    d["error"] = d["pred"] != d["clase"]
    filas = []
    for nombre, g in [("instaladas antes de 2005", d[d.antigua]), ("instaladas en 2005 o después", d[~d.antigua])]:
        n, e = len(g), int(g["error"].sum())
        c2 = int((g["clase"] == 2).sum())
        ce = int((g["clase"] >= 1).sum())
        lo, hi = wilson(e, n)
        rc = ((g["pred"] == 2) & (g["clase"] == 2)).sum() / c2 if c2 else np.nan
        filas.append({"grupo": nombre, "lecturas": n, "errores": e, "tasa de error": e / n, "IC95 error": f"{lo:.4f}–{hi:.4f}",
                      "eventos críticos": c2, "frecuencia de críticos": c2 / n, "carga elevada o crítica": ce / n,
                      "recall clase 2": rc})
    tab = pd.DataFrame(filas)
    a, b = tab.iloc[0], tab.iloc[1]
    p_err = stats.chi2_contingency([[a["errores"], a["lecturas"] - a["errores"]], [b["errores"], b["lecturas"] - b["errores"]]])[1]
    p_ev = stats.chi2_contingency([[a["eventos críticos"], a["lecturas"] - a["eventos críticos"]],
                                   [b["eventos críticos"], b["lecturas"] - b["eventos críticos"]]])[1]
    d["bloque"] = pd.cut(d["anio_instalacion"], [1994, 2004, 2014, 2024], labels=["1995–2004", "2005–2014", "2015–2024"])
    bl = d.groupby("bloque", observed=True).agg(error=("error", "mean"), criticos=("clase", lambda s: (s == 2).mean()), n=("clase", "size")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(bl["bloque"].astype(str), bl["error"] * 100, color=COLORES[0])
    ax[0].set(ylabel="% de lecturas mal clasificadas", title=f"Tasa de error por época de instalación ({mejor})")
    ax[1].bar(bl["bloque"].astype(str), bl["criticos"] * 100, color=COLORES[2])
    ax[1].set(ylabel="% de lecturas en sobrecarga crítica", title="Frecuencia de eventos críticos")
    for a_, col in zip(ax, ["error", "criticos"]):
        for i, v in enumerate(bl[col] * 100):
            a_.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    f = guardar_fig(fig, "energia_q9_infraestructura.png")
    txt = (f"Izquierda: porcentaje de lecturas de prueba mal clasificadas por {mejor} según el periodo de instalación de "
           f"la subestación. Derecha: porcentaje de lecturas que son sobrecarga crítica real en cada periodo. Prueba "
           f"chi-cuadrada, antes de 2005 vs después: error p = {p_err:.3g}; frecuencia de críticos p = {p_ev:.3g}.")
    mayor_err = "mayor" if a["tasa de error"] > b["tasa de error"] else "menor"
    mayor_ev = "mayor" if a["frecuencia de críticos"] > b["frecuencia de críticos"] else "menor"
    resp = (f"Con {mejor}, las subestaciones instaladas antes de 2005 tienen una tasa de error de clasificación de "
            f"{a['tasa de error']:.2%} frente a {b['tasa de error']:.2%} en las modernas ({mayor_err}; "
            f"{'diferencia significativa' if p_err < 0.05 else 'diferencia no significativa'}, p = {p_err:.3g}). La "
            f"frecuencia de eventos críticos es {a['frecuencia de críticos']:.3%} en las antiguas frente a "
            f"{b['frecuencia de críticos']:.3%} en las modernas ({mayor_ev}; "
            f"{'significativa' if p_ev < 0.05 else 'no significativa'}, p = {p_ev:.3g}). "
            + ("No hay evidencia de que la antigüedad de la infraestructura aumente ni los errores ni los eventos críticos."
               if (p_err >= 0.05 and p_ev >= 0.05) else
               "Hay evidencia de una diferencia asociada a la antigüedad; conviene revisarla con el docente antes de "
               "atribuirla a la infraestructura, porque la etiqueta se define por corriente y no por fallas reales."))
    return {"respuesta": resp, "tablas": [(f"Error y eventos críticos por antigüedad (modelo {mejor}, prueba)", tab)],
            "figuras": [(f, "Vulnerabilidad por antigüedad de la subestación", txt)]}


def ablacion_energia(R):
    """Mide cuánto depende el modelo de consumo_kwh (proxy parcial de la corriente que define la etiqueta)."""
    P, K = R["P"], R["K"]
    keep = [i for i, n in enumerate(P["nombres_t"]) if "consumo_kwh" not in n]
    Xtr, Xva, Xte = (P["Xt"][s][:, keep] for s in ("train", "val", "test"))
    ytr, yva, yte = P["y"]["train"], P["y"]["val"], P["y"]["test"]
    m = XGBClassifier(n_estimators=min(500, args.arboles), learning_rate=0.05, max_depth=6, tree_method="hist", n_jobs=-1,
                      random_state=SEED, early_stopping_rounds=30, eval_metric="mlogloss")
    m.fit(Xtr, ytr, sample_weight=R["wc"][ytr], eval_set=[(Xva, yva)], verbose=False)
    pr = m.predict(Xte)
    base = R["metricas"][(R["metricas"].modelo == "XGBoost") & (R["metricas"].conjunto == "test")].iloc[0]
    return pd.DataFrame([
        {"XGBoost": "con consumo_kwh", "Macro F1": base["Macro F1"], "Recall clase 2": base["Recall clase 2"], "Recall clase 1": base["Recall clase 1"]},
        {"XGBoost": "sin consumo_kwh", "Macro F1": f1_score(yte, pr, average="macro"),
         "Recall clase 2": recall_score(yte, pr, labels=[2], average=None, zero_division=0)[0],
         "Recall clase 1": recall_score(yte, pr, labels=[1], average=None, zero_division=0)[0]}])


# =======================================================================================
# Ejecución y construcción del informe
# =======================================================================================
R_ALL = {}
for pb in args.problemas:
    R_ALL[pb] = entrenar_problema(pb)

QS = {}
for pb, R in R_ALL.items():
    print(f"\nPreguntas de {pb}...")
    if pb == "fraude":
        QS[1], QS[2], QS[3] = q1_umbral(R), q2_no_linealidad(R), q3_ruido(R)
    if pb == "churn":
        QS[4], QS[5], QS[6] = q4_transicion(R), q5_pca(R), q6_canal(R)
    if pb == "energia":
        QS[7], QS[8], QS[9] = q7_sobrecarga(R), q8_loadings(R), q9_infraestructura(R)
        R["ablacion"] = ablacion_energia(R)

TITULOS = {
    1: "Pregunta 1. Optimización del umbral operativo", 2: "Pregunta 2. No linealidad del riesgo",
    3: "Pregunta 3. Resistencia al ruido de etiqueta", 4: "Pregunta 4. Detección temprana de transición de riesgo",
    5: "Pregunta 5. Impacto del espacio latente (PCA)", 6: "Pregunta 6. Segmentación por canal de adquisición",
    7: "Pregunta 7. Anticipación de sobrecarga crítica", 8: "Pregunta 8. Dominancia física en componentes principales",
    9: "Pregunta 9. Vulnerabilidad por infraestructura"}
ENUNC = {
    1: "¿Qué umbral de probabilidad (por ejemplo, 0.65 vs. 0.82) permite capturar al menos el 80% del fraude real manteniendo la tasa de falsos positivos por debajo del 1.5%?",
    2: "¿Cuánto mejora el PR-AUC al pasar de la Regresión Logística a XGBoost y la Red Neuronal, y qué interacciones (monto alto + madrugada + MCC de alto riesgo) explican esa brecha?",
    3: "Considerando el ~1.5% de etiquetas invertidas, ¿en qué época exacta la Red Neuronal comienza a sobreajustar el ruido (divergencia entre train_loss y val_loss)?",
    4: "¿Qué variables agregadas de navegación (tasa_rebote, duracion_promedio_sesion) y logística (dias_envio, tasa_devoluciones) discriminan con mayor precisión a los usuarios en Riesgo Medio (clase 1) antes de que escalen a Riesgo Alto (clase 2)?",
    5: "¿Qué porcentaje de varianza explican los primeros 5 componentes principales y cuánto se degrada el Macro F1 de la Regresión Logística frente a XGBoost al entrenar solo con esos componentes?",
    6: "¿Qué canal de adquisición (Social_Ads, Paid_Search, Organico) concentra la mayor tasa de falsos negativos en abandono alto y requiere reglas de retención diferenciadas?",
    7: "¿Con qué sensibilidad (Recall) y precisión identifica la Red Neuronal los eventos de Sobrecarga Crítica (clase 2) cuando la temperatura ambiental supera los 30 °C en zonas industriales?",
    8: "Al inspeccionar las cargas (loadings) del PCA, ¿qué combinación física entre voltaje_v, corriente_a, factor_potencia y temperatura_c explica la separación entre carga nominal y elevada?",
    9: "¿Presentan las subestaciones instaladas antes de 2005 una mayor tasa de error de clasificación o mayor frecuencia de eventos críticos frente a las subestaciones modernas?"}
NOMBRE_PB = {"fraude": "Detección de fraude (fintech_fraud_clean.db)", "churn": "Abandono de clientes (ecommerce_churn_ltv_clean.db)",
             "energia": "Estabilidad de red eléctrica (smart_grid_energy_clean.db)"}

inf = Informe("Fase 3. Entrenamiento, épocas y resultados",
              "Regresión Logística · XGBoost · Red Neuronal con backpropagation — Proyecto Parcial 2")
inf.h1("Resumen")
inf.p("Este informe contiene, en este orden: (1) los resultados del entrenamiento de cada base con sus gráficas, "
      "(2) las gráficas del PCA explicadas, y (3) la respuesta a cada una de las nueve preguntas analíticas.")
inf.bullets([
    "Partición 60% entrenamiento, 20% validación, 20% prueba, definida una sola vez en la BD de modelado. Toda la "
    "transformación (imputación, escalado, codificación, PCA) se ajusta únicamente con entrenamiento.",
    "Las decisiones (umbral, época óptima, mejor modelo) se toman con validación; las cifras que se reportan como "
    "resultado final son de prueba.",
    "Criterios de épocas: Red Neuronal ≥ 50 épocas hasta hallar el óptimo; Regresión Logística con 150–300 "
    "iteraciones máximas; XGBoost con techo de 1,000 árboles y learning_rate = 0.05.",
])
if "resumen" in locals():
    pass
inf.salto()
inf.h1("Parte 1. Resultados del entrenamiento")
for pb, R in R_ALL.items():
    inf.h2(NOMBRE_PB[pb])
    P = R["P"]
    inf.p(f"Filas: entrenamiento {len(P['y']['train']):,}, validación {len(P['y']['val']):,}, prueba {len(P['y']['test']):,}. "
          f"Variables de entrada tras codificar: {P['Xl']['train'].shape[1]}. Variables excluidas por riesgo de fuga o por ser "
          f"identificadores: {'; '.join(R['meta']['excluidas'])}.")
    if R["wc"] is not None:
        inf.p("La clase crítica es rara; solo en el entrenamiento se usaron pesos suaves (≈ √(n_mayoritaria / n_clase)) "
              "para que el modelo no la ignore. Validación y prueba conservan su distribución real.", cursiva=True)
    inf.h3("Épocas necesarias y criterios de convergencia")
    inf.tabla(tabla_criterios(R), decimales=3)
    f, t = fig_curvas(R)
    inf.figura(f, "Curvas de entrenamiento de los tres modelos", t)
    inf.h3("Métricas por modelo")
    inf.tabla(R["metricas"], decimales=4)
    f, t = fig_metricas(R)
    inf.figura(f, "Comparación de modelos", t)
    if R["K"] == 2:
        f, t = fig_curvas_roc_pr(R)
        inf.figura(f, "Curvas Precision-Recall y ROC", t)
    else:
        f, t = fig_confusion(R)
        inf.figura(f, "Matrices de confusión (prueba)", t)
    f, t = fig_importancia(R)
    inf.figura(f, "Importancia de variables en XGBoost", t)
    if pb == "energia":
        inf.h3("Prueba de dependencia de consumo_kwh")
        inf.p("consumo_kwh se relaciona con la corriente (que define la etiqueta). Para medir cuánto depende el modelo "
              "de esa variable se reentrenó XGBoost sin ella:")
        inf.tabla(R["ablacion"], decimales=4)
        a = R["ablacion"]
        inf.p(f"Al quitar consumo_kwh el Macro F1 pasa de {a.iloc[0]['Macro F1']:.3f} a {a.iloc[1]['Macro F1']:.3f}. "
              + ("Una caída grande confirma que consumo_kwh actúa como proxy de la corriente: el desempeño del modelo "
                 "se debe sobre todo a esa variable." if a.iloc[0]["Macro F1"] - a.iloc[1]["Macro F1"] > 0.1 else
                 "La caída es moderada: el desempeño no depende exclusivamente de esa variable."))
    inf.salto()

inf.h1("Parte 2. Gráficas del PCA explicadas")
inf.p("Los componentes principales se ajustaron únicamente con entrenamiento y se proyectaron los datos de prueba. "
      "El PCA es no supervisado: ordena las direcciones por cuánta varianza tienen, no por cuánto ayudan a predecir.")
for pb, R in R_ALL.items():
    inf.h2(NOMBRE_PB[pb])
    for it in cargar_manifest(os.path.join(DIRS[pb], "figuras_manifest.json")):
        inf.figura(it["archivo"], it["titulo"], it["texto"])
inf.salto()

inf.h1("Parte 3. Respuestas a las preguntas analíticas")
grupos = [("A. Detección de fraude", [1, 2, 3], "fraude"), ("B. Abandono de clientes", [4, 5, 6], "churn"),
          ("C. Estabilidad de red eléctrica", [7, 8, 9], "energia")]
resumen = []
for nombre, qs, pb in grupos:
    if pb not in R_ALL:
        continue
    inf.h2(nombre)
    for q in qs:
        r = QS[q]
        inf.h3(TITULOS[q])
        inf.p(ENUNC[q], cursiva=True)
        inf.respuesta(r["respuesta"])
        for t, df_ in r["tablas"]:
            inf.p(t, negrita=True)
            inf.tabla(df_, decimales=4)
        for f, ti, tx in r["figuras"]:
            inf.figura(f, ti, tx)
        resumen.append({"pregunta": TITULOS[q], "respuesta breve": r["respuesta"][:260] + ("…" if len(r["respuesta"]) > 260 else "")})

inf.h1("Conclusiones y advertencias")
inf.bullets([
    "Fuga en energía: la etiqueta se define con corriente_a, por lo que no se usó como predictora; consumo_kwh es un proxy "
    "parcial y su efecto se midió con una ablación. Los umbrales de clase (94.3 A y 63 A) son supuestos por confirmar.",
    "Fuga posible en abandono: las variables de navegación y logística separan fuertemente las clases (C-13 del reporte); "
    "un desempeño alto puede reflejar la regla con que se construyó la etiqueta.",
    "Fraude: la partición es por cliente y los umbrales (percentil 90 del monto, MCC de riesgo) se calcularon solo con entrenamiento.",
    "Los intervalos de confianza de las preguntas 6, 7 y 9 deben leerse junto con el tamaño de muestra: con pocos eventos "
    "las tasas son inestables.",
    "Las cifras provienen de la ejecución de este script sobre las bases de modelado; si se cambia la semilla, el submuestreo "
    "o la arquitectura, los números pueden variar ligeramente.",
])
ruta = inf.guardar(os.path.join(OUT, "Reporte_Fase3.docx"))
pd.concat([R["metricas"].assign(problema=pb) for pb, R in R_ALL.items()]).to_csv(os.path.join(OUT, "metricas_fase3.csv"), index=False)
pd.DataFrame(resumen).to_csv(os.path.join(OUT, "respuestas_resumen.csv"), index=False)
print("\nListo. Informe:", ruta)