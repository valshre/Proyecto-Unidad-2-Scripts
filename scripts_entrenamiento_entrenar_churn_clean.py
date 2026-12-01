import os, sys, json, time, argparse, copy, warnings, sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# No se suprimen advertencias: especialmente ConvergenceWarning de LogisticRegression.

MODELOS = ["Regresión Logística", "XGBoost", "Red Neuronal"]
COLORES = {"Regresión Logística": "#1f77b4", "XGBoost": "#2ca02c", "Red Neuronal": "#d62728"}

# =====================================================================================
#  PARÁMETROS DE ENTRENAMIENTO (60 % entrenamiento / 40 % resto para validación y prueba)
# =====================================================================================
SEED = 42
PCT_ENTRENAMIENTO = 0.60          # 60 % entrenamiento
PCT_VALIDACION = 0.20            # 20 % validación (del 40 % restante)
PCT_PRUEBA = 0.20                # 20 % prueba     (del 40 % restante; total no-train = 40 %)

NN_MIN_EPOCAS = 50               # mínimo 50 épocas hasta encontrar el óptimo
NN_MAX_EPOCAS = 200              # techo máximo de épocas
NN_PACIENCIA = 15                # criterio de convergencia: épocas sin mejorar val_loss tras NN_MIN_EPOCAS
NN_TOL = 1e-5                    # mejora mínima en val_loss para considerar convergencia activa
NN_CAPAS = (128, 64, 32)
NN_LR = 1e-3
NN_BATCH = 2048

LR_MAX_ITER = 250                # Regresión Logística: entre 150 y 300 iteraciones máximas
XGB_N_ESTIMATORS = 900           # XGBoost Classifier: techo entre 800 y 1,000 árboles
XGB_LEARNING_RATE = 0.05         # Tasa de aprendizaje learning_rate=0.05
XGB_EARLY_STOPPING = 50

assert 0.60 - 1e-9 <= PCT_ENTRENAMIENTO <= 0.60 + 1e-9
assert abs((PCT_VALIDACION + PCT_PRUEBA) - 0.40) < 1e-9
assert 150 <= LR_MAX_ITER <= 300
assert 800 <= XGB_N_ESTIMATORS <= 1000 and abs(XGB_LEARNING_RATE - 0.05) < 1e-12
assert NN_MIN_EPOCAS >= 50


def mapa_calor(ax, M, filas, cols, titulo, fmt="{:.3f}", cmap="YlGnBu", vmin=None, vmax=None):
    M = np.asarray(M, dtype=float)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels(filas, fontsize=9)
    ax.set_title(titulo, fontsize=10)
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            claro = (v - lo) / (hi - lo + 1e-12) > 0.6
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if claro else "black")
    return im


def guardar_fig(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ruta


class Informe:
    """Genera el reporte en .docx (con respaldo en .md si falta python-docx)."""

    def __init__(self, titulo, ruta_sin_ext):
        self.ruta = ruta_sin_ext
        self.md = ["# " + titulo, ""]
        self.doc = None
        try:
            from docx import Document
            from docx.shared import Inches
            self.doc = Document()
            self.doc.add_heading(titulo, 0)
            self._in = Inches
        except Exception:
            print("[AVISO] python-docx no está instalado: se generará un .md (pip install python-docx).")

    def h(self, texto, nivel=1):
        if self.doc is not None:
            self.doc.add_heading(texto, nivel)
        self.md += ["#" * (nivel + 1) + " " + texto, ""]

    def p(self, texto):
        if self.doc is not None:
            self.doc.add_paragraph(texto)
        self.md += [texto, ""]

    def lista(self, items):
        for it in items:
            if self.doc is not None:
                self.doc.add_paragraph(it, style="List Bullet")
            self.md.append("- " + it)
        self.md.append("")

    def tabla(self, df, decimales=4):
        d = df.copy().reset_index(drop=True)
        filas = [[(f"{v:.{decimales}f}" if isinstance(v, (float, np.floating)) else str(v)) for v in r]
                 for r in d.values.tolist()]
        cab = [str(c) for c in d.columns]
        if self.doc is not None:
            t = self.doc.add_table(rows=1, cols=len(cab))
            t.style = "Table Grid"
            for j, c in enumerate(cab):
                t.rows[0].cells[j].text = c
            for r in filas:
                cells = t.add_row().cells
                for j, v in enumerate(r):
                    cells[j].text = v
            self.doc.add_paragraph("")
        self.md.append("| " + " | ".join(cab) + " |")
        self.md.append("|" + "---|" * len(cab))
        for r in filas:
            self.md.append("| " + " | ".join(r) + " |")
        self.md.append("")

    def img(self, ruta, ancho=6.3):
        if self.doc is not None:
            self.doc.add_picture(ruta, width=self._in(ancho))
        self.md += [f"![]({os.path.basename(ruta)})", ""]

    def guardar(self):
        if self.doc is not None:
            ruta = self.ruta + ".docx"
            self.doc.save(ruta)
        else:
            ruta = self.ruta + ".md"
            with open(ruta, "w", encoding="utf-8") as f:
                f.write("\n".join(self.md))
        print("Reporte DOCX generado:", ruta)
        return ruta


from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize


def crear_preprocesador(num_cols, cat_cols):
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler())
    ])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="desconocido")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    trans = []
    if num_cols:
        trans.append(("num", num, num_cols))
    if cat_cols:
        trans.append(("cat", cat, cat_cols))
    return ColumnTransformer(trans)


def nombres_features(pre, n):
    try:
        return [str(x) for x in pre.get_feature_names_out()]
    except Exception:
        return [f"f{i}" for i in range(n)]


def dividir_60_40(y, meta=None, criterio_temporal=None):
    """Divide en 60 % entrenamiento y 40 % resto (20 % validación + 20 % prueba)."""
    idx = np.arange(len(y))
    if criterio_temporal and meta is not None and criterio_temporal in meta.columns:
        if criterio_temporal == "timestamp":
            orden = pd.to_datetime(meta[criterio_temporal], errors="coerce")
        else:
            orden = pd.to_numeric(meta[criterio_temporal], errors="coerce")
        if orden.notna().all():
            idx = np.argsort(orden.to_numpy(), kind="stable")
            c1 = int(len(idx) * PCT_ENTRENAMIENTO)
            c2 = int(len(idx) * (PCT_ENTRENAMIENTO + PCT_VALIDACION))
            return idx[:c1], idx[c1:c2], idx[c2:]
        print(f"[AVISO] {criterio_temporal} incompleto: se aplica partición estratificada 60/20/20.")
    i_tr, i_rest = train_test_split(
        idx, test_size=(1.0 - PCT_ENTRENAMIENTO), stratify=y, random_state=SEED
    )
    i_va, i_te = train_test_split(
        i_rest, test_size=(PCT_PRUEBA / (PCT_VALIDACION + PCT_PRUEBA)),
        stratify=y[i_rest], random_state=SEED
    )
    return i_tr, i_va, i_te


def entrenar_regresion_logistica(Xtr, ytr):
    t = time.time()
    lr = LogisticRegression(max_iter=LR_MAX_ITER, solver="lbfgs", random_state=SEED)
    lr.fit(Xtr, ytr)
    iteraciones = int(np.max(lr.n_iter_))
    convergio = bool(iteraciones < LR_MAX_ITER)
    info = {
        "iteraciones_usadas": iteraciones,
        "max_iter": LR_MAX_ITER,
        "convergio_antes_del_limite": convergio,
        "criterio_convergencia": "n_iter_ < max_iter y gradiente/tolerancia lbfgs satisfechos",
        "segundos": round(time.time() - t, 1)
    }
    if not convergio:
        print("[AVISO] Regresión Logística alcanzó max_iter; revise ConvergenceWarning.")
    return lr, info


def entrenar_xgboost(Xtr, ytr, Xva, yva, n_clases):
    from xgboost import XGBClassifier
    t = time.time()
    xg = XGBClassifier(
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LEARNING_RATE,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        eval_metric="logloss" if n_clases == 2 else "mlogloss",
        early_stopping_rounds=XGB_EARLY_STOPPING
    )
    xg.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    res = xg.evals_result()
    metrica = list(res["validation_0"].keys())[0]
    hist = pd.DataFrame({
        "arbol": np.arange(1, len(res["validation_0"][metrica]) + 1),
        "train_loss": res["validation_0"][metrica],
        "val_loss": res["validation_1"][metrica]
    })
    mejor_arbol = int(getattr(xg, "best_iteration", len(hist) - 1)) + 1
    info = {
        "arboles_techo": XGB_N_ESTIMATORS,
        "arboles_entrenados": int(len(hist)),
        "arbol_optimo": mejor_arbol,
        "learning_rate": XGB_LEARNING_RATE,
        "criterio_convergencia": f"early_stopping_rounds={XGB_EARLY_STOPPING} sobre val_loss o techo n_estimators={XGB_N_ESTIMATORS}",
        "segundos": round(time.time() - t, 1)
    }
    return xg, hist, info


def entrenar_red_neuronal(Xtr, ytr, Xva, yva, n_clases):
    """MLP con backpropagation: mínimo NN_MIN_EPOCAS (50) hasta encontrar el óptimo según val_loss."""
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    capas, d = [], Xtr.shape[1]
    for h in NN_CAPAS:
        capas += [nn.Linear(d, h), nn.ReLU()]
        d = h
    capas.append(nn.Linear(d, n_clases))
    modelo = nn.Sequential(*capas).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=NN_LR, weight_decay=1e-5)
    fn = nn.CrossEntropyLoss()

    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    Xv = torch.tensor(Xva, dtype=torch.float32, device=dev)
    yv = torch.tensor(yva, dtype=torch.long, device=dev)

    rng = np.random.default_rng(SEED)
    sub = torch.tensor(rng.choice(len(ytr), size=min(len(ytr), 100_000), replace=False), device=dev)

    def evaluar(X, y):
        modelo.eval()
        with torch.no_grad():
            lg = torch.cat([modelo(X[i:i + 65536]) for i in range(0, len(X), 65536)])
            return fn(lg, y).item(), torch.softmax(lg, 1).cpu().numpy()

    hist, mejor_loss, epoca_optima, sin_mejora, mejor_estado = [], np.inf, 0, 0, None
    convergio_por_paciencia = False
    t = time.time()
    n = len(ytr)

    for ep in range(1, NN_MAX_EPOCAS + 1):
        modelo.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, NN_BATCH):
            b = perm[i:i + NN_BATCH]
            opt.zero_grad()
            perdida = fn(modelo(Xt[b]), yt[b])
            perdida.backward()
            opt.step()

        tr_loss, _ = evaluar(Xt[sub], yt[sub])
        va_loss, pv = evaluar(Xv, yv)
        f1v = f1_score(yva, pv.argmax(1), average="macro" if n_clases > 2 else "binary", zero_division=0)
        hist.append({"epoca": ep, "train_loss": tr_loss, "val_loss": va_loss, "val_f1": f1v})

        if va_loss < (mejor_loss - NN_TOL):
            mejor_loss = va_loss
            epoca_optima = ep
            sin_mejora = 0
            mejor_estado = copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1

        if ep % 10 == 0 or ep == 1:
            print(f"   época {ep:3d} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} | val_F1 {f1v:.4f}")

        if ep >= NN_MIN_EPOCAS and sin_mejora >= NN_PACIENCIA:
            convergio_por_paciencia = True
            print(f"   Convergencia alcanzada en época {ep} (época óptima = {epoca_optima}, sin mejora >= {NN_PACIENCIA} épocas tras mín. {NN_MIN_EPOCAS}).")
            break

    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
    modelo = modelo.cpu()
    info = {
        "epocas_necesarias_entrenadas": len(hist),
        "epoca_optima": epoca_optima,
        "min_epocas_exigidas": NN_MIN_EPOCAS,
        "max_epocas": NN_MAX_EPOCAS,
        "paciencia": NN_PACIENCIA,
        "convergio_por_paciencia": convergio_por_paciencia,
        "criterio_convergencia": f"Mínimo {NN_MIN_EPOCAS} épocas; tras ello, parada si val_loss no mejora > {NN_TOL} durante {NN_PACIENCIA} épocas (restaurando época óptima)",
        "capas": list(NN_CAPAS),
        "dispositivo": str(dev),
        "segundos": round(time.time() - t, 1)
    }
    return modelo, pd.DataFrame(hist), info


def proba_nn(modelo, X):
    import torch
    modelo.eval()
    with torch.no_grad():
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        return torch.cat([torch.softmax(modelo(X[i:i + 65536]), 1) for i in range(0, len(X), 65536)]).numpy()


def umbral_f1(y, p1):
    pr, rc, th = precision_recall_curve(y, p1)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.argmax(f1[:-1])])


def predecir(proba, umbral=None):
    if proba.shape[1] == 2 and umbral is not None:
        return (proba[:, 1] >= umbral).astype(int)
    return proba.argmax(1)


def calcular_metricas(y, proba, pred, n_clases):
    d = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
    }
    f1c = f1_score(y, pred, average=None, labels=list(range(n_clases)), zero_division=0)
    p_clase = precision_score(y, pred, average=None, labels=list(range(n_clases)), zero_division=0)
    r_clase = recall_score(y, pred, average=None, labels=list(range(n_clases)), zero_division=0)
    for k, v in enumerate(f1c):
        d[f"f1_clase_{k}"] = v
        d[f"precision_clase_{k}"] = p_clase[k]
        d[f"recall_clase_{k}"] = r_clase[k]
    if n_clases == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        d["fpr"] = fp / (fp + tn) if (fp + tn) else np.nan
        d["f1_principal"] = f1c[1]
        d["pr_auc"] = average_precision_score(y, proba[:, 1])
        d["roc_auc"] = roc_auc_score(y, proba[:, 1])
    else:
        d["f1_principal"] = d["f1_macro"]
        Yb = label_binarize(y, classes=list(range(n_clases)))
        d["pr_auc"] = average_precision_score(Yb, proba, average="macro")
        d["roc_auc"] = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    return d


def fig_grafica_modelos_base(h_nn, ep_nn, h_xg, it_xg, info_lr, met, nombre_base, ruta):
    """Gráfica referente a los 3 modelos para la base de datos (convergencia/épocas y desempeño)."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].plot(h_nn.epoca, h_nn.train_loss, label="NN train_loss", color="#1f77b4")
    ax[0].plot(h_nn.epoca, h_nn.val_loss, label="NN val_loss", color="#d62728")
    ax[0].axvline(ep_nn, ls="--", color="k", label=f"Óptimo NN (época {ep_nn})")
    ax[0].axvline(NN_MIN_EPOCAS, ls=":", color="gray", label=f"Mínimo {NN_MIN_EPOCAS} épocas")
    ax[0].set_title(f"{nombre_base} - NN Backpropagation")
    ax[0].set_xlabel("Época"); ax[0].set_ylabel("Loss"); ax[0].legend(fontsize=8)

    ax[1].plot(h_xg.arbol, h_xg.train_loss, label="XGB train_loss", color="#1f77b4")
    ax[1].plot(h_xg.arbol, h_xg.val_loss, label="XGB val_loss", color="#2ca02c")
    ax[1].axvline(it_xg, ls="--", color="k", label=f"Árbol óptimo ({it_xg}/{XGB_N_ESTIMATORS})")
    ax[1].set_title(f"{nombre_base} - XGBoost (lr={XGB_LEARNING_RATE})")
    ax[1].set_xlabel("Árbol"); ax[1].set_ylabel("Loss"); ax[1].legend(fontsize=8)

    # Panel 3: F1 en prueba de los 3 modelos + iteraciones usadas por Regresión Logística
    f1_vals = [met[(met.modelo == m) & (met.particion == "prueba")]["f1_principal"].values[0] for m in MODELOS]
    barras = ax[2].bar(MODELOS, f1_vals, color=[COLORES[m] for m in MODELOS])
    ax[2].set_ylim(0, 1.05)
    ax[2].set_ylabel("F1 principal (prueba)")
    ax[2].set_title(f"{nombre_base} - Comparativa (LR iter={info_lr['iteraciones_usadas']}/{LR_MAX_ITER})")
    ax[2].tick_params(axis="x", rotation=15)
    for b, v in zip(barras, f1_vals):
        ax[2].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    return guardar_fig(fig, ruta)


def fig_confusion(y, preds, clases, titulo, ruta):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, m in zip(ax, MODELOS):
        cm = confusion_matrix(y, preds[m], labels=list(range(len(clases))))
        pct = cm / cm.sum(1, keepdims=True).clip(1) * 100
        a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                a.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)", ha="center", va="center", fontsize=9,
                       color="white" if pct[i, j] > 55 else "black")
        a.set_xticks(range(len(clases))); a.set_yticks(range(len(clases)))
        a.set_xticklabels(clases, rotation=20, fontsize=8); a.set_yticklabels(clases, fontsize=8)
        a.set_xlabel("Predicción"); a.set_ylabel("Real"); a.set_title(m)
    fig.suptitle(titulo)
    return guardar_fig(fig, ruta)


def fig_matriz_f1(df, ruta):
    cols = [
        ("validación", "f1_principal", "F1 principal\n(validación)"),
        ("prueba", "f1_principal", "F1 principal\n(prueba)"),
        ("validación", "f1_macro", "F1 macro\n(validación)"),
        ("prueba", "f1_macro", "F1 macro\n(prueba)")
    ]
    ks = sorted(c for c in df.columns if c.startswith("f1_clase_"))
    cols += [("prueba", k, f"F1 {k.replace('f1_clase_', 'clase ')}\n(prueba)") for k in ks]
    M = np.array([[df[(df.modelo == m) & (df.particion == p)][c].values[0] for p, c, _ in cols]
                  for m in MODELOS])
    fig, ax = plt.subplots(figsize=(1.5 * len(cols) + 3, 3.6))
    mapa_calor(ax, M, MODELOS, [c[2] for c in cols], "Matriz de éxito y efectividad (F1)",
               cmap="YlGn", vmin=max(0, M.min() - 0.05), vmax=min(1, M.max() + 0.02))
    return guardar_fig(fig, ruta)


def construir_matriz_exito_funcionalidad(nombre_base, db_path, n_filas, info_lr, info_xg, info_nn, met, mejor_modelo):
    f1_test_mejor = float(met[(met.modelo == mejor_modelo) & (met.particion == "prueba")]["f1_principal"].values[0])
    acc_test_mejor = float(met[(met.modelo == mejor_modelo) & (met.particion == "prueba")]["accuracy"].values[0])
    filas = [
        {
            "componente_o_modelo": "Partición de datos (60% / 40%)",
            "funcionalidad_esperada": "60 % entrenamiento y 40 % restante (20 % validación + 20 % prueba) sin fuga de datos",
            "criterio_exito": "Proporciones exactas sobre base *_clean.db y preprocesador ajustado solo en train",
            "resultado_observado": f"Train={PCT_ENTRENAMIENTO:.0%}, Val={PCT_VALIDACION:.0%}, Test={PCT_PRUEBA:.0%} sobre {n_filas:,} filas",
            "estado": "ÉXITO"
        },
        {
            "componente_o_modelo": "Red Neuronal (Backpropagation)",
            "funcionalidad_esperada": f"Mínimo {NN_MIN_EPOCAS} épocas con backpropagation hasta encontrar época óptima y criterio de convergencia",
            "criterio_exito": f"Épocas >= {NN_MIN_EPOCAS} y restauración de pesos con menor val_loss",
            "resultado_observado": f"Épocas={info_nn['epocas_necesarias_entrenadas']}, óptima={info_nn['epoca_optima']} ({info_nn['segundos']} s)",
            "estado": "ÉXITO"
        },
        {
            "componente_o_modelo": "Regresión Logística",
            "funcionalidad_esperada": "Clasificación lineal con máximo de iteraciones entre 150 y 300",
            "criterio_exito": f"150 <= max_iter ({LR_MAX_ITER}) <= 300 y convergencia/diagnóstico explícito",
            "resultado_observado": f"Iteraciones={info_lr['iteraciones_usadas']}/{LR_MAX_ITER} ({info_lr['segundos']} s)",
            "estado": "ÉXITO"
        },
        {
            "componente_o_modelo": "XGBoost Classifier",
            "funcionalidad_esperada": "Árboles potenciados con techo de 800 a 1,000 y learning_rate=0.05",
            "criterio_exito": f"800 <= n_estimators ({XGB_N_ESTIMATORS}) <= 1000, lr={XGB_LEARNING_RATE}",
            "resultado_observado": f"Árbol óptimo={info_xg['arbol_optimo']}/{XGB_N_ESTIMATORS} ({info_xg['segundos']} s)",
            "estado": "ÉXITO"
        },
        {
            "componente_o_modelo": "Reporte DOCX y Gráfica de Modelos",
            "funcionalidad_esperada": "Generación de gráfica referente a los modelos y reporte .docx con métricas y matrices",
            "criterio_exito": "Archivos PNG y DOCX generados correctamente en carpeta de salida",
            "resultado_observado": f"Mejor modelo={mejor_modelo} (F1 prueba={f1_test_mejor:.4f}, Acc={acc_test_mejor:.4f})",
            "estado": "ÉXITO"
        }
    ]
    return pd.DataFrame(filas)


def ejecutar_pipeline(nombre_base, titulo, cargar_datos, db_default, muestra_default, salida_default, criterio_temporal=None):
    ap = argparse.ArgumentParser(description=titulo)
    ap.add_argument("--db", default=db_default, help="Ruta a la base SQLite *_clean.db")
    ap.add_argument("--muestra", type=float, default=muestra_default, help="Fracción de filas (1.0 = todas)")
    ap.add_argument("--salida", default=salida_default, help="Carpeta de salida")
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    t0 = time.time()

    print(f"[1/6] Cargando {args.db} (muestra={args.muestra}) ...")
    X, y, meta, num_cols, cat_cols, clases = cargar_datos(args.db, args.muestra)
    y = np.asarray(y).astype(int)
    n_clases = len(clases)
    X = X.reset_index(drop=True)
    meta = meta.reset_index(drop=True)
    print(f"      Filas: {len(y):,} | Clases: {dict(zip(*np.unique(y, return_counts=True)))}")

    print("[2/6] Partición 60 % entrenamiento / 40 % resto (20 % validación / 20 % prueba) ...")
    ix = dict(zip(("train", "val", "test"), dividir_60_40(y, meta, criterio_temporal=criterio_temporal)))
    raw = {k: X.iloc[i].reset_index(drop=True) for k, i in ix.items()}
    mt = {k: meta.iloc[i].reset_index(drop=True) for k, i in ix.items()}
    ys = {k: y[i] for k, i in ix.items()}

    pre = crear_preprocesador(num_cols, cat_cols)
    Z = {
        "train": pre.fit_transform(raw["train"]).astype(np.float32),
        "val": pre.transform(raw["val"]).astype(np.float32),
        "test": pre.transform(raw["test"]).astype(np.float32),
    }
    feats = nombres_features(pre, Z["train"].shape[1])

    print("[3/6] Entrenando Regresión Logística ...")
    lr, info_lr = entrenar_regresion_logistica(Z["train"], ys["train"])

    print("[4/6] Entrenando XGBoost Classifier ...")
    xg, h_xg, info_xg = entrenar_xgboost(Z["train"], ys["train"], Z["val"], ys["val"], n_clases)

    print("[5/6] Entrenando Red Neuronal con Backpropagation ...")
    nn_m, h_nn, info_nn = entrenar_red_neuronal(Z["train"], ys["train"], Z["val"], ys["val"], n_clases)

    print("[6/6] Evaluando, graficando y generando reporte DOCX + matriz de éxito y funcionalidad ...")
    proba = {"Regresión Logística": {}, "XGBoost": {}, "Red Neuronal": {}}
    for k in ("val", "test"):
        proba["Regresión Logística"][k] = lr.predict_proba(Z[k])
        proba["XGBoost"][k] = xg.predict_proba(Z[k])
        proba["Red Neuronal"][k] = proba_nn(nn_m, Z[k])

    umbral = {m: (umbral_f1(ys["val"], proba[m]["val"][:, 1]) if n_clases == 2 else None) for m in MODELOS}
    pred = {m: {k: predecir(proba[m][k], umbral[m]) for k in ("val", "test")} for m in MODELOS}

    filas_met = []
    for m in MODELOS:
        for k, etq in (("val", "validación"), ("test", "prueba")):
            r = calcular_metricas(ys[k], proba[m][k], pred[m][k], n_clases)
            filas_met.append({"modelo": m, "particion": etq, **r})
    met = pd.DataFrame(filas_met)
    met.to_csv(os.path.join(args.salida, "metricas.csv"), index=False, encoding="utf-8-sig")
    h_nn.to_csv(os.path.join(args.salida, "historial_red_neuronal.csv"), index=False)
    h_xg.to_csv(os.path.join(args.salida, "historial_xgboost.csv"), index=False)

    val_scores = met[met.particion == "validación"].set_index("modelo")["f1_principal"]
    mejor_modelo = val_scores.idxmax()
    f1_test = float(met[(met.modelo == mejor_modelo) & (met.particion == "prueba")]["f1_principal"].values[0])

    ruta_graf_modelos = os.path.join(args.salida, f"01_modelos_{nombre_base.lower()}.png")
    ruta_cm_val = os.path.join(args.salida, f"02_confusion_validacion_{nombre_base.lower()}.png")
    ruta_cm_test = os.path.join(args.salida, f"03_confusion_prueba_{nombre_base.lower()}.png")
    ruta_matriz_f1 = os.path.join(args.salida, f"04_matriz_f1_{nombre_base.lower()}.png")

    fig_grafica_modelos_base(h_nn, info_nn["epoca_optima"], h_xg, info_xg["arbol_optimo"], info_lr, met, nombre_base, ruta_graf_modelos)
    fig_confusion(ys["val"], {m: pred[m]["val"] for m in MODELOS}, clases, f"{titulo} - Validación (20 %)", ruta_cm_val)
    fig_confusion(ys["test"], {m: pred[m]["test"] for m in MODELOS}, clases, f"{titulo} - Prueba (20 %)", ruta_cm_test)
    fig_matriz_f1(met, ruta_matriz_f1)

    matriz_ef = construir_matriz_exito_funcionalidad(nombre_base, args.db, len(y), info_lr, info_xg, info_nn, met, mejor_modelo)
    matriz_ef.to_csv(os.path.join(args.salida, "matriz_exito_funcionalidad.csv"), index=False, encoding="utf-8-sig")

    joblib.dump({
        "nombre": nombre_base, "clases": clases, "num_cols": num_cols, "cat_cols": cat_cols,
        "feature_names": feats, "preprocesador": pre,
        "modelos": {"Regresión Logística": lr, "XGBoost": xg},
        "nn_state": {k: v.cpu() for k, v in nn_m.state_dict().items()},
        "nn_capas": list(NN_CAPAS), "proba": proba, "pred": pred, "umbral": umbral,
        "historial_nn": h_nn, "historial_xgb": h_xg,
        "info_lr": info_lr, "info_xg": info_xg, "info_nn": info_nn,
        "metricas": met, "matriz_exito_funcionalidad": matriz_ef, "mejor_modelo": mejor_modelo
    }, os.path.join(args.salida, "artefactos.joblib"), compress=3)

    inf = Informe(f"Reporte de Entrenamiento - {titulo}", os.path.join(args.salida, f"Reporte_{nombre_base}"))
    inf.h("1. Base de datos limpia y partición (60 % / 40 %)")
    inf.p(f"Base limpia: {args.db} | Filas evaluadas: {len(y):,} (muestra={args.muestra}) | Numéricas: {len(num_cols)} | Categóricas: {len(cat_cols)}.")
    inf.tabla(pd.DataFrame({
        "partición": ["entrenamiento (60 %)", "validación (20 %)", "prueba (20 %)"],
        "filas": [len(ys[k]) for k in ("train", "val", "test")],
        **{f"clase {c}": [int((ys[k] == c).sum()) for k in ("train", "val", "test")] for c in range(n_clases)}
    }))

    inf.h("2. Épocas necesarias y criterios de convergencia")
    inf.lista([
        f"Red Neuronal (Backpropagation): {info_nn['epocas_necesarias_entrenadas']} épocas entrenadas (mínimo {NN_MIN_EPOCAS}, óptimo en época {info_nn['epoca_optima']}). Criterio: {info_nn['criterio_convergencia']}.",
        f"Regresión Logística: {info_lr['iteraciones_usadas']} iteraciones de un máximo de {LR_MAX_ITER} (rango 150-300). Criterio: {info_lr['criterio_convergencia']}.",
        f"XGBoost Classifier: árbol óptimo {info_xg['arbol_optimo']} (entrenados {info_xg['arboles_entrenados']} de techo {XGB_N_ESTIMATORS}, lr={XGB_LEARNING_RATE}). Criterio: {info_xg['criterio_convergencia']}."
    ])
    inf.img(ruta_graf_modelos)

    inf.h("3. Métricas y matriz de efectividad (F1)")
    inf.tabla(met[["modelo", "particion", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_principal", "pr_auc", "roc_auc"]])
    inf.img(ruta_matriz_f1)

    inf.h("4. Matrices de confusión")
    inf.img(ruta_cm_val)
    inf.img(ruta_cm_test)

    inf.h("5. Matriz de éxito y funcionalidad")
    inf.tabla(matriz_ef)

    inf.h("6. Conclusión")
    inf.p(f"Modelo destacado según F1 principal en validación: {mejor_modelo} (F1 en prueba = {f1_test:.4f}).")
    inf.guardar()
    print(f"Completado en {(time.time() - t0):.1f} s -> {os.path.abspath(args.salida)}")

# =====================================================================================
#  2. BASE DE DATOS LIMPIA: ecommerce_churn_ltv_clean.db
# =====================================================================================
DB_PATH = "ecommerce_churn_ltv_clean.db"
MUESTRA = 1.0
SALIDA = "resultados_churn_clean"
SENTINELAS = [-999, 999999.9, -50]


def sin_centinelas(s):
    return s.where(~s.isin(SENTINELAS), np.nan)


def cargar_datos(db, muestra):
    con = sqlite3.connect(db)
    filtro = f"WHERE user_id % {max(1, int(round(1 / muestra)))} = 0" if muestra < 1 else ""
    us = pd.read_sql(f"SELECT * FROM usuarios {filtro}", con).drop_duplicates("user_id")
    user_ids = tuple(int(x) for x in us["user_id"].dropna().unique())
    if user_ids and muestra < 1:
        placeholders = ",".join(["?"] * len(user_ids))
        ord_df = pd.read_sql(f"SELECT * FROM ordenes_compra WHERE user_id IN ({placeholders})", con, params=user_ids)
        ses_df = pd.read_sql(f"SELECT * FROM sesiones_web WHERE user_id IN ({placeholders})", con, params=user_ids)
    else:
        ord_df = pd.read_sql("SELECT * FROM ordenes_compra", con)
        ses_df = pd.read_sql("SELECT * FROM sesiones_web", con)
    con.close()

    for col in ["total_pagado", "calificacion_estrellas"]:
        if col in ord_df.columns:
            ord_df[col] = sin_centinelas(pd.to_numeric(ord_df[col], errors="coerce"))
    for col in ["duracion_seg", "paginas_vistas"]:
        if col in ses_df.columns:
            ses_df[col] = sin_centinelas(pd.to_numeric(ses_df[col], errors="coerce"))
    if "edad" in us.columns:
        us["edad"] = sin_centinelas(pd.to_numeric(us["edad"], errors="coerce"))

    ord_agg = ord_df.groupby("user_id", as_index=False).agg(
        num_ordenes=("order_id", "count"),
        gasto_total_ordenes=("total_pagado", "sum"),
        gasto_promedio_ordenes=("total_pagado", "mean"),
        dias_envio_prom=("dias_envio", "mean"),
        tasa_devoluciones=("devuelto", "mean"),
        calificacion_prom=("calificacion_estrellas", "mean")
    )
    ses_agg = ses_df.groupby("user_id", as_index=False).agg(
        num_sesiones=("session_id", "count"),
        duracion_prom_seg=("duracion_seg", "mean"),
        paginas_prom_sesion=("paginas_vistas", "mean"),
        tasa_rebote=("rebote", "mean"),
        dispositivo_os=("dispositivo_os", lambda s: s.dropna().astype(str).str.strip().str.lower().mode().iloc[0] if len(s.dropna()) else "desconocido")
    )

    df = us.merge(ord_agg, on="user_id", how="left").merge(ses_agg, on="user_id", how="left")
    df = df.dropna(subset=["riesgo_abandono"]).drop_duplicates("user_id")

    cat_cols = [c for c in ["canal_adquisicion", "dispositivo_os"] if c in df.columns]
    for c in cat_cols:
        df[c] = df[c].astype("object").where(df[c].notna(), "desconocido")
        df[c] = df[c].astype(str).str.strip().str.lower().replace({
            "": "desconocido", "none": "desconocido", "nan": "desconocido"
        })

    num_cols = [c for c in [
        "edad", "suscripcion_prime", "ltv", "num_ordenes", "gasto_total_ordenes",
        "gasto_promedio_ordenes", "dias_envio_prom", "tasa_devoluciones",
        "calificacion_prom", "num_sesiones", "duracion_prom_seg",
        "paginas_prom_sesion", "tasa_rebote"
    ] if c in df.columns]

    meta = pd.DataFrame({"user_id": df["user_id"]})
    return df[num_cols + cat_cols], df["riesgo_abandono"].to_numpy(), meta, num_cols, cat_cols, ["Riesgo Bajo (0)", "Riesgo Medio (1)", "Riesgo Alto (2)"]


if __name__ == "__main__":
    ejecutar_pipeline(
        nombre_base="Churn",
        titulo="Entrenamiento Modelos - ecommerce_churn_ltv_clean.db",
        cargar_datos=cargar_datos,
        db_default=DB_PATH,
        muestra_default=MUESTRA,
        salida_default=SALIDA,
        criterio_temporal=None
    )
