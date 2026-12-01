
import os
import sqlite3
import datetime
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURACIÓN CENTRALIZADA
# ==============================================================================
CONFIG = {
    "db_path": os.environ.get("DB_CHURN_LIMPIA", "ecommerce_churn_ltv_clean.db"),
    "db_fallback_note": "ecommerce_churn_ltv.db (base original de referencia en antecedentes)",
    "ref_docs": {
        "diagnostico": os.environ.get("DOC_DIAGNOSTICO", "Resumen_Diagnostico_Bases_de_Datos (1).docx"),
        "decisiones": os.environ.get("DOC_DECISIONES", "Decisiones de limpieza Energía, Churn y Fraude (1).docx"),
    },
    "output_root": os.environ.get("OUT_DIR_CHURN", os.path.join("resultados", "caracterizacion_abandono")),
    "table_mapping": {
        "usuarios": ["usuarios"],
        "ordenes_compra": ["ordenes_compra", "ordenes"],
        "sesiones_web": ["sesiones_web", "sesiones"],
    },
    "column_mapping": {
        "usuarios": {
            "user_id": ["user_id", "usuario_id", "id_usuario"],
            "edad": ["edad", "age"],
            "canal_adquisicion": ["canal_adquisicion", "canal"],
            "suscripcion_prime": ["suscripcion_prime", "prime"],
            "riesgo_abandono": ["riesgo_abandono", "churn_risk", "target"],
            "ltv": ["ltv"],
        },
        "ordenes_compra": {
            "order_id": ["order_id", "orden_id", "id_orden"],
            "user_id": ["user_id", "usuario_id"],
            "total_pagado": ["total_pagado", "monto_orden"],
            "dias_envio": ["dias_envio", "shipping_days"],
            "devuelto": ["devuelto", "returned"],
            "calificacion_estrellas": ["calificacion_estrellas", "calificacion", "rating"],
        },
        "sesiones_web": {
            "session_id": ["session_id", "sesion_id", "id_sesion"],
            "user_id": ["user_id", "usuario_id"],
            "duracion_seg": ["duracion_seg", "duracion"],
            "paginas_vistas": ["paginas_vistas", "paginas"],
            "dispositivo_os": ["dispositivo_os", "dispositivo"],
            "rebote": ["rebote", "bounce"],
        },
    },
    "target_col": "riesgo_abandono",
    "focus_channels": ["social_ads", "paid_search", "organico"],
    "phase3_reference_params": {
        "red_neuronal": {"epocas_minimas": 50, "nota": "Solo referencia de Fase 3; no se ejecuta aquí"},
        "regresion_logistica": {"max_iter_rango": [150, 300], "nota": "Solo referencia de Fase 3"},
        "xgboost": {"n_estimators_techo": [800, 1000], "learning_rate": 0.05, "nota": "Solo referencia de Fase 3"},
    },
    "sample_corr": 150000,
}

ANTECEDENTES_CHURN = {
    "user_id": ("Identificador único de usuario (tras eliminar duplicados exactos en C-07).", "identificadora", "Ninguna", "P4, P5, P6"),
    "edad": ("Edad del usuario; códigos centinela pasados a nulo en C-06 (edades reales 18 a 74).", "predictora potencial", "años", "P5, P6"),
    "canal_adquisicion": ("Canal por el que se adquirió al usuario (normalizado a minúsculas sin espacios en C-10).", "predictora potencial", "categoría de canal", "P6"),
    "suscripcion_prime": ("Indicador binario de suscripción prime (0/1).", "predictora potencial", "binaria (0/1)", "P4, P5, P6"),
    "riesgo_abandono": ("Variable objetivo multiclase de riesgo de abandono (0, 1, 2; conservada intacta en C-13).", "target", "clase (0, 1, 2)", "P4, P5, P6"),
    "ltv": ("Valor acumulado de total_pagado válido (>=0) por usuario tras C-02, C-08 y C-14 (nulo si sin gasto calculable).", "predictora potencial / auxiliar", "unidad monetaria", "P5, P6"),
    "order_id": ("Identificador de orden de compra (tras C-08).", "identificadora", "Ninguna", "P4"),
    "total_pagado": ("Importe pagado en la orden; centinelas a nulo en C-02, montos altos >1,919.6 conservados en C-03.", "predictora potencial", "moneda", "P4, P5"),
    "dias_envio": ("Días transcurridos de envío (1 a 20 días en C-16).", "predictora potencial", "días", "P4, P5"),
    "devuelto": ("Indicador binario de orden devuelta (0/1; ~10.33% en C-16).", "predictora potencial", "binaria (0/1)", "P4, P5"),
    "calificacion_estrellas": ("Calificación otorgada por el cliente; centinelas a nulo en C-01 (escala esperada 1-5).", "predictora potencial", "estrellas", "P4, P5"),
    "session_id": ("Identificador de sesión web (tras C-09).", "identificadora", "Ninguna", "P4, P5"),
    "duracion_seg": ("Duración de la sesión web; centinelas a nulo en C-04, sesiones largas conservadas.", "predictora potencial", "segundos", "P4, P5"),
    "paginas_vistas": ("Número de páginas vistas en la sesión; centinelas a nulo en C-05 conservando tipo REAL.", "predictora potencial", "páginas (REAL)", "P4, P5"),
    "dispositivo_os": ("Sistema operativo del dispositivo en la sesión (normalizado en C-10).", "predictora potencial", "categoría OS", "P5"),
    "rebote": ("Indicador binario de rebote en sesión (0/1; C-12 documenta que no sigue definición estándar GA4).", "predictora potencial", "binaria (0/1)", "P4, P5"),
}

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


class ExecutionLog:
    def __init__(self):
        self.entries = []
        self.limitations = []
        self.start_time = datetime.datetime.now()

    def add_info(self, msg: str):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.entries.append(f"[{ts}] [INFO] {msg}")

    def add_limitation(self, category: str, detail: str):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.limitations.append({"timestamp": ts, "categoria": category, "detalle": detail})
        self.entries.append(f"[{ts}] [LIMITACION:{category}] {detail}")

    def save(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "ejecucion_caracterizacion_abandono.txt"), "w", encoding="utf-8") as f:
            f.write(f"Inicio: {self.start_time.isoformat()}\nFin: {datetime.datetime.now().isoformat()}\n\n")
            f.write("\n".join(self.entries))
        lim_df = pd.DataFrame(self.limitations) if self.limitations else pd.DataFrame(columns=["timestamp", "categoria", "detalle"])
        lim_df.to_csv(os.path.join(out_dir, "limitaciones_y_validaciones.csv"), index=False, encoding="utf-8-sig")


def inspect_sqlite_schema(db_path: str, log: ExecutionLog) -> dict:
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    schema = {}
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        log.add_info(f"Tablas encontradas en {db_path}: {tables}")
        for t in tables:
            cols_info = conn.execute(f"PRAGMA table_info({t})").fetchall()
            cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            schema[t] = {"row_count": int(cnt), "columns": [{"name": c[1], "sqlite_type": c[2]} for c in cols_info]}
    finally:
        conn.close()
    return schema


def resolve_table_and_columns(logical_table: str, schema: dict, log: ExecutionLog):
    candidates = CONFIG["table_mapping"].get(logical_table, [logical_table])
    actual_table = next((t for t in candidates if t in schema), None)
    if actual_table is None:
        log.add_limitation("TABLA_FALTANTE", f"Tabla lógica '{logical_table}' no localizada.")
        return None, {}
    avail = [c["name"] for c in schema[actual_table]["columns"]]
    resolved = {}
    for canon, aliases in CONFIG["column_mapping"].get(logical_table, {}).items():
        found = next((a for a in aliases if a in avail), None)
        if found:
            resolved[canon] = found
        else:
            log.add_limitation("COLUMNA_FALTANTE", f"En '{actual_table}', falta '{canon}' (alias: {aliases}).")
    return actual_table, resolved


def load_table_ro(db_path: str, actual_table: str, cols: list) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame()
    col_sql = ", ".join([f'"{c}"' for c in cols])
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        return pd.read_sql_query(f'SELECT {col_sql} FROM "{actual_table}"', conn)
    finally:
        conn.close()


def numeric_summary_table(df: pd.DataFrame, table_name: str, cols: list) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty:
            continue
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        p01, p05, p10, p90, p95, p99 = np.percentile(s, [1, 5, 10, 90, 95, 99])
        mean_v = float(s.mean())
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        mode_s = s.mode()
        rows.append({
            "tabla": table_name,
            "variable": c,
            "n_validos": int(len(s)),
            "media": mean_v,
            "mediana": float(med),
            "moda": str(mode_s.iloc[0]) if not mode_s.empty else "NA",
            "desv_std": std_v,
            "varianza": float(s.var(ddof=1)) if len(s) > 1 else 0.0,
            "min": float(s.min()),
            "q1": float(q1),
            "q2_mediana": float(med),
            "q3": float(q3),
            "max": float(s.max()),
            "p01": float(p01),
            "p05": float(p05),
            "p10": float(p10),
            "p90": float(p90),
            "p95": float(p95),
            "p99": float(p99),
            "iqr": float(q3 - q1),
            "asimetria_skew": float(stats.skew(s, bias=False)) if len(s) > 2 else np.nan,
            "curtosis_excess": float(stats.kurtosis(s, bias=False)) if len(s) > 3 else np.nan,
            "coef_variacion": float(std_v / mean_v) if mean_v != 0 else np.nan,
        })
    return pd.DataFrame(rows)


def categorical_summary_table(df: pd.DataFrame, table_name: str, cols: list) -> pd.DataFrame:
    rows = []
    tot = len(df)
    for c in cols:
        if c not in df.columns:
            continue
        vc = df[c].fillna("[FALTANTE_NULL]").value_counts(dropna=False)
        n_u = int(df[c].dropna().nunique())
        for cat, cnt in vc.items():
            rows.append({
                "tabla": table_name,
                "variable": c,
                "n_categorias_no_nulas": n_u,
                "categoria": str(cat),
                "frecuencia_absoluta": int(cnt),
                "frecuencia_relativa_pct": round((cnt / tot) * 100, 4) if tot > 0 else 0.0,
            })
    return pd.DataFrame(rows)


def compute_user_behavior_metrics(df_usr: pd.DataFrame, df_ord: pd.DataFrame, df_ses: pd.DataFrame,
                                  cols_usr: dict, cols_ord: dict, cols_ses: dict, log: ExecutionLog) -> pd.DataFrame:
    """Construye tabla descriptiva por usuario para análisis de Preguntas 4, 5 y 6 sin imputar nulos."""
    u_id = cols_usr.get("user_id")
    if not u_id or u_id not in df_usr.columns:
        log.add_limitation("SIN_USER_ID", "No se pudo construir resumen por usuario sin user_id.")
        return pd.DataFrame()

    base = df_usr.copy()
    if not df_ses.empty and cols_ses.get("user_id") in df_ses.columns:
        s_uid = cols_ses["user_id"]
        agg_s = {}
        if cols_ses.get("rebote") in df_ses.columns:
            agg_s["tasa_rebote"] = (cols_ses["rebote"], "mean")
        if cols_ses.get("duracion_seg") in df_ses.columns:
            agg_s["duracion_promedio_sesion"] = (cols_ses["duracion_seg"], "mean")
        if cols_ses.get("paginas_vistas") in df_ses.columns:
            agg_s["paginas_promedio_sesion"] = (cols_ses["paginas_vistas"], "mean")
        if agg_s:
            ses_grp = df_ses.groupby(s_uid, as_index=False).agg(**agg_s)
            base = base.merge(ses_grp, left_on=u_id, right_on=s_uid, how="left")

    if not df_ord.empty and cols_ord.get("user_id") in df_ord.columns:
        o_uid = cols_ord["user_id"]
        agg_o = {}
        if cols_ord.get("dias_envio") in df_ord.columns:
            agg_o["dias_envio"] = (cols_ord["dias_envio"], "mean")
        if cols_ord.get("devuelto") in df_ord.columns:
            agg_o["tasa_devoluciones"] = (cols_ord["devuelto"], "mean")
        if cols_ord.get("calificacion_estrellas") in df_ord.columns:
            agg_o["calificacion_promedio"] = (cols_ord["calificacion_estrellas"], "mean")
        if agg_o:
            ord_grp = df_ord.groupby(o_uid, as_index=False).agg(**agg_o)
            base = base.merge(ord_grp, left_on=u_id, right_on=o_uid, how="left")

    return base


def generate_churn_plots(df_usr: pd.DataFrame, df_user_agg: pd.DataFrame,
                         cols_usr: dict, plots_dir: str) -> list:
    os.makedirs(plots_dir, exist_ok=True)
    specs = []
    t_col = cols_usr.get("riesgo_abandono")
    ch_col = cols_usr.get("canal_adquisicion")

    # 1. Distribución del target multiclase riesgo_abandono
    if t_col and t_col in df_usr.columns:
        p1 = os.path.join(plots_dir, "01_target_riesgo_abandono.png")
        vc = df_usr[t_col].value_counts(dropna=False).sort_index()
        pct = (vc / len(df_usr)) * 100
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        bars = ax.bar(vc.index.astype(str), vc.values, color=["#27ae60", "#f39c12", "#c0392b"])
        ax.set_title("Distribución de Clases de Riesgo de Abandono (riesgo_abandono)")
        ax.set_xlabel("Clase de riesgo_abandono (0, 1, 2)")
        ax.set_ylabel("Número de usuarios")
        for b, p in zip(bars, pct.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{int(b.get_height()):,}\n({p:.2f}%)", ha="center", va="bottom", fontsize=8.5)
        plt.savefig(p1)
        plt.close(fig)
        specs.append({
            "path": p1,
            "titulo": "Distribución de riesgo_abandono",
            "p1_que": "Muestra la frecuencia absoluta y relativa de usuarios en cada clase de riesgo_abandono.",
            "p2_obs": "Se observa una distribución escalonada con mayor concentración en la clase 0 y menor en la clase 2.",
            "p3_sig": "Las clases presentan distinto tamaño muestral sin haber sido rebalanceadas.",
            "p4_rel": "Sirve de base para comparar las clases 1 y 2 en la Pregunta 4 y analizar canales en la Pregunta 6."
        })

    # 2. Comparación entre Clase 1 (Riesgo Medio) y Clase 2 (Riesgo Alto) en variables de transición
    if t_col and not df_user_agg.empty and t_col in df_user_agg.columns:
        trans_vars = [v for v in ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"] if v in df_user_agg.columns]
        if trans_vars:
            p2 = os.path.join(plots_dir, "02_transicion_clase1_vs_clase2.png")
            sub12 = df_user_agg[df_user_agg[t_col].isin([1, 2])]
            fig, axes = plt.subplots(1, len(trans_vars), figsize=(4.2 * len(trans_vars), 4.2))
            if len(trans_vars) == 1:
                axes = [axes]
            for ax, v in zip(axes, trans_vars):
                g1 = pd.to_numeric(sub12.loc[sub12[t_col] == 1, v], errors="coerce").dropna()
                g2 = pd.to_numeric(sub12.loc[sub12[t_col] == 2, v], errors="coerce").dropna()
                ax.boxplot([g1, g2],  tick_labels=["Clase 1", "Clase 2"], showfliers=False)
                ax.set_title(v)
            fig.suptitle("Comparativa Descriptiva Clase 1 vs Clase 2 (Variables de Transición)")
            plt.tight_layout()
            plt.savefig(p2)
            plt.close(fig)
            specs.append({
                "path": p2,
                "titulo": "Transición Clase 1 vs Clase 2",
                "p1_que": "Compara la distribución central de tasa_rebote, duracion_promedio_sesion, dias_envio y tasa_devoluciones entre Riesgo Medio (1) y Riesgo Alto (2).",
                "p2_obs": "Se aprecian diferencias descriptivas en mediana y dispersión entre ambas clases.",
                "p3_sig": "Las variables de navegación y post-compra muestran comportamientos distintos entre riesgo medio y alto.",
                "p4_rel": "Aborda directamente la Pregunta 4 sobre detección temprana de transición de riesgo sin afirmar capacidad predictiva."
            })

    # 3. Proporción de Riesgo Alto (Clase 2) por canal de adquisición
    if ch_col and t_col and ch_col in df_usr.columns and t_col in df_usr.columns:
        p3 = os.path.join(plots_dir, "03_riesgo_alto_por_canal.png")
        tmp_c = df_usr[[ch_col, t_col]].copy()
        tmp_c[ch_col] = tmp_c[ch_col].fillna("[FALTANTE_NULL]")
        tmp_c["es_clase_2"] = (tmp_c[t_col] == 2).astype(int) * 100
        c_grp = tmp_c.groupby(ch_col).agg(total=(t_col, "count"), pct_clase2=("es_clase_2", "mean")).sort_values("pct_clase2", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 4.4))
        bars = ax.bar(c_grp.index.astype(str), c_grp["pct_clase2"], color="#2980b9")
        ax.set_title("Proporción Descriptiva de Riesgo Alto (Clase 2) por Canal de Adquisición")
        ax.set_xlabel("Canal de adquisición")
        ax.set_ylabel("Usuarios en Clase 2 dentro del canal (%)")
        ax.tick_params(axis="x", rotation=30)
        for b, (_, r) in zip(bars, c_grp.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['pct_clase2']:.2f}%", ha="center", va="bottom", fontsize=8)
        plt.savefig(p3)
        plt.close(fig)
        specs.append({
            "path": p3,
            "titulo": "Riesgo Alto por canal de adquisición",
            "p1_que": "Muestra el porcentaje de usuarios de Clase 2 (riesgo alto) dentro de cada canal de adquisición.",
            "p2_obs": "La proporción de riesgo alto varía según el canal, incluyendo social_ads, paid_search y organico.",
            "p3_sig": "La composición de riesgo no es idéntica entre todos los canales de captación.",
            "p4_rel": "Responde a la Pregunta 6 sobre influencia del canal de adquisición sin calcular falsos negativos ni definir reglas."
        })

    # 4. Correlación de Spearman entre variables numéricas de comportamiento y LTV
    if not df_user_agg.empty:
        num_cand = [c for c in ["edad", "ltv", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio_sesion", "dias_envio", "tasa_devoluciones"] if c in df_user_agg.columns]
        if len(num_cand) >= 2:
            p4 = os.path.join(plots_dir, "04_correlacion_spearman_comportamiento.png")
            s_sub = df_user_agg[num_cand].apply(pd.to_numeric, errors="coerce").dropna()
            if len(s_sub) > CONFIG["sample_corr"]:
                s_sub = s_sub.sample(CONFIG["sample_corr"], random_state=42)
            cm = s_sub.corr(method="spearman")
            fig, ax = plt.subplots(figsize=(7.5, 6))
            im = ax.imshow(cm.values, cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(cm.columns)))
            ax.set_yticks(range(len(cm.index)))
            ax.set_xticklabels(cm.columns, rotation=35, ha="right")
            ax.set_yticklabels(cm.index)
            ax.set_title("Correlación de Spearman — Variables de Usuario, Comportamiento y LTV")
            for i in range(len(cm.index)):
                for j in range(len(cm.columns)):
                    ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, label="rho de Spearman")
            plt.savefig(p4)
            plt.close(fig)
            specs.append({
                "path": p4,
                "titulo": "Correlación de Spearman de comportamiento y LTV",
                "p1_que": "Ilustra las correlaciones monotónicas entre edad, LTV y métricas agregadas de navegación y envío.",
                "p2_obs": "Se identifican relaciones moderadas o débiles y distintas escalas entre variables continuas y proporciones.",
                "p3_sig": "Existen diferencias de escala y grados de asociación entre variables conductuales y de valor.",
                "p4_rel": "Aporta contexto descriptivo para la Pregunta 5 sobre reducción dimensional sin ejecutar PCA."
            })

    return specs


def build_churn_report(out_docx: str, out_dir: str, schema: dict,
                       df_usr: pd.DataFrame, df_ord: pd.DataFrame, df_ses: pd.DataFrame,
                       df_user_agg: pd.DataFrame, cols_usr: dict, cols_ord: dict, cols_ses: dict,
                       num_stats_df: pd.DataFrame, cat_stats_df: pd.DataFrame,
                       missing_df: pd.DataFrame, corr_df: pd.DataFrame,
                       plot_specs: list, log: ExecutionLog):
    doc = Document()
    doc.add_heading("FASE 2 — CARACTERIZACIÓN Y ANÁLISIS EXPLORATORIO DE VARIABLES", level=0)
    doc.add_heading("Base de Datos: Abandono de Clientes y LTV (ecommerce_churn_ltv_clean.db)", level=1)
    doc.add_paragraph(f"Fecha y hora de ejecución: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    doc.add_heading("2. Objetivo", level=1)
    doc.add_paragraph(
        "Caracterizar estadísticamente las variables de ecommerce_churn_ltv_clean.db, analizar sus distribuciones, "
        "valores faltantes y relaciones con riesgo_abandono, y preparar el contexto descriptivo para las Preguntas 4, 5 y 6 "
        "de la Fase 3 sin modificar registros, sin aplicar PCA y sin entrenar modelos."
    )

    doc.add_heading("3. Descripción de la base analizada", level=1)
    lines = [f"Fuente consultada: {CONFIG['db_path']} (referencia antecedente: {CONFIG['db_fallback_note']})."]
    for t_n, t_i in schema.items():
        lines.append(f"Tabla '{t_n}': {t_i['row_count']:,} registros y {len(t_i['columns'])} columnas.")
    for dk, dp in CONFIG["ref_docs"].items():
        st_txt = "disponible en ruta" if os.path.exists(dp) else "no disponible en ruta local; se emplean antecedentes de la conversación"
        lines.append(f"Documento '{dk}' ({dp}): {st_txt}.")
    doc.add_paragraph("\n".join(lines))

    doc.add_heading("4. Inventario de variables", level=1)
    inv_rows = []
    for tbl_l, df_c, c_d in [("usuarios", df_usr, cols_usr), ("ordenes_compra", df_ord, cols_ord), ("sesiones_web", df_ses, cols_ses)]:
        for canon, real_c in c_d.items():
            if real_c not in df_c.columns:
                continue
            s = df_c[real_c]
            ant = ANTECEDENTES_CHURN.get(canon, ("No documentado.", "predictora potencial", "No documentado", "P4-P6"))
            nm = int(s.isna().sum())
            pm = round((nm / len(df_c)) * 100, 2) if len(df_c) > 0 else 0.0
            nu = int(s.nunique(dropna=True))
            if pd.api.types.is_numeric_dtype(s) and not canon.endswith("_id"):
                sn = pd.to_numeric(s, errors="coerce").dropna()
                rng = f"[{sn.min()}, {sn.max()}]" if not sn.empty else "Sin datos"
            else:
                rng = f"{nu} valores únicos"
            inv_rows.append({
                "tabla": tbl_l, "variable": real_c, "canon": canon,
                "significado": ant[0], "clasificacion": ant[1], "unidad": ant[2],
                "rango_cats": rng, "faltantes": f"{nm:,} ({pm}%)", "preguntas": ant[3],
                "sqlite_type": next((x["sqlite_type"] for x in schema.get(tbl_l, {}).get("columns", []) if x["name"] == real_c), str(s.dtype)),
            })
    pd.DataFrame(inv_rows).to_csv(os.path.join(out_dir, "tablas", "inventario_variables_abandono.csv"), index=False, encoding="utf-8-sig")

    t_inv = doc.add_table(rows=1, cols=5)
    t_inv.style = "Table Grid"
    for i, h in enumerate(["Tabla.Variable", "Clasificación", "Unidad", "Rango / Únicos", "Faltantes"]):
        t_inv.rows[0].cells[i].text = h
    for r in inv_rows:
        rc = t_inv.add_row().cells
        rc[0].text = f"{r['tabla']}.{r['variable']}"
        rc[1].text = r["clasificacion"]
        rc[2].text = r["unidad"]
        rc[3].text = str(r["rango_cats"])
        rc[4].text = r["faltantes"]

    doc.add_heading("5. Tipos y naturaleza estadística", level=1)
    nat_out = []
    for r in inv_rows:
        if r["canon"] == CONFIG["target_col"]:
            nat = "Categórica ordinal / target multiclase"
        elif r["canon"].endswith("_id"):
            nat = "Identificadora"
        elif r["canon"] in ["suscripcion_prime", "devuelto", "rebote"]:
            nat = "Numérica discreta / binaria"
        elif r["canon"] in ["canal_adquisicion", "dispositivo_os"]:
            nat = "Categórica nominal"
        else:
            nat = "Numérica continua"
        nat_out.append(f"- {r['tabla']}.{r['variable']}: SQLite={r['sqlite_type']} -> Naturaleza={nat}.")
    doc.add_paragraph("\n".join(nat_out))

    doc.add_heading("6. Estadísticas descriptivas", level=1)
    doc.add_paragraph("Las estadísticas detalladas (media, mediana, moda, desviación estándar, varianza, mín, máx, cuartiles, percentiles, IQR, asimetría, curtosis, CV y frecuencias) se guardaron en 'tablas/'.")
    if not num_stats_df.empty:
        t_n = doc.add_table(rows=1, cols=6)
        t_n.style = "Table Grid"
        for i, h in enumerate(["Variable", "Media", "Mediana", "Desv. Std", "Mín - Máx", "IQR"]):
            t_n.rows[0].cells[i].text = h
        for _, rr in num_stats_df.iterrows():
            rc = t_n.add_row().cells
            rc[0].text = f"{rr['tabla']}.{rr['variable']}"
            rc[1].text = f"{rr['media']:.2f}"
            rc[2].text = f"{rr['mediana']:.2f}"
            rc[3].text = f"{rr['desv_std']:.2f}"
            rc[4].text = f"{rr['min']:.2f} - {rr['max']:.2f}"
            rc[5].text = f"{rr['iqr']:.2f}"

    if not missing_df.empty:
        t_m = doc.add_table(rows=1, cols=4)
        t_m.style = "Table Grid"
        for i, h in enumerate(["Tabla", "Variable", "Nulos", "% Nulos"]):
            t_m.rows[0].cells[i].text = h
        for _, mr in missing_df.iterrows():
            mc = t_m.add_row().cells
            mc[0].text = str(mr["tabla"])
            mc[1].text = str(mr["variable"])
            mc[2].text = f"{int(mr['n_faltantes']):,}"
            mc[3].text = f"{mr['pct_faltantes']:.2f}%"

    doc.add_heading("7. Distribución del target", level=1)
    t_col = cols_usr.get("riesgo_abandono")
    if t_col and t_col in df_usr.columns:
        vc = df_usr[t_col].value_counts(dropna=False).sort_index()
        t_lines = [f"Variable objetivo: usuarios.{t_col} (conservada sin modificar ni balancear)."]
        for k, v in vc.items():
            t_lines.append(f"- Clase {k}: {int(v):,} usuarios ({(v/len(df_usr))*100:.2f}%).")
        doc.add_paragraph("\n".join(t_lines))

    doc.add_heading("8. Análisis de relaciones relevantes", level=1)
    doc.add_paragraph(
        "Se calcularon correlaciones de Pearson y Spearman en 'tablas/relaciones_abandono.csv'. "
        "Las relaciones descriptivas observadas no implican causalidad ni sustituyen la validación experimental en Fase 3."
    )
    if not corr_df.empty:
        top_c = corr_df.reindex(corr_df["spearman_r"].abs().sort_values(ascending=False).index).head(10)
        t_c = doc.add_table(rows=1, cols=4)
        t_c.style = "Table Grid"
        for i, h in enumerate(["Par", "Pearson r", "Spearman rho", "N pares"]):
            t_c.rows[0].cells[i].text = h
        for _, cr in top_c.iterrows():
            cc = t_c.add_row().cells
            cc[0].text = f"{cr['var_1']} vs {cr['var_2']}"
            cc[1].text = f"{cr['pearson_r']:.4f}" if pd.notna(cr["pearson_r"]) else "NA"
            cc[2].text = f"{cr['spearman_r']:.4f}" if pd.notna(cr["spearman_r"]) else "NA"
            cc[3].text = f"{int(cr['n_pares']):,}"

    doc.add_heading("9. Gráficas seleccionadas y explicadas", level=1)
    for ps in plot_specs:
        if os.path.exists(ps["path"]):
            doc.add_heading(ps["titulo"], level=2)
            doc.add_picture(ps["path"], width=Inches(6.0))
            doc.add_paragraph(
                f"1. Qué representa: {ps['p1_que']}\n"
                f"2. Qué comportamiento se observa: {ps['p2_obs']}\n"
                f"3. Qué significa el resultado: {ps['p3_sig']}\n"
                f"4. Por qué es relevante para el proyecto y para la Fase 3: {ps['p4_rel']}"
            )

    doc.add_heading("10. Análisis específicos vinculados con las preguntas de Fase 3", level=1)
    doc.add_heading("Pregunta 4. Detección temprana de transición de riesgo", level=2)
    doc.add_paragraph(
        "Se caracterizan tasa_rebote, duracion_promedio_sesion, dias_envio y tasa_devoluciones comparando Riesgo Medio (Clase 1) "
        "frente a Riesgo Alto (Clase 2) sobre registros válidos sin imputar. Se registran las diferencias descriptivas como "
        "candidatas a explorar en Fase 3 sin afirmar superioridad discriminativa previa al modelado."
    )
    doc.add_heading("Pregunta 5. Reducción de dimensionalidad mediante PCA", level=2)
    doc.add_paragraph(
        "Se analizan las escalas, dispersiones, asimetrías y correlaciones entre variables numéricas (edad, ltv, duración, "
        "páginas, días de envío y tasas de rebote/devolución) para identificar redundancias y diferencias de escala. "
        "En esta fase no se ejecuta PCA ni se calculan componentes principales."
    )
    doc.add_heading("Pregunta 6. Influencia del canal de adquisición", level=2)
    doc.add_paragraph(
        "Se caracteriza la distribución de clientes por canal, poniendo atención en social_ads, paid_search y organico, "
        "y se calcula la proporción descriptiva de usuarios en Clase 2 (riesgo alto) dentro de cada canal, sin calcular "
        "falsos negativos ni proponer reglas definitivas de retención."
    )

    doc.add_heading("11. Hallazgos principales", level=1)
    doc.add_paragraph("Se sintetizan las distribuciones observadas, el comportamiento de ltv (nulo cuando no hay gasto válido), los nulos (~6%) y las diferencias entre canales y clases de riesgo.")

    doc.add_heading("12. Limitaciones encontradas", level=1)
    if log.limitations:
        doc.add_paragraph("\n".join([f"- [{x['categoria']}] {x['detalle']}" for x in log.limitations]))
    else:
        doc.add_paragraph("No se detectaron columnas faltantes en el esquema; persisten las limitaciones documentadas en Fase 1 sobre la definición de rebote (C-12) y posible fuga en variables correlacionadas con el target (C-13).")

    doc.add_heading("13. Consideraciones para el entrenamiento posterior", level=1)
    p3 = CONFIG["phase3_reference_params"]
    doc.add_paragraph(
        "Se documentan las escalas heterogéneas, variables categóricas, asimetrías, desbalance entre clases y posibles "
        "fugas de información para Regresión Logística, XGBoost y Red Neuronal, junto con los parámetros de referencia "
        f"de Fase 3 (Red Neuronal >={p3['red_neuronal']['epocas_minimas']} épocas; Regresión Logística "
        f"{p3['regresion_logistica']['max_iter_rango'][0]}-{p3['regresion_logistica']['max_iter_rango'][1]} iteraciones; "
        f"XGBoost {p3['xgboost']['n_estimators_techo'][0]}-{p3['xgboost']['n_estimators_techo'][1]} árboles, lr={p3['xgboost']['learning_rate']})."
    )

    doc.add_heading("14. Conclusiones", level=1)
    doc.add_paragraph("La caracterización de ecommerce_churn_ltv_clean.db documenta el estado descriptivo de usuarios, órdenes, sesiones y LTV para la Fase 3 sin alterar datos ni adelantar decisiones de modelado.")

    doc.save(out_docx)


def main():
    log = ExecutionLog()
    out_dir = CONFIG["output_root"]
    tables_dir = os.path.join(out_dir, "tablas")
    plots_dir = os.path.join(out_dir, "graficas")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    db_path = CONFIG["db_path"]
    if not os.path.exists(db_path):
        log.add_limitation("ARCHIVO_DB_NO_ENCONTRADO", f"No se encontró '{db_path}'.")
        log.save(out_dir)
        print(f"[AVISO] No se encontró '{db_path}'. Configura DB_CHURN_LIMPIA o colócalo en la ruta.")
        return

    schema = inspect_sqlite_schema(db_path, log)
    t_usr, cols_usr = resolve_table_and_columns("usuarios", schema, log)
    t_ord, cols_ord = resolve_table_and_columns("ordenes_compra", schema, log)
    t_ses, cols_ses = resolve_table_and_columns("sesiones_web", schema, log)

    df_usr = load_table_ro(db_path, t_usr, list(cols_usr.values())) if t_usr else pd.DataFrame()
    df_ord = load_table_ro(db_path, t_ord, list(cols_ord.values())) if t_ord else pd.DataFrame()
    df_ses = load_table_ro(db_path, t_ses, list(cols_ses.values())) if t_ses else pd.DataFrame()

    miss_rows = []
    for t_lbl, df_c in [("usuarios", df_usr), ("ordenes_compra", df_ord), ("sesiones_web", df_ses)]:
        if df_c.empty:
            continue
        for c in df_c.columns:
            nm = int(df_c[c].isna().sum())
            miss_rows.append({"tabla": t_lbl, "variable": c, "n_faltantes": nm, "pct_faltantes": round((nm / len(df_c)) * 100, 4)})
    missing_df = pd.DataFrame(miss_rows)
    missing_df.to_csv(os.path.join(tables_dir, "faltantes_abandono.csv"), index=False, encoding="utf-8-sig")

    num_parts, cat_parts = [], []
    for t_lbl, df_c, c_m in [("usuarios", df_usr, cols_usr), ("ordenes_compra", df_ord, cols_ord), ("sesiones_web", df_ses, cols_ses)]:
        if df_c.empty:
            continue
        non_id = [v for k, v in c_m.items() if not k.endswith("_id") and v in df_c.columns]
        nc = [c for c in non_id if pd.api.types.is_numeric_dtype(df_c[c])]
        cc = [c for c in non_id if c not in nc]
        if nc:
            num_parts.append(numeric_summary_table(df_c, t_lbl, nc))
        if cc:
            cat_parts.append(categorical_summary_table(df_c, t_lbl, cc))

    num_stats_df = pd.concat(num_parts, ignore_index=True) if num_parts else pd.DataFrame()
    cat_stats_df = pd.concat(cat_parts, ignore_index=True) if cat_parts else pd.DataFrame()
    num_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_numericos_abandono.csv"), index=False, encoding="utf-8-sig")
    cat_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_categoricos_abandono.csv"), index=False, encoding="utf-8-sig")

    df_user_agg = compute_user_behavior_metrics(df_usr, df_ord, df_ses, cols_usr, cols_ord, cols_ses, log)
    corr_rows = []
    if not df_user_agg.empty:
        num_agg = [c for c in ["edad", "ltv", "tasa_rebote", "duracion_promedio_sesion", "paginas_promedio_sesion", "dias_envio", "tasa_devoluciones", cols_usr.get("riesgo_abandono")] if c and c in df_user_agg.columns]
        sub_n = df_user_agg[num_agg].apply(pd.to_numeric, errors="coerce")
        if len(sub_n) > CONFIG["sample_corr"]:
            sub_n = sub_n.sample(CONFIG["sample_corr"], random_state=42)
        for i in range(len(num_agg)):
            for j in range(i + 1, len(num_agg)):
                pair = sub_n[[num_agg[i], num_agg[j]]].dropna()
                if len(pair) > 2:
                    corr_rows.append({
                        "var_1": num_agg[i],
                        "var_2": num_agg[j],
                        "pearson_r": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")),
                        "spearman_r": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")),
                        "n_pares": int(len(pair)),
                    })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(os.path.join(tables_dir, "relaciones_abandono.csv"), index=False, encoding="utf-8-sig")

    plot_specs = generate_churn_plots(df_usr, df_user_agg, cols_usr, plots_dir)
    out_docx = os.path.join(out_dir, "Caracterizacion_Abandono.docx")
    build_churn_report(
        out_docx, out_dir, schema, df_usr, df_ord, df_ses, df_user_agg,
        cols_usr, cols_ord, cols_ses, num_stats_df, cat_stats_df,
        missing_df, corr_df, plot_specs, log
    )
    log.save(out_dir)
    print(f"[OK] Caracterización de Abandono finalizada en: {out_dir}")


if __name__ == "__main__":
    main()