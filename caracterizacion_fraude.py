

import os
import json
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
    "db_path": os.environ.get("DB_FRAUDE_LIMPIA", "fintech_fraud_clean.db"),
    "db_fallback_note": "fintech_fraud.db (base original de referencia en antecedentes)",
    "ref_docs": {
        "diagnostico": os.environ.get("DOC_DIAGNOSTICO", "Resumen_Diagnostico_Bases_de_Datos (1).docx"),
        "decisiones": os.environ.get("DOC_DECISIONES", "Decisiones de limpieza Energía, Churn y Fraude (1).docx"),
    },
    "output_root": os.environ.get("OUT_DIR_FRAUDE", os.path.join("resultados", "caracterizacion_fraude")),
    "table_mapping": {
        "clientes": ["clientes"],
        "comercios": ["comercios"],
        "transacciones": ["transacciones"],
    },
    "column_mapping": {
        "clientes": {
            "client_id": ["client_id", "cliente_id", "id_cliente"],
            "edad": ["edad", "age"],
            "ingreso_anual": ["ingreso_anual", "ingreso", "annual_income"],
            "score_buro": ["score_buro", "buro_score", "credit_score"],
            "antiguedad_meses": ["antiguedad_meses", "antiguedad"],
            "segmento": ["segmento", "segment"],
        },
        "comercios": {
            "merchant_id": ["merchant_id", "comercio_id", "id_comercio"],
            "categoria_mcc": ["categoria_mcc", "mcc", "categoria"],
            "pais": ["pais", "country"],
            "riesgo_historico": ["riesgo_historico", "riesgo_comercio"],
        },
        "transacciones": {
            "tx_id": ["tx_id", "transaccion_id", "id_tx"],
            "client_id": ["client_id", "cliente_id"],
            "merchant_id": ["merchant_id", "comercio_id"],
            "timestamp": ["timestamp", "timestamp_dt", "fecha_hora"],
            "monto": ["monto", "amount"],
            "moneda": ["moneda", "currency"],
            "dispositivo": ["dispositivo", "device"],
            "intentos_pin": ["intentos_pin", "pin_attempts"],
            "is_fraud": ["is_fraud", "fraude", "target"],
        },
    },
    "target_col": "is_fraud",
    "noise_antecedent_pct": 1.5,
    "phase3_reference_params": {
        "red_neuronal": {"epocas_minimas": 50, "nota": "Solo referencia de Fase 3; no se ejecuta aquí"},
        "regresion_logistica": {"max_iter_rango": [150, 300], "nota": "Solo referencia de Fase 3"},
        "xgboost": {"n_estimators_techo": [800, 1000], "learning_rate": 0.05, "nota": "Solo referencia de Fase 3"},
    },
    "sample_scatter": 30000,
    "sample_corr": 150000,
}

# Antecedentes técnicos conocidos de Fase 1 para enriquecer el inventario
ANTECEDENTES_FRAUDE = {
    "client_id": ("Identificador único del cliente en la entidad financiera.", "identificadora", "Ninguna", "P1"),
    "edad": ("Edad del cliente en años.", "predictora potencial", "años", "P1, P3"),
    "ingreso_anual": ("Ingreso anual declarado del cliente; códigos centinela (-999, 999999.9, -50) pasados a nulo en limpieza (F-05).", "predictora potencial", "unidad monetaria declarada", "P1, P3"),
    "score_buro": ("Puntaje crediticio en buró; códigos centinela pasados a nulo (F-03), valores válidos hasta 850 (F-04).", "predictora potencial", "puntos de buró", "P1, P3"),
    "antiguedad_meses": ("Antigüedad del cliente con la entidad (F-20 documenta casos donde supera (edad-18)*12).", "predictora potencial", "meses", "P1, P3"),
    "segmento": ("Segmento comercial del cliente (masivo, preferente, banca_privada tras F-13).", "predictora potencial", "categoría", "P1, P2, P3"),
    "merchant_id": ("Identificador único del comercio.", "identificadora", "Ninguna", "P1, P2"),
    "categoria_mcc": ("Categoría de giro comercial MCC (electronica, supermercado, cripto, viajes, gaming, restaurantes tras F-13).", "predictora potencial", "categoría MCC", "P2, P3"),
    "pais": ("País de operación del comercio (normalizado en F-13).", "predictora potencial", "país", "P2"),
    "riesgo_historico": ("Riesgo histórico del comercio (proporción en [0, 1] tras retirar centinelas en F-07; F-09 sin indicio de fuga).", "predictora potencial", "proporción [0-1]", "P1, P2, P3"),
    "tx_id": ("Identificador de transacción (tras eliminar 84,000 duplicados exactos en F-12).", "identificadora", "Ninguna", "P1"),
    "timestamp": ("Fecha y hora de la transacción (2025-01-01 a 2025-12-31 en F-19; no documentada zona horaria).", "predictora potencial (temporal)", "fecha-hora (YYYY-MM-DD HH:MM:SS)", "P2"),
    "monto": ("Importe de la transacción; centinelas a nulo en F-01/F-15, montos altos >2,791 conservados en F-02.", "predictora potencial", "moneda de la transacción", "P1, P2, P3"),
    "moneda": ("Moneda de la transacción (normalizada en F-13, sin conversión cambiaria en F-15).", "predictora potencial", "código de moneda", "P2"),
    "dispositivo": ("Tipo de dispositivo utilizado en la transacción (normalizado en F-13).", "predictora potencial", "categoría", "P2, P3"),
    "intentos_pin": ("Cantidad de intentos de PIN en la operación (0 a 4 en F-16; 88% en 0, 21,457 en 4).", "predictora potencial", "conteo (intentos)", "P1, P2, P3"),
    "is_fraud": ("Variable objetivo binaria de fraude (0 = legítima, 1 = fraude; ~6.12% en diagnóstico, conservada en F-17/F-18).", "target", "binaria (0/1)", "P1, P2, P3"),
}

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


# ==============================================================================
# 2. UTILIDADES DE REGISTRO, INSPECCIÓN Y ESTADÍSTICA
# ==============================================================================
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
        log_path = os.path.join(out_dir, "ejecucion_caracterizacion_fraude.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"Inicio de ejecución: {self.start_time.isoformat()}\n")
            f.write(f"Fin de ejecución: {datetime.datetime.now().isoformat()}\n\n")
            f.write("\n".join(self.entries))
        lim_df = pd.DataFrame(self.limitations)
        if lim_df.empty:
            lim_df = pd.DataFrame(columns=["timestamp", "categoria", "detalle"])
        lim_df.to_csv(os.path.join(out_dir, "limitaciones_y_validaciones.csv"), index=False, encoding="utf-8-sig")
        return log_path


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
            schema[t] = {
                "row_count": int(cnt),
                "columns": [{"name": c[1], "sqlite_type": c[2]} for c in cols_info],
            }
    finally:
        conn.close()
    return schema


def resolve_table_and_columns(logical_table: str, schema: dict, log: ExecutionLog):
    candidates = CONFIG["table_mapping"].get(logical_table, [logical_table])
    actual_table = next((t for t in candidates if t in schema), None)
    if actual_table is None:
        log.add_limitation("TABLA_FALTANTE", f"No se encontró tabla lógica '{logical_table}' (candidatos: {candidates}).")
        return None, {}

    available_cols = [c["name"] for c in schema[actual_table]["columns"]]
    col_map = CONFIG["column_mapping"].get(logical_table, {})
    resolved = {}
    for canonical, aliases in col_map.items():
        found = next((a for a in aliases if a in available_cols), None)
        if found:
            resolved[canonical] = found
        else:
            log.add_limitation(
                "COLUMNA_FALTANTE",
                f"En tabla '{actual_table}', variable lógica '{canonical}' no encontrada (alias buscados: {aliases})."
            )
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


def infer_statistical_nature(col_name: str, s: pd.Series):
    low = col_name.lower()
    if low == CONFIG["target_col"]:
        return "Categórica binaria (target)", "nominal"
    if low.endswith("_id") or low == "tx_id":
        return "Identificadora", "identificador"
    if "timestamp" in low or "fecha" in low:
        return "Temporal", "fecha_hora"
    if pd.api.types.is_numeric_dtype(s):
        n_uniq = s.dropna().nunique()
        if pd.api.types.is_integer_dtype(s) or n_uniq <= 15:
            return "Numérica discreta", "discreta"
        return "Numérica continua", "continua"
    return "Categórica nominal", "nominal"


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
        iqr = q3 - q1
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        var_val = float(s.var(ddof=1)) if len(s) > 1 else 0.0
        mode_vals = s.mode()
        mode_str = str(mode_vals.iloc[0]) if not mode_vals.empty else "NA"
        cv = (std_val / mean_val) if mean_val != 0 else np.nan
        rows.append({
            "tabla": table_name,
            "variable": c,
            "n_validos": int(len(s)),
            "media": mean_val,
            "mediana": float(med),
            "moda": mode_str,
            "desv_std": std_val,
            "varianza": var_val,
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
            "iqr": float(iqr),
            "asimetria_skew": float(stats.skew(s, bias=False)) if len(s) > 2 else np.nan,
            "curtosis_excess": float(stats.kurtosis(s, bias=False)) if len(s) > 3 else np.nan,
            "coef_variacion": float(cv) if pd.notna(cv) else np.nan,
        })
    return pd.DataFrame(rows)


def categorical_summary_table(df: pd.DataFrame, table_name: str, cols: list) -> pd.DataFrame:
    rows = []
    total = len(df)
    for c in cols:
        if c not in df.columns:
            continue
        vc = df[c].fillna("[FALTANTE_NULL]").value_counts(dropna=False)
        n_cats = int(df[c].dropna().nunique())
        for cat, cnt in vc.items():
            rows.append({
                "tabla": table_name,
                "variable": c,
                "n_categorias_no_nulas": n_cats,
                "categoria": str(cat),
                "frecuencia_absoluta": int(cnt),
                "frecuencia_relativa_pct": round((cnt / total) * 100, 4) if total > 0 else 0.0,
            })
    return pd.DataFrame(rows)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    mask = x.notna() & y.notna()
    if mask.sum() == 0:
        return np.nan
    ct = pd.crosstab(x[mask], y[mask])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.sum().sum()
    phi2 = chi2 / n
    r, k = ct.shape
    denom = min(k - 1, r - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else np.nan


# ==============================================================================
# 3. VISUALIZACIONES SELECCIONADAS (CON EXPLICACIONES DE 4 PUNTOS)
# ==============================================================================
def generate_fraud_plots(df_tx: pd.DataFrame, df_cli: pd.DataFrame, df_com: pd.DataFrame,
                         cols_tx: dict, cols_cli: dict, cols_com: dict,
                         plots_dir: str, log: ExecutionLog) -> list:
    os.makedirs(plots_dir, exist_ok=True)
    plot_specs = []

    target_col = cols_tx.get("is_fraud")
    monto_col = cols_tx.get("monto")
    pin_col = cols_tx.get("intentos_pin")
    ts_col = cols_tx.get("timestamp")
    mcc_col = cols_com.get("categoria_mcc")
    riesgo_col = cols_com.get("riesgo_historico")
    m_id_com = cols_com.get("merchant_id")
    m_id_tx = cols_tx.get("merchant_id")

    # Gráfica 1: Distribución del target is_fraud
    if target_col and target_col in df_tx.columns:
        p1 = os.path.join(plots_dir, "01_target_is_fraud.png")
        vc = df_tx[target_col].value_counts(dropna=False).sort_index()
        pct = (vc / len(df_tx)) * 100
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.bar(vc.index.astype(str), vc.values, color=["#2c3e50", "#c0392b"])
        ax.set_title("Distribución de Transacciones Legítimas (0) vs Fraude (1)")
        ax.set_xlabel("Clase objetivo (is_fraud)")
        ax.set_ylabel("Número de transacciones")
        for b, p in zip(bars, pct.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{int(b.get_height()):,}\n({p:.2f}%)", ha="center", va="bottom", fontsize=9)
        plt.savefig(p1)
        plt.close(fig)
        plot_specs.append({
            "path": p1,
            "titulo": "Distribución de is_fraud",
            "p1_que": "Muestra la frecuencia absoluta y porcentual de transacciones legítimas (0) y fraudulentas (1).",
            "p2_obs": "Se observa un marcado desbalance descriptivo a favor de la clase 0 sobre la clase 1.",
            "p3_sig": "El fraude representa una minoría del total de operaciones, por lo que la exactitud global sola no refleja el comportamiento en la clase minoritaria.",
            "p4_rel": "Fundamenta el análisis de umbral operativo (Pregunta 1) y el estudio de ruido de etiquetas (Pregunta 3) en la Fase 3."
        })

    # Gráfica 2: Monto por clase de fraude (escala logarítmica en y o boxplot sin alterar datos)
    if monto_col and target_col and monto_col in df_tx.columns and target_col in df_tx.columns:
        p2 = os.path.join(plots_dir, "02_monto_por_clase_fraude.png")
        sub = df_tx[[monto_col, target_col]].dropna()
        sub = sub[pd.to_numeric(sub[monto_col], errors="coerce").notna()]
        sub[monto_col] = pd.to_numeric(sub[monto_col])
        if len(sub) > CONFIG["sample_scatter"]:
            sub = sub.sample(CONFIG["sample_scatter"], random_state=42)
        g0 = sub.loc[sub[target_col] == 0, monto_col]
        g1 = sub.loc[sub[target_col] == 1, monto_col]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot([g0, g1],  tick_labels=["Legítima (0)", "Fraude (1)"], showfliers=True)
        ax.set_title("Distribución de Monto de Transacción según is_fraud (Muestra)")
        ax.set_xlabel("Clase (is_fraud)")
        ax.set_ylabel("Monto de transacción (moneda original)")
        plt.savefig(p2)
        plt.close(fig)
        plot_specs.append({
            "path": p2,
            "titulo": "Monto por clase de fraude",
            "p1_que": "Compara la distribución y dispersión del monto en transacciones legítimas y fraudulentas.",
            "p2_obs": "Ambas clases presentan fuerte asimetría positiva con valores extremos superiores conservados.",
            "p3_sig": "Existen operaciones de importe elevado en ambos grupos, con diferencias descriptivas en dispersión y valores altos.",
            "p4_rel": "Apoya las Preguntas 1 y 2 al examinar cómo se comporta el monto entre clases y en regímenes de importe alto."
        })

    # Gráfica 3: Tasa descriptiva de fraude por intentos_pin
    if pin_col and target_col and pin_col in df_tx.columns and target_col in df_tx.columns:
        p3 = os.path.join(plots_dir, "03_tasa_fraude_por_intentos_pin.png")
        grp = df_tx.groupby(pin_col, dropna=False)[target_col].agg(["count", "mean"])
        grp["pct_fraude"] = grp["mean"] * 100
        fig, ax = plt.subplots(figsize=(8, 4.3))
        bars = ax.bar(grp.index.astype(str), grp["pct_fraude"], color="#2980b9")
        ax.set_title("Proporción Descriptiva de Fraude según Intentos de PIN")
        ax.set_xlabel("Intentos de PIN (conteo)")
        ax.set_ylabel("Proporción de is_fraud = 1 (%)")
        for b, (_, r) in zip(bars, grp.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{r['pct_fraude']:.2f}%\n(n={int(r['count']):,})", ha="center", va="bottom", fontsize=8)
        plt.savefig(p3)
        plt.close(fig)
        plot_specs.append({
            "path": p3,
            "titulo": "Proporción de fraude por intentos_pin",
            "p1_que": "Presenta el porcentaje de transacciones marcadas como fraude para cada nivel de intentos_pin.",
            "p2_obs": "Se aprecia variación descriptiva entre niveles bajos de intentos y niveles más altos (como 4 intentos).",
            "p3_sig": "La frecuencia de fraude no es uniforme a lo largo del conteo de intentos de PIN.",
            "p4_rel": "Proporciona evidencia descriptiva útil para las Preguntas 1 y 2 sobre señales transaccionales asociadas al fraude."
        })

    # Gráfica 4: Comportamiento horario (si timestamp está disponible)
    if ts_col and target_col and ts_col in df_tx.columns and target_col in df_tx.columns:
        p4 = os.path.join(plots_dir, "04_fraude_por_hora.png")
        hrs = pd.to_datetime(df_tx[ts_col], errors="coerce").dt.hour
        valid_h = hrs.notna()
        if valid_h.any():
            tmp_h = pd.DataFrame({"hora": hrs[valid_h], "is_fraud": df_tx.loc[valid_h, target_col]})
            h_grp = tmp_h.groupby("hora")["is_fraud"].agg(["count", "mean"])
            h_grp["pct"] = h_grp["mean"] * 100
            fig, ax = plt.subplots(figsize=(9, 4.3))
            ax.plot(h_grp.index, h_grp["pct"], marker="o", color="#8e44ad")
            ax.set_title("Proporción Descriptiva de Fraude por Hora del Día")
            ax.set_xlabel("Hora del día (0–23 h)")
            ax.set_ylabel("Proporción de is_fraud = 1 (%)")
            ax.set_xticks(range(0, 24))
            plt.savefig(p4)
            plt.close(fig)
            plot_specs.append({
                "path": p4,
                "titulo": "Fraude por hora del día",
                "p1_que": "Muestra la variación horaria de la proporción de transacciones con is_fraud = 1 a lo largo de las 24 horas.",
                "p2_obs": "La tasa descriptiva cambia según la franja horaria, incluyendo horas de madrugada.",
                "p3_sig": "El momento del día exhibe patrones no uniformes que sugieren analizar interacciones horarias.",
                "p4_rel": "Orienta la Pregunta 2 sobre no linealidad del riesgo y posibles combinaciones de horario, monto y comercio."
            })

    # Gráfica 5: Proporción de fraude por categoría MCC (si se puede unir transacciones con comercios)
    if (mcc_col and target_col and m_id_com and m_id_tx and
            not df_com.empty and mcc_col in df_com.columns and m_id_com in df_com.columns):
        p5 = os.path.join(plots_dir, "05_fraude_por_categoria_mcc.png")
        com_sub = df_com[[m_id_com, mcc_col]].drop_duplicates(subset=[m_id_com])
        m_df = df_tx[[m_id_tx, target_col]].merge(com_sub, left_on=m_id_tx, right_on=m_id_com, how="left")
        m_df[mcc_col] = m_df[mcc_col].fillna("[FALTANTE_NULL]")
        mcc_grp = m_df.groupby(mcc_col)[target_col].agg(["count", "mean"]).sort_values("mean", ascending=False)
        mcc_grp["pct"] = mcc_grp["mean"] * 100
        fig, ax = plt.subplots(figsize=(9, 4.4))
        bars = ax.bar(mcc_grp.index.astype(str), mcc_grp["pct"], color="#16a085")
        ax.set_title("Proporción Descriptiva de Fraude por Categoría MCC")
        ax.set_xlabel("Categoría MCC")
        ax.set_ylabel("Proporción de is_fraud = 1 (%)")
        ax.tick_params(axis="x", rotation=30)
        for b, (_, r) in zip(bars, mcc_grp.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['pct']:.2f}%", ha="center", va="bottom", fontsize=8)
        plt.savefig(p5)
        plt.close(fig)
        plot_specs.append({
            "path": p5,
            "titulo": "Fraude por categoría MCC",
            "p1_que": "Compara el porcentaje descriptivo de transacciones fraudulentas entre las distintas categorías MCC.",
            "p2_obs": "Se observan diferencias entre giros comerciales, con categorías de mayor proporción relativa.",
            "p3_sig": "El riesgo observado varía según el giro del comercio y no es idéntico en todos los MCC.",
            "p4_rel": "Apoya el análisis de interacciones no lineales en la Pregunta 2 y la caracterización por clase en la Pregunta 3."
        })

    # Gráfica 6: Matriz de correlación Spearman entre variables numéricas de transacciones
    num_cols_tx = [c for c in [monto_col, pin_col, target_col] if c and c in df_tx.columns]
    if len(num_cols_tx) >= 2:
        p6 = os.path.join(plots_dir, "06_correlacion_spearman_transacciones.png")
        s_df = df_tx[num_cols_tx].apply(pd.to_numeric, errors="coerce").dropna()
        if len(s_df) > CONFIG["sample_corr"]:
            s_df = s_df.sample(CONFIG["sample_corr"], random_state=42)
        corr_m = s_df.corr(method="spearman")
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr_m.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_m.columns)))
        ax.set_yticks(range(len(corr_m.index)))
        ax.set_xticklabels(corr_m.columns, rotation=30, ha="right")
        ax.set_yticklabels(corr_m.index)
        ax.set_title("Correlación de Spearman — Variables Numéricas (Transacciones)")
        for i in range(len(corr_m.index)):
            for j in range(len(corr_m.columns)):
                ax.text(j, i, f"{corr_m.values[i, j]:.3f}", ha="center", va="center", color="black", fontsize=9)
        fig.colorbar(im, ax=ax, label="rho de Spearman")
        plt.savefig(p6)
        plt.close(fig)
        plot_specs.append({
            "path": p6,
            "titulo": "Correlación de Spearman en transacciones",
            "p1_que": "Resume las correlaciones monotónicas por rangos entre monto, intentos_pin y is_fraud.",
            "p2_obs": "Las correlaciones bivariadas monotónicas son moderadas o bajas en magnitud aislada.",
            "p3_sig": "La ausencia de correlaciones lineales/monotónicas extremas aisladas sugiere explorar relaciones no lineales o multivariadas.",
            "p4_rel": "Fundamenta la comparación entre modelos lineales y no lineales en la Pregunta 2 y la elección de modelos en la Fase 3."
        })

    return plot_specs


# ==============================================================================
# 4. GENERACIÓN DE REPORTE WORD (14 SECCIONES OBLIGATORIAS)
# ==============================================================================
def build_fraud_report(out_docx: str, out_dir: str, schema: dict,
                       df_cli: pd.DataFrame, df_com: pd.DataFrame, df_tx: pd.DataFrame,
                       cols_cli: dict, cols_com: dict, cols_tx: dict,
                       num_stats_df: pd.DataFrame, cat_stats_df: pd.DataFrame,
                       missing_df: pd.DataFrame, corr_df: pd.DataFrame,
                       plot_specs: list, log: ExecutionLog):
    doc = Document()
    exec_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Portada / Encabezado
    doc.add_heading("FASE 2 — CARACTERIZACIÓN Y ANÁLISIS EXPLORATORIO DE VARIABLES", level=0)
    doc.add_heading("Base de Datos: Detección de Fraude (fintech_fraud_clean.db)", level=1)
    doc.add_paragraph(f"Fecha y hora de ejecución: {exec_ts}")
    doc.add_paragraph("Alcance: Caracterización estadística y exploratoria exclusiva de Fase 2 (sin entrenamiento ni PCA).")

    # 2. Objetivo
    doc.add_heading("2. Objetivo", level=1)
    doc.add_paragraph(
        "Caracterizar estadísticamente las variables de fintech_fraud_clean.db, examinar sus distribuciones, "
        "valores faltantes y relaciones descriptivas con la variable objetivo is_fraud, y documentar la evidencia "
        "descriptiva orientada a las Preguntas 1, 2 y 3 de la Fase 3 sin modificar los datos."
    )

    # 3. Descripción de la base analizada
    doc.add_heading("3. Descripción de la base analizada", level=1)
    desc_lines = [f"Fuente consultada: {CONFIG['db_path']} (referencia antecedente: {CONFIG['db_fallback_note']})."]
    for t_name, t_info in schema.items():
        desc_lines.append(f"Tabla '{t_name}': {t_info['row_count']:,} registros y {len(t_info['columns'])} columnas.")
    for doc_k, doc_p in CONFIG["ref_docs"].items():
        exists_txt = "disponible en ruta" if os.path.exists(doc_p) else "no localizada en ruta local; se utiliza el conocimiento documentado en la conversación"
        desc_lines.append(f"Documento de referencia '{doc_k}' ({doc_p}): {exists_txt}.")
    doc.add_paragraph("\n".join(desc_lines))

    # 4. Inventario de variables
    doc.add_heading("4. Inventario de variables", level=1)
    inv_rows = []
    for tbl_label, df_curr, col_dict in [
        ("clientes", df_cli, cols_cli),
        ("comercios", df_com, cols_com),
        ("transacciones", df_tx, cols_tx),
    ]:
        for canon, real_c in col_dict.items():
            if real_c not in df_curr.columns:
                continue
            s = df_curr[real_c]
            ant = ANTECEDENTES_FRAUDE.get(canon, ("No documentado en antecedentes.", "predictora potencial", "No documentado", "P1-P3"))
            n_miss = int(s.isna().sum())
            pct_miss = round((n_miss / len(df_curr)) * 100, 2) if len(df_curr) > 0 else 0.0
            n_uniq = int(s.nunique(dropna=True))
            if pd.api.types.is_numeric_dtype(s) and not canon.endswith("_id"):
                s_num = pd.to_numeric(s, errors="coerce").dropna()
                rng = f"[{s_num.min()}, {s_num.max()}]" if not s_num.empty else "Sin datos válidos"
                cats_txt = "Numérica"
            else:
                rng = "No aplica"
                cats_txt = f"{n_uniq} valores únicos"
            inv_rows.append({
                "tabla": tbl_label,
                "variable": real_c,
                "variable_logica": canon,
                "significado": ant[0],
                "tipo_sqlite": next((x["sqlite_type"] for x in schema.get(tbl_label, {}).get("columns", []) if x["name"] == real_c), str(s.dtype)),
                "unidad": ant[2],
                "rango_o_categorias": rng if cats_txt == "Numérica" else cats_txt,
                "valores_unicos": n_uniq,
                "faltantes": f"{n_miss:,} ({pct_miss}%)",
                "clasificacion_funcional": ant[1],
                "preguntas_fase3": ant[3],
            })
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(os.path.join(out_dir, "tablas", "inventario_variables_fraude.csv"), index=False, encoding="utf-8-sig")

    t_inv = doc.add_table(rows=1, cols=5)
    t_inv.style = "Table Grid"
    for idx, h in enumerate(["Tabla.Variable", "Clasificación", "Unidad", "Rango / Únicos", "Faltantes"]):
        t_inv.rows[0].cells[idx].text = h
    for r in inv_rows:
        row_cells = t_inv.add_row().cells
        row_cells[0].text = f"{r['tabla']}.{r['variable']}"
        row_cells[1].text = r["clasificacion_funcional"]
        row_cells[2].text = r["unidad"]
        row_cells[3].text = str(r["rango_o_categorias"])
        row_cells[4].text = r["faltantes"]

    # 5. Tipos y naturaleza estadística
    doc.add_heading("5. Tipos y naturaleza estadística", level=1)
    nat_lines = []
    for r in inv_rows:
        nat_obj, subtipo = infer_statistical_nature(r["variable_logica"],
                                                    df_cli[r["variable"]] if r["tabla"] == "clientes" else
                                                    df_com[r["variable"]] if r["tabla"] == "comercios" else
                                                    df_tx[r["variable"]])
        nat_lines.append(f"- {r['tabla']}.{r['variable']}: SQLite={r['tipo_sqlite']} -> Naturaleza={nat_obj} ({subtipo}).")
    doc.add_paragraph("\n".join(nat_lines))

    # 6. Estadísticas descriptivas
    doc.add_heading("6. Estadísticas descriptivas", level=1)
    doc.add_paragraph(
        "Las tablas estadísticas completas (numéricas con cuartiles, percentiles, IQR, asimetría, curtosis y CV; "
        "categóricas con frecuencias; y faltantes por columna) se guardaron en la carpeta 'tablas/'."
    )
    if not num_stats_df.empty:
        t_num = doc.add_table(rows=1, cols=6)
        t_num.style = "Table Grid"
        for idx, h in enumerate(["Variable", "Media", "Mediana", "Desv. Std", "Mín - Máx", "IQR"]):
            t_num.rows[0].cells[idx].text = h
        for _, rr in num_stats_df.iterrows():
            rc = t_num.add_row().cells
            rc[0].text = f"{rr['tabla']}.{rr['variable']}"
            rc[1].text = f"{rr['media']:.2f}"
            rc[2].text = f"{rr['mediana']:.2f}"
            rc[3].text = f"{rr['desv_std']:.2f}"
            rc[4].text = f"{rr['min']:.2f} - {rr['max']:.2f}"
            rc[5].text = f"{rr['iqr']:.2f}"

    if not missing_df.empty:
        doc.add_paragraph("Resumen de valores faltantes (sin imputación):")
        t_mis = doc.add_table(rows=1, cols=4)
        t_mis.style = "Table Grid"
        for idx, h in enumerate(["Tabla", "Variable", "Nulos", "% Nulos"]):
            t_mis.rows[0].cells[idx].text = h
        for _, mr in missing_df.iterrows():
            mc = t_mis.add_row().cells
            mc[0].text = str(mr["tabla"])
            mc[1].text = str(mr["variable"])
            mc[2].text = f"{int(mr['n_faltantes']):,}"
            mc[3].text = f"{mr['pct_faltantes']:.2f}%"

    # 7. Distribución del target
    doc.add_heading("7. Distribución del target", level=1)
    t_col = cols_tx.get("is_fraud")
    if t_col and t_col in df_tx.columns:
        vc_t = df_tx[t_col].value_counts(dropna=False).sort_index()
        p_lines = [f"Variable objetivo: transacciones.{t_col} (0 = no fraude, 1 = fraude). No se balanceó ni modificó."]
        for k_val, cnt_val in vc_t.items():
            pct_val = (cnt_val / len(df_tx)) * 100
            p_lines.append(f"- Clase {k_val}: {int(cnt_val):,} registros ({pct_val:.4f}%).")
        doc.add_paragraph("\n".join(p_lines))
    else:
        doc.add_paragraph("Variable objetivo no disponible en el esquema inspeccionado.")

    # 8. Análisis de relaciones relevantes
    doc.add_heading("8. Análisis de relaciones relevantes", level=1)
    doc.add_paragraph(
        "Las correlaciones de Pearson y Spearman y asociaciones categóricas se exportaron a 'tablas/relaciones_fraude.csv'. "
        "Nota metodológica: la correlación descriptiva no implica causalidad ni garantiza capacidad predictiva aislada; "
        "la presencia de colinealidad, asimetrías o no linealidades debe evaluarse experimentalmente en la Fase 3."
    )
    if not corr_df.empty:
        top_corr = corr_df.reindex(corr_df["spearman_r"].abs().sort_values(ascending=False).index).head(10)
        t_cr = doc.add_table(rows=1, cols=4)
        t_cr.style = "Table Grid"
        for idx, h in enumerate(["Par de variables", "Pearson r", "Spearman rho", "N pares"]):
            t_cr.rows[0].cells[idx].text = h
        for _, cr in top_corr.iterrows():
            cc = t_cr.add_row().cells
            cc[0].text = f"{cr['var_1']} vs {cr['var_2']}"
            cc[1].text = f"{cr['pearson_r']:.4f}" if pd.notna(cr["pearson_r"]) else "NA"
            cc[2].text = f"{cr['spearman_r']:.4f}" if pd.notna(cr["spearman_r"]) else "NA"
            cc[3].text = f"{int(cr['n_pares']):,}"

    # 9. Gráficas seleccionadas y explicadas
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

    # 10. Análisis específicos vinculados con las preguntas de Fase 3
    doc.add_heading("10. Análisis específicos vinculados con las preguntas de Fase 3", level=1)
    doc.add_heading("Pregunta 1. Optimización del umbral operativo", level=2)
    doc.add_paragraph(
        "Se caracteriza el desbalance entre transacciones legítimas y fraudulentas (~6.12% de fraude en antecedentes) y se "
        "compara el comportamiento de variables como monto, intentos_pin y riesgo_historico entre clases. En términos operativos, "
        "los falsos negativos dejan pasar fraudes con pérdida económica directa, mientras que los falsos positivos generan "
        "fricción y bloqueos indebidos a clientes legítimos. En esta fase no se calculan umbrales ni métricas predictivas."
    )
    doc.add_heading("Pregunta 2. No linealidad del riesgo", level=2)
    doc.add_paragraph(
        "Se examinan monto, franja horaria derivada de timestamp, categoria_mcc y riesgo_historico, así como sus combinaciones "
        "descriptivas (por ejemplo, montos elevados en horarios de madrugada o en comercios de categorías con mayor tasa "
        "descriptiva). Estos patrones descriptivos motivan comparar en Fase 3 modelos lineales (Regresión Logística) frente "
        "a modelos no lineales (XGBoost y Red Neuronal), sin afirmar mejora predictiva sin evidencia experimental."
    )
    doc.add_heading("Pregunta 3. Resistencia al ruido de etiquetas", level=2)
    doc.add_paragraph(
        f"Los antecedentes documentan un escenario planeado en Fase 3 de aproximadamente {CONFIG['noise_antecedent_pct']}% de "
        "etiquetas invertidas intencionalmente para observar el sobreajuste de la Red Neuronal mediante curvas de pérdida de "
        "entrenamiento y validación. En esta fase se documenta el desbalance base y el perfil de variables por clase sin alterar "
        "etiquetas ni analizar épocas o pérdidas."
    )

    # 11. Hallazgos principales
    doc.add_heading("11. Hallazgos principales", level=1)
    doc.add_paragraph(
        "Se resumen las distribuciones asimétricas, los patrones de faltantes (~6% en variables documentadas de Fase 1), "
        "la presencia de valores extremos legítimos conservados y las diferencias descriptivas observadas entre clases."
    )

    # 12. Limitaciones encontradas
    doc.add_heading("12. Limitaciones encontradas", level=1)
    if log.limitations:
        doc.add_paragraph("\n".join([f"- [{x['categoria']}] {x['detalle']}" for x in log.limitations]))
    else:
        doc.add_paragraph("No se registraron columnas faltantes en el esquema inspeccionado; queda pendiente de confirmación externa la zona horaria exacta de timestamp.")

    # 13. Consideraciones para el entrenamiento posterior
    doc.add_heading("13. Consideraciones para el entrenamiento posterior", level=1)
    p3_params = CONFIG["phase3_reference_params"]
    doc.add_paragraph(
        "Consideraciones descriptivas para la Fase 3 (sin ejecutar transformaciones ni entrenamiento aquí):\n"
        "- Escalas y asimetría: variables como ingreso_anual y monto presentan colas largas y escalas distintas.\n"
        "- Variables categóricas y temporales: segmento, categoria_mcc, pais, moneda, dispositivo y franja horaria.\n"
        "- Multicolinealidad, no linealidad y fuga potencial: verificar relaciones entre variables antes de ajustar modelos.\n"
        f"- Parámetros establecidos para Fase 3 (solo referencia): Red Neuronal (>={p3_params['red_neuronal']['epocas_minimas']} épocas), "
        f"Regresión Logística ({p3_params['regresion_logistica']['max_iter_rango'][0]}-{p3_params['regresion_logistica']['max_iter_rango'][1]} iteraciones), "
        f"XGBoost (techo {p3_params['xgboost']['n_estimators_techo'][0]}-{p3_params['xgboost']['n_estimators_techo'][1]} árboles, learning_rate={p3_params['xgboost']['learning_rate']})."
    )

    # 14. Conclusiones
    doc.add_heading("14. Conclusiones", level=1)
    doc.add_paragraph(
        "La caracterización descriptiva de fintech_fraud_clean.db establece la línea base estadística de variables, "
        "relaciones y clases de fraude para fundamentar la Fase 3, respetando la integridad de los datos y los límites "
        "de la etapa exploratoria."
    )

    doc.save(out_docx)


# ==============================================================================
# 5. EJECUCIÓN PRINCIPAL
# ==============================================================================
def main():
    log = ExecutionLog()
    out_dir = CONFIG["output_root"]
    tables_dir = os.path.join(out_dir, "tablas")
    plots_dir = os.path.join(out_dir, "graficas")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    db_path = CONFIG["db_path"]
    if not os.path.exists(db_path):
        log.add_limitation("ARCHIVO_DB_NO_ENCONTRADO", f"No se encontró '{db_path}' en la ruta configurada.")
        log.save(out_dir)
        print(f"[AVISO] No se encontró '{db_path}'. Revisa CONFIG['db_path'] o la variable DB_FRAUDE_LIMPIA.")
        return

    schema = inspect_sqlite_schema(db_path, log)
    t_cli, cols_cli = resolve_table_and_columns("clientes", schema, log)
    t_com, cols_com = resolve_table_and_columns("comercios", schema, log)
    t_tx, cols_tx = resolve_table_and_columns("transacciones", schema, log)

    df_cli = load_table_ro(db_path, t_cli, list(cols_cli.values())) if t_cli else pd.DataFrame()
    df_com = load_table_ro(db_path, t_com, list(cols_com.values())) if t_com else pd.DataFrame()
    df_tx = load_table_ro(db_path, t_tx, list(cols_tx.values())) if t_tx else pd.DataFrame()

    # Tablas de faltantes
    miss_rows = []
    for t_lbl, df_c in [("clientes", df_cli), ("comercios", df_com), ("transacciones", df_tx)]:
        if df_c.empty:
            continue
        for c in df_c.columns:
            n_m = int(df_c[c].isna().sum())
            miss_rows.append({
                "tabla": t_lbl,
                "variable": c,
                "n_faltantes": n_m,
                "pct_faltantes": round((n_m / len(df_c)) * 100, 4),
            })
    missing_df = pd.DataFrame(miss_rows)
    missing_df.to_csv(os.path.join(tables_dir, "faltantes_fraude.csv"), index=False, encoding="utf-8-sig")

    # Estadísticas numéricas y categóricas (excluyendo puros IDs)
    num_parts = []
    cat_parts = []
    for t_lbl, df_c, c_map in [("clientes", df_cli, cols_cli), ("comercios", df_com, cols_com), ("transacciones", df_tx, cols_tx)]:
        if df_c.empty:
            continue
        non_id_cols = [v for k, v in c_map.items() if not k.endswith("_id") and v in df_c.columns]
        num_c = [c for c in non_id_cols if pd.api.types.is_numeric_dtype(df_c[c]) and "timestamp" not in c.lower()]
        cat_c = [c for c in non_id_cols if c not in num_c]
        if num_c:
            num_parts.append(numeric_summary_table(df_c, t_lbl, num_c))
        if cat_c:
            cat_parts.append(categorical_summary_table(df_c, t_lbl, cat_c))

    num_stats_df = pd.concat(num_parts, ignore_index=True) if num_parts else pd.DataFrame()
    cat_stats_df = pd.concat(cat_parts, ignore_index=True) if cat_parts else pd.DataFrame()
    num_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_numericos_fraude.csv"), index=False, encoding="utf-8-sig")
    cat_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_categoricos_fraude.csv"), index=False, encoding="utf-8-sig")

    # Correlaciones numéricas dentro de transacciones y clientes
    corr_rows = []
    for t_lbl, df_c, c_map in [("clientes", df_cli, cols_cli), ("transacciones", df_tx, cols_tx)]:
        if df_c.empty:
            continue
        n_cols = [v for k, v in c_map.items() if not k.endswith("_id") and v in df_c.columns and pd.api.types.is_numeric_dtype(df_c[v])]
        if len(n_cols) >= 2:
            sub_n = df_c[n_cols].apply(pd.to_numeric, errors="coerce")
            if len(sub_n) > CONFIG["sample_corr"]:
                sub_n = sub_n.sample(CONFIG["sample_corr"], random_state=42)
            for i in range(len(n_cols)):
                for j in range(i + 1, len(n_cols)):
                    pair = sub_n[[n_cols[i], n_cols[j]]].dropna()
                    if len(pair) > 2:
                        pr = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")
                        sr = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
                        corr_rows.append({
                            "tabla": t_lbl,
                            "var_1": f"{t_lbl}.{n_cols[i]}",
                            "var_2": f"{t_lbl}.{n_cols[j]}",
                            "pearson_r": float(pr) if pd.notna(pr) else np.nan,
                            "spearman_r": float(sr) if pd.notna(sr) else np.nan,
                            "n_pares": int(len(pair)),
                        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(os.path.join(tables_dir, "relaciones_fraude.csv"), index=False, encoding="utf-8-sig")

    # Gráficas seleccionadas
    plot_specs = generate_fraud_plots(df_tx, df_cli, df_com, cols_cli and cols_tx and cols_tx or {}, cols_cli, cols_com, plots_dir, log)
    # Reemplazar llamada anterior limpia:
    plot_specs = generate_fraud_plots(df_tx, df_cli, df_com, cols_tx, cols_cli, cols_com, plots_dir, log)

    # Reporte Word
    out_docx = os.path.join(out_dir, "Caracterizacion_Fraude.docx")
    build_fraud_report(
        out_docx, out_dir, schema, df_cli, df_com, df_tx,
        cols_cli, cols_com, cols_tx, num_stats_df, cat_stats_df,
        missing_df, corr_df, plot_specs, log
    )
    log.add_info(f"Reporte generado en: {out_docx}")
    log.save(out_dir)
    print(f"[OK] Caracterización de Fraude finalizada en: {out_dir}")


if __name__ == "__main__":
    main()