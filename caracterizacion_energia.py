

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
    "db_path": os.environ.get("DB_ENERGIA_LIMPIA", "smart_grid_energy_clean.db"),
    "db_fallback_note": "smart_grid_energy.db (base original de referencia en antecedentes)",
    "ref_docs": {
        "diagnostico": os.environ.get("DOC_DIAGNOSTICO", "Resumen_Diagnostico_Bases_de_Datos (1).docx"),
        "decisiones": os.environ.get("DOC_DECISIONES", "Decisiones de limpieza Energía, Churn y Fraude (1).docx"),
    },
    "output_root": os.environ.get("OUT_DIR_ENERGIA", os.path.join("resultados", "caracterizacion_estabilidad")),
    "table_mapping": {
        "lecturas_medidores": ["lecturas_medidores", "lecturas"],
        "subestaciones": ["subestaciones"],
        "telemetria_clima": ["telemetria_clima", "clima"],
    },
    "column_mapping": {
        "lecturas_medidores": {
            "lectura_id": ["lectura_id", "id_lectura"],
            "substation_id": ["substation_id", "id_subestacion"],
            "zona": ["zona", "zone"],
            "hora_idx": ["hora_idx", "hora"],
            "voltaje_v": ["voltaje_v_num", "voltaje_v", "voltaje"],
            "corriente_a": ["corriente_a", "corriente"],
            "factor_potencia": ["factor_potencia", "fp"],
            "consumo_kwh": ["consumo_kwh", "consumo"],
        },
        "subestaciones": {
            "substation_id": ["substation_id", "id_subestacion"],
            "zona": ["zona", "zone"],
            "capacidad_mw": ["capacidad_mw", "capacidad"],
            "anio_instalacion": ["anio_instalacion", "anio", "ano_instalacion"],
        },
        "telemetria_clima": {
            "clima_id": ["clima_id", "id_clima"],
            "zona": ["zona", "zone"],
            "hora_idx": ["hora_idx", "hora"],
            "temperatura_c": ["temperatura_c", "temperatura"],
            "humedad_pct": ["humedad_pct", "humedad"],
            "velocidad_viento": ["velocidad_viento", "viento"],
        },
    },
    # Si existiera una columna de etiqueta de estabilidad/sobrecarga en la base limpia, se puede mapear aquí.
    # Según E-17, originalmente no existía etiqueta confirmada y se propuso corriente_a > 94.3 A como referencia por confirmar.
    "target_col_optional": os.environ.get("TARGET_COL_ENERGIA", ""),
    "overload_ref_current_a": 94.3,
    "temp_threshold_c": 30.0,
    "infra_year_cutoff": 2005,
    "phase3_reference_params": {
        "red_neuronal": {"epocas_minimas": 50, "nota": "Solo referencia de Fase 3; no se ejecuta aquí"},
        "regresion_logistica": {"max_iter_rango": [150, 300], "nota": "Solo referencia de Fase 3"},
        "xgboost": {"n_estimators_techo": [800, 1000], "learning_rate": 0.05, "nota": "Solo referencia de Fase 3"},
    },
    "sample_corr": 150000,
}

ANTECEDENTES_ENERGIA = {
    "lectura_id": ("Identificador de lectura de medidor (tras duplicados E-10).", "identificadora", "Ninguna", "P7, P8, P9"),
    "substation_id": ("Identificador de subestación eléctrica (200 subestaciones en E-19).", "identificadora", "Ninguna", "P7, P8, P9"),
    "zona": ("Zona geográfica/operativa (normalizada en E-12; nulos imputados desde subestaciones en E-14).", "predictora potencial", "categoría de zona", "P7, P9"),
    "hora_idx": ("Índice horario acumulado (0 a 26,279; sin fecha de origen confirmada en E-16).", "predictora potencial (temporal)", "índice de hora", "P7, P8, P9"),
    "voltaje_v": ("Tensión eléctrica convertida a numérico tras retirar ' V' y aislar centinelas (E-08).", "predictora potencial", "voltios (V)", "P7, P8"),
    "corriente_a": ("Corriente eléctrica tras aislar centinelas en E-01 (sobrecargas >94.3 A conservadas en E-02).", "predictora potencial / referencia evento", "amperios (A)", "P7, P8, P9"),
    "factor_potencia": ("Factor de potencia tras aislar centinelas en E-03 (valores bajos reales conservados en E-04).", "predictora potencial", "adimensional / ratio", "P7, P8"),
    "consumo_kwh": ("Consumo eléctrico registrado (E-09 documenta piso en 2.0 y discrepancia física con V·I·FP).", "predictora potencial / auxiliar", "kWh", "P7, P8, P9"),
    "capacidad_mw": ("Capacidad nominal de la subestación (25, 50, 100, 150 MW en E-18).", "predictora potencial", "MW", "P8, P9"),
    "anio_instalacion": ("Año de instalación de la subestación (1995 a 2024 en E-18; corte <2005 en P9).", "predictora potencial", "año", "P9"),
    "clima_id": ("Identificador de registro climático (tras E-11).", "identificadora", "Ninguna", "P7, P8"),
    "temperatura_c": ("Temperatura ambiental tras aislar centinelas exactos en E-05 (negativos leves y >30 °C conservados en E-06).", "predictora potencial", "°C", "P7, P8"),
    "humedad_pct": ("Humedad relativa tras aislar centinelas en E-07.", "predictora potencial", "%", "P7, P8"),
    "velocidad_viento": ("Velocidad del viento (0 a 42.48 en E-18; unidad no confirmada en diagnóstico).", "predictora potencial", "no documentada", "P7, P8"),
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
        with open(os.path.join(out_dir, "ejecucion_caracterizacion_energia.txt"), "w", encoding="utf-8") as f:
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
        nu = int(df[c].dropna().nunique())
        for cat, cnt in vc.items():
            rows.append({
                "tabla": table_name,
                "variable": c,
                "n_categorias_no_nulas": nu,
                "categoria": str(cat),
                "frecuencia_absoluta": int(cnt),
                "frecuencia_relativa_pct": round((cnt / tot) * 100, 4) if tot > 0 else 0.0,
            })
    return pd.DataFrame(rows)


def generate_energy_plots(df_lec: pd.DataFrame, df_sub: pd.DataFrame, df_cli: pd.DataFrame,
                          cols_lec: dict, cols_sub: dict, cols_cli: dict, plots_dir: str) -> list:
    os.makedirs(plots_dir, exist_ok=True)
    specs = []

    v_col = cols_lec.get("voltaje_v")
    i_col = cols_lec.get("corriente_a")
    fp_col = cols_lec.get("factor_potencia")
    z_col = cols_lec.get("zona")
    t_col = cols_cli.get("temperatura_c")
    yr_col = cols_sub.get("anio_instalacion")
    cap_col = cols_sub.get("capacidad_mw")

    # 1. Distribuciones de variables físicas eléctricas (voltaje_v, corriente_a, factor_potencia)
    phys_cols = [c for c in [v_col, i_col, fp_col] if c and c in df_lec.columns]
    if phys_cols:
        p1 = os.path.join(plots_dir, "01_distribucion_variables_fisicas.png")
        fig, axes = plt.subplots(1, len(phys_cols), figsize=(4.5 * len(phys_cols), 4))
        if len(phys_cols) == 1:
            axes = [axes]
        for ax, c in zip(axes, phys_cols):
            s = pd.to_numeric(df_lec[c], errors="coerce").dropna()
            if len(s) > CONFIG["sample_corr"]:
                s = s.sample(CONFIG["sample_corr"], random_state=42)
            ax.hist(s, bins=40, color="#2980b9", edgecolor="white")
            ax.set_title(f"Distribución de {c}")
            ax.set_xlabel(c)
            ax.set_ylabel("Frecuencia")
        plt.tight_layout()
        plt.savefig(p1)
        plt.close(fig)
        specs.append({
            "path": p1,
            "titulo": "Distribución de variables físicas eléctricas",
            "p1_que": "Muestra los histogramas de voltaje, corriente y factor de potencia en lecturas_medidores.",
            "p2_obs": "Cada variable opera en una escala física distinta y conserva colas o valores altos reales.",
            "p3_sig": "La magnitud y dispersión varían considerablemente entre corriente (A), voltaje (V) y factor de potencia.",
            "p4_rel": "Orienta la Pregunta 8 sobre dominancia física y escalas antes de estudiar PCA en Fase 3."
        })

    # 2. Temperatura ambiental y umbral > 30 °C (Pregunta 7)
    if t_col and t_col in df_cli.columns:
        p2 = os.path.join(plots_dir, "02_temperatura_ambiental_y_umbral30.png")
        st = pd.to_numeric(df_cli[t_col], errors="coerce").dropna()
        if len(st) > CONFIG["sample_corr"]:
            st = st.sample(CONFIG["sample_corr"], random_state=42)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.hist(st, bins=45, color="#e67e22", edgecolor="white")
        ax.axvline(CONFIG["temp_threshold_c"], color="#c0392b", linestyle="--", linewidth=1.5, label=f"Referencia {CONFIG['temp_threshold_c']} °C")
        ax.set_title("Distribución de Temperatura Ambiental (temperatura_c)")
        ax.set_xlabel("Temperatura (°C)")
        ax.set_ylabel("Frecuencia")
        ax.legend()
        plt.savefig(p2)
        plt.close(fig)
        specs.append({
            "path": p2,
            "titulo": "Temperatura ambiental y referencia 30 °C",
            "p1_que": "Representa la distribución de temperatura_c con una línea de referencia en 30 °C.",
            "p2_obs": "Se identifican registros tanto moderados como observaciones por encima de los 30 °C.",
            "p3_sig": "Existe un subconjunto relevante de condiciones térmicas elevadas que conviene contrastar por zona.",
            "p4_rel": "Apoya directamente la Pregunta 7 sobre anticipación de sobrecarga crítica con temperatura > 30 °C."
        })

    # 3. Corriente por zona y referencia de sobrecarga > 94.3 A (Preguntas 7 y 8)
    if i_col and z_col and i_col in df_lec.columns and z_col in df_lec.columns:
        p3 = os.path.join(plots_dir, "03_corriente_por_zona.png")
        sub_iz = df_lec[[z_col, i_col]].copy()
        sub_iz[i_col] = pd.to_numeric(sub_iz[i_col], errors="coerce")
        sub_iz = sub_iz.dropna()
        sub_iz[z_col] = sub_iz[z_col].astype(str)
        if len(sub_iz) > CONFIG["sample_corr"]:
            sub_iz = sub_iz.sample(CONFIG["sample_corr"], random_state=42)
        zones = sorted(sub_iz[z_col].unique())
        groups = [sub_iz.loc[sub_iz[z_col] == z, i_col] for z in zones]
        fig, ax = plt.subplots(figsize=(9, 4.4))
        ax.boxplot(groups,  tick_labels=zones, showfliers=True)
        ax.axhline(CONFIG["overload_ref_current_a"], color="#c0392b", linestyle="--", label=f"Ref. {CONFIG['overload_ref_current_a']} A (E-02)")
        ax.set_title("Corriente Eléctrica (corriente_a) por Zona")
        ax.set_xlabel("Zona")
        ax.set_ylabel("Corriente (A)")
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        plt.savefig(p3)
        plt.close(fig)
        specs.append({
            "path": p3,
            "titulo": "Corriente por zona",
            "p1_que": "Compara la distribución de corriente_a entre zonas junto con la referencia de 94.3 A de los antecedentes.",
            "p2_obs": "Se observan valores extremos superiores por encima de la referencia en las distintas zonas.",
            "p3_sig": "Las condiciones de alta corriente son observables y varían entre zonas operativas.",
            "p4_rel": "Contribuye a las Preguntas 7 y 8 para contextualizar eventos de alta demanda y condiciones físicas."
        })

    # 4. Año de instalación de subestaciones frente a corte 2005 (Pregunta 9)
    if yr_col and yr_col in df_sub.columns:
        p4 = os.path.join(plots_dir, "04_anio_instalacion_subestaciones.png")
        sy = pd.to_numeric(df_sub[yr_col], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.hist(sy, bins=25, color="#16a085", edgecolor="white")
        ax.axvline(CONFIG["infra_year_cutoff"], color="#c0392b", linestyle="--", linewidth=1.5, label=f"Corte {CONFIG['infra_year_cutoff']}")
        ax.set_title("Distribución de Año de Instalación de Subestaciones")
        ax.set_xlabel("Año de instalación")
        ax.set_ylabel("Número de subestaciones")
        ax.legend()
        plt.savefig(p4)
        plt.close(fig)
        specs.append({
            "path": p4,
            "titulo": "Año de instalación de subestaciones",
            "p1_que": "Muestra la distribución histórica de anio_instalacion en subestaciones respecto al año 2005.",
            "p2_obs": "Hay subestaciones instaladas antes de 2005 y otras en periodos posteriores hasta 2024.",
            "p3_sig": "La infraestructura eléctrica combina instalaciones antiguas y más recientes.",
            "p4_rel": "Fundamenta la Pregunta 9 sobre vulnerabilidad por antigüedad de infraestructura sin afirmar errores de modelado."
        })

    return specs


def build_energy_report(out_docx: str, out_dir: str, schema: dict,
                        df_lec: pd.DataFrame, df_sub: pd.DataFrame, df_cli: pd.DataFrame,
                        cols_lec: dict, cols_sub: dict, cols_cli: dict,
                        num_stats_df: pd.DataFrame, cat_stats_df: pd.DataFrame,
                        missing_df: pd.DataFrame, corr_df: pd.DataFrame,
                        plot_specs: list, log: ExecutionLog):
    doc = Document()
    doc.add_heading("FASE 2 — CARACTERIZACIÓN Y ANÁLISIS EXPLORATORIO DE VARIABLES", level=0)
    doc.add_heading("Base de Datos: Estabilidad de Red Eléctrica (smart_grid_energy_clean.db)", level=1)
    doc.add_paragraph(f"Fecha y hora de ejecución: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    doc.add_heading("2. Objetivo", level=1)
    doc.add_paragraph(
        "Caracterizar estadísticamente las variables de smart_grid_energy_clean.db, analizar sus distribuciones, "
        "valores faltantes y relaciones descriptivas, y preparar la evidencia exploratoria para las Preguntas 7, 8 y 9 "
        "de la Fase 3 sin modificar datos, sin ejecutar PCA y sin entrenar modelos."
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
    for tbl_l, df_c, c_d in [("lecturas_medidores", df_lec, cols_lec), ("subestaciones", df_sub, cols_sub), ("telemetria_clima", df_cli, cols_cli)]:
        for canon, real_c in c_d.items():
            if real_c not in df_c.columns:
                continue
            s = df_c[real_c]
            ant = ANTECEDENTES_ENERGIA.get(canon, ("No documentado.", "predictora potencial", "No documentado", "P7-P9"))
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
    pd.DataFrame(inv_rows).to_csv(os.path.join(out_dir, "tablas", "inventario_variables_energia.csv"), index=False, encoding="utf-8-sig")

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
        if r["canon"].endswith("_id"):
            nat = "Identificadora"
        elif r["canon"] == "hora_idx":
            nat = "Temporal / índice horario"
        elif r["canon"] in ["zona"]:
            nat = "Categórica nominal"
        elif r["canon"] in ["anio_instalacion"]:
            nat = "Numérica discreta (año)"
        else:
            nat = "Numérica continua"
        nat_out.append(f"- {r['tabla']}.{r['variable']}: SQLite={r['sqlite_type']} -> Naturaleza={nat}.")
    doc.add_paragraph("\n".join(nat_out))

    doc.add_heading("6. Estadísticas descriptivas", level=1)
    doc.add_paragraph("Las estadísticas detalladas de variables numéricas y categóricas se exportaron a 'tablas/'.")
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
    t_opt = CONFIG["target_col_optional"].strip()
    if t_opt and t_opt in df_lec.columns:
        vc_t = df_lec[t_opt].value_counts(dropna=False).sort_index()
        doc.add_paragraph("\n".join([f"- Clase {k}: {int(v):,} ({(v/len(df_lec))*100:.2f}%)." for k, v in vc_t.items()]))
    else:
        doc.add_paragraph(
            "Antecedente de Fase 1 (E-17): la base no contiene una columna de etiqueta de estabilidad/sobrecarga confirmada "
            "por defecto; se documentó la propuesta por confirmar de corriente_a > 94.3 A como referencia de sobrecarga crítica "
            "sin crear etiquetas sintéticas ni alterar los datos."
        )

    doc.add_heading("8. Análisis de relaciones relevantes", level=1)
    doc.add_paragraph("Las correlaciones de Pearson y Spearman se guardaron en 'tablas/relaciones_energia.csv'. La correlación descriptiva no implica causalidad.")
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
    doc.add_heading("Pregunta 7. Anticipación de sobrecarga crítica", level=2)
    doc.add_paragraph(
        f"Se caracteriza temperatura_c, el subconjunto con temperatura > {CONFIG['temp_threshold_c']} °C y las zonas "
        "registradas en la base (incluyendo zonas industriales si aparecen identificadas como tales en zona), junto con "
        "variables eléctricas como corriente_a y voltaje_v, sin calcular métricas predictivas."
    )
    doc.add_heading("Pregunta 8. Dominancia física mediante PCA", level=2)
    doc.add_paragraph(
        "Se caracterizan voltaje_v, corriente_a, factor_potencia y temperatura_c, analizando sus escalas, dispersión y "
        "relaciones físicas documentadas (como la discrepancia observada entre consumo_kwh y V·I·FP en E-09), sin ejecutar PCA "
        "ni calcular loadings."
    )
    doc.add_heading("Pregunta 9. Vulnerabilidad de infraestructura", level=2)
    doc.add_paragraph(
        f"Se analiza anio_instalacion en subestaciones contrastando instalaciones anteriores a {CONFIG['infra_year_cutoff']} "
        "frente a las posteriores, junto con capacidad_mw y zona, sin calcular errores de clasificación."
    )

    doc.add_heading("11. Hallazgos principales", level=1)
    doc.add_paragraph("Se sintetizan los rangos observados, la recuperación de zona en lecturas tras E-14, los valores extremos conservados y las relaciones descriptivas entre variables operativas y climáticas.")

    doc.add_heading("12. Limitaciones encontradas", level=1)
    if log.limitations:
        doc.add_paragraph("\n".join([f"- [{x['categoria']}] {x['detalle']}" for x in log.limitations]))
    else:
        doc.add_paragraph("Se mantienen las limitaciones documentadas en Fase 1: ausencia de etiqueta confirmada de estabilidad/sobrecarga (E-17), fecha de origen de hora_idx pendiente de confirmar (E-16) y unidad de velocidad_viento no confirmada (E-18).")

    doc.add_heading("13. Consideraciones para el entrenamiento posterior", level=1)
    p3 = CONFIG["phase3_reference_params"]
    doc.add_paragraph(
        "Se documentan las escalas físicas distintas, relaciones no lineales, dependencias temporales de hora_idx y parámetros "
        f"de referencia para Fase 3 (Red Neuronal >={p3['red_neuronal']['epocas_minimas']} épocas; Regresión Logística "
        f"{p3['regresion_logistica']['max_iter_rango'][0]}-{p3['regresion_logistica']['max_iter_rango'][1]} iteraciones; "
        f"XGBoost {p3['xgboost']['n_estimators_techo'][0]}-{p3['xgboost']['n_estimators_techo'][1]} árboles, lr={p3['xgboost']['learning_rate']})."
    )

    doc.add_heading("14. Conclusiones", level=1)
    doc.add_paragraph("La caracterización de smart_grid_energy_clean.db entrega el diagnóstico exploratorio de variables físicas, climáticas y de infraestructura para la Fase 3 respetando estrictamente la integridad de los datos.")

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
        print(f"[AVISO] No se encontró '{db_path}'. Configura DB_ENERGIA_LIMPIA o colócalo en la ruta.")
        return

    schema = inspect_sqlite_schema(db_path, log)
    t_lec, cols_lec = resolve_table_and_columns("lecturas_medidores", schema, log)
    t_sub, cols_sub = resolve_table_and_columns("subestaciones", schema, log)
    t_cli, cols_cli = resolve_table_and_columns("telemetria_clima", schema, log)

    df_lec = load_table_ro(db_path, t_lec, list(cols_lec.values())) if t_lec else pd.DataFrame()
    df_sub = load_table_ro(db_path, t_sub, list(cols_sub.values())) if t_sub else pd.DataFrame()
    df_cli = load_table_ro(db_path, t_cli, list(cols_cli.values())) if t_cli else pd.DataFrame()

    miss_rows = []
    for t_lbl, df_c in [("lecturas_medidores", df_lec), ("subestaciones", df_sub), ("telemetria_clima", df_cli)]:
        if df_c.empty:
            continue
        for c in df_c.columns:
            nm = int(df_c[c].isna().sum())
            miss_rows.append({"tabla": t_lbl, "variable": c, "n_faltantes": nm, "pct_faltantes": round((nm / len(df_c)) * 100, 4)})
    missing_df = pd.DataFrame(miss_rows)
    missing_df.to_csv(os.path.join(tables_dir, "faltantes_energia.csv"), index=False, encoding="utf-8-sig")

    num_parts, cat_parts = [], []
    for t_lbl, df_c, c_m in [("lecturas_medidores", df_lec, cols_lec), ("subestaciones", df_sub, cols_sub), ("telemetria_clima", df_cli, cols_cli)]:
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
    num_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_numericos_energia.csv"), index=False, encoding="utf-8-sig")
    cat_stats_df.to_csv(os.path.join(tables_dir, "estadisticos_categoricos_energia.csv"), index=False, encoding="utf-8-sig")

    corr_rows = []
    for t_lbl, df_c, c_m in [("lecturas_medidores", df_lec, cols_lec), ("telemetria_clima", df_cli, cols_cli)]:
        if df_c.empty:
            continue
        nc = [v for k, v in c_m.items() if not k.endswith("_id") and v in df_c.columns and pd.api.types.is_numeric_dtype(df_c[v])]
        if len(nc) >= 2:
            sub_n = df_c[nc].apply(pd.to_numeric, errors="coerce")
            if len(sub_n) > CONFIG["sample_corr"]:
                sub_n = sub_n.sample(CONFIG["sample_corr"], random_state=42)
            for i in range(len(nc)):
                for j in range(i + 1, len(nc)):
                    pair = sub_n[[nc[i], nc[j]]].dropna()
                    if len(pair) > 2:
                        corr_rows.append({
                            "tabla": t_lbl,
                            "var_1": f"{t_lbl}.{nc[i]}",
                            "var_2": f"{t_lbl}.{nc[j]}",
                            "pearson_r": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")),
                            "spearman_r": float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")),
                            "n_pares": int(len(pair)),
                        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(os.path.join(tables_dir, "relaciones_energia.csv"), index=False, encoding="utf-8-sig")

    plot_specs = generate_energy_plots(df_lec, df_sub, df_cli, cols_lec, cols_sub, cols_cli, plots_dir)
    out_docx = os.path.join(out_dir, "Caracterizacion_Estabilidad_Electrica.docx")
    build_energy_report(
        out_docx, out_dir, schema, df_lec, df_sub, df_cli,
        cols_lec, cols_sub, cols_cli, num_stats_df, cat_stats_df,
        missing_df, corr_df, plot_specs, log
    )
    log.save(out_dir)
    print(f"[OK] Caracterización de Estabilidad Eléctrica finalizada en: {out_dir}")


if __name__ == "__main__":
    main()