
import os
import sqlite3
import datetime
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches


# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS
# ==============================================================================

INPUT_DB = os.environ.get(
    "INPUT_DB_FRAUDE", "fintech_fraud.db"
)

OUTPUT_DB = os.environ.get(
    "OUTPUT_DB_FRAUDE", "fintech_fraud_clean.db"
)

AUDIT_CSV = os.environ.get(
    "AUDIT_CSV_FRAUDE", "auditoria_limpieza_fraude.csv"
)

REPORT_DOCX = os.environ.get(
    "REPORT_DOCX_FRAUDE", "Reporte_Limpieza_Fraude.docx"
)

PLOTS_DIR = os.environ.get(
    "PLOTS_DIR_FRAUDE", "Graficas_Fraude"
)

SENTINEL_CODES = [-999.0, 999999.9, -50.0]

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


# ==============================================================================
# 2. UTILIDADES DE AUDITORÍA
# ==============================================================================

class AuditLogger:

    def __init__(self, db_name: str):
        self.db_name = db_name
        self.records = []

    def log_batch(
        self,
        tabla,
        variable,
        ids_series,
        orig_series,
        res_series,
        tipo_operacion,
        motivo,
        decision_id
    ):

        if len(ids_series) == 0:
            return

        df_tmp = pd.DataFrame({
            "base_datos": self.db_name,
            "tabla": tabla,
            "variable": variable,
            "identificador_registro": ids_series.astype(str).values,
            "valor_original": orig_series.astype(str).values,
            "valor_resultante": res_series.astype(str).values,
            "tipo_operacion": tipo_operacion,
            "motivo": motivo,
            "decision_id": decision_id
        })

        self.records.append(df_tmp)

    def save_csv(self, path):

        cols = [
            "base_datos",
            "tabla",
            "variable",
            "identificador_registro",
            "valor_original",
            "valor_resultante",
            "tipo_operacion",
            "motivo",
            "decision_id"
        ]

        if self.records:
            df_all = pd.concat(self.records, ignore_index=True)
        else:
            df_all = pd.DataFrame(columns=cols)

        df_all.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )

        return df_all


# ==============================================================================
# 3. UTILIDADES ESTADÍSTICAS
# ==============================================================================

def get_numeric_stats(series: pd.Series) -> dict:

    s = pd.to_numeric(
        series,
        errors="coerce"
    ).dropna()

    if s.empty:
        return {
            "n": 0,
            "min": np.nan,
            "q1": np.nan,
            "mediana": np.nan,
            "media": np.nan,
            "q3": np.nan,
            "max": np.nan
        }

    return {
        "n": int(len(s)),
        "min": float(s.min()),
        "q1": float(s.quantile(0.25)),
        "mediana": float(s.median()),
        "media": float(s.mean()),
        "q3": float(s.quantile(0.75)),
        "max": float(s.max())
    }


def format_stat(value):

    if pd.isna(value):
        return "N/D"

    return f"{value:,.2f}"


# ==============================================================================
# 4. GRÁFICAS COMPARATIVAS
# ==============================================================================

def plot_num_before_after(
    s_before,
    s_after,
    var_name,
    table_name,
    out_path,
    sample_max=250000
):

    sb = pd.to_numeric(
        s_before,
        errors="coerce"
    ).dropna()

    sa = pd.to_numeric(
        s_after,
        errors="coerce"
    ).dropna()

    # Evitar errores cuando no hay datos numéricos
    if sb.empty and sa.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(
            0.5, 0.5,
            "No existen datos numéricos disponibles",
            ha="center",
            va="center"
        )
        ax.set_title(f"{table_name}.{var_name}")
        ax.axis("off")
        plt.savefig(out_path)
        plt.close(fig)
        return

    if len(sb) > sample_max:
        sb = sb.sample(sample_max, random_state=42)

    if len(sa) > sample_max:
        sa = sa.sample(sample_max, random_state=42)

    values = []

    if not sb.empty:
        values.extend([sb.min(), sb.max()])

    if not sa.empty:
        values.extend([sa.min(), sa.max()])

    vmin = min(values)
    vmax = max(values)

    if vmin == vmax:
        vmax += 1.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    fig.suptitle(
        f"{table_name}.{var_name} — Comparativa Antes vs Después",
        fontsize=13,
        fontweight="bold"
    )

    if not sb.empty:

        axes[0, 0].hist(
            sb,
            bins=40,
            range=(vmin, vmax),
            color="#c0392b",
            alpha=0.85,
            edgecolor="white"
        )

        axes[1, 0].boxplot(
            sb,
            vert=False,
            showfliers=True,
            patch_artist=True,
            boxprops=dict(facecolor="#e6b0aa")
        )

        axes[1, 0].set_xlim(
            vmin - 0.03 * (vmax - vmin),
            vmax + 0.03 * (vmax - vmin)
        )

    else:
        axes[0, 0].text(0.5, 0.5, "Sin datos", ha="center")
        axes[1, 0].text(0.5, 0.5, "Sin datos", ha="center")

    if not sa.empty:

        axes[0, 1].hist(
            sa,
            bins=40,
            range=(vmin, vmax),
            color="#2980b9",
            alpha=0.85,
            edgecolor="white"
        )

        axes[1, 1].hist(
            sa,
            bins=40,
            color="#27ae60",
            alpha=0.85,
            edgecolor="white"
        )

    else:
        axes[0, 1].text(0.5, 0.5, "Sin datos", ha="center")
        axes[1, 1].text(0.5, 0.5, "Sin datos", ha="center")

    axes[0, 0].set_title("Histograma ANTES")
    axes[0, 1].set_title("Histograma DESPUÉS (misma escala)")
    axes[1, 0].set_title("Boxplot ANTES")
    axes[1, 1].set_title("Histograma DESPUÉS")

    axes[0, 0].set_ylabel("Frecuencia")
    axes[1, 0].set_xlabel(var_name)
    axes[1, 1].set_xlabel(var_name)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_cat_before_after(
    s_before,
    s_after,
    var_name,
    table_name,
    out_path
):

    vc_b = s_before.fillna("[NULO]").value_counts()
    vc_a = s_after.fillna("[NULO]").value_counts()

    ymax = max(
        vc_b.max() if not vc_b.empty else 0,
        vc_a.max() if not vc_a.empty else 0
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    fig.suptitle(
        f"Frecuencias Categóricas: {table_name}.{var_name}",
        fontsize=12,
        fontweight="bold"
    )

    if not vc_b.empty:
        axes[0].bar(
            vc_b.index.astype(str),
            vc_b.values,
            color="#c0392b",
            alpha=0.85
        )
    else:
        axes[0].text(0.5, 0.5, "Sin datos", ha="center")

    if not vc_a.empty:
        axes[1].bar(
            vc_a.index.astype(str),
            vc_a.values,
            color="#27ae60",
            alpha=0.85
        )
    else:
        axes[1].text(0.5, 0.5, "Sin datos", ha="center")

    axes[0].set_title("ANTES")
    axes[1].set_title("DESPUÉS (normalizado)")

    if ymax > 0:
        axes[0].set_ylim(0, ymax * 1.12)
        axes[1].set_ylim(0, ymax * 1.12)

    axes[0].tick_params(axis="x", rotation=40)
    axes[1].tick_params(axis="x", rotation=40)

    axes[0].set_ylabel("Registros")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_nulls_comparison(
    nulls_before,
    nulls_after,
    table_name,
    out_path
):

    cols = list(nulls_before.keys())

    b_vals = [nulls_before[c] for c in cols]
    a_vals = [nulls_after.get(c, 0) for c in cols]

    x = np.arange(len(cols))
    w = 0.38

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.bar(
        x - w / 2,
        b_vals,
        w,
        label="Antes",
        color="#7f8c8d"
    )

    ax.bar(
        x + w / 2,
        a_vals,
        w,
        label="Después",
        color="#2980b9"
    )

    ax.set_title(
        f"Comparación de Valores Nulos — {table_name}",
        fontweight="bold"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_ylabel("Cantidad de Nulos")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_rows_and_target(
    summary_tables,
    target_b,
    target_a,
    out_rows,
    out_target
):

    # Gráfica de registros por tabla

    tables = list(summary_tables.keys())

    rb = [
        summary_tables[t]["rows_before"]
        for t in tables
    ]

    ra = [
        summary_tables[t]["rows_after"]
        for t in tables
    ]

    x = np.arange(len(tables))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.bar(
        x - w / 2,
        rb,
        w,
        label="Antes",
        color="#8e44ad"
    )

    ax.bar(
        x + w / 2,
        ra,
        w,
        label="Después",
        color="#16a085"
    )

    ax.set_title(
        "Registros por Tabla (Eliminación de Duplicados Exactos)",
        fontweight="bold"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tables)
    ax.set_ylabel("Filas")
    ax.legend()

    for i in range(len(tables)):
        ax.text(
            x[i] - w / 2,
            rb[i],
            f"{rb[i]:,}",
            ha="center",
            va="bottom",
            fontsize=8
        )

        ax.text(
            x[i] + w / 2,
            ra[i],
            f"{ra[i]:,}",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.tight_layout()
    plt.savefig(out_rows)
    plt.close(fig)

    # Gráfica de variable objetivo is_fraud

    vcb = target_b.value_counts().sort_index()
    vca = target_a.value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    fig.suptitle(
        "Variable Objetivo (transacciones.is_fraud)",
        fontweight="bold"
    )

    if vcb.sum() > 0:

        pb = (vcb / vcb.sum()) * 100

        axes[0].bar(
            vcb.index.astype(str),
            pb.values,
            color="#34495e"
        )

        axes[0].set_title("ANTES (%)")
        axes[0].set_ylim(0, 105)
        axes[0].set_ylabel("Porcentaje (%)")

        for i, v in enumerate(pb.values):
            axes[0].text(
                i,
                v + 2,
                f"{v:.2f}%\n({vcb.values[i]:,})",
                ha="center",
                fontsize=8
            )

    else:
        axes[0].text(0.5, 0.5, "Sin datos", ha="center")

    if vca.sum() > 0:

        pa = (vca / vca.sum()) * 100

        axes[1].bar(
            vca.index.astype(str),
            pa.values,
            color="#2c3e50"
        )

        axes[1].set_title("DESPUÉS (%)")
        axes[1].set_ylim(0, 105)

        for i, v in enumerate(pa.values):
            axes[1].text(
                i,
                v + 2,
                f"{v:.2f}%\n({vca.values[i]:,})",
                ha="center",
                fontsize=8
            )

    else:
        axes[1].text(0.5, 0.5, "Sin datos", ha="center")

    plt.tight_layout()
    plt.savefig(out_target)
    plt.close(fig)


# ==============================================================================
# 5. EJECUCIÓN PRINCIPAL DE LIMPIEZA
# ==============================================================================

def main():

    if not os.path.exists(INPUT_DB):
        raise FileNotFoundError(
            f"No se encontró la base de datos original: {INPUT_DB}"
        )

    os.makedirs(PLOTS_DIR, exist_ok=True)

    audit = AuditLogger(INPUT_DB)

    print("\n==========================================")
    print(" INICIANDO LIMPIEZA DE DATOS FINTECH")
    print("==========================================\n")

    # --------------------------------------------------------------------------
    # LECTURA DE LA BASE ORIGINAL EN MODO SOLO LECTURA
    # --------------------------------------------------------------------------

    uri_orig = (
        f"file:{os.path.abspath(INPUT_DB)}?mode=ro"
    )

    conn_orig = sqlite3.connect(
        uri_orig,
        uri=True
    )

    try:

        df_clientes_orig = pd.read_sql_query(
            "SELECT * FROM clientes",
            conn_orig
        )

        df_comercios_orig = pd.read_sql_query(
            "SELECT * FROM comercios",
            conn_orig
        )

        df_tx_orig = pd.read_sql_query(
            "SELECT * FROM transacciones",
            conn_orig
        )

    finally:
        conn_orig.close()

    # Verificación de columnas necesarias

    required_columns = {
        "clientes": [
            "client_id",
            "ingreso_anual",
            "score_buro",
            "segmento"
        ],
        "comercios": [
            "merchant_id",
            "riesgo_historico",
            "categoria_mcc",
            "pais"
        ],
        "transacciones": [
            "tx_id",
            "client_id",
            "merchant_id",
            "monto",
            "timestamp",
            "moneda",
            "dispositivo",
            "is_fraud",
            "intentos_pin"
        ]
    }

    dataframes = {
        "clientes": df_clientes_orig,
        "comercios": df_comercios_orig,
        "transacciones": df_tx_orig
    }

    for table, columns in required_columns.items():

        missing = [
            col for col in columns
            if col not in dataframes[table].columns
        ]

        if missing:
            raise ValueError(
                f"Faltan columnas en {table}: {missing}"
            )

    # Copias de trabajo

    clientes = df_clientes_orig.copy()
    comercios = df_comercios_orig.copy()
    tx = df_tx_orig.copy()

    # --------------------------------------------------------------------------
    # MÉTRICAS INICIALES
    # --------------------------------------------------------------------------

    summary_tables = {
        "clientes": {
            "rows_before": len(clientes),
            "cols_before": clientes.shape[1]
        },
        "comercios": {
            "rows_before": len(comercios),
            "cols_before": comercios.shape[1]
        },
        "transacciones": {
            "rows_before": len(tx),
            "cols_before": tx.shape[1]
        }
    }

    nulls_before = {
        "clientes": clientes.isna().sum().to_dict(),
        "comercios": comercios.isna().sum().to_dict(),
        "transacciones": tx.isna().sum().to_dict()
    }

    stats_before = {
        "clientes.ingreso_anual":
            get_numeric_stats(clientes["ingreso_anual"]),

        "clientes.score_buro":
            get_numeric_stats(clientes["score_buro"]),

        "comercios.riesgo_historico":
            get_numeric_stats(comercios["riesgo_historico"]),

        "transacciones.monto":
            get_numeric_stats(tx["monto"])
    }

    # --------------------------------------------------------------------------
    # 1. ELIMINACIÓN DE DUPLICADOS EXACTOS (F-10, F-11, F-12)
    # --------------------------------------------------------------------------

    # F-10: clientes

    dup_cli_mask = clientes.duplicated(keep="first")

    if dup_cli_mask.any():

        audit.log_batch(
            "clientes",
            "FILA_COMPLETA",
            clientes.loc[dup_cli_mask, "client_id"],
            pd.Series(
                ["FILA_DUPLICADA"] * dup_cli_mask.sum()
            ),
            pd.Series(
                ["ELIMINADA"] * dup_cli_mask.sum()
            ),
            "ELIMINACION_DUPLICADO_EXACTO",
            "Copia exacta en tabla clientes",
            "F-10"
        )

        clientes = clientes.loc[
            ~dup_cli_mask
        ].reset_index(drop=True)

    # F-11: comercios

    dup_com_mask = comercios.duplicated(keep="first")

    if dup_com_mask.any():

        audit.log_batch(
            "comercios",
            "FILA_COMPLETA",
            comercios.loc[dup_com_mask, "merchant_id"],
            pd.Series(
                ["FILA_DUPLICADA"] * dup_com_mask.sum()
            ),
            pd.Series(
                ["ELIMINADA"] * dup_com_mask.sum()
            ),
            "ELIMINACION_DUPLICADO_EXACTO",
            "Copia exacta en tabla comercios",
            "F-11"
        )

        comercios = comercios.loc[
            ~dup_com_mask
        ].reset_index(drop=True)

    # F-12: transacciones

    dup_tx_mask = tx.duplicated(keep="first")

    if dup_tx_mask.any():

        audit.log_batch(
            "transacciones",
            "FILA_COMPLETA",
            tx.loc[dup_tx_mask, "tx_id"],
            pd.Series(
                ["FILA_DUPLICADA"] * dup_tx_mask.sum()
            ),
            pd.Series(
                ["ELIMINADA"] * dup_tx_mask.sum()
            ),
            "ELIMINACION_DUPLICADO_EXACTO",
            "Copia exacta en tabla transacciones",
            "F-12"
        )

        tx = tx.loc[
            ~dup_tx_mask
        ].reset_index(drop=True)

    print("[OK] Eliminación de duplicados completada.")

    # --------------------------------------------------------------------------
    # 2. CÓDIGOS CENTINELA -> NULO + COLUMNA INDICADORA
    # --------------------------------------------------------------------------

    def clean_sentinel(
        df,
        table,
        col,
        id_col,
        decision_id,
        motivo
    ):

        ind_col = f"{col}_es_codigo_faltante"

        # Identificar códigos centinela

        numeric_values = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        mask = numeric_values.isin(SENTINEL_CODES)

        # Crear indicador binario

        df[ind_col] = mask.astype(int)

        if mask.any():

            audit.log_batch(
                table,
                col,
                df.loc[mask, id_col],
                df.loc[mask, col],
                pd.Series(
                    ["NULL"] * mask.sum()
                ),
                "TRANSFORMAR_CODIGO_A_NULO",
                motivo,
                decision_id
            )

            df.loc[mask, col] = np.nan

    # F-03: clientes.score_buro

    clean_sentinel(
        clientes,
        "clientes",
        "score_buro",
        "client_id",
        "F-03",
        "Códigos centinela fuera de escala de score"
    )

    # F-05: clientes.ingreso_anual

    clean_sentinel(
        clientes,
        "clientes",
        "ingreso_anual",
        "client_id",
        "F-05",
        "Códigos centinela convertidos a nulo"
    )

    # F-07: comercios.riesgo_historico

    clean_sentinel(
        comercios,
        "comercios",
        "riesgo_historico",
        "merchant_id",
        "F-07",
        "Códigos centinela fuera de rango [0, 1]"
    )

    # F-01 / F-15: transacciones.monto

    clean_sentinel(
        tx,
        "transacciones",
        "monto",
        "tx_id",
        "F-01 / F-15",
        "Códigos centinela convertidos a nulo"
    )

    print("[OK] Limpieza de códigos centinela completada.")

    # --------------------------------------------------------------------------
    # 3. NORMALIZACIÓN CATEGÓRICA (F-13)
    # --------------------------------------------------------------------------

    def normalize_text(
        df,
        table,
        col,
        id_col
    ):

        not_null = df[col].notna()

        cleaned = (
            df.loc[not_null, col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        changed = pd.Series(
            False,
            index=df.index
        )

        changed.loc[not_null] = (
            df.loc[not_null, col].astype(str) != cleaned
        )

        if changed.any():

            audit.log_batch(
                table,
                col,
                df.loc[changed, id_col],
                df.loc[changed, col],
                cleaned.loc[changed],
                "NORMALIZAR_TEXTO_STRIP_LOWER",
                "Eliminación de espacios y unificación a minúsculas",
                "F-13"
            )

        df.loc[not_null, col] = cleaned

    normalize_text(
        clientes,
        "clientes",
        "segmento",
        "client_id"
    )

    normalize_text(
        comercios,
        "comercios",
        "categoria_mcc",
        "merchant_id"
    )

    normalize_text(
        comercios,
        "comercios",
        "pais",
        "merchant_id"
    )

    normalize_text(
        tx,
        "transacciones",
        "moneda",
        "tx_id"
    )

    normalize_text(
        tx,
        "transacciones",
        "dispositivo",
        "tx_id"
    )

    print("[OK] Normalización categórica completada.")

    # --------------------------------------------------------------------------
    # 4. CONVERSIÓN DE TIMESTAMP CONSERVANDO COLUMNA ORIGINAL (F-19)
    # --------------------------------------------------------------------------

    print("[INFO] Procesando fechas y horas...")

    # Admitir formatos ISO 8601 con T o con espacio.
    # También se admiten formatos mixtos dentro de la columna.

    timestamp_clean = (
        tx["timestamp"]
        .astype("string")
        .str.strip()
    )

    dt_parsed = pd.to_datetime(
        timestamp_clean,
        format="mixed",
        errors="coerce"
    )

    # Identificar fechas que no pudieron convertirse

    invalid_dates = (
        dt_parsed.isna()
        & tx["timestamp"].notna()
    )

    if invalid_dates.any():

        print(
            f"[ADVERTENCIA] Se encontraron "
            f"{invalid_dates.sum()} timestamps inválidos."
        )

        audit.log_batch(
            "transacciones",
            "timestamp",
            tx.loc[invalid_dates, "tx_id"],
            tx.loc[invalid_dates, "timestamp"],
            pd.Series(
                ["SIN_CONVERSION"] * invalid_dates.sum()
            ),
            "FECHA_INVALIDA",
            "El valor no pudo convertirse a formato fecha-hora",
            "F-19"
        )

    # Crear la columna derivada.
    # La columna original timestamp permanece intacta.

    tx["timestamp_dt"] = dt_parsed.dt.strftime(
        "%Y-%m-%dT%H:%M:%S"
    )

    # Registrar las conversiones correctas

    converted = dt_parsed.notna()

    if converted.any():

        audit.log_batch(
            "transacciones",
            "timestamp -> timestamp_dt",
            tx.loc[converted, "tx_id"],
            tx.loc[converted, "timestamp"],
            tx.loc[converted, "timestamp_dt"],
            "DERIVAR_FECHA_HORA",
            "Conversión a ISO 8601 conservando timestamp original",
            "F-19"
        )

    print(
        f"[OK] Timestamps convertidos: {converted.sum():,}"
    )

    print(
        f"[INFO] Timestamps inválidos: {invalid_dates.sum():,}"
    )

    # --------------------------------------------------------------------------
    # 5. VALIDACIÓN DE INTEGRIDAD REFERENCIAL
    # --------------------------------------------------------------------------

    # Excluir identificadores nulos de la comparación

    clientes_ids = set(
        clientes["client_id"].dropna().unique()
    )

    comercios_ids = set(
        comercios["merchant_id"].dropna().unique()
    )

    tx_clientes_ids = set(
        tx["client_id"].dropna().unique()
    )

    tx_comercios_ids = set(
        tx["merchant_id"].dropna().unique()
    )

    orphans_cli = tx_clientes_ids - clientes_ids

    orphans_com = tx_comercios_ids - comercios_ids

    if orphans_cli or orphans_com:

        raise RuntimeError(
            "Violación de integridad referencial detectada: "
            f"clientes huérfanos={len(orphans_cli)}, "
            f"comercios huérfanos={len(orphans_com)}"
        )

    print("[OK] Integridad referencial validada.")

    # --------------------------------------------------------------------------
    # 6. ESCRITURA TRANSACCIONAL DE LA BASE LIMPIA
    # --------------------------------------------------------------------------

    tmp_db = OUTPUT_DB + ".tmp"

    if os.path.exists(tmp_db):
        os.remove(tmp_db)

    conn_out = sqlite3.connect(tmp_db)

    try:

        conn_out.execute("BEGIN TRANSACTION;")

        clientes.to_sql(
            "clientes",
            conn_out,
            if_exists="replace",
            index=False
        )

        comercios.to_sql(
            "comercios",
            conn_out,
            if_exists="replace",
            index=False
        )

        tx.to_sql(
            "transacciones",
            conn_out,
            if_exists="replace",
            index=False
        )

        conn_out.commit()

    except Exception:

        conn_out.rollback()
        conn_out.close()

        if os.path.exists(tmp_db):
            os.remove(tmp_db)

        raise

    finally:

        try:
            conn_out.close()
        except Exception:
            pass

    os.replace(tmp_db, OUTPUT_DB)

    print(f"[OK] Base limpia guardada: {OUTPUT_DB}")

    # --------------------------------------------------------------------------
    # 7. GUARDAR AUDITORÍA
    # --------------------------------------------------------------------------

    df_audit = audit.save_csv(AUDIT_CSV)

    print(f"[OK] Auditoría guardada: {AUDIT_CSV}")

    # --------------------------------------------------------------------------
    # 8. MÉTRICAS POST-LIMPIEZA
    # --------------------------------------------------------------------------

    for t_name, df_curr in [
        ("clientes", clientes),
        ("comercios", comercios),
        ("transacciones", tx)
    ]:

        summary_tables[t_name]["rows_after"] = len(df_curr)

        summary_tables[t_name]["cols_after"] = df_curr.shape[1]

    nulls_after = {
        "clientes": clientes.isna().sum().to_dict(),
        "comercios": comercios.isna().sum().to_dict(),
        "transacciones": tx.isna().sum().to_dict()
    }

    stats_after = {
        "clientes.ingreso_anual":
            get_numeric_stats(clientes["ingreso_anual"]),

        "clientes.score_buro":
            get_numeric_stats(clientes["score_buro"]),

        "comercios.riesgo_historico":
            get_numeric_stats(comercios["riesgo_historico"]),

        "transacciones.monto":
            get_numeric_stats(tx["monto"])
    }

    # --------------------------------------------------------------------------
    # 9. GENERACIÓN DE GRÁFICAS
    # --------------------------------------------------------------------------

    plots = {}

    plots["filas"] = os.path.join(
        PLOTS_DIR,
        "01_filas_por_tabla.png"
    )

    plots["target"] = os.path.join(
        PLOTS_DIR,
        "02_distribucion_is_fraud.png"
    )

    plot_rows_and_target(
        summary_tables,
        df_tx_orig["is_fraud"],
        tx["is_fraud"],
        plots["filas"],
        plots["target"]
    )

    # Gráficas de valores nulos

    for t_name in [
        "clientes",
        "comercios",
        "transacciones"
    ]:

        p = os.path.join(
            PLOTS_DIR,
            f"03_nulos_{t_name}.png"
        )

        plots[f"nulos_{t_name}"] = p

        plot_nulls_comparison(
            nulls_before[t_name],
            nulls_after[t_name],
            t_name,
            p
        )

    # Gráficas numéricas

    num_pairs = [
        (
            "clientes",
            "ingreso_anual",
            df_clientes_orig["ingreso_anual"],
            clientes["ingreso_anual"]
        ),
        (
            "clientes",
            "score_buro",
            df_clientes_orig["score_buro"],
            clientes["score_buro"]
        ),
        (
            "comercios",
            "riesgo_historico",
            df_comercios_orig["riesgo_historico"],
            comercios["riesgo_historico"]
        ),
        (
            "transacciones",
            "monto",
            df_tx_orig["monto"],
            tx["monto"]
        )
    ]

    for tbl, col, sb, sa in num_pairs:

        p = os.path.join(
            PLOTS_DIR,
            f"04_dist_{tbl}_{col}.png"
        )

        plots[f"num_{tbl}_{col}"] = p

        plot_num_before_after(
            sb,
            sa,
            col,
            tbl,
            p
        )

    # Gráficas categóricas

    cat_pairs = [
        (
            "clientes",
            "segmento",
            df_clientes_orig["segmento"],
            clientes["segmento"]
        ),
        (
            "comercios",
            "categoria_mcc",
            df_comercios_orig["categoria_mcc"],
            comercios["categoria_mcc"]
        ),
        (
            "comercios",
            "pais",
            df_comercios_orig["pais"],
            comercios["pais"]
        ),
        (
            "transacciones",
            "moneda",
            df_tx_orig["moneda"],
            tx["moneda"]
        ),
        (
            "transacciones",
            "dispositivo",
            df_tx_orig["dispositivo"],
            tx["dispositivo"]
        )
    ]

    for tbl, col, sb, sa in cat_pairs:

        p = os.path.join(
            PLOTS_DIR,
            f"05_cat_{tbl}_{col}.png"
        )

        plots[f"cat_{tbl}_{col}"] = p

        plot_cat_before_after(
            sb,
            sa,
            col,
            tbl,
            p
        )

    print("[OK] Gráficas generadas.")

    # --------------------------------------------------------------------------
    # 10. GENERACIÓN DEL REPORTE WORD
    # --------------------------------------------------------------------------

    doc = Document()

    doc.add_heading(
        "Reporte de Limpieza de Datos — Base de Fraude Financiero (fintech_fraud.db)",
        level=0
    )

    doc.add_paragraph(
        f"Fecha de ejecución: "
        f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # SECCIÓN 1

    doc.add_heading(
        "1. Objetivo de la limpieza",
        level=1
    )

    doc.add_paragraph(
        "Ejecutar exclusivamente las acciones de limpieza autorizadas "
        "(F-01 a F-21) sobre fintech_fraud.db, preservando intacta la "
        "base original, manteniendo la integridad referencial entre "
        "clientes, comercios y transacciones, y conservando sin "
        "alteración artificial la distribución de la variable objetivo is_fraud."
    )

    # SECCIÓN 2

    doc.add_heading(
        "2. Descripción de la base de datos",
        level=1
    )

    doc.add_paragraph(
        "La base fintech_fraud.db contiene tres tablas relacionales: "
        "clientes (demografía, ingreso anual y score de buró), "
        "comercios (categoría MCC, país y riesgo histórico) y "
        "transacciones (operaciones financieras vinculadas mediante "
        "client_id y merchant_id, con monto, moneda, dispositivo, "
        "intentos de PIN y etiqueta binaria is_fraud)."
    )

    # SECCIÓN 3

    doc.add_heading(
        "3. Decisiones autorizadas",
        level=1
    )

    decisiones = [
        "F-01 / F-15: Transformar códigos -999, 999999.9 y -50 en transacciones.monto a nulo con columna indicadora; conservar moneda sin conversión.",

        "F-02: Conservar montos altos mayores a 2,791 (hasta 438,598.47) sin recortar.",

        "F-03 / F-04: Transformar códigos centinela en clientes.score_buro a nulo con indicador; conservar puntajes válidos hasta 850.",

        "F-05 / F-06: Transformar códigos centinela en clientes.ingreso_anual a nulo con indicador; conservar ingresos altos reales.",

        "F-07 / F-08 / F-09: Transformar códigos centinela en comercios.riesgo_historico a nulo con indicador; conservar valores altos <= 1.",

        "F-10 / F-11 / F-12: Eliminar filas completamente duplicadas en clientes, comercios y transacciones.",

        "F-13: Eliminar espacios laterales y convertir a minúsculas segmento, categoria_mcc, pais, moneda y dispositivo.",

        "F-14: Conservar nulos estructurales sin imputación.",

        "F-16 / F-17 / F-18: Conservar intentos_pin e is_fraud sin modificar ni balancear clases.",

        "F-19: Derivar timestamp_dt en formato fecha-hora conservando timestamp original.",

        "F-20 / F-21: Conservar edades, antigüedades y los clientes sin transacciones."
    ]

    for d in decisiones:
        doc.add_paragraph(
            d,
            style="List Bullet"
        )

    # SECCIÓN 4

    doc.add_heading(
        "4. Procedimientos aplicados",
        level=1
    )

    procedimientos = [
        "Lectura de fintech_fraud.db en modo solo lectura (URI mode=ro).",

        "Deduplicación exacta fila por fila en clientes, comercios y transacciones.",

        "Creación de indicadores binarios (*_es_codigo_faltante) y reemplazo por NULL de los códigos centinela.",

        "Normalización de cadenas de texto mediante strip y lower, respetando valores nulos.",

        "Conversión de timestamp a formato ISO 8601 mediante timestamp_dt, conservando la columna original.",

        "Verificación de llaves foráneas y escritura transaccional de la base limpia."
    ]

    for p in procedimientos:
        doc.add_paragraph(
            p,
            style="List Number"
        )

    # SECCIÓN 5

    doc.add_heading(
        "5. Registros y variables afectados",
        level=1
    )

    t_res = doc.add_table(
        rows=1,
        cols=5
    )

    t_res.style = "Table Grid"

    hdr = t_res.rows[0].cells

    headers = [
        "Tabla",
        "Filas Antes",
        "Filas Después",
        "Cols Antes",
        "Cols Después"
    ]

    for i, h in enumerate(headers):
        hdr[i].text = h

    for t_name, info in summary_tables.items():

        row = t_res.add_row().cells

        row[0].text = t_name
        row[1].text = f"{info['rows_before']:,}"
        row[2].text = f"{info['rows_after']:,}"
        row[3].text = str(info["cols_before"])
        row[4].text = str(info["cols_after"])

    doc.add_paragraph(
        f"Total de eventos registrados en la bitácora "
        f"de auditoría ({AUDIT_CSV}): {len(df_audit):,}."
    )

    # SECCIÓN 6

    doc.add_heading(
        "6. Comparaciones estadísticas antes/después",
        level=1
    )

    t_st = doc.add_table(
        rows=1,
        cols=7
    )

    t_st.style = "Table Grid"

    headers = [
        "Variable",
        "Mín Antes / Después",
        "Mediana Antes / Después",
        "Media Antes / Después",
        "Máx Antes / Después",
        "N Válidos Antes",
        "N Válidos Después"
    ]

    for i, h in enumerate(headers):
        t_st.rows[0].cells[i].text = h

    for k in stats_before:

        sb = stats_before[k]
        sa = stats_after[k]

        r = t_st.add_row().cells

        r[0].text = k

        r[1].text = (
            f"{format_stat(sb['min'])} / "
            f"{format_stat(sa['min'])}"
        )

        r[2].text = (
            f"{format_stat(sb['mediana'])} / "
            f"{format_stat(sa['mediana'])}"
        )

        r[3].text = (
            f"{format_stat(sb['media'])} / "
            f"{format_stat(sa['media'])}"
        )

        r[4].text = (
            f"{format_stat(sb['max'])} / "
            f"{format_stat(sa['max'])}"
        )

        r[5].text = f"{sb['n']:,}"
        r[6].text = f"{sa['n']:,}"

    # SECCIÓN 7

    doc.add_heading(
        "7. Gráficas comparativas antes y después",
        level=1
    )

    for key, img_path in plots.items():

        if os.path.exists(img_path):

            doc.add_paragraph(
                key.replace("_", " ").capitalize()
            )

            doc.add_picture(
                img_path,
                width=Inches(6.2)
            )

    # SECCIÓN 8

    doc.add_heading(
        "8. Problemas que permanecieron sin modificar (documentados)",
        level=1
    )

    no_mod = [
        "Valores nulos aleatorios en las variables identificadas (F-14): conservados como NULL sin imputación.",

        "Montos extremos superiores reales (> 2,791, hasta 438,598.47) (F-02): conservados sin recorte.",

        "Registros con 4 intentos de PIN (21,457 filas) (F-16): conservados por reflejar posibles fallos reales de autenticación.",

        "Diferentes monedas sin conversión cambiaria (F-15): conservadas en su moneda original.",

        "Clientes con antigüedad mayor a (edad - 18) * 12 (F-20) y clientes sin transacciones (F-21): conservados.",

        "Fechas inválidas, cuando existan (F-19): identificadas en la auditoría y representadas como NULL en timestamp_dt, sin modificar timestamp."
    ]

    for item in no_mod:
        doc.add_paragraph(
            item,
            style="List Bullet"
        )

    # SECCIÓN 9

    doc.add_heading(
        "9. Validaciones de integridad",
        level=1
    )

    fraud_b = (
        df_tx_orig["is_fraud"].mean() * 100
        if not df_tx_orig["is_fraud"].empty
        else np.nan
    )

    fraud_a = (
        tx["is_fraud"].mean() * 100
        if not tx["is_fraud"].empty
        else np.nan
    )

    validaciones = [
        f"Huérfanos de client_id en transacciones: {len(orphans_cli)}.",

        f"Huérfanos de merchant_id en transacciones: {len(orphans_com)}.",

        "Duplicados exactos restantes: "
        f"{clientes.duplicated().sum()} en clientes, "
        f"{comercios.duplicated().sum()} en comercios y "
        f"{tx.duplicated().sum()} en transacciones.",

        f"Proporción de clase positiva (is_fraud = 1): "
        f"{format_stat(fraud_b)}% antes vs "
        f"{format_stat(fraud_a)}% después.",

        "Base de datos original leída en modo solo lectura y conservada."
    ]

    for v in validaciones:
        doc.add_paragraph(
            v,
            style="List Bullet"
        )

    # SECCIÓN 10

    doc.add_heading(
        "10. Conclusiones sobre la calidad final de los datos",
        level=1
    )

    doc.add_paragraph(
        "La base fintech_fraud_clean.db elimina la distorsión provocada "
        "por los códigos centinela (-999, 999999.9 y -50), unifica "
        "las categorías textuales duplicadas por formato y suprime "
        "los registros exactamente repetidos sin alterar la prevalencia "
        "real del fraude ni perder señales críticas de alto monto o "
        "intentos de PIN. También se incorpora una columna derivada "
        "para las fechas, manteniendo intacta la información original."
    )

    # Guardar documento

    doc.save(REPORT_DOCX)

    print("\n==========================================")
    print(" PROCESO DE LIMPIEZA COMPLETADO")
    print("==========================================")

    print(f"[OK] Base limpia: {OUTPUT_DB}")
    print(f"[OK] Auditoría: {AUDIT_CSV}")
    print(f"[OK] Reporte Word: {REPORT_DOCX}")
    print(f"[OK] Gráficas: {PLOTS_DIR}")
    print(f"[OK] Eventos de auditoría: {len(df_audit):,}")
    print("==========================================\n")


# ==============================================================================
# 11. PUNTO DE ENTRADA
# ==============================================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as e:

        print("\n[ERROR] El proceso de limpieza no pudo completarse.")
        print(f"Detalle: {e}")

        raise
