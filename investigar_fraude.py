
import sqlite3, sys, os, json, time, argparse, csv, math, datetime, traceback, platform

SENT_NEG = -999.0
SENT_POS = 999999.9
CON = None
OUT_DIR = "."
CHUNK = 500000


# ----------------------------------------------------------------- utilidades
def fmt(v):
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v) if 1900 <= v <= 2100 else f"{v:,}"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:,.4f}" if abs(v) < 1000 else f"{v:,.2f}"
    return str(v)


class Reporte:
    def __init__(self):
        self.md, self.js, self.cur = [], {}, None

    def seccion(self, id_, titulo):
        self.cur = id_
        self.md.append(f"\n## {id_} · {titulo}\n")
        self.js[id_] = {"titulo": titulo, "datos": {}, "tablas": {}}

    def texto(self, t):
        self.md.append(t + "\n")

    def dato(self, k, v):
        self.md.append(f"- **{k}:** {fmt(v)}")
        self.js[self.cur]["datos"][k] = v

    def tabla(self, titulo, headers, rows, max_rows=60):
        rows = [list(r) for r in rows]
        self.md.append(f"\n**{titulo}**\n")
        self.md.append("| " + " | ".join(headers) + " |")
        self.md.append("|" + "|".join(["---"] * len(headers)) + "|")
        if not rows:
            self.md.append("| (sin filas) |" + " |" * (len(headers) - 1))
        for r in rows[:max_rows]:
            self.md.append("| " + " | ".join(fmt(x).replace("|", "/") for x in r) + " |")
        if len(rows) > max_rows:
            self.md.append(f"| ... ({len(rows) - max_rows} filas más omitidas) |" + " |" * (len(headers) - 1))
        self.md.append("")
        self.js[self.cur]["tablas"][titulo] = {"columnas": headers, "filas": rows[:max_rows]}


def Q(sql, p=()):
    return CON.execute(sql, p).fetchall()


def Q1(sql, p=()):
    r = CON.execute(sql, p).fetchone()
    return None if r is None else r[0]


def cnt(t, where="1=1"):
    return Q1(f"SELECT COUNT(*) FROM {t} WHERE {where}") or 0


def sent_cond(c):
    return f"({c} = -999 OR ABS({c} - 999999.9) < 0.001)"


def limpio(c):
    """valor numérico presente y que no es centinela"""
    return f"({c} IS NOT NULL AND typeof({c}) IN ('integer','real') AND NOT {sent_cond(c)})"


def cuantiles(t, c, where, qs):
    n = cnt(t, where)
    if n == 0:
        return {}
    objetivo = {}
    for q in qs:
        objetivo.setdefault(min(n - 1, int(round(q * (n - 1)))), []).append(q)
    res, pos = {}, 0
    cur = CON.execute(f"SELECT {c} FROM {t} WHERE {where} ORDER BY {c}")
    while True:
        bloque = cur.fetchmany(100000)
        if not bloque:
            break
        for k in range(pos, pos + len(bloque)):
            if k in objetivo:
                for q in objetivo[k]:
                    res[q] = bloque[k - pos][0]
        pos += len(bloque)
        if len(res) == len(qs):
            break
    return res


def num_profile(R, t, c, dominio=None, extra=None, qs=(0.01, 0.25, 0.5, 0.75, 0.99), top=8):
    """Perfil de una variable numérica: centinelas, otros negativos, dominio, cuantiles, IQR, frecuencias."""
    n = cnt(t)
    R.dato(f"{t}.{c} · filas totales", n)
    R.dato("nulos", cnt(t, f"{c} IS NULL"))
    tipos = Q(f"SELECT typeof({c}), COUNT(*) FROM {t} GROUP BY 1")
    R.tabla("Tipo almacenado (typeof)", ["tipo", "filas"], tipos)
    R.dato("valores exactos −999", cnt(t, f"{c} = -999"))
    R.dato("valores exactos 999,999.9", cnt(t, f"ABS({c} - 999999.9) < 0.001"))
    R.dato("negativos distintos de −999", cnt(t, f"{c} < 0 AND {c} <> -999"))
    R.dato("ceros", cnt(t, f"{c} = 0"))
    R.dato("mínimo / máximo (con centinelas)", f"{fmt(Q1(f'SELECT MIN({c}) FROM {t}'))} / {fmt(Q1(f'SELECT MAX({c}) FROM {t}'))}")
    L = limpio(c)
    nl = cnt(t, L)
    R.dato("valores limpios (no nulos, no centinela)", nl)
    if nl == 0:
        return {}
    R.dato("mínimo / máximo (limpios)", f"{fmt(Q1(f'SELECT MIN({c}) FROM {t} WHERE {L}'))} / {fmt(Q1(f'SELECT MAX({c}) FROM {t} WHERE {L}'))}")
    R.dato("media (limpios)", Q1(f"SELECT AVG({c}) FROM {t} WHERE {L}"))
    qd = cuantiles(t, c, L, qs)
    R.tabla("Cuantiles (solo valores limpios)", ["cuantil", "valor"], [[f"p{int(q*100)}", qd.get(q)] for q in qs])
    q1, q3 = qd.get(0.25), qd.get(0.75)
    if q1 is not None and q3 is not None:
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        R.dato("límites IQR (Q1−1.5·IQR / Q3+1.5·IQR)", f"{fmt(lo)} / {fmt(hi)}")
        R.dato("limpios por debajo del límite IQR", cnt(t, f"{L} AND {c} < {lo}"))
        R.dato("limpios por encima del límite IQR", cnt(t, f"{L} AND {c} > {hi}"))
    if dominio:
        dlo, dhi = dominio
        if dlo is not None:
            R.dato(f"limpios por debajo del dominio válido ({dlo})", cnt(t, f"{L} AND {c} < {dlo}"))
        if dhi is not None:
            R.dato(f"limpios por encima del dominio válido ({dhi})", cnt(t, f"{L} AND {c} > {dhi}"))
    for etiqueta, cond in (extra or []):
        R.dato(f"{etiqueta}", cnt(t, f"{L} AND ({cond})"))
    R.tabla(f"Valores más frecuentes (¿hay otros códigos repetidos?)", ["valor", "filas"],
            Q(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY {c} ORDER BY 2 DESC LIMIT {top}"))
    return {"q": qd, "n_limpios": nl}


def cat_values(R, t, c, limite=40):
    """Valores distintos tal como están escritos (repr revela espacios) y tras normalizar (minúsculas+sin espacios)."""
    filas = Q(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY {c} ORDER BY 2 DESC LIMIT {limite}")
    R.tabla(f"{t}.{c}: valores tal cual (repr)", ["valor (repr)", "longitud", "filas"],
            [[repr(v), None if v is None else len(v), n] for v, n in filas])
    R.dato("filas con espacios al inicio/final", cnt(t, f"{c} IS NOT NULL AND {c} <> trim({c})"))
    R.dato("valores distintos tal cual", Q1(f"SELECT COUNT(DISTINCT {c}) FROM {t}"))
    R.dato("valores distintos tras normalizar (lower+trim)", Q1(f"SELECT COUNT(DISTINCT lower(trim({c}))) FROM {t}"))
    R.tabla(f"{t}.{c}: valores normalizados", ["valor normalizado", "filas"],
            Q(f"SELECT lower(trim({c})), COUNT(*) FROM {t} GROUP BY 1 ORDER BY 2 DESC LIMIT {limite}"))


def dup_analysis(R, t, idcol, cols, etiqueta, vigilar=None):
    """
    Ids repetidos: cuántos grupos son copias IDÉNTICAS (candidatas a eliminar) y cuántos difieren,
    y en qué columnas difieren. Guarda las claves completas en CSV. No modifica nada.
    """
    total = cnt(t)
    distintos = Q1(f"SELECT COUNT(DISTINCT {idcol}) FROM {t}")
    R.dato("filas totales", total)
    R.dato(f"{idcol} distintos", distintos)
    R.dato("filas de más (filas − ids distintos)", total - distintos)
    R.dato(f"{idcol} nulos", cnt(t, f"{idcol} IS NULL"))
    sig = "||'|'||".join(f"quote({c})" for c in cols)
    dcols = ", ".join(f"COUNT(DISTINCT quote({c}))" for c in cols)
    lo, hi = Q1(f"SELECT MIN({idcol}) FROM {t}"), Q1(f"SELECT MAX({idcol}) FROM {t}")
    grupos = ident = dif = filas_grupos = sobrantes_ident = 0
    difcols = {c: 0 for c in cols}
    f_ident = open(os.path.join(OUT_DIR, f"ids_{etiqueta}_identicos.csv"), "w", newline="", encoding="utf-8")
    f_dif = open(os.path.join(OUT_DIR, f"ids_{etiqueta}_distintos.csv"), "w", newline="", encoding="utf-8")
    wi, wd = csv.writer(f_ident), csv.writer(f_dif)
    wi.writerow([idcol, "copias"])
    wd.writerow([idcol, "copias", "columnas_que_difieren"])
    muestra_i, muestra_d = [], []
    entero = isinstance(lo, int) and isinstance(hi, int)
    rangos = range(lo, hi + 1, CHUNK) if entero else [None]
    for a in rangos:
        where = f"{idcol} >= {a} AND {idcol} < {a + CHUNK}" if entero else "1=1"
        sql = (f"SELECT {idcol}, COUNT(*) n, COUNT(DISTINCT {sig}) v, {dcols} FROM {t} "
               f"WHERE {where} GROUP BY {idcol} HAVING n > 1")
        for fila in Q(sql):
            i, n, v = fila[0], fila[1], fila[2]
            grupos += 1
            filas_grupos += n
            if v == 1:
                ident += 1
                sobrantes_ident += n - 1
                wi.writerow([i, n])
                if len(muestra_i) < 15:
                    muestra_i.append(i)
            else:
                dif += 1
                quien = [c for c, d in zip(cols, fila[3:]) if d > 1]
                for c in quien:
                    difcols[c] += 1
                wd.writerow([i, n, ";".join(quien)])
                if len(muestra_d) < 15:
                    muestra_d.append((i, ";".join(quien)))
        if entero:
            print(f"      ... bloque {a:,} procesado", flush=True)
    f_ident.close()
    f_dif.close()
    R.dato(f"ids repetidos (grupos con más de 1 fila)", grupos)
    R.dato("filas dentro de esos grupos", filas_grupos)
    R.dato("grupos con copias IDÉNTICAS", ident)
    R.dato("filas sobrantes si se conservara 1 por grupo idéntico (candidatas a eliminar)", sobrantes_ident)
    R.dato("grupos cuyas copias DIFIEREN en algún campo", dif)
    R.tabla("Columnas que difieren (nº de grupos)", ["columna", "grupos"], [[c, n] for c, n in difcols.items() if n])
    R.texto(f"Muestra de ids con copias idénticas: {muestra_i}")
    R.texto(f"Muestra de ids con copias distintas (id, columnas): {muestra_d}")
    R.texto(f"Lista completa en CSV: ids_{etiqueta}_identicos.csv e ids_{etiqueta}_distintos.csv (carpeta de salida).")
    return {"ident": ident, "dif": dif}


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return None if sxx == 0 or syy == 0 else sxy / math.sqrt(sxx * syy)


def pearson_sql(t, a, b, where="1=1"):
    r = Q(f"SELECT COUNT(*), SUM({a}), SUM({b}), SUM({a}*{a}), SUM({b}*{b}), SUM({a}*{b}) FROM {t} WHERE {where}")[0]
    n, sa, sb, saa, sbb, sab = r
    if not n or n < 3:
        return None
    num = n * sab - sa * sb
    den = math.sqrt(max(n * saa - sa * sa, 0) * max(n * sbb - sb * sb, 0))
    return None if den == 0 else num / den


def verificar_esquema(R, esquema):
    R.seccion("00", "Esquema, tamaño y conteos")
    R.dato("fecha de ejecución", datetime.datetime.now().isoformat(timespec="seconds"))
    R.dato("python / sqlite", f"{platform.python_version()} / {sqlite3.sqlite_version}")
    existentes = {r[0] for r in Q("SELECT name FROM sqlite_master WHERE type='table'")}
    filas = []
    for t, cols in esquema.items():
        if t not in existentes:
            filas.append([t, "NO EXISTE", "", ""])
            continue
        reales = [r[1] for r in Q(f"PRAGMA table_info({t})")]
        faltan = [c for c in cols if c not in reales]
        extra = [c for c in reales if c not in cols]
        filas.append([t, cnt(t), ", ".join(reales), ("FALTAN: " + ", ".join(faltan)) if faltan else ("columnas extra: " + ", ".join(extra) if extra else "OK")])
    R.tabla("Tablas", ["tabla", "filas", "columnas reales", "verificación"], filas)
    for t in existentes:
        R.dato(f"índices en {t}", ", ".join(r[1] for r in Q(f"PRAGMA index_list({t})")) or "ninguno")


def ejecutar(base, esquema, checks, script):
    global CON, OUT_DIR, CHUNK
    ap = argparse.ArgumentParser(description=f"Investigación de solo lectura - {base}")
    ap.add_argument("--db", required=True, help="ruta al archivo .db")
    ap.add_argument("--out", default=f"resultados_{base}")
    ap.add_argument("--solo", default="")
    ap.add_argument("--chunk", type=int, default=500000)
    a = ap.parse_args()
    if not os.path.exists(a.db):
        sys.exit(f"No existe el archivo: {a.db}")
    OUT_DIR, CHUNK = a.out, a.chunk
    os.makedirs(OUT_DIR, exist_ok=True)
    CON = sqlite3.connect(f"file:{os.path.abspath(a.db)}?mode=ro", uri=True)
    CON.execute("PRAGMA temp_store = FILE")
    R = Reporte()
    R.md.append(f"# Resultados de investigación (solo lectura) - {base}\n")
    R.md.append(f"Base: `{os.path.basename(a.db)}` ({os.path.getsize(a.db)/1e6:,.1f} MB). Ninguna modificación fue realizada.\n")
    solo = {s.strip() for s in a.solo.split(",") if s.strip()}
    t0 = time.time()
    print(f"[{base}] verificando esquema ...", flush=True)
    try:
        verificar_esquema(R, esquema)
    except Exception:
        R.texto("ERROR en esquema:\n```\n" + traceback.format_exc() + "\n```")
    for id_, titulo, fn in checks:
        if solo and id_ not in solo:
            continue
        print(f"[{base}] {id_} · {titulo} ...", flush=True)
        t1 = time.time()
        R.seccion(id_, titulo)
        try:
            fn(R)
        except Exception:
            R.texto("**ERROR al ejecutar esta sección** (envíame este texto tal cual):\n```\n" + traceback.format_exc(limit=3) + "\n```")
            print(f"      !! error en {id_} (se registró en el reporte y continúo)", flush=True)
        print(f"      listo en {time.time()-t1:,.1f}s", flush=True)
    R.md.append(f"\n---\nTiempo total: {time.time()-t0:,.0f} s\n")
    ruta_md = os.path.join(OUT_DIR, f"Resultados_{base}.md")
    with open(ruta_md, "w", encoding="utf-8") as f:
        f.write("\n".join(R.md))
    with open(os.path.join(OUT_DIR, f"Resultados_{base}.json"), "w", encoding="utf-8") as f:
        json.dump(R.js, f, ensure_ascii=False, indent=1, default=str)
    CON.close()
    print(f"\nTERMINADO. Envíame el archivo: {ruta_md}")


def tasa_por(R, titulo, expr, where="1=1", t="transacciones", y="is_fraud", orden="1", etiqueta="grupo"):
    R.tabla(titulo, [etiqueta, "filas", f"tasa de {y}"],
            Q(f"SELECT {expr} g, COUNT(*), AVG({y}) FROM {t} WHERE {where} GROUP BY g ORDER BY {orden}"))


# =================================================================== FRAUDE
BASE = "Fraude"
ESQUEMA = {
    "clientes": ["client_id", "edad", "ingreso_anual", "score_buro", "antiguedad_meses", "segmento"],
    "comercios": ["merchant_id", "categoria_mcc", "pais", "riesgo_historico"],
    "transacciones": ["tx_id", "client_id", "merchant_id", "timestamp", "monto", "moneda", "dispositivo", "intentos_pin", "is_fraud"],
}


def f01(R):
    R.texto("Cubre F-01 (centinelas en monto), F-02 (montos altos reales) y parte de F-15.")
    num_profile(R, "transacciones", "monto", dominio=(0, None), extra=[("montos > 2,791 (umbral IQR del diagnóstico)", "monto > 2791")])
    tasa_por(R, "Tasa de fraude según el estado del monto", "CASE WHEN monto IS NULL THEN '1 nulo' WHEN monto=-999 THEN '2 centinela -999' "
             "WHEN ABS(monto-999999.9)<0.001 THEN '3 centinela 999999.9' WHEN monto<0 THEN '4 otro negativo' ELSE '5 valido' END", etiqueta="estado del monto")


def f03(R):
    R.texto("Cubre F-03 (centinelas en score_buro) y F-04 (residuales fuera de rango).")
    num_profile(R, "clientes", "score_buro", dominio=(400, 850),
                extra=[("score > 754 (escala nueva del buró)", "score_buro > 754"), ("score < 413", "score_buro < 413"),
                       ("score entre 400 y 425", "score_buro BETWEEN 400 AND 425"), ("score > 850", "score_buro > 850")])


def f05(R):
    R.texto("Cubre F-05 (−999 y posible 999,999.9) y F-06 (ingresos altos legítimos).")
    num_profile(R, "clientes", "ingreso_anual", dominio=(0, None),
                extra=[("ingresos entre 990,000 y 1,010,000 (sin contar el código)", "ingreso_anual BETWEEN 990000 AND 1010000"),
                       ("ingresos >= 500,000", "ingreso_anual >= 500000"), ("ingresos >= 1,000,000", "ingreso_anual >= 1000000")])


def f07(R):
    R.texto("Cubre F-07 (centinelas) y F-08 (comercios de riesgo alto).")
    num_profile(R, "comercios", "riesgo_historico", dominio=(0, 1),
                extra=[("riesgo > 0.316 (umbral IQR del diagnóstico)", "riesgo_historico > 0.316"), ("riesgo > 1", "riesgo_historico > 1"),
                       ("riesgo entre 0.316 y 1", "riesgo_historico > 0.316 AND riesgo_historico <= 1")])


def _por_comercio():
    return {m: (n, f) for m, n, f in Q("SELECT merchant_id, COUNT(*), SUM(is_fraud) FROM transacciones GROUP BY merchant_id")}


def f09(R):
    R.texto("¿riesgo_historico se calculó con los mismos fraudes que se predicen? Si su relación con la tasa de fraude REAL por comercio es casi perfecta, hay indicio de fuga de información.")
    tasas = _por_comercio()
    xs, ys, pesos, filas = [], [], [], []
    for m, r in Q(f"SELECT merchant_id, AVG(riesgo_historico) FROM comercios WHERE {limpio('riesgo_historico')} GROUP BY merchant_id"):
        if m in tasas and tasas[m][0] > 0:
            n, f = tasas[m]
            xs.append(r); ys.append(f / n); filas.append((r, n, f))
    R.dato("comercios comparados", len(xs))
    R.dato("correlación de Pearson riesgo_historico vs tasa de fraude real del comercio", pearson(xs, ys))
    filas.sort()
    k = max(1, len(filas) // 5)
    quint = []
    for i in range(5):
        trozo = filas[i * k:(i + 1) * k if i < 4 else len(filas)]
        if trozo:
            nn, ff = sum(x[1] for x in trozo), sum(x[2] for x in trozo)
            quint.append([f"Q{i+1}", len(trozo), trozo[0][0], trozo[-1][0], nn, ff / nn if nn else None])
    R.tabla("Tasa de fraude por quintil de riesgo_historico", ["quintil", "comercios", "riesgo mín", "riesgo máx", "transacciones", "tasa de fraude"], quint)
    R.texto("Lectura: correlación ≈ 1 (o tasas casi idénticas al riesgo) sugiere fuga; correlación baja o moderada es normal. Tasa de fraude que BAJA al subir el riesgo sugiere etiquetas invertidas (ver F-18).")


def f10(R):
    dup_analysis(R, "clientes", "client_id", ESQUEMA["clientes"], "clientes")


def f11(R):
    dup_analysis(R, "comercios", "merchant_id", ESQUEMA["comercios"], "comercios")


def f12(R):
    R.texto("Se procesa por bloques de id. Se vigila especialmente si las copias difieren en is_fraud.")
    dup_analysis(R, "transacciones", "tx_id", ESQUEMA["transacciones"], "transacciones")
    R.texto("Prevalencia de fraude con y sin duplicados (si cambia mucho, los duplicados importan):")
    R.dato("prevalencia con todas las filas", Q1("SELECT AVG(is_fraud) FROM transacciones"))
    R.dato("prevalencia si se conserva 1 fila por tx_id (valor máximo de is_fraud)", Q1("SELECT AVG(f) FROM (SELECT tx_id, MAX(is_fraud) f FROM transacciones GROUP BY tx_id)"))
    R.dato("prevalencia si se conserva 1 fila por tx_id (valor mínimo de is_fraud)", Q1("SELECT AVG(f) FROM (SELECT tx_id, MIN(is_fraud) f FROM transacciones GROUP BY tx_id)"))


def f13(R):
    for t, c in [("clientes", "segmento"), ("comercios", "categoria_mcc"), ("comercios", "pais"), ("transacciones", "moneda"), ("transacciones", "dispositivo")]:
        R.texto(f"### {t}.{c}")
        cat_values(R, t, c, limite=30)


def f14(R):
    R.texto("¿Los nulos y centinelas son aleatorios o informan sobre el fraude? Si la tasa de fraude cambia mucho cuando falta el dato, conviene un indicador de ausencia; si no cambia, el nulo parece aleatorio.")
    R.tabla("Combinaciones de nulos en transacciones (monto, moneda, dispositivo)", ["monto nulo", "moneda nula", "dispositivo nulo", "filas", "tasa fraude"],
            Q("SELECT monto IS NULL, moneda IS NULL, dispositivo IS NULL, COUNT(*), AVG(is_fraud) FROM transacciones GROUP BY 1,2,3 ORDER BY 4 DESC"))
    tasa_por(R, "Fraude según moneda nula", "moneda IS NULL", etiqueta="moneda nula")
    tasa_por(R, "Fraude según dispositivo nulo", "dispositivo IS NULL", etiqueta="dispositivo nulo")
    # atributos del cliente
    pc = {c: (n, f) for c, n, f in Q("SELECT client_id, COUNT(*), SUM(is_fraud) FROM transacciones GROUP BY client_id")}
    def agrupa(filas, idx, pc_, nombre):
        acc = {}
        for fila in filas:
            v = fila[idx]
            est = "nulo" if v is None else ("centinela" if isinstance(v, (int, float)) and (v == -999 or abs(v - 999999.9) < 0.001) else "valido")
            n, f = pc_.get(fila[0], (0, 0))
            a = acc.setdefault(est, [0, 0, 0]); a[0] += 1; a[1] += n; a[2] += (f or 0)
        R.tabla(f"Fraude según estado de {nombre}", ["estado", "entidades", "transacciones", "tasa fraude"], [[k, v[0], v[1], (v[2] / v[1]) if v[1] else None] for k, v in sorted(acc.items())])
    cl = Q("SELECT client_id, score_buro, ingreso_anual, segmento FROM clientes GROUP BY client_id")
    agrupa(cl, 1, pc, "clientes.score_buro"); agrupa(cl, 2, pc, "clientes.ingreso_anual"); agrupa(cl, 3, pc, "clientes.segmento")
    pm = _por_comercio()
    co = Q("SELECT merchant_id, categoria_mcc, pais, riesgo_historico FROM comercios GROUP BY merchant_id")
    agrupa(co, 1, pm, "comercios.categoria_mcc"); agrupa(co, 2, pm, "comercios.pais"); agrupa(co, 3, pm, "comercios.riesgo_historico")


def f15(R):
    R.texto("Negativos distintos de −999 (posibles reembolsos) y comparabilidad entre monedas.")
    R.tabla("Por moneda (normalizada)", ["moneda", "filas", "monto = -999", "monto = 999999.9", "otros negativos", "nulos"],
            Q("SELECT lower(trim(moneda)), COUNT(*), SUM(monto=-999), SUM(ABS(monto-999999.9)<0.001), SUM(monto<0 AND monto<>-999), SUM(monto IS NULL) FROM transacciones GROUP BY 1"))
    R.tabla("Estadísticos del monto válido por moneda", ["moneda", "n", "mínimo", "promedio", "máximo"],
            Q(f"SELECT lower(trim(moneda)), COUNT(*), MIN(monto), AVG(monto), MAX(monto) FROM transacciones WHERE {limpio('monto')} GROUP BY 1"))
    R.dato("filas con monto Y moneda nulos a la vez", cnt("transacciones", "monto IS NULL AND moneda IS NULL"))
    R.dato("filas con monto presente y moneda nula", cnt("transacciones", "monto IS NOT NULL AND moneda IS NULL"))
    R.tabla("Muestra de 10 transacciones con negativo distinto de −999", ["tx_id", "monto", "moneda", "is_fraud"],
            Q("SELECT tx_id, monto, moneda, is_fraud FROM transacciones WHERE monto < 0 AND monto <> -999 LIMIT 10"))


def f16(R):
    R.texto("Cubre F-16: distribución de intentos de PIN, valor 4 y significado del 0.")
    tasa_por(R, "Distribución y fraude por intentos_pin", "intentos_pin", etiqueta="intentos_pin")
    R.dato("filas con intentos_pin = 4", cnt("transacciones", "intentos_pin = 4"))
    R.tabla("intentos_pin por dispositivo (normalizado)", ["dispositivo", "intentos_pin", "filas"],
            Q("SELECT lower(trim(dispositivo)), intentos_pin, COUNT(*) FROM transacciones GROUP BY 1,2 ORDER BY 1,2"))
    R.tabla("Muestra de 10 tx_id con intentos_pin = 4", ["tx_id", "dispositivo", "is_fraud"], Q("SELECT tx_id, dispositivo, is_fraud FROM transacciones WHERE intentos_pin = 4 LIMIT 10"))


def f17(R):
    R.texto("Cubre F-17: prevalencia de fraude y su estabilidad en el tiempo.")
    R.tabla("Valores de is_fraud", ["is_fraud", "filas"], Q("SELECT is_fraud, COUNT(*) FROM transacciones GROUP BY 1"))
    R.dato("prevalencia global", Q1("SELECT AVG(is_fraud) FROM transacciones"))
    tasa_por(R, "Prevalencia por mes (substr(timestamp,1,7))", "substr(timestamp,1,7)", etiqueta="mes")


def f18(R):
    R.texto("Cubre F-18: señales para detectar etiquetas invertidas. Se esperaría MÁS fraude con: más intentos de PIN, comercios de riesgo alto, categorías riesgosas (cripto, gaming), "
            "madrugada y montos altos. Si ocurre lo contrario de forma sistemática, es indicio de inversión de etiquetas (no se corrige nada; solo se informa).")
    tasa_por(R, "Por intentos_pin", "intentos_pin", etiqueta="intentos_pin")
    tasa_por(R, "Por dispositivo (normalizado)", "lower(trim(dispositivo))", etiqueta="dispositivo")
    tasa_por(R, "Por hora del día", "substr(timestamp,12,2)", etiqueta="hora")
    tasa_por(R, "Por tramo de monto válido", "CASE WHEN monto<100 THEN '1 <100' WHEN monto<500 THEN '2 100-500' WHEN monto<1000 THEN '3 500-1000' WHEN monto<=2791 THEN '4 1000-2791' ELSE '5 >2791' END",
             where=limpio("monto"), etiqueta="tramo")
    pm = _por_comercio()
    acc = {}
    for m, cat in Q("SELECT merchant_id, lower(trim(categoria_mcc)) FROM comercios GROUP BY merchant_id"):
        n, f = pm.get(m, (0, 0))
        a = acc.setdefault(cat, [0, 0]); a[0] += n; a[1] += (f or 0)
    R.tabla("Por categoría de comercio", ["categoría", "transacciones", "tasa fraude"], [[k, v[0], v[1] / v[0] if v[0] else None] for k, v in sorted(acc.items(), key=lambda x: str(x[0]))])
    R.texto("Ver también la tasa por quintil de riesgo_historico en la sección F-09.")


def f19(R):
    patron = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]"
    R.dato("mínimo timestamp", Q1("SELECT MIN(timestamp) FROM transacciones"))
    R.dato("máximo timestamp", Q1("SELECT MAX(timestamp) FROM transacciones"))
    R.dato("nulos o vacíos", cnt("transacciones", "timestamp IS NULL OR trim(timestamp) = ''"))
    R.dato("filas que NO cumplen el formato AAAA-MM-DDThh:mm:ss", cnt("transacciones", f"timestamp NOT GLOB '{patron}'"))
    R.tabla("Muestra de formatos no estándar", ["timestamp", "filas"], Q(f"SELECT timestamp, COUNT(*) FROM transacciones WHERE timestamp NOT GLOB '{patron}' GROUP BY 1 ORDER BY 2 DESC LIMIT 10"))
    R.tabla("Longitudes del texto", ["longitud", "filas"], Q("SELECT length(timestamp), COUNT(*) FROM transacciones GROUP BY 1"))
    R.dato("filas con fecha futura (> hoy)", cnt("transacciones", "substr(timestamp,1,10) > date('now')"))
    R.dato("fechas distintas", Q1("SELECT COUNT(DISTINCT substr(timestamp,1,10)) FROM transacciones"))
    R.tabla("Filas por mes", ["mes", "filas"], Q("SELECT substr(timestamp,1,7), COUNT(*) FROM transacciones GROUP BY 1 ORDER BY 1"))
    R.tabla("Filas por hora", ["hora", "filas"], Q("SELECT substr(timestamp,12,2), COUNT(*) FROM transacciones GROUP BY 1 ORDER BY 1"))
    R.texto("La zona horaria no puede deducirse de los datos: debe confirmarla quien generó la base.")


def f20(R):
    R.dato("clientes con antigüedad (meses) > (edad − 18) × 12", cnt("clientes", "antiguedad_meses > (edad - 18) * 12"))
    R.dato("clientes con antigüedad (meses) > edad × 12 (imposible)", cnt("clientes", "antiguedad_meses > edad * 12"))
    R.dato("correlación edad vs antigüedad", pearson_sql("clientes", "edad", "antiguedad_meses"))
    R.tabla("Muestra de 10 clientes incoherentes", ["client_id", "edad", "antiguedad_meses"],
            Q("SELECT client_id, edad, antiguedad_meses FROM clientes WHERE antiguedad_meses > (edad - 18) * 12 LIMIT 10"))
    R.texto("Nota: la regla (edad − 18) × 12 supone que no se puede ser cliente antes de los 18 años; es una hipótesis. La segunda cifra (antigüedad > edad × 12) es imposible en cualquier caso.")


def f21(R):
    R.dato("client_id distintos en transacciones", Q1("SELECT COUNT(DISTINCT client_id) FROM transacciones"))
    R.dato("transacciones.client_id sin cliente en clientes (huérfanos, ids distintos)",
           Q1("SELECT COUNT(*) FROM (SELECT DISTINCT client_id c FROM transacciones) WHERE c NOT IN (SELECT client_id FROM clientes)"))
    R.dato("transacciones con client_id huérfano (filas)", Q1("SELECT COUNT(*) FROM transacciones WHERE client_id NOT IN (SELECT client_id FROM clientes)"))
    R.dato("merchant_id distintos en transacciones", Q1("SELECT COUNT(DISTINCT merchant_id) FROM transacciones"))
    R.dato("transacciones.merchant_id sin comercio (huérfanos, ids distintos)",
           Q1("SELECT COUNT(*) FROM (SELECT DISTINCT merchant_id m FROM transacciones) WHERE m NOT IN (SELECT merchant_id FROM comercios)"))
    R.dato("transacciones con merchant_id huérfano (filas)", Q1("SELECT COUNT(*) FROM transacciones WHERE merchant_id NOT IN (SELECT merchant_id FROM comercios)"))
    R.dato("clientes sin ninguna transacción", Q1("SELECT COUNT(DISTINCT client_id) FROM clientes WHERE client_id NOT IN (SELECT client_id FROM transacciones)"))
    R.dato("comercios sin ninguna transacción", Q1("SELECT COUNT(DISTINCT merchant_id) FROM comercios WHERE merchant_id NOT IN (SELECT merchant_id FROM transacciones)"))
    R.dato("filas de transacciones tras unir con clientes (esperado = filas actuales si 1 a 1)", Q1("SELECT COUNT(*) FROM transacciones t JOIN clientes c ON t.client_id=c.client_id"))
    R.dato("filas de transacciones actuales", cnt("transacciones"))


CHECKS = [
    ("F-01", "monto: centinelas, negativos y montos altos (F-01, F-02, F-15)", f01),
    ("F-03", "score_buro: centinelas y valores fuera de escala (F-03, F-04)", f03),
    ("F-05", "ingreso_anual: −999, ~1,000,000 e ingresos altos (F-05, F-06)", f05),
    ("F-07", "riesgo_historico: centinelas y riesgo alto (F-07, F-08)", f07),
    ("F-09", "riesgo_historico: posible fuga de información", f09),
    ("F-10", "duplicados en clientes", f10),
    ("F-11", "duplicados en comercios", f11),
    ("F-12", "ids repetidos en transacciones", f12),
    ("F-13", "formato de categóricas", f13),
    ("F-14", "nulos y centinelas vs fraude", f14),
    ("F-15", "monto, moneda y negativos", f15),
    ("F-16", "intentos_pin", f16),
    ("F-17", "prevalencia de fraude", f17),
    ("F-18", "señales de etiquetas invertidas", f18),
    ("F-19", "timestamp", f19),
    ("F-20", "coherencia edad vs antigüedad", f20),
    ("F-21", "integridad referencial", f21),
]

if __name__ == "__main__":
    ejecutar(BASE, ESQUEMA, CHECKS, "investigar_fraude.py")
