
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


# =================================================================== CHURN / LTV
BASE = "Churn"
ESQUEMA = {
    "ordenes_compra": ["order_id", "user_id", "total_pagado", "dias_envio", "devuelto", "calificacion_estrellas"],
    "sesiones_web": ["session_id", "user_id", "duracion_seg", "paginas_vistas", "dispositivo_os", "rebote"],
    "usuarios": ["user_id", "edad", "canal_adquisicion", "suscripcion_prime", "riesgo_abandono"],
}


def estado(c):
    return (f"CASE WHEN {c} IS NULL THEN '1 nulo' WHEN {c}=-999 THEN '2 centinela -999' WHEN ABS({c}-999999.9)<0.001 THEN '3 centinela 999999.9' "
            f"WHEN {c}<0 THEN '4 otro negativo' ELSE '5 valido' END")


def clases_por(R, titulo, expr, where="1=1", etiqueta="grupo", t="usuarios"):
    R.tabla(titulo, [etiqueta, "usuarios", "% clase 0", "% clase 1", "% clase 2", "promedio clase"],
            Q(f"SELECT {expr} g, COUNT(*), AVG(riesgo_abandono=0), AVG(riesgo_abandono=1), AVG(riesgo_abandono=2), AVG(riesgo_abandono) FROM {t} WHERE {where} GROUP BY g ORDER BY g"))


def c01(R):
    R.texto("Cubre C-01. Se listan TODOS los valores distintos para identificar el 8º valor que el diagnóstico no explica (escala esperada 1–5 + 2 centinelas = 7).")
    num_profile(R, "ordenes_compra", "calificacion_estrellas", dominio=(1, 5))
    R.tabla("Todos los valores distintos de calificacion_estrellas", ["valor", "filas"], Q("SELECT calificacion_estrellas, COUNT(*) FROM ordenes_compra GROUP BY 1 ORDER BY 1"))
    tasa_por(R, "Tasa de devolución según estado de la calificación", estado("calificacion_estrellas"), t="ordenes_compra", y="devuelto", etiqueta="estado")


def c02(R):
    R.texto("Cubre C-02 (centinelas) y C-03 (compras altas reales).")
    num_profile(R, "ordenes_compra", "total_pagado", dominio=(0, None), extra=[("compras > 1,919.6 (umbral IQR del diagnóstico)", "total_pagado > 1919.6")])
    R.tabla("Muestra de 10 órdenes con negativo distinto de −999", ["order_id", "user_id", "total_pagado", "devuelto"],
            Q("SELECT order_id, user_id, total_pagado, devuelto FROM ordenes_compra WHERE total_pagado < 0 AND total_pagado <> -999 LIMIT 10"))
    tasa_por(R, "Tasa de devolución según estado del total pagado", estado("total_pagado"), t="ordenes_compra", y="devuelto", etiqueta="estado")


def c04(R):
    num_profile(R, "sesiones_web", "duracion_seg", dominio=(0, None), extra=[("sesiones > 630 s (umbral IQR del diagnóstico)", "duracion_seg > 630"), ("sesiones > 86,400 s (más de 1 día)", "duracion_seg > 86400")])


def c05(R):
    num_profile(R, "sesiones_web", "paginas_vistas", dominio=(0, None), extra=[("páginas > 14", "paginas_vistas > 14"), ("páginas con decimales (no enteras)", "paginas_vistas <> CAST(paginas_vistas AS INTEGER)")])


def c06(R):
    num_profile(R, "usuarios", "edad", dominio=(18, 100), extra=[("edad < 18 (posibles menores)", "edad < 18"), ("edad < 13", "edad < 13"), ("edad > 100", "edad > 100"),
                                                                 ("edades con decimales", "edad <> CAST(edad AS INTEGER)")])
    R.tabla("Distribución de edades válidas", ["edad", "usuarios"], Q(f"SELECT edad, COUNT(*) FROM usuarios WHERE {limpio('edad')} GROUP BY 1 ORDER BY 1"), max_rows=120)


def c07(R):
    R.texto("Se vigila especialmente si las copias difieren en riesgo_abandono (la etiqueta).")
    dup_analysis(R, "usuarios", "user_id", ESQUEMA["usuarios"], "usuarios")


def c08(R):
    dup_analysis(R, "ordenes_compra", "order_id", ESQUEMA["ordenes_compra"], "ordenes_compra")


def c09(R):
    dup_analysis(R, "sesiones_web", "session_id", ESQUEMA["sesiones_web"], "sesiones_web")


def c10(R):
    for t, c in [("sesiones_web", "dispositivo_os"), ("usuarios", "canal_adquisicion")]:
        R.texto(f"### {t}.{c}")
        cat_values(R, t, c, limite=30)


def c11(R):
    R.texto("¿Los nulos/centinelas informan sobre el abandono o la devolución? Si las proporciones de clase cambian mucho, el nulo no es aleatorio y conviene un indicador de ausencia.")
    clases_por(R, "Clases de riesgo según estado de edad", estado("edad"), etiqueta="estado de edad")
    clases_por(R, "Clases de riesgo según canal nulo", "canal_adquisicion IS NULL", etiqueta="canal nulo")
    tasa_por(R, "Devolución según calificación nula", "calificacion_estrellas IS NULL", t="ordenes_compra", y="devuelto", etiqueta="calificación nula")
    tasa_por(R, "Devolución según total_pagado nulo", "total_pagado IS NULL", t="ordenes_compra", y="devuelto", etiqueta="total nulo")
    tasa_por(R, "Rebote según duración nula", "duracion_seg IS NULL", t="sesiones_web", y="rebote", etiqueta="duración nula")
    tasa_por(R, "Rebote según páginas nulas", "paginas_vistas IS NULL", t="sesiones_web", y="rebote", etiqueta="páginas nulas")


def c12(R):
    R.texto("Cubre C-12: coherencia de rebote con páginas vistas y duración (solo valores limpios). Definición GA4: rebote = <2 páginas, ≤10 s y sin evento clave.")
    L = f"{limpio('paginas_vistas')} AND {limpio('duracion_seg')}"
    R.dato("prevalencia de rebote = 1 (todas las sesiones)", Q1("SELECT AVG(rebote) FROM sesiones_web"))
    R.tabla("Rebote por tramo de páginas vistas", ["tramo", "rebote", "sesiones"],
            Q(f"SELECT CASE WHEN paginas_vistas<2 THEN '1 <2' WHEN paginas_vistas<4 THEN '2 2-3' WHEN paginas_vistas<8 THEN '3 4-7' ELSE '4 >=8' END g, rebote, COUNT(*) FROM sesiones_web WHERE {L} GROUP BY 1,2 ORDER BY 1,2"))
    R.dato("rebote = 1 con páginas ≥ 2 (contradice GA4)", cnt("sesiones_web", f"{L} AND rebote = 1 AND paginas_vistas >= 2"))
    R.dato("rebote = 1 con duración > 10 s (contradice GA4)", cnt("sesiones_web", f"{L} AND rebote = 1 AND duracion_seg > 10"))
    R.dato("rebote = 0 con páginas < 2 y duración ≤ 10 s", cnt("sesiones_web", f"{L} AND rebote = 0 AND paginas_vistas < 2 AND duracion_seg <= 10"))
    R.dato("correlación rebote vs páginas vistas (limpios)", pearson_sql("sesiones_web", "rebote", "paginas_vistas", L))
    R.dato("correlación rebote vs duración (limpios)", pearson_sql("sesiones_web", "rebote", "duracion_seg", L))


def _agregados_usuario():
    o = {}
    for u, n, ltv, dv, env, cal in Q(f"SELECT user_id, COUNT(*), SUM(CASE WHEN {limpio('total_pagado')} AND total_pagado>=0 THEN total_pagado END), AVG(devuelto), AVG(dias_envio), "
                                     f"AVG(CASE WHEN {limpio('calificacion_estrellas')} THEN calificacion_estrellas END) FROM ordenes_compra GROUP BY user_id"):
        o[u] = (n, ltv, dv, env, cal)
    s = {}
    for u, n, dur, pag, reb in Q(f"SELECT user_id, COUNT(*), AVG(CASE WHEN {limpio('duracion_seg')} THEN duracion_seg END), AVG(CASE WHEN {limpio('paginas_vistas')} THEN paginas_vistas END), AVG(rebote) "
                                 f"FROM sesiones_web GROUP BY user_id"):
        s[u] = (n, dur, pag, reb)
    return o, s


def c13(R):
    R.texto("Cubre C-13: distribución de las clases y, sobre todo, si riesgo_abandono parece construida a partir de otras columnas (fuga). Si el promedio de alguna variable separa las clases de forma casi perfecta, hay indicio de fuga.")
    R.tabla("Distribución de riesgo_abandono (todas las filas)", ["clase", "filas", "proporción"], [[k, n, n / cnt('usuarios')] for k, n in Q("SELECT riesgo_abandono, COUNT(*) FROM usuarios GROUP BY 1 ORDER BY 1")])
    R.tabla("Distribución tras 1 fila por user_id", ["clase", "usuarios"], Q("SELECT riesgo_abandono, COUNT(*) FROM (SELECT user_id, MAX(riesgo_abandono) riesgo_abandono FROM usuarios GROUP BY user_id) GROUP BY 1 ORDER BY 1"))
    clases_por(R, "Por canal de adquisición (normalizado)", "lower(trim(canal_adquisicion))", etiqueta="canal")
    clases_por(R, "Por suscripción prime", "suscripcion_prime", etiqueta="prime")
    clases_por(R, "Por tramo de edad válida", "CASE WHEN edad<25 THEN '1 <25' WHEN edad<35 THEN '2 25-34' WHEN edad<50 THEN '3 35-49' WHEN edad<65 THEN '4 50-64' ELSE '5 65+' END", where=limpio("edad"), etiqueta="edad")
    o, s = _agregados_usuario()
    acc = {}
    for u, cl in Q("SELECT user_id, MAX(riesgo_abandono) FROM usuarios GROUP BY user_id"):
        a = acc.setdefault(cl, {"n": 0, "con_ord": 0, "con_ses": 0, "n_ord": 0, "ltv": [], "dev": [], "env": [], "cal": [], "n_ses": 0, "dur": [], "pag": [], "reb": []})
        a["n"] += 1
        if u in o:
            n, ltv, dv, env, cal = o[u]; a["con_ord"] += 1; a["n_ord"] += n
            for k, v in (("ltv", ltv), ("dev", dv), ("env", env), ("cal", cal)):
                if v is not None: a[k].append(v)
        if u in s:
            n, dur, pag, reb = s[u]; a["con_ses"] += 1; a["n_ses"] += n
            for k, v in (("dur", dur), ("pag", pag), ("reb", reb)):
                if v is not None: a[k].append(v)
    m = lambda l: (sum(l) / len(l)) if l else None
    filas = []
    for cl, a in sorted(acc.items(), key=lambda x: str(x[0])):
        filas.append([cl, a["n"], a["con_ord"] / a["n"], a["con_ses"] / a["n"], a["n_ord"] / a["n"], m(a["ltv"]), m(a["dev"]), m(a["env"]), m(a["cal"]), a["n_ses"] / a["n"], m(a["dur"]), m(a["pag"]), m(a["reb"])])
    R.tabla("Perfil promedio por clase (por usuario; valores limpios)", ["clase", "usuarios", "% con órdenes", "% con sesiones", "órdenes/usuario", "gasto promedio (LTV parcial)", "tasa devolución", "días envío", "calificación", "sesiones/usuario", "duración prom.", "páginas prom.", "rebote prom."], filas)


def c14(R):
    R.texto("Cubre C-14: no existe LTV. Aquí solo se EXPLORA una definición candidata (suma de total_pagado válido y ≥0 por usuario); no se crea ninguna columna.")
    o, _ = _agregados_usuario()
    vals = sorted(v[1] for v in o.values() if v[1] is not None)
    R.dato("usuarios con al menos una orden", len(o))
    R.dato("usuarios con gasto calculable (≥1 orden con total válido)", len(vals))
    if vals:
        pick = lambda q: vals[min(len(vals) - 1, int(q * (len(vals) - 1)))]
        R.tabla("Distribución del gasto total por usuario (candidata a LTV)", ["cuantil", "valor"], [["mín", vals[0]], ["p25", pick(.25)], ["mediana", pick(.5)], ["p75", pick(.75)], ["p99", pick(.99)], ["máx", vals[-1]]])
    R.dato("usuarios con ≥1 orden con centinela 999,999.9 (su suma estaría arruinada si no se trata)",
           Q1("SELECT COUNT(DISTINCT user_id) FROM ordenes_compra WHERE ABS(total_pagado-999999.9)<0.001"))
    R.dato("usuarios con ≥1 orden con −999", Q1("SELECT COUNT(DISTINCT user_id) FROM ordenes_compra WHERE total_pagado = -999"))
    R.dato("usuarios con ≥1 orden con total nulo", Q1("SELECT COUNT(DISTINCT user_id) FROM ordenes_compra WHERE total_pagado IS NULL"))
    R.dato("suma de total_pagado SIN tratar (incluye centinelas)", Q1("SELECT SUM(total_pagado) FROM ordenes_compra"))
    R.dato("suma de total_pagado limpio y ≥ 0", Q1(f"SELECT SUM(total_pagado) FROM ordenes_compra WHERE {limpio('total_pagado')} AND total_pagado >= 0"))
    R.dato("suma de reembolsos candidatos (negativos distintos de −999)", Q1("SELECT SUM(total_pagado) FROM ordenes_compra WHERE total_pagado < 0 AND total_pagado <> -999"))


def c15(R):
    R.texto("Usuarios sin actividad (ausencia real, no nulo). Interesa saber qué clase de riesgo tienen.")
    R.dato("usuarios (ids distintos)", Q1("SELECT COUNT(DISTINCT user_id) FROM usuarios"))
    R.dato("usuarios sin órdenes", Q1("SELECT COUNT(DISTINCT user_id) FROM usuarios WHERE user_id NOT IN (SELECT user_id FROM ordenes_compra WHERE user_id IS NOT NULL)"))
    R.dato("usuarios sin sesiones", Q1("SELECT COUNT(DISTINCT user_id) FROM usuarios WHERE user_id NOT IN (SELECT user_id FROM sesiones_web WHERE user_id IS NOT NULL)"))
    R.dato("usuarios sin órdenes NI sesiones", Q1("SELECT COUNT(DISTINCT user_id) FROM usuarios WHERE user_id NOT IN (SELECT user_id FROM ordenes_compra WHERE user_id IS NOT NULL) AND user_id NOT IN (SELECT user_id FROM sesiones_web WHERE user_id IS NOT NULL)"))
    clases_por(R, "Clases de riesgo de usuarios SIN órdenes", "'sin órdenes'", where="user_id NOT IN (SELECT user_id FROM ordenes_compra WHERE user_id IS NOT NULL)", etiqueta="grupo")
    clases_por(R, "Clases de riesgo de usuarios CON órdenes", "'con órdenes'", where="user_id IN (SELECT user_id FROM ordenes_compra WHERE user_id IS NOT NULL)", etiqueta="grupo")
    clases_por(R, "Clases de riesgo de usuarios SIN sesiones", "'sin sesiones'", where="user_id NOT IN (SELECT user_id FROM sesiones_web WHERE user_id IS NOT NULL)", etiqueta="grupo")


def c16(R):
    tasa_por(R, "Distribución de dias_envio y devolución", "dias_envio", t="ordenes_compra", y="devuelto", etiqueta="dias_envio")
    R.dato("prevalencia de devuelto", Q1("SELECT AVG(devuelto) FROM ordenes_compra"))
    R.dato("órdenes con dias_envio > 9.5", cnt("ordenes_compra", "dias_envio > 9.5"))
    R.dato("dias_envio mínimo / máximo", f"{Q1('SELECT MIN(dias_envio) FROM ordenes_compra')} / {Q1('SELECT MAX(dias_envio) FROM ordenes_compra')}")


def c17(R):
    R.dato("ordenes.user_id sin usuario (ids distintos)", Q1("SELECT COUNT(*) FROM (SELECT DISTINCT user_id u FROM ordenes_compra) WHERE u NOT IN (SELECT user_id FROM usuarios WHERE user_id IS NOT NULL)"))
    R.dato("órdenes con user_id huérfano (filas)", Q1("SELECT COUNT(*) FROM ordenes_compra WHERE user_id NOT IN (SELECT user_id FROM usuarios WHERE user_id IS NOT NULL)"))
    R.dato("sesiones.user_id sin usuario (ids distintos)", Q1("SELECT COUNT(*) FROM (SELECT DISTINCT user_id u FROM sesiones_web) WHERE u NOT IN (SELECT user_id FROM usuarios WHERE user_id IS NOT NULL)"))
    R.dato("sesiones con user_id huérfano (filas)", Q1("SELECT COUNT(*) FROM sesiones_web WHERE user_id NOT IN (SELECT user_id FROM usuarios WHERE user_id IS NOT NULL)"))
    R.dato("user_id nulos en órdenes / sesiones", f"{cnt('ordenes_compra','user_id IS NULL')} / {cnt('sesiones_web','user_id IS NULL')}")
    R.dato("filas de órdenes tras unir con usuarios (esperado = filas actuales si 1 a 1)", Q1("SELECT COUNT(*) FROM ordenes_compra o JOIN usuarios u ON o.user_id=u.user_id"))
    R.dato("filas de órdenes actuales", cnt("ordenes_compra"))
    R.dato("filas de sesiones tras unir con usuarios", Q1("SELECT COUNT(*) FROM sesiones_web s JOIN usuarios u ON s.user_id=u.user_id"))
    R.dato("filas de sesiones actuales", cnt("sesiones_web"))


CHECKS = [
    ("C-01", "calificacion_estrellas (C-01)", c01),
    ("C-02", "total_pagado: centinelas y compras altas (C-02, C-03)", c02),
    ("C-04", "duracion_seg (C-04)", c04),
    ("C-05", "paginas_vistas (C-05)", c05),
    ("C-06", "edad (C-06)", c06),
    ("C-07", "duplicados en usuarios", c07),
    ("C-08", "order_id repetido", c08),
    ("C-09", "session_id repetido", c09),
    ("C-10", "formato de categóricas", c10),
    ("C-11", "nulos vs abandono/devolución/rebote", c11),
    ("C-12", "rebote vs páginas y duración", c12),
    ("C-13", "riesgo_abandono: clases y posible fuga", c13),
    ("C-14", "LTV: exploración de una definición candidata", c14),
    ("C-15", "usuarios sin actividad", c15),
    ("C-16", "envíos y devoluciones", c16),
    ("C-17", "integridad referencial", c17),
]

if __name__ == "__main__":
    ejecutar(BASE, ESQUEMA, CHECKS, "investigar_churn.py")
