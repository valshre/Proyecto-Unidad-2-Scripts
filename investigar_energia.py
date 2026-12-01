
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


# =================================================================== ENERGÍA (SMART GRID)
BASE = "Energia"
ESQUEMA = {
    "lecturas_medidores": ["lectura_id", "substation_id", "zona", "hora_idx", "voltaje_v", "corriente_a", "factor_potencia", "consumo_kwh"],
    "subestaciones": ["substation_id", "zona", "capacidad_mw", "anio_instalacion"],
    "telemetria_clima": ["clima_id", "zona", "hora_idx", "temperatura_c", "humedad_pct", "velocidad_viento"],
}
# voltaje guardado como texto: expresión numérica solo para filas que parecen número
V_OK = "(voltaje_v IS NOT NULL AND trim(voltaje_v) <> '' AND voltaje_v NOT GLOB '*[^0-9.-]*' AND voltaje_v GLOB '*[0-9]*')"
V_NUM = "CAST(voltaje_v AS REAL)"
V_LIMPIO = f"({V_OK} AND {V_NUM} <> -999 AND ABS({V_NUM} - 999999.9) >= 0.001)"


def e01(R):
    R.texto("Cubre E-01 (centinelas en corriente) y E-02 (corrientes altas reales y ceros).")
    num_profile(R, "lecturas_medidores", "corriente_a", dominio=(0, None), extra=[("corrientes > 94.3 A (umbral IQR del diagnóstico)", "corriente_a > 94.3")], qs=(0.01, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999))


def e03(R):
    R.texto("Cubre E-03 (centinelas en factor de potencia) y E-04 (residuales fuera de IQR, posibles >1).")
    num_profile(R, "lecturas_medidores", "factor_potencia", dominio=(-1, 1),
                extra=[("FP > 1 (imposible)", "factor_potencia > 1"), ("FP < 0", "factor_potencia < 0"), ("FP < 0.8095 (límite IQR)", "factor_potencia < 0.8095"),
                       ("FP < 0.90 (penalización CFE)", "factor_potencia < 0.90"), ("FP > 1.0295 (límite IQR)", "factor_potencia > 1.0295")])


def e05(R):
    R.texto("Cubre E-05: centinelas en temperatura y negativos plausibles (el diagnóstico estima ≥154 negativos que no son centinela).")
    num_profile(R, "telemetria_clima", "temperatura_c", dominio=(-273.15, 56.7),
                extra=[("limpios < 0 °C", "temperatura_c < 0"), ("limpios entre −2.47 y 0 °C", "temperatura_c BETWEEN -2.47 AND 0"), ("limpios < −2.47 °C", "temperatura_c < -2.47"),
                       ("limpios < −50 °C", "temperatura_c < -50"), ("limpios > 30 °C", "temperatura_c > 30"), ("limpios > 40 °C", "temperatura_c > 40")])


def e06(R):
    R.texto("Cubre E-06: lecturas por encima de 30 °C (válidas, sin centinelas), por zona. Deben conservarse para la pregunta de temperatura y zonas industriales.")
    L = limpio("temperatura_c")
    R.tabla("Temperatura por zona (zona normalizada; solo valores limpios)", ["zona", "lecturas", "> 30 °C", "% > 30 °C", "promedio °C", "máximo °C"],
            Q(f"SELECT lower(trim(zona)), COUNT(*), SUM(temperatura_c>30), AVG(temperatura_c>30), AVG(temperatura_c), MAX(temperatura_c) FROM telemetria_clima WHERE {L} GROUP BY 1 ORDER BY 1"))
    R.dato("lecturas > 30 °C con zona nula", cnt("telemetria_clima", f"{L} AND temperatura_c > 30 AND zona IS NULL"))
    R.tabla("Lecturas > 30 °C por zona de la subestación (vía clima.zona no nula)", ["zona", "lecturas"], Q(f"SELECT lower(trim(zona)), COUNT(*) FROM telemetria_clima WHERE {L} AND temperatura_c > 30 AND zona IS NOT NULL GROUP BY 1"))


def e07(R):
    R.texto("Cubre E-07: centinelas y valores extremos de humedad.")
    num_profile(R, "telemetria_clima", "humedad_pct", dominio=(0, 100), extra=[("humedad < 17.7 %", "humedad_pct < 17.7"), ("humedad > 92.1 %", "humedad_pct > 92.1"), ("humedad > 100 % (imposible)", "humedad_pct > 100")])


def e08(R):
    R.texto("Cubre E-08: voltaje_v está guardado como TEXTO. Se revisa qué contiene sin convertir nada.")
    R.tabla("Tipo almacenado (typeof)", ["tipo", "filas"], Q("SELECT typeof(voltaje_v), COUNT(*) FROM lecturas_medidores GROUP BY 1"))
    R.dato("nulos", cnt("lecturas_medidores", "voltaje_v IS NULL"))
    R.dato("vacíos o solo espacios", cnt("lecturas_medidores", "voltaje_v IS NOT NULL AND trim(voltaje_v) = ''"))
    R.dato("con espacios al inicio/final", cnt("lecturas_medidores", "voltaje_v IS NOT NULL AND voltaje_v <> trim(voltaje_v)"))
    R.dato("con caracteres no numéricos (letras, comas, símbolos, espacios)", cnt("lecturas_medidores", "voltaje_v IS NOT NULL AND voltaje_v GLOB '*[^0-9.-]*'"))
    R.tabla("Ejemplos de valores no numéricos (más frecuentes)", ["valor (repr)", "filas"], [[repr(v), n] for v, n in Q("SELECT voltaje_v, COUNT(*) FROM lecturas_medidores WHERE voltaje_v IS NOT NULL AND voltaje_v GLOB '*[^0-9.-]*' GROUP BY 1 ORDER BY 2 DESC LIMIT 20")])
    R.dato("convertibles a número", cnt("lecturas_medidores", V_OK))
    R.dato("convertibles = −999", cnt("lecturas_medidores", f"{V_OK} AND {V_NUM} = -999"))
    R.dato("convertibles = 999,999.9", cnt("lecturas_medidores", f"{V_OK} AND ABS({V_NUM} - 999999.9) < 0.001"))
    R.dato("convertibles limpios (no centinela)", cnt("lecturas_medidores", V_LIMPIO))
    if cnt("lecturas_medidores", V_LIMPIO):
        R.dato("mínimo / máximo (limpios convertidos)", f"{fmt(Q1(f'SELECT MIN({V_NUM}) FROM lecturas_medidores WHERE {V_LIMPIO}'))} / {fmt(Q1(f'SELECT MAX({V_NUM}) FROM lecturas_medidores WHERE {V_LIMPIO}'))}")
        R.dato("promedio (limpios convertidos)", Q1(f"SELECT AVG({V_NUM}) FROM lecturas_medidores WHERE {V_LIMPIO}"))
        qs = (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999)
        qd = cuantiles("lecturas_medidores", V_NUM, V_LIMPIO, qs)
        R.tabla("Cuantiles del voltaje convertido", ["cuantil", "voltaje"], [[f"p{q*100:g}", qd.get(q)] for q in qs])
        R.dato("fuera de ±10% de 220 V (198–242 V)", cnt("lecturas_medidores", f"{V_LIMPIO} AND ({V_NUM} < 198 OR {V_NUM} > 242)"))
        R.dato("< 180 V", cnt("lecturas_medidores", f"{V_LIMPIO} AND {V_NUM} < 180"))
        R.dato("> 260 V", cnt("lecturas_medidores", f"{V_LIMPIO} AND {V_NUM} > 260"))
    R.texto("Nota: la tolerancia exacta de la norma NMX-J-098-ANCE no se pudo consultar; ±10% es solo una referencia exploratoria.")


def e09(R):
    R.texto("Cubre E-09: piso en 2.0 de consumo_kwh y su relación con V·I·FP.")
    num_profile(R, "lecturas_medidores", "consumo_kwh", dominio=(0, None), extra=[("consumo exactamente 2.0", "ABS(consumo_kwh - 2.0) < 1e-9"), ("consumo <= 2.0", "consumo_kwh <= 2.0"),
                                                                                  ("consumo > 244.5 (umbral IQR del diagnóstico)", "consumo_kwh > 244.5")])
    base = f"{limpio('corriente_a')} AND {limpio('factor_potencia')} AND {V_LIMPIO}"
    R.dato("filas con consumo, corriente, FP y voltaje limpios", cnt("lecturas_medidores", base))
    R.dato("correlación consumo vs corriente", pearson_sql("lecturas_medidores", "consumo_kwh", "corriente_a", limpio("corriente_a")))
    R.dato("correlación consumo vs factor de potencia", pearson_sql("lecturas_medidores", "consumo_kwh", "factor_potencia", limpio("factor_potencia")))
    R.dato("correlación consumo vs voltaje", pearson_sql("lecturas_medidores", "consumo_kwh", V_NUM, V_LIMPIO))
    R.dato("promedio de V·I·FP/1000 (kW) en filas limpias", Q1(f"SELECT AVG({V_NUM}*corriente_a*factor_potencia/1000.0) FROM lecturas_medidores WHERE {base}"))
    R.dato("promedio de consumo_kwh en esas filas", Q1(f"SELECT AVG(consumo_kwh) FROM lecturas_medidores WHERE {base}"))


def e10(R):
    R.texto("Se analiza lectura_id repetido y, además, si hay varias lecturas para la misma subestación y hora (aunque tengan lectura_id distinto).")
    dup_analysis(R, "lecturas_medidores", "lectura_id", ESQUEMA["lecturas_medidores"], "lecturas_medidores")
    sig = "quote(zona)||quote(voltaje_v)||quote(corriente_a)||quote(factor_potencia)||quote(consumo_kwh)"
    r = Q(f"SELECT COUNT(*), SUM(n), SUM(v = 1) FROM (SELECT COUNT(*) n, COUNT(DISTINCT {sig}) v FROM lecturas_medidores GROUP BY substation_id, hora_idx HAVING COUNT(*) > 1)")[0]
    R.dato("combinaciones (substation_id, hora_idx) con más de 1 lectura", r[0])
    R.dato("filas dentro de esas combinaciones", r[1])
    R.dato("combinaciones con lecturas idénticas en todas las mediciones", r[2])
    R.dato("combinaciones posibles (200 × 26,280 si todas existieran)", Q1("SELECT COUNT(DISTINCT substation_id) * COUNT(DISTINCT hora_idx) FROM lecturas_medidores"))
    R.dato("combinaciones (substation_id, hora_idx) distintas existentes", Q1("SELECT COUNT(*) FROM (SELECT 1 FROM lecturas_medidores GROUP BY substation_id, hora_idx)"))


def e11(R):
    dup_analysis(R, "telemetria_clima", "clima_id", ESQUEMA["telemetria_clima"], "telemetria_clima")


def e12(R):
    for t, c in [("lecturas_medidores", "zona"), ("telemetria_clima", "zona"), ("subestaciones", "zona")]:
        R.texto(f"### {t}.{c}")
        cat_values(R, t, c, limite=20)


def e13(R):
    R.tabla("Combinaciones de nulos en lecturas_medidores (zona, voltaje, corriente, FP)", ["zona nula", "voltaje nulo", "corriente nula", "FP nulo", "filas"],
            Q("SELECT zona IS NULL, voltaje_v IS NULL, corriente_a IS NULL, factor_potencia IS NULL, COUNT(*) FROM lecturas_medidores GROUP BY 1,2,3,4 ORDER BY 5 DESC"))
    R.tabla("Combinaciones de nulos en telemetria_clima (zona, temperatura, humedad)", ["zona nula", "temperatura nula", "humedad nula", "filas"],
            Q("SELECT zona IS NULL, temperatura_c IS NULL, humedad_pct IS NULL, COUNT(*) FROM telemetria_clima GROUP BY 1,2,3 ORDER BY 4 DESC"))
    R.tabla("¿Los nulos dependen del consumo? Consumo promedio según corriente nula", ["corriente nula", "filas", "consumo promedio"], Q("SELECT corriente_a IS NULL, COUNT(*), AVG(consumo_kwh) FROM lecturas_medidores GROUP BY 1"))
    R.tabla("Consumo promedio según FP nulo", ["FP nulo", "filas", "consumo promedio"], Q("SELECT factor_potencia IS NULL, COUNT(*), AVG(consumo_kwh) FROM lecturas_medidores GROUP BY 1"))
    R.tabla("Nulos por tercio del periodo (hora_idx)", ["tercio", "filas", "% corriente nula", "% voltaje nulo", "% FP nulo"],
            Q("SELECT hora_idx/8760, COUNT(*), AVG(corriente_a IS NULL), AVG(voltaje_v IS NULL), AVG(factor_potencia IS NULL) FROM lecturas_medidores GROUP BY 1 ORDER BY 1"))


def e14(R):
    R.texto("Cubre E-14: ¿la zona nula de lecturas puede recuperarse de subestaciones.zona sin ambigüedad? Solo se compara; no se escribe nada.")
    R.dato("subestaciones duplicadas por substation_id (filas − ids distintos)", cnt("subestaciones") - Q1("SELECT COUNT(DISTINCT substation_id) FROM subestaciones"))
    r = Q("SELECT COUNT(*), SUM(l.zona IS NULL AND s.zona IS NOT NULL), SUM(l.zona IS NOT NULL AND lower(trim(l.zona)) = lower(trim(s.zona))), "
          "SUM(l.zona IS NOT NULL AND s.zona IS NOT NULL AND lower(trim(l.zona)) <> lower(trim(s.zona))), SUM(s.substation_id IS NULL) "
          "FROM lecturas_medidores l LEFT JOIN subestaciones s ON l.substation_id = s.substation_id")[0]
    R.dato("filas de lecturas", r[0])
    R.dato("zona nula y subestación con zona (RECUPERABLES por lookup)", r[1])
    R.dato("zona presente y COINCIDE con la de la subestación", r[2])
    R.dato("zona presente y NO coincide con la de la subestación", r[3])
    R.dato("lecturas sin subestación asociada", r[4])
    R.tabla("Pares que no coinciden (zona en lecturas vs zona de la subestación)", ["zona lecturas", "zona subestación", "filas"],
            Q("SELECT lower(trim(l.zona)), lower(trim(s.zona)), COUNT(*) FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id "
              "WHERE l.zona IS NOT NULL AND lower(trim(l.zona)) <> lower(trim(s.zona)) GROUP BY 1,2 ORDER BY 3 DESC LIMIT 15"))
    R.dato("subestaciones con lecturas en más de una zona (normalizada)", Q1("SELECT COUNT(*) FROM (SELECT substation_id FROM lecturas_medidores WHERE zona IS NOT NULL GROUP BY substation_id HAVING COUNT(DISTINCT lower(trim(zona))) > 1)"))
    R.texto("Lectura: si 'NO coincide' es 0, el lookup sería determinista y seguro. Si hay discrepancias, la zona de lecturas no es una propiedad fija de la subestación y no conviene imputarla.")


def e15(R):
    R.texto("Cubre E-15: ¿hay varias filas de clima por zona y hora? ¿Son estaciones distintas (valores distintos) o repeticiones?")
    R.dato("filas de clima con zona nula", cnt("telemetria_clima", "zona IS NULL"))
    R.dato("combinaciones (zona normalizada, hora_idx) distintas", Q1("SELECT COUNT(*) FROM (SELECT 1 FROM telemetria_clima WHERE zona IS NOT NULL GROUP BY lower(trim(zona)), hora_idx)"))
    R.tabla("Cuántas filas hay por combinación (zona, hora)", ["filas en la combinación", "combinaciones"],
            Q("SELECT n, COUNT(*) FROM (SELECT COUNT(*) n FROM telemetria_clima WHERE zona IS NOT NULL GROUP BY lower(trim(zona)), hora_idx) GROUP BY n ORDER BY n"))
    L = limpio("temperatura_c")
    r = Q(f"SELECT COUNT(*), AVG(mx - mn), MAX(mx - mn) FROM (SELECT MAX(temperatura_c) mx, MIN(temperatura_c) mn FROM telemetria_clima WHERE {L} AND zona IS NOT NULL GROUP BY lower(trim(zona)), hora_idx HAVING COUNT(*) > 1)")[0]
    R.dato("combinaciones con ≥2 temperaturas válidas", r[0])
    R.dato("diferencia promedio entre máx y mín de temperatura dentro de la combinación (°C)", r[1])
    R.dato("diferencia máxima (°C)", r[2])
    R.dato("combinaciones donde todas las filas son idénticas (zona, hora, temp, humedad, viento)",
           Q1("SELECT COUNT(*) FROM (SELECT 1 FROM telemetria_clima WHERE zona IS NOT NULL GROUP BY lower(trim(zona)), hora_idx HAVING COUNT(*) > 1 AND COUNT(DISTINCT quote(temperatura_c)||quote(humedad_pct)||quote(velocidad_viento)) = 1)"))
    R.texto("Lectura: diferencias grandes de temperatura dentro de la misma zona y hora sugieren estaciones distintas (se promedian o se eligen por regla); diferencias ≈ 0 sugieren repeticiones.")


def e16(R):
    R.texto("Cubre E-16: no hay fecha de origen para hora_idx. Se muestra qué orígenes (año de inicio) serían compatibles con los años de instalación (lecturas anteriores a la instalación serían imposibles).")
    R.dato("hora_idx mínimo / máximo (lecturas)", f"{Q1('SELECT MIN(hora_idx) FROM lecturas_medidores')} / {Q1('SELECT MAX(hora_idx) FROM lecturas_medidores')}")
    R.dato("hora_idx distintos (lecturas)", Q1("SELECT COUNT(DISTINCT hora_idx) FROM lecturas_medidores"))
    R.dato("hora_idx mínimo / máximo (clima)", f"{Q1('SELECT MIN(hora_idx) FROM telemetria_clima')} / {Q1('SELECT MAX(hora_idx) FROM telemetria_clima')}")
    R.tabla("Subestaciones por año de instalación", ["año", "subestaciones"], Q("SELECT anio_instalacion, COUNT(*) FROM subestaciones GROUP BY 1 ORDER BY 1"))
    R.tabla("Capacidad (MW)", ["capacidad_mw", "subestaciones"], Q("SELECT capacidad_mw, COUNT(*) FROM subestaciones GROUP BY 1 ORDER BY 1"))
    por = Q("SELECT l.substation_id, s.anio_instalacion, l.hora_idx / 8760, COUNT(*) FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id GROUP BY 1,2,3")
    filas = []
    for y0 in range(2015, 2026):
        previas = sum(n for _, ai, bloque, n in por if y0 + bloque < ai)
        subs = len({sid for sid, ai, bloque, n in por if y0 + bloque < ai})
        filas.append([y0, previas, subs])
    R.tabla("Lecturas anteriores a la instalación según el año de origen supuesto de hora_idx = 0 (1 de enero de ese año)", ["año de origen supuesto", "lecturas imposibles", "subestaciones afectadas"], filas)
    R.texto("Lectura: orígenes con 0 lecturas imposibles son compatibles con los datos; cuál es el real debe confirmarlo quien generó la base. (Aproximación por bloques de 8,760 h.)")


def e17(R):
    R.texto("Cubre E-17: no hay etiqueta de sobrecarga. Se EXPLORA la relación entre corriente y capacidad para ayudar a definirla; no se crea ninguna columna.")
    L = limpio("corriente_a")
    qs = (0.5, 0.9, 0.95, 0.99, 0.999)
    qd = cuantiles("lecturas_medidores", "corriente_a", L, qs)
    R.tabla("Cuantiles de corriente (limpia)", ["cuantil", "corriente A"], [[f"p{q*100:g}", qd.get(q)] for q in qs])
    R.tabla("Corriente por capacidad de la subestación", ["capacidad_mw", "lecturas", "corriente promedio", "corriente máxima", "lecturas > 94.3 A", "% > 94.3 A"],
            Q(f"SELECT s.capacidad_mw, COUNT(*), AVG(l.corriente_a), MAX(l.corriente_a), SUM(l.corriente_a > 94.3), AVG(l.corriente_a > 94.3) FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id "
              f"WHERE {limpio('l.corriente_a')} GROUP BY 1 ORDER BY 1"))
    r = Q(f"SELECT COUNT(*), SUM(s.capacidad_mw), SUM(l.corriente_a), SUM(s.capacidad_mw*s.capacidad_mw), SUM(l.corriente_a*l.corriente_a), SUM(s.capacidad_mw*l.corriente_a) "
          f"FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id WHERE {limpio('l.corriente_a')}")[0]
    n, sa, sb, saa, sbb, sab = r
    den = math.sqrt(max(n * saa - sa * sa, 0) * max(n * sbb - sb * sb, 0)) if n else 0
    R.dato("correlación capacidad_mw vs corriente (limpia)", (n * sab - sa * sb) / den if den else None)
    R.tabla("Corriente promedio por hora del día (hora_idx % 24)", ["hora", "lecturas", "corriente promedio"], Q(f"SELECT hora_idx % 24, COUNT(*), AVG(corriente_a) FROM lecturas_medidores WHERE {L} GROUP BY 1 ORDER BY 1"))
    R.tabla("Corriente por zona de la subestación", ["zona", "lecturas", "corriente promedio", "% > 94.3 A"],
            Q(f"SELECT lower(trim(s.zona)), COUNT(*), AVG(l.corriente_a), AVG(l.corriente_a > 94.3) FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id WHERE {limpio('l.corriente_a')} GROUP BY 1"))
    R.dato("lecturas con FP < 0.90 (limpias)", cnt("lecturas_medidores", f"{limpio('factor_potencia')} AND factor_potencia < 0.90"))


def e18(R):
    R.texto("Cubre E-18: velocidad_viento (sin centinelas esperados) y capacidad_mw.")
    num_profile(R, "telemetria_clima", "velocidad_viento", dominio=(0, None), extra=[("viento > 30.2 (umbral IQR del diagnóstico)", "velocidad_viento > 30.2")])
    R.tabla("capacidad_mw: valores", ["capacidad_mw", "subestaciones"], Q("SELECT capacidad_mw, COUNT(*) FROM subestaciones GROUP BY 1 ORDER BY 1"))


def e19(R):
    R.dato("lecturas con substation_id huérfano (filas)", Q1("SELECT COUNT(*) FROM lecturas_medidores WHERE substation_id NOT IN (SELECT substation_id FROM subestaciones WHERE substation_id IS NOT NULL)"))
    R.dato("substation_id distintos en lecturas", Q1("SELECT COUNT(DISTINCT substation_id) FROM lecturas_medidores"))
    R.dato("subestaciones sin ninguna lectura", Q1("SELECT COUNT(*) FROM subestaciones WHERE substation_id NOT IN (SELECT substation_id FROM lecturas_medidores WHERE substation_id IS NOT NULL)"))
    R.dato("substation_id nulos en lecturas", cnt("lecturas_medidores", "substation_id IS NULL"))
    R.dato("filas de lecturas tras unir con subestaciones (esperado = filas actuales si 1 a 1)", Q1("SELECT COUNT(*) FROM lecturas_medidores l JOIN subestaciones s ON l.substation_id = s.substation_id"))
    R.dato("filas de lecturas actuales", cnt("lecturas_medidores"))
    R.dato("subestaciones: filas / ids distintos", f"{cnt('subestaciones')} / {Q1('SELECT COUNT(DISTINCT substation_id) FROM subestaciones')}")


CHECKS = [
    ("E-01", "corriente_a: centinelas, corrientes altas y ceros (E-01, E-02)", e01),
    ("E-03", "factor_potencia: centinelas y posibles >1 (E-03, E-04)", e03),
    ("E-05", "temperatura_c: centinelas y negativos plausibles", e05),
    ("E-06", "temperaturas superiores a 30 °C por zona", e06),
    ("E-07", "humedad_pct", e07),
    ("E-08", "voltaje_v guardado como texto", e08),
    ("E-09", "consumo_kwh: piso en 2.0 y relación con V·I·FP", e09),
    ("E-10", "lectura_id repetido y lecturas repetidas por subestación-hora", e10),
    ("E-11", "duplicados en telemetria_clima", e11),
    ("E-12", "formato de zona", e12),
    ("E-13", "patrón de nulos", e13),
    ("E-14", "recuperación de zona desde subestaciones", e14),
    ("E-15", "granularidad del clima (zona-hora)", e15),
    ("E-16", "hora_idx y año de instalación", e16),
    ("E-17", "exploración para definir sobrecarga crítica", e17),
    ("E-18", "velocidad_viento y capacidad_mw", e18),
    ("E-19", "integridad referencial", e19),
]

if __name__ == "__main__":
    ejecutar(BASE, ESQUEMA, CHECKS, "investigar_energia.py")
