"""Scoring y ranking de teléfonos por alcanzabilidad: "si marco este número, ¿contesta una persona?".

Es otra pregunta que la del motor de cuentas ("¿va a pagar?"). Un titular que contesta y dice que
no puede pagar es un TELÉFONO EXCELENTE: la línea funciona y contesta la persona correcta.

Método:
1. Escalera de alcanzabilidad (escalones 1-7) según el mejor resultado del número en el CRM.
2. Dos tests antes de usar una variable en el modelo:
   - contaminación: una categoría que casi no aparece en números vírgenes (nunca marcados) es
     consecuencia del contacto, no lo predice -> se descarta;
   - señal: chi-cuadrado contra "alcanzado", solo sobre números marcados.
3. p_alcance entrenado SOLO con números ya marcados (condicionado a la exposición: las tasas
   crudas mienten porque la mayoría de números nunca se marcó).
4. Score 0-100 en bandas por escalón; dentro de cada banda ordena p_alcance. Un "virgen" va por
   encima de un "apagado": sin evidencia es mejor apuesta que evidencia negativa.
5. Evidencia del IVR (marcador automático): si el IVR contestó, los escalones 4-6 suben a
   "línea viva"; un "revisar número" se anota, pero no hunde el número.
6. Ranking por cuenta determinista, con cascada de desempate.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from .modelos import Propension

ESCALONES = {1: "1. Titular contesta", 2: "2. Tercero contesta", 3: "3. Línea viva, no identificada",
             4: "4. Apagado", 5: "5. No ingresa / ocupado", 6: "6. Virgen (sin dato)", 7: "7. Inválido por IVR"}
BANDAS = {1: (85, 100), 2: (70, 85), 3: (55, 70), 6: (20, 55), 4: (10, 20), 5: (5, 10), 7: (0, 5)}
MAP_CONTACTO = [("TITULAR", ["TITULAR"]), ("CONYUGE", ["CONYUG", "ESPOS"]),
                ("FAMILIAR", ["HERMAN", "HIJO", "HIJA", "PADRE", "MADRE", "FAMILIAR", "PRIMO", "TIO", "SOBRIN"]),
                ("LEGAL_AVAL", ["AVAL", "GARANTE", "LEGAL", "EMPRESA", "TRABAJO", "OFICINA"])]
FEATURES_CAT = ["cc", "tc_grupo", "prefijo", "plan_linea"]
RATIO_CONTAMINADA, MARGEN_CONTAMINADA, UMBRAL_FEATURE = 0.70, 0.15, 0.05
MIN_MARCADOS_POR_CAT = 50
HT_ESCALONES_MOVIBLES = (4, 5, 6)


def _norm(s):
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z ]", " ", s)).strip().upper()


def cat_contacto(s):
    t = _norm(s)
    if t == "":
        return "VACIO"
    if len(t) <= 2:
        return "BASURA"
    for etiqueta, claves in MAP_CONTACTO:
        if any(k in t for k in claves):
            return etiqueta
    return "NOMBRE_PROPIO" if len(t.split()) >= 2 else "OTRO"


def grupo_tc(v):
    """Origen del número (tipo de búsqueda). El 0 va aparte: según la cartera es el mejor o el peor."""
    try:
        v = int(v)
    except (ValueError, TypeError):
        return "SIN_CLASIFICAR"
    return {0: "CERO", 1: "TITULAR"}.get(v, "RELACIONADO" if 2 <= v <= 6 else "TERCERO" if v == 7 else "OTROS_8MAS")


def nivel_telefono(df):
    """Una fila por (cuenta, número) con escalón y variables de carga."""
    d = df.copy()
    d["numero"] = d["numero"].astype("string").str.strip()
    n0 = len(d)
    d = d[d["numero"].str.match(r"^9\d{8}$", na=False)]          # solo celulares de 9 dígitos
    descartados = n0 - len(d)
    d["_cod"] = pd.to_numeric(d["codigo_gestion"], errors="coerce")
    d["_est"] = d["estado_contacto"].map(_norm)
    d["_reg"] = (pd.to_numeric(d["n_registros"], errors="coerce").fillna(0) > 0).astype(int)
    t = (d.groupby(["id_cuenta", "numero"], as_index=False)
          .agg(cod=("_cod", "min"), est=("_est", "first"), tiene_registro=("_reg", "max"),
               orden_carga=("id_telefono", "min"), contacto=("contacto", "first"),
               tipo_busqueda=("tipo_busqueda", "first"), plan_linea=("plan_linea", "first")))
    est, cod = t["est"].fillna(""), t["cod"]
    t["escalon"] = np.select(
        [est.eq("CONTACTO DIRECTO"), est.eq("CONTACTO INDIRECTO"), est.eq("POR DETERMINAR"),
         est.eq("SIN CONTACTO") & cod.eq(1133), est.eq("SIN CONTACTO"), est.eq("SIN GESTION") | cod.eq(1162)],
        [1, 2, 3, 4, 5, 6], default=5).astype(int)
    t["virgen"] = (t["escalon"] == 6).astype(int)
    t["alcanzado"] = t["escalon"].isin([1, 2]).astype(int)
    t["cc"] = t["contacto"].map(cat_contacto)
    t["tc_grupo"] = t["tipo_busqueda"].map(grupo_tc)
    t["plan_linea"] = t["plan_linea"].fillna("").astype(str).replace({"": "NA", "NULL": "NA"})
    t["n_cuentas_mismo_numero"] = t.groupby("numero")["id_cuenta"].transform("nunique")
    t["tel_por_cuenta"] = t.groupby("id_cuenta")["numero"].transform("size")
    t["orden_en_cuenta"] = t.groupby("id_cuenta")["orden_carga"].rank(method="first")
    t["prefijo"] = t["numero"].str[:3].astype(str)
    # números de relleno: pocos dígitos distintos, 6 iguales seguidos o escaleras 123456
    dig = np.frombuffer("".join(t["numero"]).encode("ascii"), dtype=np.uint8).reshape(len(t), 9) - 48
    vent = np.lib.stride_tricks.sliding_window_view
    pocos = (1 + (np.diff(np.sort(dig, axis=1), axis=1) != 0).sum(1)) <= 3
    rep = vent(np.diff(dig, axis=1) == 0, 5, axis=1).all(2).any(1)
    seq = vent(np.diff(dig, axis=1) == 1, 5, axis=1).all(2).any(1)
    t["basura_estructural"] = (pocos | rep | seq | (t["n_cuentas_mismo_numero"] >= 5).values).astype(int)
    t.attrs["descartados"] = descartados
    return t


def test_contaminacion(t, col):
    """Categorías que casi no aparecen entre vírgenes (criterio relativo o absoluto)."""
    base = t["virgen"].mean()
    g = t.groupby(col, observed=True).agg(n=("numero", "size"), pct_virgen=("virgen", "mean"),
                                          marcados=("virgen", lambda s: int((s == 0).sum())))
    g["contaminada"] = (g["pct_virgen"] / base < RATIO_CONTAMINADA) | (g["pct_virgen"] < base - MARGEN_CONTAMINADA)
    return g, set(g.index[~g["contaminada"]])


def test_senal(t, col, alpha=0.01):
    """Chi-cuadrado entre la categoría y 'alcanzado', solo sobre marcados."""
    from scipy.stats import chi2_contingency
    m = t[t["virgen"] == 0]
    vc = m[col].value_counts()
    cats = vc[vc >= MIN_MARCADOS_POR_CAT].index
    if len(cats) < 2:
        return False, float("nan")
    tab = pd.crosstab(m.loc[m[col].isin(cats), col].astype(str), m.loc[m[col].isin(cats), "alcanzado"])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return False, float("nan")
    pv = chi2_contingency(tab)[1]
    return bool(pv < alpha), float(pv)


def filtrar_features(t):
    n_marc = max(int((t["virgen"] == 0).sum()), 1)
    usables, descartadas = {}, []
    for col in FEATURES_CAT:
        rep, ok = test_contaminacion(t, col)
        peso = rep.loc[rep["contaminada"], "marcados"].sum() / n_marc
        if peso > UMBRAL_FEATURE:
            descartadas.append((col, f"contaminada ({peso:.1%} de los marcados)"))
            continue
        senal, pv = test_senal(t, col)
        if not senal:
            descartadas.append((col, f"sin señal (chi2 p={pv:.3f})"))
            continue
        usables[col] = ok
    return usables, descartadas


def _matriz(t, usables, cats_ref=None):
    X = t[["n_cuentas_mismo_numero", "tel_por_cuenta", "orden_en_cuenta", "basura_estructural"]].astype(float)
    X["tel_por_cuenta"] = X["tel_por_cuenta"].clip(upper=40)
    cats = {}
    for col, ok in usables.items():
        s = t[col].astype(str).where(t[col].astype(str).isin(ok), "VACIO")
        top = cats_ref[col] if cats_ref else list(s.value_counts().loc[lambda v: v >= MIN_MARCADOS_POR_CAT].head(15).index)
        cats[col] = top
        s = s.where(s.isin(top), "OTRO")
        for v in top + ["OTRO"]:
            X[f"{col}_{v}"] = (s == v).astype(float).values
    return X.fillna(0).astype("float32"), cats


def p_alcance(t, usables):
    marcados = t[t["virgen"] == 0]
    if len(marcados) < 500 or marcados["alcanzado"].sum() < 50:      # pocos datos: heurística
        h = (t["cc"].eq("TITULAR") * 3 + t["cc"].eq("FAMILIAR") * 2 - t["basura_estructural"] * 3
             - t["orden_en_cuenta"] / 100.0)
        return h.rank(pct=True).values, "heurística (pocos marcados)"
    Xtr, cats = _matriz(marcados, usables)
    Xall, _ = _matriz(t, usables, cats)
    m = Propension().fit(Xtr, marcados["alcanzado"].values)
    return m.predict(Xall.reindex(columns=Xtr.columns, fill_value=0)), f"GBM sobre {len(marcados):,} marcados"


def aplicar_ivr(t, ev):
    """Evidencia del marcador automático: 'contestó' sube a línea viva; 'revisar número' solo se anota."""
    ev = ev.copy()
    ev["fecha"] = pd.to_datetime(ev["fecha"], errors="coerce")
    llamada = ev["canal"].map(_norm).str.contains("LLAMADA")
    obs = ev["observacion"].map(_norm)
    ev["tipo"] = np.select([~llamada, obs.str.startswith("REVISAR NUMERO"), obs.str.startswith("LLAMADA CONTESTADA")],
                           ["", "INVALIDO", "CONTESTO"], default="")
    ult = ev[ev["tipo"] != ""].pivot_table(index="numero", columns="tipo", values="fecha", aggfunc="max")
    ult = ult.reindex(columns=["INVALIDO", "CONTESTO"])
    inv = pd.to_datetime(t["numero"].map(ult["INVALIDO"]))
    viva = pd.to_datetime(t["numero"].map(ult["CONTESTO"]))
    a_viva = viva.notna() & (inv.isna() | (viva >= inv)) & t["escalon"].isin(HT_ESCALONES_MOVIBLES)
    t.loc[a_viva, "escalon"] = 3
    t["estado_ivr"] = np.select([inv.notna() & (viva.isna() | (inv > viva)), viva.notna()],
                                ["IVR inválido " + inv.dt.strftime("%d-%m").fillna(""),
                                 "IVR contestó " + viva.dt.strftime("%d-%m").fillna("")], default="")
    return t, int(a_viva.sum())


def score_y_rank(t, p):
    t = t.copy()
    t["p_alcance"] = p
    score = np.zeros(len(t))
    for esc, (lo, hi) in BANDAS.items():
        m = (t["escalon"] == esc).values
        if m.any():
            score[m] = lo + pd.Series(t.loc[m, "p_alcance"].values).rank(pct=True).values * (hi - lo)
    t["_score_exacto"] = score
    t["score_telefono"] = np.round(score, 1)
    t["_cc_rank"] = t["cc"].map({"TITULAR": 0, "FAMILIAR": 1}).fillna(2)
    orden = [("_score_exacto", False), ("escalon", True), ("_cc_rank", True),
             ("n_cuentas_mismo_numero", True), ("orden_en_cuenta", True), ("numero", True)]
    t = t.sort_values(["id_cuenta"] + [c for c, _ in orden], ascending=[True] + [a for _, a in orden])
    t["rank"] = t.groupby("id_cuenta").cumcount() + 1
    t["escalon_desc"] = t["escalon"].map(ESCALONES)
    return t.drop(columns=["_cc_rank", "_score_exacto"])


def correr(tel, ev=None):
    t = nivel_telefono(tel)
    descartados = t.attrs.get("descartados", 0)
    usables, descartadas = filtrar_features(t)
    p, metodo = p_alcance(t, usables)
    movidos = 0
    if ev is not None and len(ev):
        t, movidos = aplicar_ivr(t, ev)
    t = score_y_rank(t, p)
    info = dict(numeros=len(t), descartados_formato=descartados, metodo=metodo,
                variables_usadas=list(usables), variables_descartadas=descartadas, subidos_por_ivr=movidos,
                cuentas=int(t["id_cuenta"].nunique()))
    return t, info
