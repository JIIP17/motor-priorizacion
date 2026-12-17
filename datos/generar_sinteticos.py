"""Genera datos SINTÉTICOS de una cartera de cobranza para correr el motor de punta a punta.

Nada de esto viene de datos reales: es una simulación con una propensión latente por cliente,
efecto heterogéneo de la gestión (para que el uplift tenga algo que encontrar) y los defectos
típicos de una extracción del CRM (textos "NULL", edad 0, sueldo 0, montos como texto).

Salidas en datos/sinteticos/:
  cuentas_mensual.csv  una fila por cuenta y mes: foto de inicio de mes + lo que pasó en el mes
  telefonos.csv        teléfonos de cada cuenta con su mejor resultado de gestión
  ivr_eventos.csv      eventos de marcación automática (IVR) por número

Uso:  python datos/generar_sinteticos.py [--cuentas 20000] [--meses 8] [--semilla 7]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent / "sinteticos"

PRODUCTOS = ["Tarjeta de credito", "Prestamo personal", "Vehicular", "Capital de trabajo",
             "Linea paralela", "Consumo convenio"]
SEGMENTOS = ["Convenio", "CPP1", "CPP_M2", "SinAsignar"]
PLANES = ["PREPAGO", "POSTPAGO", ""]
COD_NEG = [1111, 1112, 1113, 1114, 1115, 1117, 1119]
COD_CONTACTO_SIN_NEG = [1120, 1121, 1122, 1123, 1124, 1125, 1126, 1127, 1128]
COD_SIN_CONTACTO = [1131, 1132, 1133, 1134]
ESTADOS = {5: "Contacto Directo", 4: "Contacto Indirecto", 3: "Por Determinar",
           2: "Sin Contacto", 1: "Sin Gestion"}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def generar(n=20000, meses=8, semilla=7):
    rng = np.random.default_rng(semilla)
    # ---------------- atributos fijos de la cuenta
    a = rng.normal(0, 1, n)                                         # disposición a pagar (no observada)
    producto = rng.choice(PRODUCTOS, n, p=[.34, .26, .08, .12, .1, .1])
    segmento = rng.choice(SEGMENTOS, n, p=[.15, .3, .25, .3])
    plan = rng.choice(PLANES, n, p=[.55, .15, .30])
    edad = np.clip(rng.normal(44, 12, n), 20, 80).round()
    sueldo = np.round(np.exp(rng.normal(7.6 + 0.25 * a, 0.5, n)), 0)
    capital = np.round(np.exp(rng.normal(8.3 - 0.2 * a, 0.9, n)), 2)
    deuda = np.round(capital * rng.uniform(1.1, 1.9, n), 2)
    dias_castigo0 = rng.integers(30, 2400, n)
    tel_n = rng.integers(0, 7, n)
    tel_est_max = np.where(tel_n == 0, 1, np.clip(np.round(3 + 0.8 * a + rng.normal(0, 1.1, n)), 1, 5)).astype(int)
    tel_con_contacto = np.where(tel_est_max >= 4, rng.integers(1, np.maximum(tel_n, 1) + 1), 0)
    descuento = rng.uniform(0.3, 0.75, n)
    entrada = rng.choice(meses, n, p=np.r_[0.6, np.full(meses - 1, 0.4 / (meses - 1))])  # mes en que entra

    # efecto real de gestionar (heterogéneo): mayor si el teléfono responde y si es convenio
    efecto = 0.15 + 0.7 * (tel_est_max >= 4) + 0.5 * (segmento == "Convenio") - 0.3 * (a > 1.2)

    periodos = pd.period_range("2026-01", periods=meses, freq="M")
    filas = []
    negociando = np.zeros(n, bool); contacto_prev = np.zeros(n, bool); activo = np.ones(n, bool)
    for k, per in enumerate(periodos):
        en = activo & (entrada <= k)
        idx = np.where(en)[0]
        m = len(idx)
        neg0 = negociando[idx]
        tipo = np.where(neg0, rng.choice(["Prob. Pago", "Convenio"], m),
                        np.where(contacto_prev[idx], "Seguimiento", "Ilocalizado"))
        cod_ini = np.where(neg0, rng.choice(COD_NEG, m),
                           np.where(contacto_prev[idx], rng.choice(COD_CONTACTO_SIN_NEG, m),
                                    np.where(rng.random(m) < .5, rng.choice(COD_SIN_CONTACTO, m), 0)))
        # gestión del mes (no aleatoria: se llama más a quien ya respondió)
        T = rng.random(m) < sig(-0.6 + 0.9 * (tipo != "Ilocalizado") + 0.35 * (tel_est_max[idx] - 3))
        cont = T & (rng.random(m) < sig(-1.0 + 0.7 * (tel_est_max[idx] - 3) + 0.4 * a[idx]))
        neg_new = ~neg0 & (rng.random(m) < sig(-3.4 + 0.9 * a[idx] + 0.6 * contacto_prev[idx]
                                                 + 1.4 * cont + 0.2 * np.log(deuda[idx] / 5000)))
        logit = (-4.6 + 1.0 * a[idx] + 1.6 * neg0 + 1.3 * neg_new + 0.5 * (segmento[idx] == "Convenio")
                 + T * efecto[idx] - 0.15 * np.log(deuda[idx] / 5000))
        paga = rng.random(m) < sig(logit)
        dia = rng.integers(2, per.days_in_month + 1, m)
        fecha_pago = np.where(paga, [f"{per.year}-{per.month:02d}-{d:02d}" for d in dia], "")
        monto_pago = np.where(paga, np.round(deuda[idx] * descuento[idx] * rng.uniform(.3, 1.0, m), 2), np.nan)
        cod_fin = np.where(neg0 | neg_new, rng.choice(COD_NEG, m),
                           np.where(cont, rng.choice(COD_CONTACTO_SIN_NEG, m), cod_ini))
        n_gest = np.where(T, rng.poisson(4, m) + 1, 0)

        # defectos de extracción: edad 0, sueldo 0, textos nulos, montos como texto
        e = edad[idx].copy(); e[rng.random(m) < .08] = 0
        s = sueldo[idx].copy(); s[rng.random(m) < .25] = 0
        pl = plan[idx].astype(object); pl[rng.random(m) < .05] = "NULL"
        filas.append(pd.DataFrame({
            "id_cuenta": [f"C{i:06d}" for i in idx], "periodo": str(per),
            "producto": producto[idx], "segmento": segmento[idx], "plan_linea": pl,
            "tipo_inicio": tipo, "edad": e, "sueldo": s,
            "capital": [f"{v:,.2f}" for v in capital[idx]], "deuda_total": deuda[idx],
            "monto_campania": np.round(deuda[idx] * descuento[idx], 2),
            "dias_desde_castigo": dias_castigo0[idx] + 30 * k,
            "tel_n": tel_n[idx], "tel_est_max": tel_est_max[idx], "tel_con_contacto": tel_con_contacto[idx],
            "mejor_codigo_inicio": np.where(cod_ini > 0, cod_ini.astype(str), "NULL"),
            "gestionado": T.astype(int), "nro_gestiones": n_gest, "contactado": cont.astype(int),
            "mejor_codigo_cierre": np.where(cod_fin > 0, cod_fin.astype(str), ""),
            "fecha_pago": fecha_pago, "monto_pago": monto_pago,
        }))
        # estado para el mes siguiente; cuentas que pagan mucho salen de la cartera
        negociando[idx] = (neg0 | neg_new) & ~(paga & (rng.random(m) < .6))
        contacto_prev[idx] = cont | (contacto_prev[idx] & (rng.random(m) < .5))
        activo[idx[paga & (rng.random(m) < .5)]] = False
    cuentas = pd.concat(filas, ignore_index=True)
    # el último mes es "hoy": la foto de inicio existe, el resultado del mes todavía no
    hoy = cuentas["periodo"] == str(periodos[-1])
    cuentas.loc[hoy, ["gestionado", "nro_gestiones", "contactado"]] = 0
    cuentas.loc[hoy, ["mejor_codigo_cierre", "fecha_pago"]] = ""
    cuentas.loc[hoy, "monto_pago"] = np.nan

    # ---------------- teléfonos (de la foto de hoy)
    ult = cuentas[hoy].reset_index(drop=True)
    j = ult.index.repeat(np.clip(ult["tel_n"], 1, None))
    tel = ult.loc[j, ["id_cuenta", "tel_est_max", "plan_linea"]].reset_index(drop=True)
    q = len(tel)
    tel["numero"] = ["9" + "".join(map(str, d)) for d in rng.integers(0, 10, (q, 8))]
    basura = rng.random(q) < .02                                  # números de relleno típicos
    tel.loc[basura, "numero"] = rng.choice(["999999999", "912345678", "900000000"], basura.sum())
    tel.loc[rng.random(q) < .01, "numero"] = "12345"             # formato inválido
    tel["contacto"] = rng.choice(["TITULAR", "Titular", "HERMANA", "ESPOSO", "AVAL", "", "XX",
                                  "OFICINA", "NOMBRE APELLIDO"], q, p=[.35, .1, .1, .08, .04, .2, .03, .05, .05])
    tel["tipo_busqueda"] = rng.choice([0, 1, 2, 3, 7, 9], q, p=[.05, .45, .2, .1, .1, .1])
    titular = tel["contacto"].str.upper().eq("TITULAR").values
    familiar = tel["contacto"].isin(["HERMANA", "ESPOSO"]).values
    marcado = rng.random(q) < .55                     # marcado o no: independiente del origen del número
    p_alc = sig(-1.0 + 0.5 * (tel["tel_est_max"].values - 3) + 0.9 * titular + 0.4 * familiar
                - 0.6 * (tel["tipo_busqueda"].values == 7) - 2.5 * basura)
    alc = marcado & (rng.random(q) < p_alc)
    est = pd.Series(np.where(~marcado, 1, np.where(alc, np.where(titular & (rng.random(q) < .8), 5, 4),
                                                   rng.choice([3, 2, 2], q))))
    tel["estado_contacto"] = est.map(ESTADOS)
    tel["codigo_gestion"] = np.select([est == 5, est == 4, est == 3, est == 2],
                                      [rng.choice(COD_CONTACTO_SIN_NEG + COD_NEG, q), 1128,
                                       rng.choice([1131, 1132], q), rng.choice([1133, 1134], q)], 1162)
    tel["n_registros"] = np.where(est > 1, rng.poisson(3, q), 0)
    tel["id_telefono"] = np.arange(1, q + 1)
    tel = tel.drop(columns=["tel_est_max"])

    # ---------------- eventos de IVR de los últimos 90 días
    v = tel.sample(frac=.35, random_state=semilla)
    fin = periodos[-1].start_time
    ev = pd.DataFrame({
        "numero": v["numero"].values,
        "fecha": (fin - pd.to_timedelta(rng.integers(1, 90, len(v)), unit="D")).strftime("%Y-%m-%d"),
        "canal": rng.choice(["Llamada", "SMS"], len(v), p=[.85, .15]),
        "observacion": rng.choice(["llamada contestada", "revisar numero", "buzon", "no responde"],
                                  len(v), p=[.35, .2, .25, .2]),
        "resultado": rng.choice(["No Contesta", "Numero No Valido", "Contacto Directo"], len(v), p=[.6, .25, .15]),
    })
    return cuentas, tel, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cuentas", type=int, default=20000)
    ap.add_argument("--meses", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--salida", default=str(DIR))
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    cuentas, tel, ev = generar(a.cuentas, a.meses, a.semilla)
    cuentas.to_csv(out / "cuentas_mensual.csv", index=False, encoding="utf-8")
    tel.to_csv(out / "telefonos.csv", index=False, encoding="utf-8")
    ev.to_csv(out / "ivr_eventos.csv", index=False, encoding="utf-8")
    print(f"[sinteticos] {len(cuentas):,} filas cuenta-mes, {len(tel):,} telefonos, {len(ev):,} eventos IVR -> {out}")


if __name__ == "__main__":
    main()
