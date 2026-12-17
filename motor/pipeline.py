"""Corrida completa: panel -> validación walk-forward -> modelos finales -> score de hoy -> P1-P4 ->
uplift -> ranking de teléfonos -> reporte, métricas y gráficos."""
import json

import numpy as np
import pandas as pd

from . import config, cuadrantes, graficos, limpieza, metricas, telefonos, uplift, validacion
from .modelos import Propension, motor_usado


def correr(dir_datos=None, dir_salida=None, dir_docs=None):
    dir_datos = dir_datos or config.DIR_DATOS
    dir_salida = dir_salida or config.DIR_SALIDA
    dir_docs = dir_docs or config.DIR_DOCS
    dir_salida.mkdir(parents=True, exist_ok=True); dir_docs.mkdir(parents=True, exist_ok=True)
    print(f"Motor de priorización · clasificador: {motor_usado()}")

    # ---- 1. ETL
    panel, mes_actual = limpieza.construir_panel(dir_datos / "cuentas_mensual.csv")
    cerrados = panel[panel["periodo"] < mes_actual]
    print(f"Panel: {len(panel):,} filas cuenta-mes | meses cerrados: {cerrados['periodo'].nunique()} | hoy: {mes_actual}")

    # ---- 2. Validación walk-forward
    wf_pago, ult = validacion.walk_forward(panel, mes_actual, "y_pago")
    validacion.imprimir(wf_pago, "p_pago")
    wf_neg, _ = validacion.walk_forward(panel, mes_actual, "y_neg")
    validacion.imprimir(wf_neg, "p_negociacion")

    # ---- 3. Modelos finales con todos los meses cerrados
    X, niv = limpieza.matriz(cerrados)
    cols = list(X.columns)
    ok_p, ok_n, gest = cerrados["y_pago"].notna(), cerrados["y_neg"].notna(), cerrados["T"] == 1
    m_pago = Propension().fit(X[ok_p.values], cerrados.loc[ok_p, "y_pago"])
    m_neg = Propension().fit(X[ok_n.values], cerrados.loc[ok_n, "y_neg"])
    m_cont = Propension().fit(X[gest.values], cerrados.loc[gest, "y_cont"])   # condicionado a ser gestionado

    # ---- 4. Score de hoy y cuadrantes
    hoy = panel[panel["periodo"] == mes_actual].copy()
    Xh, _ = limpieza.matriz(hoy, cols, niv)
    hoy["p_pago"] = m_pago.predict(Xh)
    hoy["p_negociacion"] = m_neg.predict(Xh)
    hoy["p_contacto"] = m_cont.predict(Xh)
    monto = hoy["monto_campania"].where(hoy["monto_campania"] > 0, hoy["deuda_total"]).fillna(0)
    hoy["valor_esperado"] = hoy["p_pago"] * monto
    hoy["valor_negociacion"] = hoy["p_negociacion"] * monto
    hoy["en_seguimiento"] = hoy["negociando"]
    hoy["cuadrante"], hoy["motivo"] = cuadrantes.asignar_cuadrantes(hoy, config.P1_MAX_CUENTAS)

    # ---- 5. Uplift (T-Learner)
    up = uplift.validar(panel, mes_actual)
    tl = uplift.TLearner().fit(X[ok_p.values], cerrados.loc[ok_p, "y_pago"], cerrados.loc[ok_p, "T"])
    hoy["uplift_gestion"], _, _ = tl.predict(Xh)

    # ---- 6. Teléfonos
    tel = pd.read_csv(dir_datos / "telefonos.csv", dtype={"numero": str})
    ivr_ruta = dir_datos / "ivr_eventos.csv"
    ev = pd.read_csv(ivr_ruta, dtype={"numero": str}) if ivr_ruta.exists() else None
    rank_tel, info_tel = telefonos.correr(tel, ev)

    # ---- 7. Salidas
    cols_out = ["id_cuenta", "cuadrante", "motivo", "p_pago", "p_negociacion", "p_contacto",
                "valor_esperado", "valor_negociacion", "uplift_gestion", "en_seguimiento"]
    hoy[cols_out].sort_values("valor_negociacion", ascending=False).to_csv(
        dir_salida / "prioridades_hoy.csv", index=False, encoding="utf-8")
    rank_tel[["id_cuenta", "numero", "rank", "score_telefono", "escalon_desc", "p_alcance", "estado_ivr"]].to_csv(
        dir_salida / "ranking_telefonos.csv", index=False, encoding="utf-8")

    titulo = f"Curva de ganancia · p_pago · mes {ult['mes']} fuera de tiempo (datos sintéticos)"
    graficos.curva_ganancia(ult["y"], ult["score"], ult["regla"], titulo, dir_docs / "curva_ganancia.png")
    graficos.lift_deciles(ult["y"], ult["score"], f"Lift por decil · p_pago · mes {ult['mes']} (datos sintéticos)",
                          dir_docs / "lift_deciles.png")

    distrib = hoy["cuadrante"].value_counts().sort_index()
    resumen = dict(
        clasificador=motor_usado(), mes_actual=str(mes_actual), cuentas_hoy=int(len(hoy)),
        walk_forward_pago=wf_pago.drop(columns=[]).to_dict("records"),
        walk_forward_negociacion=wf_neg.to_dict("records"),
        cuadrantes={k: int(v) for k, v in distrib.items()},
        pagadores_esperados_mes=float(hoy["p_pago"].sum()),
        uplift=None if up is None else {k: v for k, v in up.items() if k != "tabla"},
        telefonos=info_tel,
    )
    with open(dir_salida / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())

    print("\n=== Cuadrantes de hoy ===")
    for q, n in distrib.items():
        print(f"  {q}: {n:,} cuentas ({n / len(hoy):.0%})")
    print(f"  En seguimiento (van a P1): {int(hoy['en_seguimiento'].sum()):,} | pagadores esperados en el mes: {hoy['p_pago'].sum():.0f}")
    if up is not None:
        estado = "usable" if up["usable"] else "NO usable (pocos pagos en el control)"
        print(f"\n=== Uplift T-Learner (validado en {up['mes']}) === {estado}")
        print(f"  Uplift observado en el 30 % con mayor uplift estimado: {up['uplift_obs_top30']:+.3f}"
              f" | en el 30 % inferior: {up['uplift_obs_fondo30']:+.3f}")
    print(f"\n=== Teléfonos === {info_tel['numeros']:,} números de {info_tel['cuentas']:,} cuentas"
          f" | {info_tel['metodo']} | descartados por formato: {info_tel['descartados_formato']}"
          f" | subidos a línea viva por IVR: {info_tel['subidos_por_ivr']:,}")
    print(f"  Variables usadas: {info_tel['variables_usadas']} | descartadas: {info_tel['variables_descartadas']}")
    print(f"\nSalidas: {dir_salida} | gráficos: {dir_docs}")
    return resumen
