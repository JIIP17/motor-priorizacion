"""Validación walk-forward (fuera de tiempo) por mes.

Para cada mes cerrado M (a partir de tener MESES_MIN_ENTRENAMIENTO meses previos) se entrena
solo con meses < M y se evalúa en M. Así se mide lo que pasaría en producción: el modelo nunca
ve el mes que predice. Se compara siempre contra una regla simple del negocio (tipo de inicio de
gestión), porque un AUC alto no sirve si no le gana a la regla que ya se usaba.
"""
import numpy as np
import pandas as pd

from . import config, limpieza, metricas
from .modelos import Propension

REGLA_TIPO = {"Convenio": 3, "Prob. Pago": 2, "Seguimiento": 1}


def regla_tipo(df):
    """Score de la regla de negocio: Convenio > Prob. Pago > Seguimiento > Ilocalizado."""
    return df["tipo_inicio"].map(REGLA_TIPO).fillna(0).astype(float).values


def walk_forward(panel, mes_actual, objetivo="y_pago"):
    meses = sorted(p for p in panel["periodo"].unique() if p < mes_actual)
    pliegues, ultimo = [], None
    for i, mes in enumerate(meses):
        if i < config.MESES_MIN_ENTRENAMIENTO:
            continue
        tr = panel[(panel["periodo"] < mes) & panel[objetivo].notna()]
        te = panel[(panel["periodo"] == mes) & panel[objetivo].notna()]
        Xtr, niv = limpieza.matriz(tr)
        Xte, _ = limpieza.matriz(te, list(Xtr.columns), niv)
        p = Propension().fit(Xtr, tr[objetivo]).predict(Xte)
        y = te[objetivo].astype(int).values
        r = metricas.resumen(y, p, monto=te["monto_pago"].fillna(0).values if objetivo == "y_pago" else None)
        regla = regla_tipo(te)
        r.update(mes=str(mes), meses_entrenamiento=i, auc_regla=metricas.auc(y, regla),
                 lift10_regla=metricas.lift_at(y, regla, .10), confiable=r["eventos"] >= config.MIN_EVENTOS_REPORTE)
        pliegues.append(r)
        ultimo = dict(mes=str(mes), y=y, score=p, regla=regla)
    tabla = pd.DataFrame(pliegues)
    return tabla, ultimo


def imprimir(tabla, nombre):
    print(f"\n=== Walk-forward {nombre} (entrena con meses anteriores, evalúa el mes) ===")
    for _, r in tabla.iterrows():
        lo, hi = r["auc_ic95"]
        aviso = "" if r["confiable"] else "  << pocos eventos"
        print(f"  {r['mes']}: AUC {r['auc']:.3f} (IC95 {lo:.2f}-{hi:.2f}) | Lift@10 {r['lift10']:.2f}x"
              f" | captura top20 {r['captura20']:.0%} | regla AUC {r['auc_regla']:.3f}"
              f" | eventos {r['eventos']:,}/{r['n']:,}{aviso}")
    print(f"  Promedio: AUC {np.nanmean(tabla['auc']):.3f} vs regla {np.nanmean(tabla['auc_regla']):.3f}"
          f" | Lift@10 {tabla['lift10'].mean():.2f}x vs regla {tabla['lift10_regla'].mean():.2f}x")
