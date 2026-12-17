"""Triage P1-P4 por valor esperado de negociación, con capa de seguimiento y tope de capacidad."""
import numpy as np
import pandas as pd

from . import config


def asignar_cuadrantes(df, p1_max=None):
    """P1 = 20 % de mayor valor (p_negociacion x monto), P2 = 20-40 %, P3 = 40-70 %, P4 = resto.

    - Las cuentas en seguimiento (negociación activa o alarma pendiente) van a P1 siempre: la
      alarma nace de la gestión y el modelo se usa para ordenar las cuentas "frías".
    - p1_max limita P1 a la capacidad del equipo; las que sobran pasan a P2.
    Devuelve (cuadrante, motivo).
    """
    val = pd.Series(np.asarray(df["valor_negociacion"], float)).fillna(0)
    r = val.rank(ascending=False, pct=True, method="first").values
    c1, c2, c3 = config.CORTES_CUADRANTE
    seg = (np.asarray(df["en_seguimiento"]) == 1) if config.SEGUIMIENTO_A_P1 else np.zeros(len(df), bool)
    en_p1 = r <= c1
    txt_p1 = "valor de negociación alto (20 % superior)"
    if p1_max:
        pos = val.where(~seg, -np.inf).rank(ascending=False, method="first").values
        en_p1 = en_p1 & (pos <= max(int(p1_max) - int(seg.sum()), 0))
        txt_p1 = f"valor de negociación alto (las {int(p1_max):,} de mayor valor)"
    cond = [val.values <= 0, en_p1, r <= c2, r <= c3]
    q = np.select(cond, ["P4", "P1", "P2", "P3"], default="P4")
    mot = np.select(cond, ["sin valor", txt_p1, "valor medio-alto", "valor medio"], default="valor bajo")
    if config.SEGUIMIENTO_A_P1:
        q = np.where(seg, "P1", q)
        mot = np.where(seg, "en seguimiento (negociación o alarma)", mot)
    return q, mot
