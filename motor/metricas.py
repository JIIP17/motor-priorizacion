"""Métricas de ranking para listas de gestión: AUC (con IC bootstrap), Lift@k, captura y curva de ganancia."""
import numpy as np
import pandas as pd


def auc(y, s):
    """AUC por rangos (Mann-Whitney U); empates promediados. NaN si falta una de las dos clases."""
    y = np.asarray(y, int); s = np.asarray(s, float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().values
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_ic(y, s, B=300, semilla=7):
    """Intervalo de confianza 95 % del AUC por bootstrap estratificado."""
    y = np.asarray(y, int); s = np.asarray(s, float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(semilla)
    vals = [auc(y[i], s[i]) for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def captura(y, s, k=0.20, pesos=None):
    """% de los eventos (o del monto, con `pesos`) que cae en el k % superior del ranking."""
    y = np.asarray(y, float) * (1.0 if pesos is None else np.asarray(pesos, float))
    top = np.argsort(-np.asarray(s, float), kind="mergesort")[:max(1, int(len(y) * k))]
    return float(y[top].sum() / max(y.sum(), 1e-12))


def lift_at(y, s, k=0.10):
    """Lift@k: tasa de eventos en el k % superior / tasa global."""
    return captura(y, s, k) / k


def deciles(y, s):
    """Tasa y lift por decil de score (decil 1 = 10 % con score más alto)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    rk = pd.Series(s).rank(ascending=False, method="first").values
    d = np.ceil(rk / len(s) * 10).clip(1, 10).astype(int)
    tasa = y.mean() if len(y) else 0
    t = pd.DataFrame({"decil": d, "y": y}).groupby("decil")["y"].agg(["size", "sum", "mean"])
    t.columns = ["cuentas", "eventos", "tasa"]
    t["lift"] = t["tasa"] / tasa if tasa else 0.0
    return t.reset_index()


def curva_ganancia(y, s, puntos=101):
    """(fracción gestionada, fracción de eventos capturada) para graficar la curva de ganancia."""
    y = np.asarray(y, float)
    orden = np.argsort(-np.asarray(s, float), kind="mergesort")
    acum = np.r_[0, np.cumsum(y[orden])] / max(y.sum(), 1e-12)
    x = np.linspace(0, 1, puntos)
    return x, np.interp(x * len(y), np.arange(len(y) + 1), acum)


def resumen(y, s, monto=None):
    """Paquete estándar de métricas de un score contra un resultado binario."""
    y = np.asarray(y, int)
    lo, hi = auc_ic(y, s)
    r = dict(n=int(len(y)), eventos=int(y.sum()), tasa=float(y.mean()) if len(y) else 0.0,
             auc=auc(y, s), auc_ic95=(lo, hi), lift10=lift_at(y, s, .10), lift20=lift_at(y, s, .20),
             captura20=captura(y, s, .20))
    if monto is not None:
        r["captura20_monto"] = captura(y, s, .20, pesos=monto)
    return r
