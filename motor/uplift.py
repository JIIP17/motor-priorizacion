"""Uplift con T-Learner: ¿a quién le cambia el resultado que lo gestionemos?

Dos modelos de propensión de pago: uno entrenado con cuentas gestionadas (T=1) y otro con no
gestionadas (T=0). El uplift estimado es la diferencia p1(x) - p0(x).

Limitaciones que el reporte debe decir en voz alta:
- La gestión no es aleatoria (se llama más a quien ya respondió), así que p1 - p0 mezcla efecto y
  selección. Las variables de contactabilidad e historia controlan parte del sesgo, no todo.
- Si el grupo de control casi no tiene pagos, p0 no se puede estimar y el uplift no es usable: en
  ese caso se reporta y la priorización se queda con el valor esperado.
La evaluación usa la curva de uplift por deciles en un mes fuera de tiempo: en los deciles de
mayor uplift estimado, la diferencia observada de tasas (gestionados - no gestionados) debe ser mayor.
"""
import numpy as np
import pandas as pd

from . import limpieza
from .modelos import Propension

MIN_PAGOS_CONTROL = 30


class TLearner:
    def fit(self, X, y, T):
        T = np.asarray(T, int); y = np.asarray(y, int)
        self.pagos_control = int(y[T == 0].sum())
        self.m1 = Propension().fit(X[T == 1], y[T == 1])
        self.m0 = Propension().fit(X[T == 0], y[T == 0])
        return self

    @property
    def usable(self):
        return self.pagos_control >= MIN_PAGOS_CONTROL

    def predict(self, X):
        p1, p0 = self.m1.predict(X), self.m0.predict(X)
        return p1 - p0, p1, p0


def uplift_por_decil(uplift, y, T):
    """Diferencia observada de tasas (T=1 menos T=0) por decil de uplift estimado."""
    rk = pd.Series(uplift).rank(ascending=False, method="first").values
    d = np.ceil(rk / len(uplift) * 10).clip(1, 10).astype(int)
    df = pd.DataFrame({"decil": d, "y": y, "T": T})
    g = df.groupby(["decil", "T"])["y"].mean().unstack()
    g = g.reindex(columns=[0, 1])
    return pd.DataFrame({"decil": g.index, "tasa_gestionados": g[1].values, "tasa_control": g[0].values,
                         "uplift_observado": (g[1] - g[0]).values})


def validar(panel, mes_actual):
    """Entrena con los meses anteriores al último cerrado y evalúa en ese mes."""
    meses = sorted(p for p in panel["periodo"].unique() if p < mes_actual)
    if len(meses) < 2:
        return None
    ult = meses[-1]
    tr = panel[(panel["periodo"] < ult) & panel["y_pago"].notna()]
    te = panel[(panel["periodo"] == ult) & panel["y_pago"].notna()]
    Xtr, niv = limpieza.matriz(tr)
    Xte, _ = limpieza.matriz(te, list(Xtr.columns), niv)
    tl = TLearner().fit(Xtr, tr["y_pago"], tr["T"])
    u, _, _ = tl.predict(Xte)
    tabla = uplift_por_decil(u, te["y_pago"].astype(int).values, te["T"].astype(int).values)
    top = tabla.loc[tabla["decil"] <= 3, "uplift_observado"].mean()
    fondo = tabla.loc[tabla["decil"] >= 8, "uplift_observado"].mean()
    return dict(mes=str(ult), usable=tl.usable, pagos_control=tl.pagos_control,
                uplift_obs_top30=float(top), uplift_obs_fondo30=float(fondo), tabla=tabla)
