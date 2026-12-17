import numpy as np
from sklearn.metrics import roc_auc_score

from motor import metricas
from motor.cuadrantes import asignar_cuadrantes


def test_auc_igual_a_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.normal(size=500) + y
    assert abs(metricas.auc(y, s) - roc_auc_score(y, s)) < 1e-9


def test_lift_score_perfecto():
    y = np.r_[np.ones(10), np.zeros(90)]
    s = np.r_[np.ones(10), np.zeros(90)]
    assert metricas.lift_at(y, s, 0.10) == 10.0
    assert metricas.captura(y, s, 0.10) == 1.0


def test_seguimiento_va_a_p1():
    import pandas as pd
    df = pd.DataFrame({"valor_negociacion": [0.0, 5.0, 10.0, 1.0, 2.0], "en_seguimiento": [1, 0, 0, 0, 0]})
    q, _ = asignar_cuadrantes(df)
    assert q[0] == "P1" and q[2] == "P1"


if __name__ == "__main__":
    for nombre, f in list(globals().items()):
        if nombre.startswith("test_"):
            f(); print("ok", nombre)
