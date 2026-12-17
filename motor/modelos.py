"""Clasificadores de propensión (pago, negociación, contacto).

Usa XGBoost si está instalado; si no, HistGradientBoosting de scikit-learn (misma familia de
modelos, maneja NaN de forma nativa). Probabilidades calibradas: sin `scale_pos_weight`, porque
inflar la clase positiva sobreestima la tasa real (el valor esperado se usa como monto en soles).
"""
import numpy as np

from . import config

try:
    import xgboost as xgb
except Exception:          # opcional
    xgb = None


def _nuevo_modelo():
    p = config.PARAMS_GBM
    if xgb is not None:
        return xgb.XGBClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                 learning_rate=p["learning_rate"], subsample=p["subsample"],
                                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=p["l2"],
                                 random_state=config.SEMILLA, n_jobs=-1, eval_metric="logloss")
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                          max_iter=p["n_estimators"], l2_regularization=p["l2"],
                                          random_state=config.SEMILLA)


def motor_usado():
    return "XGBoost" if xgb is not None else "HistGradientBoosting (scikit-learn)"


class Propension:
    """Modelo binario con dos salvaguardas: tasa constante si hay muy pocos eventos y
    submuestreo de negativos con peso inverso cuando hay demasiadas filas."""

    def __init__(self):
        self.modelo, self.prior = None, 0.0

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        if y.sum() < config.MIN_POSITIVOS or len(np.unique(y)) < 2:
            self.modelo, self.prior = None, float(y.mean()) if len(y) else 0.0
            return self
        w = None
        if len(y) > config.MAX_FILAS_ENTRENAMIENTO:
            # eventos raros + muchas filas: todos los positivos y una muestra de negativos con
            # peso 1/tasa de muestreo -> mismas probabilidades calibradas, varias veces más rápido
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            k = max(config.MAX_FILAS_ENTRENAMIENTO - len(pos), 1)
            if k < len(neg):
                keep = np.sort(np.r_[pos, np.random.default_rng(config.SEMILLA).choice(neg, k, replace=False)])
                w = np.where(y[keep] == 1, 1.0, len(neg) / k)
                X, y = X.iloc[keep], y[keep]
        self.modelo = _nuevo_modelo().fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        if self.modelo is None:
            return np.full(len(X), self.prior)
        return self.modelo.predict_proba(X)[:, 1]
