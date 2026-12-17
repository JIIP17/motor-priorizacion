"""ETL: limpieza de la extracción del CRM y armado del panel cuenta-mes con etiquetas e historia.

Decisiones de diseño:
- Faltantes como NaN, nunca 0: una edad o un sueldo 0 son "no se sabe", no un valor. Rellenar con 0
  hace que el score cambie cuando llega el dato aunque nada real haya cambiado.
- Se entrena con la FOTO DE INICIO de cada mes y las etiquetas del mes completo: la foto de cierre
  ya trae el resultado de la gestión metido en las variables (fuga de información).
- La historia del cliente sale solo de meses anteriores al de la foto.
"""
import numpy as np
import pandas as pd

from . import config

NA_TEXTOS = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
             "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]


def a_numero(serie):
    """Convierte montos que llegan como texto ('1,234.50', ' 300 ') a float; lo inválido queda NaN."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)
    s = serie.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def limpiar_cuentas(df):
    """Tipos, faltantes y variables derivadas de la tabla cuenta-mes."""
    df = df.copy()
    for c in ["capital", "deuda_total", "monto_campania", "sueldo", "edad", "monto_pago",
              "dias_desde_castigo", "tel_n", "tel_est_max", "tel_con_contacto", "nro_gestiones"]:
        if c in df:
            df[c] = a_numero(df[c])
    df.loc[df["edad"] <= 0, "edad"] = np.nan          # edad 0 = faltante
    df.loc[df["sueldo"] <= 0, "sueldo"] = np.nan      # sueldo 0 = faltante
    for c in config.CAT_VARS:
        df[c] = df[c].astype("string").str.strip().replace(NA_TEXTOS, pd.NA).fillna("NA")
    for c in ["mejor_codigo_inicio", "mejor_codigo_cierre"]:
        df[c] = pd.to_numeric(df[c].replace(NA_TEXTOS, np.nan), errors="coerce")
    df["fecha_pago"] = pd.to_datetime(df["fecha_pago"].replace(NA_TEXTOS, np.nan), errors="coerce")
    df["ratio_deuda_sueldo"] = df["deuda_total"] / df["sueldo"]
    df["periodo"] = pd.PeriodIndex(df["periodo"], freq="M")
    df["negociando"] = df["mejor_codigo_inicio"].isin(config.NEGOCIACION).astype(int)
    df = df.drop_duplicates(["id_cuenta", "periodo"])
    return df


def etiquetas(df, mes_actual):
    """Etiquetas del mes completo. En el mes actual (aún abierto) quedan NaN."""
    abierto = df["periodo"] >= mes_actual
    df["y_pago"] = df["fecha_pago"].notna().astype(float)
    neg_fin = df["mejor_codigo_cierre"].isin(config.NEGOCIACION)
    df["y_neg"] = ((df["negociando"] == 0) & neg_fin).astype(float)
    df.loc[df["negociando"] == 1, "y_neg"] = np.nan          # ya negociaba: no es negociación nueva
    df["T"] = df["gestionado"].astype(float)
    df["y_cont"] = df["contactado"].astype(float)
    df.loc[abierto, ["y_pago", "y_neg", "T", "y_cont"]] = np.nan
    return df


def agregar_historia(df):
    """Variables del cliente en meses anteriores (rezago de 1 mes y acumulados), sin mirar el futuro."""
    df = df.sort_values(["id_cuenta", "periodo"]).copy()
    g = df.groupby("id_cuenta", sort=False)
    mes_n = df["periodo"].dt.year * 12 + df["periodo"].dt.month
    consecutivo = (mes_n - mes_n.groupby(df["id_cuenta"], sort=False).shift(1)) == 1
    previo = {"h_pago": "y_pago", "h_contacto": "y_cont", "h_gestiones": "nro_gestiones"}
    for nuevo, col in previo.items():
        df[nuevo] = g[col].shift(1).where(consecutivo)
    df["h_negociacion"] = g["mejor_codigo_cierre"].shift(1).isin(config.NEGOCIACION).astype(float)
    df.loc[~consecutivo, "h_negociacion"] = np.nan
    df["h_meses_cartera"] = g.cumcount().astype(float)
    df["h_meses_pago"] = g["y_pago"].transform(lambda s: s.fillna(0).shift(1).fillna(0).cumsum())
    return df.reset_index(drop=True)


def construir_panel(ruta_csv):
    """Lee la extracción, limpia y devuelve (panel, mes_actual)."""
    crudo = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
    df = limpiar_cuentas(crudo)
    mes_actual = df["periodo"].max()
    df = etiquetas(df, mes_actual)
    df = agregar_historia(df)
    return df, mes_actual


def matriz(df, columnas=None, niveles=None):
    """Variables numéricas (con NaN) + dummies. Con `columnas`/`niveles` alinea a lo visto en entrenamiento."""
    num = [c for c in config.NUM_VARS + config.HIST_VARS if c in df.columns]
    X = df[num].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).astype("float32")
    C = df[config.CAT_VARS].astype(str)
    if niveles is None:                                   # entrenamiento: fija niveles raros -> "Otros"
        niveles = {}
        for c in config.CAT_VARS:
            vc = C[c].value_counts()
            if len(vc) > config.MAX_NIVELES:
                niveles[c] = set(vc.index[:config.MAX_NIVELES])
    for c, keep in niveles.items():
        C[c] = C[c].where(C[c].isin(keep), "Otros")
    D = pd.get_dummies(C, columns=config.CAT_VARS, dtype="float32")
    X = pd.concat([X, D], axis=1)
    if columnas is not None:
        X = X.reindex(columns=columnas, fill_value=0.0)
    return X, niveles
