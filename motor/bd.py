"""Conexión opcional a la base (MySQL) para extraer la foto del día con las consultas de sql/.

No se usa con los datos sintéticos. Las credenciales salen SOLO de variables de entorno
(ver .env.example); nunca se escriben en el código.
"""
import os
from pathlib import Path
from urllib.parse import quote_plus

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def _req(nombre):
    v = os.getenv(nombre)
    if not v:
        raise RuntimeError(f"Falta la variable de entorno {nombre} (copia .env.example y complétala).")
    return v


def motor_bd():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from sqlalchemy import create_engine
    url = (f"mysql+pymysql://{quote_plus(_req('DB_USER'))}:{quote_plus(_req('DB_PASSWORD'))}"
           f"@{_req('DB_HOST')}:{os.getenv('DB_PORT', '3306')}/{_req('DB_NAME')}")
    return create_engine(url, pool_pre_ping=True)


def consulta(nombre, **params):
    """Lee sql/<nombre>.sql y la ejecuta con parámetros enlazados (nunca con f-strings)."""
    import pandas as pd
    from sqlalchemy import text
    sql = (SQL_DIR / f"{nombre}.sql").read_text(encoding="utf-8")
    with motor_bd().connect() as cx:
        return pd.read_sql(text(sql), cx, params=params)
