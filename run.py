"""Punto de entrada: genera los datos sintéticos si faltan y corre el motor de punta a punta.

    python run.py              # usa datos/sinteticos/ (los crea si no existen)
    python run.py --regenerar  # vuelve a generar los datos sintéticos
"""
import argparse
import subprocess
import sys

from motor import config, pipeline


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Motor de priorización de cobranza")
    ap.add_argument("--regenerar", action="store_true", help="vuelve a generar los datos sintéticos")
    ap.add_argument("--cuentas", type=int, default=20000)
    a = ap.parse_args()
    if a.regenerar or not (config.DIR_DATOS / "cuentas_mensual.csv").exists():
        subprocess.run([sys.executable, str(config.RAIZ / "datos" / "generar_sinteticos.py"),
                        "--cuentas", str(a.cuentas), "--salida", str(config.DIR_DATOS)], check=True)
    pipeline.correr()


if __name__ == "__main__":
    main()
