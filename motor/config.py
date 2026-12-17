"""Configuración del motor: parámetros de modelado y rutas leídas de variables de entorno."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Rutas (sobrescribibles con variables de entorno; ver .env.example)
DIR_DATOS = Path(os.environ.get("MOTOR_DIR_DATOS") or RAIZ / "datos" / "sinteticos")
DIR_SALIDA = Path(os.environ.get("MOTOR_DIR_SALIDA") or RAIZ / "salidas")
DIR_DOCS = RAIZ / "docs"

# Códigos de tipificación del CRM (catálogo genérico de gestión de cobranza)
NEGOCIACION = {1111, 1112, 1113, 1114, 1115, 1117, 1119}   # compromiso / promesa / convenio
CONTACTO_EFECTIVO = set(range(1111, 1131))                  # se habló con una persona

# Variables del modelo de cuentas
NUM_VARS = ["capital", "deuda_total", "sueldo", "edad", "monto_campania", "ratio_deuda_sueldo",
            "dias_desde_castigo", "tel_n", "tel_est_max", "tel_con_contacto"]
HIST_VARS = ["h_pago", "h_negociacion", "h_contacto", "h_gestiones", "h_meses_cartera", "h_meses_pago"]
CAT_VARS = ["producto", "tipo_inicio", "segmento", "plan_linea"]
MAX_NIVELES = 40          # categorías con más niveles: los 40 más frecuentes, el resto a "Otros"

# Entrenamiento
SEMILLA = 42
MIN_POSITIVOS = 5                     # por debajo, el submodelo usa una tasa constante
MAX_FILAS_ENTRENAMIENTO = 300_000     # por encima: submuestreo de negativos con peso
PARAMS_GBM = dict(max_depth=3, learning_rate=0.05, n_estimators=300, l2=5.0, subsample=0.8)

# Priorización
CORTES_CUADRANTE = (0.20, 0.40, 0.70)  # P1 = 20 % de mayor valor, P2 = 20-40 %, P3 = 40-70 %, P4 = resto
P1_MAX_CUENTAS = int(os.environ.get("MOTOR_P1_MAX") or 0) or None   # tope de capacidad del equipo
SEGUIMIENTO_A_P1 = True               # cuentas negociando o con alarma pendiente van a P1

# Validación
MIN_EVENTOS_REPORTE = 10              # por debajo, el AUC se marca como no confiable
MESES_MIN_ENTRENAMIENTO = 2           # walk-forward: meses cerrados mínimos antes del primer pliegue
