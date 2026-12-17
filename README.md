# Motor de priorización de cobranza

Priorización nocturna de cuentas y teléfonos para un equipo de cobranza: a quién llamar primero,
a qué número y cuánto se espera recuperar. Propensión de pago y de negociación, contactabilidad,
valor esperado, uplift (T-Learner), validación walk-forward y ranking de teléfonos con evidencia del IVR.

> **English summary.** Nightly prioritization engine for a debt-collection team. It scores every
> account with gradient-boosted propensity models (payment, negotiation, contact), turns them into
> expected value and P1–P4 work queues, estimates the uplift of contacting each account with a
> T-Learner, and ranks each account's phone numbers by reachability (with automatic-dialer evidence).
> Models are validated month by month out of time (walk-forward) and always compared against the
> business rule they replace. The repo runs end to end on **synthetic data** (`python run.py`).

Autor: **Jose Luis Lipa Cerna** — Ingeniero Mecatrónico y Científico de Datos.
Es una versión para portafolio de un sistema que diseñé y operé en producción; el código está
reducido a lo esencial, sin datos reales ni nombres de la operación.

---

## El problema

Una cartera de cobranza tiene decenas o cientos de miles de cuentas y un equipo que puede gestionar
una fracción cada semana. La regla habitual ("primero los que ya prometieron, luego los que
contestan") deja fuera a muchas cuentas frías que sí pagarían, y además cada cuenta tiene varios
teléfonos, la mayoría nunca marcados o ya inválidos. Cada noche hay que responder:

1. **¿Qué cuentas trabajar mañana?** — orden por valor esperado y colas P1–P4 con tope de capacidad.
2. **¿A qué número llamar primero?** — ranking de teléfonos por probabilidad de que conteste una persona.
3. **¿Funciona mejor que la regla actual?** — medido fuera de tiempo, mes a mes, con intervalos de confianza.

## Enfoque

### Cuentas (`motor/limpieza.py`, `motor/modelos.py`, `motor/cuadrantes.py`)
- **Panel cuenta-mes con la foto de INICIO de mes** y etiquetas del mes completo. Entrenar con la foto
  de cierre mete el resultado de la gestión en las variables (fuga de información).
- **Faltantes como NaN, nunca 0**: una edad 0 no es "0 años". El modelo de árboles los maneja de forma nativa.
- **Historia del cliente** solo de meses anteriores: pagó el mes pasado, negociaba, contacto, gestiones,
  meses en cartera, meses con pago.
- Tres modelos de *gradient boosting* (XGBoost si está instalado; si no, `HistGradientBoosting`):
  - `p_pago` — paga en el mes;
  - `p_negociacion` — aparece una negociación **nueva** (antesala del pago, 2-3 veces más frecuente);
  - `p_contacto` — entrenado **solo con cuentas gestionadas** (condicionado a la exposición; si no,
    aprende "a quién llamamos" en lugar de "quién contesta").
- **Probabilidades calibradas**: sin `scale_pos_weight`. Con muchas filas, submuestreo de negativos
  con peso inverso (mismas probabilidades, varias veces más rápido).
- **Valor esperado** = `p × monto de la campaña`. **Cuadrantes**: P1 = 20 % de mayor valor de
  negociación, P2 = 20–40 %, P3 = 40–70 %, P4 = resto; las cuentas en seguimiento (negociación activa
  o alarma pendiente) van a P1, y P1 puede topearse a la capacidad del equipo (`MOTOR_P1_MAX`).

### Validación (`motor/validacion.py`, `motor/metricas.py`)
- **Walk-forward por mes**: para cada mes M se entrena con meses < M y se evalúa en M.
- **AUC** por rangos (Mann-Whitney) con **IC 95 % por bootstrap**, **Lift@10 %**, **captura del top 20 %**
  (en pagadores y en monto) y **curva de ganancia**.
- Siempre contra la **regla de negocio** (tipo de inicio de gestión: Convenio > Prob. Pago > Seguimiento
  > Ilocalizado). Con pocos eventos el resultado se marca como no confiable.

### Uplift (`motor/uplift.py`)
- **T-Learner**: un modelo para cuentas gestionadas y otro para no gestionadas; uplift = `p1 − p0`.
- Se valida por deciles en un mes fuera de tiempo: en los deciles de mayor uplift estimado, la diferencia
  observada de tasas (gestionadas − no gestionadas) debe ser mayor.
- Limitación explícita: la gestión no es aleatoria; si el grupo de control casi no paga, el uplift se
  declara no usable y la priorización se queda con el valor esperado.

### Teléfonos (`motor/telefonos.py`)
- Escalera de **alcanzabilidad** (titular contesta → tercero → línea viva → apagado → no ingresa →
  virgen) desde la agrupación nativa de contactabilidad del CRM. Es otra pregunta que la del pago: un
  titular que contesta y dice "no puedo pagar" es un teléfono excelente.
- **Test de contaminación** (una categoría que casi no aparece en números nunca marcados es consecuencia
  del contacto, no lo predice) y **test de señal** (chi-cuadrado sobre marcados) antes de usar una variable.
- `p_alcance` entrenado **solo con números ya marcados**; score 0–100 por bandas de escalón.
- **Evidencia del IVR**: si el marcador automático obtuvo respuesta, el número sube a "línea viva".
- Detección de números de relleno (pocos dígitos distintos, repeticiones, escaleras) y ranking
  determinista con cascada de desempate.

### ETL y SQL (`motor/limpieza.py`, `sql/`, `motor/bd.py`)
- Limpieza de la extracción: montos como texto, textos nulos (`NULL`, `#N/A`…), edad/sueldo 0, duplicados.
- Consultas representativas (foto de cuentas, resumen de gestiones con corte por hora de registro para
  que la corrida sea reproducible, teléfonos con su mejor resultado). Parámetros enlazados y
  credenciales solo por variables de entorno.

## Estructura

```
motor-priorizacion/
├── run.py                      # punto de entrada: genera datos sintéticos si faltan y corre todo
├── datos/generar_sinteticos.py # simulación de una cartera (cuentas, teléfonos, eventos IVR)
├── motor/
│   ├── config.py               # parámetros y rutas (variables de entorno)
│   ├── limpieza.py             # ETL: limpieza, etiquetas, historia, matriz de variables
│   ├── modelos.py              # clasificador de propensión (XGBoost / HistGradientBoosting)
│   ├── metricas.py             # AUC + IC bootstrap, Lift@k, captura, deciles, curva de ganancia
│   ├── validacion.py           # walk-forward mensual contra la regla de negocio
│   ├── uplift.py               # T-Learner y validación por deciles
│   ├── cuadrantes.py           # colas P1–P4 por valor esperado
│   ├── telefonos.py            # escalera de alcanzabilidad, tests, p_alcance, IVR, ranking
│   ├── graficos.py             # curva de ganancia y lift por decil
│   ├── bd.py                   # conexión opcional a MySQL por variables de entorno
│   └── pipeline.py             # orquestación de la corrida
├── sql/                        # consultas de extracción representativas
├── tests/test_metricas.py
└── docs/                       # gráficos generados por run.py
```

## Cómo correrlo

```bash
python -m venv .venv && .venv\Scripts\activate        # (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python run.py                 # genera datos/sinteticos/ si no existen y corre el motor
python run.py --regenerar     # vuelve a generar los datos sintéticos
python -m tests.test_metricas # pruebas (también corren con pytest)
```

Salidas: `salidas/prioridades_hoy.csv` (cuadrante, probabilidades, valor esperado y uplift por cuenta),
`salidas/ranking_telefonos.csv`, `salidas/metricas.json` y los gráficos en `docs/`.
Para usar una base real: copiar `.env.example` como `.env`, completar y adaptar las consultas de `sql/`.

## Resultados (datos sintéticos)

> **Los números de esta sección se obtienen sobre datos SINTÉTICOS** generados por
> `datos/generar_sinteticos.py` (20 000 cuentas, 8 meses). Muestran que el pipeline funciona de punta a
> punta y cómo se reporta; no son resultados de una cartera real.

![Curva de ganancia](docs/curva_ganancia.png)

| Walk-forward (5 meses fuera de tiempo) | Modelo | Regla de negocio |
|---|---|---|
| `p_pago` · AUC promedio | 0.799 (IC95 por mes ≈ ±0.02) | 0.715 |
| `p_pago` · Lift@10 % promedio | 4.3x | 3.5x |
| `p_pago` · captura de pagadores en el top 20 % | 61–66 % | — |
| `p_negociacion` · AUC promedio | 0.699 | 0.595 |
| `p_negociacion` · Lift@10 % promedio | 2.9x | 2.4x |

![Lift por decil](docs/lift_deciles.png)

- **Uplift (T-Learner)**, validado en el último mes cerrado: en el 30 % de cuentas con mayor uplift
  estimado, gestionar sube la tasa de pago observada en +5.9 pp; en el 30 % inferior, +1.2 pp.
- **Teléfonos**: ~55 600 números; se descartan los de formato inválido, los tests eligen qué variables
  de carga entran al modelo y el IVR sube ~4 000 números a "línea viva".

## Stack

Python · pandas · NumPy · scikit-learn / XGBoost · SciPy · Matplotlib · SQL (MySQL) · SQLAlchemy.
En producción corría como tarea programada nocturna, con escritura a la base por lotes con respaldo
y verificación, y dashboards para el equipo (fuera del alcance de este repo).

## Licencia

MIT — ver [LICENSE](LICENSE).
