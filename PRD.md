# PRD — Trading Price Variation Predictor
**Versión:** 1.0  
**Fecha:** 2026-05-13  
**Estado:** Activo  
**Autor:** Sistema Autónomo de Investigación (Claude Sonnet 4.6)

---

## 1. Resumen Ejecutivo

Sistema de investigación autónoma que itera sobre metodologías de predicción de **variación de precio** de activos financieros (benchmark: BTC-USD). Tres agentes colaboran en un loop cerrado hasta que la métrica de error cae por debajo del 50%. Todo experimento queda registrado y es auditable.

---

## 2. Problema

Predecir el precio absoluto de un activo es menos útil que predecir su variación porcentual. El objetivo es construir un pipeline que:

1. Descubra metodologías de predicción de variación de precio.
2. Las implemente y evalúe automáticamente.
3. Itere hasta lograr un error relativo aceptable.

---

## 3. Métrica de Éxito

### Definición Formal

```
error_por_muestra = (y_true - y_pred) / y_true
MAPE              = mean( abs(error_por_muestra) )
```

- **Variable objetivo (`y`):** variación porcentual del precio de cierre en el período siguiente  
  `y_t = (close_{t+1} - close_t) / close_t`
- **Trigger de éxito:** `MAPE < 0.50` (50%)
- **Nota de estabilidad:** muestras donde `|y_true| < 1e-6` se excluyen del cálculo para evitar división por cero.

---

## 4. Arquitectura del Sistema

```
┌──────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                          │
│                                                              │
│   ┌────────────┐    ┌────────────┐    ┌───────────────────┐  │
│   │  AGENT 1   │───▶│  AGENT 2  │───▶│     AGENT 3       │  │
│   │ Researcher │    │ Executor  │    │    Evaluator      │  │
│   └────────────┘    └────────────┘    └───────────────────┘  │
│         ▲                                      │             │
│         └──────────────────────────────────────┘             │
│                    (feedback loop)                           │
└──────────────────────────────────────────────────────────────┘
                              │
                    MAPE < 50% → STOP
```

---

## 5. Definición de Agentes

### 5.1 Agent 1 — Researcher

| Campo | Detalle |
|-------|---------|
| **Responsabilidad** | Investigar metodologías de ML/estadística para predecir variación de precio y generar código Python ejecutable |
| **Inputs** | Iteración actual, lista de metodologías ya probadas, hints del Evaluador |
| **Outputs** | `{"name": str, "description": str, "code": str, "references": list}` |
| **Herramienta** | Claude API (claude-sonnet-4-6) con instrucción de generar código con interfaz estándar |
| **Restricción** | No puede repetir una metodología ya probada en la sesión |
| **Interfaz de código generado** | Debe implementar `train_and_predict(X_train, y_train, X_test) -> np.ndarray` |

### 5.2 Agent 2 — Executor

| Campo | Detalle |
|-------|---------|
| **Responsabilidad** | Ejecutar el código generado por Agent 1 sobre datos reales, calcular MAPE |
| **Inputs** | Código Python (string), splits de datos pre-procesados |
| **Outputs** | `{"mape": float, "predictions": list, "actuals": list, "success": bool, "error_msg": str}` |
| **Timeout** | 120 segundos por ejecución |
| **Aislamiento** | `exec()` en namespace separado, manejo de excepciones completo |
| **Datos** | BTC-USD diario de los últimos 5 años (via yfinance), split 80/20 temporal |

### 5.3 Agent 3 — Evaluator

| Campo | Detalle |
|-------|---------|
| **Responsabilidad** | Analizar resultados acumulados y decidir el siguiente paso |
| **Inputs** | Historial completo de experimentos (métrica, metodología, errores) |
| **Outputs** | `{"decision": "stop|refine|new_approach", "reasoning": str, "hints": str}` |
| **Herramienta** | Claude API (claude-sonnet-4-6) |
| **Decisiones posibles** | `stop` (MAPE < 50%), `refine` (ajustar hiperparámetros/features), `new_approach` (cambiar metodología) |

### 5.4 Orchestrator

| Campo | Detalle |
|-------|---------|
| **Responsabilidad** | Coordinar el loop, mantener estado, registrar todo |
| **Stop conditions** | MAPE < 50% **OR** max_iterations alcanzado **OR** interrupción manual |
| **Max iteraciones** | 20 (configurable en `config.py`) |
| **Logging** | JSON por experimento + log global de sesión |

---

## 6. Pipeline de Datos

```
yfinance → BTC-USD (5 años, daily OHLCV)
    │
    ▼
Feature Engineering:
  - Returns: (close_t - close_{t-1}) / close_{t-1}
  - Lags: 1, 2, 3, 5, 10 días de returns
  - Rolling stats: MA7, MA21, Volatility7, Volatility21
  - Volume change
  - RSI(14), MACD
    │
    ▼
Target: y_t = (close_{t+1} - close_t) / close_t
    │
    ▼
Split temporal 80/20 (sin shuffling — evitar data leakage)
```

---

## 7. Auditabilidad

Cada experimento genera:

```
experiments/
└── session_{timestamp}/
    ├── session_log.json          # resumen de sesión completa
    ├── experiment_001/
    │   ├── methodology.py        # código generado por Agent 1
    │   ├── results.json          # métricas y predicciones
    │   ├── agent1_prompt.txt     # prompt exacto enviado
    │   ├── agent1_response.txt   # respuesta completa
    │   ├── agent3_prompt.txt
    │   └── agent3_response.txt
    ├── experiment_002/
    │   └── ...
    └── final_report.md           # generado al finalizar
```

`session_log.json` incluye:
- Timestamp de inicio/fin
- Modelo de LLM usado
- Tokens consumidos por agente
- Secuencia de MAPEs
- Decisiones del Evaluador
- Metodología ganadora (si MAPE < 50%)

---

## 8. Criterios de Aceptación

| # | Criterio | Verificación |
|---|----------|--------------|
| AC-1 | Agent 1 genera código Python válido que implementa `train_and_predict()` | Agent 2 puede ejecutarlo sin error de sintaxis |
| AC-2 | Agent 2 calcula MAPE correctamente | Test unitario en `tests/test_metric.py` |
| AC-3 | Agent 3 produce una de las 3 decisiones válidas | Validación en `orchestrator.py` |
| AC-4 | El loop se detiene cuando MAPE < 0.50 | Log registra condición de parada |
| AC-5 | Cada experimento genera artefactos auditables | Verificación de archivos post-ejecución |
| AC-6 | Agent 1 no repite metodologías en la misma sesión | Lista de `tried_methodologies` en estado del agente |
| AC-7 | Timeout de 120s en Agent 2 evita colgadas | `concurrent.futures.TimeoutError` manejado |

---

## 9. Stack Tecnológico

| Componente | Tecnología |
|-----------|------------|
| LLM | Anthropic Claude Sonnet 4.6 |
| SDK | `anthropic` Python SDK |
| Datos | `yfinance` |
| ML | `scikit-learn`, `numpy`, `pandas` (base) |
| ML avanzado | Disponible para Agent 1: `xgboost`, `lightgbm`, `tensorflow`, `torch` |
| Logging | JSON nativo + `logging` stdlib |
| Ejecución segura | `concurrent.futures.ThreadPoolExecutor` con timeout |

---

## 10. Configuración

Ver `config.py` para parámetros ajustables:
- `MAX_ITERATIONS`: máximo de experimentos por sesión
- `MAPE_THRESHOLD`: umbral de éxito (default 0.50)
- `TIMEOUT_SECONDS`: timeout de ejecución de Agent 2
- `MODEL_ID`: modelo de Claude a usar
- `DATA_TICKER`: ticker del activo (default "BTC-USD")
- `DATA_PERIOD`: período histórico (default "5y")

---

## 11. Cómo Ejecutar

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Configurar API key
cp .env.example .env
# editar .env con ANTHROPIC_API_KEY=sk-ant-...

# 3. Ejecutar
python orchestrator.py

# 4. Ver resultados
ls experiments/session_*/
```

---

## 12. Diagrama de Flujo del Loop

```
START
  │
  ▼
Fetch & preprocess data (una vez)
  │
  ▼
┌─────────────────────────────────────────┐
│  LOOP (iter = 1..MAX_ITERATIONS)        │
│                                         │
│  Agent 1: Generar metodología nueva     │
│      │                                  │
│      ▼                                  │
│  Guardar methodology.py                 │
│      │                                  │
│      ▼                                  │
│  Agent 2: Ejecutar código               │
│      │                                  │
│      ▼                                  │
│  Calcular MAPE                          │
│      │                                  │
│      ▼                                  │
│  Guardar results.json                   │
│      │                                  │
│      ├── MAPE < 50% ──────────────────▶ STOP (éxito)
│      │                                  │
│      ▼                                  │
│  Agent 3: Evaluar                       │
│      │                                  │
│      ├── "stop"     ──────────────────▶ STOP (manual)
│      ├── "refine"   ──────────────────▶ Agent 1 (hint)
│      └── "new_approach" ─────────────▶ Agent 1 (nueva)
│                                         │
└─────────────────────────────────────────┘
  │
  ▼
Generar final_report.md
  │
  ▼
END
```

---

## 13. Limitaciones Conocidas

1. `exec()` de código generado por LLM puede tener comportamientos inesperados — mitigado con timeout y namespace aislado.
2. MAPE es inestable cuando `y_true ≈ 0` (retornos casi nulos) — mitigado filtrando esas muestras.
3. `yfinance` requiere conexión a internet en el momento de ejecución.
4. Los modelos de Deep Learning (LSTM, Transformer) pueden ser lentos sin GPU.

---

*Documento generado automáticamente. Última actualización: 2026-05-13.*
