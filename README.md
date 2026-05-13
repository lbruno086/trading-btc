# Trading Price Variation Predictor

Sistema autónomo de investigación y experimentación para predecir la **variación porcentual de precio** de activos financieros (benchmark: BTC-USD), usando un loop de 3 agentes basados en Claude AI.

---

## ¿Qué hace?

Un orchestrator coordina tres agentes en un loop cerrado:

```
Agent 1 (Researcher) → Agent 2 (Executor) → Agent 3 (Evaluator)
        ↑_______________________________________________|
                    (feedback hasta MAPE < 50%)
```

1. **Agent 1 — Researcher:** Genera una nueva metodología de ML en Python para predecir variación de precio.
2. **Agent 2 — Executor:** Ejecuta el código generado sobre datos reales de BTC-USD y calcula la métrica.
3. **Agent 3 — Evaluator:** Analiza los resultados y decide: `stop`, `refine` o `new_approach`.

El loop se detiene cuando el error cae por debajo del **50%** o se alcanzan 20 iteraciones.

---

## Métrica

```
MAPE = mean( abs( (y_true - y_pred) / y_true ) )
```

- `y_true` / `y_pred` son variaciones porcentuales del precio de cierre (next-period return)
- Muestras donde `|y_true| < 1e-6` se excluyen para estabilidad numérica
- **Trigger de éxito:** `MAPE < 0.50` (50%)

---

## Instalación

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd trading

# 2. Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar API key de Anthropic
cp .env.example .env
# Editar .env y pegar tu ANTHROPIC_API_KEY
```

---

## Uso

```bash
python orchestrator.py
```

El script:
1. Descarga datos históricos de BTC-USD (últimos 5 años via `yfinance`)
2. Genera features técnicas (RSI, MACD, lags, volatilidad, etc.)
3. Inicia el loop de agentes
4. Guarda cada experimento en `experiments/session_<timestamp>/`

---

## Estructura del Proyecto

```
trading/
├── PRD.md                       # Product Requirements Document completo
├── README.md                    # Este archivo
├── requirements.txt
├── .env.example                 # Template de variables de entorno
├── config.py                    # Parámetros configurables
├── orchestrator.py              # Entry point — coordina el loop
│
├── agents/
│   ├── agent1_researcher.py     # Genera metodologías vía Claude API
│   ├── agent2_executor.py       # Ejecuta código y calcula MAPE
│   └── agent3_evaluator.py      # Decide next action vía Claude API
│
├── data/
│   └── fetch_data.py            # Descarga y feature engineering de OHLCV
│
├── utils/
│   └── logger.py                # Logging y persistencia JSON
│
└── experiments/                 # Generado en ejecución
    └── session_YYYYMMDD_HHMMSS/
        ├── session.log
        ├── session_log.json
        ├── final_report.md
        └── experiment_001/
            ├── methodology.py       # Código generado por Agent 1
            ├── results.json         # Métricas y predicciones
            ├── evaluation.json      # Decisión de Agent 3
            ├── agent1_prompt.txt    # Prompt exacto enviado
            ├── agent1_response.txt  # Respuesta completa de Claude
            ├── agent3_prompt.txt
            └── agent3_response.txt
```

---

## Configuración

Editar `config.py` para ajustar:

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `MAX_ITERATIONS` | `20` | Máximo de experimentos por sesión |
| `MAPE_THRESHOLD` | `0.50` | Umbral de éxito (50%) |
| `TIMEOUT_SECONDS` | `120` | Timeout de ejecución por experimento |
| `DATA_TICKER` | `"BTC-USD"` | Activo financiero a usar |
| `DATA_PERIOD` | `"5y"` | Período histórico |
| `MODEL_ID` | `"claude-sonnet-4-6"` | Modelo de Claude |

---

## Auditabilidad

Cada sesión genera artefactos completos:
- **Prompts y respuestas exactas** de cada llamada a Claude
- **Código generado** por cada metodología
- **Métricas y predicciones** en JSON
- **Log de sesión** con tokens consumidos, tiempos y decisiones
- **Reporte final** en Markdown con tabla de MAPEs

---

## Arquitectura Detallada

Ver [PRD.md](PRD.md) para la especificación completa incluyendo:
- Definición formal de agentes
- Pipeline de datos
- Criterios de aceptación
- Diagrama de flujo del loop
- Limitaciones conocidas

---

## Requisitos

- Python 3.11+
- API Key de Anthropic (`claude-sonnet-4-6`)
- Conexión a internet (para descargar datos de yfinance)

---

## Licencia

MIT
