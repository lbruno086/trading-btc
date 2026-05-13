"""
Agent 1 — Researcher
Generates a new Python methodology to predict price variation.
Every methodology must implement: train_and_predict(X_train, y_train, X_test) -> np.ndarray
"""
import anthropic
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_ID
from utils.logger import save_text

SYSTEM_PROMPT = """You are an expert quantitative researcher specializing in financial time series prediction.

Your task: generate Python code that implements a machine learning model to predict
the percentage price variation of a financial asset (e.g., BTC-USD).

MANDATORY CODE INTERFACE:
The code you generate must define this exact function:
```python
def train_and_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    ...
    return y_pred  # shape (len(X_test),), dtype float64
```

RULES:
1. The function must be self-contained (imports inside or at top of code).
2. Do NOT print or log anything — return only predictions.
3. Use only: numpy, pandas, scikit-learn, xgboost, lightgbm, scipy.
4. No deep learning frameworks (tensorflow, torch) — they are too slow.
5. The target is a percentage return (small float, e.g., 0.02 = +2%).
6. Return ONLY the Python code block, no explanations outside the code.
7. Include a docstring inside the function describing the methodology.
"""

USER_TEMPLATE = """Design and implement a NOVEL methodology to predict financial price variation.

Iteration: {iteration}
Already tried (DO NOT repeat these):
{tried_list}

Evaluator hints from last experiment:
{hints}

Choose a methodology that is fundamentally different from the ones already tried.
Ideas to consider (pick one or combine):
- Kalman filter regression
- Gaussian Process regression
- Bayesian Ridge with feature selection
- Gradient boosting with custom loss
- ElasticNet with polynomial features
- Quantile regression ensemble
- Huber regression with lag features
- Isolation Forest for outlier-robust regression
- PCA + regression
- Recursive feature elimination + SVR

Return ONLY the Python code. Start with imports."""


class ResearcherAgent:
    def __init__(self, client: anthropic.Anthropic, experiment_dir: Path):
        self.client = client
        self.experiment_dir = experiment_dir
        self.tried_methodologies: list[str] = []
        self._pending_hints: str = "None"

    def add_hints(self, hints: str) -> None:
        self._pending_hints = hints

    def generate_methodology(self, iteration: int) -> dict:
        tried_str = "\n".join(f"- {m}" for m in self.tried_methodologies) or "None"
        user_msg = USER_TEMPLATE.format(
            iteration=iteration,
            tried_list=tried_str,
            hints=self._pending_hints,
        )

        exp_dir = self.experiment_dir / f"experiment_{iteration:03d}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        save_text(exp_dir / "agent1_prompt.txt", user_msg)

        response = self.client.messages.create(
            model=MODEL_ID,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )

        raw = response.content[0].text
        save_text(exp_dir / "agent1_response.txt", raw)

        code = self._extract_code(raw)
        name = self._extract_name(code)

        self.tried_methodologies.append(name)
        self._pending_hints = "None"

        save_text(exp_dir / "methodology.py", code)

        return {
            "name": name,
            "code": code,
            "tokens_input": response.usage.input_tokens,
            "tokens_output": response.usage.output_tokens,
        }

    def _extract_code(self, text: str) -> str:
        if "```python" in text:
            start = text.index("```python") + len("```python")
            end = text.index("```", start)
            return text[start:end].strip()
        if "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            return text[start:end].strip()
        return text.strip()

    def _extract_name(self, code: str) -> str:
        for line in code.splitlines():
            stripped = line.strip().lower()
            if "docstring" in stripped or '"""' in stripped or "methodology" in stripped:
                continue
            if stripped.startswith("#") and len(stripped) > 5:
                return stripped.lstrip("#").strip()[:60]
        return f"methodology_{len(self.tried_methodologies) + 1}"
