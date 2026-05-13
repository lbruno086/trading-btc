"""
Agent 3 — Evaluator
Analyzes cumulative experiment results and decides the next action.
Decisions: stop | refine | new_approach
"""
import json
import anthropic
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_ID, MAPE_THRESHOLD
from utils.logger import save_text

SYSTEM_PROMPT = """You are a quantitative research director evaluating machine learning experiments
for predicting financial asset price variation.

Your role: analyze experiment results and decide the next action.

METRIC: MAPE = mean(abs((y_true - y_pred) / y_true))
SUCCESS THRESHOLD: MAPE < {threshold:.0%}

You must respond with a valid JSON object (no markdown, no explanation outside JSON):
{{
  "decision": "stop" | "refine" | "new_approach",
  "reasoning": "brief explanation (max 3 sentences)",
  "hints": "specific actionable suggestion for Agent 1 (max 2 sentences)"
}}

DECISION RULES:
- "stop": MAPE is below threshold OR results are as good as reasonably achievable
- "refine": current approach has potential but needs hyperparameter tuning, better features, or preprocessing changes
- "new_approach": current approach is fundamentally flawed or clearly not suited for this problem
"""

USER_TEMPLATE = """Experiment history (chronological):

{history_json}

Current MAPE threshold: {threshold:.1%}
Best MAPE so far: {best_mape:.4f}
Total experiments: {total}

Analyze the trend and decide: stop, refine, or new_approach?
Respond with JSON only."""


class EvaluatorAgent:
    def __init__(self, client: anthropic.Anthropic, experiment_dir: Path):
        self.client = client
        self.experiment_dir = experiment_dir

    def evaluate(self, experiment_history: list, iteration: int) -> dict:
        best_mape = min((e.get("mape", float("inf")) for e in experiment_history), default=float("inf"))

        history_summary = [
            {
                "iteration": e.get("iteration"),
                "methodology": e.get("methodology_name"),
                "mape": round(e.get("mape", float("inf")), 6),
                "success": e.get("success"),
                "error": e.get("error_msg") if not e.get("success") else None,
            }
            for e in experiment_history
        ]

        user_msg = USER_TEMPLATE.format(
            history_json=json.dumps(history_summary, indent=2),
            threshold=MAPE_THRESHOLD,
            best_mape=best_mape,
            total=len(experiment_history),
        )

        system = SYSTEM_PROMPT.format(threshold=MAPE_THRESHOLD)

        exp_dir = self.experiment_dir / f"experiment_{iteration:03d}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        save_text(exp_dir / "agent3_prompt.txt", user_msg)

        response = self.client.messages.create(
            model=MODEL_ID,
            max_tokens=512,
            system=system,
            messages=[{"role": "user", "content": user_msg}],
        )

        raw = response.content[0].text.strip()
        save_text(exp_dir / "agent3_response.txt", raw)

        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {
                "decision": "new_approach",
                "reasoning": "Could not parse evaluator response, defaulting to new approach.",
                "hints": raw[:200],
            }

        if result.get("decision") not in {"stop", "refine", "new_approach"}:
            result["decision"] = "new_approach"

        result["tokens_input"] = response.usage.input_tokens
        result["tokens_output"] = response.usage.output_tokens
        return result
