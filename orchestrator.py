"""
Orchestrator — coordinates Agent 1 → Agent 2 → Agent 3 loop.

Usage:
    python orchestrator.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    MAX_ITERATIONS,
    MAPE_THRESHOLD,
    EXPERIMENTS_DIR,
)
from data.fetch_data import load_data
from agents.agent1_researcher import ResearcherAgent
from agents.agent2_executor import ExecutorAgent
from agents.agent3_evaluator import EvaluatorAgent
from utils.logger import setup_logger, save_json, save_text


def generate_final_report(
    session_dir: Path,
    experiment_log: list,
    stop_reason: str,
    duration_seconds: float,
) -> None:
    best = min(experiment_log, key=lambda e: e.get("mape", float("inf")), default={})
    lines = [
        "# Final Report\n",
        f"**Session:** `{session_dir.name}`  ",
        f"**Date:** {datetime.now().isoformat()}  ",
        f"**Duration:** {duration_seconds:.1f}s  ",
        f"**Stop reason:** {stop_reason}  ",
        f"**Total experiments:** {len(experiment_log)}  ",
        "",
        "## MAPE History",
        "",
        "| Iter | Methodology | MAPE | Success |",
        "|------|-------------|------|---------|",
    ]
    for e in experiment_log:
        mape_str = f"{e.get('mape', float('inf')):.4f}" if e.get("mape") != float("inf") else "ERROR"
        lines.append(
            f"| {e.get('iteration', '?'):03d} | {e.get('methodology_name', '?')[:40]} "
            f"| {mape_str} | {'✓' if e.get('success') else '✗'} |"
        )
    lines += [
        "",
        "## Best Result",
        "",
        f"- **Methodology:** {best.get('methodology_name', 'N/A')}",
        f"- **MAPE:** {best.get('mape', float('inf')):.6f}",
        f"- **Iteration:** {best.get('iteration', 'N/A')}",
        "",
        f"**Threshold:** {MAPE_THRESHOLD:.1%}  ",
        f"**Achieved:** {'YES ✓' if best.get('mape', float('inf')) < MAPE_THRESHOLD else 'NO ✗'}",
    ]
    save_text(session_dir / "final_report.md", "\n".join(lines))


def main() -> None:
    if not ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in.")
        sys.exit(1)

    # Session setup
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = EXPERIMENTS_DIR / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(session_dir)
    logger.info("=" * 60)
    logger.info(f"Session started: {session_id}")
    logger.info(f"MAPE threshold: {MAPE_THRESHOLD:.1%} | Max iterations: {MAX_ITERATIONS}")

    # Data (loaded once)
    logger.info("Fetching and preprocessing data...")
    X_train, y_train, X_test, y_test, feature_names = load_data()
    logger.info(f"Data ready — train: {len(X_train)} | test: {len(X_test)} | features: {len(feature_names)}")

    # Agents
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    researcher = ResearcherAgent(client, session_dir)
    executor = ExecutorAgent()
    evaluator = EvaluatorAgent(client, session_dir)

    experiment_log: list = []
    stop_reason = "max_iterations"
    t_start = datetime.now()

    for iteration in range(1, MAX_ITERATIONS + 1):
        logger.info("-" * 40)
        logger.info(f"Iteration {iteration}/{MAX_ITERATIONS}")

        # ── Agent 1: Research ──────────────────────────────────
        logger.info("Agent 1: Generating methodology...")
        try:
            methodology = researcher.generate_methodology(iteration)
        except Exception as exc:
            logger.error(f"Agent 1 failed: {exc}")
            continue

        logger.info(f"  → Methodology: {methodology['name']}")

        # ── Agent 2: Execute ───────────────────────────────────
        logger.info("Agent 2: Executing code and computing MAPE...")
        result = executor.execute(methodology["code"], X_train, y_train, X_test, y_test)
        mape = result["mape"]

        if result["success"]:
            logger.info(f"  → MAPE: {mape:.4f} ({mape:.1%})")
        else:
            logger.warning(f"  → Execution failed: {result['error_msg'][:120]}")

        # Save experiment record
        record = {
            "iteration": iteration,
            "methodology_name": methodology["name"],
            "mape": mape,
            "success": result["success"],
            "error_msg": result.get("error_msg"),
            "n_samples": result.get("n_samples"),
            "agent1_tokens": {
                "input": methodology.get("tokens_input"),
                "output": methodology.get("tokens_output"),
            },
        }
        experiment_log.append(record)
        exp_dir = session_dir / f"experiment_{iteration:03d}"
        save_json(exp_dir / "results.json", {**record, **result})

        # ── Check stop condition ───────────────────────────────
        if result["success"] and mape < MAPE_THRESHOLD:
            logger.info(f"SUCCESS: MAPE {mape:.4f} < threshold {MAPE_THRESHOLD:.2f}")
            stop_reason = f"mape_below_threshold (MAPE={mape:.4f})"
            break

        # ── Agent 3: Evaluate ──────────────────────────────────
        logger.info("Agent 3: Evaluating results...")
        try:
            evaluation = evaluator.evaluate(experiment_log, iteration)
        except Exception as exc:
            logger.error(f"Agent 3 failed: {exc}")
            evaluation = {"decision": "new_approach", "reasoning": str(exc), "hints": ""}

        decision = evaluation["decision"]
        logger.info(f"  → Decision: {decision}")
        logger.info(f"  → Reasoning: {evaluation.get('reasoning', '')}")

        save_json(exp_dir / "evaluation.json", evaluation)

        if decision == "stop":
            stop_reason = f"evaluator_stop (iter={iteration})"
            break
        elif decision == "refine":
            researcher.add_hints(evaluation.get("hints", ""))
        # new_approach: researcher will automatically pick something different

    # ── Session wrap-up ────────────────────────────────────────
    duration = (datetime.now() - t_start).total_seconds()
    save_json(session_dir / "session_log.json", {
        "session_id": session_id,
        "stop_reason": stop_reason,
        "duration_seconds": duration,
        "total_experiments": len(experiment_log),
        "mape_threshold": MAPE_THRESHOLD,
        "experiments": experiment_log,
    })
    generate_final_report(session_dir, experiment_log, stop_reason, duration)

    logger.info("=" * 60)
    logger.info(f"Session finished | Reason: {stop_reason}")
    logger.info(f"Duration: {duration:.1f}s | Report: {session_dir / 'final_report.md'}")

    best = min(experiment_log, key=lambda e: e.get("mape", float("inf")), default={})
    if best:
        logger.info(f"Best MAPE: {best.get('mape', float('inf')):.4f} — {best.get('methodology_name')}")


if __name__ == "__main__":
    main()
