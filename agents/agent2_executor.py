"""
Agent 2 — Executor
Runs the generated methodology code and computes the MAPE metric.
metric = mean( abs( (y_true - y_pred) / y_true ) )  [samples where |y_true| >= 1e-6]
"""
import concurrent.futures
import numpy as np
import traceback
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TIMEOUT_SECONDS


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) >= 1e-6
    if mask.sum() == 0:
        return float("inf")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def _run_code(code: str, X_train, y_train, X_test) -> np.ndarray:
    namespace: dict = {}
    exec(compile(code, "<generated>", "exec"), namespace)
    if "train_and_predict" not in namespace:
        raise RuntimeError("Generated code does not define train_and_predict()")
    fn = namespace["train_and_predict"]
    return np.asarray(fn(X_train, y_train, X_test), dtype=np.float64)


class ExecutorAgent:
    def __init__(self, timeout: int = TIMEOUT_SECONDS):
        self.timeout = timeout

    def execute(
        self,
        code: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_run_code, code, X_train, y_train, X_test)
                y_pred = future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            return {
                "success": False,
                "mape": float("inf"),
                "error_msg": f"Execution timed out after {self.timeout}s",
                "predictions": [],
                "actuals": y_test.tolist(),
            }
        except Exception:
            return {
                "success": False,
                "mape": float("inf"),
                "error_msg": traceback.format_exc(),
                "predictions": [],
                "actuals": y_test.tolist(),
            }

        if y_pred.shape != y_test.shape:
            return {
                "success": False,
                "mape": float("inf"),
                "error_msg": f"Shape mismatch: y_pred={y_pred.shape}, y_test={y_test.shape}",
                "predictions": [],
                "actuals": y_test.tolist(),
            }

        mape = _compute_mape(y_test, y_pred)

        return {
            "success": True,
            "mape": mape,
            "error_msg": None,
            "predictions": y_pred.tolist(),
            "actuals": y_test.tolist(),
            "n_samples": int(len(y_test)),
        }
