"""RBench offline evaluation, trial metrics, and model-call instrumentation."""

from .launcher import main
from .usage import record_model_usage

__all__ = ["main", "record_model_usage"]
