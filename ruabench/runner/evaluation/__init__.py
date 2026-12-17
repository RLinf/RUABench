"""RUABench offline evaluation, trial metrics, and model-call instrumentation."""

from .metrics.usage import record_model_usage

__all__ = ["main", "record_model_usage"]


def main(argv=None):
    from .launcher import main as launch

    return launch(argv)
