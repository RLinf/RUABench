"""Command-line worker entry point for `python -m ruabench.env.planner.curobo`."""

from ruabench.env.planner.curobo.ipc import worker_main

if __name__ == "__main__":
    worker_main()
