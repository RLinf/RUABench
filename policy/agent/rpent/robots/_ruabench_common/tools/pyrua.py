"""Compatibility entry point for RUABench PyRUA-Lean tools."""

from robots._ruabench_common.robot_spec import metadata_uses_bimanual
from robots._ruabench_common.tools.toolkit_base import BaseRUABenchPyRuaToolkit


class RUABenchPyRuaToolkit(BaseRUABenchPyRuaToolkit):
    """Construct the Python toolkit described by the environment metadata."""

    def __new__(cls, *, env, dashboard_events, memory, output_dir):
        if metadata_uses_bimanual(env.metadata):
            from robots._ruabench_common.tools.toolkit_bimanual import (
                BimanualPyRuaToolkit as toolkit_class,
            )
        else:
            from robots._ruabench_common.tools.toolkit_single import (
                SingleArmPyRuaToolkit as toolkit_class,
            )

        return toolkit_class(
            env=env, dashboard_events=dashboard_events, memory=memory, output_dir=output_dir
        )
