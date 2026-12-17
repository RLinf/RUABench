"""Single-arm Franka tools for native tools mode and PyRUA-Lean."""

from robots._ruabench_common.tools.primitives_single import SingleArmPrimitives
from robots._ruabench_common.tools.toolkit_base import BaseRUABenchPyRuaToolkit, BaseRUABenchToolkit


class SingleArmToolkit(BaseRUABenchToolkit):
    def __init__(self, **kwargs):
        super().__init__(primitive_class=SingleArmPrimitives, **kwargs)


class SingleArmPyRuaToolkit(BaseRUABenchPyRuaToolkit, SingleArmToolkit):
    """Return compact single-arm feedback for Python motion calls."""
