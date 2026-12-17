from typing import TYPE_CHECKING

from ruabench.env.scene.scene_types import EntitySpec, SceneSpec

if TYPE_CHECKING:
    from ruabench.env.scene.scene_manager import SceneManager as SceneManager

__all__ = ["EntitySpec", "SceneManager", "SceneSpec"]


def __getattr__(name):
    if name == "SceneManager":
        from ruabench.env.scene.scene_manager import SceneManager

        globals()[name] = SceneManager
        return SceneManager
    if name == "contact_reader":
        from ruabench.env.scene import physics

        return physics.contact_reader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
