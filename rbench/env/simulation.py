"""Isaac simulation configuration and effective render settings; import the SDK inside methods."""

from typing import Any

from omegaconf import OmegaConf


class SimulationSettings:
    """Build PhysX/render configuration and read the SDK's effective settings."""

    # Kit main-loop settings do not replace the fixed timestep specified by physics_hz.
    DEFAULT_FREQUENCY = {"/app/runLoops/main/rateLimitFrequency": 125}

    RENDER_SETTING_PATHS = {
        "render_mode": "/rtx/rendermode",
        "antialiasing_op": "/rtx/post/aa/op",
        "dlss_mode": "/rtx/post/dlss/execMode",
        "global_illumination": "/rtx/indirectDiffuse/enabled",
        "reflections": "/rtx/reflections/enabled",
        "translucency": "/rtx/translucency/enabled",
        "direct_lighting": "/rtx/directLighting/enabled",
        "shadows": "/rtx/shadows/enabled",
        "ambient_occlusion": "/rtx/ambientOcclusion/enabled",
    }

    @staticmethod
    def solver_batch_size(config):
        value = config.simulation.get("solver_batch_size")
        if value is None:
            return None
        if type(value) is not int or not 1 <= value <= 0xFFFFFFFF:
            raise ValueError("simulation.solver_batch_size must be a positive uint32 or null")
        if config.simulation.get("device") != "cpu":
            raise ValueError("simulation.solver_batch_size currently supports CPU PhysX")
        return value

    @staticmethod
    def apply_solver_settings(sim, config):
        """Configure the existing SDK scene between completed physics steps."""
        value = SimulationSettings.solver_batch_size(config)
        if value is None:
            return None
        from rbench.env.scene import _contact_reader

        configure = getattr(_contact_reader, "configure_solver_batch", None)
        if configure is None:
            raise RuntimeError("rebuild the native contact module with scene solver support")
        return configure(str(sim.cfg.physics_prim_path), value)

    @staticmethod
    def build(config, *, enable_queries=False, configure_renderer=True):
        SimulationSettings.solver_batch_size(config)
        from isaaclab.sim import SimulationCfg

        cfg = SimulationCfg()
        cfg.device = config.simulation.device
        cfg.use_fabric = config.camera.enabled or cfg.device != "cpu"
        cfg.dt = 1 / config.simulation.physics_hz
        cfg.render_interval = config.simulation.physics_hz // config.camera.frequency_hz
        for name, value in config.simulation.physx.items():
            setattr(cfg.physx, name, value)
        cfg.render.carb_settings = dict(SimulationSettings.DEFAULT_FREQUENCY)
        if configure_renderer:
            for name, value in config.rendering.settings.items():
                if name != "carb_settings":
                    setattr(cfg.render, name, value)
            carb_settings = config.rendering.settings.carb_settings
            if carb_settings:
                cfg.render.carb_settings.update(OmegaConf.to_container(carb_settings, resolve=True))
        if not config.camera.enabled:
            cfg.render.carb_settings = {
                path: value
                for path, value in cfg.render.carb_settings.items()
                if not path.startswith("/rtx/")
            }
        if enable_queries:
            cfg.enable_scene_query_support = True
        return cfg

    @staticmethod
    def read_effective_render_settings() -> dict[str, Any]:
        """Read renderer settings after Isaac Lab has applied the requested settings."""
        import carb.settings

        settings = carb.settings.get_settings()
        return {
            name: settings.get(path)
            for name, path in SimulationSettings.RENDER_SETTING_PATHS.items()
        }


def make_simulation_cfg(config, *, enable_queries=False):
    return SimulationSettings.build(config, enable_queries=enable_queries)
