"""Isaac application startup, device selection, and session cleanup."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from rbench.runtime.resources import ResourceScope


class CudaDevices:
    """Resolve visible CUDA identities before SDK startup."""

    @staticmethod
    def inventory():
        """Query CUDA in a separate interpreter without initializing the caller."""
        environment = {
            key: value for key, value in os.environ.items() if not key.startswith("CUDA_MPS_")
        }
        reply = subprocess.run(
            [sys.executable, "-m", "rbench.env.session", "--list-cuda-devices"],
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if reply.returncode:
            raise RuntimeError("CUDA device inventory failed: " + reply.stderr[-1500:])
        return json.loads(reply.stdout)

    @staticmethod
    def resolve_roles(requested):
        """Map visible CUDA role ordinals to physical RTX devices once before startup."""
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
            text=True,
        )
        inventory = [
            {
                "index": int(row[0].strip()),
                "uuid": row[1].strip(),
                "pci_bus_id": row[2].strip(),
                "name": row[3].strip(),
            }
            for row in csv.reader(io.StringIO(raw))
        ]

        def pci_key(value):
            domain, bus, tail = value.lower().split(":")
            device, function = tail.split(".")
            return tuple(int(part, 16) for part in (domain, bus, device, function))

        from rbench.runtime.gpu_evidence import assignment, normalize_uuid

        assigned = assignment()
        if assigned is not None and os.environ.get("CUDA_VISIBLE_DEVICES") != str(
            assigned["physical_index"]
        ):
            raise RuntimeError("CUDA_VISIBLE_DEVICES does not match the explicit GPU assignment")
        cuda = {row["cuda_ordinal"]: row for row in CudaDevices.inventory()}
        roles = {}
        for role, ordinal in requested.items():
            if ordinal not in cuda:
                raise RuntimeError(
                    f"{role} CUDA device {ordinal} is unavailable; "
                    f"visible CUDA ordinals: {sorted(cuda)}"
                )
            identity = cuda[ordinal]
            matches = [
                row
                for row in inventory
                if pci_key(row["pci_bus_id"]) == pci_key(identity["pci_bus_id"])
            ]
            if len(matches) != 1:
                raise RuntimeError(f"{role} CUDA/RTX PCI mapping is ambiguous: {identity}")
            physical = matches[0]
            rtx_gpu = physical["index"]
            if assigned is not None:
                expected = normalize_uuid(assigned["physical_uuid"])
                if (
                    ordinal != 0
                    or physical["index"] != assigned["physical_index"]
                    or normalize_uuid(physical["uuid"]) != expected
                    or normalize_uuid(identity["cuda_uuid"]) != expected
                ):
                    raise RuntimeError(f"{role} does not match the explicit GPU assignment")
                rtx_gpu = assigned["vulkan_index"]
            roles[role] = {
                **identity,
                "rtx_gpu_index": rtx_gpu,
                "nvml_uuid": physical["uuid"],
            }
        return inventory, roles

    @staticmethod
    def _query():
        """Read visible ordinals and PCI identities through the CUDA driver."""
        import ctypes
        from uuid import UUID

        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")

        def require(status):
            if status:
                raise RuntimeError(f"CUDA driver inventory error: {status}")

        require(driver.cuInit(0))
        count = ctypes.c_int()
        require(driver.cuDeviceGetCount(ctypes.byref(count)))
        devices = []
        for ordinal in range(count.value):
            device = ctypes.c_int()
            require(driver.cuDeviceGet(ctypes.byref(device), ordinal))
            identity = (ctypes.c_ubyte * 16)()
            require(driver.cuDeviceGetUuid(ctypes.byref(identity), device))
            bus = ctypes.create_string_buffer(64)
            require(driver.cuDeviceGetPCIBusId(bus, len(bus), device))
            devices.append(
                {
                    "cuda_ordinal": ordinal,
                    "cuda_uuid": f"GPU-{UUID(bytes=bytes(identity))}",
                    "pci_bus_id": bus.value.decode(),
                }
            )
        return devices


class SimulationSession(ResourceScope):
    exit_code: int = 0

    def launch(
        self,
        config,
        *,
        create_world=True,
        physics_threads=None,
        app_device=None,
        work_dir=None,
        cache_role="physics",
    ):
        """Create the app, register cleanup, apply thread budgets, and optionally build a world."""
        if hasattr(self, "app"):
            raise RuntimeError(
                "one SimulationSession runs one batch; use a new worker for the next batch"
            )
        rtx_gpu = config.rendering.gpu_id
        if app_device is None:
            requested = {"renderer": rtx_gpu}
            if config.simulation.device.startswith("cuda:"):
                requested["physics"] = int(config.simulation.device.split(":")[1])
            self.gpu_inventory, self.device_roles = CudaDevices.resolve_roles(requested)
            owner = self.device_roles.get("physics", self.device_roles["renderer"])
            app_device = f"cuda:{owner['cuda_ordinal']}"
            rtx_gpu = self.device_roles["renderer"]["rtx_gpu_index"]
        threads = self._cpu_thread_limit()
        self._launch_app(
            config,
            threads=threads,
            create_world=create_world,
            physics_threads=physics_threads,
            app_device=app_device,
            work_dir=work_dir,
            rtx_gpu=rtx_gpu,
            cache_role=cache_role,
        )
        self._configure_threads(threads)
        if app_device.startswith("cuda:") and app_device != "cuda:0":
            # AppLauncher selects Torch's device, but bundled Warp defaults to cuda:0.
            # Import Warp only after the SDK has loaded its matching implementation.
            import warp as wp

            wp.set_device(app_device)
        from rbench.env.world import IsaacWorld

        self.world = self.own(IsaacWorld(config)) if create_world else None
        if self.world is not None:
            self.world.torch_threads_actual = self.torch_threads_actual
        return self.world

    def reset_world(self, config):
        """Replace an episode scene while retaining the application and shader caches."""
        if self.world is None:
            raise RuntimeError("scene reset requires a session owning an IsaacWorld")
        previous = self.world.config
        if (
            previous.simulation.device != config.simulation.device
            or previous.rendering.gpu_id != config.rendering.gpu_id
            or previous.camera.enabled != config.camera.enabled
        ):
            raise ValueError("episode reuse requires the same physics and rendering devices")
        simulation = self.world.sim
        # World cleanup unsubscribes IsaacLab's render-until-play STOP callback.
        # Stop only after that cleanup so scene replacement can proceed.
        self.release(self.world)
        if simulation is not None:
            simulation.stop()
            simulation.clear_all_callbacks()
        from isaaclab.sim import create_new_stage

        from rbench.env.world import IsaacWorld

        create_new_stage()
        self.world = self.own(IsaacWorld(config))
        self.world.torch_threads_actual = self.torch_threads_actual
        return self.world

    def _launch_app(
        self,
        config,
        *,
        threads,
        create_world,
        physics_threads,
        app_device,
        work_dir=None,
        rtx_gpu=None,
        cache_role="physics",
    ):
        rtx_gpu = config.rendering.gpu_id if rtx_gpu is None else rtx_gpu
        work_args = ""
        if work_dir is not None:
            root = Path(work_dir).resolve()
            # AppLauncher splits kit_args on whitespace.
            if " " in str(root):
                raise ValueError("SDK work directory requires a path without spaces")
            root.mkdir(parents=True, exist_ok=True)
            work_args = f" --portable-root {root.as_posix()}"
        thread_args = (
            f" --/plugins/carb.tasking.plugin/threadCount={threads}"
            f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}"
            if threads is not None
            else ""
        )
        if physics_threads is not None:
            if type(physics_threads) is not int or physics_threads < 2:
                raise ValueError("physics_threads must be an integer of at least 2")
            thread_args += f" --/persistent/physics/numThreads={physics_threads}"
        render_settings = config.rendering.settings.get("carb_settings") or {}
        if (
            not create_world
            and config.camera.enabled
            and render_settings.get("/app/useFabricSceneDelegate") is False
        ):
            # The camera process selects its scene delegate at Kit startup.
            work_args += " --/app/useFabricSceneDelegate=false"
        from isaaclab.app import AppLauncher

        launcher_type = AppLauncher
        app_ordinal = (
            int(app_device.split(":")[1]) if app_device and app_device.startswith("cuda:") else 0
        )
        if threads is not None or app_ordinal != rtx_gpu:

            class ConfiguredAppLauncher(AppLauncher):
                def _create_app(self):
                    # Set thread budgets and the RTX device before SDK startup to preserve physical-device mapping.
                    if threads is not None:
                        self._sim_app_config["limit_cpu_threads"] = threads
                    self._sim_app_config["active_gpu"] = rtx_gpu
                    super()._create_app()

            launcher_type = ConfiguredAppLauncher
        with kit_command_line():
            launcher = launcher_type(
                headless=True,
                fast_shutdown=True,
                enable_cameras=config.camera.enabled,
                multi_gpu=False,
                **({"device": app_device} if app_device is not None else {}),
                kit_args=texture_cache_kit_args()
                + portable_kit_args()
                + work_args
                + kit_cache_kit_args(cache_role)
                + thread_args
                + f" --/renderer/activeGpu={rtx_gpu} --/renderer/multiGpu/enabled=false",
            )
        self.app = launcher.app
        self.app_cuda_device_id = getattr(launcher, "device_id", None)
        from types import SimpleNamespace

        def close_app():
            # Kit fast shutdown may exit Python immediately; post the final failure status before closing.
            if self.exit_code or self._errors:
                self.app.app.post_quit(1 if self._errors else self.exit_code)
            self.app.close(wait_for_replicator=False, skip_cleanup=True)

        self.own(SimpleNamespace(close=close_app))

    @staticmethod
    def _cpu_thread_limit():
        """Use the deployment thread budget when configured."""
        value = os.environ.get("RBENCH_CPU_THREADS")
        if value is None:
            return None
        if not value.isdecimal() or int(value) <= 0:
            raise ValueError("RBENCH_CPU_THREADS must be a positive integer")
        return int(value)

    def _configure_threads(self, threads):
        from types import SimpleNamespace

        if threads is not None:
            # SimulationApp resets these to its default during startup.
            for field in (
                "PXR_WORK_THREAD_LIMIT",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                os.environ[field] = str(threads)
        self.torch_threads_actual = None
        if threads is not None:
            import torch

            previous = torch.get_num_threads()
            if previous > threads:
                # Changing environment variables after SDK startup does not resize an existing Torch thread pool.
                torch.set_num_threads(threads)
                self.own(SimpleNamespace(close=lambda: torch.set_num_threads(previous)))
            self.torch_threads_actual = torch.get_num_threads()

    def run_environment(
        self, config, *, source_factory=None, prepare_only=False, record_readiness=False
    ):
        from rbench.runtime.environment import RBenchEnvironment

        self.environment_run = RBenchEnvironment(self, config, source_factory=source_factory)
        self.environment_run.collection_readiness = record_readiness or prepare_only
        if prepare_only:
            try:
                self.environment_run.reset()
                return {"valid": True, "outcome": "startup_probe"}
            finally:
                self.environment_run.close()
        return self.environment_run.run(
            finish_expert_after_success=config.run.finish_expert_after_success
        )

    def run_parallel(self, config, *, source_factory=None):
        return self.run_environment(config, source_factory=source_factory)

    def cancel(self, episode_id=None):
        if hasattr(self, "environment_run"):
            self.environment_run.cancel(episode_id)


@contextmanager
def kit_command_line():
    """Isolate application CLI from Kit; restore even on startup failure.

    IsaacLab may append its explicit kit_args to this temporary list. Do not
    forward RBench options or a launch wrapper's positional evidence directory.
    """
    original = sys.argv
    sys.argv = original[:1]
    try:
        yield
    finally:
        sys.argv = original


def configure_warp_cache() -> str | None:
    """Avoid Warp's native Windows cache failure under a non-ASCII home path."""
    if os.name != "nt":
        return os.environ.get("WARP_CACHE_PATH")
    configured = os.environ.get("WARP_CACHE_PATH")
    if configured:
        return configured
    if str(Path.home()).isascii():
        return None
    cache = Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "RBenchWarpCache"
    if not str(cache).isascii() or " " in str(cache):
        raise ValueError("Set WARP_CACHE_PATH to an ASCII path without spaces")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["WARP_CACHE_PATH"] = str(cache.resolve())
    return os.environ["WARP_CACHE_PATH"]


def texture_cache_kit_args():
    """Use a writable, ASCII texture cache for Kit's native Windows loader."""
    cache = Path(
        os.environ.get("RBENCH_TEXTURE_CACHE", Path(tempfile.gettempdir()) / "rbench-texture-cache")
    )
    if os.name == "nt" and (not str(cache).isascii() or " " in str(cache)):
        cache = Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "RBenchTextureCache"
    cache.mkdir(parents=True, exist_ok=True)
    if " " in str(cache):
        raise ValueError("Set RBENCH_TEXTURE_CACHE to a path without spaces")
    return f"--/rtx-transient/resourcemanager/localTextureCachePath={cache.resolve().as_posix()}"


def portable_kit_args():
    """Keep configured Kit user files inside the deployment directory."""
    configured = os.environ.get("RBENCH_KIT_ROOT")
    if not configured:
        return ""
    root = Path(configured).resolve()
    if " " in str(root):
        raise ValueError("RBENCH_KIT_ROOT requires a path without spaces")
    root.mkdir(parents=True, exist_ok=True)
    return f" --portable-root {root.as_posix()}"


def kit_cache_kit_args(role="physics"):
    """Reuse a configured worker's caches while retaining per-run Kit user files.

    Deployments set RBENCH_KIT_CACHE to a stable directory unique to the worker.
    Separate app roles avoid concurrent renderer/physics cache database locks.
    """
    configured = os.environ.get("RBENCH_KIT_CACHE")
    if not configured:
        return ""
    if role not in {"physics", "renderer"}:
        raise ValueError("Kit cache role must be physics or renderer")
    cache = Path(configured).resolve() / role
    if any(character.isspace() for character in str(cache)):
        raise ValueError("RBENCH_KIT_CACHE requires a path without whitespace")
    cache.mkdir(parents=True, exist_ok=True)
    # Override cache tokens only. The portable root still owns each run's
    # logs, data, configuration and crash reports. Kit supplies cache_postfix
    # (e.g. Kit/107.3/69cbf6ad), retaining SDK-version cache separation.
    return (
        f" --/app/tokens/omni_cache={cache.as_posix()}"
        f" --/app/tokens/cache={cache.as_posix()}/" + "${cache_postfix}"
    )


def cpu_thread_limit():
    """Use an explicit deployment budget; leave desktop SDK defaults unchanged."""
    value = os.environ.get("RBENCH_CPU_THREADS")
    if value is None:
        return None
    if not value.isdecimal() or int(value) <= 0:
        raise ValueError("RBENCH_CPU_THREADS must be a positive integer")
    return int(value)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query CUDA devices before SDK startup.")
    parser.add_argument("--list-cuda-devices", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(CudaDevices._query()))
