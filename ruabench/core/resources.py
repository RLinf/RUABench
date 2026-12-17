import json
import os
import shutil
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from threading import local
from uuid import UUID

_affinity = local()
TEMP_KEYS = ("TMPDIR", "TMP", "TEMP")


def pins_simulation_cpu(env):
    return not env._manual and env.config.run.mode == "realtime"


@contextmanager
def simulation_worker_scope(env=None):
    """Use the planned placement during startup and the actual stepping mask for lazy IK."""
    if "RUABENCH_SIMULATION_CPU" not in os.environ or hasattr(_affinity, "reserve_cpu"):
        yield
        return
    # Eager IK inherits its controller's scope. A resumed manual iterator can stay
    # unpinned even after a policy takes over and clears the manual flag.
    _affinity.reserve_cpu = (
        pins_simulation_cpu(env) if env is not None else hasattr(_affinity, "slot")
    )
    try:
        yield
    finally:
        del _affinity.reserve_cpu


@contextmanager
def simulation_cpu_affinity(*, worker=None, worker_cpus=()):
    """Apply placement once, before a renderer or planner inherits the caller's CPU mask."""
    value = os.environ.get("RUABENCH_SIMULATION_CPU")
    if worker and not getattr(_affinity, "reserve_cpu", True):
        value = None
    if value is None and not worker_cpus:
        yield
        return
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        if worker_cpus:
            raise ValueError("renderer CPU placement requires sched_setaffinity")
        raise RuntimeError("RUABENCH_SIMULATION_CPU needs Linux thread affinity")
    allowed = os.sched_getaffinity(0)
    if value is not None and (not value.isdecimal() or int(value) not in allowed):
        raise ValueError(f"RUABENCH_SIMULATION_CPU={value!r} must be one of {sorted(allowed)}")
    main = {int(value)} if value is not None else set()
    slot = getattr(_affinity, "slot", None)
    # Validate the simulation CPU against the original mask before narrowing
    # it to a pool worker's dedicated cores.
    if worker_cpus:
        target = set(worker_cpus)
        if target & main:
            raise ValueError("renderer CPU placement conflicts with RUABENCH_SIMULATION_CPU")
    elif worker == "ik" and allowed == main and slot is not None:
        # Lazy IK starts after the stepping thread was pinned.
        target = slot - main
    else:
        target = allowed - main if worker else main
    if not target:
        raise ValueError("Worker needs another CPU when RUABENCH_SIMULATION_CPU is set")
    # Linux PID 0 denotes this thread. Already running SDK workers retain their masks.
    os.sched_setaffinity(0, target)
    if not worker and slot is None:
        _affinity.slot = allowed
    try:
        if worker_cpus and os.sched_getaffinity(0) != target:
            raise ValueError("renderer CPU placement is outside the allowed CPU set")
        yield
    finally:
        if not worker and slot is None:
            del _affinity.slot
        os.sched_setaffinity(0, allowed)


def compiler_environment(environment, *, root=None):
    """Return a copy; never change global environment or delete retained scratch."""
    result = dict(environment)
    root = Path(root or result.get("RUABENCH_COMPILER_TMP_ROOT") or tempfile.gettempdir()).resolve()
    # Leave ample room for nvcc's generated names. Reject a deep inherited root
    # explicitly instead of silently falling back to the evidence/cache tree.
    if not str(root).isascii() or len(os.fsencode(root)) > 80:
        raise ValueError(
            "compiler scratch root must be short ASCII; set RUABENCH_COMPILER_TMP_ROOT"
        )
    root.mkdir(parents=True, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="rbc-", dir=root)
    result.update({key: scratch for key in TEMP_KEYS})
    result["RUABENCH_COMPILER_TMP_ROOT"] = str(root)
    return result


def temporary_paths(environment):
    return {key: environment[key] for key in (*TEMP_KEYS, "RUABENCH_COMPILER_TMP_ROOT")}


def fd_readiness(fd):
    """Reuse readable/closed/error polling; platforms without poll delegate to standard process and
    pipe interfaces."""
    import select

    poll_type = getattr(select, "poll", None)
    if poll_type is None:
        return None
    poller = poll_type()
    poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    return lambda: bool(poller.poll(0))


class FrameStorage:
    """Own transient image rings separately from persistent videos and evidence."""

    def __init__(self, output, *, buffers=()):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        root = os.environ.get("RUABENCH_BUFFER_DIR")
        buffers = tuple(buffers)
        shared = None if root else self._reserve_shared_buffers(buffers)
        self._temporary = shared
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix="ruabench-frames-", dir=root)
        self.path = Path(self._temporary.name) if self._temporary is not None else self.output
        try:
            if shared is None:
                for name, size in buffers:
                    with (self.path / name).open("wb") as stream:
                        stream.truncate(size)
            (self.output / "buffers.json").write_text(json.dumps({"directory": str(self.path)}))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _reserve_shared_buffers(buffers):
        if not buffers or sys.platform != "linux" or not hasattr(os, "posix_fallocate"):
            return None
        try:
            temporary = tempfile.TemporaryDirectory(prefix="ruabench-frames-", dir="/dev/shm")
        except OSError:
            return None
        try:
            for name, size in buffers:
                with (Path(temporary.name) / name).open("xb") as stream:
                    # A free-space check cannot reserve pages against other renderers.
                    os.posix_fallocate(stream.fileno(), 0, size)
        except OSError:
            temporary.cleanup()
            return None
        return temporary

    @staticmethod
    def locate(output):
        output = Path(output)
        metadata = output / "buffers.json"
        return Path(json.loads(metadata.read_text())["directory"]) if metadata.exists() else output

    @staticmethod
    def cleanup_transient_dir(directory):
        """Remove a leaked /dev/shm or buffer scratch directory after parent death."""
        try:
            target = Path(directory)
            if target.name.startswith("ruabench-frames-") and target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass

    def close(self):
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None


class ResourceScope:
    def __init__(self):
        self._resources = []
        self._closed = set()
        self._errors = []

    def own(self, resource):
        if resource is not None and all(resource is not r for r in self._resources):
            self._resources.append(resource)
        return resource

    def close_one(self, resource):
        if resource is None or id(resource) in self._closed:
            return
        self._closed.add(id(resource))
        try:
            resource.close()
        except Exception as exc:
            self._errors.append(exc)
            raise

    def release(self, resource):
        """Close and release an owned episode resource before the next episode."""
        if not any(item is resource for item in self._resources):
            return
        self.close_one(resource)
        self._resources = [item for item in self._resources if item is not resource]
        self._closed.discard(id(resource))

    def close(self):
        for resource in reversed(self._resources):
            try:
                self.close_one(resource)
            except Exception:
                pass
        if self._errors:
            errors, self._errors = self._errors, []
            raise ExceptionGroup("resource cleanup failed", errors)


class RenderSlot:
    """Only the planner waits. A busy camera refreshes a short-lived pressure signal."""

    def __init__(self, uuid, *, directory=None):
        import errno

        gpu = UUID(str(uuid).removeprefix("GPU-"))
        name = f"ruabench-{os.getuid()}-{gpu}.lock"
        root = directory or os.environ.get("RUABENCH_BUFFER_DIR")
        if root:
            self.directory = Path(root).absolute()
            self.directory.mkdir(parents=True, exist_ok=True)
        else:
            self.directory = Path("/dev/shm")
        try:
            self.file = self._open(self.directory / name)
        except OSError as exc:
            if root or exc.errno not in (errno.ENOENT, errno.EROFS, errno.EACCES, errno.ENOSPC):
                raise
            self.directory = Path(tempfile.gettempdir())
            self.file = self._open(self.directory / name)
        self.refresh_path = self.directory / f"{name}.refresh"
        self.refresh_file = None
        self.last_signal = 0
        self.active = False

    @staticmethod
    def _open(path):
        flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path, flags, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            os.close(fd)
            raise ValueError("expected a user-owned GPU lock file")
        return os.fdopen(fd, "r+b", buffering=0)

    def observe(self, pending):
        if pending:
            now = time.monotonic_ns()
            if (
                now * 1e-9 - next(iter(pending.values())) > 0.080
                and now - self.last_signal > 5_000_000
            ):
                os.pwrite(self.file.fileno(), now.to_bytes(8, "little"), 0)
                self.last_signal = now

    @contextmanager
    def burst(self, *, refresh=False):
        import fcntl

        # A planner worker handles one request at a time. A nested SDK call
        # must not release its caller's lock on the same open file description.
        if self.active:
            yield
            return
        # Rebuilding hand transforms includes substantial host work. Admit
        # one refresh alongside one solver burst, both observing the same camera.
        if refresh and self.refresh_file is None:
            self.refresh_file = self._open(self.refresh_path)
        lock = self.refresh_file if refresh else self.file
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            # Camera producers never lock. Use the same clock on both sides
            # so wall-clock corrections cannot hide a recent pressure signal.
            deadline = time.monotonic_ns() + 60_000_000
            while time.monotonic_ns() < deadline:
                signal = int.from_bytes(os.pread(self.file.fileno(), 8, 0), "little")
                if not signal or not 0 <= time.monotonic_ns() - signal < 25_000_000:
                    break
                time.sleep(0.004)
            self.active = True
            yield
        finally:
            self.active = False
            fcntl.flock(lock, fcntl.LOCK_UN)

    def close(self):
        if self.refresh_file is not None:
            self.refresh_file.close()
        self.file.close()


class RuntimeCacheLease:
    """Lease one persistent SDK cache slot without sharing writable databases."""

    def __init__(self, root, *, template=None):
        from itertools import count
        from time import monotonic

        started = monotonic()
        template = Path(template).resolve() if template is not None else None
        if template is not None and not any(
            (template / role).is_dir() for role in ("physics", "renderer")
        ):
            raise ValueError(
                "cache template requires a completed worker's physics/renderer directories"
            )

        self.root = Path(root).expanduser().absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        for index in count():
            path = self.root / f"worker-{index}"
            path.mkdir(exist_ok=True)
            stream = (path / ".lease").open("a+b")
            try:
                if os.name == "nt":
                    import msvcrt

                    if stream.seek(0, 2) == 0:
                        stream.write(b"0")
                        stream.flush()
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                import errno

                stream.close()
                if error.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                continue
            try:
                if template is not None:
                    import shutil

                    for role in ("physics", "renderer"):
                        source, destination = template / role, path / role
                        if source.is_dir() and not destination.exists():
                            shutil.copytree(
                                source,
                                destination,
                                ignore=shutil.ignore_patterns("LOCK", "*.lock", ".lease"),
                            )
            except BaseException:
                stream.close()
                raise
            self.path, self.stream = path, stream
            self.preparation_s = monotonic() - started
            break

    def fileno(self):
        return self.stream.fileno()

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def watch_parent_process(
    parent_pid, *, on_parent_exit=None, before_force_exit=None, grace_s=3.0, poll_s=0.5
):
    """Monitor parent process liveness via getppid() and bound teardown if the parent dies.

    Uses process-level getppid() rather than Linux PR_SET_PDEATHSIG so worker-thread exits
    in the parent never trigger false positives. Returns a stop Event that normal shutdown
    sets once worker cleanup completes.
    """
    if parent_pid is None or parent_pid <= 1:
        return None
    import threading

    stop_event = threading.Event()

    def _watchdog():
        while not stop_event.wait(poll_s):
            if os.getppid() != parent_pid:
                if on_parent_exit is not None:
                    try:
                        on_parent_exit()
                    except Exception:
                        pass
                if not stop_event.wait(grace_s):
                    if before_force_exit is not None:
                        try:
                            before_force_exit()
                        except Exception:
                            pass
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                    except Exception:
                        pass
                    os._exit(1)
                return

    threading.Thread(target=_watchdog, name="ruabench-parent-watchdog", daemon=True).start()
    return stop_event
