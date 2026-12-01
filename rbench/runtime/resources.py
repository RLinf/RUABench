import json
import os
import sys
import tempfile
from pathlib import Path

TEMP_KEYS = ("TMPDIR", "TMP", "TEMP")


def compiler_environment(environment, *, root=None):
    """Return a copy; never change global environment or delete retained scratch."""
    result = dict(environment)
    root = Path(root or result.get("RBENCH_COMPILER_TMP_ROOT") or tempfile.gettempdir()).resolve()
    # Leave ample room for nvcc's generated names. Reject a deep inherited root
    # explicitly instead of silently falling back to the evidence/cache tree.
    if not str(root).isascii() or len(os.fsencode(root)) > 80:
        raise ValueError("compiler scratch root must be short ASCII; set RBENCH_COMPILER_TMP_ROOT")
    root.mkdir(parents=True, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="rbc-", dir=root)
    result.update({key: scratch for key in TEMP_KEYS})
    result["RBENCH_COMPILER_TMP_ROOT"] = str(root)
    return result


def temporary_paths(environment):
    return {key: environment[key] for key in (*TEMP_KEYS, "RBENCH_COMPILER_TMP_ROOT")}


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
        root = os.environ.get("RBENCH_BUFFER_DIR")
        buffers = tuple(buffers)
        shared = None if root else self._reserve_shared_buffers(buffers)
        self._temporary = shared
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix="rbench-frames-", dir=root)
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
            temporary = tempfile.TemporaryDirectory(prefix="rbench-frames-", dir="/dev/shm")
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


def close_resources(resources, output):
    errors = []
    for resource in resources:
        if resource is not None:
            try:
                resource.close()
            except Exception as exc:
                errors.append(exc)
    if errors:
        output = Path(output)
        (output / "cleanup_failure.txt").write_text(
            "\n".join(repr(e) for e in errors), encoding="utf-8"
        )
        path = output / "result.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            report.update(
                valid=False,
                outcome="infrastructure_invalid",
                infrastructure_reason="cleanup_failed",
            )
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise ExceptionGroup("episode resource cleanup failed", errors)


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
