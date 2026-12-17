"""Build and install optional C++ extensions into the active Python environment."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
from importlib.util import find_spec
from pathlib import Path, PurePosixPath

from ruabench.core.native import default_target_dir

LOG = logging.getLogger(__name__)
SOURCE_DIR = Path(__file__).resolve().parent
VULKAN_HEADERS_RELEASE = "1.3.239"
# Preserve the validated layer declaration independently of the build-header release.
LAYER_API_VERSION = "1.3.239"

STANDALONE_SPECS = (
    (
        "fast_control",
        SOURCE_DIR / "_fast_control.cpp",
        "_fast_control",
        "apply_implicit_pd",
    ),
    (
        "fast_kinematics",
        SOURCE_DIR / "_fast_kinematics.cpp",
        "_fast_kinematics",
        "rigid_rotations",
    ),
    (
        "fast_contacts",
        SOURCE_DIR / "_fast_contacts.cpp",
        "_fast_contacts",
        "accumulate_cpu_contacts_fast",
    ),
    (
        "fast_state",
        SOURCE_DIR / "_fast_state.cpp",
        "_fast_state",
        "copy_plain",
    ),
    (
        "stamp_geometry",
        SOURCE_DIR / "stamp_geometry.cpp",
        "stamp_geometry_native",
        "project",
    ),
)


def run_command(command):
    """Stream command output to the console and logger."""
    LOG.info("Running: %s", shlex.join(map(str, command)))
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        for line in process.stdout:
            LOG.info("%s", line.rstrip())
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def ensure_package_dir(destination: Path) -> Path:
    """Create the ``ruabench_native`` package directory in ``platlib`` if missing."""
    destination.mkdir(parents=True, exist_ok=True)
    init_file = destination / "__init__.py"
    if not init_file.exists():
        init_file.write_text(
            '"""Compiled optional C++ extensions for RUABench."""\n', encoding="utf-8"
        )
    return destination


def prepare_headers(directory: Path) -> Path:
    """Download the fixed official Vulkan header release without changing system directories."""
    archive_root = PurePosixPath(f"Vulkan-Headers-{VULKAN_HEADERS_RELEASE}/include")
    url = (
        "https://codeload.github.com/KhronosGroup/Vulkan-Headers/"
        f"tar.gz/refs/tags/v{VULKAN_HEADERS_RELEASE}"
    )
    archive_path = directory / "headers.tar.gz"
    LOG.info("Downloading Vulkan-Headers: %s", url)
    with urllib.request.urlopen(url, timeout=60) as response:
        with archive_path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    include = directory / "include"
    with tarfile.open(archive_path) as archive:
        for member in archive:
            source = PurePosixPath(member.name)
            if not member.isfile() or not source.is_relative_to(archive_root):
                continue
            relative = source.relative_to(archive_root)
            if ".." in relative.parts:
                raise ValueError(f"Invalid header archive path: {member.name}")
            target = include.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream, target.open("wb") as output:
                shutil.copyfileobj(stream, output)
    return include


def build_high_priority(prefix: str | Path) -> Path:
    """Compile and verify the Vulkan HIGH layer before publishing it into the environment."""
    if sys.platform != "linux":
        raise RuntimeError("The Vulkan HIGH queue-priority layer is only supported on Linux")
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        raise RuntimeError("A C++17 compiler is required; install it and rerun this builder")
    destination = Path(prefix) / "share/ruabench/vulkan"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination) as directory:
        staging = Path(directory)
        include = prepare_headers(staging)
        library = staging / "libruabench_queue_priority.so"
        run_command(
            [
                compiler,
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O2",
                "-fvisibility=hidden",
                "-I",
                str(include),
                str(SOURCE_DIR / "render_priority.cpp"),
                "-o",
                str(library),
            ]
        )
        loaded = ctypes.CDLL(str(library))
        for symbol in (
            "vkNegotiateLoaderLayerInterfaceVersion",
            "vkGetInstanceProcAddr",
            "vkGetDeviceProcAddr",
            "vkCreateInstance",
            "vkCreateDevice",
        ):
            getattr(loaded, symbol)
        # The manifest uses the existing validated declaration, not a driver-version check.
        manifest = {
            "file_format_version": "1.1.2",
            "layer": {
                "name": "VK_LAYER_RUABENCH_queue_priority",
                "type": "GLOBAL",
                "library_path": "../libruabench_queue_priority.so",
                "api_version": LAYER_API_VERSION,
                "implementation_version": 1,
                "description": "RUABench renderer HIGH queue priority",
                "enable_environment": {"RUABENCH_QUEUE_PRIORITY_ACTIVE": "1"},
                "disable_environment": {"RUABENCH_DISABLE_PRIORITY": "1"},
            },
        }
        staged_manifest = staging / "VK_LAYER_RUABENCH_queue_priority.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifests = destination / "implicit_layer.d"
        manifests.mkdir(exist_ok=True)
        # Keep a previous installation intact if download, compilation or loading fails.
        os.replace(library, destination / library.name)
        os.replace(staged_manifest, manifests / staged_manifest.name)
    return destination


def build_contact_reader(
    physx_headers,
    *,
    solver_api: bool = False,
    usd_headers=None,
    extra_includes=(),
    target_dir: Path | None = None,
) -> Path:
    """Build the optional PhysX contact reader into ``site-packages/ruabench_native``."""
    if sys.platform != "linux":
        raise RuntimeError("The native contact build currently supports Linux")
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("A C++17 compiler is required")
    isaac = find_spec("isaacsim")
    torch = find_spec("torch")
    if isaac is None or torch is None:
        raise RuntimeError("Run the builder with the Isaac environment's Python")
    kit = Path(os.environ.get("ISAAC_KIT", Path(isaac.origin).parent / "kit")).resolve()
    headers = Path(physx_headers).resolve()
    includes = [
        Path(sysconfig.get_path("include")),
        Path(torch.origin).parent / "include",
        kit / "dev/include",
        headers / "omni/include",
    ]
    required = [kit / "libcarb.so", includes[-1] / "omni/physx/IPhysxSimulation.h"]
    libraries = [kit / "libcarb.so"]
    library_dirs = [kit]
    defines = []
    if solver_api:
        if usd_headers is None:
            raise ValueError("--solver-api requires --usd-headers")
        usd = Path(usd_headers).resolve()
        required += [headers / "physx/include/PxScene.h", usd / "pxr/pxr.h"]
        includes += [headers / "physx/include", usd]
        candidates = {
            p.resolve() for p in kit.parent.glob("exts*/omni.usd.libs*/bin/libusd_sdf.so")
        }
        if len(candidates) != 1:
            raise RuntimeError("Expected one matching SDK usd_sdf library")
        libraries += list(candidates)
        library_dirs += [libraries[-1].parent]
        defines = ["-DRUABENCH_PHYSX_SOLVER_API", "-DPX_PHYSX_STATIC_LIB"]
    includes += [Path(p).resolve() for p in extra_includes]
    missing = [str(p) for p in required if not p.is_file()]
    missing += [str(p) for p in includes if not p.is_dir()]
    if missing:
        raise FileNotFoundError("Missing SDK build inputs: " + ", ".join(missing))

    source = SOURCE_DIR / "contact_reader.cpp"
    destination = ensure_package_dir(
        default_target_dir() if target_dir is None else Path(target_dir)
    )
    target = destination / ("_contact_reader" + sysconfig.get_config_var("EXT_SUFFIX"))
    provenance_dir = Path(sys.prefix) / "share/ruabench/native-build"
    provenance_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = provenance_dir / "contact-reader.json"

    def digest(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def ensure_not_loaded():
        for process in Path("/proc").iterdir():
            if not process.name.isdigit():
                continue
            try:
                if str(target) in (process / "maps").read_text():
                    raise RuntimeError("Native module is still loaded by PID " + process.name)
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue

    ensure_not_loaded()
    with tempfile.TemporaryDirectory(prefix=".build-contact-", dir=destination) as directory:
        staging = Path(directory)
        library = staging / target.name
        dependencies = staging / "dependencies.d"
        command = [
            compiler,
            "-O3",
            "-shared",
            "-std=c++17",
            "-fPIC",
            "-fvisibility=hidden",
            *defines,
            *["-I" + str(p) for p in includes],
            "-MMD",
            "-MF",
            str(dependencies),
            str(source),
            *[flag for p in library_dirs for flag in ("-L" + str(p), "-Wl,-rpath," + str(p))],
            "-lcarb",
            *(["-lusd_sdf"] if solver_api else []),
            "-o",
            str(library),
        ]
        LOG.info("Building contact reader: %s", shlex.join(command))
        result = subprocess.run(command, capture_output=True, text=True)
        (provenance_dir / "contact-reader.log").write_text(
            result.stdout + result.stderr, encoding="utf-8"
        )
        result.check_returncode()
        check = (
            "import importlib.util,json,sys;"
            "s=importlib.util.spec_from_file_location('_contact_reader',sys.argv[1]);"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "assert m.CONTACT_READER_API==3;"
            "assert hasattr(m,'configure_solver_batch')==bool(int(sys.argv[2]));"
            "print(json.dumps({'contact_api':m.CONTACT_READER_API,"
            "'solver_api':hasattr(m,'configure_solver_batch')}))"
        )
        library_paths = [*library_dirs, Path(sysconfig.get_config_var("LIBDIR"))]
        validation_env = {
            **os.environ,
            "LD_LIBRARY_PATH": os.pathsep.join(
                [str(p) for p in library_paths] + [os.environ.get("LD_LIBRARY_PATH", "")]
            ),
        }
        validation = subprocess.run(
            [sys.executable, "-c", check, str(library), str(int(solver_api))],
            capture_output=True,
            text=True,
            env=validation_env,
        )
        (provenance_dir / "contact-reader-validation.log").write_text(
            validation.stdout + validation.stderr, encoding="utf-8"
        )
        validation.check_returncode()
        dependency_text = dependencies.read_text().partition(":")[2].replace("\\\n", " ")
        paths = {Path(p).resolve() for p in shlex.split(dependency_text)}
        paths.update(libraries)
        paths.add(Path(compiler).resolve())
        linked = subprocess.run(
            ["ldd", str(library)], capture_output=True, text=True, check=True, env=validation_env
        )
        if "not found" in linked.stdout:
            raise RuntimeError("Unresolved native dependency: " + linked.stdout)
        paths.update(Path(p).resolve() for p in re.findall(r"=> (/\S+)", linked.stdout))
        manifest = {
            "source": str(source),
            "source_sha256": digest(source),
            "builder_sha256": digest(Path(__file__)),
            "native": str(target),
            "native_sha256": digest(library),
            "compiler": subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
            "command": command,
            "python": sys.executable,
            "python_version": sys.version,
            "solver_api": solver_api,
            "validation": json.loads(validation.stdout.splitlines()[-1]),
            "inputs": {str(p): digest(p) for p in sorted(paths) if p.is_file()},
            "linked_libraries": linked.stdout,
            "validation_library_paths": [str(p) for p in library_paths],
            "include_environment": {
                key: os.environ.get(key) for key in ("CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH")
            },
        }
        ensure_not_loaded()
        manifest_temp = staging / "contact-reader.json"
        manifest_temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(library, target)
        os.replace(manifest_temp, manifest_path)
    LOG.info("Contact module: %s; provenance: %s", target, manifest_path)
    return manifest_path


def build_python_extension(
    source: Path,
    module: str,
    entrypoint: str,
    *,
    target_dir: Path | None = None,
) -> Path:
    """Build and verify a standalone CPython extension before publishing it to ``platlib``."""
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or not compiler[0]:
        raise ValueError("CXX must name a C++17 compiler")
    if shutil.which(compiler[0]) is None:
        raise FileNotFoundError(f"C++ compiler not found: {compiler[0]}")
    destination = ensure_package_dir(
        default_target_dir() if target_dir is None else Path(target_dir)
    )
    target = destination / (module + sysconfig.get_config_var("EXT_SUFFIX"))
    link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination) as directory:
        output = Path(directory) / target.name
        run_command(
            [
                *compiler,
                "-std=c++17",
                *link,
                "-O3",
                "-fPIC",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-I" + sysconfig.get_path("include"),
                str(source),
                "-o",
                str(output),
            ]
        )
        if not output.is_file():
            raise RuntimeError(f"Compiler did not produce {target.name}")
        # Load only the staged candidate in a fresh interpreter before replacing an existing build.
        run_command(
            [
                sys.executable,
                "-I",
                "-c",
                "import sys\nsys.path.insert(0, sys.argv[1])\n"
                "fn = getattr(__import__(sys.argv[2]), sys.argv[3])\n"
                "if not callable(fn): raise TypeError('expected a callable extension function')",
                directory,
                module,
                entrypoint,
            ]
        )
        output.replace(target)
    return target


def runtime_arguments(argv=None):
    """Parse builder CLI flags. Default builds all standalone C++17 runtime extensions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        "--fast-native",
        dest="build_all",
        action="store_true",
        help="Build all standalone C++17 runtime extensions (default when no target flag is set)",
    )
    parser.add_argument(
        "--fast-control",
        action="store_true",
        help="Build the CPU implicit actuator PD extension",
    )
    parser.add_argument(
        "--fast-kinematics",
        action="store_true",
        help="Build the rigid-body rotation extension",
    )
    parser.add_argument(
        "--fast-contacts",
        action="store_true",
        help="Build the CPU contact norm/peak accumulator extension",
    )
    parser.add_argument(
        "--fast-state",
        action="store_true",
        help="Build the terminal state copier extension",
    )
    parser.add_argument(
        "--stamp-geometry",
        action="store_true",
        help="Build the W-U08 stamp projection extension",
    )
    parser.add_argument(
        "--contact-reader",
        action="store_true",
        help="Build the optional Linux PhysX native contact reader",
    )
    parser.add_argument(
        "--vulkan-layer",
        action="store_true",
        help="Build the optional Linux Vulkan HIGH queue-priority layer",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Override the output directory for Python extensions (default: platlib/ruabench_native)",
    )
    parser.add_argument(
        "--physx-headers", type=Path, help="Matching PhysX source root containing omni/include"
    )
    parser.add_argument(
        "--solver-api", action="store_true", help="Include the optional CPU solver API"
    )
    parser.add_argument("--usd-headers", type=Path, help="Matching generated OpenUSD header root")
    parser.add_argument("--extra-include", action="append", type=Path, default=[])
    args = parser.parse_args(argv)
    if args.contact_reader and args.physx_headers is None:
        parser.error("--contact-reader requires --physx-headers")
    if not args.contact_reader and (
        args.physx_headers or args.solver_api or args.usd_headers or args.extra_include
    ):
        parser.error("Native contact build options require --contact-reader")
    if args.solver_api and args.usd_headers is None:
        parser.error("--solver-api requires --usd-headers")
    return args


def _selected_standalone_specs(args):
    explicit = [spec for spec in STANDALONE_SPECS if getattr(args, spec[0], False)]
    if args.build_all:
        return list(STANDALONE_SPECS)
    if explicit:
        return explicit
    if not args.contact_reader and not args.vulkan_layer:
        return list(STANDALONE_SPECS)
    return []


def main(argv=None):
    """Build selected optional C++ extensions into the active environment without starting Isaac."""
    args = runtime_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    standalone = _selected_standalone_specs(args)
    for flag, source, module, entrypoint in standalone:
        try:
            target = build_python_extension(source, module, entrypoint, target_dir=args.target_dir)
            LOG.info("Installed %s -> %s", module, target)
        except Exception:
            LOG.exception("Native %s build failed", flag.replace("_", " "))
            return 1

    if args.contact_reader:
        try:
            build_contact_reader(
                args.physx_headers,
                solver_api=args.solver_api,
                usd_headers=args.usd_headers,
                extra_includes=args.extra_include,
                target_dir=args.target_dir,
            )
        except Exception:
            LOG.exception("Native contact build failed")
            return 1

    if args.vulkan_layer:
        try:
            destination = build_high_priority(sys.prefix)
            LOG.info("Vulkan HIGH layer installed: %s", destination)
        except Exception:
            LOG.exception("Vulkan HIGH layer build failed")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
