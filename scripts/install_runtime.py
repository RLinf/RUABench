"""Install runtime dependencies/HIGH layer, or build the native contact reader."""

import ctypes
import importlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path, PurePosixPath

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
VULKAN_HEADERS_RELEASE = "1.3.239"
# Preserve the validated layer declaration independently of the build-header release.
LAYER_API_VERSION = "1.3.239"


def run_command(command):
    """Stream command output to the console and installation log."""
    LOG.info("Running: %s", shlex.join(map(str, command)))
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        for line in process.stdout:
            LOG.info("%s", line.rstrip())
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def install_dependencies():
    """Preserve existing SDK packages while installing project requirements with uv."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required; install uv before running this installer")
    with tempfile.TemporaryDirectory(prefix="rbench-dependencies-") as directory:
        constraints = Path(directory) / "installed.txt"
        with (ROOT / "pyproject.toml").open("rb") as stream:
            project_name = tomllib.load(stream)["project"]["name"]
        frozen = subprocess.run(
            [
                uv,
                "pip",
                "freeze",
                "--python",
                sys.executable,
                "--exclude-editable",
                "--exclude",
                project_name,
            ],
            capture_output=True,
            text=True,
        )
        if frozen.stderr:
            LOG.log(
                logging.ERROR if frozen.returncode else logging.INFO, "%s", frozen.stderr.rstrip()
            )
        frozen.check_returncode()
        # Existing package versions remain fixed; missing project dependencies may be added.
        constraints.write_text(frozen.stdout, encoding="utf-8")
        run_command(
            [
                uv,
                "pip",
                "install",
                "--python",
                sys.executable,
                "--constraint",
                str(constraints),
                "--editable",
                str(ROOT),
            ]
        )
    importlib.invalidate_caches()
    for module in ("numpy", "cv2", "omegaconf", "yaml", "scipy.spatial.transform"):
        importlib.import_module(module)


def prepare_headers(directory):
    """Download the fixed official header release without changing system directories."""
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


def build_high_priority(prefix):
    """Compile and verify the layer before publishing it inside the target environment."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        raise RuntimeError("A C++17 compiler is required; install it and rerun this installer")
    destination = Path(prefix) / "share/rbench/vulkan"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination) as directory:
        staging = Path(directory)
        include = prepare_headers(staging)
        library = staging / "librbench_queue_priority.so"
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
                str(ROOT / "rbench/env/render_priority.cpp"),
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
                "name": "VK_LAYER_RBENCH_queue_priority",
                "type": "GLOBAL",
                "library_path": "../librbench_queue_priority.so",
                "api_version": LAYER_API_VERSION,
                "implementation_version": 1,
                "description": "RBench renderer HIGH queue priority",
                "enable_environment": {"RBENCH_QUEUE_PRIORITY_ACTIVE": "1"},
                "disable_environment": {"RBENCH_DISABLE_PRIORITY": "1"},
            },
        }
        staged_manifest = staging / "VK_LAYER_RBENCH_queue_priority.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifests = destination / "implicit_layer.d"
        manifests.mkdir(exist_ok=True)
        # Keep a previous installation intact if download, compilation or loading fails.
        os.replace(library, destination / library.name)
        os.replace(staged_manifest, manifests / staged_manifest.name)
    return destination


def build_contact_reader(physx_headers, *, solver_api=False, usd_headers=None, extra_includes=()):
    """Build this checkout's contact module with fixed flags and SDK provenance."""
    import hashlib
    import re
    import sysconfig
    from importlib.util import find_spec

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
        defines = ["-DRBENCH_PHYSX_SOLVER_API", "-DPX_PHYSX_STATIC_LIB"]
    includes += [Path(p).resolve() for p in extra_includes]
    missing = [str(p) for p in required if not p.is_file()]
    missing += [str(p) for p in includes if not p.is_dir()]
    if missing:
        raise FileNotFoundError("Missing SDK build inputs: " + ", ".join(missing))
    source = ROOT / "rbench/env/scene/contact_reader.cpp"
    target = source.with_name("_contact_reader" + sysconfig.get_config_var("EXT_SUFFIX"))
    output = ROOT / "outputs/native-build"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "contact-reader.json"

    def digest(path):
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
    with tempfile.TemporaryDirectory(prefix="contact-", dir=output) as directory:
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
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (output / "contact-reader.log").write_text(result.stdout + result.stderr)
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
        (output / "contact-reader-validation.log").write_text(validation.stdout + validation.stderr)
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
        manifest_temp.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(library, target)
        os.replace(manifest_temp, manifest_path)
    LOG.info("Contact module: %s; provenance: %s", target, manifest_path)
    return manifest_path


def runtime_arguments(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contact-reader", action="store_true", help="Build only the native contact reader"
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
        parser.error("Native build options require --contact-reader")
    if args.solver_api and args.usd_headers is None:
        parser.error("--solver-api requires --usd-headers")
    return args


def main(argv=None):
    """Install into the interpreter that will run the simulation; never initialize the SDK."""
    args = runtime_arguments(argv)
    if args.contact_reader:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        try:
            build_contact_reader(
                args.physx_headers,
                solver_api=args.solver_api,
                usd_headers=args.usd_headers,
                extra_includes=args.extra_include,
            )
            return 0
        except Exception:
            LOG.exception("Native contact build failed")
            return 1
    target = Path(sys.prefix) / "share/rbench"
    target.mkdir(parents=True, exist_ok=True)
    log = target / "install.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [installation] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log, encoding="utf-8")],
    )
    try:
        if sys.platform != "linux":
            raise RuntimeError(
                "This installer prepares Linux HIGH rendering; other workflows use uv sync"
            )
        LOG.info("Target interpreter: %s; prefix: %s", sys.executable, sys.prefix)
        LOG.info("Installed Python packages are preserved; dependency conflicts stop installation")
        install_dependencies()
        destination = build_high_priority(sys.prefix)
        LOG.info("HIGH layer installed: %s", destination)
        LOG.info("GPU acceptance is checked at renderer startup; no GPU or Isaac was started")
        return 0
    except Exception:
        LOG.exception("Installation failed; details: %s", log)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
