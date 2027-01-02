"""Exercise the installer with local archives; no network or simulator required."""

import hashlib
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

INSTALLER = Path(__file__).resolve().parents[2] / "scripts/install.sh"


def executable(path, source):
    path.write_text(source)
    path.chmod(0o755)


@pytest.fixture
def setup(tmp_path):
    venv = tmp_path / "environment with spaces"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(sys.executable)
    commands = tmp_path / "commands"
    commands.mkdir()
    executable(
        commands / "uname", '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n'
    )
    executable(
        commands / "curl",
        '#!/bin/sh\nprintf "%s\\n" "$@" >> "$NONO_TEST_CURL_LOG"\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = -o ]; then cp "$NONO_TEST_ARCHIVE" "$2"; exit; fi\n'
        "  shift\ndone\nexit 2\n",
    )
    archive = tmp_path / "release.tgz"
    binary = b"#!/bin/sh\necho 'nono 0.82.0'\n"
    with tarfile.open(archive, "w:gz") as bundle:
        entry = tarfile.TarInfo("nono")
        entry.size = len(binary)
        entry.mode = 0o755
        bundle.addfile(entry, io.BytesIO(binary))
    env = {
        **os.environ,
        "PATH": f"{commands}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "NONO_TEST_ARCHIVE": str(archive),
        "NONO_TEST_CURL_LOG": str(tmp_path / "curl.log"),
        "GITHUB_PREFIX": "https://mirror.example/",
    }
    if sys.platform != "linux":
        # uname already emulates the Linux target. Keep the real library check
        # on Linux and simulate only the lookup on other development hosts.
        (tmp_path / "ctypes.py").write_text(
            "def CDLL(name):\n    assert name == 'libseccomp.so.2'\n"
        )
        env["PYTHONPATH"] = str(tmp_path)
    return SimpleNamespace(
        root=tmp_path,
        venv=venv,
        commands=commands,
        env=env,
        digest=hashlib.sha256(archive.read_bytes()).hexdigest(),
        binary=binary,
    )


def run_install(setup, digest=None):
    return subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; NONO_SHA256="$3"; install_nono "$2"',
            "test",
            str(INSTALLER),
            str(setup.venv),
            digest or setup.digest,
        ],
        env=setup.env,
        text=True,
        capture_output=True,
        timeout=15,
    )


def test_install_and_repeat_without_download(setup):
    result = run_install(setup)
    assert result.returncode == 0, result.stderr
    installed = setup.venv / "bin/nono"
    assert installed.read_bytes() == setup.binary
    assert os.access(installed, os.X_OK)
    assert "https://mirror.example/https://github.com/" in (setup.root / "curl.log").read_text()
    executable(setup.commands / "curl", "#!/bin/sh\nexit 99\n")
    assert run_install(setup).returncode == 0
    assert not list(setup.root.glob("ruabench-nono.*"))


def test_bad_checksum_preserves_existing_binary(setup):
    installed = setup.venv / "bin/nono"
    executable(installed, "#!/bin/sh\necho 'nono old'\n")
    previous = installed.read_bytes()
    result = run_install(setup, "0" * 64)
    assert result.returncode != 0
    assert "FAILED" in result.stdout
    assert installed.read_bytes() == previous
    assert not list(setup.root.glob("ruabench-nono.*"))


def test_failed_download_does_not_install(setup):
    executable(setup.commands / "curl", "#!/bin/sh\nexit 22\n")
    assert run_install(setup).returncode != 0
    assert not (setup.venv / "bin/nono").exists()
    assert not list(setup.root.glob("ruabench-nono.*"))


def test_missing_seccomp_fails_before_download(setup):
    (setup.root / "ctypes.py").write_text('def CDLL(name):\n    raise OSError("missing library")\n')
    setup.env["PYTHONPATH"] = str(setup.root)
    result = run_install(setup)
    assert result.returncode != 0
    assert "install libseccomp2" in result.stderr
    assert not (setup.root / "curl.log").exists()


def test_unsupported_platform_fails_before_download(setup):
    executable(setup.commands / "uname", "#!/bin/sh\necho Darwin\n")
    result = run_install(setup)
    assert result.returncode != 0
    assert "requires Linux x86_64" in result.stderr
    assert not (setup.root / "curl.log").exists()
