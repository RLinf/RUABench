"""Fetch genuine Isaac Sim FR3 and pinned Wave01 assets with checksum verification.

Only the robot USD dependency bundle and its source notices are downloaded.  The
task objects, environments, and unrelated robots in the upstream repo are not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REPOSITORY = "Winniechen2002/Embodied-Playground"
REVISION = "45993d432ae58a9f3dd05dc2ff3c6e16eb39198f"
PREFIX = "source/agentbench/agentbench/robot_usds/Sharpa_hand/FR3_Sharpa_right/"
ISAAC_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/5.1/Isaac/Robots/FrankaRobotics/FrankaFR3/"
)
FR3_FILES = {
    "fr3.usd": "edd3be9975fa94a9add48a691d7daccb3725c8546d85272d528e36c16a2d2945",
    "configuration/fr3_robot_schema.usd": "605dcf77d193bde0d19bb6cc5c7f355a3245cef1368a885a8002f12cf346111f",
}


def read_url(url):
    with urlopen(url, timeout=120) as response:
        return response.read()


def fetch_blob(entry, destination):
    path = entry["path"]
    local = destination / (
        path[len(PREFIX) :] if path.startswith(PREFIX) else "licenses" / Path(path)
    )
    raw = read_url(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{path}")
    git_hash = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if git_hash != entry["sha"]:
        raise ValueError(f"Git checksum mismatch: {path}")
    metadata = {"upstream_path": path, "git_blob_sha1": git_hash}
    if raw.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        fields = dict(line.split(" ", 1) for line in raw.decode().splitlines()[1:])
        expected = fields["oid"].removeprefix("sha256:")
        data = read_url(f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/{path}")
        if len(data) != int(fields["size"]) or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"LFS checksum mismatch: {path}")
        metadata["lfs_sha256"] = expected
    else:
        data = raw
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(local.name + ".partial")
    temporary.write_bytes(data)
    temporary.replace(local)
    metadata.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    print(f"verified {local.relative_to(destination)} ({len(data)} bytes)", flush=True)
    return str(local.relative_to(destination)), metadata


def fetch_fr3(destination):
    files = {}
    for name, expected in FR3_FILES.items():
        local = destination / "official_fr3" / name
        data = local.read_bytes() if local.exists() else read_url(ISAAC_ROOT + name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Isaac FR3 checksum mismatch: {name}")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        files[str(local.relative_to(destination))] = {
            "url": ISAAC_ROOT + name,
            "sha256": expected,
            "bytes": len(data),
        }
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=Path("assets/models/robots/fr3_sharpa/v2")
    )
    args = parser.parse_args()
    tree = json.loads(
        subprocess.check_output(
            [
                "gh",
                "api",
                f"repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1",
            ],
            text=True,
        )
    )
    if tree.get("truncated"):
        raise ValueError("upstream Git tree is truncated")
    entries = [
        entry
        for entry in tree["tree"]
        if entry["type"] == "blob"
        and (
            entry["path"]
            in {
                "LICENSE",
                "NOTICE",
                "LICENSING.md",
                "THIRD_PARTY_NOTICES.md",
                "LICENSES/IsaacLab-BSD-3-Clause.txt",
            }
            or (
                entry["path"].startswith(PREFIX)
                and entry["path"].startswith(PREFIX + "official_wave_01/")
            )
        )
    ]
    args.destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(lambda entry: fetch_blob(entry, args.destination), entries))
    files.update(fetch_fr3(args.destination))
    manifest = {
        "repository": f"https://github.com/{REPOSITORY}",
        "revision": REVISION,
        "entrypoint": "FR3_Sharpa_right.usd",
        "files": files,
        "arm_source": ISAAC_ROOT + "fr3.usd",
        "note": (
            "Source layers are unmodified. NVIDIA Isaac Sim asset terms apply to the arm; "
            "the upstream hand notices apply only to their identified files. "
            "Run scripts.build_assets.compose_fr3_sharpa to create the local composition."
        ),
    }
    (args.destination / "UPSTREAM.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
