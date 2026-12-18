"""Verify the agent snapshot and link the five RUABench robot adapters."""

import argparse
import hashlib
import subprocess
from pathlib import Path

SOURCE_SHA256 = "f237f01e5827408580829faeb82570c627ed2d3aa7e72acffcf36c4c5a783d74"
PANDA_SHA256 = "7d7f287b570919770035e6e13a7d2db8310c83e106eeb4eabe2f0844e39324c6"


def install(checkout):
    checkout = checkout.resolve()
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=checkout)
    if hashlib.sha256(tree).hexdigest() not in (SOURCE_SHA256, PANDA_SHA256):
        raise ValueError("Unexpected agent source. Use bash scripts/install.sh agent.")
    if subprocess.call(["git", "diff", "--quiet", "HEAD", "--"], cwd=checkout):
        raise ValueError("The agent checkout contains modified tracked files.")
    plugins = Path(__file__).resolve().parent / "robots"
    links = [
        (checkout / "robots" / name, plugins / name)
        for name in (
            "_ruabench_common",
            "ruabench_panda_gripper",
            "ruabench_dual_arx5_gripper",
            "ruabench_fr3_sharpa",
            "ruabench_dual_arx5_sharpa",
        )
    ]
    for target, source in links:
        if target.is_symlink() and target.resolve() == source:
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"will not overwrite {target}")
    for target, source in links:
        if not target.is_symlink():
            target.symlink_to(source, target_is_directory=True)
    return checkout / "robots" / "_ruabench_common"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--fingerprint", action="store_true", help="Print the default source digest")
    target.add_argument("checkout", type=Path, nargs="?")
    args = parser.parse_args()
    print(SOURCE_SHA256 if args.fingerprint else install(args.checkout))
