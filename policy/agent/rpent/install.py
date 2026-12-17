"""Install the tracked robot adapter into an unmodified, pinned official RPent checkout."""

import argparse
import subprocess
from pathlib import Path

RPENT_COMMIT = "6afb524e9273b8f34eefdbb8c031b3160ef82e6c"


BIMANUAL_RPENT_COMMIT = "a0ce9cba25c2a09ab4f81b9285fe75f8c813f4a7"


def install(checkout):
    checkout = checkout.resolve()
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual not in (RPENT_COMMIT, BIMANUAL_RPENT_COMMIT):
        raise ValueError(f"expected RPent {RPENT_COMMIT} or {BIMANUAL_RPENT_COMMIT}, got {actual}")
    plugins = Path(__file__).resolve().parent / "robots"
    legacy = checkout / "robots" / "rbench"
    if legacy.is_symlink() and legacy.resolve() == (plugins / "rbench").resolve():
        legacy.unlink()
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
    parser.add_argument("checkout", type=Path)
    print(install(parser.parse_args().checkout))
