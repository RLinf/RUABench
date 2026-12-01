"""Install the tracked robot adapter into an unmodified, pinned official RPent checkout."""

import argparse
import subprocess
from pathlib import Path

RPENT_COMMIT = "f2e6b1dc5ee61e16bfaef7789eeb40bb31673ac3"


def install(checkout):
    checkout = checkout.resolve()
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != RPENT_COMMIT:
        raise ValueError(f"expected RPent {RPENT_COMMIT}, got {actual}")
    source = Path(__file__).resolve().parent / "robots" / "rbench"
    target = checkout / "robots" / "rbench"
    if target.is_symlink() and target.resolve() == source:
        return target
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"will not overwrite {target}")
    target.symlink_to(source, target_is_directory=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    print(install(parser.parse_args().checkout))
