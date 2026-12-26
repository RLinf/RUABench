"""Start inside the checkpoint SDK environment."""

import sys
from importlib import import_module

from policy.vla.base import serve_wave01

from . import SPEC


def cuda_package(checkpoint):
    joints = list(checkpoint.glob("*_cuda/joints.json"))
    if len(joints) != 1:
        raise ValueError(f"Expected exactly one *_cuda/joints.json under {checkpoint}")
    package = joints[0].parent
    if not package.name.isidentifier() or package.is_symlink() or joints[0].is_symlink():
        raise ValueError(f"Invalid Wave01 adapter directory: {package}")
    return package


def joints_path(checkpoint):
    return cuda_package(checkpoint) / "joints.json"


def load_model(checkpoint):
    package = cuda_package(checkpoint)
    sys.path[:0] = [str(checkpoint / "DexJoCo-X"), str(checkpoint)]
    policy = import_module(f"{package.name}.infer").JointPolicy
    return policy(checkpoint)


if __name__ == "__main__":
    serve_wave01(SPEC, joints_path, load_model)
