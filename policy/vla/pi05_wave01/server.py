"""Start inside the checkpoint SDK environment."""

import sys

from policy.vla.base import serve_wave01

from . import SPEC


def load_model(checkpoint):
    sys.path[:0] = [str(checkpoint / "DexJoCo-X"), str(checkpoint)]
    from ruabench_cuda.infer import JointPolicy

    return JointPolicy(checkpoint)


if __name__ == "__main__":
    serve_wave01(SPEC, "ruabench_cuda/joints.json", load_model)
