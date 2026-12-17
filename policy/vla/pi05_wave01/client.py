from policy.vla.base import make_wave01_policy

from . import SPEC


def build_policy(env_index):
    return make_wave01_policy(SPEC)
