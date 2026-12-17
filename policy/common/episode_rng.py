"""Keep one sampling sequence per worker on the serialized VLA server."""

from collections import OrderedDict
from contextlib import contextmanager

import numpy as np


def seed_torch(seed):
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EpisodeRNG:
    """Restore before prediction and commit only after a valid result.

    make_server holds the same inference lock for HTTP and WebSocket requests.
    That lock must cover the entire context while generators are shared.
    """

    def __init__(self):
        self._states = OrderedDict()

    def _previous(self, obs):
        episode = obs["episode_id"]
        if "stream" in obs or "first" in obs:
            stream, first = obs.get("stream"), obs.get("first")
            if not isinstance(stream, str) or not stream or not isinstance(first, (bool, np.bool_)):
                raise ValueError("expected a nonempty RNG stream and boolean first")
        else:
            # Older Panda/ARX5 clients send only the three request IDs. They
            # may start at a nonzero request, and have no explicit resume flag.
            stream = (obs["env_id"], episode)
            first = obs["request_id"] == 0 or stream not in self._states
        if first:
            return stream, None
        if stream not in self._states or self._states[stream][0] != episode:
            raise ValueError("unknown or expired episode RNG stream")
        return stream, self._states[stream][1]

    def _save(self, stream, episode, state):
        self._states[stream] = episode, state
        self._states.move_to_end(stream)
        if len(self._states) > 64:
            self._states.popitem(last=False)

    @contextmanager
    def openpi(self, obs, model):
        if not hasattr(model, "_rng"):
            yield
            return
        import jax

        stream, key = self._previous(obs)
        # OpenPI advances this immutable key itself in infer().
        model._rng = jax.random.key(0) if key is None else key
        yield
        self._save(stream, obs["episode_id"], model._rng)

    @contextmanager
    def pytorch(self, obs, seed, *, device="cuda", use_numpy=False):
        import torch

        stream, state = self._previous(obs)
        cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        if state is None:
            seed_torch(seed)
            if use_numpy:
                np.random.seed(seed)
        else:
            cpu_state, cuda_state, numpy_state = state
            torch.set_rng_state(cpu_state)
            if cuda:
                torch.cuda.set_rng_state(cuda_state, device)
            if use_numpy:
                np.random.set_state(numpy_state)
        yield
        state = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if cuda else None,
            np.random.get_state() if use_numpy else None,
        )
        self._save(stream, obs["episode_id"], state)
