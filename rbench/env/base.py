from abc import ABC, abstractmethod


class BaseWorld(ABC):
    @abstractmethod
    def build(self, scene_spec):
        pass

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def reset_context(self):
        pass

    @abstractmethod
    def apply_devices(self, commands):
        pass

    @abstractmethod
    def step_physics(self, dt):
        pass

    @abstractmethod
    def get_state(self):
        pass

    @abstractmethod
    def public_observation(self, state):
        pass

    @abstractmethod
    def capture(self):
        pass

    @abstractmethod
    def close(self):
        pass
