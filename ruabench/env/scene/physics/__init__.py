"""Scene contact reading, contact chains, and ray footprints."""

from importlib import import_module

from ruabench.env.scene.physics.contact_chains import below as below
from ruabench.env.scene.physics.contact_chains import robot_contact_chains as robot_contact_chains
from ruabench.env.scene.physics.contacts import ContactPairs as ContactPairs
from ruabench.env.scene.physics.contacts import is_contact_grasped as is_contact_grasped
from ruabench.env.scene.physics.ray_footprint import witness_origins as witness_origins

__all__ = [
    "ContactPairs",
    "below",
    "is_contact_grasped",
    "robot_contact_chains",
    "witness_origins",
]


def __getattr__(name):
    if name == "contact_reader":
        if "_contact_reader" in globals():
            return globals()["_contact_reader"]
        return import_module("ruabench_native._contact_reader")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
