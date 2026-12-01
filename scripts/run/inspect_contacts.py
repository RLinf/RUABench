"""Observe task-entity contact separation while the public runner executes.

Uses ordinary runner arguments. Task objects must enable collider_contacts.
This observer does not change physics, contacts, trajectories, or success rules.
Reported separations concern PhysX collider contacts, not visual mesh overlap.
"""

import atexit
import json
import sys
from pathlib import Path

from rbench.env.scene.scene_manager import ContactPairs
from rbench.runner import main as run_episode


def main():
    if "--help" in sys.argv[1:]:
        return run_episode()
    original = ContactPairs._receive
    pairs = {}

    def receive(self, headers, data):
        from pxr import PhysicsSchemaTools

        for h in headers:
            names = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1)]
            if not any(
                n == p or n.startswith(p + "/") for n in names for p in self.entity_paths.values()
            ):
                continue
            points = data[h.contact_data_offset : h.contact_data_offset + h.num_contact_data]
            if not len(points):
                continue
            sep = min(float(p.separation) for p in points)
            groups = tuple(
                sorted(
                    next(
                        (
                            entity
                            for entity, path in self.entity_paths.items()
                            if n == path or n.startswith(path + "/")
                        ),
                        n.split("/")[2],
                    )
                    for n in names
                )
            )
            key = "|".join(groups)
            rec = pairs.setdefault(
                key,
                {
                    "min_separation_m": 1,
                    "samples": 0,
                    "below_minus1mm_samples": 0,
                    "below_minus3mm_samples": 0,
                },
            )
            rec["samples"] += 1
            rec["below_minus1mm_samples"] += sep < -0.001
            rec["below_minus3mm_samples"] += sep < -0.003
            if sep < rec["min_separation_m"]:
                rec.update(min_separation_m=sep, sim_time_s=self.time_s, colliders=names)
        if int(self.time_s * 10) != getattr(self, "_audit_tick", -1):
            save()
            self._audit_tick = int(self.time_s * 10)
        return original(self, headers, data)

    ContactPairs._receive = receive
    out = Path(sys.argv[sys.argv.index("--output") + 1])

    def save():
        out.mkdir(exist_ok=True, parents=True)
        (out / "contact-penetration.json").write_text(json.dumps(pairs, indent=2) + "\n")

    atexit.register(save)
    return run_episode()


if __name__ == "__main__":
    raise SystemExit(main())
