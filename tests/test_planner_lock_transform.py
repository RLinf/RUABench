"""The model that only recomputes finger transforms must stay cheap for every robot."""

import copy
import unittest

from ruabench.env.planner.curobo.model import lock_transform_model


def _model(urdf, spheres):
    return {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": urdf,
                "lock_joints": {"finger": 0.0},
                "collision_link_names": ["hand", "finger"],
                "collision_spheres": spheres,
                "extra_collision_spheres": {"attached_object": 100},
            }
        }
    }


class LockTransformModelTest(unittest.TestCase):
    def test_one_sphere_per_link_is_kept_for_any_robot(self):
        spheres = {
            link: [{"center": [0.0, 0.0, 0.01 * i], "radius": 0.01} for i in range(5)]
            for link in ("hand", "finger")
        }
        for urdf in ("/robots/arx5/robot.urdf", "/robots/arx5_sharpa_left_compact.urdf"):
            with self.subTest(urdf=urdf):
                model = _model(urdf, spheres)
                original = copy.deepcopy(model)
                kinematics = lock_transform_model(model, {"finger": 0.02})["robot_cfg"][
                    "kinematics"
                ]
                self.assertEqual(kinematics["lock_joints"], {"finger": 0.02})
                self.assertEqual(
                    kinematics["collision_spheres"],
                    {link: rows[:1] for link, rows in spheres.items()},
                )
                self.assertEqual(list(kinematics["collision_spheres"]), list(spheres))
                self.assertEqual(kinematics["extra_collision_spheres"]["attached_object"], 0)
                self.assertEqual(model, original)

    def test_a_path_to_a_sphere_file_is_left_alone(self):
        kinematics = lock_transform_model(
            _model("/robots/other.urdf", "spheres/other.yml"), {"finger": 0.02}
        )["robot_cfg"]["kinematics"]
        self.assertEqual(kinematics["collision_spheres"], "spheres/other.yml")


if __name__ == "__main__":
    unittest.main()
