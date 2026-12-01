"""Rigid inspection lids; editable contact geometry is shared with packing boxes."""

from functools import partial

from scripts.build_assets.author_packaging_assets import part
from scripts.build_assets.author_packaging_assets import write as write_asset

write = partial(write_asset, author_script="scripts/build_assets/author_inspection_assets.py")


def build():
    write(
        "rejection_pad",
        dict(
            half_size=[0.16, 0.09, 0.005],
            support_height_m=0.01,
            contact_target=True,
            parts=[part("pad", [0.16, 0.09, 0.005], [0, 0, 0.005], [0.8, 0.08, 0.06])],
        ),
        "static",
    )
    write(
        "inspection_lid",
        dict(
            half_size=[0.09, 0.105, 0.06],
            mass_kg=0.02,
            grasp_offset_m=0.077,
            grasp_local_offset_m=[0, 0, 0.077],
            parts=[
                part("plate", [0.09, 0.105, 0.004], [0, 0, 0.004], [0.45, 0.52, 0.6]),
                part("grip", [0.018, 0.018, 0.0275], [0, 0, 0.0325], [0.8, 0.82, 0.84]),
                *[
                    part(
                        f"skirt_x_{int(sign > 0)}",
                        [0.003, 0.105, 0.009],
                        [sign * 0.087, 0, -0.005],
                        [0.45, 0.52, 0.6],
                    )
                    for sign in (-1, 1)
                ],
                *[
                    part(
                        f"skirt_y_{int(sign > 0)}",
                        [0.084, 0.003, 0.009],
                        [0, sign * 0.102, -0.005],
                        [0.45, 0.52, 0.6],
                    )
                    for sign in (-1, 1)
                ],
            ],
        ),
        "movable",
    )


if __name__ == "__main__":
    build()
