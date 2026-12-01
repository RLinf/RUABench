"""Rigid gasket assembly proxies with separate collision geometry and grip tabs."""

from functools import partial

from scripts.build_assets.author_packaging_assets import part
from scripts.build_assets.author_packaging_assets import write as write_asset

write = partial(write_asset, author_script="scripts/build_assets/author_seal_assets.py")


def build():
    metal = [0.45, 0.5, 0.55]
    rubber = [0.1, 0.12, 0.13]
    ps = [part("floor", [0.06, 0.07, 0.006], [0, 0, 0.006], metal)]
    ps += [
        part("rail_x_" + str(k), [0.005, 0.07, 0.016], [sign * 0.055, 0, 0.028], metal)
        for k, sign in enumerate((-1, 1))
    ]
    ps += [
        part("rail_y_" + str(k), [0.05, 0.005, 0.016], [0, sign * 0.065, 0.028], metal)
        for k, sign in enumerate((-1, 1))
    ]
    write(
        "seal_housing",
        dict(half_size=[0.06, 0.07, 0.044], support_height_m=0.012, contact_target=True, parts=ps),
        "static",
    )
    ps = [
        part("edge_" + str(k), [0.004, 0.034, 0.006], [sign * 0.04, 0, 0.006], rubber)
        for k, sign in enumerate((-1, 1))
    ]
    ps += [
        part("end_" + str(k), [0.036, 0.004, 0.006], [0, sign * 0.03, 0.006], rubber)
        for k, sign in enumerate((-1, 1))
    ]
    # Raised central crossbar is a rigid handling insert, not a flexible seal simulation.
    ps += [
        part("handling_insert", [0.012, 0.012, 0.025], [0, 0, 0.025], [0.2, 0.35, 0.6]),
        part("bridge", [0.04, 0.006, 0.004], [0, 0, 0.008], rubber),
    ]
    write(
        "seal_gasket",
        dict(
            half_size=[0.044, 0.034, 0.05],
            mass_kg=0.05,
            grasp_offset_m=0.067,
            grasp_local_offset_m=[0, 0, 0.067],
            parts=ps,
        ),
        "movable",
    )
    # Pocket on underside clears the gasket's handling insert.
    ps = [
        part("top", [0.06, 0.07, 0.005], [0, 0, 0.025], metal),
        part("grip", [0.014, 0.018, 0.028], [0, 0, 0.058], metal),
    ]
    ps += [
        part("foot_" + str(k), [0.005, 0.07, 0.01], [sign * 0.055, 0, 0.01], metal)
        for k, sign in enumerate((-1, 1))
    ]
    write(
        "seal_lid",
        dict(
            half_size=[0.06, 0.07, 0.086],
            mass_kg=0.1,
            grasp_offset_m=0.103,
            grasp_local_offset_m=[0, 0, 0.103],
            place_offset_m=0.103,
            parts=ps,
        ),
        "movable",
    )
    write(
        "seal_parking",
        dict(
            half_size=[0.08, 0.07, 0.005],
            support_height_m=0.01,
            contact_target=True,
            parts=[part("pad", [0.08, 0.07, 0.005], [0, 0, 0.005], [0.15, 0.3, 0.55])],
        ),
        "static",
    )


if __name__ == "__main__":
    build()
