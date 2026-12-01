"""Compute cover collisions in an isolated process, without importing USD libraries."""

import argparse
import hashlib
from pathlib import Path

import coacd
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--threshold", type=float, required=True)
    args = ap.parse_args()
    source = np.load(args.mesh)
    vertices, faces = source["vertices"], source["faces"]
    digest = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
    if args.output.exists():
        cached = np.load(args.output)
        if str(cached["mesh_sha256"]) == digest and float(cached["threshold"]) == args.threshold:
            print("Reusing matching collision cache", flush=True)
            return
        raise FileExistsError("Collision cache belongs to different geometry or settings")
    coacd.set_log_level("warn")
    hulls = coacd.run_coacd(
        coacd.Mesh(vertices, faces),
        threshold=args.threshold,
        max_convex_hull=128,
        preprocess_mode="off",
        resolution=2000,
        mcts_nodes=20,
        mcts_iterations=80,
        mcts_max_depth=3,
        merge=True,
        decimate=True,
        max_ch_vertex=64,
        seed=17,
    )
    data = {"count": len(hulls), "threshold": args.threshold, "mesh_sha256": digest}
    for i, (v, f) in enumerate(hulls):
        data[f"vertices_{i}"], data[f"faces_{i}"] = v, f
    np.savez_compressed(args.output, **data)
    print(f"Computed {len(hulls)} collision hulls", flush=True)


if __name__ == "__main__":
    main()
