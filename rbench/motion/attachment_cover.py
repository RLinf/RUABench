"""Conservative sphere covers for convex hull/cell intersections.
Convex cell intersection vertices are enclosed, not sampled to choose sphere radii.
"""

import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull


def clipped_cover(v, s):
    v = np.asarray(v, dtype=float)
    s = np.asarray(s, dtype=float)
    h = ConvexHull(v)
    eq = np.unique(np.round(h.equations, 12), axis=0)
    n, b = eq[:, :3], eq[:, 3]
    counts = np.array([len(np.unique(s[:, i])) for i in range(3)])
    half = np.ptp(v, axis=0) / (2 * counts)
    out = []
    cert = []
    for idx, sp in enumerate(s):
        c = sp[:3]
        dist = n @ c + b
        span = np.abs(n) @ half
        if np.all(dist + span < -1e-10):
            out.append(sp.tolist())
            cert.append({"index": idx, "kind": "unchanged interior cell"})
            continue
        # Ignore planes containing the entire cell. All omitted planes still checked below.
        use = dist + span >= -1e-10
        nn = np.concatenate((n[use], np.eye(3), -np.eye(3)))
        bb = np.concatenate((b[use], -(c + half), c - half))
        pts = []
        for inds in itertools.combinations(range(len(nn)), 3):
            mat = nn[list(inds)]
            if abs(np.linalg.det(mat)) < 1e-10:
                continue
            pt = np.linalg.solve(mat, -bb[list(inds)])
            if np.max(nn @ pt + bb) <= 1e-9:
                pts.append(pt)
        if not pts:
            # Conservative fallback: never discard a cell due to numerical uncertainty.
            out.append(sp.tolist())
            cert.append({"index": idx, "kind": "fallback"})
            continue
        pts = np.unique(np.round(pts, 12), axis=0)
        # Scale to millimetres for a well-conditioned convex smallest-enclosing-ball solve.
        u = (pts - c) * 1000

        def obj(x):
            return x[3]

        def cons(x):
            return x[3] ** 2 - np.sum((u - x[:3]) ** 2, axis=1)

        x0 = np.r_[
            np.mean(u, axis=0), np.max(np.linalg.norm(u - np.mean(u, axis=0), axis=1)) + 1e-5
        ]
        sol = minimize(
            obj,
            x0,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": cons}],
            bounds=[(None, None)] * 3 + [(0, None)],
            options={"ftol": 1e-11, "maxiter": 150},
        )
        if np.shape(sol.x) != (4,) or not np.isfinite(sol.x).all():
            out.append(sp.tolist())
            cert.append({"index": idx, "kind": "fallback nonfinite optimizer result"})
            continue
        cc = c + sol.x[:3] / 1000
        # Recompute exact enclosing radius; solver success alone is not a certificate.
        radius = float(np.max(np.linalg.norm(pts - cc, axis=1)) + 2e-8)
        if radius > sp[3]:
            cc = c
            radius = sp[3]
        out.append([*cc, radius])
        cert.append(
            {
                "index": idx,
                "kind": "clipped",
                "vertices": len(pts),
                "radius_m": radius,
                "solver_success": bool(sol.success),
                "max_hull_violation_m": float(np.max(pts @ n.T + b)),
            }
        )
    return np.asarray(out), cert
