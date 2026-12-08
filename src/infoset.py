"""Information set of the linear model y = b1 + b2·x (article_2019, eqs. (4), (7), (12)).

The set is given by the linear inequalities A @ (b1, b2) <= c. Here b1 is the intercept and
b2 is the slope. Note: the article lists the vertices in the order (b2; b1), eq. (13).
"""
import numpy as np
from scipy.optimize import linprog


def constraints_point_x(x, ylo, yhi, slope_nonneg=True):
    """article_2019, eqs. (7) and (12): ylo_i <= b1 + b2·x_i <= yhi_i, plus b2 >= 0 (last row of eq. (12))."""
    rows, rhs = [], []
    for xi, lo, hi in zip(x, ylo, yhi):
        rows.append([1.0, xi]); rhs.append(hi)
        rows.append([-1.0, -xi]); rhs.append(-lo)
    if slope_nonneg:
        rows.append([0.0, -1.0]); rhs.append(0.0)
    return np.array(rows, float), np.array(rhs, float)


def constraints_interval_x(xlo, xhi, ylo, yhi, kind="weak"):
    """Information set for interval x and y, only for b2 >= 0.

    Own derivation (TASK.md §5, 3b). For b2 >= 0 the range of b1 + b2·X_i
    is [b1 + b2·xlo_i, b1 + b2·xhi_i]. Hence:
      kind="weak"   (∃ x ∈ X_i: b1 + b2·x ∈ Y_i): b1 + b2·xlo_i <= yhi_i and b1 + b2·xhi_i >= ylo_i;
      kind="strong" (∀ x ∈ X_i: b1 + b2·x ∈ Y_i): b1 + b2·xhi_i <= yhi_i and b1 + b2·xlo_i >= ylo_i.
    The constraint b2 >= 0 is taken from article_2019, eq. (12).
    """
    rows, rhs = [], []
    for a, b, lo, hi in zip(xlo, xhi, ylo, yhi):
        x_up, x_dn = (a, b) if kind == "weak" else (b, a)
        rows.append([1.0, x_up]); rhs.append(hi)
        rows.append([-1.0, -x_dn]); rhs.append(-lo)
    rows.append([0.0, -1.0]); rhs.append(0.0)
    return np.array(rows, float), np.array(rhs, float)


def max_violation(A, c, b):
    """Largest constraint violation at b = (b1, b2): max(A @ b - c). A value <= 0 means b is feasible."""
    return float(np.max(A @ np.asarray(b, float) - c))


def polygon_vertices(A, c, tol=1e-9):
    """Vertices of the convex polygon {b : A b <= c}, in traversal order.

    Intersects every pair of boundary lines and keeps only the feasible points.
    Returns an array of shape (0, 2) if the set is empty.
    """
    pts = []
    m = len(A)
    for i in range(m):
        for j in range(i + 1, m):
            M = A[[i, j]]
            if abs(np.linalg.det(M)) < 1e-14:
                continue
            p = np.linalg.solve(M, c[[i, j]])
            if np.all(A @ p <= c + tol * np.maximum(1.0, np.abs(c))):
                if not any(np.allclose(p, q, rtol=0, atol=1e-6) for q in pts):
                    pts.append(p)
    if not pts:
        return np.empty((0, 2))
    P = np.array(pts)
    ctr = P.mean(axis=0)
    order = np.argsort(np.arctan2(P[:, 1] - ctr[1], P[:, 0] - ctr[0]))
    return P[order]


def active_constraints(A, c, b, tol=1e-6):
    """Indices of the constraints that hold with equality at b."""
    r = A @ np.asarray(b, float) - c
    return [k for k in range(len(c)) if abs(r[k]) <= tol * max(1.0, abs(c[k]))]


def bounding_box(A, c):
    """article_2019, eq. (8): b_j_min = min_{b∈B} b_j, b_j_max = max_{b∈B} b_j. Four LPs (HiGHS).

    Returns (b1_lo, b1_hi, b2_lo, b2_hi), or None if the set is empty.
    Any other unsuccessful solver status raises an error.
    """
    out = []
    for obj in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        res = linprog(c=obj, A_ub=A, b_ub=c, bounds=[(None, None)] * 2, method="highs")
        if res.status == 2:
            return None
        if res.status != 0:
            raise RuntimeError(f"linprog: status={res.status}, {res.message}")
        out.append(res.fun if obj[0] + obj[1] > 0 else -res.fun)
    return tuple(out)


def area_centroid(V):
    """Centroid (center of mass) of the polygon by the area formula. Unlike eq. (16) of the article, which averages the vertices."""
    x, y = V[:, 0], V[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    return np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6 * area)


def tube(V, x0):
    """article_2019, eqs. (19)–(20): bounds [min, max] of b1 + b2·x0 over b ∈ B, computed from the vertices of B."""
    vals = V[:, 0] + V[:, 1] * np.asarray(x0, float)[..., None]
    return vals.min(axis=-1), vals.max(axis=-1)
