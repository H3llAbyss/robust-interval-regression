import numpy as np

from src.data import load_original
from src.infoset import (bounding_box, constraints_interval_x, constraints_point_x, max_violation,
                         polygon_vertices, tube)

# article_2019, eq. (13): vertices in the article's order (b2; b1).
PUBLISHED = {1: (2538, 1137), 2: (3300, 1068), 3: (4750, 836), 4: (4433, 861), 5: (2867, 1081)}


def test_unit_square():
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
    c = np.array([1, 0, 1, 0], float)
    V = polygon_vertices(A, c)
    assert len(V) == 4
    assert {tuple(np.round(v, 9)) for v in V} == {(0, 0), (1, 0), (0, 1), (1, 1)}


def test_box_equals_vertex_extremes():
    df = load_original()
    A, c = constraints_point_x(df.x, df.y_lower, df.y_upper)
    V = polygon_vertices(A, c)
    box = bounding_box(A, c)
    assert np.allclose(box, (V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()))


def test_empty_set_detected():
    A, c = constraints_point_x([0.0, 1.0], [10, 0], [11, 1])  # y must decrease, but b2 >= 0
    assert bounding_box(A, c) is None
    assert len(polygon_vertices(A, c)) == 0


def test_zero_width_x_equals_point_model():
    df = load_original()
    A1, c1 = constraints_point_x(df.x, df.y_lower, df.y_upper)
    for kind in ("weak", "strong"):
        A2, c2 = constraints_interval_x(df.x, df.x, df.y_lower, df.y_upper, kind)
        assert np.allclose(polygon_vertices(A1, c1), polygon_vertices(A2, c2))


def test_published_vertices_against_full_system():
    """Stage 1 finding: b¹, b³, b⁴, b⁵ are feasible up to rounding, but b² violates H₅ (1497 > 1491)."""
    df = load_original()
    A, c = constraints_point_x(df.x, df.y_lower, df.y_upper)
    for j, (b2, b1) in PUBLISHED.items():
        v = max_violation(A, c, (b1, b2))
        if j == 2:
            assert v > 5
        else:
            assert v < 1


def test_article_2019_model_reproduced():
    """Required test (CLAUDE.md, sec. 4): reproduces the article_2019 model.

    The published set was built without point 5 (stage 3, notes/stage3_baseline.md, TASK.md §8).
    The article rounds the vertices (eq. (13)) and the box (eq. (14)) to integers, so the tolerance is 0.5.
    The authors computed the tube (eq. (21)) from the already rounded vertices, so the vertex rounding error
    (≤ 0.5 + 0.5·x) adds to the rounding of the tube values themselves (0.5): atol = 1.1 for x ≤ 0.17.
    """
    df = load_original()
    d = df[df.i != 5]
    A, c = constraints_point_x(d.x, d.y_lower, d.y_upper)
    V = polygon_vertices(A, c)  # rows are (b1, b2)
    assert len(V) == len(PUBLISHED)
    for b2, b1 in PUBLISHED.values():
        assert (np.isclose(V[:, 0], b1, atol=0.5) & np.isclose(V[:, 1], b2, atol=0.5)).any()
    assert np.allclose(bounding_box(A, c), (836, 1137, 2538, 4750), atol=0.5)  # eq. (14)
    x_pub = np.array([0.08, 0.09, 0.11, 0.12, 0.14, 0.15, 0.16, 0.17])  # eq. (21); the article omits the point x = 0.13
    lo_pub = np.array([1216, 1260, 1349, 1393, 1482, 1511, 1540, 1568])
    hi_pub = np.array([1340, 1365, 1431, 1464, 1530, 1563, 1596, 1643])
    lo, hi = tube(V, x_pub)
    assert np.allclose(lo, lo_pub, atol=1.1) and np.allclose(hi, hi_pub, atol=1.1)


def test_tube_monotone_in_width():
    df = load_original()
    A, c = constraints_point_x(df.x, df.y_lower, df.y_upper)
    lo, hi = tube(polygon_vertices(A, c), df.x.to_numpy())
    assert (hi >= lo).all()
    assert (lo >= df.y_lower - 1e-9).all() and (hi <= df.y_upper + 1e-9).all()
