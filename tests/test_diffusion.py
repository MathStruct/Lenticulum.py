import numpy as np
import pytest

import lenticulum as lent

INF = np.inf


def test_circle_both_branches(circle):
    up = circle.infer([0.6, 0.5], [INF, 0.0])
    dn = circle.infer([0.6, -0.5], [INF, 0.0])

    assert up.converged and up.stable
    assert dn.converged and dn.stable
    assert up.z[0] == 0.6 and dn.z[0] == 0.6
    assert up.z[1] == pytest.approx(0.78, abs=0.01)
    assert dn.z[1] == pytest.approx(-0.78, abs=0.01)


def test_reversed_query(circle):
    rev = circle.infer([0.5, 0.6], [0.0, INF])

    assert rev.converged and rev.stable
    assert rev.z[1] == 0.6
    assert rev.z[0] == pytest.approx(0.78, abs=0.01)


def test_off_the_relation_still_answers(circle):
    sol = circle.infer([1.05, 0.5], [INF, 0.0])

    assert sol.converged and sol.stable
    assert sol.z[0] == 1.05
    assert abs(sol.z[1]) < 0.2


def test_roots_finds_both_branches(circle):
    roots = circle.roots([0.6, 0.0], [INF, 0.0])

    assert len(roots) == 2
    ys = sorted(r.z[1] for r in roots)
    assert ys[0] == pytest.approx(-0.78, abs=0.01)
    assert ys[1] == pytest.approx(0.78, abs=0.01)
    assert all(r.converged and r.stable for r in roots)


def test_laplace_covariance(circle):
    sol = circle.infer([0.6, 0.5], [INF, 0.0])
    mean, cov, free = circle.laplace(sol, [INF, 0.0])

    assert not free[0] and free[1]
    np.testing.assert_allclose(mean, sol.z)
    assert cov[0, 0] == 0.0 and cov[0, 1] == 0.0 and cov[1, 0] == 0.0
    assert cov[1, 1] > 0.0
    assert cov.shape == (2, 2)
    np.testing.assert_allclose(cov, cov.T)


def test_field_and_residual(circle):
    sol = circle.infer([0.6, 0.5], [INF, 0.0])
    r = circle.residual(sol.z, [0.6, 0.5], [INF, 0.0])

    assert r[0] == 0.0
    assert abs(r[1]) < 1e-6
    g = circle.field(sol.z)
    assert g.shape == (2,)


def test_pullback_matches_finite_differences(circle):
    z0 = np.array([0.6, 0.5])
    prec = np.array([INF, 0.0])
    zbar = np.array([0.0, 1.0])

    sol = circle.infer(z0, prec)
    grad = circle.pullback(sol, z0, prec, zbar)

    assert grad["z0"].shape == (2,)
    assert grad["rho"].shape == (2,)
    assert "μ" in grad["ps"]

    eps = 1e-5
    zp = circle.infer(z0 + eps * np.array([1.0, 0.0]), prec).z
    zm = circle.infer(z0 - eps * np.array([1.0, 0.0]), prec).z
    fd = (zp - zm) / (2 * eps) @ zbar

    assert grad["z0"][0] == pytest.approx(fd, abs=1e-4)


def test_noisefree_nodes():
    theta = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
    points = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    schedule = lent.VPSDE()
    eps = lent.GaussianMixtureEps(schedule, points, s=0.05)
    predictor = lent.NoisePredictor(eps, schedule)
    nodes = lent.FieldNodes.noisefree(2)
    model = lent.ImplicitDiffusion(predictor, nodes)

    sol = model.infer([0.6, 0.5], [INF, 0.0])
    assert sol.converged and sol.stable
    assert sol.z[0] == 0.6
    assert abs(sol.z[1]) == pytest.approx(0.78, abs=0.05)


def test_invalid_linsolve(circle):
    with pytest.raises(ValueError, match="linsolve"):
        circle.infer([0.6, 0.5], [INF, 0.0], linsolve="bad")


def test_julia_fallback(circle):
    from lenticulum import julia as jl

    assert str(jl().VERSION).startswith("1.")
    assert jl().isa(circle.jl, jl().VariationalDiffusion.AbstractImplicitRelation)
