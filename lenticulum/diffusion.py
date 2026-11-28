"""Python wrappers for the relation learners of Lenticulum.jl's ``VariationalDiffusion``.

A relation is the zero set of a learned residual, a query chooses a polarity (which
coordinates are inputs, which are outputs), and inference is root finding on the
residual with the inputs clamped. Everything here mirrors the Julia API of
``VariationalDiffusion``; the difference is that vectors are numpy arrays and both
sides convert automatically.
"""

from dataclasses import dataclass, field

import numpy as np

from ._julia import julia

__all__ = [
    "ImplicitSolution",
    "VPSDE",
    "GaussianMixtureEps",
    "NoisePredictor",
    "FieldNodes",
    "ImplicitDiffusion",
    "circle_model",
]


def _vec(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))


def _from_jl(x):
    return np.asarray(x, dtype=np.float64)


def _ps_to_dict(ps):
    M = julia()
    out = {}
    for k, v in M._LenticulumPy.fields(ps).items():
        try:
            out[k] = _from_jl(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def _linsolve(M, name):
    if name == "dense":
        return M.DenseSolve()
    if name == "krylov":
        return M.KrylovSolve()
    raise ValueError(f"linsolve must be 'dense' or 'krylov', got {name!r}")


@dataclass
class ImplicitSolution:
    """The answer of one query: a root of the residual field.

    Attributes
    ----------
    z : the answer, as a numpy vector (clamped coordinates keep their input values).
    residual : the free-coordinate residual norm at ``z``.
    iters : solver iterations used.
    converged : the residual is small; the root is on the (smoothed) relation.
    stable : the root is a local minimum of the field, not a saddle or maximum.
    """

    z: np.ndarray
    residual: float
    iters: int
    converged: bool
    stable: bool
    _jl: object = field(default=None, repr=False, compare=False)

    @classmethod
    def _from_jl(cls, sol):
        return cls(
            z=_from_jl(sol.z),
            residual=float(sol.residual),
            iters=int(sol.iters),
            converged=bool(sol.converged),
            stable=bool(sol.stable),
            _jl=sol,
        )


class VPSDE:
    """The VP-SDE noise schedule (Song et al. 2021): ``p(x_t|x_0) = N(alpha_t x_0, sigma_t^2 I)``."""

    def __init__(self):
        M = julia()
        self.jl = M.VPSDE()


class GaussianMixtureEps:
    """A closed-form noise predictor: a Gaussian mixture with ``points`` as means.

    Parameters
    ----------
    schedule : a `VPSDE`.
    points : (J, d) array, one row per mixture component.
    s : the common standard deviation of the components.
    weights : optional per-component weights.
    """

    def __init__(self, schedule, points, s=0.05, weights=None):
        M = julia()
        mu0 = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        if mu0.ndim != 2:
            raise ValueError(f"points must be a (J, d) array, got shape {np.asarray(points).shape}")
        kwargs = {"s": float(s)}
        if weights is not None:
            kwargs["weights"] = _vec(weights)
        self.jl = M.GaussianMixtureEps(schedule.jl, mu0.T, **kwargs)


class NoisePredictor:
    """Wrap a noise predictor as ``eps(x, t)`` and derive score and denoiser from it."""

    def __init__(self, eps_predictor, schedule):
        M = julia()
        self.jl = M.NoisePredictor(eps_predictor.jl, schedule.jl)


class FieldNodes:
    """The fixed ``(t, k, w)`` nodes that make the diffusion field deterministic.

    Use ``FieldNodes.random`` (the antithetic node set of the minimal example) or
    ``FieldNodes.noisefree`` (no noise, one node per level; the recommended choice
    for root queries).
    """

    def __init__(self, jl_nodes):
        self.jl = jl_nodes

    @classmethod
    def random(cls, seed, dim, levels=None, samples=4, antithetic=True, orthogonal=False):
        """``field_nodes``: ``samples`` antithetic noise pairs per level."""
        M = julia()
        kwargs = {"samples": int(samples), "antithetic": bool(antithetic), "orthogonal": bool(orthogonal)}
        if levels is not None:
            kwargs["levels"] = _vec(levels)
        return cls(M.field_nodes(M.Xoshiro(int(seed)), int(dim), **kwargs))

    @classmethod
    def noisefree(cls, dim, levels=None):
        """``noisefree_nodes``: one noise-free node per level."""
        M = julia()
        if levels is not None:
            return cls(M.noisefree_nodes(int(dim), levels=_vec(levels)))
        return cls(M.noisefree_nodes(int(dim)))


class ImplicitDiffusion:
    """A diffusion model as a relation: query it in any direction by root finding.

    Parameters
    ----------
    predictor : a `NoisePredictor`.
    nodes : a `FieldNodes`.
    lam : the residual weight lambda.
    batched : evaluate one noise level per network call.
    seed : seed for the model state (the closed-form oracles ignore it).
    """

    def __init__(self, predictor, nodes, lam=1.0, batched=False, seed=0):
        M = julia()
        self.jl = M.ImplicitDiffusion(
            predictor.jl,
            nodes.jl,
            **{"λ": float(lam), "batched": bool(batched)},
        )
        self._ps, self._st = M.LuxCore.setup(M.Xoshiro(int(seed)), predictor.jl)

    def infer(self, z0, precisions, z_init=None, tol=None, maxiters=200, step=0.05, linsolve="dense"):
        """Answer the query ``(z0, precisions)`` by root finding.

        Parameters
        ----------
        z0 : the query point; coordinate ``i`` is clamped to ``z0[i]``.
        precisions : per-coordinate precision: ``inf`` = hard input, ``0`` = free
            output, in between = soft evidence.
        z_init : the starting guess (default ``z0``); the starting guess picks the
            branch on a multi-valued relation.
        tol : relative residual tolerance (default: the model's own floor).
        maxiters, step : solver budget and non-convex descent step.
        linsolve : ``'dense'`` or ``'krylov'`` linear solve for the Newton step.
        """
        M = julia()
        z0v, rhov = _vec(z0), _vec(precisions)
        kwargs = {
            "maxiters": int(maxiters),
            "step": float(step),
            "linsolve": _linsolve(M, linsolve),
        }
        if z_init is not None:
            kwargs["z_init"] = _vec(z_init)
        if tol is not None:
            kwargs["tol"] = float(tol)
        sol, _ = M.implicit_infer(self.jl, z0v, rhov, self._ps, self._st, **kwargs)
        return ImplicitSolution._from_jl(sol)

    def roots(self, z0, precisions, nstarts=16, spread=1.0, starts=None, seed=0,
              unique_tol=1e-3, **kwargs):
        """All stable answers of a query: ``implicit_roots``.

        Solves from ``z0`` and from ``nstarts`` perturbed starts, keeps the stable
        roots it trusts, and returns them sorted by query energy. ``kwargs`` are
        passed on to `infer`.
        """
        M = julia()
        z0v, rhov = _vec(z0), _vec(precisions)
        kwargs = dict(kwargs)
        kwargs.update({"nstarts": int(nstarts), "spread": float(spread), "unique_tol": float(unique_tol)})
        if starts is not None:
            kwargs["starts"] = [_vec(s) for s in starts]
        if "rng" not in kwargs:
            kwargs["rng"] = M.Xoshiro(int(seed))
        roots, _ = M.implicit_roots(self.jl, z0v, rhov, self._ps, self._st, **kwargs)
        return [ImplicitSolution._from_jl(r) for r in roots]

    def laplace(self, solution, precisions):
        """The Laplace answer at a stable solution: ``(mean, cov, free)``.

        ``cov`` is a full covariance matrix with zeros in the clamped coordinates.
        """
        M = julia()
        rhov = _vec(precisions)
        nt = M.implicit_laplace(self.jl, solution._jl, rhov, self._ps, self._st)
        mean = _from_jl(nt.mean)
        cov = np.asarray(nt.cov, dtype=np.float64)
        free = np.asarray(nt.free, dtype=bool)
        return mean, cov, free

    def pullback(self, solution, z0, precisions, zbar, linsolve="dense"):
        """The adjoint of `infer` (the implicit function theorem): gradients for the
        query point, the precisions and the parameters, from one linear solve.

        ``zbar`` is the cotangent of the answer. Returns a dict with keys
        ``'z0'``, ``'rho'`` and ``'ps'``.
        """
        M = julia()
        z0v, rhov, zbarv = _vec(z0), _vec(precisions), _vec(zbar)
        nt = M.implicit_pullback(
            self.jl,
            solution._jl,
            z0v,
            rhov,
            zbarv,
            self._ps,
            self._st,
            linsolve=_linsolve(M, linsolve),
        )
        return {
            "z0": _from_jl(getattr(nt, "z₀")),
            "rho": _from_jl(getattr(nt, "ρ")),
            "ps": _ps_to_dict(nt.ps),
        }

    def field(self, z):
        """The residual field ``g(z)`` of the model, as a numpy vector."""
        M = julia()
        g, _ = M.prior_field(self.jl, _vec(z), self._ps, self._st)
        return _from_jl(g)

    def residual(self, z, z0, precisions):
        """The implicit residual ``g(z) + rho^2 * (z - z0)`` (zero on clamped coordinates)."""
        M = julia()
        r, _ = M.implicit_residual(self.jl, _vec(z), _vec(z0), _vec(precisions), self._ps, self._st)
        return _from_jl(r)


def circle_model(n=48, s=0.05, nodes_seed=1, samples=8, lam=1.0, seed=0):
    """The closed-form circle model of the Julia README: no training needed.

    ``n`` points on the unit circle as mixture means, common standard deviation
    ``s``, antithetic field nodes. One model answers ``x -> y``, ``y -> x`` and
    missing-coordinate queries alike.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n + 1)[:-1]
    points = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    schedule = VPSDE()
    eps = GaussianMixtureEps(schedule, points, s=s)
    predictor = NoisePredictor(eps, schedule)
    nodes = FieldNodes.random(nodes_seed, points.shape[1], samples=samples)
    return ImplicitDiffusion(predictor, nodes, lam=lam, seed=seed)
