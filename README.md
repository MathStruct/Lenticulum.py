# Lenticulum.py

A Python wrapper around [Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl).

**Learn relations, not functions.** A neural network learns $f_\theta : X \to Y$ and
can only be run one way. Lenticulum learns a *relation* $R_\theta$ on a joint space
$Z$ and decides at query time which coordinates are inputs and which are outputs.
The same trained model answers "given $x$, what is $y$?", "given $y$, what is
$x$?", and "fill in whatever is missing".

Lenticulum.py embeds a Julia runtime in Python
([juliacall](https://github.com/JuliaPy/PythonCall.jl) +
[juliapkg](https://github.com/JuliaPy/JuliaPkg.py)), so no separate Julia
installation is needed: Julia and the Lenticulum packages are downloaded
automatically on first use, pinned to a commit of the Julia repository.

## Status

This release wraps path **B** of Lenticulum.jl, the relation learners of
`VariationalDiffusion`: a diffusion model queried in any direction by root
finding, with an adjoint backward pass. Paths A (Gaussian factor graphs) and
C (structure and regimes) are not wrapped yet.

Like the Julia library, Lenticulum is a research prototype; the Python layer is a
thin one. If a function is missing here you can always fall through to the full
Julia API through `lenticulum.julia()`.

## Documentation

[MkDocs](https://www.mkdocs.org) with the
[Material](https://squidfunk.github.io/mkdocs-material/) theme, under `docs/`:
`mkdocs serve` after `pip install -e .[docs]`, built with `--strict` in CI and
published to GitHub Pages on every push to `main`.

## Installation

```sh
pip install lenticulum
```

Python ≥ 3.10. On the first import, `juliapkg` downloads a standalone Julia
(Licensed under the Julia license) and clones the pinned
[Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl) packages; this takes
a few minutes once. Subsequent imports load the cached environment.

With [uv](https://docs.astral.sh/uv/): `uv add lenticulum`, or `uv sync && uv run
pytest` in a checkout (the repository ships a committed `uv.lock`). With
[pixi](https://pixi.sh): `pixi run test` or `pixi run docs-serve` — the
`[tool.pixi]` section of `pyproject.toml` manages the whole environment, Python
included.

To develop against a local checkout of Lenticulum.jl, point `LENTICULUM_JL_PATH`
at its root:

```sh
LENTICULUM_JL_PATH=/path/to/Lenticulum.jl python -c "import lenticulum"
```

## A minimal example

The closed-form circle model of the Julia README, no training needed: `n` points
on the unit circle as a Gaussian mixture. One model, queried in any direction.

```python
import numpy as np
import lenticulum as lent

inf = np.inf
m = lent.circle_model()                                  # a diffusion model of the unit circle

up = m.infer([0.6,  0.5], [inf, 0.0])                   # x clamped (inf), y free (0)
dn = m.infer([0.6, -0.5], [inf, 0.0])                   # same query, other start
print(up.z, dn.z)                                        # ≈ (0.77, -0.78): two branches

rev = m.infer([0.5, 0.6], [0.0, inf])                   # y clamped, x free: the other direction
```

A **query** is a pair `(z0, precisions)`: coordinate `i` is clamped to `z0[i]`
with precision `precisions[i]` — `inf` is a hard input, `0` a free output,
anything in between soft evidence. **Inference** is root finding on the residual
field with the inputs clamped; the starting guess picks the branch on a
multi-valued relation.

## The API

| Python | Julia (`VariationalDiffusion`) | |
|---|---|---|
| `lent.VPSDE()` | `VPSDE()` | the noise schedule |
| `lent.GaussianMixtureEps(sched, points; s)` | `GaussianMixtureEps(sched, μ₀; s)` | a closed-form oracle: `points` is `(J, d)`, one row per component |
| `lent.NoisePredictor(eps, sched)` | `NoisePredictor(...)` | wraps a predictor as ε(x, t) |
| `lent.FieldNodes.random(seed, d; ...)` | `field_nodes(rng, n; ...)` | antithetic nodes for the field |
| `lent.FieldNodes.noisefree(d; ...)` | `noisefree_nodes(n; ...)` | noise-free nodes (recommended for roots) |
| `lent.ImplicitDiffusion(pred, nodes; lam)` | `ImplicitDiffusion(...)` | the relation |
| `lent.circle_model()` | the README example | closed-form circle |
| `m.infer(z0, prec, **kw)` | `implicit_infer` | one answer; `z_init` picks the branch |
| `m.roots(z0, prec, **kw)` | `implicit_roots` | all stable answers |
| `m.laplace(sol, prec)` | `implicit_laplace` | `(mean, cov, free)`: how sure |
| `m.pullback(sol, z0, prec, zbar)` | `implicit_pullback` | the adjoint: gradients of `z0`, `prec` and the parameters |
| `m.field(z)`, `m.residual(z, z0, prec)` | `prior_field`, `implicit_residual` | the field itself |

`infer` accepts `z_init`, `tol`, `maxiters`, `step` and `linsolve`
(`'dense'` or `'krylov'`), like the Julia function. The answer is an
`ImplicitSolution` with `z`, `residual`, `iters`, `converged` and `stable` —
`converged` says the root is on the (smoothed) relation, `stable` that it is a
local minimum of the field rather than a saddle.

### Training through the model's own inference

`m.pullback` is the implicit function theorem in one adjoint linear solve: from
the cotangent `zbar` of the answer it returns `{'z0': ..., 'rho': ..., 'ps': ...}`,
the gradients with respect to the query point, the precisions and the model
parameters. Nothing is unrolled; the same gradients you would get by
differentiating through all solver iterations.

### Falling through to Julia

```python
from lenticulum import julia as jl       # the juliacall Main module
roots = jl.implicit_roots(...)            # anything the Julia package exports
```

## How it works

See the [Lenticulum.jl README](https://github.com/MathStruct/Lenticulum.jl) and
the [project's website](https://mathstruct.org/Lenticulum.jl/) for the theory: a
relation is the zero set of a learned residual, inference is root finding on the
clamped field, and backpropagation is the implicit function theorem.

## Development

```sh
pip install -e .[dev]        # or: uv sync, or: pixi run test
pytest
mkdocs serve                 # the documentation, live-previewed
```

The tests run the same queries as the Julia suite's circle tests: both branches
of the circle, the reversed query, the Laplace covariance and the adjoint
against finite differences.

## License

MIT, as Lenticulum.jl. Julia itself is downloaded by `juliapkg` under its own
license.
