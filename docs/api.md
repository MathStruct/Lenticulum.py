# API reference

The Python API mirrors the Julia API of Lenticulum.jl's `VariationalDiffusion`,
with numpy arrays in and out. Julia's own keyword names become Python keyword
arguments; the exceptions are noted below.

## Models

### `lenticulum.circle_model`

```python
circle_model(n=48, s=0.05, nodes_seed=1, samples=8, lam=1.0, seed=0) -> ImplicitDiffusion
```

The closed-form circle model of the Julia README, no training needed: `n` points on
the unit circle as mixture means, common standard deviation `s`, antithetic field
nodes.

### `lenticulum.VPSDE`

The VP-SDE noise schedule (Song et al. 2021):
$p(x_t \mid x_0) = \mathcal{N}(\alpha_t x_0,\ \sigma_t^2 I)$.

```python
schedule = lent.VPSDE()
```

### `lenticulum.GaussianMixtureEps`

A closed-form noise predictor: a Gaussian mixture with `points` as means.

```python
GaussianMixtureEps(schedule, points, s=0.05, weights=None)
```

- `points`: `(J, d)` array, one row per mixture component (Julia takes the
  transposed `d × J` matrix; the wrapper does the transpose).
- `s`: the common standard deviation of the components.
- `weights`: optional per-component weights.

### `lenticulum.NoisePredictor`

Wraps a noise predictor as $\varepsilon(x, t)$ and derives the score and the
Tweedie denoiser from it.

```python
predictor = lent.NoisePredictor(eps_predictor, schedule)
```

### `lenticulum.FieldNodes`

The fixed $(t_k, \varepsilon_k, w_k)$ nodes that make the diffusion field
deterministic. Two constructors:

```python
FieldNodes.random(seed, dim, levels=None, samples=4, antithetic=True, orthogonal=False)
FieldNodes.noisefree(dim, levels=None)
```

`random` is the antithetic node set of the minimal example; `noisefree` (no noise,
one node per level) is the recommended choice for root queries.

### `lenticulum.ImplicitDiffusion`

The relation: a predictor plus a node set plus the residual weight.

```python
model = lent.ImplicitDiffusion(predictor, nodes, lam=1.0, batched=False, seed=0)
```

- `lam` is Julia's `λ`; `batched` evaluates one noise level per network call.

## Queries

### `ImplicitDiffusion.infer`

```python
infer(z0, precisions, z_init=None, tol=None, maxiters=200, step=0.05, linsolve="dense")
    -> ImplicitSolution
```

Answers one query by root finding (Julia: `implicit_infer`).

- `z0`: the query point; coordinate `i` is clamped to `z0[i]`.
- `precisions`: per-coordinate precision — `inf` = hard input, `0` = free output,
  in between = soft evidence.
- `z_init`: the starting guess (default `z0`); on a multi-valued relation it picks
  the branch.
- `tol`: relative residual tolerance (default: the model's own floor).
- `maxiters`, `step`: solver budget and non-convex descent step.
- `linsolve`: `"dense"` or `"krylov"` linear solve for the Newton step.

### `ImplicitDiffusion.roots`

```python
roots(z0, precisions, nstarts=16, spread=1.0, starts=None, seed=0, unique_tol=1e-3, **kwargs)
    -> list[ImplicitSolution]
```

All stable answers of a query (Julia: `implicit_roots`): solves from `z0` and from
`nstarts` perturbed starts, keeps the stable roots it trusts, and returns them
sorted by query energy. `kwargs` are passed on to `infer`.

### `ImplicitDiffusion.laplace`

```python
laplace(solution, precisions) -> (mean, cov, free)
```

The Laplace answer at a stable solution (Julia: `implicit_laplace`): a full
covariance matrix with zeros in the clamped coordinates, and the free-coordinate
mask. Needs a converged, stable solution.

### `ImplicitDiffusion.pullback`

```python
pullback(solution, z0, precisions, zbar, linsolve="dense") -> dict
```

The adjoint of `infer` (Julia: `implicit_pullback`, the implicit function theorem):
from the cotangent `zbar` of the answer, one linear solve returns the gradients
with respect to the query point, the precisions and the parameters. Returns
`{"z0": ..., "rho": ..., "ps": ...}` (`rho` is Julia's `ρ`; the parameter
gradients are a dict keyed by parameter name). Refuses non-converged states.

### `ImplicitDiffusion.field`, `ImplicitDiffusion.residual`

```python
field(z) -> np.ndarray                      # Julia: prior_field — g(z)
residual(z, z0, precisions) -> np.ndarray    # Julia: implicit_residual — g(z) + ρ²⊙(z - z₀)
```

The residual field itself, for plotting or debugging.

## `ImplicitSolution`

The answer of one query, a root of the residual field.

| attribute | meaning |
|---|---|
| `z` | the answer; clamped coordinates keep their input values |
| `residual` | the free-coordinate residual norm at `z` |
| `iters` | solver iterations used |
| `converged` | the residual is small; the root is on the (smoothed) relation |
| `stable` | the root is a local minimum of the field, not a saddle or maximum |

`converged` and `stable` are separate on purpose: a converged unstable root is on
the zero set but not in the relation one wants.

## Julia fallback

```python
from lenticulum import julia as jl
```

Returns the juliacall `Main` module with `VariationalDiffusion`, `LuxCore` and
`Random` loaded. Anything the Julia package exports can be called through it —
for example the mixture and sampling answers (`implicit_mixture`,
`implicit_sample`) that the Python layer does not wrap yet:

```python
mix, st = jl.implicit_mixture(model.jl, z0, prec, model._ps, model._st)
```
