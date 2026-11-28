# Lenticulum.py

A Python wrapper around [Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl).

**Learn relations, not functions.** A neural network learns $f_\theta : X \to Y$ and can
only be run one way. Lenticulum learns a *relation* $R_\theta$ on a joint space $Z$ and
decides at query time which coordinates are inputs and which are outputs. The same
trained model answers "given $x$, what is $y$?", "given $y$, what is $x$?", and "fill
in whatever is missing".

Lenticulum.py embeds a Julia runtime in Python
([juliacall](https://github.com/JuliaPy/PythonCall.jl) +
[juliapkg](https://github.com/JuliaPy/JuliaPkg.py)), so no separate Julia
installation is needed: Julia and the Lenticulum packages are downloaded
automatically on first use, pinned to a commit of the Julia repository.

!!! note "Status"
    This release wraps path **B** of Lenticulum.jl, the relation learners of
    `VariationalDiffusion`: a diffusion model queried in any direction by root
    finding, with an adjoint backward pass. Paths A (Gaussian factor graphs) and
    C (structure and regimes) are not wrapped yet. Like the Julia library,
    Lenticulum is a research prototype; the Python layer is a thin one, and the
    full Julia API remains reachable through [`lenticulum.julia()`](api.md#julia-fallback).

## Installation

=== "pip"

    ```sh
    pip install lenticulum
    ```

    Python ≥ 3.10. On the first import, `juliapkg` downloads a standalone Julia and
    clones the pinned [Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl)
    packages; this takes a few minutes once. Subsequent imports load the cached
    environment.

=== "uv"

    ```sh
    uv add lenticulum          # as a dependency of your project
    uv run pytest              # in a checkout of this repository
    ```

    The repository ships a committed `uv.lock`, so `uv sync` reproduces the
    exact Python-side environment.

=== "pixi"

    ```sh
    pixi run test              # editable install + pytest
    pixi run docs-serve        # this documentation, live-previewed
    ```

    `pixi` reads the `[tool.pixi]` section of `pyproject.toml` and manages the
    Python environment too (channels: conda-forge). The Julia side is still
    installed on first import by `juliapkg`.

To develop against a local checkout of Lenticulum.jl, point `LENTICULUM_JL_PATH` at
its root:

```sh
LENTICULUM_JL_PATH=/path/to/Lenticulum.jl python -c "import lenticulum"
```

## A minimal example

The closed-form circle model of the Julia README, no training needed: $n$ points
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

A **query** is a pair `(z0, precisions)`: coordinate `i` is clamped to `z0[i]` with
precision `precisions[i]` — `inf` is a hard input, `0` a free output, anything in
between soft evidence. **Inference** is root finding on the residual field with the
inputs clamped; the starting guess picks the branch on a multi-valued relation.

Answers come back as an `ImplicitSolution` with `z`, `residual`, `iters`,
`converged` and `stable`:

```python
up.z            # array([0.6, 0.77])  — the answer
up.converged    # True  — the residual is small: the root is on the (smoothed) relation
up.stable       # True  — a local minimum of the field, not a saddle or maximum
```

## How sure: the Laplace answer

Around a stable root the field is locally quadratic, and one Hessian gives a
Gaussian belief over the free coordinates:

```python
mean, cov, free = m.laplace(up, [inf, 0.0])   # (mean, covariance, free-coordinate mask)
```

## All answers, and which to trust

`m.roots` solves from many perturbed starts and returns every stable answer,
sorted by query energy — both branches of the circle, not just the one the
starting guess picked:

```python
roots = m.roots([0.6, 0.0], [inf, 0.0])
[r.z for r in roots]   # [array([0.6,  0.77]), array([0.6, -0.78])]
```

## Training through the model's own inference

`m.pullback` is the implicit function theorem in one adjoint linear solve: from
the cotangent `zbar` of the answer it returns the gradients of the query point,
the precisions and the model parameters. Nothing is unrolled; these are the same
gradients you would get by differentiating through all solver iterations.

```python
grad = m.pullback(up, [0.6, 0.5], [inf, 0.0], zbar=[0.0, 1.0])
grad["z0"]   # d(answer) / d(query point)   @ zbar
grad["rho"]  # d(answer) / d(precisions)   @ zbar
grad["ps"]   # d(answer) / d(parameters)   @ zbar
```

## How it works

See the [Lenticulum.jl README](https://github.com/MathStruct/Lenticulum.jl) and the
[project's website](https://mathstruct.org/Lenticulum.jl/) for the theory: a
relation is the zero set of a learned residual,
$R_\theta = \{z \in Z : r_\theta(z) = 0\}$, inference is root finding on the clamped
field, and backpropagation is the implicit function theorem.
