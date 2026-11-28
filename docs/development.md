# Development

## Setup

The repository is a standard Python package plus `[tool.pixi]` and
`[dependency-groups]` sections, so any of pip, uv or pixi works:

=== "pip"

    ```sh
    pip install -e .[dev]
    pytest
    ```

=== "uv"

    ```sh
    uv sync                 # creates .venv from uv.lock (dev group included)
    uv run pytest
    ```

=== "pixi"

    ```sh
    pixi run test           # the dev environment, editable install, pytest
    pixi run docs-serve     # this documentation, live-previewed
    ```

## The Julia side

Julia itself is installed by `juliapkg` on the first import, pinned in
`lenticulum/_julia.py` (`LENTICULUM_JL_URL`, `LENTICULUM_JL_COMMIT`). To bump the
pinned Lenticulum.jl commit, change `LENTICULUM_JL_COMMIT` there.

To develop against a local checkout of Lenticulum.jl, point `LENTICULUM_JL_PATH`
at its root: the wrapper then adds the packages from `lib/` of that checkout
instead of cloning the pinned commit.

```sh
LENTICULUM_JL_PATH=/path/to/Lenticulum.jl pytest
```

The cached Julia environment lives in `~/.julia/environments/pyjuliapkg`; delete
it to force a clean re-resolve.

## Documentation

The documentation is [MkDocs](https://www.mkdocs.org) with the
[Material](https://squidfunk.github.io/mkdocs-material/) theme:

```sh
pip install -e .[docs]
mkdocs serve       # live preview at http://localhost:8000
mkdocs build       # static site in site/
```

CI builds the site with `mkdocs build --strict` so that broken links or a broken
nav fail the build.

## Tests

`tests/test_diffusion.py` mirrors the Julia suite's circle tests: both branches
of the circle, the reversed query, off-relation queries, `implicit_roots`, the
Laplace covariance, and `implicit_pullback` against finite differences. The
first run pays the one-time Julia install; later runs load the cached
environment.
