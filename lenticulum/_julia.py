"""Bootstrap the Julia side: install Julia and the Lenticulum packages, then load them.

Julia itself and the Julia packages are managed by ``juliapkg``, which downloads a
standalone Julia on first use. The Lenticulum packages are pinned to a commit of the
[Lenticulum.jl](https://github.com/MathStruct/Lenticulum.jl) monorepo and added from
its ``lib/`` subdirectories.

Set ``LENTICULUM_JL_PATH`` to the root of a local Lenticulum.jl checkout to develop
against it instead of the pinned commit.
"""

import os

import juliapkg
from juliapkg import PkgSpec

LENTICULUM_JL_URL = "https://github.com/MathStruct/Lenticulum.jl"
LENTICULUM_JL_COMMIT = "7fdf023c72c8b53d8f98574a3cf3a35d070da412"

JULIA_COMPAT = "1.12"

_UUIDS = {
    "LenticulumCore": "1ac3b398-e9e9-400d-83fd-862c57ff485d",
    "Mycelium": "0a724bc2-760c-4b8c-a26e-202a6d9695cb",
    "ImplicitSolvers": "248397c0-0a23-4829-91d8-bb8f51737c30",
    "VariationalDiffusion": "ff4e7144-0bbc-4cb1-a056-50f11d0cc546",
    "LuxCore": "bb33d45b-7691-41d6-9220-0943567d0623",
    "Random": "9a3f8284-a2c9-5f02-9a11-845980a1fd5c",
}

_SUBDIRS = {
    "LenticulumCore": "lib/LenticulumCore.jl",
    "Mycelium": "lib/Mycelium.jl",
    "ImplicitSolvers": "lib/ImplicitSolvers.jl",
    "VariationalDiffusion": "lib/VariationalDiffusion.jl",
}

_M = None


def _specs():
    specs = []
    local = os.environ.get("LENTICULUM_JL_PATH")
    for name in ("LenticulumCore", "Mycelium", "ImplicitSolvers", "VariationalDiffusion"):
        if local:
            specs.append(
                PkgSpec(
                    name=name,
                    uuid=_UUIDS[name],
                    path=os.path.join(local, _SUBDIRS[name]),
                    dev=True,
                )
            )
        else:
            specs.append(
                PkgSpec(
                    name=name,
                    uuid=_UUIDS[name],
                    url=LENTICULUM_JL_URL,
                    subdir=_SUBDIRS[name],
                    rev=LENTICULUM_JL_COMMIT,
                )
            )
    for name in ("LuxCore", "Random"):
        specs.append(PkgSpec(name=name, uuid=_UUIDS[name]))
    return specs


def julia():
    """Return the juliacall ``Main`` module with the Lenticulum packages loaded.

    The first call resolves the Julia environment (downloading Julia and the
    packages if needed); later calls return the cached module.
    """
    global _M
    if _M is None:
        juliapkg.require_julia(JULIA_COMPAT)
        for spec in _specs():
            juliapkg.add(spec)
        juliapkg.resolve()
        from juliacall import Main as M

        M.seval("using VariationalDiffusion, LuxCore, Random")
        M.seval(
            "module _LenticulumPy\n"
            "using PythonCall\n"
            "fields(nt::NamedTuple) = "
            "PythonCall.pydict(Dict(string(k) => nt[k] for k in keys(nt)))\n"
            "end"
        )
        _M = M
    return _M
