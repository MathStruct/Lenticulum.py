"""Lenticulum.py: a Python wrapper around Lenticulum.jl.

Learn relations, not functions: a diffusion model queried in any direction by root
finding, with an adjoint backward pass. This release wraps the relation learners of
``VariationalDiffusion`` (path B of Lenticulum.jl).
"""

from .diffusion import (
    FieldNodes,
    GaussianMixtureEps,
    ImplicitDiffusion,
    ImplicitSolution,
    NoisePredictor,
    VPSDE,
    circle_model,
)
from ._julia import julia

__version__ = "0.1.0"

__all__ = [
    "FieldNodes",
    "GaussianMixtureEps",
    "ImplicitDiffusion",
    "ImplicitSolution",
    "NoisePredictor",
    "VPSDE",
    "circle_model",
    "julia",
]
