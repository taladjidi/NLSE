"""NLSE.

A package for solving the Nonlinear Schrödinger Equation (NLSE) using the
Split-Step Fourier method.
"""

__version__ = "5.0.0"
__author__ = "Tangui Aladjidi"
__license__ = "GPLv3"
__credits__ = "Laboratoire Kastler Brossel, Paris, France"
__email__ = "tangui.aladjidi@lkb.upmc.fr"


from . import utils as utils
from .backends.backend import Method as Method, Splitting as Splitting
from .callbacks import (
    LossNoise as LossNoise,
    NonlocalChi as NonlocalChi,
    adapt_delta_z as adapt_delta_z,
    adapt_delta_z_to_error as adapt_delta_z_to_error,
    norm as norm,
    sample as sample,
    track_vortices as track_vortices,
)
from .solvers import (
    CNLSE as CNLSE,
    DDGPE as DDGPE,
    GPE as GPE,
    NLSE as NLSE,
    ChiTable as ChiTable,
    CNLSE_1d as CNLSE_1d,
    NLSE_1d as NLSE_1d,
    NLSE_3d as NLSE_3d,
    NLSE_radial as NLSE_radial,
)
from .vortices import (
    VortexClusters as VortexClusters,
    Vortices as Vortices,
    classify_vortices as classify_vortices,
    detect_vortices as detect_vortices,
)
