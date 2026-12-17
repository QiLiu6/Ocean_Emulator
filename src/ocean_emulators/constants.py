import logging
from typing import TypeAlias

import torch
import xarray as xr
from jaxtyping import Bool, Float
from torch import Tensor

from ocean_emulators.utils.multiton import Multiton

logger = logging.getLogger(__name__)

# Common Type Aliases
# See "Existing jaxtyping annotations" section of
#  https://docs.kidger.site/jaxtyping/api/array/#array

Lat = Float[Tensor, "lat"]
Lon = Float[Tensor, "lon"]
Grid = Float[Tensor, "lat lon"]
Prognostic = Float[
    Grid, "*batch prognostic_vars"
]  # equivalent to "*batch prognostic_vars lat lon"
Boundary = Float[Grid, "*batch boundary_vars"]
# A note from jaxtyping (why we can't do "prognostic_vars+boundary_vars"):
#   In practice you should usually only use symbolic axes in annotations
#   for return types, referring only to axes annotated for arguments.
# So, we'll leave this default and use symbolic axes locally.
Input: TypeAlias = Float[Grid, "*batch total_vars"]

Example = tuple[Input, Prognostic]

GridMask = Bool[Tensor, "lat lon"]
PrognosticMask = Bool[GridMask, "prognostic_vars"]

SingleChannelVar = Float[Tensor, "batch time lat lon"]
DictSingleChannelVar = dict[str, SingleChannelVar]
SinglePrognosticTimeSeries = Float[Grid, "*batch time"]

SingleTimeSeriesOutput = Float[Tensor, "batch=1 time prognostic_vars lat lon"]
BatchTimeSeriesOutput = Float[Tensor, "batch time=(hist+1) prognostic_vars lat lon"]
HistBatched = Float[Tensor, "batch_hist prognostic_vars lat lon"]
HistChanneled = Float[Tensor, "batch hist_prognostic_vars lat lon"]


# Extra past states per model step: the model maps 2 states to the next 2.
HIST = 1

# These represent depth centers
DEPTH_LEVELS = [
    2.5,
    10.0,
    22.5,
    40.0,
    65.0,
    105.0,
    165.0,
    250.0,
    375.0,
    550.0,
    775.0,
    1050.0,
    1400.0,
    1850.0,
    2400.0,
    3100.0,
    4000.0,
    5000.0,
    6000.0,
]

# Depth thicknesses
DEPTH_THICKNESS = [
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    50.0,
    70.0,
    100.0,
    150.0,
    200.0,
    250.0,
    300.0,
    400.0,
    500.0,
    600.0,
    800.0,
    1000.0,
    1000.0,
    1000.0,
]

N_LEVELS = len(DEPTH_LEVELS)
DEPTH_I_LEVELS = [str(i) for i in range(N_LEVELS)]
MASK_VARS = [f"mask_{i}" for i in range(N_LEVELS)]

RHO_0 = 1035.0  # DENSITY_OF_WATER_CM4 kg/m^3
CP_SW = 3992.0  # SPECIFIC_HEAT_OF_WATER_CM4 J/kg/K

PrognosticVarNames = list[str]
BoundaryVarNames = list[str]
# Channel order of one ocean state (77 channels) and of the forcing (4 channels)
PROGNOSTIC_VARS: PrognosticVarNames = [
    f"{var}_{level}" for var in ["uo", "vo", "thetao", "so"] for level in DEPTH_I_LEVELS
] + ["zos"]
BOUNDARY_VARS: BoundaryVarNames = ["tauuo", "tauvo", "hfds", "hfds_anomalies"]

DEFAULT_METADATA = {
    "thetao": {
        "long_name": "Sea Water Potential Temperature",
        "units": r"\degree C",
    },
    "so": {
        "long_name": "Sea Water Salinity",
        "units": "psu",
    },
    "uo": {
        "long_name": "Sea Water X Velocity",
        "units": "m/s",
    },
    "vo": {
        "long_name": "Sea Water Y Velocity",
        "units": "m/s",
    },
    "zos": {
        "long_name": "Sea surface height above geoid",
        "units": "m",
    },
    "tauuo": {
        "long_name": "Surface Downward X Stress",
        "units": "N/m^2",
    },
    "tauvo": {
        "long_name": "Surface Downward Y Stress",
        "units": "N/m^2",
    },
    "hfds": {
        "long_name": "Surface ocean heat flux from "
        "SW+LW+latent+sensible+masstransfer+frazil+seaice_melt_heat",
        "units": "W/m^2",
    },
    "hfds_anomalies": {
        "long_name": "hfds anomalies",
        "units": "W/m^2",
    },
}


def construct_metadata(data: xr.Dataset) -> dict[str, dict[str, str]]:
    metadata = {}
    for var in data.variables:
        try:
            metadata[str(var)] = {
                "long_name": data[var].long_name,
                "units": data[var].units,
            }
        except AttributeError:
            if var in DEFAULT_METADATA.keys():
                metadata[str(var)] = DEFAULT_METADATA[str(var)]
            elif (key := str(var).split("_")[0]) in DEFAULT_METADATA.keys():
                metadata[str(var)] = DEFAULT_METADATA[key]
            else:
                logger.info(f"{var} does not have any default metadata")
                metadata[str(var)] = {
                    "long_name": "Unknown",
                    "units": "Unknown",
                }

    return metadata


class TensorMap(Multiton):
    """Maps variable names and depth levels to channel indices of one state."""

    def _initialize(self):
        self.DEPTH_SET = DEPTH_I_LEVELS
        self.VAR_SET = list(dict.fromkeys(v.split("_")[0] for v in PROGNOSTIC_VARS))
        self.dz = torch.tensor(DEPTH_THICKNESS)

        def indices(match) -> torch.Tensor:
            channels = [i for i, v in enumerate(PROGNOSTIC_VARS) if match(v)]
            return torch.tensor(channels, dtype=torch.int32)

        self.VAR_3D_IDX: dict[str, torch.Tensor] = {
            var: indices(lambda v: v.split("_")[0] == var) for var in self.VAR_SET
        }
        # Surface-only variables (zos) count as level 0
        self.DP_3D_IDX: dict[str, torch.Tensor] = {
            level: indices(lambda v: (v.split("_") + ["0"])[1] == level)
            for level in self.DEPTH_SET
        }
