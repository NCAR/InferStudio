"""
An "initial condition" for earth2studio's CBottleVideo that conditions on
nothing.

cBottle is a generative (diffusion) model. It can be conditioned on a first
frame, but needs all 45 of its variables for that, and ERA5 has no cloud
liquid or ice water path, top-of-atmosphere radiation, surface downward
shortwave or precipitation flux in cBottle's form. Given all-NaN input it
runs unconditioned: each pass is generated from its dates and the AMIP SST
shipped with the model, so a run is one plausible climate for those dates,
not a forecast of the weather that happened.

    from cbottleInit import CBottleUnconditioned
    data = CBottleUnconditioned()
"""

import numpy as np
import xarray as xr

from earth2studio.data.utils import prep_data_inputs

# CBottleVideo's lat/lon input grid (0.25 degree).
LAT = np.linspace(90, -90, 721)
LON = np.linspace(0, 360, 1440, endpoint=False)


class CBottleUnconditioned:
    """earth2studio data source returning NaN everywhere."""

    def __call__(self, time, variable):
        time_list, var_list = prep_data_inputs(time, variable)
        data = np.full((len(time_list), len(var_list), LAT.size, LON.size),
                       np.nan, dtype=np.float32)
        return xr.DataArray(
            data, dims=["time", "variable", "lat", "lon"],
            coords={"time": time_list, "variable": var_list, "lat": LAT, "lon": LON})

    async def fetch(self, time, variable):
        return self(time, variable)
