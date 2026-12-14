"""ERA5's 1991-2020 monthly climatology, as the reference for the
Analysis tab: anomaly correlation (ACC) on the credit-verify sub-tab, and
the Climate vs ERA5 sub-tab's comparisons of a run's mean state with ERA5's.

The climatology is built once by scripts/buildEra5Climatology.py, from the
ERA5 monthly means in NCAR's RDA (ds633.1, on Glade), on a 1 degree grid.
For each variable below it holds, by calendar month:

    <name>          the 30-year mean
    <name>_std      the year-to-year standard deviation of that month's mean
    <name>_gm       the area-weighted global mean
    <name>_gm_std   the year-to-year standard deviation of the global mean
    <name>_zm       the zonal mean
    <name>_zm_std   the year-to-year standard deviation of the zonal mean

Upper-air variables also have a `pressure` dimension (hPa), the 13
WeatherBench2 levels. Names are InferStudio's own (cf_convert.py's), so a
model field is looked up by its variable name and level.

A monthly climatology has no diurnal cycle. That matters for ACC at 6-hourly
valid times: for fields with a strong diurnal cycle (t2m, skt), the cycle is
left in both the forecast's and the analysis's anomalies, which raises their
correlation. See docs/user-guide/statistics.md.

No Panel imports here: scripts/buildEra5Climatology.py runs it in a batch job.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

CLIMATOLOGY_PATH = Path(
    "/glade/campaign/cisl/vast/pearse/inferStudio/climatology/"
    "era5_monthly_climatology_1991-2020_1deg.nc")
FIRST_YEAR, LAST_YEAR = 1991, 2020
PERIOD_LABEL = f"ERA5 {FIRST_YEAR}-{LAST_YEAR}"
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)

# InferStudio name -> (RDA stream, parameter code and short name, sign,
# long name, units). The sign turns ERA5's net top longwave flux (negative
# upward) into the outgoing longwave radiation the models write.
SURFACE_VARS = {
    "t2m":      ("e5.moda.an.sfc", "128_167_2t", 1, "2 metre temperature", "K"),
    "sp":       ("e5.moda.an.sfc", "128_134_sp", 1, "Surface pressure", "Pa"),
    "msl":      ("e5.moda.an.sfc", "128_151_msl", 1, "Mean sea level pressure", "Pa"),
    "skt":      ("e5.moda.an.sfc", "128_235_skt", 1, "Skin temperature", "K"),
    "sst":      ("e5.moda.an.sfc", "128_034_sstk", 1, "Sea surface temperature", "K"),
    "ws10m":    ("e5.moda.an.sfc", "128_207_10si", 1, "10 metre wind speed", "m s**-1"),
    "tcwv":     ("e5.moda.an.sfc", "128_137_tcwv", 1, "Total column water vapour", "kg m**-2"),
    "hcc":      ("e5.moda.an.sfc", "128_188_hcc", 1, "High cloud cover", "1"),
    "mcc":      ("e5.moda.an.sfc", "128_187_mcc", 1, "Medium cloud cover", "1"),
    "lcc":      ("e5.moda.an.sfc", "128_186_lcc", 1, "Low cloud cover", "1"),
    "mtuwlwrf": ("e5.moda.fc.sfc.meanflux", "235_040_mtnlwrf", -1,
                 "Outgoing longwave radiation at the top of the atmosphere", "W m**-2"),
}
PRESSURE_VARS = {
    "u": ("e5.moda.an.pl", "128_131_u", 1, "U component of wind", "m s**-1"),
    "v": ("e5.moda.an.pl", "128_132_v", 1, "V component of wind", "m s**-1"),
    "t": ("e5.moda.an.pl", "128_130_t", 1, "Temperature", "K"),
    "q": ("e5.moda.an.pl", "128_133_q", 1, "Specific humidity", "kg kg**-1"),
    "z": ("e5.moda.an.pl", "128_129_z", 1, "Geopotential", "m**2 s**-2"),
}

# Other names models write for the same quantity: DLESyM and cBottle call
# OLR rlut.
ALIASES = {"rlut": "mtuwlwrf"}

# Days in each month of a 365-day year, for placing monthly means in time.
_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_MONTH_MID = (np.cumsum(_MONTH_DAYS) - _MONTH_DAYS / 2) / 365.0   # year fraction


def clim_name(var_name):
    """The climatology's name for a model variable."""
    return ALIASES.get(var_name, var_name)


def available():
    return CLIMATOLOGY_PATH.exists()


@lru_cache(maxsize=1)
def open_climatology():
    """The climatology, opened lazily (it's a few hundred MB). Raises
    FileNotFoundError if it hasn't been built."""
    import xarray as xr
    if not CLIMATOLOGY_PATH.exists():
        raise FileNotFoundError(
            f"No ERA5 climatology at {CLIMATOLOGY_PATH}; build it with "
            "scripts/buildEra5Climatology.py")
    return xr.open_dataset(CLIMATOLOGY_PATH)


def _resolve(var_name, level):
    """(climatology name, level) for a model field. A pressure level
    flattened into the name (z500, a single-level variable) is split off."""
    name = clim_name(var_name)
    if not level and name not in SURFACE_VARS:
        m = re.match(r"^([a-z]+)(\d+)$", name)
        if m and m.group(1) in PRESSURE_VARS:
            return m.group(1), int(m.group(2))
    return name, level


def has_reference(var_name, level=None, level_dim="pressure"):
    """Whether the climatology has this variable (at this pressure level).
    A model-level field has no ERA5 counterpart."""
    name, level = _resolve(var_name, level)
    if name in SURFACE_VARS:
        return not level
    if name in PRESSURE_VARS:
        return level_dim == "pressure" and bool(level) and int(level) in LEVELS
    return False


def reference(var_name, level=None, kind=""):
    """One of the climatology's fields for a variable, by calendar month:
    kind "" (the mean), "_std", "_gm", "_gm_std", "_zm" or "_zm_std".
    Upper-air fields are taken at `level` (hPa). Raises KeyError if the
    climatology doesn't have it."""
    ds = open_climatology()
    base, level = _resolve(var_name, level)
    name = base + kind
    if name not in ds:
        raise KeyError(f"{PERIOD_LABEL} climatology has no {base!r}")
    da = ds[name]
    if "pressure" in da.dims:
        if level is None or float(level) not in da["pressure"].values:
            raise KeyError(f"{PERIOD_LABEL} climatology has no {base} at {level} hPa")
        da = da.sel(pressure=float(level))
    return da


def month_weights(times):
    """Weights (time, 12) that interpolate monthly means linearly in time
    to each of `times`, treating each month's mean as its value at
    mid-month and wrapping December to January. Leap days and calendars
    without them are placed by fraction of the year, so 6-hourly times on
    any calendar line up within a day."""
    import pandas as pd
    t = pd.DatetimeIndex(np.asarray(times, dtype="datetime64[ns]"))
    days_in_year = np.where(t.is_leap_year, 366.0, 365.0)
    frac = ((t.dayofyear - 1) + t.hour / 24.0 + t.minute / 1440.0) / days_in_year
    weights = np.zeros((len(t), 12))
    for i, f in enumerate(np.asarray(frac)):
        # The mid-month points before and after f, wrapping the year.
        after = int(np.searchsorted(_MONTH_MID, f))
        before = after - 1
        x0 = _MONTH_MID[before] if before >= 0 else _MONTH_MID[-1] - 1.0
        x1 = _MONTH_MID[after] if after < 12 else _MONTH_MID[0] + 1.0
        w1 = (f - x0) / (x1 - x0)
        weights[i, before % 12] += 1.0 - w1
        weights[i, after % 12] += w1
    return weights


def at_times(monthly, times):
    """A monthly DataArray (month, ...) interpolated to `times`: a DataArray
    (time, ...)."""
    import xarray as xr
    w = xr.DataArray(month_weights(times), dims=("time", "month"),
                     coords={"time": np.asarray(times, dtype="datetime64[ns]"),
                             "month": monthly["month"].values})
    return xr.dot(w, monthly, dim="month")


def period_mean(monthly, times):
    """A monthly DataArray averaged over the calendar times a run covers:
    the climatology's mean for the same part of the year."""
    import xarray as xr
    w = month_weights(times).mean(axis=0)
    w = xr.DataArray(w, dims=("month",), coords={"month": monthly["month"].values})
    return xr.dot(w, monthly, dim="month")


def on_grid(clim, target, lat_dim, lon_dim):
    """A climatology field (latitude, longitude) bilinearly interpolated
    onto `target`'s lat/lon grid, under the target's dimension names.
    Longitudes wrap, so a target at 359.75 or at -180 is filled."""
    lat = target[lat_dim].values
    lon = target[lon_dim].values
    # Pad one column past 360 so points between the last column and 360
    # interpolate rather than come out NaN.
    padded = clim.pad(longitude=(0, 1), mode="wrap")
    padded = padded.assign_coords(
        longitude=np.append(clim["longitude"].values, clim["longitude"].values[0] + 360.0))
    out = padded.interp(latitude=lat, longitude=np.mod(lon, 360.0))
    out = out.rename({"latitude": lat_dim, "longitude": lon_dim})
    return out.assign_coords({lat_dim: lat, lon_dim: lon})
