"""Climate diagnostics for the Analysis tab's Climate Diagnostics sub-tab:
the computation, kept apart from the Panel code in climatePanel.py.

A model's run is reduced once per variable to what every view needs:

- monthly means of daily means, on pressure levels for a 3D variable;
- the number of days with data in each month;
- a daily, area-weighted global mean.

Those are saved in the model's directory, at
<Model>/stats/climate_diagnostics/<var>.nc, so a later session shows them
without reading the run again. Period means
(the whole run, a season, a month), zonal means and differences between
models are cheap to derive from them, so those are computed on the fly.

Vertical: CAMulator and CESM2-LE write their 32 hybrid sigma-pressure levels
as `model_level`. Each time step is put on pressure levels with miles-credit's
own routines (credit.interp, as CREDIT's rollout does), linear in log
pressure, using that step's surface pressure, and then averaged into daily
means. Points below the surface are left missing rather than extrapolated,
as the AMWG diagnostics (ADF) do. Output already on pressure levels (the
weather models) is used as it is.

Geopotential (z) isn't in CAMulator's output, so for a run on model levels
it's derived, as CREDIT does: integrated up from the surface geopotential
(PHIS, from CAMulator's statics file) through each step's virtual
temperature, from t, the run's humidity (qtot) and sp, then put on pressure
levels like any other field. A run that has z only on a few pressure levels
(CESM2-LE's Z500) gets the derived z too, on all of them.

Horizontal: global means use xcdat's area weights, from latitude/longitude
bounds it adds where the file has none. Differences between models on
different grids (DLESyM's 1 degree grid against CAM's 0.9x1.25) put the
model on the reference model's grid with xcdat's conservative regrid2.
"""

from datetime import datetime
from pathlib import Path
import json
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from dimensions import (resolve_nc_glob, vertical_dim, mask_unwritten,
                        PRES_NAME, MODEL_LEV_NAME)
from visualization.earth2StudioVars import _resolve_dim, LAT_NAMES, LON_NAMES

# Bump when what's computed changes; saved results with another version are
# recomputed.
CLIMATE_VERSION = 2   # 2: credit's interpolation, per time step
# Not stats/climate: a separate ERA5-climatology comparison (ProductionInferStudio,
# visualization/climateStatsPanel.py) saves there, under the same file names.
CLIMATE_SUBDIR = "stats/climate_diagnostics"

# Pressure levels (hPa) a model-level variable is interpolated onto: the
# standard levels from the surface to CAM6's top (~3.6 hPa).
PLEVS_HPA = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100,
             70, 50, 30, 20, 10)

# CAM6's 32-level hybrid coefficients at layer midpoints, top to bottom, as
# in CESM2-LE's history files (e.g. b.e21.BHISTsmbb.f09_g17.LE2-1011.001.
# cam.h0.TREFHT.185001-185912.nc on GDEX d651056). Pressure at a level is
# hyam * P0 + hybm * PS. CAMulator runs on the same levels, and neither its
# output nor InferStudio's CESM2-LE output carries them.
CAM6_P0 = 100000.0
CAM6_HYAM = np.array([
    0.00364346569404006, 0.00759481964632869, 0.0143566322512925,
    0.0246122200042009, 0.0359232500195503, 0.0431937500834465,
    0.0516774989664555, 0.0615204982459545, 0.0737509578466415,
    0.0878212302923203, 0.103317126631737, 0.121547240763903,
    0.142994038760662, 0.168225079774857, 0.178230673074722,
    0.170324325561523, 0.161022908985615, 0.150080285966396,
    0.137206859886646, 0.122061938047409, 0.104244712740183,
    0.0849791541695595, 0.0665016956627369, 0.0501967892050743,
    0.037188658490777, 0.028431948274374, 0.0222089774906635,
    0.016407382208854, 0.0110745579004288, 0.00625495356507599,
    0.00198940909467638, 0.0])
CAM6_HYBM = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0196774136275053, 0.062504293397069, 0.112887907773256,
    0.172161616384983, 0.241894043982029, 0.323930636048317,
    0.420442461967468, 0.524799540638924, 0.624887734651566,
    0.713207691907883, 0.783669710159302, 0.831102818250656,
    0.864811271429062, 0.896237164735794, 0.92512384057045,
    0.951230525970459, 0.974335998296738, 0.992556095123291])

# CAM6's 33 hybrid coefficients at layer interfaces (hyai in Pa, hybi),
# top to bottom, as shipped with miles-credit, for deriving geopotential.
CREDIT_LEVEL_FILE = "cesm_level_info.nc"
# CAM6's surface geopotential (PHIS, m2 s-2) on CAMulator's 0.9x1.25 grid,
# from the statics file CAMulator itself reads, in the shared model cache.
CAMULATOR_STATICS = "camulator/b.e21.CREDIT_climate.statics_1.0deg_32levs_latlon_F32_hyai_fixed.nc"

# Derived geopotential: its name, and the variables it's derived from.
GEOPOTENTIAL = "z"
GEOPOTENTIAL_ATTRS = {
    "units": "m**2 s**-2",
    "long_name": "Geopotential (derived from t, humidity and sp)",
}
HUMIDITY_NAMES = ("qtot", "q")

# Days read at a time: 10 days of 6-hourly 3D output is ~300 MB.
BLOCK_DAYS = 10

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8),
           "SON": (9, 10, 11)}
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
               "Sep", "Oct", "Nov", "Dec")


# ---------------------------------------------------------------------- #
#  Saving                                                                  #
# ---------------------------------------------------------------------- #

def _source_fingerprint(model_dir):
    """Name, size and mtime of each output file - changes if the model is
    re-run into the same directory. The same test the forecast stats use."""
    fingerprint = []
    for f in resolve_nc_glob(model_dir):
        st = os.stat(f)
        fingerprint.append({"name": Path(f).name, "size": st.st_size,
                            "mtime_ns": st.st_mtime_ns})
    return fingerprint


def climate_path(model_dir, var_name):
    return Path(model_dir) / CLIMATE_SUBDIR / f"{var_name}.nc"


def load_climate(model_dir, var_name):
    """The saved diagnostics for one model and variable if they're still
    current, else None."""
    path = climate_path(model_dir, var_name)
    if not path.exists():
        return None
    try:
        with xr.open_dataset(path) as ds:
            ds = ds.load()
    except Exception:
        return None     # unreadable or half-written: treat as missing
    if (ds.attrs.get("version") != CLIMATE_VERSION
            or json.loads(ds.attrs.get("sources", "null"))
            != _source_fingerprint(model_dir)):
        return None
    return ds


def save_climate(model_dir, var_name, ds):
    """Save one model's diagnostics, via a temporary file so a reader never
    sees a partial one. Raises OSError if the suite isn't writable."""
    path = climate_path(model_dir, var_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    ds.to_netcdf(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------- #
#  Computing                                                               #
# ---------------------------------------------------------------------- #

def area_weights(lat, lon):
    """xcdat's area weights for a lat/lon grid, as a (lat, lon) DataArray."""
    import xcdat  # noqa: F401  (registers the .bounds/.spatial accessors)
    grid = xr.Dataset({"w": xr.DataArray(
        np.zeros((len(lat), len(lon)), np.float32),
        coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))})
    grid["lat"].attrs.update(axis="Y", units="degrees_north", standard_name="latitude")
    grid["lon"].attrs.update(axis="X", units="degrees_east", standard_name="longitude")
    grid = grid.bounds.add_missing_bounds(axes=["X", "Y"])
    weights = grid.spatial.get_weights(axis=["X", "Y"], data_var="w")
    return weights.transpose("lat", "lon").astype(np.float64)


def global_mean(da, weights):
    """Area-weighted mean over lat/lon, leaving out missing points (below
    the surface, for instance).

    Weights for a grid of the same size are lined up by position: xarray
    would otherwise align them by coordinate value, and two models' copies
    of the same grid (CAMulator's and CESM2-LE's latitudes) differ in the
    last digits, which silently dropped most of the rows."""
    if weights.shape == (da.sizes["lat"], da.sizes["lon"]):
        weights = weights.assign_coords(lat=da["lat"].values, lon=da["lon"].values)
    return da.weighted(weights.fillna(0)).mean(("lat", "lon"), skipna=True)


def _hybrid_coefficients(ds, nlev):
    """(hyam, hybm, P0) for a model-level dataset: its own if it has them,
    else CAM6's for 32 levels."""
    if "hyam" in ds and "hybm" in ds:
        p0 = float(ds["P0"]) if "P0" in ds else CAM6_P0
        return np.asarray(ds["hyam"]), np.asarray(ds["hybm"]), p0
    if nlev == len(CAM6_HYAM):
        return CAM6_HYAM, CAM6_HYBM, CAM6_P0
    raise ValueError(f"No hybrid coefficients for its {nlev} model levels, so "
                     "they can't be put on pressure levels.")


def _half_coefficients(ds, nlev):
    """(hyai in Pa, hybi) at the nlev + 1 layer interfaces, top to bottom:
    the dataset's own if it has them, else CAM6's from miles-credit."""
    if "hyai" in ds and "hybi" in ds:
        p0 = float(ds["P0"]) if "P0" in ds else CAM6_P0
        return np.asarray(ds["hyai"], np.float64) * p0, np.asarray(ds["hybi"], np.float64)
    import credit
    path = Path(credit.__file__).parent / "metadata" / CREDIT_LEVEL_FILE
    with xr.open_dataset(path) as lev:
        hyai = np.asarray(lev["hyai"].values, np.float64)    # already in Pa
        hybi = np.asarray(lev["hybi"].values, np.float64)
    if len(hyai) != nlev + 1:
        raise ValueError(f"No interface coefficients for its {nlev} model levels, "
                         "so geopotential can't be derived.")
    return hyai, hybi


def surface_geopotential(lat, lon):
    """CAM6's PHIS (m2 s-2) on the given lat/lon grid (CAMulator's and
    CESM2-LE's 0.9x1.25), lined up by coordinate: the statics file runs
    south to north, the model output north to south."""
    from inference.earth2StudioRunner import MODEL_CACHE
    path = Path(MODEL_CACHE) / CAMULATOR_STATICS
    if not path.exists():
        raise ValueError(f"Geopotential needs CAM's surface geopotential, from {path}, "
                         "which isn't there; run CAMulator once to download it.")
    with xr.open_dataset(path) as st:
        phis = st["PHIS"]
        if phis.sizes["latitude"] != len(lat) or phis.sizes["longitude"] != len(lon):
            raise ValueError("Geopotential can only be derived on CAM's 0.9x1.25 grid.")
        phis = phis.sel(latitude=lat, longitude=lon, method="nearest")
        return np.ascontiguousarray(phis.values, dtype=np.float64)


def _humidity_name(ds):
    for name in HUMIDITY_NAMES:
        if name in ds and vertical_dim(ds[name]) == MODEL_LEV_NAME:
            return name
    return None


def can_derive_geopotential(ds):
    """Whether a run's output has what geopotential is derived from:
    temperature and humidity on model levels, and surface pressure."""
    return ("t" in ds and vertical_dim(ds["t"]) == MODEL_LEV_NAME
            and _humidity_name(ds) is not None
            and _surface_pressure_name(ds) is not None)


def meta_can_derive_geopotential(meta):
    """can_derive_geopotential from a model's scanned metadata."""
    dims = meta.get("level_dims", {})
    vars2d = set(meta.get("vars2d", []))
    return (dims.get("t") == MODEL_LEV_NAME
            and any(dims.get(q) == MODEL_LEV_NAME for q in HUMIDITY_NAMES)
            and bool(vars2d & {"sp", "ps", "PS"}))


def climate_variables(ds):
    """The variables a run's climate diagnostics can be computed for: its
    own, plus derived geopotential where it can be."""
    names = {v for v in ds.data_vars if "time" in ds[v].dims}
    if can_derive_geopotential(ds):
        names.add(GEOPOTENTIAL)
    return sorted(names)


def _surface_pressure_name(ds):
    for name in ("sp", "ps", "PS"):
        if name in ds:
            return name
    return None


def _day_keys(time_index):
    """(year, month, day) of each time step; works for numpy and cftime
    times alike."""
    return list(zip(time_index.year, time_index.month, time_index.day))


def variable_kind(ds, var_name):
    """"surface", "pressure" (already on pressure levels), "model" (model
    levels, to be interpolated) or "derived" (geopotential, derived on model
    levels and interpolated) for a variable in an open dataset."""
    if var_name == GEOPOTENTIAL and can_derive_geopotential(ds):
        return "derived"
    dim = vertical_dim(ds[var_name])
    if dim == PRES_NAME:
        return "pressure"
    if dim == MODEL_LEV_NAME:
        return "model"
    return "surface"


def compute_climate(model_dir, var_name, progress=None, cancelled=None):
    """Reduce one model's run of `var_name` to monthly means, days per month
    and a daily global mean (see the module docstring). `progress(fraction)`
    is called as blocks finish; `cancelled()` returning True stops early
    with RuntimeError. Returns the Dataset that save_climate writes.
    """
    files = resolve_nc_glob(model_dir)
    with xr.open_mfdataset(files, engine="netcdf4", data_vars="all",
                           autoclose=True) as ds:
        lat_dim = _resolve_dim(ds, *LAT_NAMES)
        lon_dim = _resolve_dim(ds, *LON_NAMES)
        if lat_dim is None or lon_dim is None or "time" not in ds.dims:
            raise ValueError("expected time, latitude and longitude dimensions")
        if var_name not in ds and not (var_name == GEOPOTENTIAL
                                       and can_derive_geopotential(ds)):
            raise ValueError(f"{var_name} isn't in this model's output")
        kind = variable_kind(ds, var_name)
        lat = np.asarray(ds[lat_dim].values, dtype=np.float64)
        lon = np.asarray(ds[lon_dim].values, dtype=np.float64)
        weights = area_weights(lat, lon)

        if kind == "derived":
            # Read t and humidity; z is derived from them step by step.
            field = None
            temp_field = ds["t"]
            q_field = ds[_humidity_name(ds)]
            units = GEOPOTENTIAL_ATTRS["units"]
            long_name = GEOPOTENTIAL_ATTRS["long_name"]
            phis = surface_geopotential(lat, lon)
            hyai_pa, hybi = _half_coefficients(ds, ds.sizes[MODEL_LEV_NAME])
        else:
            field = ds[var_name]
            units = field.attrs.get("units", "")
            long_name = field.attrs.get("long_name", var_name)

        if kind in ("model", "derived"):
            ps_name = _surface_pressure_name(ds)
            if ps_name is None:
                raise ValueError(
                    f"{var_name} is on model levels, and the run has no surface "
                    "pressure (sp) to put them on pressure levels. Include SP "
                    "in the run's variables.")
            hyam, hybm, p0 = _hybrid_coefficients(ds, ds.sizes[MODEL_LEV_NAME])
            hyam_pa = np.asarray(hyam, np.float64) * p0
            hybm = np.asarray(hybm, np.float64)
            ps_field = ds[ps_name]
            ps_scale = 100.0 if ps_field.attrs.get("units", "Pa") in ("hPa", "mb") else 1.0
            plevs_pa = np.array(PLEVS_HPA, dtype=np.float64) * 100.0
            out_levels = np.array(PLEVS_HPA, dtype=np.float64)
        elif kind == "pressure":
            out_levels = np.asarray(ds[PRES_NAME].values, dtype=np.float64)

        def model_level_array(da):
            return np.ascontiguousarray(
                da.transpose("time", MODEL_LEV_NAME, lat_dim, lon_dim).values,
                dtype=np.float64)

        def to_pressure(first, last):
            """The block's time steps on pressure levels, (time, level, lat,
            lon), missing below the surface: credit's log-pressure
            interpolation of each step with that step's surface pressure,
            after deriving geopotential if that's the variable."""
            from credit.interp import (interp_hybrid_to_pressure_levels,
                                       geopotential_from_model_vars)
            steps = slice(first, last + 1)
            ps = np.ascontiguousarray(
                mask_unwritten(ps_field.isel(time=steps))
                .transpose("time", lat_dim, lon_dim).values, np.float64) * ps_scale
            if kind == "derived":
                temp = model_level_array(mask_unwritten(temp_field.isel(time=steps)))
                q = model_level_array(mask_unwritten(q_field.isel(time=steps)))
            else:
                values = model_level_array(mask_unwritten(field.isel(time=steps)))
            out = np.full((ps.shape[0], len(plevs_pa)) + ps.shape[1:], np.nan)
            for i in range(ps.shape[0]):
                if not np.isfinite(ps[i]).any():
                    continue        # an unwritten step
                p_full = hyam_pa[:, None, None] + hybm[:, None, None] * ps[i]
                if kind == "derived":
                    p_half = hyai_pa[:, None, None] + hybi[:, None, None] * ps[i]
                    col = geopotential_from_model_vars(phis, ps[i], temp[i], q[i], p_half)
                else:
                    col = values[i]
                out[i] = interp_hybrid_to_pressure_levels(
                    np.ascontiguousarray(col), np.ascontiguousarray(p_full), plevs_pa)
                out[i][plevs_pa[:, None, None] > ps[i][None]] = np.nan
            coords = {"time": ps_field["time"].values[steps], "level": out_levels,
                      lat_dim: lat, lon_dim: lon}
            return xr.DataArray(out, dims=("time", "level", lat_dim, lon_dim),
                                coords=coords)

        keys = _day_keys(ds.indexes["time"])
        # Day -> its time-step positions, in time order.
        days = {}
        for i, k in enumerate(keys):
            days.setdefault(k, []).append(i)
        # A day with under half the usual steps is left out: a run's last
        # step, at 00Z on the day after it ends, would otherwise count as a
        # day (and, on the 1st, a month) of its own.
        per_day = np.median([len(v) for v in days.values()])
        day_list = [k for k, v in days.items() if len(v) >= per_day / 2]

        month_sum, month_count, month_days = {}, {}, {}
        daily_dates, daily_gmean = [], []

        def as_2d(da):
            names = {k: v for k, v in ((lat_dim, "lat"), (lon_dim, "lon")) if k != v}
            return da.rename(names).assign_coords(lat=lat, lon=lon)

        for b in range(0, len(day_list), BLOCK_DAYS):
            if cancelled is not None and cancelled():
                raise RuntimeError("cancelled")
            block = day_list[b:b + BLOCK_DAYS]
            first, last = days[block[0]][0], days[block[-1]][-1]
            if kind in ("model", "derived"):
                data = to_pressure(first, last)
            else:
                data = mask_unwritten(field.isel(time=slice(first, last + 1))).load()

            means, kept = [], []
            for key in block:
                idx = [i - first for i in days[key]]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m = data.isel(time=idx).mean("time", skipna=True)
                if bool(m.isnull().all()):
                    continue        # a day with no data (CESM2-LE's 29 Feb)
                means.append(m)
                kept.append(key)
            if not kept:
                continue
            daily = xr.concat(means, dim="time")
            if kind == "pressure":
                daily = daily.rename({PRES_NAME: "level"})
            daily = as_2d(daily).astype(np.float64)
            dims = ("time", "level", "lat", "lon") if kind != "surface" else ("time", "lat", "lon")
            daily = daily.transpose(*dims)

            gm = global_mean(daily, weights).values
            for j, (y, mo, d) in enumerate(kept):
                daily_dates.append(np.datetime64(f"{y:04d}-{mo:02d}-{d:02d}"))
                daily_gmean.append(gm[j])
                values = daily.values[j]
                valid = np.isfinite(values)
                mk = (y, mo)
                if mk not in month_sum:
                    month_sum[mk] = np.zeros(values.shape)
                    month_count[mk] = np.zeros(values.shape, np.int32)
                    month_days[mk] = 0
                month_sum[mk] += np.where(valid, values, 0.0)
                month_count[mk] += valid
                month_days[mk] += 1
            if progress is not None:
                progress(min(1.0, (b + len(block)) / len(day_list)))

    if not month_sum:
        raise ValueError(f"no data for {var_name}")

    months = sorted(month_sum)
    with np.errstate(invalid="ignore", divide="ignore"):
        monthly = np.stack([np.where(month_count[m] > 0, month_sum[m] / month_count[m], np.nan)
                            for m in months]).astype(np.float32)
    month_coord = np.array([np.datetime64(f"{y:04d}-{m:02d}-01") for y, m in months],
                           dtype="datetime64[ns]")
    day_coord = np.array(daily_dates, dtype="datetime64[ns]")
    if kind == "surface":
        fdims, gdims = ("month", "lat", "lon"), ("day",)
        coords = {"month": month_coord, "lat": lat, "lon": lon}
    else:
        fdims, gdims = ("month", "level", "lat", "lon"), ("day", "level")
        coords = {"month": month_coord, "level": out_levels, "lat": lat, "lon": lon}

    out = xr.Dataset(
        {
            "monthly": (fdims, monthly, {"units": units, "long_name": long_name}),
            "days": ("month", np.array([month_days[m] for m in months], np.int32),
                     {"long_name": "days with data in the month"}),
            "gmean": (gdims, np.array(daily_gmean, np.float32),
                      {"units": units, "long_name": f"daily global mean {long_name}"}),
        },
        coords={**coords, "day": day_coord},
    )
    if kind != "surface":
        out["level"].attrs.update(units="hPa", long_name="pressure")
    out.attrs.update(
        version=CLIMATE_VERSION,
        variable=var_name,
        units=units,
        long_name=long_name,
        kind=kind,
        computed_at=datetime.now().isoformat(timespec="minutes"),
        sources=json.dumps(_source_fingerprint(model_dir)),
    )
    if kind in ("model", "derived"):
        out.attrs["vertical"] = (
            "each time step interpolated from model levels to pressure levels "
            "(miles-credit interp_hybrid_to_pressure_levels, linear in log "
            "pressure, missing below the surface), then averaged into daily means")
    if kind == "derived":
        out.attrs["derived"] = (
            "geopotential derived on model levels from t, humidity, sp and CAM's "
            "PHIS (miles-credit geopotential_from_model_vars)")
    return out


# ---------------------------------------------------------------------- #
#  Views                                                                   #
# ---------------------------------------------------------------------- #

def _month_label(m):
    m = pd.Timestamp(m)
    return f"{MONTH_NAMES[m.month - 1]} {m.year}"


def period_options(results):
    """{label: [month start, ...]} for the period picker, from the months
    any model has: the whole run, each season with data, each calendar
    year when there are two or more, and each month when there are no more
    than 24."""
    months = sorted({pd.Timestamp(m) for ds in results.values()
                     for m in ds["month"].values})
    if not months:
        return {}
    options = {f"Whole run ({_month_label(months[0])} – {_month_label(months[-1])})": months}
    for season, members in SEASONS.items():
        chosen = [m for m in months if m.month in members]
        if chosen and len(chosen) < len(months):
            options[f"{season} (all years)"] = chosen
    years = sorted({m.year for m in months})
    if len(years) > 1:
        for y in years:
            options[f"Year {y}"] = [m for m in months if m.year == y]
    if 1 < len(months) <= 24:
        for m in months:
            options[_month_label(m)] = [m]
    return options


def period_mean(ds, months):
    """The mean over `months` of a model's monthly means, each month
    weighted by its days with data, so it's the mean over those days. None
    if the model has none of them."""
    wanted = np.array([np.datetime64(pd.Timestamp(m), "ns") for m in months])
    sel = ds.sel(month=ds["month"].isin(wanted))
    if sel.sizes["month"] == 0:
        return None
    field = sel["monthly"]
    w = sel["days"].astype(np.float64).broadcast_like(field).where(field.notnull(), 0.0)
    total = w.sum("month")
    mean = (field.fillna(0) * w).sum("month") / total
    return mean.where(total > 0)


def same_grid(a, b):
    return (a.sizes["lat"] == b.sizes["lat"] and a.sizes["lon"] == b.sizes["lon"]
            and np.allclose(a["lat"], b["lat"]) and np.allclose(a["lon"], b["lon"]))


def to_grid(da, target):
    """`da` on `target`'s lat/lon grid, by xcdat's conservative regrid2 if
    the grids differ."""
    if same_grid(da, target):
        return da.assign_coords(lat=target["lat"], lon=target["lon"])
    import xcdat  # noqa: F401

    def with_bounds(x):
        x = x.copy()
        x["lat"].attrs.update(axis="Y", units="degrees_north", standard_name="latitude")
        x["lon"].attrs.update(axis="X", units="degrees_east", standard_name="longitude")
        ds = xr.Dataset({"v": x})
        if "level" in ds.dims:
            ds["level"].attrs.update(axis="Z", units="hPa")
        return ds.bounds.add_missing_bounds(axes=["X", "Y"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = with_bounds(da).regridder.horizontal("v", with_bounds(target), tool="regrid2")
    return out["v"].transpose(*da.dims)


def zonal_mean(da):
    return da.mean("lon", skipna=True)


def monthly_global_means(ds):
    """Monthly means of the daily global mean, at mid-month."""
    g = ds["gmean"]
    month = g["day"].dt.strftime("%Y-%m")
    out = g.groupby(month).mean("day")
    dates = pd.to_datetime([f"{m}-15" for m in out[out.dims[0]].values])
    return out.rename({out.dims[0]: "time"}).assign_coords(time=dates)


def difference_stats(diff, weights):
    """(area-weighted mean, area-weighted RMS) of a 2D difference field."""
    mean = float(global_mean(diff, weights))
    rms = float(np.sqrt(global_mean(diff ** 2, weights)))
    return mean, rms
