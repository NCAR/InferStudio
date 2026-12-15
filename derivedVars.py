"""Variables derived after a run from a model-level model's own output,
added to its CF file. CAMulator writes u, v, t and qtot on CAM6's 32
hybrid levels and sp, but no geopotential, sea-level pressure or column
water; these are derived the way miles-credit does for CREDIT's own models
(credit.interp), from t, qtot, sp and CAM6's surface geopotential:

- z500: geopotential at 500 hPa. Geopotential on model levels is
  integrated up from the surface through the virtual temperature, then
  interpolated in log pressure; below the surface it's extrapolated as in
  Trenberth et al. (1993), as ECMWF and CREDIT do.
- msl: mean sea-level pressure, by CAM's own method (cpslec, Trenberth et
  al. 1993), from the lowest level's temperature: credit's
  mean_sea_level_pressure_simple, given CAM's T* (the lowest level's
  temperature taken down to the surface). It matches CESM2-LE's own PSL to
  about 0.5 hPa RMS over land and exactly over the ocean. (credit's fuller
  mean_sea_level_pressure was ~5 hPa RMS off over land: it uses the lapse
  rate where cpslec uses R * lapse rate / g.)
- tcwv: the column integral of qtot, sum(q dp) / g over the model layers,
  with qtot's negative values (CAMulator writes some) taken as 0.
  CAMulator's qtot is total water (vapour plus cloud condensate), so this
  is total column water; cloud water is a small part of it.

Run in InferStudio's environment, which has miles-credit (the model
environments don't), by the inference job after the CF conversion:

    python derivedVars.py <cf file> z500 msl tcwv [--raw <raw output>]

They're added to the CF file in place. Inputs saved only to derive from
are left out of the CF file (cf_convert, run_info's variables_input_only)
and read from the raw output, given with --raw.
"""

import os
import sys
from datetime import datetime, timezone

import numpy as np
import xarray as xr

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from dimensions import MODEL_LEV_NAME, PRES_NAME, mask_unwritten  # noqa: E402

GRAVITY = 9.80665

# Output name -> (the CF variables it's derived from, CF attributes).
DERIVED = {
    "z500": (("t", "qtot", "sp"), {
        "standard_name": "geopotential", "long_name": "Geopotential",
        "units": "m**2 s**-2"}),
    "msl": (("t", "sp"), {
        "standard_name": "air_pressure_at_mean_sea_level",
        "long_name": "Mean sea level pressure", "units": "Pa"}),
    "tcwv": (("qtot", "sp"), {
        "long_name": "Total column water (from qtot: vapour plus condensate)",
        "units": "kg m**-2"}),
}

# How each is made, for the CF file's conversion_steps.
METHODS = {
    "z500": ("geopotential on model levels integrated up from CAM6's surface "
             "geopotential (PHIS) through the virtual temperature from t and qtot "
             "(credit.interp.geopotential_from_model_vars), then interpolated to "
             "500 hPa in log pressure, extrapolated below the surface as in "
             "Trenberth et al. 1993 (credit.interp.interp_geopotential_to_pressure_levels); "
             "written as z on a 'pressure' dimension"),
    "msl": ("from sp, PHIS and the lowest model level's t taken to the surface "
            "(CAM's T*), by CAM's cpslec method "
            "(credit.interp.mean_sea_level_pressure_simple)"),
    "tcwv": ("sum over the model layers of qtot (negative values, which "
             "CAMulator writes in places, taken as 0) times the layer's pressure "
             "thickness, over g; total water, since qtot includes condensate"),
}

# Model-level models whose output these can be derived from, and the raw
# (flattened) output names each derived variable needs.
MODEL_INPUTS = {
    "CAMulator": {
        "z500": [f"{v}{k}k" for v in ("t", "qtot") for k in range(32)] + ["sp"],
        "msl": ["t31k", "sp"],
        "tcwv": [f"qtot{k}k" for k in range(32)] + ["sp"],
    },
}

# Time steps derived at once: 10 days of 6-hourly steps.
BLOCK_STEPS = 40


def derivable(model):
    """The variables derived for a model, if any."""
    return frozenset(MODEL_INPUTS.get(model, {}))


def inputs_for(model, names):
    """The raw output names the model has to write for the derived names."""
    needed = []
    for name in names:
        needed += MODEL_INPUTS.get(model, {}).get(name, [])
    return list(dict.fromkeys(needed))


def derive(ds, names):
    """{name: DataArray} of the derived variables `names` from a CF dataset
    on model levels (t, qtot on model_level, sp)."""
    from credit.interp import (geopotential_from_model_vars,
                               interp_geopotential_to_pressure_levels,
                               mean_sea_level_pressure_simple)
    from visualization.climateDiagnostics import (
        _hybrid_coefficients, _half_coefficients, surface_geopotential)

    # Model levels are numbered from 1 at the top, so the largest is the
    # lowest; msl needs only that one, the others every level.
    levels = ds[MODEL_LEV_NAME].values
    nlev = int(levels.max())
    if {"z500", "tcwv"} & set(names) and len(levels) != nlev:
        raise ValueError("z500 and tcwv need t and qtot on every model level")
    hyam, hybm, p0 = _hybrid_coefficients(ds, nlev)
    hyam_pa = np.asarray(hyam, np.float64)[:, None, None] * p0
    hybm = np.asarray(hybm, np.float64)[:, None, None]
    hyai_pa, hybi = _half_coefficients(ds, nlev)
    hyai_pa, hybi = hyai_pa[:, None, None], hybi[:, None, None]
    lat, lon = ds["lat"].values, ds["lon"].values
    need_z = "z500" in names
    phis = surface_geopotential(lat, lon)
    p500 = np.array([50000.0])
    # CAM's cpslec: R * lapse rate / g, with CAM's constants.
    alpha = 0.0065 * 287.04 / 9.80616

    def cube(name, steps):
        da = mask_unwritten(ds[name].isel(time=steps))
        dims = ("time", MODEL_LEV_NAME, "lat", "lon") if MODEL_LEV_NAME in da.dims \
            else ("time", "lat", "lon")
        return np.ascontiguousarray(da.transpose(*dims).values, np.float64)

    nt = ds.sizes["time"]
    out = {n: np.full((nt,) + phis.shape, np.nan, np.float32) for n in names}
    for b in range(0, nt, BLOCK_STEPS):
        steps = slice(b, min(b + BLOCK_STEPS, nt))
        ps = cube("sp", steps)
        q = cube("qtot", steps) if {"z500", "tcwv"} & set(names) else None
        temp = cube("t", steps) if {"z500", "msl"} & set(names) else None
        for i in range(ps.shape[0]):
            if not np.isfinite(ps[i]).all():
                continue        # an unwritten step (CESM's 29 February)
            p_half = hyai_pa + hybi * ps[i]
            if need_z:
                p_full = hyam_pa + hybm * ps[i]
                z = geopotential_from_model_vars(phis, ps[i], temp[i], q[i], p_half)
            if "z500" in names:
                out["z500"][b + i] = interp_geopotential_to_pressure_levels(
                    z, p_full, p500, ps[i], phis, temp[i])[0]
            if "msl" in names:
                t_bot = temp[i][-1]
                p_bot = hyam_pa[-1] + hybm[-1] * ps[i]
                t_star = t_bot * (1.0 + alpha * (ps[i] / p_bot - 1.0))
                out["msl"][b + i] = mean_sea_level_pressure_simple(ps[i], t_star, phis)
            if "tcwv" in names:
                # CAMulator's qtot goes slightly negative in places (~2% of
                # points a month into a run); a column can't hold less than
                # no water, so those count as none.
                out["tcwv"][b + i] = (np.maximum(q[i], 0.0)
                                      * np.diff(p_half, axis=0)).sum(0) / GRAVITY

    coords = {"time": ds["time"], "lat": ds["lat"], "lon": ds["lon"]}
    result = {}
    for name in names:
        attrs = dict(DERIVED[name][1])
        if name == "z500":
            da = xr.DataArray(out[name][:, None], dims=("time", PRES_NAME, "lat", "lon"),
                              coords={**coords, PRES_NAME: [500.0]}, attrs=attrs)
            da.attrs["short_name"] = "z"
            result["z"] = da
        else:
            attrs["short_name"] = name
            result[name] = xr.DataArray(out[name], dims=("time", "lat", "lon"),
                                        coords=coords, attrs=attrs)
    return result


def _inputs_from_raw(raw_path):
    """t, qtot and sp from a model's raw (earth2studio) output, laid out as
    in its CF file (time; model_level from 1 at the top), lazily."""
    from cf_convert import _collapse_lead_time, _stack_levels
    from visualization.earth2StudioVars import parse_model_level_groups
    ds = _collapse_lead_time(xr.open_dataset(raw_path, chunks={}))
    groups, _ = parse_model_level_groups(list(ds.data_vars))
    out = {base: _stack_levels(ds, base, groups[base], MODEL_LEV_NAME, "int32")
           for base in ("t", "qtot") if base in groups}
    if "sp" in ds:
        out["sp"] = ds["sp"]
    return xr.Dataset(out)


def add_to_cf(cf_path, names, raw_path=None):
    """Derive `names` and add them to the CF file at cf_path, in place,
    noting how in its conversion_steps. Their inputs are read from the CF
    file, or from the raw output at raw_path when the CF file leaves them
    out (they were saved only to derive from)."""
    import netCDF4

    names = [n for n in names if n in DERIVED]
    needed = sorted({i for n in names for i in DERIVED[n][0]})
    with xr.open_dataset(cf_path) as cf:
        complete = all(v in cf for v in needed) and (
            not {"z500", "tcwv"} & set(names)
            or all(cf[v].sizes.get(MODEL_LEV_NAME) == int(cf[MODEL_LEV_NAME].max())
                   for v in ("t", "qtot") if v in needed))
        if "z500" in names and "z" in cf:
            raise ValueError(f"{cf_path} already has z")
        if complete:
            new = derive(cf, names)
            source = "the variables in this file"
        elif raw_path:
            with _inputs_from_raw(raw_path) as raw:
                missing = [v for v in needed if v not in raw]
                if missing:
                    raise ValueError(f"{raw_path} has no {', '.join(missing)} to derive from")
                new = derive(raw.assign_coords(time=cf["time"]), names)
            source = f"{', '.join(needed)} in {os.path.basename(raw_path)}"
        else:
            raise ValueError(f"{cf_path} lacks {', '.join(needed)} on every level")

    aux = "forecast_reference_time forecast_period"
    with netCDF4.Dataset(cf_path, "a") as nc:
        for name, da in new.items():
            dims = da.dims
            if PRES_NAME in dims and PRES_NAME not in nc.dimensions:
                nc.createDimension(PRES_NAME, da.sizes[PRES_NAME])
                pv = nc.createVariable(PRES_NAME, "f8", (PRES_NAME,))
                pv[:] = da[PRES_NAME].values
                pv.setncatts({"standard_name": "air_pressure", "long_name": "pressure",
                              "units": "hPa", "axis": "Z", "positive": "down"})
            var = nc.createVariable(name, "f4", dims)
            var.setncatts({**da.attrs, "coordinates": aux})
            var[:] = da.values

        steps = nc.getncattr("conversion_steps") if "conversion_steps" in nc.ncattrs() else ""
        n = len([line for line in steps.split("\n") if line.strip()])
        lines = [f"{n + i}. Derived {name} from {source}: {METHODS[name]}."
                 for i, name in enumerate(names, 1)]
        nc.setncattr("conversion_steps", "\n".join(filter(None, [steps] + lines)))
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        history = nc.getncattr("history") if "history" in nc.ncattrs() else ""
        nc.setncattr("history", "\n".join(filter(None, [
            f"{now} InferStudio derivedVars.py: added {', '.join(names)}", history])))
    return list(new)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cf_path")
    parser.add_argument("names", nargs="+", choices=sorted(DERIVED))
    parser.add_argument("--raw", help="the run's raw output, for inputs the CF file lacks")
    args = parser.parse_args(argv)
    print(f"Deriving {', '.join(args.names)}...", flush=True)
    added = add_to_cf(args.cf_path, args.names, args.raw)
    print(f"Added {', '.join(added)} to {args.cf_path}", flush=True)


if __name__ == "__main__":
    main()
