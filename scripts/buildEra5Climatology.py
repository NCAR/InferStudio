#!/usr/bin/env python
"""Build the ERA5 1991-2020 monthly climatology the Statistics tab compares
against (see visualization/era5Climatology.py for what it holds).

Reads ERA5's monthly means from NCAR's RDA copy on Glade (ds633.1), at
0.25 degrees, and averages them onto a 1 degree grid. Each variable is built
by its own worker into <output dir>/parts/<name>.nc, and a variable whose
part already exists is skipped, so an interrupted build picks up where it
stopped. The parts are then merged into the climatology file.

Reading 30 years of five upper-air variables takes about an hour, so run
it as a batch job on Casper rather than on a login node:

    qsub -A <project> -q casper -l select=1:ncpus=8:mem=96GB \\
         -l walltime=04:00:00 -j oe -o build_clim.log -- \\
         <conda env>/bin/python scripts/buildEra5Climatology.py

Options: --workers N (default: the job's CPUs), --only t2m,z (rebuild some),
--output PATH.
"""

import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xarray as xr

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from visualization.era5Climatology import (CLIMATOLOGY_PATH, FIRST_YEAR, LAST_YEAR,
                                           LEVELS, PRESSURE_VARS, SURFACE_VARS)

RDA_MONTHLY = Path("/glade/campaign/collections/rda/data/d633001")

# A 1 degree point averages the 0.25 degree points within half a degree of
# it: the four between, plus half of each one on the edge.
_WEIGHTS = np.array([0.5, 1.0, 1.0, 1.0, 0.5])
_OFFSETS = np.arange(-2, 3)

LAT = np.linspace(90.0, -90.0, 181)
LON = np.arange(360.0)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _coarsen_axis(x, axis, wrap):
    """Every 4th point along `axis`, each the weighted mean of the points
    around it (NaN-aware: SST is missing over land)."""
    x = np.moveaxis(x, axis, -1)
    n = x.shape[-1]
    centres = np.arange(0, n, 4)
    num = np.zeros(x.shape[:-1] + (len(centres),), dtype=np.float64)
    den = np.zeros_like(num)
    for off, w in zip(_OFFSETS, _WEIGHTS):
        j = centres + off
        if wrap:
            wv = np.full(len(centres), w)
            j = j % n
        else:
            wv = np.where((j >= 0) & (j < n), w, 0.0)
            j = np.clip(j, 0, n - 1)
        v = x[..., j]
        finite = np.isfinite(v)
        num += np.where(finite, v, 0.0) * wv
        den += finite * wv
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return np.moveaxis(out.astype(np.float32), -1, axis)


def coarsen(x):
    """(..., 721, 1440) at 0.25 degrees to (..., 181, 360) at 1 degree."""
    x = _coarsen_axis(x, -1, wrap=True)
    return _coarsen_axis(x, -2, wrap=False)


def _source_file(stream, code, year):
    pattern = str(RDA_MONTHLY / stream / str(year) / f"{stream}.{code}.*.nc")
    files = sorted(glob.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one file for {pattern}, found {len(files)}")
    return files[0]


def _read_year(stream, code, sign, year, upper_air):
    """One year's 12 monthly means, coarsened: (12, [13,] 181, 360)."""
    with xr.open_dataset(_source_file(stream, code, year)) as ds:
        name = next(v for v in ds.data_vars if v != "utc_date")
        da = ds[name]
        if upper_air:
            da = da.sel(level=list(LEVELS))
        if da.sizes["time"] != 12:
            raise ValueError(f"{name} {year}: {da.sizes['time']} months, not 12")
        if upper_air:
            # A level at a time keeps the 0.25 degree copy small.
            out = np.stack([coarsen(da.isel(level=k).values) for k in range(len(LEVELS))],
                           axis=1)
        else:
            out = coarsen(da.values)
    return sign * out


def build_variable(args):
    name, (stream, code, sign, long_name, units), upper_air, parts_dir = args
    part = parts_dir / f"{name}.nc"
    if part.exists():
        log(f"{name}: already built")
        return name
    started = time.time()
    years = range(FIRST_YEAR, LAST_YEAR + 1)
    data = np.stack([_read_year(stream, code, sign, y, upper_air) for y in years])
    log(f"{name}: read {len(years)} years in {time.time() - started:.0f} s")

    # data: (year, month, [level,] lat, lon)
    weights = np.cos(np.deg2rad(LAT))[:, None] * np.ones(len(LON))
    finite = np.isfinite(data)
    gm = (np.where(finite, data, 0.0) * weights).sum(axis=(-2, -1)) \
        / (finite * weights).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore"):
        zm = np.nanmean(data, axis=-1)

    dims = ("month",) + (("pressure",) if upper_air else ())
    coords = {"month": np.arange(1, 13), "latitude": LAT, "longitude": LON}
    if upper_air:
        coords["pressure"] = np.array(LEVELS, dtype=float)
    attrs = {"long_name": long_name, "units": units}

    def var(values, extra_dims, what):
        return xr.Variable(dims + extra_dims, values.astype(np.float32),
                           {**attrs, "long_name": f"{long_name}, {what}"})

    with np.errstate(invalid="ignore"):
        ds = xr.Dataset(
            {
                name: var(np.nanmean(data, axis=0), ("latitude", "longitude"),
                          "monthly mean"),
                f"{name}_std": var(np.nanstd(data, axis=0, ddof=1),
                                   ("latitude", "longitude"),
                                   "year-to-year std of the monthly mean"),
                f"{name}_gm": var(gm.mean(axis=0), (), "area-weighted global mean"),
                f"{name}_gm_std": var(gm.std(axis=0, ddof=1), (),
                                      "year-to-year std of the global mean"),
                f"{name}_zm": var(np.nanmean(zm, axis=0), ("latitude",), "zonal mean"),
                f"{name}_zm_std": var(np.nanstd(zm, axis=0, ddof=1), ("latitude",),
                                      "year-to-year std of the zonal mean"),
            },
            coords=coords,
        )
    tmp = part.with_name(f".{part.name}.tmp")
    ds.to_netcdf(tmp)
    os.replace(tmp, part)
    log(f"{name}: done in {time.time() - started:.0f} s")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=CLIMATOLOGY_PATH)
    parser.add_argument("--workers", type=int,
                        default=len(os.sched_getaffinity(0)))
    parser.add_argument("--only", help="comma-separated variables to rebuild")
    args = parser.parse_args()

    parts_dir = args.output.parent / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(n, spec, False, parts_dir) for n, spec in SURFACE_VARS.items()]
    jobs += [(n, spec, True, parts_dir) for n, spec in PRESSURE_VARS.items()]
    if args.only:
        only = set(args.only.split(","))
        for name in only:
            (parts_dir / f"{name}.nc").unlink(missing_ok=True)
        jobs = [j for j in jobs if j[0] in only]
    # Upper-air variables first: they take longest.
    jobs.sort(key=lambda j: not j[2])

    log(f"building {len(jobs)} variables with {args.workers} workers into {parts_dir}")
    with Pool(min(args.workers, len(jobs))) as pool:
        for name in pool.imap_unordered(build_variable, jobs):
            pass

    names = list(SURFACE_VARS) + list(PRESSURE_VARS)
    merged = xr.merge([xr.open_dataset(parts_dir / f"{n}.nc") for n in names])
    merged.attrs = {
        "title": f"ERA5 monthly climatology, {FIRST_YEAR}-{LAST_YEAR}, 1 degree",
        "source": "ERA5 monthly averaged reanalysis (NCAR RDA ds633.1), 0.25 degree, "
                  "averaged onto a 1 degree grid",
        "period": f"{FIRST_YEAR}-{LAST_YEAR}",
        "history": f"{time.strftime('%Y-%m-%d')}: scripts/buildEra5Climatology.py (InferStudio)",
        "comment": "mtuwlwrf is outgoing longwave radiation, the negative of ERA5's mtnlwrf.",
    }
    encoding = {v: {"zlib": True, "complevel": 4} for v in merged.data_vars}
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    merged.to_netcdf(tmp, encoding=encoding)
    os.replace(tmp, args.output)
    log(f"wrote {args.output}")


if __name__ == "__main__":
    main()
