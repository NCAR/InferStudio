"""Run the AMWG Diagnostics Framework (ADF) on a climate run, as a batch job.

ADF (https://github.com/NCAR/ADF) is the CAM team's standard evaluation: it
compares a run's climatology with a baseline (another CAM run, or
observations and reanalyses) and writes maps, zonal and meridional means,
polar maps, a Taylor diagram, a table of global means and a website linking
them. It only reads CAM output, so the job first rewrites InferStudio's
6-hourly output as CAM monthly time series:

    <suite>/ADF/<model>_vs_<baseline>/
        job.sh, pbs.out         the batch script and its output
        job_id, exit            the PBS job id; the job's exit status
        convert.json            what to convert (written by the app)
        convert.log, adf.log    each step's output
        config.yaml             the ADF configuration
        ts/                     the run as CAM monthly time series
        ts_baseline/            links to the baseline's (CESM2-LE on GDEX)
        climo/, regrid/         ADF's working files
        plots/                  ADF's figures, tables and website

The conversion runs in InferStudio's own conda environment; ADF runs in
NCAR's npl environment, which has everything it needs, plus NCO.

ADF builds monthly climatologies, so the run must cover at least one full
calendar year; only full years are used.
"""

import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ADF_DIR = Path(os.environ.get("INFERSTUDIO_ADF_DIR", "/glade/work/pearse/ADF"))
ADF_CONDA_ENV = os.environ.get("INFERSTUDIO_ADF_ENV", "npl-2026b")
ADF_OBS_DIR = "/glade/campaign/cgd/amp/amwg/ADF_obs"
ADF_SUBDIR = "ADF"
APP_DIR = Path(__file__).resolve().parent.parent

# CESM2-LE's monthly time series on GDEX, one directory per variable.
CESM2LE_MONTHLY_DIR = "/gdex/data/d651056/CESM2-LE/atm/proc/tseries/month_1"
CESM2LE_CASE = "b.e21.BHISTsmbb.f09_g17.LE2-{member}"
CESM2LE_DEFAULT_MEMBER = "1011.001"
CESM2LE_YEARS = (1850, 2014)

QUEUE = "casper@casper-pbs"
SELECT = "select=1:ncpus=8:mem=32GB"
NUM_PROCS = 8

# InferStudio output name -> (CAM name, factor, CAM units, long name).
# CAMulator was trained on these CAM fields (see earth2studio's CAMulator
# lexicon), so converting back is a rename, except that earth2studio flips
# the sign of the surface stresses (CAM's TAUX/TAUY are the stress on the
# atmosphere; iews/inss the stress on the surface). Its qtot is total water
# where CAM's Q is vapour only; cloud water is a small part of it, so it's
# compared as Q. Precipitation (tp06) and evaporation (e06) are left out:
# their units in CAMulator's output aren't settled.
CAM_VARS = {
    "t":        ("T", 1.0, "K", "Temperature"),
    "u":        ("U", 1.0, "m/s", "Zonal wind"),
    "v":        ("V", 1.0, "m/s", "Meridional wind"),
    "qtot":     ("Q", 1.0, "kg/kg", "Specific humidity (CAMulator: total water)"),
    "sp":       ("PS", 1.0, "Pa", "Surface pressure"),
    "t2m":      ("TREFHT", 1.0, "K", "Reference height temperature"),
    "skt":      ("TS", 1.0, "K", "Surface temperature (radiative)"),
    "mtuwlwrf": ("FLUT", 1.0, "W/m2", "Upwelling longwave flux at top of model"),
    "hcc":      ("CLDHGH", 1.0, "fraction", "Vertically-integrated high cloud"),
    "mcc":      ("CLDMED", 1.0, "fraction", "Vertically-integrated mid-level cloud"),
    "lcc":      ("CLDLOW", 1.0, "fraction", "Vertically-integrated low cloud"),
    "msshf":    ("SHFLX", 1.0, "W/m2", "Surface sensible heat flux"),
    "mslhf":    ("LHFLX", 1.0, "W/m2", "Surface latent heat flux"),
    "iews":     ("TAUX", -1.0, "N/m2", "Zonal surface stress"),
    "inss":     ("TAUY", -1.0, "N/m2", "Meridional surface stress"),
    "ws10m":    ("U10", 1.0, "m/s", "10m wind speed"),
}
THREE_D = {"t", "u", "v", "qtot"}

PLOTTING_SCRIPTS = ["global_latlon_map", "global_latlon_vect_map", "zonal_mean",
                    "meridional_mean", "polar_map", "cam_taylor_diagram"]

BASELINES = {
    "cesm2le": "CESM2-LE (its monthly output on GDEX)",
    "obs": "Observations and reanalyses (ADF_obs)",
}


# ---------------------------------------------------------------------- #
#  What can be run                                                         #
# ---------------------------------------------------------------------- #

def adf_variables(model_meta):
    """{InferStudio name: CAM name} for the variables in a model's scan
    (app_layout.scan_single_dataset) that ADF can use. 3D fields need
    surface pressure to be put on pressure levels, so they count only
    with sp."""
    names = set(model_meta.get("vars2d", [])) | set(model_meta.get("vars3d", []))
    out = {}
    for name in sorted(names):
        if name not in CAM_VARS:
            continue
        if name in THREE_D and ("sp" not in names
                                or model_meta.get("level_dims", {}).get(name) != "model_level"):
            continue
        out[name] = CAM_VARS[name][0]
    return out


def _parse_time(text):
    return datetime.fromisoformat(str(text)[:19])


def full_years(model_meta):
    """The calendar years the run covers completely (its first step at or
    before 00Z on 1 January, its last at or after 18Z on 31 December)."""
    try:
        start, end = _parse_time(model_meta["stime"]), _parse_time(model_meta["etime"])
    except (KeyError, ValueError):
        return []
    years = []
    for y in range(start.year, end.year + 1):
        if start <= datetime(y, 1, 1) and end >= datetime(y, 12, 31, 18):
            years.append(y)
    return years


def baseline_years(years):
    """CESM2-LE years to compare with: the same years if its historical runs
    have them, else as many years ending in 2014."""
    lo, hi = CESM2LE_YEARS
    first, last = years[0], years[-1]
    if lo <= first and last <= hi:
        return first, last
    n = last - first
    return hi - n, hi


def cesm2le_member(suite_dir):
    """The member of the suite's own CESM2-LE run, if it has one, read from
    its output's model_version attribute; else the default member."""
    files = sorted(glob.glob(str(Path(suite_dir) / "CESM2-LE" / "*_cf.nc")))
    if files:
        try:
            import netCDF4
            with netCDF4.Dataset(files[0]) as nc:
                m = re.search(r"member (\d{4}\.\d{3})", getattr(nc, "model_version", ""))
            if m:
                return m.group(1)
        except Exception:
            pass
    return CESM2LE_DEFAULT_MEMBER


def safe_name(text):
    """A name safe in file names and URLs: ADF's website links use them."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


# ---------------------------------------------------------------------- #
#  A job                                                                   #
# ---------------------------------------------------------------------- #

class AdfJob:
    """The files of one ADF job: model `model` of the suite at `suite_dir`
    against `baseline` (a key of BASELINES)."""

    def __init__(self, suite_dir, model, baseline):
        self.suite_dir = Path(suite_dir)
        self.model = model
        self.baseline = baseline
        self.dir = self.suite_dir / ADF_SUBDIR / safe_name(f"{model}_vs_{baseline}")
        self.case = safe_name(f"{model}_{self.suite_dir.name}")

    # --- state --- #

    def _read(self, name):
        try:
            return (self.dir / name).read_text().strip()
        except OSError:
            return None

    @property
    def job_id(self):
        return self._read("job_id")

    @property
    def exit_status(self):
        text = self._read("exit")
        try:
            return int(text) if text is not None else None
        except ValueError:
            return None

    def submitted_at(self):
        try:
            return (self.dir / "job_id").stat().st_mtime
        except OSError:
            return None

    def log_tail(self, n=15):
        """The last lines of whichever step's log was written last."""
        logs = [self.dir / f for f in ("adf.log", "convert.log", "pbs.out")]
        logs = [p for p in logs if p.exists()]
        if not logs:
            return ""
        latest = max(logs, key=lambda p: p.stat().st_mtime)
        try:
            lines = latest.read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(lines[-n:])

    def queue_state(self):
        """PBS's state letter for the job (Q, R, E, F, ...), or None if PBS
        doesn't know it."""
        if not self.job_id:
            return None
        try:
            result = subprocess.run([_pbs("qstat"), "-x", "-f", self.job_id],
                                    capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return "?"
        if result.returncode != 0:
            return None
        m = re.search(r"^\s*job_state = (\S+)", result.stdout, re.M)
        return m.group(1) if m else "?"

    def status(self):
        """"none" (never run), "queued", "running", "done" or "failed"."""
        if not self.job_id:
            return "none"
        code = self.exit_status
        if code is not None:
            return "done" if code == 0 and self.website() else "failed"
        state = self.queue_state()
        if state == "Q" or state == "H":
            return "queued"
        if state in ("R", "E", "B"):
            return "running"
        # PBS has forgotten it, or it finished without writing an exit
        # status (killed at its wall time).
        return "failed" if state in (None, "F") else "running"

    def cancel(self):
        """qdel the job. Returns qdel's error message, or None."""
        if not self.job_id:
            return None
        try:
            result = subprocess.run([_pbs("qdel"), self.job_id],
                                    capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            return str(e)
        if result.returncode != 0:
            return (result.stderr or result.stdout).strip()
        (self.dir / "exit").write_text("130\n")
        return None

    # --- results --- #

    def plots_dir(self):
        return self.dir / "plots"

    def website(self):
        """ADF's website index, once it exists."""
        found = sorted(self.plots_dir().glob("**/website/index.html"))
        return found[0] if found else None

    def figures(self):
        """{label: path} of the PNG figures ADF wrote, the website's copies
        left out."""
        out = {}
        for p in sorted(self.plots_dir().glob("**/*.png")):
            if "website" in p.parts:
                continue
            out[p.stem.replace("_", " ")] = p
        return out

    def tables(self):
        """The CSV tables ADF wrote (global means, per case and compared)."""
        return sorted(p for p in self.plots_dir().glob("**/amwg_table_*.csv")
                      if "website" not in p.parts)

    # --- writing and submitting --- #

    def write(self, model_meta, account, member=None):
        """Write the conversion request, ADF config and batch script for the
        model whose scan is `model_meta`. Returns the batch script's path.
        Raises ValueError if the run can't be used."""
        variables = adf_variables(model_meta)
        if not variables:
            raise ValueError(f"{self.model} has none of the variables ADF compares.")
        years = full_years(model_meta)
        if not years:
            raise ValueError("ADF builds monthly climatologies, so it needs at least "
                             "one full calendar year (January to December).")
        if self.baseline == "cesm2le":
            member = member or cesm2le_member(self.suite_dir)
            base_case = CESM2LE_CASE.format(member=member)
            base_years = baseline_years(years)
        else:
            base_case, base_years = None, None

        self.dir.mkdir(parents=True, exist_ok=True)
        for name in ("exit", "job_id"):
            (self.dir / name).unlink(missing_ok=True)

        request = {
            "model_dir": model_meta["path"],
            "case": self.case,
            "years": [years[0], years[-1]],
            "variables": variables,
            "ts_dir": str(self.dir / "ts"),
            "baseline": None if base_case is None else {
                "case": base_case,
                "years": list(base_years),
                "cam_names": sorted(set(variables.values())),
                "ts_dir": str(self.dir / "ts_baseline"),
            },
        }
        (self.dir / "convert.json").write_text(json.dumps(request, indent=2))
        self._write_config(request, model_meta)
        return self._write_script(account, len(years))

    def _write_config(self, request, model_meta):
        import yaml
        user = os.environ.get("USER", "inferstudio")
        cam_names = sorted(set(request["variables"].values()))
        # PS first: ADF regrids it before the 3D fields that need it.
        if "PS" in cam_names:
            cam_names.remove("PS")
            cam_names.insert(0, "PS")
        sy, ey = request["years"]
        config = {
            "user": user,
            "diag_basic_info": {
                "compare_obs": request["baseline"] is None,
                "create_html": True,
                "obs_data_loc": ADF_OBS_DIR,
                "cam_regrid_loc": str(self.dir / "regrid"),
                "cam_overwrite_regrid": True,
                "cam_diag_plot_loc": str(self.plots_dir()),
                "plot_press_levels": [200, 500, 850],
                "central_longitude": 180,
                "num_procs": NUM_PROCS,
                "redo_plot": True,
            },
            "diag_cam_climo": {
                "calc_cam_climo": True,
                "cam_overwrite_climo": True,
                "cam_case_name": self.case,
                "case_nickname": self.model,
                "hist_str": "cam.h0",
                "cam_climo_loc": str(self.dir / "climo"),
                "start_year": sy,
                "end_year": ey,
                "cam_ts_done": True,
                "cam_ts_save": True,
                "cam_overwrite_ts": False,
                "cam_ts_loc": request["ts_dir"],
            },
            "time_averaging_scripts": ["create_climo_files"],
            "regridding_scripts": ["regrid_and_vert_interp"],
            "analysis_scripts": ["amwg_table"],
            "plotting_scripts": PLOTTING_SCRIPTS,
            "diag_var_list": cam_names,
        }
        base = request["baseline"]
        if base is not None:
            bsy, bey = base["years"]
            config["diag_cam_baseline_climo"] = {
                "calc_cam_climo": True,
                "cam_overwrite_climo": True,
                "cam_case_name": base["case"],
                "case_nickname": f"CESM2-LE {base['case'].rsplit('-', 1)[-1]}",
                "hist_str": "cam.h0",
                "cam_climo_loc": str(self.dir / "climo_baseline"),
                "start_year": bsy,
                "end_year": bey,
                "cam_ts_done": True,
                "cam_ts_save": True,
                "cam_overwrite_ts": False,
                "cam_ts_loc": base["ts_dir"],
            }
        with open(self.dir / "config.yaml", "w") as f:
            f.write(f"# Written by InferStudio for {self.model} in "
                    f"{self.suite_dir.name}, {datetime.now():%Y-%m-%d %H:%M}.\n")
            yaml.safe_dump(config, f, sort_keys=False)

    def _write_script(self, account, n_years):
        d = shlex.quote(str(self.dir))
        hours = min(24, 2 + n_years)
        from inference.pbsJob import conda_env
        python = shlex.quote(os.path.join(conda_env(), "bin", "python"))
        lines = [
            "#!/bin/bash -l",
            f"#PBS -N InferStudio-ADF-{safe_name(self.model)[:30]}",
            f"#PBS -A {account}",
            f"#PBS -q {QUEUE}",
            f"#PBS -l {SELECT}",
            f"#PBS -l walltime={hours:02d}:00:00",
            "#PBS -j oe",
            f"#PBS -o {self.dir / 'pbs.out'}",
            "",
            f"JOB_DIR={d}",
            'echo "InferStudio ADF job $PBS_JOBID on $(hostname)"',
            "export PYTHONUNBUFFERED=1",
            "",
            "# 1. The run as CAM monthly time series, in InferStudio's environment.",
            f"cd {shlex.quote(str(APP_DIR))}",
            f'{python} -m visualization.adfJob convert "$JOB_DIR/convert.json" '
            '> "$JOB_DIR/convert.log" 2>&1',
            "status=$?",
            'if [ $status -ne 0 ]; then echo $status > "$JOB_DIR/exit"; exit $status; fi',
            "",
            "# 2. ADF, in NCAR's npl environment, which has its dependencies; NCO",
            "#    for ncrcat.",
            "module load conda nco",
            'eval "$(conda shell.bash hook)"',
            f"conda activate {shlex.quote(ADF_CONDA_ENV)}",
            f"cd {shlex.quote(str(ADF_DIR))}",
            './run_adf_diag "$JOB_DIR/config.yaml" > "$JOB_DIR/adf.log" 2>&1',
            "status=$?",
            'echo $status > "$JOB_DIR/exit"',
            "exit $status",
            "",
        ]
        script = self.dir / "job.sh"
        script.write_text("\n".join(lines))
        return script

    def submit(self, script):
        """qsub the script; returns the job id. Raises RuntimeError with
        qsub's message on failure."""
        try:
            result = subprocess.run([_pbs("qsub"), str(script)], capture_output=True,
                                    text=True, timeout=120, cwd=self.dir)
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"qsub failed: {e}") from e
        if result.returncode != 0:
            raise RuntimeError("qsub failed: " + (result.stderr or result.stdout).strip())
        job_id = result.stdout.strip()
        (self.dir / "job_id").write_text(job_id + "\n")
        return job_id


def _pbs(cmd):
    path = os.path.join("/opt/pbs/bin", cmd)
    return path if os.path.exists(path) else cmd


def adf_available():
    """Why ADF can't be run from here, or None if it can."""
    if not (ADF_DIR / "run_adf_diag").exists():
        return f"ADF isn't installed at {ADF_DIR}."
    return None


# ---------------------------------------------------------------------- #
#  Conversion (runs in the batch job)                                      #
# ---------------------------------------------------------------------- #

def convert(request):
    """Write the run as CAM monthly time series, one file per variable,
    <case>.cam.h0.<VAR>.<YYYY>01-<YYYY>12.nc, and link the baseline's
    files. Months with under 90% of their steps are an error: ADF would
    average them as if complete."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    sys.path.insert(0, str(APP_DIR))
    from dimensions import resolve_nc_glob, mask_unwritten, MODEL_LEV_NAME
    from visualization.climateDiagnostics import CAM6_HYAM, CAM6_HYBM, CAM6_P0

    sy, ey = request["years"]
    ts_dir = Path(request["ts_dir"])
    ts_dir.mkdir(parents=True, exist_ok=True)
    case = request["case"]

    ds = xr.open_mfdataset(resolve_nc_glob(request["model_dir"]), engine="netcdf4",
                           data_vars="all", chunks={"time": 40})
    lat = "lat" if "lat" in ds.dims else "latitude"
    lon = "lon" if "lon" in ds.dims else "longitude"
    ds = ds.sel(time=slice(f"{sy}-01-01", f"{ey}-12-31T23:59"))
    step_hours = float(np.median(np.diff(ds["time"].values)) / np.timedelta64(1, "h"))

    months = pd.date_range(f"{sy}-01-01", f"{ey + 1}-01-01", freq="MS")
    bounds = np.stack([months[:-1].values, months[1:].values], axis=1)
    mid = months[:-1] + (months[1:] - months[:-1]) / 2

    lev = (CAM6_HYAM * CAM6_P0 + CAM6_HYBM * 100000.0) / 100.0
    stamp = f"{sy:04d}01-{ey:04d}12"

    for name, cam in request["variables"].items():
        _, factor, units, long_name = CAM_VARS[name]
        print(f"{name} -> {cam}", flush=True)
        da = mask_unwritten(ds[name]) * factor
        counts = da.isel({d: 0 for d in da.dims if d != "time"}).notnull() \
            .resample(time="1MS").sum().compute()
        expected = np.array([(b - a) / np.timedelta64(1, "h") / step_hours
                             for a, b in bounds])
        short = [(str(t)[:7], int(c), int(e)) for t, c, e in
                 zip(counts["time"].values, counts.values, expected) if c < 0.9 * e]
        if short:
            raise RuntimeError(f"{name}: incomplete months {short}")
        monthly = da.resample(time="1MS").mean().compute()
        if monthly.sizes["time"] != len(mid):
            raise RuntimeError(f"{name}: {monthly.sizes['time']} months, expected {len(mid)}")
        monthly = monthly.drop_vars([c for c in monthly.coords if c not in monthly.dims])
        monthly = monthly.rename({lat: "lat", lon: "lon"}).sortby("lat")
        if MODEL_LEV_NAME in monthly.dims:
            monthly = monthly.rename({MODEL_LEV_NAME: "lev"}).assign_coords(lev=lev)
            monthly = monthly.transpose("time", "lev", "lat", "lon")
        else:
            monthly = monthly.transpose("time", "lat", "lon")
        monthly = monthly.assign_coords(time=mid.values).astype(np.float32)
        monthly.attrs = {"units": units, "long_name": long_name,
                         "inferstudio_source": name}
        out = xr.Dataset({cam: monthly})
        out["time"].attrs["bounds"] = "time_bnds"
        out["time_bnds"] = (("time", "nbnd"), bounds)
        out["lat"].attrs.update(units="degrees_north", long_name="latitude")
        out["lon"].attrs.update(units="degrees_east", long_name="longitude")
        if "lev" in out.dims:
            out["lev"].attrs.update(
                long_name="hybrid level at midpoints (1000*(A+B))", units="hPa",
                positive="down", standard_name="atmosphere_hybrid_sigma_pressure_coordinate",
                formula_terms="a: hyam b: hybm p0: P0 ps: PS")
            out["hyam"] = ("lev", CAM6_HYAM, {"long_name": "hybrid A coefficient at layer midpoints"})
            out["hybm"] = ("lev", CAM6_HYBM, {"long_name": "hybrid B coefficient at layer midpoints"})
            out["P0"] = ((), CAM6_P0, {"long_name": "reference pressure", "units": "Pa"})
        out.attrs = {
            "case": case,
            "source": f"InferStudio output {request['model_dir']}, monthly means of "
                      f"{step_hours:g}-hourly steps",
        }
        # No fill values on anything but the field itself, as in CAM's files.
        enc = {v: {"_FillValue": None} for v in out.variables if v != cam}
        time_enc = {"units": "days since 1850-01-01", "calendar": "standard",
                    "dtype": "float64", "_FillValue": None}
        enc.update({"time": time_enc, "time_bnds": dict(time_enc),
                    cam: {"zlib": True, "complevel": 1}})
        path = ts_dir / f"{case}.cam.h0.{cam}.{stamp}.nc"
        tmp = path.with_name(f".{path.name}.tmp")
        out.to_netcdf(tmp, encoding=enc)
        os.replace(tmp, path)
        print(f"  wrote {path}", flush=True)

    base = request.get("baseline")
    if base:
        link_cesm2le(base)
    print("Conversion finished.", flush=True)


def link_cesm2le(base):
    """Link the CESM2-LE member's monthly files covering the baseline years
    into one directory, as ADF wants its time series."""
    ts_dir = Path(base["ts_dir"])
    ts_dir.mkdir(parents=True, exist_ok=True)
    bsy, bey = base["years"]
    for cam in base["cam_names"]:
        found = False
        for path in sorted(glob.glob(f"{CESM2LE_MONTHLY_DIR}/{cam}/{base['case']}.cam.h0.{cam}.*.nc")):
            m = re.search(r"\.(\d{4})\d{2}-(\d{4})\d{2}\.nc$", path)
            if not m or int(m.group(2)) < bsy or int(m.group(1)) > bey:
                continue
            link = ts_dir / Path(path).name
            if not link.exists():
                link.symlink_to(path)
            found = True
        print(f"baseline {cam}: {'linked' if found else 'NOT FOUND'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convert", help="write a run as CAM monthly time series")
    p.add_argument("request", help="the job's convert.json")
    args = parser.parse_args(argv)
    if args.command == "convert":
        with open(args.request) as f:
            convert(json.load(f))


if __name__ == "__main__":
    main()
