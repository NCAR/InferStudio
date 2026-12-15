# Climate diagnostics

The **Climate Diagnostics** sub-tab of the Analysis tab looks at a run's
climate rather than its day-to-day weather: means over months and seasons, how
they vary with latitude and height, and how the models differ. Forecast scores
against an analysis (the Basic and credit-verify sub-tabs) don't apply to a
free-running climate model, whose weather soon parts from the real
atmosphere's.

To compare a run with observations instead, use the **Climate vs ERA5**
sub-tab beside it (see {doc}`statistics`).

It works on the variable picked in the sidebar, for every model in the suite
that has it, and has two parts:

- **Climate diagnostics**, computed in the app with
  [xcdat](https://xcdat.readthedocs.io/) and
  [miles-credit](https://github.com/NCAR/miles-credit)'s vertical
  interpolation.
- **ADF report**, the CAM team's
  [AMWG Diagnostics Framework](https://github.com/NCAR/ADF), run as a batch job
  on Casper.

## Climate diagnostics

Click **Compute**. This reads each model's whole run, which takes about two
minutes per year of a 3D variable, and reduces it to:

- monthly means of daily means;
- the number of days with data in each month;
- a daily, area-weighted global mean.

The results are saved in each model's folder, under
`stats/climate_diagnostics/`. After that they appear as soon as the variable is
picked, in this session or a later one. They are recomputed if the model is rerun into the same folder.

The plots:

- **Global mean**: daily (thin lines) and monthly (markers), for each model.
- **Maps** of the mean over the chosen **Period**: the whole run, a season
  (DJF, MAM, JJA or SON, across all years), a calendar year, or a single month
  when the run is two years or shorter. Each month is weighted by its days
  with data, so a period mean is the mean over those days.
- **Differences** from the model chosen under **Difference from** (CESM2-LE by
  default, when the suite has it), with their area-weighted mean and RMS.
- **Zonal means**: a profile for a surface variable, or a latitude-pressure
  section for a 3D one, again with differences from the reference model.

**Levels.** CAMulator and CESM2-LE write their 32 hybrid sigma-pressure model
levels. Each time step is put on 17 pressure levels, from 1000 to 10 hPa,
with miles-credit's own routines (`credit.interp`, the ones CREDIT's rollout
uses), linear in log pressure with that step's surface pressure, and then
averaged into daily means. Points below the surface are left blank rather
than extrapolated, so 1000 hPa has gaps over high ground. A 3D variable
therefore needs surface pressure (SP) in the run.

**Geopotential (z).** CAMulator doesn't output geopotential, so for a run on
model levels it's derived the way CREDIT does: integrated up from CAM's
surface geopotential through each step's virtual temperature (from t, qtot
and sp), then put on pressure levels. Pick **z** in the sidebar to see it; it
needs t, qtot and SP in the run. The sidebar lists z only when some model in
the suite outputs it (CESM2-LE does). CESM2-LE gets the derived z on every
level, in place of its Z500 alone, and it matches that Z500 to about 3 m RMS.
CESM2-LE's qtot is water vapour only, while CAMulator's is total water. Output already on pressure levels, from the weather
models, is used as it is. **Level** picks the level for the global mean and
the maps.

**Grids.** Global means use xcdat's area weights. Before a difference is
taken, a model on a different grid is put on the reference model's grid with
xcdat's conservative `regrid2` regridder. DLESyM's 1° grid is regridded to
CAM's 0.9°×1.25° this way.

:::{note}
CESM2-LE is a free-running simulation, so it has its own weather. Over a month
or a season, a difference from it is mostly that weather. Over a year or more,
it shows how the climates differ.
:::

## ADF report

The ADF section submits a CPU job to Casper, charged to the session's project.
The job runs two steps:

1. **Conversion.** The model's output is rewritten as CAM monthly time series,
   one file per variable, the format ADF reads. CAMulator's names map back to
   CAM's, for example `t` to `T`, `t2m` to `TREFHT` and `mtuwlwrf` to `FLUT`.
   The surface stresses are flipped back to CAM's sign. CAMulator's total water
   (`qtot`) is compared as `Q`, which is vapour only in CAM.
2. **ADF** compares the model's monthly climatology with the **Baseline**. The
   output includes lat/lon maps, vector maps, zonal and meridional means, polar
   maps, a Taylor diagram and a table of global means, collected into a website.

The baseline is one of:

- **CESM2-LE**: the member's own monthly output on GDEX for the same years.
  This is the suite's CESM2-LE member if it has one, otherwise 1011.001. If the
  run is outside 1850–2014, the same number of years ending in 2014 is used.
- **Observations and reanalyses**: ADF's standard set, from
  `/glade/campaign/cgd/amp/amwg/ADF_obs`.

ADF builds monthly climatologies, so the run must cover **at least one full
calendar year** (January to December). Only full years are used.

The variables are whichever of `T`, `U`, `V`, `Q`, `PS`, `TREFHT`, `TS`, `FLUT`,
`CLDHGH`, `CLDMED`, `CLDLOW`, `SHFLX`, `LHFLX`, `TAUX`, `TAUY` and `U10` the run
has. 3D fields need `PS` as well. Precipitation and evaporation are left out,
because their units in CAMulator's output aren't settled.

Everything goes in the suite's `ADF/<model>_vs_<baseline>/` folder:

```
job.sh, pbs.out           the batch script and its output
convert.log, adf.log      each step's log
config.yaml               the ADF configuration, to rerun ADF by hand
ts/, ts_baseline/         the converted time series; links to the baseline's
climo/, regrid/           ADF's working files
plots/                    figures, tables and the website
```

While the job is queued or running, the panel checks on it every 30 seconds
and shows the end of its log. **Cancel Job** stops it. You can leave the page
and come back. When the job finishes, a **Figure** menu shows ADF's figures,
the global-mean table appears below it, and the panel gives the path of the
website's `index.html`, which you can open from the OnDemand file browser.

### Where ADF comes from

ADF is a clone of [NCAR/ADF](https://github.com/NCAR/ADF) at
`/glade/work/pearse/ADF`. It runs in NCAR's `npl-2026b` conda environment, with
NCO loaded for `ncrcat`. Two environment variables override these defaults:
`INFERSTUDIO_ADF_DIR` and `INFERSTUDIO_ADF_ENV`.
