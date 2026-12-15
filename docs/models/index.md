# Supported models

InferStudio wires up two families of AI models, plus physical (NWP) models
fetched for comparison. They differ in more than provenance:
they use different Python stacks, different output conventions, and different
runner classes inside the application.

## Earth2Studio models

[Earth2Studio](https://nvidia.modulus.github.io/earth2studio/) is NVIDIA's
inference framework for AI weather and climate models. InferStudio drives it
through a generated script that calls `earth2studio.run.deterministic()` (or the
ensemble equivalent) with an explicit data source.

:::{list-table}
:header-rows: 1
:widths: 16 24 60

* - Model
  - Backend
  - Notes
* - **Pangu-Weather**
  - ONNX Runtime
  - Requires a GPU-enabled ONNX Runtime build. Pinned to `onnxruntime-gpu==1.21.0`
    in its environment.
* - **AIFS**
  - PyTorch
  - ECMWF's AI forecasting system. Needs `flash_attn` compiled from source.
* - **Aurora**
  - PyTorch
  - Microsoft's foundation model.
* - **SFNO**
  - PyTorch + `makani`
  - Spherical Fourier Neural Operator. The heaviest environment to build:
    `makani` from GitHub, `warp-lang`, `nvidia-physicsnemo`, and
    `torch-harmonics` compiled from source with `--no-build-isolation --no-deps`.
* - **FourCastNet 3**
  - PyTorch + `makani`
  - Requires a specific matched pair of `makani` and `torch-harmonics` commits.
    See {doc}`environments`.
:::

All of these write **flattened** output: level and variable are combined into a
single name (`u850`, `t500`, `z500`), and the file carries a `lead_time`
dimension.

:::{note}
The model roster tracks what has actually been built and validated on Casper, not
everything Earth2Studio supports upstream. Availability of a new upstream model
is a matter of building its environment — see {doc}`adding-a-model`.
:::

## Climate models

The Inference tab's **Climate** sub-tab runs climate emulators for months to
years, 6-hourly, from 00Z on the 1st of a month. Its start-date picker only
offers months that every selected model can start from.

:::{list-table}
:header-rows: 1
:widths: 18 30 52

* - Model
  - Starts from
  - Notes
* - **CAMulator**
  - CAM states shipped with it: 1 January or 1 July, 1980-2014
  - NSF NCAR's CAM6 emulator, 1 degree, 32 model levels. Cyclic or transient
    (1980-2014) forcing. MSL, Z500 and TCWV are derived after the run (see
    below).
* - **DLESyM v0** (`DLESyMv0_ISCCP_ERA5`)
  - ERA5 (ARCO), any month from February 1940 to December 2022
  - University of Washington's coupled atmosphere-ocean model on a HEALPix
    grid of about 1 degree. No 3D fields or surface pressure. Each step is 4
    days, so it runs through earth2studio's iterator rather than
    `deterministic()`; the ocean's SST is valid every 48 hours and is held at
    its last value in between. Its 0.25 degree output is interpolated from
    the HEALPix grid, so it's saved every 4th point, on a 1 degree grid.
* - **ACE2-ERA5** (`ACE2ERA5`)
  - ERA5 states shipped with it: any month of 1940, 1950, 1979, 2001 or 2020
  - Ai2's climate emulator, 1 degree, 8 model layers, forced by ERA5's SST,
    sea ice and CO2 (1940-2022), so a run must end by 31 December 2022. Its
    initial states and forcing are kept in the shared model cache
    (`inference/ace2Data.py`). No Z500 (it has geopotential height) or T850;
    10 m wind is saved as u10m and v10m.
* - **cBottle Video** (`CBottleVideo`)
  - Nothing: runs unconditioned, any month 1940-2022
  - NVIDIA's video diffusion model on a HEALPix grid of about 1 degree,
    driven by the AMIP SST shipped with it (to December 2022), so a run must
    end by 10 December 2022. Generative, so a run is one plausible climate for
    its dates, not a forecast. U, V, T and Z on 8 pressure levels; msl, not
    sp; no humidity on levels. Saved on a 1 degree grid, like DLESyM.
:::

A variable some of the selected models don't have can still be chosen: its
button turns orange, and its tooltip names the models that lack it. Those
models leave it out of their output, with a warning in their logs, so it can't
be compared with them. A variable none of the selected models have is disabled.

## MILES-CREDIT models

[MILES-CREDIT](https://github.com/NCAR/miles-credit) is NCAR's own AI
weather-modelling framework.

**WXFormer** is the model exposed through InferStudio, run through
MILES-CREDIT's gen2 realtime pipeline (`MilesCreditGen2Runner`; the Weather
tab's WXFormer (gen 2), output directory `WXFormerGen2`). It starts from a GFS
analysis it fetches itself. WXFormer (gen 1), the original pipeline
(`MilesCreditRunner`), is shown but disabled: its output can't be shown.
It saves one ERA5-style file per lead time, which InferStudio gathers into one
file in the other weather models' layout when the run ends (see
{doc}`../reference/output-formats`): wind, temperature, humidity and
geopotential at 500, 700 and 850 hPa, and SP, MSL and t2m. It doesn't save its
initial state, so its first time step is empty.

## Physical models

**GFS**, NOAA's operational Global Forecast System, is the physics-based
reference. It isn't run: `ForecastSourceRunner` downloads GFS's published
forecast for the same initialization, lead times and variables through
earth2studio's `GFS_FX` source, and writes it into the suite in the same layout
as the Earth2Studio models. Plots, differences, video export and statistics
then treat it as one more model.

- Forecasts are on NOAA's AWS archive from the 2021-02-27 00Z cycle on, out to
  384 h: hourly to 120 h, 3-hourly after.
- It needs no GPU. Alongside AI models it runs in a CPU lane of the same job;
  on its own it goes to a small CPU-only job on Casper.
- Verified against GFS analysis it is scored against its own starting point;
  see {doc}`../user-guide/statistics`.

Another earth2studio forecast source (`IFS_FX`, `GEFS_FX`, ...) is an entry in
`FORECAST_SOURCES` in `inference/forecastSourceRunner.py`, plus its date and
lead-time checks.

**CESM2-LE**, the CESM2 Large Ensemble, is the Climate tab's physical model.
Its atmosphere is CAM6, the model CAMulator emulates, on the same 1 degree grid
and 32 hybrid levels, so it compares with CAMulator without interpolation. It
isn't run: `CESM2LERunner` (`inference/cesm2leRunner.py`) reads one member's
6-hourly output from GDEX (`/gdex/data/d651056`) for the run's dates and writes
it in CAMulator's layout and variable names.

- Only the historical runs, 1850-2014, and only the 10 members that saved
  6-hourly U, V, T and Q (1011.001 to 1191.010), picked under Time Settings.
- It writes U, V, T and Q on model levels, SP, MSL, OLR, Z500 and TCWV. Q is water
  vapour only, saved as `qtot` to compare with CAMulator's total water. There's
  no t2m: CESM2-LE saved it only daily.
- Its calendar has no 29 February; steps on that day are NaN.
- It's a free-running coupled run, so its weather doesn't follow CAMulator's or
  the observed weather: compare climatology and variability, not single days.
- Like GFS it needs no GPU and runs in a CPU lane, or a CPU-only job on Casper.

### Derived variables (CAMulator)

CAMulator writes no sea-level pressure, geopotential or column water, so the
Climate tab's **MSL**, **Z500** and **TCWV** are derived from its output after
the run, by `derivedVars.py`, with miles-credit's own routines
(`credit.interp`), and added to its CF file:

- **Z500**: geopotential on the model levels, integrated up from CAM6's
  surface geopotential through the virtual temperature (from t and qtot), then
  interpolated to 500 hPa in log pressure, and extrapolated below the surface
  as ECMWF and CREDIT do. It matches CESM2-LE's own Z500 to about 3 m RMS when
  derived from CESM2-LE's fields.
- **MSL**: CAM's own method (cpslec), from SP, the lowest level's T and the
  surface geopotential. It matches CESM2-LE's own PSL exactly over the ocean
  and to about 0.5 hPa RMS over land.
- **TCWV**: the column integral of qtot. CAMulator's qtot is total water, so
  this is total column water; cloud water is a small part of it. CAMulator
  writes slightly negative qtot in places (about 2% of points a month into a
  run), which counts as none. From CESM2-LE's fields, whose qtot is vapour
  only, it matches CESM2-LE's own TCWV to 0.001 kg m⁻².

They need T and Q on every level (MSL only the lowest T) and SP, which are
saved too. Those that weren't selected are left out of the CF file and read
from the raw output instead. The derivation runs in InferStudio's own
environment, since CAMulator's lacks miles-credit, after the run's CF
conversion; if it fails, the run's other output is unaffected.

## Runner architecture

Both families share an abstract base:

```text
ModelRunner  (abstract)
├── Earth2StudioRunner   — dispatches into per-model uv venvs via MODEL_ENV_MAP
├── MilesCreditRunner    — WXFormer gen 1 (disabled on the Weather tab)
├── MilesCreditGen2Runner — WXFormer gen 2, in the InferStudio (CREDIT) environment
├── ForecastSourceRunner — fetches a physical model's published forecast
└── CESM2LERunner        — reads CESM2-LE's output from GDEX
```

A runner is responsible for:

1. Resolving the model name to an interpreter path
2. Generating the inference script for the selected initialization and lead time
3. Launching it as a subprocess in a new session
4. Streaming stdout/stderr back to the UI
5. Reporting completion status and the output path

Adding a model family means adding a `ModelRunner` subclass. Adding a model to an
existing family means adding an environment and a map entry.

## Choosing between them

There is no single best model, which is the reason InferStudio exists. Some
practical guidance for a first comparison:

- Pangu is fast and a reasonable baseline.
- SFNO and FourCastNet 3 behave differently at long leads than the transformer
  models; include at least one of each family.
- WXFormer is the relevant comparison if your question is about NCAR's own model
  development rather than about the published models.
- Whatever set you choose, run them from the same initialization to the same lead
  time, or the statistics panel will produce a table that looks valid and is not.
