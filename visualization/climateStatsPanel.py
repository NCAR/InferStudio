"""The Analysis tab's Climate vs ERA5 sub-tab: a run's mean state and seasonal
cycle, compared with ERA5's 1991-2020 climatology (era5Climatology.py).

A climate model's run doesn't follow the observed weather, so scoring it
step by step against an analysis, as the other sub-tabs do, says little.
What can be compared is its statistics. For the selected variable and level,
over each model's whole run:

- the area-weighted global mean at each step, against ERA5's for the same
  time of year, with ERA5's year-to-year spread (+-1 sigma) around it;
- the zonal mean of the time-mean field, against ERA5's for the same part
  of the year, with its spread;
- a map of the time-mean field's departure from ERA5's (its bias);
- and, as numbers: the global-mean bias, the RMSE of the time-mean field
  against ERA5's, and their pattern correlation, all area-weighted.

ERA5 here is a 1991-2020 climatology, so a run from another period differs
from it by climate change too: a CESM2-LE run from 1900 is cooler than ERA5
for that reason alone. A field ERA5 doesn't have (a model's own levels) gets
its own statistics only, without the comparison.

Results are saved per model, under <Model>/stats/climate/<var>[_<level>].nc,
and reused while the model's output is unchanged, like the other sub-tabs'.
"""

import json
import threading
import time
import weakref
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import param
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dimensions import (MODEL_LEV_NAME, PRES_NAME, level_text, mask_unwritten,
                        resolve_nc_glob, vertical_dim)
from usage_log import log_event, short_error
from visualization import era5Climatology as era5
from visualization.earth2StudioVars import (LAT_NAMES, LON_NAMES, _resolve_dim,
                                            parse_variable_groups, resolve_var_name)
from visualization.forecastStatsPanel import (STATS_DIRNAME, _source_fingerprint,
                                              _write_atomically)
from visualization.ncJobLock import NC_JOB_LOCK

# The Climate tab's models (inferenceTab.CLIMATE_MODEL_LIST and
# CLIMATE_PHYSICAL_MODEL_LIST; copied, since importing them brings in the
# inference tab). A suite of only these is a climate suite.
CLIMATE_MODELS = frozenset({"CAMulator", "DLESyMv0_ISCCP_ERA5", "ACE2ERA5",
                            "CBottleVideo", "CESM2-LE"})

CLIMATE_SUBDIR = f"{STATS_DIRNAME}/climate"
CLIMATE_VERSION = 1             # bump when the computation changes
# Steps per dask chunk: a year of 6-hourly 1 degree output is ~380 MB per
# field, so a long run is reduced a few hundred steps at a time.
TIME_CHUNK = 240


def _paths(model_dir, var_name, level):
    stem = f"{var_name}_{level}" if level else var_name
    d = Path(model_dir) / CLIMATE_SUBDIR
    return d / f"{stem}.nc", d / f"{stem}.json"


def _meta(model_dir, var_name, level):
    return {
        "version": CLIMATE_VERSION,
        "reference": era5.PERIOD_LABEL if era5.available() else None,
        "variable": var_name,
        "level": level,
        "sources": _source_fingerprint(model_dir),
    }


def load_saved(model_dir, var_name, level):
    """(Dataset, computed_at) for saved results that are still current, or
    None. Results computed before the climatology existed are stale once it
    does, so they're recomputed with the comparison."""
    nc_path, meta_path = _paths(model_dir, var_name, level)
    if not (nc_path.exists() and meta_path.exists()):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    computed_at = meta.pop("computed_at", None)
    if meta != _meta(model_dir, var_name, level):
        return None
    with xr.open_dataset(nc_path) as ds:
        return ds.load(), computed_at


def save(model_dir, var_name, level, ds):
    nc_path, meta_path = _paths(model_dir, var_name, level)
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    computed_at = datetime.now().isoformat(timespec="minutes")
    _write_atomically(nc_path, lambda p: ds.to_netcdf(p))

    def write_meta(p):
        with open(p, "w") as f:
            json.dump({**_meta(model_dir, var_name, level), "computed_at": computed_at},
                      f, indent=2)
    _write_atomically(meta_path, write_meta)
    return computed_at


def _valid_times(ds, field):
    """`field` with one `time` dimension of valid times (datetime64):
    earth2studio's unconverted layout (size-1 time + lead_time) is turned
    into that, and a cftime calendar converted."""
    if "lead_time" in field.dims:
        init = ds["time"].values[0]
        field = field.isel(time=0, drop=True) if "time" in field.dims else field
        field = field.rename(lead_time="time").assign_coords(
            time=init + ds["lead_time"].values)
    for d in [d for d in field.dims if d != "time" and field.sizes[d] == 1]:
        field = field.isel({d: 0}, drop=True)
    index = field.indexes.get("time")
    if index is not None and not isinstance(index, pd.DatetimeIndex):
        field = field.assign_coords(time=index.to_datetimeindex(time_unit="ns"))
    return field


def _weighted_mean(da, weights, dims):
    """Area-weighted mean over `dims`, ignoring NaNs."""
    return da.weighted(weights.fillna(0)).mean(dims, skipna=True)


def compute_climate_stats(model_dir, base_or_var, level, level_dim=PRES_NAME):
    """One model's climate statistics for a field (see module docstring),
    as a small Dataset:

        series(time), zonal(lat), tmean(lat, lon)        the model's
        ref_series(time), ref_series_std(time),
        ref_zonal(lat), ref_zonal_std(lat), ref_tmean(lat, lon)   ERA5's

    with the scalar scores in its attributes (bias, rmse, pattern_corr,
    model_mean, ref_mean), and has_reference = 0 when ERA5 has no such
    field.
    """
    with xr.open_mfdataset(resolve_nc_glob(model_dir), engine="netcdf4",
                           data_vars="all", chunks={}) as ds:
        level_vars, surface_vars = parse_variable_groups(list(ds.data_vars))
        var_name = resolve_var_name(level_vars, surface_vars, base_or_var, level)
        field = ds[var_name]
        dim = vertical_dim(field)
        if dim is not None:
            if not level:
                raise ValueError(f"{var_name} has levels; pick one")
            field = field.sel({dim: level}, method="nearest")
        ref_level = level if dim == PRES_NAME else None
        # A flattened level (u500) carries its level in its name.
        has_ref = era5.available() and (
            era5.has_reference(var_name, ref_level) if dim != MODEL_LEV_NAME else False)

        field = mask_unwritten(_valid_times(ds, field))
        lat = _resolve_dim(field, *LAT_NAMES)
        lon = _resolve_dim(field, *LON_NAMES)
        field = field.sortby(lat).chunk({"time": TIME_CHUNK})
        units = str(field.attrs.get("units", "") or "")
        times = field["time"].values
        weights = np.cos(np.deg2rad(field[lat]))

        if has_ref:
            ref_tmean = era5.on_grid(
                era5.period_mean(era5.reference(var_name, ref_level), times).load(),
                field.isel(time=0), lat, lon)
            # Compare like with like where ERA5 is missing (SST over land):
            # the model's means leave out the same points.
            field = field.where(np.isfinite(ref_tmean))

        series = _weighted_mean(field, weights, (lat, lon))
        tmean = field.mean("time", skipna=True)
        series, tmean = (x.compute() for x in (series, tmean))

    out = xr.Dataset({
        "series": series.astype(np.float64),
        "tmean": tmean.astype(np.float32),
        "zonal": tmean.mean(lon, skipna=True).astype(np.float64),
    })
    attrs = {
        "variable": var_name,
        "level": float(level or 0),
        "level_dim": dim or "",
        "units": units,
        "n_steps": int(len(times)),
        "start": str(pd.Timestamp(times[0])),
        "end": str(pd.Timestamp(times[-1])),
        "has_reference": int(has_ref),
        "model_mean": float(_weighted_mean(tmean, weights, (lat, lon))),
    }

    if has_ref:
        ref_lats = ref_tmean[lat].values
        gm = era5.reference(var_name, ref_level, "_gm").load()
        gm_std = era5.reference(var_name, ref_level, "_gm_std").load()
        zm = era5.period_mean(era5.reference(var_name, ref_level, "_zm"), times).load()
        zm_std = era5.period_mean(era5.reference(var_name, ref_level, "_zm_std"),
                                  times).load()
        out["ref_series"] = era5.at_times(gm, times).astype(np.float64)
        out["ref_series_std"] = era5.at_times(gm_std, times).astype(np.float64)
        def on_lats(da):
            da = da.interp(latitude=ref_lats)
            if lat != "latitude":
                da = da.rename(latitude=lat)
            return da.assign_coords({lat: ref_lats}).astype(np.float64)
        out["ref_zonal"] = on_lats(zm)
        out["ref_zonal_std"] = on_lats(zm_std)
        out["ref_tmean"] = ref_tmean.astype(np.float32)

        diff = tmean - ref_tmean
        both = np.isfinite(tmean) & np.isfinite(ref_tmean)
        w2 = (weights * xr.ones_like(tmean)).where(both, 0.0)
        wsum = float(w2.sum())
        m_mean = float((tmean.where(both, 0) * w2).sum()) / wsum
        r_mean = float((ref_tmean.where(both, 0) * w2).sum()) / wsum
        ma = (tmean - m_mean).where(both, 0)
        ra = (ref_tmean - r_mean).where(both, 0)
        cov = float((w2 * ma * ra).sum())
        corr = cov / np.sqrt(float((w2 * ma ** 2).sum()) * float((w2 * ra ** 2).sum()))
        attrs.update(
            bias=float((diff.where(both, 0) * w2).sum()) / wsum,
            rmse=float(np.sqrt(float((diff.where(both, 0) ** 2 * w2).sum()) / wsum)),
            pattern_corr=float(corr),
            ref_mean=r_mean,
        )
    out.attrs = attrs
    return out


def _has_field(meta, var_name, level):
    """Whether a model's scan (app_layout.scan_single_dataset) shows it
    writing this variable at this level. A scan without variable lists
    (a flat dataset) is taken to have it."""
    if "vars2d" not in meta:
        return True
    names = set(meta.get("vars2d", ())) | set(meta.get("vars3d", ()))
    if var_name in names:
        levels = meta.get("leveled_vars_cf", {}).get(var_name)
        return not level or not levels or float(level) in levels
    # Unconverted output flattens a level into the name (u500).
    return bool(level) and f"{var_name}{int(level)}" in names


def suite_kind(models):
    """"climate" for a suite of only climate models, "weather" for one with
    none, None for a mix."""
    climate = [m in CLIMATE_MODELS for m in models]
    if climate and all(climate):
        return "climate"
    if not any(climate):
        return "weather"
    return None


# The line plots' resolution: 13 x 4.2 inches comes out about 1250 px
# wide, a little narrower than the two-wide map grid below it.
LINES_DPI = 96
# Space around each card: 8 px between the line plots' card and the maps'.
CARD_MARGIN = (4, 5)


def _card(content, title):
    """A card sized to its content, styled like the Visualization tab's
    (PlotGrid.card): not stretched to the window, which squeezes a
    fixed-size plot, but filling the width when it's the narrower."""
    return pn.Card(content, title=title, collapsible=False, sizing_mode="fixed",
                   margin=CARD_MARGIN,
                   styles={"width": "max-content", "min-width": "100%"})


def _fmt(x):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:.4g}"


class ClimateStatsPanel(param.Parameterized):
    """The Climate vs ERA5 sub-tab. Like ForecastStatsPanel: computed on request
    for the selected variable/level, saved in the suite, and shown from
    there when that variable/level is picked again."""

    TITLE = f"Climate Statistics vs {era5.PERIOD_LABEL}"
    METHOD = "climate"

    def __init__(self, controls, dataset_key, metadata, map_state=None, **params):
        """map_state: the PlotGridState the maps share with the sidebar,
        one per session (see app_layout.link_controls). Without one the
        maps get their own, not linked to the sidebar."""
        super().__init__(**params)
        self.controls = controls
        if map_state is None:
            from visualization.plotGrid import PlotGridState
            map_state = PlotGridState()
        self.map_state = map_state
        self._grid = None
        self.dataset_key = dataset_key
        entry = metadata[dataset_key]
        if "models" in entry:
            self.model_meta = dict(entry["models"])
        else:
            self.model_meta = {dataset_key: entry}
        self.models = sorted(self.model_meta)
        self.model_paths = {m: self.model_meta[m]["path"] for m in self.models}
        # The models that write the selected field; set by _load_saved.
        self.field_models = []

        self.compute_button = pn.widgets.Button(name="Compute Stats",
                                                button_type="primary", width=150)
        self.compute_button.on_click(self._on_compute_click)
        self.spinner = pn.indicators.LoadingSpinner(
            value=False, visible=False, width=20, height=20, color="primary")
        self.status = pn.pane.Markdown("")
        self.table = pn.pane.Markdown("")
        # Fixed at the figure's own size: stretched to the card's width,
        # the pane kept the figure's full height while the image inside
        # shrank to fit the width, leaving a band of empty space below it.
        self.lines_pane = pn.pane.Matplotlib(dpi=LINES_DPI, tight=True,
                                             sizing_mode="fixed", margin=0)
        self.lines_card = _card(self.lines_pane, "Global and zonal means")
        self.lines_card.visible = False
        self.map_view = pn.widgets.RadioButtonGroup(
            options={f"Bias vs {era5.PERIOD_LABEL}": "bias", "Time mean": "tmean",
                     era5.PERIOD_LABEL: "era5"},
            value="bias", button_type="primary", button_style="outline",
            visible=False, margin=(6, 0, 0, 12))
        self.map_view.param.watch(lambda e: self._render_maps(), "value")
        self.map_slot = pn.Column(sizing_mode="stretch_width", margin=0)
        self.saved = {}
        self.results = None
        self._label = self._units = ""

        # Weak, like ForecastStatsPanel's: a panel replaced by a suite
        # change stops listening once it's gone.
        on_change = weakref.WeakMethod(self._on_selection_change)

        def _watch(event):
            callback = on_change()
            if callback is None:
                try:
                    controls.param.unwatch(watcher)
                except Exception:
                    pass
                return
            callback(event)
        watcher = controls.param.watch(_watch, ["var_name", "level_value"])

        self._load_saved()

    # -- state ---------------------------------------------------------- #

    def _selection(self):
        return self.controls.var_name, self.controls.level_value, self.controls.level_dim

    def _on_selection_change(self, event):
        if not self.compute_button.disabled:
            self._load_saved()

    def _load_saved(self):
        var_name, level, _ = self._selection()
        self.saved = {}
        self.field_models = [m for m in self.models
                             if _has_field(self.model_meta[m], var_name, level)]
        for model in self.field_models:
            try:
                saved = load_saved(self.model_paths[model], var_name, level)
            except Exception:
                saved = None
            if saved is not None:
                self.saved[model] = saved
        if self.saved:
            self._render({m: ds for m, (ds, _) in self.saved.items()})
            dates = sorted({at for _, at in self.saved.values() if at})
            msg = (f"Loaded saved stats for: {', '.join(self.saved)}"
                   + (f" (computed {', '.join(d.replace('T', ' ') for d in dates)})."
                      if dates else "."))
            missing = [m for m in self.field_models if m not in self.saved]
            if missing:
                msg += f" Not yet computed for: {', '.join(missing)}."
            self.status.object = msg + self._absent_note() + self._reference_note()
        else:
            self._clear()
            self.status.object = (
                "*Click \"Compute Stats\" to compare each model's mean state and "
                f"seasonal cycle for the current variable/level with {era5.PERIOD_LABEL}. "
                "Results are saved with the suite.*"
                + self._absent_note() + self._reference_note())
        self.compute_button.name = (
            "Compute Stats" if not self.saved
            else "Compute Missing" if len(self.saved) < len(self.field_models)
            else "Recompute")
        self.compute_button.disabled = not var_name or not self.field_models

    def _absent_note(self):
        absent = [m for m in self.models if m not in self.field_models]
        if not absent:
            return ""
        var_name, level, level_dim = self._selection()
        field = var_name + (f" at {level_text(level, level_dim)}" if level else "")
        return f"\n\n*{', '.join(absent)} {'has' if len(absent) == 1 else 'have'} no {field}.*"

    def _reference_note(self):
        if not era5.available():
            return ("\n\n*The ERA5 climatology hasn't been built yet "
                    "(scripts/buildEra5Climatology.py), so only each model's own "
                    "statistics are shown.*")
        var_name, level, level_dim = self._selection()
        if level_dim == MODEL_LEV_NAME:
            return (f"\n\n*{era5.PERIOD_LABEL} has no fields on a model's own levels, "
                    "so this shows each model's own statistics only.*")
        return ""

    def _clear(self):
        self.lines_pane.object = None
        self.lines_card.visible = False
        self.results = None
        self.map_view.visible = False
        self._teardown_grid()
        self.map_slot.objects = []
        self.table.object = ""

    # -- computing ------------------------------------------------------ #

    def _on_compute_click(self, event):
        var_name, level, level_dim = self._selection()
        if not var_name:
            self.status.object = "*No variable selected.*"
            return
        mode = self.compute_button.name
        todo = self.field_models if mode == "Recompute" else \
            [m for m in self.field_models if m not in self.saved]
        self.compute_button.disabled = True
        self.spinner.value = self.spinner.visible = True
        self.status.object = "*Computing...*"
        doc = pn.state.curdoc
        started = time.time()

        def on_doc(fn):
            if doc is not None:
                doc.add_next_tick_callback(fn)
            else:
                fn()

        def set_status(text):
            def apply():
                self.status.object = text
            on_doc(apply)

        def work():
            errors, save_errors, done = {}, {}, []
            if not NC_JOB_LOCK.acquire(blocking=False):
                set_status("*Waiting for a difference computation on the "
                           "Visualization tab to finish before starting...*")
                NC_JOB_LOCK.acquire()
            try:
                for i, model in enumerate(todo, 1):
                    set_status(f"*Computing {model} ({i} of {len(todo)})...*")
                    try:
                        ds = compute_climate_stats(self.model_paths[model], var_name,
                                                   level, level_dim)
                    except Exception as e:
                        errors[model] = str(e)
                        continue
                    done.append(model)
                    try:
                        save(self.model_paths[model], var_name, level, ds)
                    except OSError as e:
                        save_errors[model] = str(e)
            finally:
                NC_JOB_LOCK.release()

            log_event("stats_compute", method=self.METHOD, suite=self.dataset_key,
                      variable=var_name, level=level or None, mode=mode,
                      models=todo, errors={m: short_error(e) for m, e in errors.items()},
                      save_failed=sorted(save_errors),
                      seconds=round(time.time() - started, 1))

            def finish():
                self.spinner.value = self.spinner.visible = False
                # _load_saved re-enables the button.
                self._load_saved()
                notes = []
                if errors:
                    notes.append("Failed for: " + "; ".join(
                        f"{m}: {e}" for m, e in errors.items()))
                if save_errors:
                    notes.append(f"Could not save stats for {', '.join(save_errors)} "
                                 "(is the suite writable?).")
                if notes and (var_name, level) == self._selection()[:2]:
                    self.status.object += "\n\n" + "\n\n".join(notes)
            on_doc(finish)

        threading.Thread(target=work, daemon=True).start()

    # -- display -------------------------------------------------------- #

    def _render(self, results):
        var_name, level, level_dim = self._selection()
        first = next(iter(results.values()))
        units = first.attrs.get("units", "")
        label = var_name + (f" {level_text(level, level_dim)}" if level else "")
        with_ref = {m: ds for m, ds in results.items() if ds.attrs.get("has_reference")}

        # Global mean through the run, and zonal mean of the time mean.
        fig, (ax_ts, ax_zm) = plt.subplots(1, 2, figsize=(13, 4.2),
                                          gridspec_kw={"width_ratios": [1.6, 1]})
        if with_ref:
            # ERA5's line from the longest run, which covers the others' times
            # when they start together, as a suite's runs do.
            longest = max(with_ref.values(), key=lambda d: d.sizes["time"])
            t = longest["time"].values
            mean, std = longest["ref_series"].values, longest["ref_series_std"].values
            ax_ts.fill_between(t, mean - std, mean + std, color="0.85",
                               label=f"{era5.PERIOD_LABEL} ±1σ")
            ax_ts.plot(t, mean, color="k", linestyle="--", linewidth=1.2,
                       label=era5.PERIOD_LABEL)
            lat = next(d for d in longest["ref_zonal"].dims)
            zlat = longest[lat].values
            zm, zs = longest["ref_zonal"].values, longest["ref_zonal_std"].values
            ax_zm.fill_between(zlat, zm - zs, zm + zs, color="0.85")
            ax_zm.plot(zlat, zm, color="k", linestyle="--", linewidth=1.2)
        for model, ds in results.items():
            ax_ts.plot(ds["time"].values, ds["series"].values, linewidth=1, label=model)
            lat = ds["zonal"].dims[0]
            ax_zm.plot(ds[lat].values, ds["zonal"].values, linewidth=1.3, label=model)
        ax_ts.set_title("Global mean (area-weighted)")
        ax_ts.set_ylabel(f"{label} ({units})" if units else label)
        ax_ts.legend(fontsize=8, loc="best")
        for tick in ax_ts.get_xticklabels():
            tick.set_rotation(30)
            tick.set_horizontalalignment("right")
        ax_zm.set_title("Zonal mean of the time mean")
        ax_zm.set_xlabel("Latitude")
        ax_zm.set_xlim(-90, 90)
        fig.suptitle(f"{label} — each model's run vs {era5.PERIOD_LABEL}"
                     if with_ref else f"{label} — each model's run")
        fig.tight_layout()
        self.lines_pane.object = fig
        self.lines_card.visible = True
        plt.close(fig)

        self.results, self._label, self._units = results, label, units
        self._render_maps()
        self.table.object = self._table(results, with_ref, units)

    def _render_maps(self):
        """The maps, as a StaticMapGrid: they look and respond exactly as
        the Visualization tab's do (see staticMapGrid). Bias (or each
        model's time mean, or ERA5's) is picked with map_view."""
        from visualization.staticMapGrid import StaticMapGrid

        self._teardown_grid()
        results = self.results
        if not results:
            self.map_slot.objects = []
            return
        with_ref = {m: ds for m, ds in results.items() if ds.attrs.get("has_reference")}
        self.map_view.visible = bool(with_ref)
        view = self.map_view.value if with_ref else "tmean"

        if view == "bias":
            fields = {m: ds["tmean"] - ds["ref_tmean"] for m, ds in with_ref.items()}
            what = f"Time-mean bias vs {era5.PERIOD_LABEL}"
        elif view == "era5":
            # ERA5 on the finest of the models' grids.
            ds = max(with_ref.values(), key=lambda d: d["ref_tmean"].size)
            fields = {era5.PERIOD_LABEL: ds["ref_tmean"]}
            what = f"{era5.PERIOD_LABEL}, same part of the year"
        else:
            fields = {m: ds["tmean"] for m, ds in results.items()}
            what = "Time mean"
        attrs = next(iter(results.values())).attrs
        period = f"{attrs.get('start', '')[:10]} to {attrs.get('end', '')[:10]}"

        self._grid = StaticMapGrid(fields, self.map_state, header=f"{what}, {period}",
                                   symmetric=(view == "bias"))
        # The view buttons go in the maps' card, above the grid they switch.
        self.map_slot.objects = [_card(pn.Column(self.map_view, self._grid.panel(),
                                                 sizing_mode="fixed", margin=0),
                                       "Time-mean maps")]

    def _teardown_grid(self):
        if self._grid is not None:
            self._grid.teardown()
            self._grid = None

    def teardown(self):
        """Detach from the session's shared map state, when this panel is
        replaced (a new suite) - see PlotGrid.teardown."""
        self._teardown_grid()

    @staticmethod
    def _table(results, with_ref, units):
        u = f" ({units})" if units else ""
        if with_ref:
            head = (f"| Model | Period | Steps | Global mean{u} | {era5.PERIOD_LABEL}{u} "
                    f"| Bias{u} | RMSE{u} | Pattern corr. |\n"
                    "|---|---|---|---|---|---|---|---|\n")
        else:
            head = f"| Model | Period | Steps | Global mean{u} |\n|---|---|---|---|\n"
        rows = []
        for model, ds in results.items():
            a = ds.attrs
            period = f"{a.get('start', '')[:10]} to {a.get('end', '')[:10]}"
            row = f"| {model} | {period} | {a.get('n_steps', '')} | {_fmt(a.get('model_mean'))} |"
            if with_ref:
                if a.get("has_reference"):
                    row += (f" {_fmt(a.get('ref_mean'))} | {_fmt(a.get('bias'))} | "
                            f"{_fmt(a.get('rmse'))} | {_fmt(a.get('pattern_corr'))} |")
                else:
                    row += " - | - | - | - |"
            rows.append(row)
        note = ("\n\n*Global mean, bias and RMSE are area-weighted over the time-mean "
                f"field, against {era5.PERIOD_LABEL} for the same part of the year. "
                "Pattern correlation is that of the two time-mean maps, with their "
                "global means removed.*") if with_ref else ""
        return head + "\n".join(rows) + note

    def panel(self):
        return pn.Column(
            pn.pane.Markdown(f"### {self.TITLE}"),
            pn.Row(self.compute_button, self.spinner, align="center"),
            self.status,
            self.table,
            self.lines_card,
            self.map_slot,
            sizing_mode="stretch_width",
            css_classes=["plot-container"],
        )
