"""The Analysis tab's Climate Diagnostics sub-tab: climate diagnostics of
the selected variable for each model in the suite, and the ADF report as a
batch job.

Interactive (computed here, saved with the suite; see climateDiagnostics):

- the daily and monthly global mean through the run;
- maps of the mean over a chosen period (the whole run, a season, a year
  or a month), with each model's difference from a reference model;
- zonal means: a profile for a surface variable, a latitude-pressure
  section for a 3D one, again with differences from the reference.

Batch (see adfJob): the AMWG Diagnostics Framework, the CAM team's
standard evaluation, against CESM2-LE's monthly output or observations.
"""

import base64
import io
import struct
import threading
import time
import weakref

import numpy as np
import pandas as pd
import panel as pn
import param
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from usage_log import log_event, short_error
from visualization.ncJobLock import NC_JOB_LOCK
from visualization.boundaries import boundary_lines, COASTLINES
from visualization import climateDiagnostics as cd
from visualization import adfJob

# The model differences default to, when the suite has it.
DEFAULT_REFERENCE = "CESM2-LE"
NO_REFERENCE = "(none)"

REFERENCE_NOTE = (
    "CESM2-LE is a free-running simulation, so it has its own weather. Over a "
    "month or a season, a difference from it is mostly that weather; over a "
    "year or more, it shows how the climates differ.")

_COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

# Resolution the figures are drawn at. They're shown no wider than this
# makes them, so they stay sharp, and narrower when the window is.
FIGURE_DPI = 110
# ADF draws its figures at 300 dpi, too large to show at their own size.
ADF_FIGURE_MAX_WIDTH = 1100


class FigurePane:
    """A figure shown as an <img> that fits the width it's given.

    Panel's Matplotlib and PNG panes size themselves from the image's own
    pixel width, and inside the Analysis tab's sub-tabs that width pushed
    the layout wider than the window, cutting the right-hand side (and the
    colorbars) off; with tight=True the box was also sized from the uncropped
    figure, leaving wide empty margins. Here the PNG is cropped to its
    contents, and the <img> takes the width of its container, up to the
    image's own width, keeping its aspect ratio, so it never adds to the
    layout's width.
    """

    def __init__(self, alt=""):
        self.alt = alt
        self.figure = None      # the last Matplotlib figure shown, for tests
        self.pane = pn.pane.HTML("", sizing_mode="stretch_width", margin=(10, 0, 0, 0))

    def show(self, fig):
        """Show a Matplotlib figure (and close it), or nothing for None."""
        self.figure = fig
        if fig is None:
            self.pane.object = ""
            return
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=FIGURE_DPI, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        self._set_png(buf.getvalue())

    def show_file(self, path, max_width=None):
        """Show a PNG file, or nothing for None."""
        self.figure = None
        if path is None:
            self.pane.object = ""
            return
        with open(path, "rb") as f:
            self._set_png(f.read(), max_width)

    def _set_png(self, png, max_width=None):
        # A PNG's width is the first field of its IHDR chunk.
        width = struct.unpack(">I", png[16:20])[0]
        if max_width:
            width = min(width, max_width)
        data = base64.b64encode(png).decode("ascii")
        self.pane.object = (
            f'<img src="data:image/png;base64,{data}" alt="{self.alt}" '
            f'style="display:block;width:100%;max-width:{width}px;height:auto;'
            'margin:0 auto;">')


def _model_color(models, model):
    return _COLORS[sorted(models).index(model) % len(_COLORS)]


def _fmt(value):
    """A number for a plot title: 4 significant figures."""
    return f"{value:.4g}"


class ClimatePanel(param.Parameterized):
    """Climate diagnostics of the selected variable (the shared Variable
    control), one line or map per model that has it. Computing reads each
    model's whole run, so it waits for a button press; results are saved in
    the suite and shown as soon as the variable is selected."""

    TITLE = "Climate Diagnostics"
    METHOD = "climate"

    def __init__(self, controls, dataset_key, metadata, **params):
        super().__init__(**params)
        self.controls = controls
        self.dataset_key = dataset_key
        entry = metadata[dataset_key]
        if "models" in entry:
            self.model_meta = dict(entry["models"])
        else:
            self.model_meta = {dataset_key: entry}
        self.model_paths = {m: meta["path"] for m, meta in self.model_meta.items()}

        self.compute_button = pn.widgets.Button(
            name="Compute", button_type="primary", width=150)
        self.compute_button.on_click(self._on_compute_click)
        self.spinner = pn.indicators.LoadingSpinner(
            value=False, visible=False, width=20, height=20, color="primary")
        self.status = pn.pane.Markdown("")

        self.period_picker = pn.widgets.Select(name="Period", width=260)
        self.reference_picker = pn.widgets.Select(name="Difference from", width=200)
        self.level_picker = pn.widgets.Select(name="Level (hPa)", width=120, visible=False)
        for w in (self.period_picker, self.reference_picker, self.level_picker):
            w.param.watch(self._on_view_change, "value")

        self.series_pane = FigurePane("Global mean through the run")
        self.map_pane = FigurePane("Maps of the period mean")
        self.zonal_pane = FigurePane("Zonal means")
        self.note = pn.pane.Alert(REFERENCE_NOTE, alert_type="info", visible=False)

        self.results = {}           # model -> saved diagnostics (xr.Dataset)
        self.var_name = None
        self._updating = False      # setting the pickers' options
        self._weights = {}          # (nlat, nlon) -> area weights

        self.adf = AdfPanel(dataset_key, entry)

        # A new panel is built whenever the shown suite changes, and nothing
        # tells the old one, so watch through a weak reference (as the
        # forecast stats do).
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
        watcher = controls.param.watch(_watch, ["var_name"])

        self._load_saved()

    # --- which models --- #

    def _models_with(self, var_name):
        # Geopotential is derived for a run on model levels that lacks it.
        return sorted(m for m, meta in self.model_meta.items()
                      if var_name in meta.get("vars2d", []) + meta.get("vars3d", [])
                      or (var_name == cd.GEOPOTENTIAL
                          and cd.meta_can_derive_geopotential(meta)))

    def _on_selection_change(self, event):
        if not self.compute_button.disabled:
            self._load_saved()

    # --- saved results --- #

    def _load_saved(self):
        var_name = self.controls.var_name
        self.var_name = var_name
        models = self._models_with(var_name) if var_name else []
        self.results = {}
        for m in models:
            ds = cd.load_climate(self.model_paths[m], var_name)
            if ds is not None:
                self.results[m] = ds

        missing = [m for m in models if m not in self.results]
        if not var_name:
            msg = "*No variable selected.*"
        elif not models:
            msg = f"*No model in this suite has {var_name}.*"
        elif not self.results:
            msg = (f"*Click \"Compute\" to compute climate diagnostics of {var_name} for "
                   f"{', '.join(models)}. This reads each model's whole run (about "
                   "two minutes per year of a 3D variable) and saves the results with "
                   "the suite.*")
        else:
            dates = sorted({ds.attrs.get("computed_at", "") for ds in self.results.values()} - {""})
            msg = (f"Loaded saved diagnostics for: {', '.join(self.results)}"
                   + (f" (computed {', '.join(d.replace('T', ' ') for d in dates)})." if dates else "."))
            if missing:
                msg += f" Not yet computed for: {', '.join(missing)}."
        without = sorted(set(self.model_meta) - set(models))
        if var_name and without and models:
            msg += f"\n\n*Not in {', '.join(without)}'s output.*"
        self.status.object = msg
        self.compute_button.disabled = not models
        self.compute_button.name = ("Compute" if not self.results
                                    else "Compute Missing" if missing else "Recompute")
        self._update_pickers()
        self._render()

    def _update_pickers(self):
        self._updating = True
        try:
            periods = cd.period_options(self.results)
            self._periods = periods
            current = self.period_picker.value
            self.period_picker.options = list(periods)
            self.period_picker.value = current if current in periods else (
                next(iter(periods)) if periods else None)

            refs = [NO_REFERENCE] + sorted(self.results)
            current = self.reference_picker.value
            self.reference_picker.options = refs
            if current not in refs or current == NO_REFERENCE:
                current = DEFAULT_REFERENCE if DEFAULT_REFERENCE in refs else (
                    current if current in refs else NO_REFERENCE)
            self.reference_picker.value = current

            levels = sorted({float(l) for ds in self.results.values()
                             if "level" in ds.dims for l in ds["level"].values},
                            reverse=True)
            self.level_picker.visible = bool(levels)
            options = {f"{l:g}": l for l in levels}
            current = self.level_picker.value
            self.level_picker.options = options
            if levels:
                self.level_picker.value = current if current in levels else (
                    500.0 if 500.0 in levels else levels[len(levels) // 2])
        finally:
            self._updating = False
        self.note.visible = self.reference_picker.value == "CESM2-LE"

    def _on_view_change(self, event):
        if self._updating:
            return
        self.note.visible = self.reference_picker.value == "CESM2-LE"
        log_event("climate_view", suite=self.dataset_key, variable=self.var_name,
                  period=self.period_picker.value, reference=self.reference_picker.value,
                  level=self.level_picker.value if self.level_picker.visible else None)
        self._render()

    # --- computing --- #

    def _on_compute_click(self, event):
        var_name = self.controls.var_name
        models = self._models_with(var_name)
        if not models:
            return
        recompute = self.compute_button.name == "Recompute"
        todo = models if recompute else [m for m in models if m not in self.results]
        self.compute_button.disabled = True
        self.spinner.value = True
        self.spinner.visible = True
        self.status.object = "*Computing...*"
        started = time.time()
        doc = pn.state.curdoc

        def _set_status(text):
            def apply():
                self.status.object = text
            if doc is not None:
                doc.add_next_tick_callback(apply)
            else:
                apply()

        def _do_compute():
            errors, save_errors = {}, {}
            if not NC_JOB_LOCK.acquire(blocking=False):
                _set_status("*Waiting for a difference computation or forecast stats to "
                            "finish before starting...*")
                NC_JOB_LOCK.acquire()
            try:
                for n, model in enumerate(todo):
                    def progress(frac, model=model, n=n):
                        _set_status(f"*Computing {var_name} for {model} "
                                    f"({n + 1} of {len(todo)}): {frac:.0%}...*")
                    progress(0.0)
                    try:
                        ds = cd.compute_climate(self.model_paths[model], var_name, progress)
                    except Exception as e:
                        errors[model] = str(e)
                        continue
                    try:
                        cd.save_climate(self.model_paths[model], var_name, ds)
                    except OSError as e:
                        save_errors[model] = str(e)
                        self.results[model] = ds
            finally:
                NC_JOB_LOCK.release()

            log_event("climate_compute", suite=self.dataset_key, variable=var_name,
                      models=todo, recompute=recompute,
                      errors={m: short_error(e) for m, e in errors.items()},
                      save_failed=sorted(save_errors),
                      seconds=round(time.time() - started, 1))

            def _finish():
                self.compute_button.disabled = False
                self.spinner.value = False
                self.spinner.visible = False
                unsaved = {m: self.results[m] for m in save_errors if m in self.results}
                self._load_saved()
                if self.controls.var_name == var_name and unsaved:
                    # Couldn't be saved (suite not writable): show them anyway.
                    self.results.update(unsaved)
                    self._update_pickers()
                    self._render()
                extra = ""
                if errors:
                    extra += "\n\n**Failed:** " + "; ".join(f"{m}: {e}" for m, e in errors.items())
                if save_errors:
                    extra += (f"\n\nCould not save results for {', '.join(save_errors)} "
                              "(is the suite writable?); they'll need computing again "
                              "next session.")
                self.status.object += extra

            if doc is not None:
                doc.add_next_tick_callback(_finish)
            else:
                _finish()

        threading.Thread(target=_do_compute, daemon=True).start()

    # --- plots --- #

    def _weights_for(self, da):
        key = (da.sizes["lat"], da.sizes["lon"], float(da["lat"][0]), float(da["lon"][0]))
        if key not in self._weights:
            self._weights[key] = cd.area_weights(da["lat"].values, da["lon"].values)
        return self._weights[key]

    def _at_level(self, da):
        """The field at the selected level, or None if it has no such level;
        surface fields as they are."""
        if "level" not in da.dims:
            return da
        level = self.level_picker.value
        if level is None or float(level) not in [float(l) for l in da["level"].values]:
            return None
        return da.sel(level=float(level))

    def _units(self):
        ds = next(iter(self.results.values()))
        return ds.attrs.get("units", ""), ds.attrs.get("long_name", self.var_name)

    def _level_text(self):
        if self.level_picker.visible and self.level_picker.value is not None:
            return f" at {self.level_picker.value:g} hPa"
        return ""

    def _render(self):
        if not self.results:
            for pane in (self.series_pane, self.map_pane, self.zonal_pane):
                pane.show(None)
            return
        try:
            self._render_series()
            self._render_maps()
            self._render_zonal()
        except Exception as e:
            self.status.object += f"\n\n**Couldn't draw the plots:** {e}"

    def _render_series(self):
        units, long_name = self._units()
        fig, ax = plt.subplots(figsize=(10, 3.4))
        models = list(self.results)
        for model, ds in self.results.items():
            color = _model_color(models, model)
            daily = self._at_level(ds["gmean"])
            if daily is None:
                continue
            # At midday: each is the mean over its day.
            ax.plot(daily["day"].values + np.timedelta64(12, "h"), daily.values,
                    color=color, linewidth=0.8, alpha=0.6)
            monthly = self._at_level(cd.monthly_global_means(ds))
            ax.plot(monthly["time"].values, monthly.values, color=color, marker="o",
                    linewidth=1.5, label=f"{model} (monthly)")
        ax.set_ylabel(units)
        ax.set_title(f"Global mean {long_name}{self._level_text()}: daily (thin) and monthly")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        self.series_pane.show(fig)

    def _period(self):
        return self._periods.get(self.period_picker.value, [])

    def _period_means(self, at_level=True):
        """{model: period mean}, at the selected level unless at_level is
        False; models without the period or level left out."""
        out = {}
        for model, ds in self.results.items():
            pm = cd.period_mean(ds, self._period())
            if pm is not None and at_level:
                pm = self._at_level(pm)
            if pm is not None:
                out[model] = pm
        return out

    def _differences(self, means):
        """{model: model - reference} on the reference's grid."""
        ref = self.reference_picker.value
        if ref == NO_REFERENCE or ref not in means:
            return ref, {}
        return ref, {m: cd.to_grid(f, means[ref]) - means[ref]
                     for m, f in means.items() if m != ref}

    def _render_maps(self):
        units, long_name = self._units()
        means = self._period_means()
        if not means:
            self.map_pane.show(None)
            return
        ref, diffs = self._differences(means)
        ncols = min(2, max(len(means), len(diffs)))
        nrows = -(-len(means) // ncols) + (-(-len(diffs) // ncols) if diffs else 0)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 2.9 * nrows),
                                 squeeze=False)
        for ax in axes.flat:
            ax.set_visible(False)

        values = np.concatenate([np.asarray(f.values).ravel() for f in means.values()])
        lo, hi = np.nanpercentile(values, [1, 99])
        slots = iter(axes.flat)
        for model, field in means.items():
            ax = next(slots)
            gm = float(cd.global_mean(field, self._weights_for(field)))
            im = self._draw_map(ax, field, "viridis", lo, hi)
            ax.set_title(f"{model}: mean {_fmt(gm)} {units}", fontsize=10)
            fig.colorbar(im, ax=ax, shrink=0.85, label=units)
        if diffs:
            # Start the differences on a new row.
            used = len(means)
            for _ in range((-used) % ncols):
                next(slots)
            values = np.concatenate([np.asarray(d.values).ravel() for d in diffs.values()])
            lim = float(np.nanpercentile(np.abs(values), 99)) or 1.0
            for model, diff in diffs.items():
                ax = next(slots)
                mean, rms = cd.difference_stats(diff, self._weights_for(diff))
                im = self._draw_map(ax, diff, "RdBu_r", -lim, lim)
                ax.set_title(f"{model} − {ref}: mean {mean:+.3g}, RMS {_fmt(rms)}",
                             fontsize=10)
                fig.colorbar(im, ax=ax, shrink=0.85, label=units)
        fig.suptitle(f"{long_name}{self._level_text()}, {self.period_picker.value}")
        fig.tight_layout()
        self.map_pane.show(fig)

    @staticmethod
    def _draw_map(ax, field, cmap, vmin, vmax):
        ax.set_visible(True)
        lon, lat = field["lon"].values, field["lat"].values
        im = ax.pcolormesh(lon, lat, np.asarray(field.values), cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        clon, clat = boundary_lines(COASTLINES, bool(np.nanmax(lon) > 180))
        ax.plot(clon, clat, color="#111111", linewidth=0.4)
        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(-90, 90)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([-60, -30, 0, 30, 60])
        ax.tick_params(labelsize=7)
        return im

    def _render_zonal(self):
        units, long_name = self._units()
        means = self._period_means(at_level=False)
        if not means:
            self.zonal_pane.show(None)
            return
        ref, diffs = self._differences(means)
        if all("level" not in f.dims for f in means.values()):
            self._render_zonal_profiles(means, ref, diffs, units, long_name)
        else:
            self._render_zonal_sections(means, ref, diffs, units, long_name)

    def _render_zonal_profiles(self, means, ref, diffs, units, long_name):
        ncols = 2 if diffs else 1
        fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 3.4), squeeze=False)
        models = list(self.results)
        for model, field in means.items():
            zm = cd.zonal_mean(field)
            axes[0, 0].plot(zm["lat"], zm, color=_model_color(models, model), label=model)
        axes[0, 0].set_title("Zonal mean")
        axes[0, 0].set_ylabel(units)
        axes[0, 0].legend(fontsize=8)
        if diffs:
            for model, diff in diffs.items():
                zm = cd.zonal_mean(diff)
                axes[0, 1].plot(zm["lat"], zm, color=_model_color(models, model),
                                label=f"{model} − {ref}")
            axes[0, 1].axhline(0, color="0.6", linewidth=0.8)
            axes[0, 1].set_title(f"Zonal mean difference from {ref}")
            axes[0, 1].legend(fontsize=8)
        for ax in axes.flat:
            ax.set_xlabel("Latitude")
            ax.set_xlim(-90, 90)
            ax.grid(alpha=0.3)
        fig.suptitle(f"{long_name}, {self.period_picker.value}")
        fig.tight_layout()
        self.zonal_pane.show(fig)

    def _render_zonal_sections(self, means, ref, diffs, units, long_name):
        means = {m: f for m, f in means.items() if "level" in f.dims}
        diffs = {m: d for m, d in diffs.items() if "level" in d.dims}
        ncols = min(2, max(len(means), len(diffs)))
        nrows = -(-len(means) // ncols) + (-(-len(diffs) // ncols) if diffs else 0)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.3 * nrows),
                                 squeeze=False)
        for ax in axes.flat:
            ax.set_visible(False)
        zms = {m: cd.zonal_mean(f) for m, f in means.items()}
        values = np.concatenate([np.asarray(z.values).ravel() for z in zms.values()])
        lo, hi = np.nanpercentile(values, [1, 99])
        slots = iter(axes.flat)
        for model, zm in zms.items():
            ax = next(slots)
            im = self._draw_section(ax, zm, "viridis", lo, hi)
            ax.set_title(model, fontsize=10)
            fig.colorbar(im, ax=ax, shrink=0.85, label=units)
        if diffs:
            for _ in range((-len(zms)) % ncols):
                next(slots)
            dzs = {m: cd.zonal_mean(d) for m, d in diffs.items()}
            values = np.concatenate([np.asarray(z.values).ravel() for z in dzs.values()])
            lim = float(np.nanpercentile(np.abs(values), 99)) or 1.0
            for model, dz in dzs.items():
                ax = next(slots)
                im = self._draw_section(ax, dz, "RdBu_r", -lim, lim)
                ax.set_title(f"{model} − {ref}", fontsize=10)
                fig.colorbar(im, ax=ax, shrink=0.85, label=units)
        fig.suptitle(f"Zonal mean {long_name}, {self.period_picker.value}")
        fig.tight_layout()
        self.zonal_pane.show(fig)

    @staticmethod
    def _draw_section(ax, zm, cmap, vmin, vmax):
        ax.set_visible(True)
        zm = zm.sortby("level")
        im = ax.pcolormesh(zm["lat"].values, zm["level"].values,
                           np.asarray(zm.transpose("level", "lat").values),
                           cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        ax.set_yscale("log")
        ax.set_ylim(float(zm["level"].max()), float(zm["level"].min()))
        ticks = [l for l in (1000, 850, 700, 500, 300, 200, 100, 50, 20, 10)
                 if zm["level"].min() <= l <= zm["level"].max()]
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylabel("hPa")
        ax.set_xlabel("Latitude")
        ax.set_xlim(-90, 90)
        ax.tick_params(labelsize=8)
        return im

    # --- layout --- #

    def panel(self):
        return pn.Column(
            pn.pane.Markdown(f"### {self.TITLE}"),
            pn.Row(self.compute_button, self.spinner, align="center"),
            self.status,
            pn.Row(self.period_picker, self.reference_picker, self.level_picker),
            self.note,
            self.series_pane.pane,
            self.map_pane.pane,
            self.zonal_pane.pane,
            pn.layout.Divider(),
            self.adf.panel(),
            sizing_mode="stretch_width",
            css_classes=["plot-container"],
        )


class AdfPanel:
    """Submit, follow and show an ADF job (see adfJob) for one model of the
    suite against a baseline."""

    POLL_MS = 30_000

    def __init__(self, dataset_key, entry):
        self.dataset_key = dataset_key
        self.suite_dir = entry.get("path") if "models" in entry else None
        models = entry.get("models", {})
        self.eligible = {m: meta for m, meta in models.items() if adfJob.adf_variables(meta)}

        self.model_picker = pn.widgets.Select(
            name="Model", options=sorted(self.eligible), width=200)
        self.baseline_picker = pn.widgets.Select(
            name="Baseline", options={label: key for key, label in adfJob.BASELINES.items()},
            width=320)
        self.submit_button = pn.widgets.Button(
            name="Submit ADF Job", button_type="primary", width=150)
        self.cancel_button = pn.widgets.Button(
            name="Cancel Job", button_type="default", width=110, visible=False)
        self.info = pn.pane.Markdown("")
        self.status = pn.pane.Markdown("")
        self.log = pn.pane.Markdown("", visible=False, sizing_mode="stretch_width")
        self.figure_picker = pn.widgets.Select(name="Figure", width=460, visible=False)
        self.figure_pane = FigurePane("ADF figure")
        self.figure_pane.pane.visible = False
        self.table_pane = pn.pane.DataFrame(None, visible=False, sizing_mode="stretch_width",
                                            index=False, float_format="{:.4g}".format)

        self.submit_button.on_click(self._on_submit)
        self.cancel_button.on_click(self._on_cancel)
        self.model_picker.param.watch(lambda e: self.refresh(), "value")
        self.baseline_picker.param.watch(lambda e: self.refresh(), "value")
        self.figure_picker.param.watch(self._on_figure, "value")
        self._figures = {}
        self._poller = None
        self.refresh()

    def _job(self):
        if not self.suite_dir or not self.model_picker.value:
            return None
        return adfJob.AdfJob(self.suite_dir, self.model_picker.value,
                             self.baseline_picker.value)

    def refresh(self):
        """Show what can be run for the selected model, and the state and
        results of its job, if it has one."""
        self.figure_picker.visible = self.figure_pane.pane.visible = False
        self.table_pane.visible = False
        self.log.visible = False
        self.cancel_button.visible = False

        unavailable = adfJob.adf_available()
        if self.suite_dir is None:
            self._block("*ADF runs on a simulation suite. Load one to use it.*")
            return
        if not self.eligible:
            self._block("*No model in this suite has output ADF can compare: it needs "
                        "CAM-style fields (CAMulator or CESM2-LE output, for instance).*")
            return
        if unavailable:
            self._block(f"*{unavailable}*")
            return

        model = self.model_picker.value
        meta = self.eligible[model]
        variables = adfJob.adf_variables(meta)
        years = adfJob.full_years(meta)
        lines = [f"**Variables:** {', '.join(f'{k} as {v}' for k, v in variables.items())}."]
        if years:
            span = f"{years[0]}" if len(years) == 1 else f"{years[0]}–{years[-1]}"
            lines.append(f"**Years:** {span} ({len(years)} full year{'s' * (len(years) > 1)}).")
            if self.baseline_picker.value == "cesm2le":
                by = adfJob.baseline_years(years)
                bspan = f"{by[0]}" if by[0] == by[1] else f"{by[0]}–{by[1]}"
                member = adfJob.cesm2le_member(self.suite_dir)
                lines.append(f"**Baseline:** CESM2-LE member {member}, {bspan}, from its "
                             "monthly output on GDEX"
                             + ("" if by == (years[0], years[-1]) else
                                " (CESM2-LE's historical runs end in 2014)") + ".")
        else:
            lines.append("**Needs at least one full calendar year:** ADF builds monthly "
                         "climatologies, so the run must cover January to December of at "
                         "least one year. This one runs "
                         f"{meta.get('stime', '?')[:10]} to {meta.get('etime', '?')[:10]}.")
        self.info.object = "\n\n".join(lines)
        self.submit_button.disabled = not years

        job = self._job()
        state = job.status()
        if state == "none":
            self.status.object = ""
            self.submit_button.name = "Submit ADF Job"
        elif state in ("queued", "running"):
            when = job.submitted_at()
            since = f", submitted {time.strftime('%H:%M', time.localtime(when))}" if when else ""
            self.status.object = (f"**Job {job.job_id} is {state}{since}.** Converting the "
                                  "output and running ADF takes roughly 20-40 minutes for a "
                                  "year. This page checks on it every 30 seconds; you can "
                                  "leave and come back.")
            self.submit_button.disabled = True
            self.cancel_button.visible = True
            self._show_log(job)
            self._start_polling()
        elif state == "failed":
            self.status.object = (f"**Job {job.job_id} failed** (exit status "
                                  f"{job.exit_status}). Its files are in `{job.dir}`.")
            self.submit_button.name = "Resubmit"
            self._show_log(job)
        else:
            self.status.object = (f"**ADF finished** (job {job.job_id}). Its website is at "
                                  f"`{job.website()}`; open it from the OnDemand file "
                                  "browser, or pick a figure below.")
            self.submit_button.name = "Rerun"
            self._show_results(job)

    def _block(self, text):
        self.info.object = text
        self.status.object = ""
        self.submit_button.disabled = True

    def _show_log(self, job):
        tail = job.log_tail()
        if tail:
            self.log.object = f"```\n{tail}\n```"
            self.log.visible = True

    def _show_results(self, job):
        self._figures = job.figures()
        if self._figures:
            labels = list(self._figures)
            # Open on a lat/lon map, the usual first look.
            first = next((l for l in labels if "LatLon" in l), labels[0])
            self.figure_picker.options = labels
            self.figure_picker.value = first
            self.figure_picker.visible = self.figure_pane.pane.visible = True
            self._on_figure(None)
        tables = job.tables()
        comp = [t for t in tables if t.name == "amwg_table_comp.csv"] or tables
        if comp:
            try:
                self.table_pane.object = pd.read_csv(comp[0])
                self.table_pane.visible = True
            except Exception:
                pass

    def _on_figure(self, event):
        path = self._figures.get(self.figure_picker.value)
        self.figure_pane.show_file(path, ADF_FIGURE_MAX_WIDTH)

    def _start_polling(self):
        if self._poller is not None:
            return
        me = weakref.ref(self)

        def poll():
            panel = me()
            job = panel._job() if panel is not None else None
            if job is None or job.status() not in ("queued", "running"):
                callback.stop()
                if panel is not None:
                    panel._poller = None
                    panel.refresh()
                return
            # Still going: refresh() updates the state (queued -> running)
            # and the log, and leaves this poller in place.
            panel.refresh()

        try:
            callback = pn.state.add_periodic_callback(poll, period=self.POLL_MS)
        except RuntimeError:
            return      # no server event loop (a script or test): no polling
        self._poller = callback

    def _on_submit(self, event):
        from inference.pbsJob import project_account
        job = self._job()
        if job is None:
            return
        account = project_account()
        if not account:
            self.status.object = ("**Couldn't find the project account** to charge the job "
                                  "to (INFERSTUDIO_ACCOUNT isn't set).")
            return
        meta = self.eligible[self.model_picker.value]
        try:
            script = job.write(meta, account)
            job_id = job.submit(script)
        except Exception as e:
            log_event("adf_submit", suite=self.dataset_key, model=self.model_picker.value,
                      baseline=self.baseline_picker.value, error=short_error(str(e)))
            self.status.object = f"**Couldn't submit the ADF job:** {e}"
            return
        log_event("adf_submit", suite=self.dataset_key, model=self.model_picker.value,
                  baseline=self.baseline_picker.value, job=job_id,
                  years=adfJob.full_years(meta))
        self.refresh()

    def _on_cancel(self, event):
        job = self._job()
        if job is None:
            return
        err = job.cancel()
        log_event("adf_cancel", suite=self.dataset_key, model=self.model_picker.value,
                  job=job.job_id, error=err)
        if err:
            self.status.object = f"**Couldn't cancel job {job.job_id}:** {err}"
            return
        self.refresh()

    def panel(self):
        return pn.Column(
            pn.pane.Markdown(
                "### ADF report (batch job)\n"
                "The [AMWG Diagnostics Framework](https://github.com/NCAR/ADF), the CAM "
                "team's standard climate evaluation, run on Casper's CPUs. The job "
                "converts the model's output to CAM monthly time series, then ADF "
                "compares its climatology with the baseline: maps, zonal and meridional "
                "means, polar maps, a Taylor diagram and a table of global means, "
                "collected in a website. The files go in the suite's `ADF` folder."),
            pn.Row(self.model_picker, self.baseline_picker),
            self.info,
            pn.Row(self.submit_button, self.cancel_button, align="center"),
            self.status,
            self.log,
            self.figure_picker,
            self.figure_pane.pane,
            self.table_pane,
            sizing_mode="stretch_width",
        )
