# app_layout.py
import os
import base64
import warnings
import panel as pn
import param
import pandas as pd
import xarray as xr
from pathlib import Path
from functools import lru_cache, partial
from panel.theme.base import Inherit
from panel.widgets.button import _ButtonBase

from dimensions import LEV_NAME, PRES_NAME, MODEL_LEV_NAME, LAT_NAME, LON_NAME, resolve_nc_glob, vertical_dim

from visualization.datasetSelector2 import DatasetBrowser
from visualization.metadata import DatasetMetadata
from visualization.datasetPlot import DatasetPlot2, SharedPlotControls
from visualization.forecastStatsPanel import ForecastStatsPanel
from visualization.wb2StatsPanel import WB2StatsPanel
from visualization.climatePanel import ClimatePanel
from visualization.loadSuiteDialog import LoadSuiteDialog
from visualization.videoExport import VideoExportPanel
from visualization.plotGrid import (
    PlotGrid, PlotGridState, CLIM_UNSET, ASPECT, AUTOSIZE_TAG,
    PANEL_FRAME_WIDTH, MAX_PANEL_FRAME_WIDTH)
from visualization.earth2StudioPlot import close_dataset_cache

from inference.commandRunner import CommandRunner
from inference.inferenceTab import InferenceTab
from tabStyles import TAB_HEADER_CSS, BUSY_TAB_CSS, set_tab_busy
from job_status import job_clock, install_disconnect_notice
from usage_log import log_event, log_session_start, Debounced

# --- Static asset locations ------------------------------------------------
# Resolved relative to THIS module, not the process working directory, so the
# paths hold regardless of where `panel serve` is launched from (OOD's
# script.sh.erb does not necessarily cd into the repo root).
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOGO_DIR = _STATIC_DIR / "logo"

_MIME = {".png": "image/png", ".ico": "image/x-icon", ".svg": "image/svg+xml"}

@lru_cache(maxsize=None)
def logo_uri(name: str) -> str:
    """Embed a file from static/logo as a data URI (proxy-prefix safe).

    The trailing "#<filename>" fragment exists for Panel: its
    _get_favicon_type() dispatches on the string suffix of the favicon
    value and raises "favicon type not supported" for a bare data URI.
    The fragment satisfies that check and is discarded by the browser
    before the base64 payload is decoded.
    """
    path = _LOGO_DIR / name
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{_MIME[path.suffix.lower()]};base64,{data}#{path.name}"

def _resolve_dim(ds, *candidates):
    """Return the first candidate name that exists as a dimension in ds."""
    for name in candidates:
        if name in ds.sizes:
            return name
    return None

def _time_labels(times) -> list:
    """Format valid times as e.g. '2026-10-19 12:00 UTC'. cftime dates
    (CAMulator's calendars) format themselves; anything that isn't a date
    falls back to str()."""
    labels = []
    for t in times:
        try:
            t = t if hasattr(t, "strftime") else pd.Timestamp(t)
            labels.append(t.strftime("%Y-%m-%d %H:%M UTC"))
        except (TypeError, ValueError):
            labels.append(str(t))
    return labels

def scan_single_dataset(dataset_dir: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with xr.open_mfdataset(resolve_nc_glob(dataset_dir), engine="netcdf4", autoclose=True, data_vars='all') as ds:
            lat_dim = _resolve_dim(ds, LAT_NAME, "lat")
            lon_dim = _resolve_dim(ds, LON_NAME, "lon")

            # Pre-cf_convert earth2studio output has a size-1 `time` dim (the
            # init/cycle time) plus a separate `lead_time` dim holding the
            # actual forecast steps. Post-conversion, cf_convert collapses
            # those into a single `time` axis of VALID times, so this branch
            # only fires for legacy files. ERA5-style files never had
            # lead_time and step through `time` directly, same as converted
            # output does.
            has_lead_time = "lead_time" in ds.sizes and ds.sizes["lead_time"] > 1

            if has_lead_time:
                ntime = int(ds.sizes["lead_time"])
                init_time = ds.time.values[0]
                lead_times = ds.lead_time.values
                stime = str((init_time + lead_times.min()).astype("datetime64[s]"))
                etime = str((init_time + lead_times.max()).astype("datetime64[s]"))
                valid_times = init_time + lead_times
            else:
                ntime = len(ds.time)
                stime = str(ds.time.values[0].astype("datetime64[s]"))
                etime = str(ds.time.values[-1].astype("datetime64[s]"))
                valid_times = ds.time.values

            # CF-compliant files (post cf_convert.py) stack levels into a
            # real vertical dimension on each leveled variable - `pressure`,
            # or `model_level` for a model's own levels (CAMulator) -
            # rather than earth2studio's original flattened per-level
            # variable names (u100, u850, ...). Capture which variables
            # actually have this real dimension, the real coordinate
            # values, and which dimension it is, so the Level dropdown can
            # be populated and labelled correctly even though these
            # variable names no longer end in a digit
            # (parse_variable_groups can't detect levels from the name
            # alone for these).
            leveled_vars_cf = {}
            level_dims = {}
            for v in ds.data_vars:
                dim = vertical_dim(ds[v])
                if dim is not None and dim in ds.coords:
                    leveled_vars_cf[v] = sorted(float(x) for x in ds[dim].values.tolist())
                    level_dims[v] = dim

            # Classify by whether a variable actually spans levels, not by
            # raw dimension count. The count test worked only by accident:
            # pre-conversion, surface fields were
            # (time=1, lead_time, lat, lon) = 4 dims, same as leveled ones
            # once you count the flattened name as its own variable - so
            # msl/sp/t2m were landing in vars3d. Post-conversion the counts
            # happen to come out right (3 vs 4), but testing for the
            # vertical dimension says what is actually meant.
            if vertical_dim(ds) is not None:
                vars2d = [v for v in ds.data_vars if v not in level_dims]
                vars3d = [v for v in ds.data_vars if v in level_dims]
            else:
                # Legacy files have no vertical coordinate at all; fall back
                # to the original heuristic for those.
                vars2d = [v for v in ds.data_vars if len(ds[v].dims) <= 3]
                vars3d = [v for v in ds.data_vars if len(ds[v].dims) > 3]

            return {
                "path": str(dataset_dir),
                "ntime": ntime,
                "nlev": len(ds.get(LEV_NAME, [])) or int(ds.sizes.get(MODEL_LEV_NAME, 0)),
                "nplev": int(ds.sizes.get(PRES_NAME, 0)),
                "nlat": int(ds.sizes[lat_dim]) if lat_dim else 0,
                "nlon": int(ds.sizes[lon_dim]) if lon_dim else 0,
                "stime": stime,
                "etime": etime,
                "times": _time_labels(valid_times),
                "vars2d": sorted(vars2d),
                "vars3d": sorted(vars3d),
                "leveled_vars_cf": leveled_vars_cf,
                "level_dims": level_dims,
            }

def scan_simulation_suite(sim_dir: Path) -> dict:
    """Scan every model subdirectory under a simulation dir and combine
    them into a single metadata entry representing the whole suite."""
    model_meta = {}
    errors = {}
    for model_dir in sorted(p for p in sim_dir.iterdir() if p.is_dir()):
        try:
            model_meta[model_dir.name] = scan_single_dataset(model_dir)
        except Exception as e:
            errors[model_dir.name] = str(e)

    if not model_meta:
        raise RuntimeError(f"No scannable model outputs found under {sim_dir}")

    any_model = next(iter(model_meta.values()))
    # The Visualization time slider spans the longest model's run, so label
    # its steps with that model's times.
    longest = max(model_meta.values(), key=lambda m: m["ntime"])
    vars2d = sorted(set().union(*(m["vars2d"] for m in model_meta.values())))
    vars3d = sorted(set().union(*(m["vars3d"] for m in model_meta.values())))

    leveled_vars_cf = {}
    for m in model_meta.values():
        for var, levels in m.get("leveled_vars_cf", {}).items():
            leveled_vars_cf.setdefault(var, set()).update(levels)
    leveled_vars_cf = {k: sorted(v) for k, v in leveled_vars_cf.items()}
    level_dims = {}
    for m in model_meta.values():
        level_dims.update(m.get("level_dims", {}))

    return {
        "path": str(sim_dir),
        "models": model_meta,      # per-model breakdown: {model_name: {...}}
        "model_errors": errors,
        "ntime": any_model["ntime"],
        "nlev": any_model["nlev"],
        "nplev": any_model["nplev"],
        "nlat": any_model["nlat"],
        "nlon": any_model["nlon"],
        "stime": any_model["stime"],
        "etime": any_model["etime"],
        "times": longest.get("times", []),
        "vars2d": vars2d,
        "vars3d": vars3d,
        "leveled_vars_cf": leveled_vars_cf,
        "level_dims": level_dims,
    }

def dataset_dirs(data_dir):
    """The datasets under data_dir: its subdirectories, leaving out hidden
    ones (the nightly examples' .staging, for one)."""
    return [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]


def scan_datasets(data_dir):
    metadata = {}
    for d in dataset_dirs(data_dir):
        subdirs_with_nc = [
            sub for sub in d.iterdir()
            if sub.is_dir() and any(sub.glob("*.nc"))
        ]
        try:
            if subdirs_with_nc:
                metadata[d.name] = scan_simulation_suite(d)
            else:
                metadata[d.name] = scan_single_dataset(d)
        except Exception as e:
            print(f"Skipping {d.name}: {e}")
            continue
    return metadata


# --- Suite / control adapters ---------------------------------------------
# scan_simulation_suite already produces everything PlotGrid needs; these two
# helpers just reshape it, so the grid never has to know about the metadata
# dict's layout.

def model_dirs_for(entry: dict) -> dict:
    """{model name: directory} for a suite entry, or {} for a flat dataset.

    A flat dataset (ExampleDataset) has no "models" key - it's a single
    directory of .nc files with no per-model breakdown, which is why it
    still routes to DatasetPlot2 below rather than to the model grid.
    """
    return {name: Path(m["path"]) for name, m in entry.get("models", {}).items()}


# --- Button colours ------------------------------------------------------ #
# Primary buttons and toggles (Load Existing Suite, Download Video, the
# Inference tab's model/variable/time-step toggles, ...) use the header's
# navy. static/styles.css sets the primary colour itself; this covers what
# that can't reach: Panel's Bootstrap theme hard-codes Bootstrap blue for
# the primary button's border and hover/active states inside each button's
# shadow root, which only a stylesheet on the widget itself can override.
# _ButtonBase is the common parent of Button, Toggle, CheckButtonGroup and
# RadioButtonGroup, so this reaches every one of them.
_NAVY = "#091422"
_NAVY_HOVER = "#1d3450"
_BUTTON_STYLESHEET = f"""
.bk-btn-primary {{
  --bs-btn-bg: {_NAVY};
  --bs-btn-border-color: {_NAVY};
  --bs-btn-hover-bg: {_NAVY_HOVER};
  --bs-btn-hover-border-color: {_NAVY_HOVER};
  --bs-btn-active-bg: {_NAVY};
  --bs-btn-active-border-color: {_NAVY};
  --bs-btn-disabled-bg: {_NAVY};
  --bs-btn-disabled-border-color: {_NAVY};
  --bs-btn-focus-shadow-rgb: 9, 20, 34;
}}
/* An unselected outline toggle: navy outline and text, with a pale hover
   rather than a navy fill that would hide its dark label. */
:host(.outline) .bk-btn-primary:not(.bk-active) {{
  color: {_NAVY};
}}
:host(.outline) .bk-btn-primary:not(.bk-active):hover {{
  background-color: #DFEFF6;
  color: {_NAVY};
}}
"""
# Inherit keeps the theme's own button stylesheet (from Viewable's
# modifiers) ahead of this one; without it, this list replaces it.
pn.theme.Bootstrap.modifiers[_ButtonBase] = {
    "stylesheets": [Inherit, _BUTTON_STYLESHEET]}


# Sidebar width shared by the Visualization and Analysis tabs. The busy
# overlay pads its content by the same amount so its spinner lands in the
# middle of the plot card rather than the middle of the whole tab.
_SIDEBAR_WIDTH = 250

# Outline and accent edge for each section of the Visualization and
# Analysis sidebars, as on the Inference tab's settings boxes.
_SECTION_STYLES = {
    'border': '1px solid #cfd6de',
    'border-top': '4px solid #007bff',
    'border-radius': '6px',
}


def _sidebar_section(title, *objects, aside=None):
    """A titled, outlined group of sidebar controls. `aside`, if given,
    sits at the right-hand end of the title line."""
    heading = pn.pane.HTML(
        f"<h2 style='margin: 0; font-size: 14px; font-weight: bold;'>{title}</h2>",
        margin=(5, 5, 0, 5))
    if aside is not None:
        heading = pn.Row(heading, pn.HSpacer(), aside,
                         sizing_mode="stretch_width", margin=0)
    return pn.Column(
        heading,
        *objects,
        sizing_mode="stretch_width",
        margin=(10, 10, 0, 0),
        styles=_SECTION_STYLES,
    )


def _diff_busy_lines(diff_status, diff_pairs):
    """One "Computing difference between A and B..." line per pair in
    progress, or an empty list when nothing is computing."""
    return [
        f"Computing difference between {model} and {other}\u2026"
        for model, status in diff_status.items()
        if status == "computing" and (other := diff_pairs.get(model))
    ]

_DIFF_BUSY_NOTE = ("A full suite can take a minute. The Analysis and "
                   "Inference tabs are still available.")

def _busy_html(lines, note="", cancel=False):
    """Overlay HTML for a tab that is busy loading or computing.

    Empty string when `lines` is empty. Otherwise a translucent grey sheet
    with a large spinner, one bold line per entry in `lines` and an
    optional smaller `note` beneath, centred over the plot card. With
    `cancel`, a Cancel button follows; TabBusyOverlay reports its click.
    """
    if not lines:
        return ""
    text = "".join(
        f"<div class='diff-busy-text'>{line}</div>" for line in lines)
    note_html = f"<div class='diff-busy-note'>{note}</div>" if note else ""
    cancel_html = (
        "<button type='button' class='diff-busy-cancel' data-busy-cancel>"
        "Cancel</button>" if cancel else "")
    return (
        "<style>"
        "@keyframes diff-busy-spin{to{transform:rotate(360deg)}}"
        ".diff-busy{position:absolute;inset:0;display:flex;"
        "flex-direction:column;align-items:center;justify-content:center;"
        f"padding-left:{_SIDEBAR_WIDTH}px;box-sizing:border-box;"
        "background:rgba(233,236,239,0.78);cursor:wait;}"
        ".diff-busy-wheel{width:96px;height:96px;border-radius:50%;"
        "border:10px solid #cfd6de;border-top-color:#007bff;"
        "animation:diff-busy-spin 0.9s linear infinite;margin-bottom:24px;}"
        ".diff-busy-text{font-size:20px;font-weight:600;color:#1f2d3d;"
        "text-align:center;}"
        ".diff-busy-note{margin-top:8px;font-size:14px;color:#4a5866;}"
        ".diff-busy-cancel{margin-top:20px;padding:8px 28px;font-size:15px;"
        f"font-weight:600;color:#fff;background:{_NAVY};border:none;"
        "border-radius:4px;cursor:pointer;}"
        f".diff-busy-cancel:hover{{background:{_NAVY_HOVER};}}"
        ".diff-busy-cancel:disabled{opacity:0.65;cursor:wait;}"
        "</style>"
        "<div class='diff-busy' role='status' aria-live='polite'>"
        "<div class='diff-busy-wheel'></div>"
        f"{text}"
        f"{note_html}"
        f"{cancel_html}"
        "</div>"
    )

class _ShownDatasets(param.Parameterized):
    """The selection the tabs are actually showing, one tick behind the
    dataset browser's.

    Building a suite's plot grid and stats panel runs on the server thread,
    and Panel only flushes changes to the browser when the callback that
    made them returns - so a busy overlay shown in the same callback as the
    build would never reach the screen. Changing `loading` first and
    `datasets` on the next tick lets the overlay go out before the build
    starts.
    """

    datasets = param.List(default=[])
    # Name of the dataset being loaded, "" when idle.
    loading = param.String(default="")

class TabBusyOverlay(pn.custom.JSComponent):
    """Overlay that also makes the rest of its tab inert while shown.

    Covering the tab only stops the mouse - Tab-key focus and typing still
    reach the widgets underneath. So while `html` is non-empty, the
    component sets the `inert` attribute on its sibling elements (the tab
    content it's laid over), which takes them out of the focus order and
    blocks every kind of input, then clears it when `html` empties.
    Siblings are found through the shadow root because Bokeh renders each
    layout inside its own; the overlay's host sits in the same root as the
    content it covers.

    A button in `html` marked `data-busy-cancel` sends "cancel" to the
    callbacks registered with on_msg, and disables itself so it reads as
    in hand until the overlay clears.
    """

    html = param.String(default="")

    _esm = """
    export function render({ model, el }) {
      const box = document.createElement("div");
      el.appendChild(box);
      function sync() {
        const busy = model.html !== "";
        box.innerHTML = model.html;
        const cancel = box.querySelector("[data-busy-cancel]");
        if (cancel) {
          cancel.addEventListener("click", () => {
            cancel.disabled = true;
            cancel.textContent = "Cancelling\u2026";
            model.send_msg("cancel");
          });
        }
        const host = el.getRootNode().host;
        const parent = host && host.parentNode;
        if (!parent) return;
        for (const sib of parent.children) {
          if (sib !== host) sib.inert = busy;
        }
      }
      model.on("html", sync);
      // Layout may attach the host after render; re-sync once it has.
      requestAnimationFrame(sync);
      sync();
    }
    """

class WheelScrollPassthrough(pn.custom.JSComponent):
    """Lets the mouse wheel scroll the page anywhere over a plot except
    its map area.

    BokehJS's WheelZoomTool reports every wheel event over a figure as
    handled - even when the cursor is on an axis, the title, a margin or
    the colorbar, where zoom() does nothing - and Bokeh then cancels the
    event, so the page can't scroll while the cursor is anywhere over a
    plot. With the grid's plots stacked down the page, that left only
    narrow gaps to scroll from.

    One window-level capture listener, installed once per page, runs
    before Bokeh's own. For a wheel over a plot but outside its frame it
    stops the event reaching Bokeh without cancelling it, so the browser
    scrolls as it would over plain page content. Over the frame it does
    nothing and the wheel zooms as before. Being window-level, it covers
    plots created later (a new suite, a re-render) without re-wiring, and
    works when a plot scrolls under a cursor that hasn't moved.

    Plot views are looked up from each document's models and cached by
    their event layer (the element Bokeh listens on); the cache is only
    rebuilt when an event arrives over a layer it hasn't seen.
    """

    _esm = """
    export function render() {
      if (window.__inferstudioWheelPassthrough) { return; }
      window.__inferstudioWheelPassthrough = true;
      let views = new Map();   // events layer element -> plot view
      function rebuild() {
        views = new Map();
        for (const doc of window.Bokeh.documents) {
          for (const m of doc.all_models) {
            if (!("toolbar" in m && "renderers" in m && "left" in m)) { continue; }
            const v = window.Bokeh.index.find_one(m);
            if (v != null && v.canvas_view != null && v.frame != null) {
              views.set(v.canvas_view.events_el, v);
            }
          }
        }
      }
      window.addEventListener("wheel", (e) => {
        const layer = e.composedPath().find(
          (n) => n.classList != null && n.classList.contains("bk-events"));
        if (layer == null) { return; }
        if (!views.has(layer)) { rebuild(); }
        const view = views.get(layer);
        if (view == null) { return; }
        const r = layer.getBoundingClientRect();
        if (!view.frame.bbox.contains(e.clientX - r.left, e.clientY - r.top)) {
          e.stopPropagation();
        }
      }, { capture: true, passive: true });
    }
    """

class SliderTooltipClamp(pn.custom.JSComponent):
    """Keeps a slider's drag tooltip inside the area that shows it.

    Bokeh centres the tooltip over the handle, so near either end of the
    sidebar's time slider a long timestamp ran off the sidebar's edge and
    was clipped - off the screen, at the left end. While a slider is being
    dragged this shifts its tooltip sideways, every frame, just enough to
    sit inside the nearest clipping ancestor (and the window).

    One window-level capture listener, installed once per page, so it
    covers every slider, including ones created later. The shift uses the
    CSS `translate` property, which adds to the tooltip's own centring
    transform rather than replacing it.
    """

    _esm = """
    const PAD = 2;   // px kept clear of the clipping edge

    // Left and right edges of the visible area around el: the window,
    // narrowed by every ancestor that clips horizontally. Walks out
    // through Bokeh's shadow roots via their hosts.
    function clipEdges(el) {
      let left = 0, right = window.innerWidth;
      for (let n = el.parentNode || el.host; n != null; n = n.parentNode || n.host) {
        if (!(n instanceof Element)) { continue; }
        if (getComputedStyle(n).overflowX === "visible") { continue; }
        const r = n.getBoundingClientRect();
        left = Math.max(left, r.left + n.clientLeft);
        right = Math.min(right, r.left + n.clientLeft + n.clientWidth);
      }
      return [left, right];
    }

    function clamp(slider, edges) {
      for (const tip of slider.querySelectorAll(".noUi-tooltip")) {
        tip.style.translate = "";
        const r = tip.getBoundingClientRect();
        if (r.width === 0) { continue; }
        const [left, right] = edges;
        let dx = 0;
        if (r.left < left + PAD) { dx = left + PAD - r.left; }
        else if (r.right > right - PAD) { dx = right - PAD - r.right; }
        if (dx !== 0) { tip.style.translate = `${dx}px 0`; }
      }
    }

    export function render() {
      if (window.__inferstudioSliderTooltipClamp) { return; }
      window.__inferstudioSliderTooltipClamp = true;
      let dragging = false;
      window.addEventListener("pointerdown", (e) => {
        const slider = e.composedPath().find(
          (n) => n.classList != null && n.classList.contains("noUi-target"));
        if (slider == null) { return; }
        const edges = clipEdges(slider);
        dragging = true;
        // Bokeh shows the tooltip on the slider's own pointerdown, after
        // this capture listener, so the first clamp waits a frame.
        const tick = () => {
          clamp(slider, edges);
          if (dragging) { requestAnimationFrame(tick); }
        };
        requestAnimationFrame(tick);
      }, { capture: true, passive: true });
      const stop = () => { dragging = false; };
      window.addEventListener("pointerup", stop, { capture: true, passive: true });
      window.addEventListener("pointercancel", stop, { capture: true, passive: true });
    }
    """

class PlotGridAutoSize(pn.custom.JSComponent):
    """Grows the plot grid's maps to fill the window's width.

    The panels are fixed-size figures (see PANEL_FRAME_WIDTH in plotGrid):
    Bokeh's responsive sizing squeezed them into whatever the window left,
    clipping colorbars and the right-hand column. This keeps them fixed-size
    but picks the size in the browser - every figure tagged AUTOSIZE_TAG gets
    the same frame width, chosen so the grid just fills the scrolling main
    area, never below PANEL_FRAME_WIDTH (a narrower window still scrolls
    sideways, as before) or above MAX_PANEL_FRAME_WIDTH, and the height
    follows at ASPECT. The rasterized fields re-render at the new pixel
    size, since rasterize() tracks the figure's size.

    HoloViews only applies a figure's frame size when it is first drawn, so
    later re-renders (a time-slider step, a new difference) don't undo it.

    Runs on window resize, plus a once-a-second check that catches a new
    suite's grid or anything else that changes the available width. Both
    are cheap no-ops when the size is already right.
    """

    _esm = f"""
    const TAG = {AUTOSIZE_TAG!r};
    const MIN_W = {PANEL_FRAME_WIDTH}, MAX_W = {MAX_PANEL_FRAME_WIDTH};
    const ASPECT = {ASPECT};
    // Room left between the grid and the scroll area's right edge, for the
    // card's padding and border.
    const RIGHT_GAP = 36;

    function scroller(el) {{
      for (let n = el; n != null; n = n.parentNode || n.host) {{
        if (n instanceof Element) {{
          const ox = getComputedStyle(n).overflowX;
          if (ox === "auto" || ox === "scroll") {{ return n; }}
        }}
      }}
      return null;
    }}

    function fit() {{
      const figs = [];
      for (const doc of window.Bokeh.documents) {{
        for (const m of doc.all_models) {{
          if (!(m.tags || []).includes(TAG)) {{ continue; }}
          const v = window.Bokeh.index.find_one(m);
          if (v != null && v.el.isConnected && v.el.getBoundingClientRect().width > 0) {{
            figs.push({{ m, v }});
          }}
        }}
      }}
      if (figs.length === 0) {{ return; }}
      const grid = figs[0].v.parent;
      const main = scroller(figs[0].v.el);
      if (grid == null || main == null) {{ return; }}
      // Everything but the frames - axes, titles, colorbars, the gaps
      // between columns - measured from one layout pass, so the target
      // doesn't depend on whether that layout has caught up with the last
      // resize yet.
      const cols = new Map();   // column left edge -> [widest figure, most non-frame space]
      for (const {{ v }} of figs) {{
        const r = v.el.getBoundingClientRect();
        const key = Math.round(r.left);
        const [w, extra] = cols.get(key) || [0, 0];
        cols.set(key, [Math.max(w, r.width), Math.max(extra, r.width - v.frame.bbox.width)]);
      }}
      let colsWidth = 0, extras = 0;
      for (const [w, extra] of cols.values()) {{ colsWidth += w; extras += extra; }}
      const mr = main.getBoundingClientRect();
      const gr = grid.el.getBoundingClientRect();
      const gaps = gr.width - colsWidth;
      const avail = (mr.left + main.clientWidth - RIGHT_GAP) - (gr.left + main.scrollLeft);
      const cur = figs[0].m.frame_width;
      const want = Math.max(MIN_W, Math.min(MAX_W, Math.floor((avail - gaps - extras) / cols.size)));
      if (Math.abs(want - cur) < 4) {{ return; }}
      for (const {{ m }} of figs) {{
        m.frame_width = want;
        m.frame_height = Math.round(want / ASPECT);
      }}
      // A plot doesn't re-lay itself out when its frame size changes; this
      // recomputes the whole layout from the root, which also reports the
      // new inner size to the server so rasterize() re-renders to match.
      figs[0].v.invalidate_layout();
    }}

    export function render() {{
      if (window.__inferstudioPlotGridAutoSize) {{ return; }}
      window.__inferstudioPlotGridAutoSize = true;
      let timer = null;
      window.addEventListener("resize", () => {{
        clearTimeout(timer);
        timer = setTimeout(fit, 150);
      }});
      setInterval(fit, 1000);
    }}
    """

def link_controls(controls, state):
    """Bridge SharedPlotControls -> PlotGridState.

    SharedPlotControls is the single source of truth; PlotGridState exists
    because the grid's DynamicMap streams need a param object holding
    exactly the fields that should trigger a reload, and no others.

    Note the keys are NOT the same words as the values: the controls object
    predates the grid and uses var_name/level_value/colormap where the grid
    uses variable/level/cmap.
    """
    mapping = {
        "time_index": "time_index",
        "var_name": "variable",
        "level_value": "level",
        "level_dim": "level_dim",
        "colormap": "cmap",
        "cmap_min": "cmap_min",
        "cmap_max": "cmap_max",
        "boundaries": "boundaries",
    }

    def _coerce(dst, value):
        """Convert a widget value to the type PlotGridState declares.

        Necessary because the widgets yield whatever the widgets yield -
        the Level Select gives a string ("500") while leveled_vars_cf
        stores floats, and param.Integer rejects both. Doing this at the
        boundary keeps the coercion in one place; without it a ValueError
        is raised from inside a param watcher, which propagates out of
        whatever assignment triggered it (typically browser.checked_items)
        rather than showing up anywhere near the real cause.
        """
        if dst == "level":
            # level_value is 0, not None, for surface variables - see
            # SharedPlotControls._update_level_options. Passing 0 through
            # would make load_e2s_field try to select pressure=0.
            if value in (None, "", "None", 0):
                return None
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return None
        if dst == "time_index":
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0
        if dst == "cmap":
            # The sidebar's VAPOR colormaps aren't registered with
            # matplotlib, so a bare name would fail downstream. Resolve
            # through the controls' own name->Colormap dict, which is what
            # DatasetPlot2 does too.
            cm = getattr(controls, "_colormaps", {}).get(value)
            if cm is not None:
                return cm
            return value if isinstance(value, str) else "viridis"
        if dst in ("cmap_min", "cmap_max"):
            try:
                return float(value or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return value

    for src, dst in mapping.items():
        if not hasattr(controls, src):
            print(f"link_controls: SharedPlotControls has no {src!r} - skipping")
            continue
        # Push the current value across before wiring the watcher, so the
        # grid's first render already reflects the sidebar rather than the
        # PlotGridState defaults.
        setattr(state, dst, _coerce(dst, getattr(controls, src)))
        controls.param.watch(
            lambda ev, dst=dst: setattr(state, dst, _coerce(dst, ev.new)), src
        )


def build_app(data_dir):
    dataset_metadata = scan_datasets(data_dir)
    datasets = sorted(d.name for d in dataset_dirs(data_dir))
    browser = DatasetBrowser(datasets=datasets)
    meta_panel = DatasetMetadata(metadata=dataset_metadata)

    # The Analysis tab gets its own dataset browser widget (a Panel
    # component can't be embedded in two tabs' layouts at once), mirrored
    # two-way with `browser` so dataset selection is genuinely shared
    # between the Visualization and Analysis tabs rather than two
    # independent selections.
    stats_browser = DatasetBrowser(datasets=datasets)

    def _mirror(dst, attr):
        def _watcher(event):
            if getattr(dst, attr) != event.new:
                setattr(dst, attr, event.new)
        return _watcher

    browser.param.watch(_mirror(stats_browser, "checked_items"), "checked_items")
    browser.param.watch(_mirror(stats_browser, "active_dataset"), "active_dataset")
    stats_browser.param.watch(_mirror(browser, "checked_items"), "checked_items")
    stats_browser.param.watch(_mirror(browser, "active_dataset"), "active_dataset")

    controls = SharedPlotControls()
    controls.update_choices(browser.checked_items, dataset_metadata)

    # One PlotGridState for the whole session, outliving every PlotGrid built
    # against it. This is what lets the suite change without rebinding the
    # sidebar: binding watchers to a grid instance instead would leave a
    # stale watcher attached on every dataset switch, and they'd accumulate.
    grid_state = PlotGridState()
    link_controls(controls, grid_state)

    def _reflect_field_clim(event):
        """Push the suite grid's colour range back onto the sidebar's
        Min/Max boxes.

        link_controls only wires controls -> state, so PlotGrid's own
        auto-scaling (refresh_clims, run when the variable/level/dataset
        changes) and colorbar drags never reach the boxes the other
        direction - they'd sit at their initial 0.0 forever regardless of
        what the grid is actually plotting.

        Display-only (_set_displayed_*), so this never marks the range as
        user-fixed. It used to be skipped once the user had typed an
        explicit value, but a colorbar drag can now move the range away
        from that value, and the boxes should show what's on screen.
        """
        lo, hi = event.new
        if (lo, hi) == CLIM_UNSET:
            return
        controls._set_displayed_min(lo)
        controls._set_displayed_max(hi)

    grid_state.param.watch(_reflect_field_clim, "field_clim")

    def sync_active(event):
        meta_panel.active_key = event.new

    browser.param.watch(sync_active, 'active_dataset')

    # The variable/level/time choices follow the selection, but not from a
    # watcher on it: see _on_checked.

    DEFAULT_DATASET = "WeatherExample"
    if DEFAULT_DATASET in dataset_metadata:
        browser.checked_items = [DEFAULT_DATASET]
        browser.active_dataset = DEFAULT_DATASET
    elif DEFAULT_DATASET and DEFAULT_DATASET != "REPLACE_WITH_YOUR_FOLDER_NAME":
        print(f"Warning: default dataset {DEFAULT_DATASET!r} not found under {data_dir}")

    inference_tab = InferenceTab()

    def _on_new_output(event):
        sim_dir = Path(event.new)
        if not sim_dir.is_dir():
            if pn.state.notifications:
                pn.state.notifications.error(f"sim_dir not found: {sim_dir}", duration=0)
            return

        key = sim_dir.name
        try:
            dataset_metadata[key] = scan_simulation_suite(sim_dir)
        except Exception as e:
            if pn.state.notifications:
                pn.state.notifications.error(f"Could not scan {key}: {e}", duration=0)
            with open('/tmp/debug.log', 'a') as f:
                f.write(f"scan_simulation_suite failed for {key}: {e}\n")
            return
        for model, err in dataset_metadata[key].get("model_errors", {}).items():
            if pn.state.notifications:
                pn.state.notifications.error(f"Could not scan {key}/{model}: {err}", duration=0)

        try:
            meta_panel.metadata = dict(dataset_metadata)
            browser.add_datasets([key])
            stats_browser.add_datasets([key])
            if browser.checked_items != [key]:
                browser.checked_items = [key]
            browser.active_dataset = key
            tabs.active = 0
            if pn.state.notifications:
                pn.state.notifications.success(
                    f"Simulation suite '{key}' has finished and was added "
                    "to the Visualization tab.",
                    duration=0,
                )
        except Exception as e:
            # A failure anywhere in here (dataset-browser wiring, the plot
            # grid rebuild it triggers, ...) must not propagate back out of
            # this watcher: it's invoked synchronously from the Inference
            # tab's own completion callback, and an uncaught exception here
            # would abort that callback partway through, leaving the Run/
            # Cancel buttons and spinner stuck as if the run were still going.
            if pn.state.notifications:
                pn.state.notifications.error(
                    f"Scanned {key}, but couldn't load it into the "
                    f"Visualization tab: {e}", duration=0,
                )

    inference_tab.param.watch(_on_new_output, 'outputDirectory')

    # --- Load Existing Suite (Visualization tab) ---------------------- #
    # Lets a user browse to and select a simulation suite directory from
    # a PREVIOUS InferStudio session (rather than only ever seeing suites
    # produced in the current session), reusing the exact same
    # scan_simulation_suite/AIFS-Aurora-etc. scanning logic used for
    # freshly-completed inference runs above.
    def _scan_and_register_suite(path_str, dialog):
        """Shared scan+register logic for a "Load Existing Suite" dialog on
        either the Visualization or the Analysis tab. Both tabs' dataset
        browsers mirror each other (see _mirror above), so registering the
        new suite against `browser` here is enough for it to also appear,
        selected, on whichever tab's dialog wasn't used."""
        sim_dir = Path(path_str)

        if not sim_dir.is_dir():
            dialog.report_error(f"{sim_dir} is not a directory.")
            return

        key = sim_dir.name
        try:
            dataset_metadata[key] = scan_simulation_suite(sim_dir)
        except Exception as e:
            # scan_simulation_suite raises RuntimeError specifically when
            # no supported model (AIFS, Aurora, ...) output was found -
            # this is also where any other scan failure surfaces (e.g.
            # unreadable/corrupt files). Full detail (including the full
            # path) goes in the dialog's own inline error; the toast
            # notification is kept short deliberately, since Notyf-style
            # toasts have a fixed size and don't wrap/expand for long
            # text - putting the full path + exception text in the toast
            # was getting visually clipped.
            dialog.report_error(
                f"Could not load a simulation suite from {sim_dir}: {e}"
            )
            if pn.state.notifications:
                pn.state.notifications.error(
                    f"Could not load suite from {key} \u2014 see dialog for details.",
                    duration=0,
                )
            return

        for model, err in dataset_metadata[key].get("model_errors", {}).items():
            if pn.state.notifications:
                pn.state.notifications.error(f"Could not scan {key}/{model}: {err}", duration=0)

        meta_panel.metadata = dict(dataset_metadata)
        browser.add_datasets([key])
        stats_browser.add_datasets([key])
        if browser.checked_items != [key]:
            browser.checked_items = [key]
        browser.active_dataset = key
        dialog.close()
        if pn.state.notifications:
            pn.state.notifications.info(f"Loaded suite: {key}", duration=0)

    load_suite_dialog = LoadSuiteDialog(
        start_path=Path(f"/glade/derecho/scratch/{os.environ['USER']}"),
        on_select=lambda path_str: _scan_and_register_suite(path_str, load_suite_dialog),
    )
    # Match the Datasets checkbox panel's width exactly: that panel is
    # sizing_mode="stretch_width" with margin=(0, 10, 0, 0) (a 10px right
    # margin - see DatasetBrowser._column in datasetSelector2.py), so
    # giving this button the identical sizing_mode + right margin makes
    # both stretch to the exact same effective width within the sidebar.
    load_suite_dialog.open_button.sizing_mode = "stretch_width"
    load_suite_dialog.open_button.margin = (10, 10, 0, 0)

    stats_load_suite_dialog = LoadSuiteDialog(
        start_path=Path(f"/glade/derecho/scratch/{os.environ['USER']}"),
        on_select=lambda path_str: _scan_and_register_suite(path_str, stats_load_suite_dialog),
    )
    stats_load_suite_dialog.open_button.sizing_mode = "stretch_width"
    stats_load_suite_dialog.open_button.margin = (10, 10, 0, 0)

    # Holds whatever is currently on screen - a PlotGrid for a simulation
    # suite, or a DatasetPlot2 for a flat single dataset. A dict rather than
    # a bare local because plot_grid (a closure) rebinds it on every dataset
    # change, and the video exporter needs to see the new value.
    _active_plot = {"obj": None}

    # Sidebar container for the per-model difference selectors. These used to
    # sit under each model's plot card; hv.Layout can't host Panel widgets
    # between its panels, so they live here alongside the other field
    # controls. Repopulated by plot_grid on every dataset change.
    # Shown in the Differences section until a suite with models to
    # difference is loaded.
    diff_hint = pn.pane.HTML(
        "<div style='padding:10px; font-family: sans-serif;'>"
        "<i>Load a suite with two or more models</i></div>")
    diff_slot = pn.Column(diff_hint, sizing_mode="stretch_width", margin=(0, 10, 0, 0))

    shown = _ShownDatasets(datasets=list(browser.checked_items))
    controls.update_choices(shown.datasets, dataset_metadata)
    # Bumped on every selection change, so a superseded selection's
    # pending build is skipped instead of run and thrown away.
    _load_token = {"n": 0}

    def _show(datasets):
        """Show `datasets`: detach the grid on screen, then update the
        controls' choices for the new selection, then build its tabs.

        In that order because the controls are linked to the grid: changing
        the variable, level or time while the outgoing grid is attached has
        it reload every one of its fields and recompute its colour limits -
        seconds of work for a suite nobody is looking at any more.
        """
        if datasets == shown.datasets:
            # Already showing (a selection changed and changed back before
            # its build ran): nothing would rebuild the grid torn down below.
            return
        prev = _active_plot.get("obj")
        if hasattr(prev, "teardown"):
            prev.teardown()
        controls.update_choices(datasets, dataset_metadata)
        shown.datasets = datasets

    def _on_checked(event):
        # Only the busy overlay is changed here, so it reaches the browser
        # as soon as this returns; everything slow happens on the next tick
        # (see _ShownDatasets).
        new = list(event.new)
        _load_token["n"] += 1
        token = _load_token["n"]
        if not new:
            # Nothing to build - the tabs just show a prompt.
            shown.loading = ""
            _show(new)
            return
        shown.loading = new[0]

        def apply():
            if token != _load_token["n"]:
                return
            try:
                _show(new)
            finally:
                if token == _load_token["n"]:
                    shown.loading = ""

        pn.state.execute(apply, schedule=True)

    browser.param.watch(_on_checked, "checked_items")

    # Usage logging: what's on the Visualization tab, once the user has
    # settled on it. The time step is left out - scrubbing it would log a
    # record per step.
    log_view = Debounced("view")

    def _log_view(*_):
        if not shown.datasets:
            return
        ds = shown.datasets[0]
        log_view(
            dataset=ds,
            models=sorted(model_dirs_for(dataset_metadata.get(ds, {}))),
            variable=controls.var_name,
            level=controls.level_value or None,
            level_dim=controls.level_dim,
            differences={a: b for a, b in grid_state.diff_pairs.items() if b},
            colormap=controls.colormap,
            boundaries=controls.boundaries,
        )

    shown.param.watch(_log_view, "datasets")
    controls.param.watch(_log_view, ["var_name", "level_value", "colormap", "boundaries"])
    grid_state.param.watch(_log_view, "diff_pairs")

    @pn.depends(shown.param.datasets)
    def plot_grid(datasets):
        # Detach the outgoing grid before building its replacement. Its
        # streams stay subscribed to the shared grid_state otherwise, so it
        # would keep loading fields from the previous suite on every slider
        # tick and race the new grid over the readout.
        prev = _active_plot.get("obj")
        if hasattr(prev, "teardown"):
            prev.teardown()

        if not datasets:
            _active_plot["obj"] = None
            diff_slot.objects = [diff_hint]
            return pn.pane.Markdown("### Select one or more datasets")

        ds = datasets[0]
        entry = dataset_metadata.get(ds, {})
        model_dirs = model_dirs_for(entry)

        if not model_dirs:
            # Flat dataset (no per-model subdirectories) - there are no model
            # pairs to difference and no grid to link, so this keeps the
            # original single-plot path.
            plot = DatasetPlot2(controls=controls, dataset=ds, metadata=dataset_metadata)
            _active_plot["obj"] = plot
            diff_slot.objects = [diff_hint]
            return plot.panel()

        grid = PlotGrid(
            models=list(model_dirs),
            model_dirs=model_dirs,
            state=grid_state,
        )
        # ntime already came out of the scan, so the forecast length is set
        # without touching the filesystem again.
        grid.set_time_bounds(entry.get("ntime", 1))
        # Open on WXFormer's first step with data, not its empty first one.
        start = grid.first_step()
        if start and controls.time_index < start:
            controls.time_slider.value = start
        _active_plot["obj"] = grid
        diff_slot.objects = [grid.diff_selectors()]
        grid.refresh_clims_async()
        return grid.card(title=ds)

    # Which Analysis sub-tab is showing, kept across the rebuild on each
    # dataset change.
    _stats_tab = {"active": 0}
    # Stats panels computing right now, for the Analysis tab's spinner.
    # Kept by id rather than per rebuild: a panel replaced by a dataset
    # change finishes its compute in the background, and clears itself.
    _stats_busy = set()
    _main_tabs = {}     # "tabs", once the main tabs exist

    def _sync_tab_spinners(*_):
        """Spinner on each main tab that's computing: Visualization while a
        dataset loads, a difference computes or a video exports;
        Analysis while a dataset loads or stats compute; Inference while
        a run is going."""
        tabs = _main_tabs.get("tabs")
        if tabs is None:
            return
        diffing = any(st == "computing" for st in grid_state.diff_status.values())
        set_tab_busy(tabs, 0, bool(shown.loading) or diffing or video_export.busy)
        set_tab_busy(tabs, 1, bool(shown.loading) or bool(_stats_busy))
        set_tab_busy(tabs, 2, inference_tab.busy)

    @pn.depends(shown.param.datasets)
    def stats_reactive(datasets):
        if not datasets:
            return pn.pane.Markdown("### Select one or more datasets")
        ds = datasets[0]
        basic = ForecastStatsPanel(
            controls=controls, dataset_key=ds, metadata=dataset_metadata)
        wb2 = WB2StatsPanel(
            controls=controls, dataset_key=ds, metadata=dataset_metadata)
        climate = ClimatePanel(
            controls=controls, dataset_key=ds, metadata=dataset_metadata)
        tabs = pn.Tabs(
            ("Basic", basic.panel()),
            ("credit-verify", wb2.panel()),
            ("Climate", climate.panel()),
            active=_stats_tab["active"],
            sizing_mode="stretch_width",
            stylesheets=[TAB_HEADER_CSS, BUSY_TAB_CSS],
        )
        tabs.param.watch(lambda e: _stats_tab.update(active=e.new), "active")

        def _on_spin(event, panel, index):
            set_tab_busy(tabs, index, event.new)
            (_stats_busy.add if event.new else _stats_busy.discard)(id(panel))
            _sync_tab_spinners()

        for i, panel in enumerate((basic, wb2, climate)):
            panel.spinner.param.watch(partial(_on_spin, panel=panel, index=i), "value")
        return tabs

    # Export Video - sweeps the shared time index across the full forecast
    # and encodes the current rendering to MP4 with ffmpeg.
    #
    # NOTE: with the grid now rendered by Bokeh client-side, there are no
    # server-side image buffers to capture. VideoExportPanel must render its
    # own frames via earth2StudioPlot.plot_e2s_field (retained for exactly
    # this reason) using the spec returned by PlotGrid.frame_spec().
    def _suite_dir():
        if not shown.datasets:
            return None
        return dataset_metadata.get(shown.datasets[0], {}).get("path")

    video_export = VideoExportPanel(
        controls, lambda: _active_plot["obj"], _suite_dir)

    sidebar = pn.Column(
        video_export.open_button,
        video_export.modal,
        _sidebar_section("Datasets", browser.panel,
                         load_suite_dialog.open_button, load_suite_dialog.modal),
        _sidebar_section("Time", controls.time_panel(),
                         aside=controls.time_count()),
        _sidebar_section("Variable", controls.variable_panel()),
        _sidebar_section("Differences", diff_slot),
        _sidebar_section("Metadata", meta_panel.panel),
        width=_SIDEBAR_WIDTH,
        # Its own bounded scrollbar too - same reasoning as vis/main below:
        # sizing_mode stays default (Bokeh doesn't fight the height here
        # since nothing asks it to manage that axis), height:100% resolves
        # against vis's real box, and this is what keeps a long dataset
        # list from pushing vis's own content past its box (which vis's
        # overflow:hidden would otherwise just clip invisibly instead of
        # making reachable via a scrollbar). overflow-x is hidden because
        # overflow-y:auto would otherwise turn it to auto as well, and the
        # controls are laid out to fit the width, so a few pixels of
        # overhang only added a useless horizontal scrollbar.
        styles={"height": "100%", "overflow-y": "auto", "overflow-x": "hidden"},
    )
    main = pn.Column(
        pn.panel(plot_grid, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
        css_classes=["main-content"],
        # height/overflow set here directly, not just via the .main-content
        # class: Bokeh 3 renders each layout model (this Column included)
        # inside its own shadow root, and raw_css (how static/styles.css
        # gets loaded) is injected as one global <style> tag in the page's
        # light-DOM <head> - it never crosses into a shadow root, so
        # .main-content's height/overflow rules were silently inert here
        # (confirmed empirically: computed overflow-y stayed "visible").
        # `styles=` instead sets a genuine inline style on this element's
        # own node, immune to that boundary - same fix already applied to
        # vis/inference/sidebar/tabs above.
        #
        # overflow-x too: the plot grid is fixed-size (see PlotGrid), so a
        # narrow window scrolls it sideways here instead of clipping it.
        styles={"height": "100%", "overflow-y": "auto", "overflow-x": "auto"},
    )
    # height:100% here, NOT 100vh - and sizing_mode="stretch_width" NOT
    # stretch_both/stretch_height. That second part matters as much as the
    # first: "stretch_both" hands height control to Bokeh's own JS layout
    # solver, which computes each LayoutDOM's height from its CHILDREN's
    # natural content size (it has no way to see #main's actual box, which
    # is a plain templated div, not something Bokeh's resize machinery
    # tracks) - measured via Playwright, a stretch_both wrapper here came
    # out at a JS-computed 1260px tall against an 810px-tall #main, because
    # Bokeh's layout pass sets an explicit inline `style.height` on every
    # pass, silently clobbering whatever percentage we'd set via `styles=`
    # on that same element. stretch_width leaves the height axis alone, so
    # our own CSS height:100% is what actually applies - the same pattern
    # `.main-content` (below) already used successfully.
    #
    # With that, #main's real box (see bootstrap.html/bootstrap.css:
    # #container is vh-100 + overflow-hidden, #content and #main are
    # height:100%, #main additionally has its own overflow-y:auto) finally
    # reaches these panes correctly: 100% now resolves to #main's true
    # height instead of an oversized intrinsic one, so the tab bar (a
    # sibling within that same non-scrolling chain) never gets carried off
    # by an internal scroll, and each pane's own overflow-y:auto is what
    # scrolls - not #main, and not the page.
    vis_content = pn.Row(sidebar, main, sizing_mode="stretch_width",
                         styles={"height": "100%", "overflow": "hidden"})

    # Greys out and locks the whole Visualization tab while a difference
    # computes or a newly selected dataset loads. The small header spinner was the only other sign, and it was
    # easy to miss; the old in-card spinner still left the sidebar live, so
    # the user could change the variable or pick another pair mid-run.
    # Absolutely positioned over vis_content rather than swapped in for it,
    # so the tab keeps its layout underneath and nothing reflows when the
    # computation finishes. Lives inside the tab, so Analysis and
    # Inference stay usable.
    diff_busy_overlay = TabBusyOverlay(
        visible=False,
        margin=0,
        styles={
            "position": "absolute", "top": "0", "left": "0",
            "width": "100%", "height": "100%", "z-index": "1000",
        },
    )

    # The same overlay covers the Analysis tab while a newly selected
    # dataset loads; both tabs rebuild on a selection change.
    stats_busy_overlay = TabBusyOverlay(
        visible=False,
        margin=0,
        styles=dict(diff_busy_overlay.styles),
    )

    def _sync_busy(*_):
        if shown.loading:
            lines = [f"Loading dataset {shown.loading}\u2026"]
            html = _busy_html(lines)
            stats_html = html
        else:
            html = _busy_html(
                _diff_busy_lines(grid_state.diff_status, grid_state.diff_pairs),
                _DIFF_BUSY_NOTE,
                cancel=True,
            )
            stats_html = ""
        diff_busy_overlay.html = html
        diff_busy_overlay.visible = bool(html)
        stats_busy_overlay.html = stats_html
        stats_busy_overlay.visible = bool(stats_html)

    grid_state.param.watch(_sync_busy, ["diff_status", "diff_pairs"])

    def _cancel_diffs(event):
        # on_msg hands over the DataEvent, not the bare message.
        plot = _active_plot.get("obj")
        if event.data == "cancel" and hasattr(plot, "cancel_diffs"):
            plot.cancel_diffs()

    diff_busy_overlay.on_msg(_cancel_diffs)
    shown.param.watch(_sync_busy, "loading")

    vis = pn.Column(
        vis_content, diff_busy_overlay,
        WheelScrollPassthrough(width=0, height=0, margin=0),
        SliderTooltipClamp(width=0, height=0, margin=0),
        PlotGridAutoSize(width=0, height=0, margin=0),
        sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden",
                "position": "relative"},
    )
    inference = pn.Column(
        inference_tab.panel(),
        sizing_mode="stretch_width",
        styles={"height": "100%", "overflow-y": "auto"},
    )

    statistics_sidebar = pn.Column(
        _sidebar_section("Datasets", stats_browser.panel,
                         stats_load_suite_dialog.open_button, stats_load_suite_dialog.modal),
        _sidebar_section("Variable", controls.stats_panel()),
        _sidebar_section("Metadata", meta_panel.panel),
        width=_SIDEBAR_WIDTH,
        styles={"height": "100%", "overflow-y": "auto", "overflow-x": "hidden"},
    )
    statistics_main = pn.Column(
        pn.panel(stats_reactive, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
        css_classes=["main-content"],
        styles={"height": "100%", "overflow-y": "auto"},
    )
    statistics_content = pn.Row(
        statistics_sidebar, statistics_main, sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden"},
    )
    statistics = pn.Column(
        statistics_content, stats_busy_overlay,
        sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden",
                "position": "relative"},
    )

    log_session_start()
    log_event("page_open")

    tabs = pn.Tabs(
        ("Visualization", vis),
        ("Analysis", statistics),
        ("Inference", inference),
        # stretch_width, not stretch_both - see the comment above. Height
        # comes from the .bk-tabs-content rule below instead.
        sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden"},
        stylesheets=[TAB_HEADER_CSS, BUSY_TAB_CSS, """
            .bk-tabs-content {
                border: 1px solid #ccc; padding: 10px; box-sizing: border-box;
                flex: 1 1 auto; min-height: 0; overflow: hidden;
            }
        """],
    )
    tab_names = ["Visualization", "Analysis", "Inference"]
    tabs.param.watch(lambda e: log_event("tab", tab=tab_names[e.new]), "active")

    # A notification belongs to what the user was doing; once they move to
    # another tab it's stale, and most are shown with duration=0 so they'd
    # otherwise sit there until closed by hand. A notification raised as
    # part of a tab switch (e.g. "suite finished" switching to
    # Visualization) is shown after this runs, so it survives.
    def _clear_notifications(_event):
        if pn.state.notifications:
            pn.state.notifications.clear()

    tabs.param.watch(_clear_notifications, "active")
    _main_tabs["tabs"] = tabs

    # Busy spinners on the tab titles.
    shown.param.watch(_sync_tab_spinners, "loading")
    grid_state.param.watch(_sync_tab_spinners, "diff_status")
    video_export.param.watch(_sync_tab_spinners, "busy")
    inference_tab.param.watch(_sync_tab_spinners, "busy")
    _sync_tab_spinners()
    # `title` now only drives the browser tab text - the header title text is
    # supplied by the wordmark image below, so it is no longer set to "".
    template = pn.template.BootstrapTemplate(
        title="InferStudio",
        favicon=logo_uri("favicon.ico"),
        header_background="#091422",
        busy_indicator=None,
    )
    # InferStudio wordmark, replacing the plain-text HTML title pane. The
    # HSpacer takes over the layout job the old pane's stretch_width was
    # doing - pushing the spinner and NSF NCAR logo to the right edge.
    template.header.append(
        pn.pane.PNG(
            str(_LOGO_DIR / "wordmark_dark.png"),
            height=64,
            width=161,
            sizing_mode="fixed",
            margin=(5, 0, 5, 10),
        )
    )
    template.header.append(pn.layout.HSpacer())
    busy_spinner = pn.indicators.LoadingSpinner(
        value=False, width=20, height=20, color="light",
        margin=(10, 10, 10, 0),
    )
    # Documentation and GitHub Discussions links. Both live in one pane with
    # an explicit width: Panel sizes an HTML pane's box independently of its
    # text, so separate panes let the longer label spill over its
    # neighbours instead of pushing them aside.
    _link_style = (
        'style="display:inline-flex;align-items:center;gap:7px;'
        'color:#DFEFF6;font-size:14px;font-weight:500;'
        'text-decoration:none;white-space:nowrap;"'
    )
    _icon_attrs = (
        'width="16" height="16" viewBox="0 0 16 16" fill="none" '
        'stroke="currentColor" stroke-width="1.4" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true"'
    )
    template.header.append(
        pn.pane.HTML(
            '<div style="display:flex;align-items:center;'
            'justify-content:flex-end;gap:24px;">'
            '<a href="https://inferstudio.readthedocs.io/" target="_blank" '
            f'rel="noopener" title="InferStudio documentation" {_link_style}>'
            f'<svg {_icon_attrs}>'
            '<path d="M2 2.5h4a2 2 0 0 1 2 2v9a1.5 1.5 0 0 0-1.5-1.5H2z"/>'
            '<path d="M14 2.5h-4a2 2 0 0 0-2 2v9a1.5 1.5 0 0 1 1.5-1.5H14z"/>'
            '</svg>Docs</a>'
            '<a href="https://github.com/NCAR/InferStudio/discussions" '
            'target="_blank" rel="noopener" '
            'title="Ask questions and share feedback on GitHub Discussions" '
            f'{_link_style}>'
            f'<svg {_icon_attrs}>'
            '<path d="M2.5 3h11a1 1 0 0 1 1 1v6.5a1 1 0 0 1-1 1H7l-3 2.5v-2.5'
            'H2.5a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/>'
            '</svg>Questions &amp; Feedback</a>'
            '</div>',
            width=280,
            sizing_mode="fixed",
            # The header row is a non-wrapping flex row whose items all
            # default to flex-shrink:1, so on narrower windows the browser
            # squeezed this pane below its content and the labels ran under
            # the spinner and logos. Pin it at its full width.
            styles={
                "display": "flex", "align-items": "center", "height": "100%",
                "flex-shrink": "0", "min-width": "280px",
            },
            margin=(0, 40, 0, 0),
        )
    )
    pn.state.sync_busy(busy_spinner)
    # Remaining wall time of the OOD job, next to the spinner. Absent when
    # running outside OOD, where there's no wall time.
    clock = job_clock(margin=(0, 20, 0, 0), styles={
        "display": "flex", "align-items": "center", "height": "100%",
        "flex-shrink": "0",
    })
    if clock is not None:
        template.header.append(clock)
    template.header.append(busy_spinner)
    template.header.append(
        pn.pane.PNG(
            str(_STATIC_DIR / "nsf_ncar_logo_padded.png"),
            # In a new tab, like the Docs and Questions links: following it
            # in this one would leave the running session.
            link_url="https://ncar.ucar.edu/",
            target="_blank",
            alt_text="NSF NCAR",
            height=45,
            width=534,
            sizing_mode="fixed",
            margin=(5, 0, 5, 0),
        )
    )
    # stretch_width + explicit CSS height:100%, not stretch_both - see the
    # comment above vis/inference/tabs for why stretch_both silently
    # breaks this exact chain.
    template.main[:] = [pn.Column(
        tabs, sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden"},
    )]

    # Deferred via pn.state.onload rather than called directly here:
    # pn.state.notifications requires the browser session to be fully
    # connected before it can actually display anything client-side.
    # Calling .info(...) synchronously at this point in build_app() runs
    # before that connection is guaranteed to be live, so the message was
    # being silently dropped - this is why the welcome message never
    # appeared on initial launch, while the (unrelated) notification fired
    # from _on_new_output above worked fine, since by the time an
    # inference run completes the session has obviously been live for a
    # while already.
    def _show_welcome():
        if pn.state.notifications:
            pn.state.notifications.info(
                "Welcome to InferStudio.<br><br>"
                "You are currently viewing information from "
                "an example dataset. To run your own AI weather model inference, go "
                "to the Inference tab.<br><br> Then select your desired parameters, click "
                "\"Run Inference,\" and your simulation suite will be viewable from here."
                "<br><br><br>",
                duration=0,
            )

    pn.state.onload(_show_welcome)

    # When the job hits its wall time the server dies with it, and the page
    # would otherwise just stop responding with no explanation.
    install_disconnect_notice()

    # earth2StudioPlot holds datasets open (dask-backed) so the grid's
    # DynamicMap callbacks don't reopen an mfdataset on every slider tick.
    # Release the file handles when the session ends - on a long-lived OOD
    # server these would otherwise accumulate across sessions.
    pn.state.on_session_destroyed(lambda ctx: close_dataset_cache())

    return template

# To drop jupyter in the future:
if __name__ == "__main__": build_app(DATA_DIR).servable()
