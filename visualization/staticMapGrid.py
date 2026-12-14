"""PlotGrid's maps for fields already in memory, such as the Climate
statistics' time means, rather than read from a suite one time step at a
time.

Everything about how the maps look and respond comes from PlotGrid, so they
behave as the Visualization tab's do: scroll to zoom and drag to pan (all
panels together), double-click to reset, a drag on a colorbar to rescale
and a double-click on it to reset, the cursor readout above the maps with
every panel's value under the cursor, longitudes that wrap around, the
sidebar's colormap, Min/Max and boundaries, and panels that widen with the
window. Only where the fields come from, and how their colour range is
worked out, are replaced here.

All panels form one column kind ("field"), so a colorbar drag rescales
them all together. A `symmetric` grid is a difference (a bias map): it
uses the Visualization tab's difference colormap, centred on zero, and
ignores the sidebar's colormap and Min/Max, as its difference panels do.
"""

from types import SimpleNamespace

import numpy as np
import holoviews as hv
from holoviews.operation.datashader import rasterize

from visualization.earth2StudioPlot import CANON_LAT, CANON_LON
from visualization.earth2StudioVars import LAT_NAMES, LON_NAMES, _resolve_dim
from visualization.plotGrid import (DIFF_CMAP, PlotGrid, _lon_pm180, _no_data,
                                    _schedule)


def _evenly_spaced(values):
    step = np.diff(np.asarray(values, dtype=float))
    return step.size > 0 and np.allclose(step, step[0], rtol=1e-3, atol=0)


class StaticMapGrid(PlotGrid):
    """A PlotGrid of fixed 2D fields, one panel each, two to a row."""

    def __init__(self, fields, state, header="", symmetric=False):
        """
        fields    : {panel title: DataArray (lat, lon)}, in display order
        state     : the PlotGridState it shares with the sidebar (see
                    app_layout.link_controls); one per session, outliving
                    every grid built on it, which teardown() detaches from
        header    : shown under the variable's name above the maps, where
                    the Visualization tab shows the valid time
        symmetric : a difference field - see the module docstring
        """
        self._symmetric = symmetric
        # PlotGrid reads a first field from the model directories to set
        # its extent; there are none here, so it falls back to the global
        # extent, which _element then corrects from the real fields.
        super().__init__(list(fields), model_dirs={}, state=state)
        self.models = list(fields)
        with self._fields_lock:
            for title, da in fields.items():
                self._fields[("field", title)] = self._prepare(da)
        state.header_text = header
        state.readout_rows = ((), ())
        self._refresh_field_clim()

    @staticmethod
    def _prepare(da):
        """(field, meta) as load_e2s_field gives them: dims named
        latitude/longitude, longitudes -180..180 like the Visualization
        tab's maps, and the FieldMeta fields PlotGrid reads."""
        lat, lon = _resolve_dim(da, *LAT_NAMES), _resolve_dim(da, *LON_NAMES)
        rename = {d: c for d, c in ((lat, CANON_LAT), (lon, CANON_LON)) if d != c}
        da = da.rename(rename).sortby(CANON_LAT).transpose(CANON_LAT, CANON_LON)
        da = _lon_pm180(da.sortby(CANON_LON), CANON_LON)
        meta = SimpleNamespace(
            lat_dim=CANON_LAT, lon_dim=CANON_LON,
            regular_grid=_evenly_spaced(da[CANON_LAT]) and _evenly_spaced(da[CANON_LON]))
        return da, meta

    # -- colour range: from the fields in memory -------------------------

    def _refresh_field_clim(self, sample_steps=3):
        """The fields' range (symmetric about zero for a difference), or
        the sidebar's Min/Max where they're set, as the Visualization
        tab's field panels do."""
        if self._torn_down:
            return
        if (not self._symmetric
                and (self.state.cmap_min != 0.0 or self.state.cmap_max != 0.0)):
            clim = (self.state.cmap_min, self.state.cmap_max)
        else:
            with self._fields_lock:
                values = [da.values[np.isfinite(da.values)]
                          for (kind, _), (da, _) in self._fields.items()]
            values = np.concatenate([v.ravel() for v in values] or [np.zeros(0)])
            if not values.size:
                return
            if self._symmetric:
                m = float(np.abs(values).max()) or 1.0
                clim = (-m, m)
            else:
                lo, hi = float(values.min()), float(values.max())
                clim = (lo, hi if hi > lo else lo + 1.0)
            self._auto_clims["field"] = (self._field_clim_key(), clim)
        _schedule(lambda: setattr(self.state, "field_clim", clim))

    def _refresh_diff_clim(self, sample_steps=3):
        pass

    # In memory, so quick: no background thread needed.
    def refresh_clims_async(self, sample_steps=3):
        self._refresh_field_clim()

    def refresh_field_clim_async(self, sample_steps=3):
        self._refresh_field_clim()

    def refresh_diff_clim_async(self, sample_steps=3):
        pass

    def _reset_clim(self, kind):
        self._refresh_field_clim()

    # -- layout -----------------------------------------------------------

    def layout(self):
        """As PlotGrid.layout, from the fields in memory: each panel
        rasterized, so zooming re-aggregates, and styled from the shared
        state, so the sidebar restyles it without rebuilding."""
        if self._layout is not None:
            return self._layout
        panels = []
        for title in self.models:
            with self._fields_lock:
                da, meta = self._fields[("field", title)]
            if _no_data(da):
                element = self._no_data_placeholder(title)
            else:
                cmap = DIFF_CMAP if self._symmetric else self.state.cmap
                element = self._element(da, meta, title=title, cmap=cmap)
            panel = rasterize(element, precompute=True)
            # A difference keeps its own colormap on the element - see
            # PlotGrid.layout on mixing static values with param references.
            if self._symmetric:
                panel = panel.apply.opts(clim=self.state.param.field_clim)
            else:
                panel = panel.apply.opts(clim=self.state.param.field_clim,
                                         cmap=self.state.param.cmap)
            stream = hv.streams.PointerXY(x=None, y=None, source=panel)
            stream.add_subscriber(lambda x=None, y=None: self._on_pointer("field", x, y))
            self._pointer_streams.append(stream)
            panels.append(panel)
        self._layout = hv.Layout(panels).cols(2).opts(shared_axes=True, toolbar=None)
        return self._layout
