#!/usr/bin/env python
# coding: utf-8

# InferStudio — launched automatically by NCAR's Open OnDemand "InferStudio"
# app (see template/script.sh.erb in NCAR/bc_InferStudio for the actual
# `panel serve` invocation, including the URL --prefix OOD requires).
#
# To run manually for local testing (outside OOD), from this directory:
#     panel serve panel_app.py --show

import sys
import traceback
from html import escape
from pathlib import Path

import panel as pn

from app_shell import build_shell

# The example suites shown at startup, rerun every night (see
# scripts/nightlyExamples.py): WeatherExample, every weather model from
# yesterday's analysis, and ClimateExample, every climate model.
DATA_DIR = Path("/glade/campaign/cisl/vast/pearse/InferStudioExamples/")

pn.extension(
    'modal',
    # styles.css is loaded here, not only by visualization/datasetPlot.py's
    # import-time pn.extension: Panel keeps raw_css per session, and a
    # module is imported once per server process, so that copy only ever
    # reached the first session. This file runs for every session.
    raw_css=[
        (Path(__file__).parent / "static" / "styles.css").read_text(),
        ".bk-btn-group { flex-wrap: wrap !important; max-width: 600px; }",
        ".bk-btn-group button { border-radius: 4px !important; margin: 2px; }",
    ],
    notifications=True,
)

# Serve the page frame at once and build the app into it afterwards, over
# the session's websocket. Building it inside this first HTTP request took
# from 30 s to several minutes, and Open OnDemand's reverse proxy times out
# well before that: the user got a Proxy Error instead of the app.
template, slot = build_shell()

# Bokeh puts this directory on sys.path only while it runs this script, and
# restores sys.path afterwards, so _load_app (run later, from onload) adds it
# back itself. Later sessions' runs then start with it already there.
_HERE = str(Path(__file__).resolve().parent)


def _load_app():
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    try:
        # Imported here, not at the top: the first session in a server
        # process pays ~50 s of imports (xarray, holoviews, earth2studio's
        # plotting and the inference modules), which must not be in the
        # HTTP request either.
        from app_layout import build_content
        slot[:] = [build_content(DATA_DIR)]
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        slot[:] = [pn.pane.HTML(
            "<div style='font-family:sans-serif;padding:20px;'>"
            "<h3>InferStudio failed to start</h3>"
            f"<pre style='white-space:pre-wrap'>{escape(tb)}</pre></div>",
            sizing_mode="stretch_width",
        )]


pn.state.onload(_load_app)
template.servable()
