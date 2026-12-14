# app_shell.py
"""The page frame - header, logos, job clock - and a slot for the app.

Kept free of the heavy imports (xarray, holoviews, the plotting and
inference modules) on purpose. panel_app.py serves this shell straight
away and only then builds the app into the slot (see build_content in
app_layout.py), from a pn.state.onload callback. Building the app inside
the first HTTP request took 30 s to several minutes - the first session
in a server also pays ~50 s of imports - and Open OnDemand's reverse
proxy gives up long before that, showing the user a Proxy Error.
"""
import base64
from functools import lru_cache
from pathlib import Path

import panel as pn

from job_status import job_clock, install_disconnect_notice
# Imported for its side effect: defines the app's custom components before
# the page is first rendered, so their models go out with it (see there).
import jsComponents  # noqa: F401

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


def loading_placeholder(message="Loading InferStudio…"):
    """What the slot shows until the app is built into it."""
    return pn.Column(
        pn.indicators.LoadingSpinner(value=True, size=48, color="primary",
                                     margin=(0, 0, 12, 0)),
        pn.pane.HTML(f"<div style='font-family:sans-serif;font-size:16px;"
                     f"color:#444;'>{message}</div>"),
        styles={"margin": "80px auto 0 auto", "align-items": "center"},
    )


def build_shell():
    """Return (template, slot): the served page, and the Column inside it
    that build_content's result goes into.

    The slot is a Column whose objects are replaced, rather than
    template.main itself: a template's areas are fixed once the page has
    been rendered, but a Column inside them updates live.
    """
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
    # comment above vis/inference/tabs in app_layout.build_content for why
    # stretch_both silently breaks this exact chain.
    slot = pn.Column(
        loading_placeholder(), sizing_mode="stretch_width",
        styles={"height": "100%", "overflow": "hidden"},
    )
    template.main[:] = [slot]

    # When the job hits its wall time the server dies with it, and the page
    # would otherwise just stop responding with no explanation. Installed
    # here, not with the app: it has to go out with the document itself.
    install_disconnect_notice()

    return template, slot
