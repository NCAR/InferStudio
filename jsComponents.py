# jsComponents.py
"""InferStudio's custom browser-side components, and the plot geometry
PlotGridAutoSize's JS is built from.

Kept in one light module (panel and param only) because Bokeh has to know
every custom component class before a page's first render: a page only
gets the JS model definitions of the classes that exist when it's first
served, and one built into the page afterwards fails in the browser with
"could not resolve type". app_shell imports this module so the classes
exist before the page frame goes out, while the rest of the app - which
uses them - is only imported and built afterwards (see panel_app.py).
"""
import panel as pn
import param


# --- Plot geometry ---------------------------------------------------------
# Panels are fixed-size rather than responsive. Responsive panels shrank to
# whatever width the window left over after the sidebar, which made the maps
# tiny and - because Bokeh sizes the colorbar and axis labels OUTSIDE the
# responsive box - clipped the colorbar annotations and the right-hand
# column. Fixed frames keep the maps legible; the main area scrolls
# horizontally (see app_layout's `main`) when they don't fit.
#
# frame_width/frame_height size the data area only, so the colorbar, its
# label and the axes are added around it at their natural size and are
# never squeezed. The 2:1 ratio matches GLOBAL_EXTENT. This sets the
# plot's rendered shape, not data_aspect, which would constrain the axis
# RANGES and fight zooming into any region that isn't 2:1.
ASPECT = 2.0
PANEL_FRAME_WIDTH = 560

# PANEL_FRAME_WIDTH is the smallest a panel gets, not its only size: in the
# browser, PlotGridAutoSize below widens every figure tagged AUTOSIZE_TAG
# to fill the space the window leaves, up to MAX_PANEL_FRAME_WIDTH, keeping
# ASPECT. Still fixed-size figures, just resized from outside - see
# PlotGridAutoSize for why that's not Bokeh's own responsive sizing.
MAX_PANEL_FRAME_WIDTH = 1600
AUTOSIZE_TAG = "plotgrid-autosize"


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


class BrowserDownload(pn.custom.JSComponent):
    """Saves a file to the user's machine without a second click.

    FileDownload only starts a download when its own button is clicked, so
    it can't follow on from an export that finishes in the background.
    Setting `data` (base64) here makes the browser save it as `filename`
    straight away. `filename` must be set before `data`. The browser clears
    `data` once saved, so the session doesn't keep a copy of the video.
    """

    data = param.String(default="")
    filename = param.String(default="download")
    mime = param.String(default="application/octet-stream")

    _esm = """
    export function render({ model }) {
      model.on("data", () => {
        if (!model.data) return;
        const bin = atob(model.data);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const url = URL.createObjectURL(new Blob([bytes], { type: model.mime }));
        const a = document.createElement("a");
        a.href = url;
        a.download = model.filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        model.data = "";
      });
    }
    """
