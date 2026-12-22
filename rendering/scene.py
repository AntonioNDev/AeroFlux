from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

import numpy as np
from matplotlib import cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from .projection import MeshCollection, FlowCollection, FlowProjection, TracerCollection, WakeCollection
from tkinter import ttk
from time import perf_counter
from formulas.provenance import result_provenance
from .scene_data import DisplayData, plain_colors

from .scene_settings import FPS, DURATION, USE_BLITTING, FIELDS, field_normalization

FIT_ZOOM = 1.38
VIEWS = {"iso": (24, -58), "side": (0, -90), "top": (90, -90), "front": (0, 0)}

def animation_frame(elapsed, last, duration=DURATION):
    """Sample index based on playback time"""
    return min(last, max(0, int(last * elapsed / duration)))

class SceneView(ttk.Frame):
    def __init__(self, parent, colors: dict, on_play_state=None):
        super().__init__(parent)
        self.c = colors
        self.on_play_state = on_play_state or (lambda playing: None)
        self.mesh = None
        self.result = None
        self.field = "pressure"
        self.loop = True
        self._duration = DURATION
        self._zoom = FIT_ZOOM
        self._poly = None
        self._timer = None
        self._bg = None
        self._frame = 0
        self._elapsed = 0.0
        self._started_at = None
        self._bg_view = None
        self._animated = []
        self._display = None
        self._model_bounds = None
        self._flow_bounds = None
        self.smoke = True
        self.paths_visible = True
        self.smoke_artist = None
        self.wake_artist = None

        self.fig = Figure(facecolor=colors["bg"])
        self.ax = self.fig.add_axes([0.0, 0.0, 0.88, 1.0], projection="3d", computed_zorder=False)
        self.cax = self.fig.add_axes([0.862, 0.22, 0.014, 0.56])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().configure(bg=colors["bg"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._connections = (
            self.canvas.mpl_connect("draw_event", self._on_draw),
            self.canvas.mpl_connect("scroll_event", self._on_scroll),
        )

        self.hud = self.fig.text(0.025, 0.96, "", color=colors["text"], fontsize=10, fontweight="normal", va="top")
        self.hint = self.fig.text(0.45, 0.5, "", color=colors["muted"], fontsize=12, ha="center")
        self.notice = self.fig.text(0.025, 0.04, "", color=colors["muted"], fontsize=8)
        self._style_axes()
        self.clear()

    def _style_axes(self):
        self.ax.set_facecolor(self.c["bg"])
        self.ax.set_axis_off()
        self.cax.set_facecolor(self.c["bg"])
        self.cax.tick_params(colors=self.c["muted"], labelsize=8, length=2)
        
        for spine in self.cax.spines.values():
            spine.set_visible(False)

    def clear(self):
        self._stop_timer()
        self._drop_artists()
        self.mesh = None
        self.result = None
        self._display = None
        self._model_bounds = None
        self._flow_bounds = None
        self.notice.set_text("")
        self.cax.set_visible(False)
        self.hud.set_text("")
        self.hint.set_text("Import a model to begin")
        self.canvas.draw_idle()
        self.on_play_state(False)

    def clear_result(self):
        self._stop_timer()
        self.result = None

        if self.mesh is not None:
            mesh = self._display.geometry.mesh if self._display is not None else self.mesh
            self.show_model(mesh, keep_view=True)

    def show_model(self, mesh, keep_view=False):
        self._stop_timer()
        self.result = None
        self.mesh = mesh
        self._display = None
        self._model_bounds = mesh.bounds.copy()
        self._flow_bounds = None
        self.notice.set_text("")
        self._drop_artists()
        self.hint.set_text("")
        self.cax.set_visible(False)
        self.hud.set_text(mesh.name)
        self._set_bounds(mesh.bounds, reset=not keep_view)
        self._poly = self._make_poly(mesh)
        self._paint(None)

        if not keep_view:
            self.view("iso")

        self.canvas.draw_idle()
        self.on_play_state(False)

    @property
    def has_flow(self):
        if self.result is None:
            return False
        lines = self.result.streamlines
        wake = self.result.wake
        if wake and len(wake.get("tracer_positions_m", ())):
            return True
        return lines.ndim == 3 and lines.shape[0] > 0 and lines.shape[1] > 1

    @property
    def _last_frame(self):
        if self.head is not None:
            return self.result.streamlines.shape[1] - 1
        return len(self.wake_artist.times) - 1

    def show_result(self, result, autoplay=True, display: DisplayData | None = None):
        self._stop_timer()
        self._drop_artists()

        self.result = result
        self.mesh = result.model
        self._display = display
        self.hint.set_text("")
        self._model_bounds = result.model.bounds.copy()
        self._flow_bounds = self._model_bounds.copy()

        lines = result.streamlines
        wake = result.wake
        tracks = wake.get("tracer_positions_m") if wake else None

        for paths in (lines, tracks):
            if paths is not None and paths.size:
                points = paths.reshape(-1, 3)
                self._flow_bounds[0] = np.minimum(self._flow_bounds[0], points.min(axis=0))
                self._flow_bounds[1] = np.maximum(self._flow_bounds[1], points.max(axis=0))

        self._set_bounds(self._model_bounds, reset=False)
        draw_mesh = display.geometry.mesh if display is not None else result.model

        self._poly = self._make_poly(draw_mesh)
        self._paint(self.field)

        note = result_provenance(result)["notice"]
        if display is not None and display.geometry.reduced:
            note += f" | Display: {len(draw_mesh.faces):,}/{len(result.model.faces):,} faces"

        self._duration = float(np.clip(DURATION * 120 / result.settings.speed, 1.5, 12))
        if lines.ndim == 3 and len(lines) and lines.shape[1] > 1:
            self._add_streamlines(result)

        else:
            self.hint.set_text("No through paths · check geometry or seed density")

        if tracks is not None and len(tracks):
            pathlines = FlowProjection(tracks, self._poly)

            self.wake_artist = WakeCollection(pathlines, wake["tracer_times_s"], result.settings.turbulence, self.c["warn"])
            self._animated.append(self.wake_artist)
            self.ax.add_collection(self.wake_artist, autolim=False)
            
            note += "\nBlue · final field     Amber · transient wake" if self.head else "\nAmber · transient wake"

        if self.head is not None and self.wake_artist is None:
            note += "\nBlue · final-field paths"

        if result.summary.get("gap_target_missed") or result.summary.get("narrow_gaps"):
            note += "   ·   Limited gap resolution"

        self._flow_notice = note
        self.set_paths_visible(self.paths_visible)

        if not self.has_flow:
            self.on_play_state(False)
            self._redraw()
            return

        if autoplay and self.paths_visible:
            self.replay()

        else:
            self._frame = self._last_frame
            self._elapsed = self._duration
            self._apply_frame()
            self.on_play_state(False)
            self._redraw()

    def _add_streamlines(self, result):
        lines = result.streamlines
        flow = FlowProjection(lines, self._poly)
        times = result.streamline_times_s

        if times is None:
            times = np.broadcast_to(np.linspace(0, 1, lines.shape[1]), lines.shape[:2])

        density = min(1.0, 7 / result.settings.line_count)

        self.smoke_artist = FlowCollection(flow, colors=self.c["flow"], linewidths=5, alpha=0.055 * density)
        self.tail = FlowCollection(flow, colors=self.c["flow"], linewidths=0.8, alpha=0.31 * density)
        self.head = TracerCollection(flow, times, result.settings.turbulence, self.c["flow_hot"])
        self.smoke_artist.set_visible(self.smoke)
        self._animated.append(self.head)

        for artist in (self.smoke_artist, self.tail, self.head):
            self.ax.add_collection(artist, autolim=False)

    def fit(self, area="model"):
        bounds = self._flow_bounds if area == "flow" else self._model_bounds
        if bounds is not None:
            self._set_bounds(bounds)
            self._redraw()

    def set_paths_visible(self, enabled):
        self.paths_visible = bool(enabled)
        if not enabled:
            self.pause()
        if self.result is None:
            return
        for artist in (self.tail, self.head, self.wake_artist):
            if artist is not None:
                artist.set_visible(self.paths_visible)
        if self.smoke_artist is not None:
            self.smoke_artist.set_visible(self.paths_visible and self.smoke)
        self.notice.set_text(self._flow_notice if enabled else self._flow_notice.split("\n")[0] + "  |  Paths hidden")
        self._redraw()

    def set_smoke(self, enabled):
        self.smoke = bool(enabled)
        if self.smoke_artist is not None and self.has_flow:
            self.smoke_artist.set_visible(self.smoke and self.paths_visible)
            self._apply_frame()
            self._redraw()

    def set_field(self, key):
        self.field = key
        if self.result is not None:
            self._paint(key)
            self._redraw()

    def set_loop(self, enabled: bool):
        self.loop = enabled

    def view(self, name):
        elev, azim = VIEWS[name]
        self.ax.view_init(elev=elev, azim=azim)
        self._redraw()

    def snapshot(self, path):
        animated = bool(self._animated and self._animated[0].get_animated())
        self._set_animated(False)

        try:
            target = Path(path)
            with TemporaryDirectory(dir=target.parent) as folder:
                pending = Path(folder) / target.name
                self.fig.savefig(pending, dpi=160, facecolor=self.fig.get_facecolor())
                pending.replace(target)

        finally:
            self._set_animated(animated)
            self._redraw()

    def close(self):
        self._stop_timer()

        for connection in self._connections:
            self.canvas.mpl_disconnect(connection)

        widget = self.canvas.get_tk_widget()

        for name in ("_idle_draw_id", "_event_loop_id"):
            callback_id = getattr(self.canvas, name, None)

            if callback_id is not None:
                widget.after_cancel(callback_id)
                setattr(self.canvas, name, None)

        self._bg = None

    def pause(self):
        if self._timer is None:
            return

        self._stop_timer()
        self._set_animated(False)
        self.on_play_state(False)
        self._redraw()

    def toggle(self):
        if not self.has_flow:
            return

        if self._timer is not None:
            self.pause()

        elif self._frame >= self._last_frame:
            self.replay()

        else:
            self._set_animated(USE_BLITTING)
            self._bg = None
            self._start_timer()

    def replay(self):
        if not self.has_flow:
            return

        self._stop_timer()

        self._frame = 0
        self._elapsed = 0.0

        self._apply_frame()
        self._set_animated(USE_BLITTING)

        self._bg = None

        self.canvas.draw()
        self._start_timer()

    def _make_poly(self, mesh):
        poly = MeshCollection(mesh)
        self.ax.add_collection(poly, autolim=False)
        return poly

    def _paint(self, field):
        mesh = self._display.geometry.mesh if self._display is not None else self.mesh

        unavailable = field is not None and self.result is not None and getattr(self.result, field) is None
        if field is None or self.result is None or unavailable:
            self.hud.set_text(self.mesh.name + (" · Field unavailable" if unavailable else ""))
            if self._display is not None:
                colors = self._display.plain_colors
            else:
                colors = plain_colors(mesh)
            self.cax.set_visible(False)

        else:
            title, unit, palette = FIELDS[field]
            values = getattr(self.result, field)
            if self._display is not None:
                norm = self._display.normalizations[field]
                colors = self._display.field_colors[field]

            else:
                norm = field_normalization(values)
                colors = matplotlib.colormaps[palette](norm(values))

            self.cax.clear()
            self._style_axes()
            self.cax.set_visible(True)

            bar = self.fig.colorbar(cm.ScalarMappable(norm, matplotlib.colormaps[palette]), cax=self.cax)
            bar.outline.set_visible(False)

            if values.min() == values.max():
                bar.set_ticks([float(values.min())])

            bar.ax.tick_params(colors=self.c["muted"], labelsize=8, length=2)
            name = self.mesh.name if len(self.mesh.name) <= 28 else self.mesh.name[:25] + "…"
            self.hud.set_text(f"{name} · {title}" + (f" [{unit}]" if unit else ""))

        self._poly.paint(colors)

    def _set_bounds(self, bounds, reset=True):
        centre = bounds.mean(axis=0)
        half = np.linalg.norm(self.mesh.vertices - centre, axis=1).max()

        if bounds is self._flow_bounds and self.has_flow:
            if self.head is not None:
                half = max(half, np.linalg.norm(self.result.streamlines - centre, axis=2).max())
            if self.wake_artist is not None:
                tracks = self.wake_artist.flow.lines
                half = max(half, np.linalg.norm(tracks - centre, axis=2).max())

        if reset:
            self._zoom = FIT_ZOOM

        for setter, c in zip((self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim), centre):
            setter(c - half, c + half)

        self._apply_zoom()

    def _apply_zoom(self):
        self.ax.set_box_aspect((1, 1, 1), zoom=self._zoom)

    def _drop_artists(self):
        for art in list(self.ax.collections):
            art.remove()

        self._animated = []
        self.smoke_artist = self.tail = self.head = self.wake_artist = None
        self._poly = None
        self._bg = None

    def _redraw(self):
        self._bg = None
        self.canvas.draw_idle()

    def _on_scroll(self, event):
        if event.inaxes is not self.ax or self.mesh is None:
            return
        
        self._zoom = float(np.clip(self._zoom * (1.1 if event.step > 0 else 1 / 1.1), 0.6, 5.0))
        self._apply_zoom()
        self._redraw()

    def _set_animated(self, flag):
        for art in self._animated:
            art.set_animated(flag)

    def _start_timer(self):
        self._started_at = perf_counter() - self._elapsed
        self.on_play_state(True)
        self._timer = self.after(max(1, int(1000 / FPS)), self._tick)

    def _stop_timer(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None

        self._started_at = None

    def _apply_frame(self):
        for artist in self._animated:
            artist.phase = self._elapsed / self._duration

    def _draw_animated(self):
        for art in self._animated:
            if art.get_visible():
                art.do_3d_projection()
                self.ax.draw_artist(art)

    def _view_signature(self):
        camera = (self.ax.elev, self.ax.azim, self.ax.roll, self._zoom)
        bounds = (self.ax.get_xlim(), self.ax.get_ylim(), self.ax.get_zlim())
        return camera, bounds, tuple(self.fig.bbox.bounds), tuple(self.ax.bbox.bounds)

    def _on_draw(self, _event):
        if self._animated and self._animated[0].get_animated():
            self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
            self._bg_view = self._view_signature()
            self._draw_animated()

    def _tick(self):
        self._timer = None

        if not self.has_flow or self._started_at is None:
            return

        now = perf_counter()

        last = self._last_frame
        elapsed = max(0.0, now - self._started_at)
        self._elapsed = elapsed % self._duration if self.loop else min(elapsed, self._duration)
        self._frame = animation_frame(self._elapsed, last, self._duration)
        self._apply_frame()

        if not USE_BLITTING or self._bg is None or self._bg_view != self._view_signature():
            self.canvas.draw()

        else:
            self.canvas.restore_region(self._bg)
            self._draw_animated()
            self.canvas.blit(self.fig.bbox)

        if self._frame < last:
            delay = max(1, ceil(1000 / FPS - (perf_counter() - now) * 1000))
            self._timer = self.after(delay, self._tick)

        else:
            self._started_at = None
            self._set_animated(False)
            self._redraw()
            self.on_play_state(False)
