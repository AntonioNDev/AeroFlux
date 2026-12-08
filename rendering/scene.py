from math import ceil

import matplotlib

import numpy as np
from matplotlib import cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from tkinter import ttk
from time import perf_counter
from formulas.provenance import result_provenance

FPS = 30
DURATION = 4.0
HEAD = 16
USE_BLITTING = True

LIGHT = np.array([0.4, -0.5, 0.8]) / np.linalg.norm([0.4, -0.5, 0.8])

FIELDS = {
    "pressure": ("Pressure", "Pa", "viridis"),
    "cp": ("Pressure coefficient", "", "coolwarm"),
    "wall_temperature": ("Wall temperature", "K", "plasma"),
}
VIEWS = {"iso": (24, -58), "side": (0, -90), "top": (90, -90), "front": (0, 0)}

def field_normalization(values):
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo == hi:
        padding = max(abs(lo) * 1e-6, 1e-9)
        return Normalize(vmin=lo - padding, vmax=hi+padding)
    return Normalize(vmin=lo, vmax=hi)

def animation_frame(elapsed, last, duratin=DURATION):
    """Sample infex based on playback time"""
    return min(last, max(0, int(last * elapsed / duratin)))

class SceneView(ttk.Frame):
    def __init__(self, parent, colors: dict, on_play_state=None):
        super().__init__(parent)
        self.c = colors
        self.on_play_state = on_play_state or (lambda playing: None)
        self.mesh = None
        self.result = None
        self.field = "pressure"
        self.loop = False
        self._zoom = 1.45
        self._box = np.ones(3)
        self._poly = None
        self._timer = None
        self._bg = None
        self._frame = 0
        self._elapsed = 0.0
        self._started_at = None
        self._bg_view = None
        self._animated = []

        self.fig = Figure(facecolor=colors["bg"])
        self.ax = self.fig.add_axes([0.0, 0.0, 0.88, 1.0], projection="3d")
        self.cax = self.fig.add_axes([0.9, 0.22, 0.014, 0.56])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().configure(bg=colors["bg"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._connections = (
            self.canvas.mpl_connect("draw_event", self._on_draw),
            self.canvas.mpl_connect("scroll_event", self._on_scroll),
        )

        self.hud = self.fig.text(0.025, 0.96, "", color=colors["text"], fontsize=10, fontweight="normal", va="top")
        self.hint = self.fig.text(0.45, 0.5, "", color=colors["muted"], fontsize=12, ha="center")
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
        self.cax.set_visible(False)
        self.hud.set_text("")
        self.hint.set_text("Import a model to begin")
        self.canvas.draw_idle()
        self.on_play_state(False)

    def clear_result(self):
        self._stop_timer()
        self.result = None
        if self.mesh is not None:
            self.show_model(self.mesh, keep_view=True)

    def show_model(self, mesh, keep_view=False):
        self._stop_timer()
        self.result = None
        self.mesh = mesh
        self._drop_artists()
        self.hint.set_text("")
        self.cax.set_visible(False)
        self.hud.set_text(mesh.name)
        self._set_bounds(mesh.bounds)
        self._poly = self._make_poly(mesh)
        self._paint(None)
        if not keep_view:
            self.view("iso")
        self.canvas.draw_idle()
        self.on_play_state(False)

    @property
    def has_flow(self):
        return (self.result is not None
            and self.result.streamlines.ndim == 3
            and self.result.streamlines.shape[0] > 0
            and self.result.streamlines.shape[1] > 1)

    def show_result(self, result, autoplay=True):
        self._stop_timer()
        self._drop_artists()

        self.result = result
        self.mesh = result.model
        self.hint.set_text("")

        lines = result.streamlines
        bounds = result.model.bounds

        if self.has_flow:
            bounds = np.array([
                np.minimum(
                    bounds[0],
                    lines.reshape(-1, 3).min(axis=0),
                ),
                np.maximum(
                    bounds[1],
                    lines.reshape(-1, 3).max(axis=0),
                ),
            ])

        self._set_bounds(bounds)

        self._poly = self._make_poly(result.model)
        self._paint(self.field)

        if not self.has_flow:
            self.on_play_state(False)
            self._redraw()
            return

        first = [line[:2] for line in lines]

        self.tail = Line3DCollection(
            first,
            colors=self.c["flow"],
            linewidths=0.7,
            alpha=0.28,
            antialiaseds=True,
        )

        self.head = Line3DCollection(
            first,
            colors=self.c["flow_hot"],
            linewidths=1.4,
            alpha=0.95,
            antialiaseds=True,
        )

        for art in (self.tail, self.head):
            self.ax.add_collection3d(art)

        self._animated = [self.tail, self.head]

        if autoplay:
            self.replay()
        else:
            self._frame = lines.shape[1] - 1
            self._elapsed = DURATION
            self._apply_frame()
            self.on_play_state(False)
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
            self.fig.savefig(path, dpi=160, facecolor=self.fig.get_facecolor())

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

        elif self._frame >= self.result.streamlines.shape[1] - 1:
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
        poly = Poly3DCollection(mesh.vertices[mesh.faces], linewidths=0)
        self.ax.add_collection3d(poly)
        return poly

    def _paint(self, field):
        mesh = self.mesh
        shade = 0.70 + 0.30 * np.abs(mesh.face_normals @ LIGHT)
        if field is None or self.result is None:
            base = np.array([0.65, 0.72, 0.84])
            colors = np.clip(base[None, :] * shade[:, None], 0, 1)
            colors = np.column_stack([colors, np.ones(len(colors))])
            self.cax.set_visible(False)
        else:
            title, unit, cmap_name = FIELDS[field]
            values = getattr(self.result, field)
            norm = field_normalization(values)
            cmap = matplotlib.colormaps[cmap_name]
            colors = cmap(norm(values))
            self.cax.clear()
            self._style_axes()
            self.cax.set_visible(True)
            bar = self.fig.colorbar(cm.ScalarMappable(norm, cmap), cax=self.cax)
            bar.outline.set_visible(False)

            if values.min() == values.max():
                bar.set_ticks([float(values.min())])

            bar.ax.tick_params(colors=self.c["muted"], labelsize=8, length=2)
            field_lebel = (f"{title} [{unit}]" if unit else title)

            meta = result_provenance(self.result)

            self.hud.set_text(f"{self.mesh.name} · {field_lebel}")
        
        self._poly.set_facecolor(colors)
        self._poly.set_edgecolor("none")

    def _set_bounds(self, bounds):
        centre = bounds.mean(axis=0)
        half = (bounds[1] - bounds[0]).max() / 2.0 * 1.05
        for setter, c in zip((self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim), centre):
            setter(c - half, c + half)
        self._apply_zoom()

    def _apply_zoom(self):
        self.ax.set_box_aspect((1, 1, 1), zoom=self._zoom)

    def _drop_artists(self):
        for art in list(self.ax.collections):
            art.remove()
        self._animated = []
        self._poly = None
        self._bg = None

    def _redraw(self):
        self._bg = None
        self.canvas.draw_idle()

    def _on_scroll(self, event):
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
        lines = self.result.streamlines
        k = self._frame + 1
        self.tail.set_segments([line[:k] for line in lines])
        self.head.set_segments([line[max(0, k - HEAD):k] for line in lines])

    def _draw_animated(self):
        for art in self._animated:
            art.do_3d_projection()
            self.ax.draw_artist(art)

    def _view_signature(self):
        return (
            self.ax.elev,
            self.ax.azim,
            self.ax.roll,
            self.ax.get_xlim(),
            self.ax.get_ylim(),
            self.ax.get_zlim(),
            tuple(self.fig.bbox.bounds),
            tuple(self.ax.bbox.bounds),
        )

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

        last = self.result.streamlines.shape[1] - 1
        self._elapsed = min(DURATION, max(0.0, now - self._started_at))

        self._frame = animation_frame(self._elapsed, last)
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

        elif self.loop:
            self._started_at = None
            self._timer = self.after(400, self._finish_loop_delay)

        else:
            self._started_at = None
            self._set_animated(False)
            self._redraw()
            self.on_play_state(False)

    def _finish_loop_delay(self):
        self._timer = None

        if self.loop:
            self.replay()

        else:
            self._set_animated(False)
            self._redraw()
            self.on_play_state(False)

