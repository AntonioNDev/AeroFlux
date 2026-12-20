from math import ceil

import matplotlib

import numpy as np
from matplotlib import cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from tkinter import ttk
from time import perf_counter
from formulas.provenance import result_provenance
from .scene_data import DisplayData, plain_colors

from .scene_settings import FPS, DURATION, HEAD, USE_BLITTING, LIGHT, FIELDS, field_normalization

VIEWS = {"iso": (24, -58), "side": (0, -90), "top": (90, -90), "front": (0, 0)}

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
        self._display = None
        self._interaction_display = None
        self._dragging = False
        self._resume_after_drag = False
        self._loop_waiting = False
        self._model_bounds = None
        self._flow_bounds = None
        self.smoke = False
        self.smoke_artist = None

        self.fig = Figure(facecolor=colors["bg"])
        self.ax = self.fig.add_axes([0.0, 0.0, 0.88, 1.0], projection="3d")
        self.cax = self.fig.add_axes([0.9, 0.22, 0.014, 0.56])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().configure(bg=colors["bg"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._connections = (
            self.canvas.mpl_connect("draw_event", self._on_draw),
            self.canvas.mpl_connect("scroll_event", self._on_scroll),
            self.canvas.mpl_connect("button_press_event", self._on_press),
            self.canvas.mpl_connect("button_release_event", self._on_release),
            self.canvas.mpl_connect("figure_leave_event", self._on_release),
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
        self._interaction_display = None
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
            self.show_model(self.mesh, keep_view=True)

    def show_model(self, mesh, keep_view=False, interaction: DisplayData | None = None):
        self._stop_timer()
        self.result = None
        self.mesh = mesh
        self._display = None
        self._interaction_display = interaction
        self._model_bounds = mesh.bounds.copy()
        self._flow_bounds = None
        self.notice.set_text("")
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

    def show_result(self, result, autoplay=True, display: DisplayData | None = None):
        self._stop_timer()
        self._drop_artists()

        self.result = result
        self.mesh = result.model
        self._display = display
        self._interaction_display = display.interaction if display is not None else None
        self.hint.set_text("")
        self._model_bounds = result.model.bounds.copy()
        self._flow_bounds = self._model_bounds.copy()

        lines = result.streamlines
        if self.has_flow:
            points = lines.reshape(-1, 3)
            self._flow_bounds = np.array([
                np.minimum(self._model_bounds[0], points.min(axis=0)),
                np.maximum(self._model_bounds[1], points.max(axis=0)),
            ])

        # Never zoom out to the full flow domain without the user's request.
        self._set_bounds(self._model_bounds)
        draw_mesh = display.geometry.mesh if display is not None else result.model
        self._poly = self._make_poly(draw_mesh)
        self._paint(self.field)

        note = result_provenance(result)["notice"]
        if display is not None and display.geometry.reduced:
            note += f" | Display LOD: {len(draw_mesh.faces):,}/{len(result.model.faces):,} faces"
        self.notice.set_text(note)

        if not self.has_flow:
            self.on_play_state(False)
            self._redraw()
            return

        first = [line[:2] for line in lines]
        self.smoke_artist = Line3DCollection(
            first, colors=self.c["flow"], linewidths=4.0, alpha=0.07,
            antialiaseds=True,
        )
        self.smoke_artist.set_visible(self.smoke)
        self.tail = Line3DCollection(
            first, colors=self.c["flow"], linewidths=0.7, alpha=0.28,
            antialiaseds=True,
        )
        self.head = Line3DCollection(
            first, colors=self.c["flow_hot"], linewidths=1.4, alpha=0.95,
            antialiaseds=True,
        )
        self._animated = [self.smoke_artist, self.tail, self.head]
        for artist in self._animated:
            self.ax.add_collection3d(artist)

        if autoplay:
            self.replay()
        else:
            self._frame = lines.shape[1] - 1
            self._elapsed = DURATION
            self._apply_frame()
            self.on_play_state(False)
            self._redraw()

    def fit(self, area="model"):
        bounds = self._flow_bounds if area == "flow" else self._model_bounds
        if bounds is not None:
            self._set_bounds(bounds)
            self._redraw()

    def set_smoke(self, enabled):
        self.smoke = bool(enabled)
        if self.smoke_artist is not None and self.has_flow:
            self.smoke_artist.set_visible(self.smoke)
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
            self.fig.savefig(path, dpi=160, facecolor=self.fig.get_facecolor())

        finally:
            self._set_animated(animated)
            self._redraw()

    def close(self):
        self._stop_timer()
        self._dragging = False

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
        mesh = self._display.geometry.mesh if self._display is not None else self.mesh
        if field is None or self.result is None:
            if self._display is not None:
                colors = self._display.plain_colors
            else:
                shade = 0.70 + 0.30 * np.abs(mesh.face_normals @ LIGHT)
                colors = np.column_stack([
                    np.clip(np.array([0.65, 0.72, 0.84])[None, :] * shade[:, None], 0, 1),
                    np.ones(len(mesh.faces)),
                ])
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
            self.hud.set_text(f"{self.mesh.name} · {title}" + (f" [{unit}]" if unit else ""))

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
        self.smoke_artist = None
        self._poly = None
        self._bg = None
        self._dragging = False
        self._resume_after_drag = False
        self._loop_waiting = False

    def _redraw(self):
        self._bg = None
        self.canvas.draw_idle()

    def _set_drag_quality(self, low: bool):
        """Swap prebuilt vertex arrays; the camera and solver result stay untouched."""
        if self._poly is None or self.mesh is None or self._interaction_display is None:
            return

        detail = self._interaction_display if low else self._display
        mesh = detail.geometry.mesh if detail is not None else self.mesh

        # Avoid allocating a new Matplotlib artist on every mouse movement.
        self._poly.set_verts(mesh.vertices[mesh.faces])
        if self.result is None:
            colors = detail.plain_colors if detail is not None else plain_colors(mesh)
        elif detail is not None:
            colors = detail.field_colors[self.field]
        else:
            return
        self._poly.set_facecolor(colors)
        self._bg = None

    def _on_press(self, event):
        if self._dragging or self.mesh is None or event.inaxes is not self.ax:
            return
        if event.button not in (1, 2, 3):
            return

        self._dragging = True
        self._resume_after_drag = self._timer is not None
        self._loop_waiting = self._resume_after_drag and self._started_at is None

        # Save animation time exactly where the user grabbed the camera.
        if self.has_flow and self._started_at is not None:
            self._elapsed = min(DURATION, max(0.0, perf_counter() - self._started_at))
            self._frame = animation_frame(self._elapsed, self.result.streamlines.shape[1] - 1)
            self._apply_frame()

        self._stop_timer()
        self._set_animated(False)
        self._set_drag_quality(True)

        if self.has_flow:
            # A few stationary paths provide orientation without the heavy smoke.
            k = self._frame + 1
            if k > 1:
                self.tail.set_segments([line[:k:4] for line in self.result.streamlines[::3]])
            self.smoke_artist.set_visible(False)
            self.head.set_visible(False)

        if self._resume_after_drag:
            self.on_play_state(False)
        self._redraw()

    def _on_release(self, _event):
        if not self._dragging:
            return

        self._dragging = False
        resume = self._resume_after_drag
        loop_waiting = self._loop_waiting
        self._resume_after_drag = False
        self._loop_waiting = False
        self._set_drag_quality(False)

        if self.has_flow:
            self.smoke_artist.set_visible(self.smoke)
            self.head.set_visible(True)
            self._apply_frame()

        if resume and self.has_flow:
            if loop_waiting and self.loop:
                self.replay()
                return
            if self._frame < self.result.streamlines.shape[1] - 1:
                self._set_animated(USE_BLITTING)
                self._redraw()
                self._start_timer()
                return

        self._set_animated(False)
        self._redraw()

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
        if self.smoke:
            self.smoke_artist.set_segments([line[:k] for line in lines])
        self.tail.set_segments([line[:k] for line in lines])
        self.head.set_segments([line[max(0, k - HEAD):k] for line in lines])

    def _draw_animated(self):
        for art in self._animated:
            if art.get_visible():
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

