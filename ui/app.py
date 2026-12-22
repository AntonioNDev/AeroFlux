import os
import subprocess
import sys
import tkinter as tk
import math
import traceback
from tkinter import filedialog, messagebox, ttk

from formulas import __version__
from formulas.atmosphere import INCOMPRESSIBLE_MACH_LIMIT, calculate_atmosphere
from formulas.mesh import EXTENSIONS, MeshModel
from formulas.drs import OPEN_ANGLE, set_opening
from formulas.mesh_cache import MeshCache
from formulas.readiness import check_readiness
from formulas.pipeline import Solver, TestSettings, run_test
from rendering.export import OUTPUT_DIR, export_file, write_run
from rendering.matlab_view import MatlabView
from rendering.scene import FIELDS, SceneView
from rendering.scene_settings import DISPLAY_FACES
from rendering.scene_data import DisplayMeshCache, build_display_data, build_display_geometry
from dataclasses import replace

from . import theme
from .experiments import compare_saved
from formulas.refinement import TARGETS, cell_limit, estimate_mib, grid_name
from formulas.potential import SHAPE
from formulas.viscous import VISCOUS_SHAPE
from .theme import COLORS as C
from .widgets import Collapsible, Segmented, SliderRow, Spec, StatCard
from .worker import JobPool

APP_NAME = "AeroFlux"
APP_STAGE = f"v{__version__}"
APP_DESCRIPTION = "Virtual Aerothermal Wind Tunnel"

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "meshes", "STL")
SAMPLE_MESHES = {
    "Wing · Tapered airfoil": "wing.stl",
    "Circle · Cylinder": "circle.stl",
    "Square · Prism": "square.stl",
    "Formula · Adjustable DRS": "formula_drs.stl",
}
POLL_INTERVAL_MS = 50

STRENGTH = (
    Spec("speed", "Airspeed", "m/s", 1, 110, 70, 1, "{:,.0f}"),
    Spec("altitude", "Altitude", "m", 0, 20000, 0, 100, "{:,.0f}"),
    Spec("angle_of_attack", "Angle of attack", "°", -30, 30, 0, 0.5, "{:.1f}"),
    Spec("sideslip", "Sideslip", "°", -30, 30, 0, 0.5, "{:.1f}"),
    Spec("turbulence", "Trail length", "×", 0, 2, 1, 0.05, "{:.2f}"),
    Spec("thermal_weight", "Heat load", "×", 0.2, 3, 1, 0.05, "{:.2f}"),
)

QUALITY = (
    Spec("mesh_detail", "Target faces", "faces", 200, 5000, 1200, 1, "{:,.0f}"),
    Spec("line_count", "Streamline grid", "per side", 3, 14, 7, 1, "{:.0f}"),
)

PRESETS = {
    "Default": {},
    "Takeoff": {"speed": 70, "angle_of_attack": 8},
    "DRS test": {"speed": 40, "angle_of_attack": 0},
    "Low speed": {"speed": 30},
    "High altitude": {"speed": 75, "altitude": 10000, "angle_of_attack": 2},
}

MESH_QUALITY = {
    "Performance": 1200,
    "Balanced": 5000,
    "Full resolution": None,
}

STATS = (
    ("mach", "Mach", "", 1, "{:.2f}"),
    ("elapsed_s", "Solve time", "s", 1, "{:.2f}"),
    ("drag_n", "Drag", "N", 1, "{:,.0f}"),
    ("lift_n", "Lift", "N", 1, "{:,.0f}"),
    ("cd", "Drag coeff.", "", 1, "{:.3f}"),
    ("cl", "Lift coeff.", "", 1, "{:.3f}"),
    ("max_pressure_pa", "Peak pressure", "kPa", 1e-3, "{:,.1f}"),
    ("max_temp_k", "Est. wall temp", "K", 1, "{:,.0f}"),
    ("ambient_temperature_k", "Ambient temp", "K", 1, "{:.2f}"),
    ("ambient_pressure_pa", "Ambient pressure", "kPa", 1e-3, "{:,.2f}"),
    ("air_density_kg_m3", "Air density", "kg/m³", 1, "{:.4f}"),
    ("speed_of_sound_mps", "Speed of sound", "m/s", 1, "{:.2f}"),
)

def mesh_detail_spec(face_count: int) -> Spec:
    target = face_count if face_count <= DISPLAY_FACES else MESH_QUALITY["Balanced"]
    return replace(QUALITY[0], low=min(200, face_count), high=face_count, default=target)

class App(tk.Tk):
    def __init__(self, solver: Solver, advisor=None):
        super().__init__()
        self.solver = solver
        self.advisor = advisor
        self.matlab = MatlabView()
        self.pool = JobPool(workers=2)
        self.mesh_cache = MeshCache()
        self.display_cache = DisplayMeshCache()
        self.model = None
        self._preview = None
        self.mesh_diagnostics = None
        self.result = None
        self.out_folder = None
        self._active = {}
        self._polling = False
        self._poll_after = None
        self._progress_after = None
        self._closing = False

        self.title(f"{APP_NAME} | {APP_STAGE}")
        self.geometry("1360x820")
        self.minsize(1240, 740)
        self.fonts = theme.apply(self)

        self.field = tk.StringVar(value="pressure")
        self.renderer = tk.StringVar(value="matplotlib")
        self.loop = tk.BooleanVar(value=True)
        self.smoke = tk.BooleanVar(value=True)
        self.show_paths = tk.BooleanVar(value=True)
        self.viscous = tk.BooleanVar(value=False)
        self.grid_quality = tk.StringVar(value="Balanced")
        self.memory_mib = tk.IntVar(value=1024)
        self.grid_estimate = tk.StringVar()
        self.grid_lock = tk.BooleanVar(value=False)
        self._last_grid = None
        self._cancelling = False
        self.compare_drs = tk.BooleanVar(value=False)
        self.length = tk.StringVar(value="4.0")
        self.preset = tk.StringVar(value="Preset")
        self.range_label = tk.StringVar()
        self.status = tk.StringVar(value="Import a model to begin")
        self.play_text = tk.StringVar(value="Play")
        self.results_status = tk.StringVar(value="No simulation results")

        self._build_menu()
        self._build_layout()
        self.length.trace_add("write", self._on_length_changed)
        self._bind_keys()
        self._refresh()
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build_menu(self):
        bar = tk.Menu(self)
        files = tk.Menu(bar, tearoff=False)
        mod = "Command" if self.tk.call("tk", "windowingsystem") == "aqua" else "Control"
        files.add_command(label="Import model…", accelerator=f"{mod}+O", command=self.import_model)
        samples = tk.Menu(files, tearoff=False)
        
        for label, filename in SAMPLE_MESHES.items():
            samples.add_command(label=label, command=lambda f=filename: self._load(os.path.join(SAMPLE_DIR, f)))
        
        files.add_cascade(label="Example meshes", menu=samples)
        files.add_separator()
        files.add_command(label="Save data…", accelerator=f"{mod}+S", command=self.save_data)
        files.add_command(label="Save named snapshot…", command=lambda: self.save_data(snapshot=True))
        files.add_command(label="Compare saved runs…", command=lambda: compare_saved(self))
        files.add_command(label="Open output folder", command=self.open_output)
        files.add_separator()
        files.add_command(label="Exit", command=self._close)
        
        bar.add_cascade(label="File", menu=files)
        self.config(menu=bar)

    def _bind_keys(self):
        mod = "Command" if self.tk.call("tk", "windowingsystem") == "aqua" else "Control"
        self.bind(f"<{mod}-o>", lambda e: self.import_model())
        self.bind(f"<{mod}-s>", lambda e: self.save_data())
        self.bind(f"<{mod}-r>", lambda e: self.restart())
        self.bind("<F5>", lambda e: self.start())
        self.bind("<Escape>", lambda e: self.cancel_run())
        self.bind("<space>", lambda e: self._space(e))

    def _space(self, event):
        # Space should play the scene, not fire while somebody edits an input.
        editing = (ttk.Entry, ttk.Combobox, tk.Entry, tk.Text, ttk.Scale)
        if isinstance(event.widget, editing):
            return

        if not self.play_btn.instate(["disabled"]):
            self.scene.toggle()
            return "break"

    def _build_layout(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_sidebar().grid(row=0, column=0, sticky="ns")
        self._build_stage().grid(row=0, column=1, sticky="nsew")
        self._build_results().grid(row=0, column=2, sticky="ns")
        self._build_statusbar().grid(row=1, column=0, columnspan=3, sticky="ew")

    def _build_sidebar(self):
        side = ttk.Frame(self, width=330)
        side.grid_propagate(False)
        side.pack_propagate(False)

        actions = ttk.Frame(side)
        actions.pack(side="bottom", fill="x", padx=18, pady=(8, 16))

        scroll = ttk.Frame(side)
        scroll.pack(fill="both", expand=True, padx=(18, 6), pady=(16, 0))

        canvas = tk.Canvas(scroll, bg=C["panel"], highlightthickness=0, bd=0, yscrollincrement=18)
        scrollbar = ttk.Scrollbar(scroll, orient="vertical", command=canvas.yview, style="Sidebar.Vertical.TScrollbar")

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)

        inner = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")

        self.sidebar_canvas = canvas

        # Helper function
        def sync_sidebar(_event=None):
            width = canvas.winfo_width()
            height = canvas.winfo_height()

            canvas.itemconfigure(window, width=width)
            content_height = inner.winfo_reqheight()

            canvas.configure(scrollregion=(0, 0, width, max(height, content_height)))

            if content_height <= height:
                canvas.yview_moveto(0)

        inner.bind("<Configure>", sync_sidebar)
        canvas.bind("<Configure>", sync_sidebar)

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_class("TCombobox", sequence, self._scroll_sidebar)
            self.bind(sequence, self._scroll_sidebar, add="+")

        if self.tk.call("tk", "windowingsystem") == "aqua":
            self.bind_class("TCombobox", "<Option-MouseWheel>", self._scroll_sidebar)
            self.bind("<Option-MouseWheel>", self._scroll_sidebar, add="+")

        branding = ttk.Frame(inner)
        branding.pack(fill="x")

        ttk.Label(branding, text=APP_NAME, style="Brand.TLabel",).pack(side="left")
        ttk.Label(branding, text=APP_STAGE.upper(), style="Alpha.TLabel").pack(side="right")
        ttk.Label(inner, text=APP_DESCRIPTION, style="Muted.TLabel",).pack(anchor="w", pady=(2, 12))

        card = tk.Frame(inner, bg=C["card"], highlightthickness=1, highlightbackground=C["line"])
        card.pack(fill="x")

        self.model_name = ttk.Label(card, text="No model", style="Card.TLabel", font=self.fonts["bold"])
        self.model_name.pack(anchor="w", padx=12, pady=(10, 0))
        self.model_info = ttk.Label(card, text="Import an stl, obj, ply or off file", style="CardMuted.TLabel")
        self.model_info.pack(anchor="w", padx=12)

        size_row = tk.Frame(card, bg=C["card"])
        size_row.pack(fill="x", padx=12, pady=(8, 0))

        ttk.Label(size_row, text="Length", style="Card.TLabel").pack(side="left")
        ttk.Label(size_row, text="m", style="CardMuted.TLabel").pack(side="right")
        
        length = ttk.Entry(size_row, textvariable=self.length, width=8, justify="right")
        length.pack(side="right", padx=4)
        
        length.bind("<Return>", lambda e: self._update_model_card())
        length.bind("<FocusOut>", lambda e: self._update_model_card())
        
        btns = tk.Frame(card, bg=C["card"])
        btns.pack(fill="x", padx=12, pady=10)
        
        self.import_btn = ttk.Button(btns, text="Import model", style="Card.TButton", command=self.import_model)
        self.import_btn.pack(side="left", fill="x", expand=True)
        demo = ttk.Button(btns, text="Demo", style="Card.TButton", command=lambda: self._load(os.path.join(SAMPLE_DIR, "wing.stl")))
        demo.pack(side="left", padx=(6, 0))

        row = ttk.Frame(inner)
        row.pack(fill="x", pady=(14, 4))
        
        ttk.Label(row, text="TEST STRENGTH", style="Section.TLabel").pack(side="left")
        combo = ttk.Combobox(row, textvariable=self.preset, values=list(PRESETS), state="readonly", width=12)
        combo.pack(side="right")
        combo.bind("<<ComboboxSelected>>", self._apply_preset)

        self.rows = {}
        for spec in STRENGTH:
            self._add_slider(inner, spec)

        self.quality = Collapsible(inner, "Mesh & flow quality")
        self.quality.pack(fill="x", pady=(8, 0))

        self.mesh_quality = tk.StringVar(value="Balanced")
        self.mesh_quality_combo = ttk.Combobox(
            self.quality.body,
            textvariable=self.mesh_quality,
            values=(*MESH_QUALITY, "Custom"),
            state="disabled",
        )

        self.mesh_quality_combo.pack(fill="x", pady=(2, 0))
        self.mesh_quality_combo.bind("<<ComboboxSelected>>", self._apply_mesh_quality)

        self._add_slider(self.quality.body, QUALITY[0])
        self.rows["mesh_detail"].on_change = self._on_mesh_detail_changed

        self.mesh_counts = tk.StringVar(value="Original: — · Actual: —")
        ttk.Label(self.quality.body, textvariable=self.mesh_counts, style="Muted.TLabel", wraplength=255).pack(anchor="w")

        self._add_slider(self.quality.body, QUALITY[1])
        self.rows["line_count"].on_change = self._refresh

        panel = self.quality.body

        self.viscous_btn = ttk.Checkbutton(panel, text="Viscous flow · Smagorinsky", variable=self.viscous, command=self._refresh)
        self.viscous_btn.pack(anchor="w", pady=4)

        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=4)

        self.grid_controls = []

        for i, (label, variable, choices) in enumerate((("Flow grid", self.grid_quality, tuple(TARGETS)), ("Budget (MiB)", self.memory_mib, (512, 768, 1024, 1536, 2048, 4096)),)):
            controls.columnconfigure(i, weight=1)
            ttk.Label(controls, text=label).grid(row=0, column=i, sticky="w")
            combo = ttk.Combobox(controls, textvariable=variable, values=choices, width=10, state="readonly")
            combo.grid(row=1, column=i, sticky="ew", padx=(0, 6))
            combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh())
            self.grid_controls.append(combo)
        
        self.lock_btn = ttk.Checkbutton(panel, text="Lock last grid", variable=self.grid_lock, command=self._refresh)
        self.lock_btn.pack(anchor="w", pady=3)
        
        ttk.Label(panel, textvariable=self.grid_estimate, style="Muted.TLabel", wraplength=255).pack(fill="x", pady=(0, 6))
        spec = Spec("drs_opening", "DRS opening", "°", 0, OPEN_ANGLE, OPEN_ANGLE, 0.5, "{:.1f}")
       
        self.drs_row = SliderRow(panel, spec, on_change=self._drs_changed)
        self.compare_btn = ttk.Checkbutton(panel, text="Compare with closed DRS", variable=self.compare_drs, command=self._refresh)

        self.start_btn = ttk.Button(actions, text="Start test", style="Accent.TButton", command=self._primary_action)
        self.start_btn.pack(fill="x")
        
        second = ttk.Frame(actions)
        second.pack(fill="x", pady=(8, 0))

        self.restart_btn = ttk.Button(second, text="Restart", command=self.restart)
        self.restart_btn.pack(side="left", fill="x", expand=True)
        self.save_btn = ttk.Button(second, text="Save data", command=self.save_data)
        self.save_btn.pack(side="left", fill="x", expand=True, padx=(8, 0))
        
        return side

    def _add_slider(self, parent, spec):
        row = SliderRow(parent, spec, on_change=self._on_slider_changed,)
        
        row.pack(fill="x", pady=5)
        self.rows[spec.key] = row

    def _scroll_sidebar(self, event):
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except KeyError:
            return

        while widget is not None and widget != self.sidebar_canvas:
            widget = getattr(widget, "master", None)

        if widget is None:
            return

        if self.sidebar_canvas.yview() == (0.0, 1.0):
            return "break"

        if getattr(event, "num", None) in (4, 5):
            units = -2 if event.num == 4 else 2
        else:
            units = -1 if event.delta > 0 else 1 if event.delta < 0 else 0

        self.sidebar_canvas.yview_scroll(units, "units")
        return "break"

    def _on_slider_changed(self):
        self.preset.set("Custom")
        self._refresh()

    def _configure_drs(self):
        self.compare_drs.set(False)
        self.drs_row.set(OPEN_ANGLE)

        if self.model is None or self.model.flap_indices is None:
            self.drs_row.pack_forget()
            self.compare_btn.pack_forget()
            return

        self.drs_row.pack(fill="x", pady=5)
        self.compare_btn.pack(anchor="w", pady=4)

        if not self.quality.opened:
            self.quality.toggle()

    def _drs_changed(self):
        if self.model is None or self.model.flap_indices is None or self._active.keys() & {"load", "run"}:
            return
        
        angle = self.drs_row.get()

        if not angle:
            self.compare_drs.set(False)

        self._preview = set_opening(self.model, angle).scaled_to(1.0)
        self.result = self.out_folder = None
        self._reset_results()
        self.scene.show_model(self._preview, keep_view=True)
        self.status.set(f"DRS opening {angle:g}° · press Start test")
        self._refresh()

    def _configure_mesh_quality(self):
        row = self.rows["mesh_detail"]
        row.configure_spec(mesh_detail_spec(len(self.model.faces)) if self.model is not None else QUALITY[0])
        full = self.model is not None and row.spec.default == len(self.model.faces)
        self.mesh_quality.set("Full resolution" if full else "Balanced")

    def _apply_mesh_quality(self, _event=None):
        mode = self.mesh_quality.get()

        if self.model is None or mode == "Custom":
            return

        count = len(self.model.faces)
        budget = MESH_QUALITY[mode]

        self.rows["mesh_detail"].set(count if budget is None else min(count, budget))
        self._refresh()

    def _on_mesh_detail_changed(self):
        self.mesh_quality.set("Custom")
        self._refresh()

    def _update_mesh_counts(self):
        original = f"{len(self.model.faces):,}" if self.model is not None else "—"
        actual = "—"

        if self.result is not None:
            actual = f"{len(self.result.model.faces):,}"

            if not self._results_are_current():
                actual += " (previous)"

        self.mesh_counts.set(f"Original: {original} · Actual: {actual}")
        enabled = self.model is not None and not ({"load", "run"} & self._active.keys())
        self.mesh_quality_combo.configure(state="readonly" if enabled else "disabled")

        for control in self.grid_controls:
            control.configure(state="readonly" if enabled else "disabled")

        label = "Lock last grid" + (f" · {self._last_grid}" if self._last_grid else "")
        self.lock_btn.configure(text=label, state="normal" if enabled and self._last_grid else "disabled")
        self.grid_estimate.set("")

        if self.model is not None:
            try:
                settings = self._current_settings()
            except ValueError:
                pass

            else:
                base = VISCOUS_SHAPE if settings.viscous else SHAPE
                poses = 2 if settings.compare_drs else 1
                cells = cell_limit(base, settings)
                minimum = math.prod(base)

                if settings.grid_lock != "auto":
                    minimum = cells = math.prod(map(int, settings.grid_lock.split("x")))

                low = estimate_mib(minimum, settings, settings.mesh_detail, poses)
                high = estimate_mib(cells, settings, settings.mesh_detail, poses)
                amount = str(low) if low == high else f"{low}–{high}"
                label = f"Estimated solve {amount} MiB" + (" · both poses" if poses == 2 else "")

                if low > settings.memory_mib:
                    label = f"Grid needs about {low} MiB. Raise budget or reduce detail."
                elif high > settings.memory_mib:
                    label += " · refinement capped"

                self.grid_estimate.set(label)

        for widget in (self.drs_row.scale, self.drs_row.entry, self.viscous_btn):
            widget.state(["!disabled"] if enabled else ["disabled"])

        self.compare_btn.state(["!disabled"] if enabled and self.drs_row.get() > 0 else ["disabled"])
        row = self.rows["mesh_detail"]
        adjustable = enabled and row.spec.low < row.spec.high

        for widget in (row.scale, row.entry):
            widget.state(["!disabled"] if adjustable else ["disabled"])

    def _on_length_changed(self, *_args):
        self._update_model_card()
        self._refresh()

    def _build_stage(self):
        stage = ttk.Frame(self, style="Stage.TFrame")
        stage.rowconfigure(1, weight=1)
        stage.columnconfigure(0, weight=1)

        top = ttk.Frame(stage, style="Stage.TFrame")
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))

        labels = {"cp": "Cp", "wall_temperature": "Est. wall T", "sample_speed_mps": "Speed"}
        fields = [(k, labels.get(k, v[0])) for k, v in FIELDS.items()]

        Segmented(top, fields, self.field, command=lambda: self.scene.set_field(self.field.get())).pack(side="left")
        
        self.renderer_seg = Segmented(top, [("matplotlib", "Matplotlib"), ("matlab", "MATLAB")], self.renderer, command=self._renderer_changed)
        self.renderer_seg.pack(side="right")

        if not MatlabView.installed():
            self.renderer_seg.enable("matlab", False)

        self.scene = SceneView(stage, C, on_play_state=lambda p: self.play_text.set("Pause" if p else "Play"))
        self.scene.grid(row=1, column=0, sticky="nsew", padx=14, pady=10)

        bottom = ttk.Frame(stage, style="Stage.TFrame")
        bottom.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))

        views = ttk.Frame(bottom, style="Stage.TFrame")
        views.pack(fill="x")

        for name in ("iso", "side", "top", "front"):
            ttk.Button(views, text=name.capitalize(), style="Quiet.TButton", command=lambda n=name: self.scene.view(n)).pack(side="left", padx=(0, 4))
            
        ttk.Button(views, text="Fit model", style="Quiet.TButton", command=lambda: self.scene.fit("model")).pack(side="left", padx=(8, 0))
        ttk.Button(views, text="Fit flow", style="Quiet.TButton", command=lambda: self.scene.fit("flow")).pack(side="left", padx=4)

        playback = ttk.Frame(bottom, style="Stage.TFrame")
        playback.pack(fill="x", pady=(6, 0))

        ttk.Checkbutton(playback, text="Flow paths", variable=self.show_paths, command=self._toggle_paths).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(playback, text="Smoke trails", variable=self.smoke, command=lambda: self.scene.set_smoke(self.smoke.get())).pack(side="left")
        
        self.replay_btn = ttk.Button(playback, text="Replay", command=self.scene.replay)
        self.replay_btn.pack(side="right")
        self.play_btn = ttk.Button(playback, textvariable=self.play_text, width=7, command=self.scene.toggle)
        self.play_btn.pack(side="right", padx=6)

        ttk.Checkbutton(playback, text="Loop", variable=self.loop, command=lambda: self.scene.set_loop(self.loop.get())).pack(side="right", padx=8)
        return stage

    def _toggle_paths(self):
        self.scene.set_paths_visible(self.show_paths.get())
        self._refresh()

    def _build_results(self):
        panel = ttk.Frame(self, width=280)
        panel.grid_propagate(False)
        panel.pack_propagate(False)

        inner = ttk.Frame(panel)
        inner.pack(fill="both", expand=True, padx=16, pady=16)
        ttk.Label(inner, text="RESULTS", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        self.results_indicator = ttk.Label(
            inner,
            textvariable=self.results_status,
            style="Muted.TLabel",
            wraplength=240,
            justify="left",
        )

        self.results_indicator.pack(fill="x", pady=(0, 8),)

        grid = ttk.Frame(inner)
        grid.pack(fill="x")
        grid.columnconfigure((0, 1), weight=1, uniform="stat")
       
        self.cards = {}
       
        for i, (key, label, unit, _scale, _fmt) in enumerate(STATS):
            card = StatCard(grid, label, unit)
            card.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            self.cards[key] = card

        ttk.Label(inner, text="ADVISOR", style="Section.TLabel").pack(anchor="w", pady=(16, 6))
        
        self.geometry_panel = Collapsible(inner, "GEOMETRY DIAGNOSTICS", opened=False)
        self.geometry_panel.pack(fill="x", pady=(16, 8))
        self.diagnostics_text = tk.Text(
            self.geometry_panel.body,
            height=11,
            wrap="word",
            bd=0,
            highlightthickness=1,
            padx=10,
            pady=8,
            bg=C["card"],
            fg=C["text"],
            highlightbackground=C["line"],
            font=self.fonts["small"],
        )

        self.diagnostics_text.pack(fill="x")
        self._set_diagnostics(None)

        self.advice = tk.Text(inner, height=8, wrap="word", bd=0, highlightthickness=1, padx=10, pady=8, bg=C["card"], fg=C["text"], highlightbackground=C["line"], insertbackground=C["text"], font=self.fonts["small"])
        self.advice.pack(fill="both", expand=True)
        
        self._set_advice([])
        
        self.folder_btn = ttk.Button(inner, text="Open output folder", command=self.open_output)
        self.folder_btn.pack(fill="x", pady=(10, 0))
        
        return panel

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=C["bg"])
        
        self.progress = ttk.Progressbar(bar, maximum=100)
        self.progress.pack(fill="x")
        row = tk.Frame(bar, bg=C["bg"])
        row.pack(fill="x", padx=14, pady=5)
        
        ttk.Label(row, textvariable=self.status, style="Stage.TLabel").pack(side="left")
        
        ttk.Label(row, textvariable=self.range_label, style="SolverWarning.TLabel", foreground=C["warn"]).pack(side="right")
        return bar

    # actions
    def import_model(self):
        if "run" in self._active:
            return
        
        kinds = " ".join(f"*{e}" for e in EXTENSIONS)
        path = filedialog.askopenfilename(title="Import model", filetypes=[("3D models", kinds), ("All files", "*.*")])
        
        if path:
            self._load(path)

    def _load(self, path):
        if "run" in self._active:
            return
        
        self._submit("load", self._load_job, path)
        self._progress(0.05, "Loading model")

    def _current_settings(self) -> TestSettings:
        length = float(self.length.get())

        if not math.isfinite(length) or length <= 0:
            raise ValueError("Invalid model length")

        values = {key: row.get() for key, row in self.rows.items()}

        values["mesh_detail"] = int(values["mesh_detail"])
        values["line_count"] = int(values["line_count"])
        values["viscous"] = self.viscous.get()
        values["grid_quality"] = self.grid_quality.get()
        values["grid_lock"] = self._last_grid if self.grid_lock.get() and self._last_grid else "auto"
        values["memory_mib"] = self.memory_mib.get()
        values["drs_opening"] = self.drs_row.get()
        values["compare_drs"] = self.compare_drs.get()

        return TestSettings(model_length=length, **values)

    def _check_speed(self):
        air = calculate_atmosphere(self.rows["altitude"].get(), self.rows["speed"].get())
        limit = int(air.incompressible_limit_mps)

        if air.outside_incompressible_range:
            self.range_label.set(f"Outside incompressible range · Mach {air.mach:.3f} · Use ≤ {limit} m/s")
            return False

        self.range_label.set(f"Incompressible · Mach ≤ {INCOMPRESSIBLE_MACH_LIMIT:.2f} · Up to {limit} m/s | Research alpha")
        return True

    def _primary_action(self):
        if "run" in self._active:
            self.cancel_run()
        else:
            self.start()

    def start(self):
        if self.model is None or "run" in self._active or "load" in self._active:
            return
        if not self._check_speed():
            return
        
        try:
            settings = self._current_settings()
        except ValueError:
            self.status.set("Model length must be a number above 0")
            return

        readiness = check_readiness(self.model, settings, diagnostics=self.mesh_diagnostics)
        if not readiness.can_run:
            messagebox.showerror(
                "Simulation Configuration Error",
                "\n".join(readiness.errors),
            )
            self.status.set("Simulation blocked: invalid configuration")
            return
        
        if readiness.warnings:
            proceed = messagebox.askyesno(
                "Geometry Warnings",
                "Potential geometry issues detected:\n\n"
                + "\n".join(readiness.warnings)
                + "\n\nContinue simulation?",
            )

            if not proceed:
                self.status.set("Simulation cancelled")
                return

        self.scene.clear_result()
        self.result = None
        self.out_folder = None
        self._reset_results()
        self._submit("run", self._run_job, self.model, settings)
        self._progress(0.0, "Starting")

    def cancel_run(self):
        if "run" not in self._active or self._cancelling:
            return
        
        self._cancelling = True
        self.pool.cancel("run")
        self.status.set("Cancelling simulation…")
        self._refresh()

    def restart(self):
        self.pool.cancel_all()
        self._active.clear()
        self._cancelling = False

        for row in self.rows.values():
            row.set(row.spec.default)

        self.preset.set("Preset")
        self._configure_mesh_quality()
        self._configure_drs()
        self.viscous.set(False)
        self.grid_quality.set("Balanced")
        self.memory_mib.set(1024)
        self.grid_lock.set(False)
        self._last_grid = None
        self.result = None
        self.out_folder = None
        self._reset_results()

        if self.model is not None and self.model.flap_indices is not None:
            self._preview = self.model.scaled_to(1.0)
            self.scene.show_model(self._preview, keep_view=True)
        elif self.model is not None:
            self.scene.clear_result()

        self.progress.configure(value=0)
        self.status.set("Ready" if self.model else "Import a model to begin")
        self._refresh()

    def save_data(self, snapshot=False):
        if not self._can_export():
            self.status.set("No current results available for export.")
            return

        result = self.result        
        path = filedialog.asksaveasfilename(
            title="Save named snapshot" if snapshot else "Save data",
            defaultextension=".json" if snapshot else ".csv",
            initialfile=self.result.model.name,
            filetypes=[("Experiment snapshot", "*.json")] if snapshot else [
                ("CSV table", "*.csv"),
                ("JSON summary", "*.json"),
                ("MATLAB data", "*.mat"),
                ("View screenshot", "*.png"),
            ],
        )

        if not path:
            return
        
        if self.result is not result or not self._can_export():
            self.status.set("Results changed during export selection")
            return
        
        if snapshot and not path.lower().endswith(".json"):
            messagebox.showerror("Cannot save snapshot", "Choose a JSON filename.")
            return
        
        if path.lower().endswith(".png"):
            try:
                self.scene.snapshot(path)
            except (OSError, RuntimeError, ValueError) as exc:
                self._report_job_error("screenshot", exc)
                return
            
            self.status.set(f"Saved {os.path.basename(path)}")
        else:
            self._submit("save", self._save_job, result, path, supersede=False)

    def open_output(self):
        target = self.out_folder or OUTPUT_DIR
        target.mkdir(parents=True, exist_ok=True)

        if sys.platform == "win32":
            os.startfile(target)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])

    def _renderer_changed(self):
        if self.renderer.get() != "matlab":
            return
        if self.out_folder is not None and self._results_are_current() and "run" not in self._active and "load" not in self._active:
            self._submit("matlab", self._matlab_job, self.out_folder / "run.mat", supersede=False)
        else:
            self._submit("matlab", self._matlab_job, None, supersede=False)
            self.status.set("Starting MATLAB")

    def _apply_preset(self, _event=None):
        values = PRESETS.get(self.preset.get())

        if values is None:
            return

        for spec in STRENGTH:
            self.rows[spec.key].set(values.get(spec.key, spec.default))
        if self.preset.get() == "DRS test" and self.model is not None and self.model.flap_indices is not None:
            self.length.set(f"{self.model.length:g}")

        self._refresh()

    # jobs, these run on the worker threads
    def _load_job(self, ctx, path):
        ctx.progress(0.2, "Reading file")

        model = MeshModel.from_file(path)

        ctx.progress(0.5, "Analyzing geometry")
        diagnostics = model.diagnostics

        ctx.progress(0.8, "Building preview")
        preview = build_display_geometry(model.scaled_to(1.0)).mesh

        return model, preview, diagnostics

    def _run_job(self, ctx, model, settings):
        result = run_test(self.solver, model, settings, ctx.progress, self.advisor, self.mesh_cache, run_pair=ctx.run_pair)
        ctx.progress(0.95, "Preparing viewport")
        display = build_display_data(result, self.display_cache.get(result.model))
        ctx.progress(0.97, "Saving results")
        folder = write_run(result, checkpoint=lambda: ctx.progress(0.99, "Finishing run"))
        return result, folder, display

    def _save_job(self, ctx, result, path):
        export_file(result, path)
        return path

    def _matlab_job(self, ctx, mat_file):
        ctx.progress(0.3, "Starting MATLAB")
        if mat_file is None:
            self.matlab.warm_up()
        else:
            self.matlab.show(mat_file)
        return mat_file

    #tk thread
    def _submit(self, kind, fn, *args, supersede=True):
        self._active[kind] = self.pool.submit(kind, fn, *args, supersede=supersede)
        self._refresh()
        if not self._polling:
            self._polling = True
            self._poll_after = self.after(POLL_INTERVAL_MS, self._poll)

    def _poll(self):
        """
            Nested finally blocks ensures that if processing one 
            event fails, we still restore the polling lifecycle.
        """
        self._poll_after = None

        try:
            for ev in self.pool.drain():
                if self._active.get(ev.kind) != ev.ticket:
                    continue
                if ev.type == "progress":
                    if ev.kind != "run" or not self._cancelling:
                        self._progress(*ev.payload)
                    continue

                del self._active[ev.kind]
                if ev.kind == "run":
                    self._cancelling = False

                if ev.type == "done":
                    try:
                        self._finished(ev.kind, ev.payload)

                    except Exception as exc:
                        traceback.print_exc()
                        self._recover_completion(ev.kind)
                        self._report_job_error(ev.kind, exc)
                
                elif ev.type == "error":
                    exc, trace = ev.payload
                    print(trace, file=sys.stderr)
                    self._report_job_error(ev.kind, exc)

                else:
                    self.progress.configure(value=0)
                    self.status.set("Simulation cancelled" if ev.kind == "run" else "Cancelled")
        finally:
            try:
                self._refresh()

            finally:
                if self._active:
                    self._poll_after = self.after(POLL_INTERVAL_MS, self._poll)
                else:
                    self._polling = False

    def _finished(self, kind, value):
        self.progress.configure(value=100 if kind in ("load", "run") else 0)
        
        if self._progress_after is not None:
            self.after_cancel(self._progress_after)

        self._progress_after = self.after(900, self._reset_progress)
        
        if kind == "load":
            self.model, preview, diagnostics = value
            self.grid_lock.set(False)
            self._last_grid = None
            self.mesh_cache.clear()

            if hasattr(self.solver, "flow_cache"):
                self.solver.flow_cache.clear()
            self.display_cache.clear()

            self._preview = preview
            self._configure_mesh_quality()
            self._configure_drs()
            self.mesh_diagnostics = diagnostics

            self.result = None
            self.out_folder = None
            self._reset_results()
            self.scene.show_model(preview)
            self._update_model_card()
            self._set_diagnostics(diagnostics)

            self.title(f"{APP_NAME} | {APP_STAGE} · {self.model.name}")

            if self.model.flap_indices is not None:
                self.status.set("DRS loaded · adjust opening under Mesh & flow quality")
            else:
                self.status.set("Model loaded, press Start test")

        elif kind == "run":
            self.result, self.out_folder, display = value
            if "grid_nx" in self.result.summary:
                self._last_grid = grid_name(self.result.summary)

            self.scene.show_result(self.result, autoplay=self._results_are_current(), display=display)
            self._show_results(self.result)

            self.status.set(f"Done in {self.result.elapsed:.2f} s · saved to {self.out_folder.name}")
            if self.renderer.get() == "matlab" and self._can_export():
                self._submit("matlab", self._matlab_job, self.out_folder / "run.mat", supersede=False)
        
        elif kind == "save":
            self.status.set(f"Saved {os.path.basename(value)}")
        elif kind == "matlab":
            self.status.set("MATLAB ready" if value is None else "Opened in MATLAB")

    def _report_job_error(self, kind, exc):
        self.progress.configure(value=0)
        self.status.set(f"{kind} failed")
        messagebox.showerror(f"{APP_NAME} | {kind.capitalize()} failed", str(exc) or exc.__class__.__name__,)

    def _recover_completion(self, kind):
        if kind not in ("load", "run"):
            return

        self.result = None
        self.out_folder = None

        self._reset_results()

        if kind == "load":
            self.model = None
            self._preview = None
            self.mesh_diagnostics = None

            self.model_name.configure(text="No model")
            self.model_info.configure(text="Import an stl, obj, ply or off file")
            self._set_diagnostics(None)
            self._configure_mesh_quality()
            self._configure_drs()

            self.title(f"{APP_NAME} | {APP_STAGE}")

        try:
            if self._preview is not None:
                self.scene.show_model(self._preview, keep_view=True)
            else:
                self.scene.clear()

        except Exception:
            traceback.print_exc()
            self.scene.clear()

    def _reset_progress(self):
        self._progress_after = None

        if not self._active:
            self.progress.configure(value=0)

    def _progress(self, fraction, message):
        self.progress.configure(value=fraction * 100)
        if message:
            self.status.set(message)

    def _reset_results(self):
        for card in self.cards.values():
            card.value.set("—")
        self._set_advice([])

    def _show_results(self, result):
        for key, _label, _unit, scale, fmt in STATS:
            if key in result.summary:
                self.cards[key].value.set(fmt.format(result.summary[key] * scale))
        self._set_advice(result.advice)

    def _set_advice(self, lines):
        self.advice.configure(state="normal")
        self.advice.delete("1.0", "end")

        if lines:
            self.advice.insert("1.0", "\n\n".join(lines))
        else:
            self.advice.insert("1.0", "") # Label for the Advisor

        self.advice.configure(state="disabled")

    def _set_diagnostics(self, report):
        widget = self.diagnostics_text
        widget.configure(state="normal")
        widget.delete("1.0", "end")

        if report is None:
            content = "Import a model to view diagnostics."

        else:
            crossings = "not scanned (size limit)" if report.crossings is None else report.crossings
            content = (
                f"Vertices: {report.vertices:,}\n"
                f"Triangles: {report.faces:,}\n"
                f"Components: {report.connected_components}\n"
                f"Boundary edges: {report.boundary_edges}\n"
                f"Non-manifold edges: {report.non_manifold_edges}\n"
                f"Inconsistent edges: {report.inconsistent_edges}\n"
                f"Duplicate faces: {report.duplicate_faces:,}\n"
                f"Strict crossings: {crossings}\n"
                f"Minimum angle: {report.minimum_angle:.2f}°\n"
                f"Max aspect ratio: {report.maximum_aspect_ratio:.2f}\n"
                f"Poor-quality faces: {report.poor_quality_faces}\n\n"
                f"Warnings:\n"
            )

            content += (
                "\n".join(f"• {w}" for w in report.warnings)
                if report.warnings
                else "None"
            )

        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def _update_model_card(self):
        if self.model is None:
            return
        
        m = self.model

        try:
            length = float(self.length.get())
            scale = length / m.length
            size = " × ".join(f"{d * scale:.2f}" for d in m.extent)

        except (ValueError, ZeroDivisionError):
            size = "—"

        name = m.name if len(m.name) < 26 else m.name[:23] + "…"
        self.model_name.configure(text=name)
        tight = "watertight" if m.is_watertight else "open mesh"
        self.model_info.configure(text=f"{len(m.faces):,} faces · {tight} · {size} m")

    def _results_are_current(self) -> bool:
        if self.result is None:
            return False

        try:
            return self.result.settings == self._current_settings()
        
        except ValueError:
            return False
        
    def _can_export(self):
        return ("run" not in self._active and "load" not in self._active and self._results_are_current())
        
    def _update_results_status(self):
        if "load" in self._active:
            text = "Loading geometry..."
            style = "Muted.TLabel"

        elif "run" in self._active:
            text = "Simulation running..."
            style = "Muted.TLabel"

        elif self.result is None:
            text = "No simulation results"
            style = "Muted.TLabel"

        elif self._results_are_current():
            text = "Results up to date"
            style = "Muted.TLabel"

        else:
            text = "Inputs changed - rerun required"
            style = "Warn.TLabel"

        self.results_status.set(text)
        self.results_indicator.configure(style=style)

    def _refresh(self):
        running = "run" in self._active
        loading = "load" in self._active

        busy = running or loading
        ready = self._check_speed() and self.model is not None and not busy

        current = self._can_export()

        if not current:
            self.scene.pause()

        playable = current and self.scene.has_flow and self.show_paths.get()
        
        cancellable = running and not self._cancelling
        self.start_btn.state(["!disabled"] if ready or cancellable else ["disabled"])
        self.import_btn.state(["disabled"] if busy else ["!disabled"])
        self.save_btn.state(["!disabled"] if current else ["disabled"])
       
        for btn in (self.play_btn, self.replay_btn):
            btn.state(["!disabled"] if playable else ["disabled"])
        
        label = "Cancelling…" if self._cancelling else "Cancel test" if running else "Start test"
        self.start_btn.configure(text=label)
        self._update_results_status()
        self._update_mesh_counts()

    def _close(self):
        if self._closing:
            return
        self._closing = True

        for callback in (self._poll_after, self._progress_after):
            if callback is not None:
                self.after_cancel(callback)

        self.scene.close()
        self.pool.shutdown()

        try:
            self.matlab.close()
        finally:
            if sys.platform == "darwin" and self.attributes("-fullscreen") in (True, 1, "1"):
                self.attributes("-fullscreen", False)
                self.after(500, self.destroy)
            else:
                self.destroy()
