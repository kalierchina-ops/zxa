import customtkinter as ctk
import re
import pandas as pd
import glob
from tkinter import ttk, filedialog
import tkinter as tk
from tkinter import simpledialog, messagebox
import threading
import traceback

import numpy as np

# ----------------------------------------------------------------------------
# NOTE (UI portability):
# Avoid emoji/unicode icons in labels (some systems render them as tofu □).
# For icons, this app uses small bundled PNGs.
# ----------------------------------------------------------------------------


PLOT_SWAP_YZ = True

def p3(x, y, z):
    """Map engineering coordinates (x,y,z) to plotting coordinates."""
    if PLOT_SWAP_YZ:
        return (x, z, y)
    return (x, y, z)
# ──────────────────────────────────────────────────────────────────────────────

import os
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from PIL import Image

from opensees.runner import run_opensees_case
from opensees.moment_curvature import (
    compute_both_mk,
    extract_composite_params_from_gui, extract_rc_params_from_gui
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


ABAQUS_STYLE = True

def _get_view_palette():
    """Return a dict of RGBA/RGB colors used in rendering."""
    if ABAQUS_STYLE:
        return {
            "bg": (0.97, 0.97, 0.97, 1.0),
            "pane": (0.97, 0.97, 0.97, 1.0),
            "concrete": (0.75, 0.75, 0.78),     # Slightly more visible
            "steel": (0.20, 0.45, 0.82),        # Blue plates
            "fastener": "#1a1a1a",              # Dark bolts (visible)
            "fastener_head": "#333333",         # Bolt heads
            "rebar": "#c0392b",
            "stirrup": "#8e44ad",
            "edge": (0.1, 0.1, 0.1, 0.4),       # Stronger edges
        }
    # Legacy dark style
    return {
        "bg": (0.02, 0.02, 0.02, 1.0),
        "pane": (0.02, 0.02, 0.02, 1.0),
        "concrete": (0.88, 0.88, 0.88),
        "steel": (0.15, 0.55, 0.90),
        "fastener": "#2b2b2b",
        "fastener_head": "#444444",
        "rebar": "#ff6b6b",
        "stirrup": "#9b59b6",
        "edge": (1, 1, 1, 0.03),
    }


# ===================== 3D Drawing Functions =====================
def add_tube(ax, p0, p1, r, color, alpha=1.0, n_theta=8, n_len=2, use_simple=False):
    p0 = np.asarray(p3(p0[0], p0[1], p0[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p0, dtype=float)
    p1 = np.asarray(p3(p1[0], p1[1], p1[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p1, dtype=float)
    v = p1 - p0
    L = np.linalg.norm(v)
    if L <= 1e-9 or r <= 0:
        return
    
    if use_simple:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], 
                color=color, linewidth=max(2.8, r*0.9), alpha=alpha, solid_capstyle='round')
        return
    
    v = v / L
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, v)) > 0.85:
        a = np.array([0.0, 1.0, 0.0])

    u = np.cross(v, a)
    u = u / (np.linalg.norm(u) + 1e-12)
    w = np.cross(v, u)
    w = w / (np.linalg.norm(w) + 1e-12)

    t = np.linspace(0.0, 1.0, n_len)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta)
    T, TH = np.meshgrid(t, th)

    center = p0[None, None, :] + (T[:, :, None] * (p1 - p0)[None, None, :])
    circle = (np.cos(TH)[:, :, None] * u[None, None, :] +
              np.sin(TH)[:, :, None] * w[None, None, :])

    pts = center + r * circle
    ax.plot_surface(pts[:, :, 0], pts[:, :, 1], pts[:, :, 2], 
                   color=color, alpha=alpha, linewidth=0, antialiased=False, shade=True)


def add_cylinder_x(ax, x0, x1, yc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (x0, yc, zc), (x1, yc, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_y(ax, y0, y1, xc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, y0, zc), (xc, y1, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_z(ax, z0, z1, xc, yc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, yc, z0), (xc, yc, z1), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cuboid(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.18, edge_color=(1, 1, 1, 0.03)):
    v = np.array([
        p3(x0, y0, z0), p3(x1, y0, z0), p3(x1, y1, z0), p3(x0, y1, z0),
        p3(x0, y0, z1), p3(x1, y0, z1), p3(x1, y1, z1), p3(x0, y1, z1),
    ], dtype=float)
    faces = [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[0], v[3], v[7], v[4]],
    ]
    poly = Poly3DCollection(
        faces,
        facecolors=color,
        edgecolors=edge_color,
        linewidths=0.7,
        alpha=alpha,
    )
    ax.add_collection3d(poly)

def clamp(a, lo, hi):
    return max(lo, min(hi, a))

def z_positions_for_bars(b, cover, stir_d, bar_d, n):
    if n <= 1:
        return np.array([0.0])
    # IMPORTANT (project convention):
    #   - 'cover' is the clear cover to the *surface* of the first longitudinal bar layer.
    #   - DO NOT include stirrup diameter when locating longitudinal bars.
    z0 = -b/2 + (cover + bar_d/2)
    z1 = +b/2 - (cover + bar_d/2)
    if z1 <= z0:
        return np.array([0.0])
    return np.linspace(z0, z1, n)


# ===================== APP =====================
class Joint3DApp(ctk.CTk):
    PROTRUDE = 15.0  # Real bolt protrusion (mm)

    def _load_ui_icons(self):
        """Load small PNG icons used in the UI.

        We avoid emoji/unicode icons because they can render as tofu (□) on
        some Windows installations.
        """
        try:
            base_dir = os.path.join(os.path.dirname(__file__), "assets", "icons")
            def _load(name: str, size=(18, 18)):
                path = os.path.join(base_dir, name)
                if not os.path.isfile(path):
                    return None
                img = Image.open(path)
                return ctk.CTkImage(light_image=img, dark_image=img, size=size)

            self._icons["results"] = _load("icon_results.png", size=(18, 18))
            self._icons["model3d"] = _load("icon_3d.png", size=(18, 18))
            self._icons["target"]  = _load("icon_target.png", size=(18, 18))
        except Exception:
            # Icons are optional; the UI will fall back to text-only.
            self._icons = {}

    def __init__(self, sample_only: bool = False):
        super().__init__()
        self.sample_only = bool(sample_only)

        self.saved_view = None
        self.title("Bridge Joint Suite v3.3 (Pure Research - Auto Props)")
        self.geometry("1600x900")
        self.configure(fg_color="#0a0a0a")

        # State
        self._redraw_job = None
        self._base_limits = None
        self._last_mouse_event = None
        self._current_view = "3D"  # "3D" or "Results"
        self.last_run_dir = None
        self.last_tcl_path = None
        self._saved_analyses = {}  # {name: results_dict}
        self._current_results = None

        self._compare_vars = {}    # {name: tk.BooleanVar} for comparison plot
        self._current_analysis_name = None  # name of currently displayed saved analysis

        # Icons (PNG) — kept in-memory to avoid garbage collection.
        self._icons = {}
        self._load_ui_icons()
        
        # Grid
        self.grid_columnconfigure(0, weight=0, minsize=310)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ========== LEFT SIDEBAR ==========
        self.sidebar = ctk.CTkFrame(self, width=310, corner_radius=0, fg_color="#1a1a2e")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(0, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        # In sample-only mode we don't show the outer tabview header (no sidebar title / no "Model" tab label).
        self.main_tabs = None
        if self.sample_only:
            self.main_tab_sample = ctk.CTkFrame(self.sidebar, fg_color="transparent")
            self.main_tab_sample.grid(row=0, column=0, sticky="nsew", padx=4, pady=3)
        else:
            self.main_tabs = ctk.CTkTabview(
                self.sidebar,
                fg_color="#16213e",
                segmented_button_fg_color="#1a1a2e",
                segmented_button_selected_color="#5dade2",
                segmented_button_selected_hover_color="#3498db",
                segmented_button_unselected_color="#1a1a2e",
                segmented_button_unselected_hover_color="#2c3e50"
            )
            self.main_tabs.grid(row=0, column=0, sticky="nsew", padx=4, pady=3)

            self.main_tab_sample = self.main_tabs.add("Inputs")

        # ===== SAMPLE (Manual single-sample workflow) =====
        # ===== CUSTOM TAB SYSTEM =====
        # Header showing current tab name
        self.current_tab_label = ctk.CTkLabel(
            self.main_tab_sample,
            text="Beam",
            font=("Arial", 14, "bold"),
            text_color="#5dade2",
            anchor="w"
        )
        self.current_tab_label.pack(fill="x", padx=8, pady=(8, 4))
        
        # Tab buttons row
        self.tab_buttons_frame = ctk.CTkFrame(self.main_tab_sample, fg_color="transparent", height=30)
        self.tab_buttons_frame.pack(fill="x", padx=4, pady=(0, 4))
        
        # Create tab buttons
        self.tab_frames = {}  # Store content frames
        self.tab_buttons = {}  # Store buttons
        
        tab_configs = [
            ("beam", "Beam"),
            ("conn", "Connection"),
            ("mat", "Material"),
            ("analysis", "Analysis"),
        ]
        
        for i, (key, name) in enumerate(tab_configs):
            short = {
                "beam": "Beam",
                "conn": "Conn",
                "mat": "Mat",
                "analysis": "Plots",
            }.get(key, name)
            btn = ctk.CTkButton(
                self.tab_buttons_frame,
                text=short,
                width=68,
                height=28,
                font=("Arial", 11, "bold"),
                fg_color="#1a1a2e" if i > 0 else "#5dade2",
                hover_color="#3498db",
                text_color="#fff",
                command=lambda k=key, n=name: self._switch_tab(k, n)
            )
            btn.pack(side="left", padx=2)
            self.tab_buttons[key] = btn
        
        # Content container
        self.tab_content = ctk.CTkFrame(self.main_tab_sample, fg_color="transparent")
        self.tab_content.pack(fill="both", expand=True, padx=2, pady=2)
        
        # Create frames for each tab
        # IMPORTANT: Do not nest scrollable frames. The Analysis tab builds its own
        # dedicated scrollable frame (analysis_scroll), so the tab container itself
        # must be a normal CTkFrame.
        for key, name in tab_configs:
            if key == "analysis":
                frame = ctk.CTkFrame(self.tab_content, fg_color="transparent")
            else:
                frame = ctk.CTkScrollableFrame(self.tab_content, fg_color="transparent")
            self.tab_frames[key] = frame
        
        # Show first tab by default
        self.tab_frames["beam"].pack(fill="both", expand=True)
        self.current_tab = "beam"
        
        # Assign to old variable names for compatibility
        self.beam_scroll = self.tab_frames["beam"]
        self.conn_scroll = self.tab_frames["conn"]
        self.rebar_scroll = self.tab_frames["beam"]  # merged into Beam
        self.materials_scroll = self.tab_frames["mat"]
        
        # Analysis tab needs special handling:
        # - A full-height scroll area for settings
        # - A fixed Run button pinned to the bottom (clear and always visible)
        self.tab_analysis_content = self.tab_frames["analysis"]

        self.analysis_scroll = ctk.CTkScrollableFrame(self.tab_analysis_content, fg_color="transparent")
        self.analysis_scroll.pack(fill="both", expand=True, padx=0, pady=(6, 0))

        # Footer (fixed)
        self.analysis_footer = ctk.CTkFrame(self.tab_analysis_content, fg_color="transparent")
        self.analysis_footer.pack(fill="x", padx=8, pady=(8, 10))
        self.analysis_footer.grid_columnconfigure(0, weight=1)

        # Prominent Run button at the bottom
        self.run_btn = ctk.CTkButton(
            self.analysis_footer,
            text="RUN ANALYSIS",
            height=44,
            font=("Arial", 13, "bold"),
            fg_color="#27ae60",
            hover_color="#2ecc71",
            text_color="#ffffff",
            command=self._run_analysis,
        )
        self.run_btn.grid(row=0, column=0, sticky="ew")

        # Build inputs
        self._build_beam_tab()
        self._build_conn_tab()
        # Rebar fields are merged into Beam tab
        self._build_materials_tab()
        self._build_analysis_tab()

        # ========== RIGHT VIEWPORT ==========
        self.view = ctk.CTkFrame(self, corner_radius=0, fg_color="#0a0a0a")
        self.view.grid(row=0, column=1, sticky="nsew")
        self.view.grid_rowconfigure(1, weight=1)
        self.view.grid_columnconfigure(0, weight=1)

        # Control bar
        self.ctrl = ctk.CTkFrame(self.view, fg_color="#16213e", height=55, corner_radius=0)
        self.ctrl.grid(row=0, column=0, sticky="ew")
        self.ctrl.grid_propagate(False)

        # View toggle buttons (3D Model / Results)
        toggle_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        toggle_frame.pack(side="left", padx=15, pady=10)
        
        self.btn_3d = ctk.CTkButton(
            toggle_frame, text="3D Model", width=130, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            image=self._icons.get("model3d"),
            compound="left" if self._icons.get("model3d") else None,
            command=lambda: self._switch_view("3D")
        )
        self.btn_3d.pack(side="left", padx=3)
        
        self.btn_results = ctk.CTkButton(
            toggle_frame, text="Results", width=130, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#0f3460", hover_color="#00a8cc", text_color="#fff",
            image=self._icons.get("results"),
            compound="left" if self._icons.get("results") else None,
            command=lambda: self._switch_view("Results")
        )
        self.btn_results.pack(side="left", padx=3)

        # Scientific view is a DOE/monitor_points explorer.
        # In SAMPLE-ONLY mode we hide it completely to avoid confusion.
        if not self.sample_only:
            self.btn_scientific = ctk.CTkButton(
                toggle_frame, text="Scientific", width=140, height=38,
                font=("Arial", 13, "bold"),
                fg_color="#0f3460", hover_color="#00a8cc", text_color="#fff",
                command=lambda: self._switch_view("Scientific")
            )
            self.btn_scientific.pack(side="left", padx=3)
        else:
            self.btn_scientific = None


        # 3D Control buttons
        btn_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        btn_frame.pack(side="left", padx=15, pady=10)

        btn_style = {"width": 50, "height": 38, "font": ("Arial", 16, "bold"),
                     "fg_color": "#00d4ff", "hover_color": "#00a8cc", "text_color": "#000"}
        
        ctk.CTkButton(btn_frame, text="+", command=lambda: self._zoom_button(1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="-", command=lambda: self._zoom_button(-1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="Fit", command=self._fit_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="Home", command=self._reset_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="Redraw", command=self.draw_3d, **btn_style).pack(side="left", padx=3)
        # Zoom to joint region button
        ctk.CTkButton(
            btn_frame,
            text="Joint",
            image=self._icons.get("target"),
            compound="left" if self._icons.get("target") else None,
            command=self._zoom_to_joint,
            width=90,
            height=38,
            font=("Arial", 15, "bold"),
            fg_color="#ff6b35",
            hover_color="#ff8c5a",
            text_color="#fff",
        ).pack(side="left", padx=3)

        # ========== 3D CANVAS CONTAINER ==========
        container_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
        self.canvas_container = ctk.CTkFrame(self.view, fg_color=container_bg, corner_radius=0)
        self.canvas_container.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.canvas_container.grid_rowconfigure(0, weight=1)
        self.canvas_container.grid_columnconfigure(0, weight=1)
        self.canvas_container.grid_propagate(False)

        # Create figure
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.fig = Figure(facecolor=fig_bg)
        self.fig.set_constrained_layout(False)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], projection='3d')
        # Keep camera stable across redraws (do not auto-reset zoom)
        self._view_initialized = False
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.ax.set_facecolor(fig_bg)

        # Small axes triad (overlay) for orientation
        # (kept lightweight so it doesn't slow down interaction)
        self.ax_triad = self.fig.add_axes([0.02, 0.02, 0.18, 0.18], projection='3d')
        try:
            self.ax_triad.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_container)
        self.canvas_widget = self.canvas.get_tk_widget()
        canvas_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.canvas_widget.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        # Events
        self.canvas_widget.bind("<Configure>", self._on_canvas_resize, add="+")
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("scroll_event", self._on_scroll_zoom_cursor)

        # Triad update throttling
        self._triad_job = None

        # ========== RESULTS VIEW ==========
        self._build_results_view()
        if not self.sample_only:
            self._build_scientific_results_view()
        else:
            self.scientific_frame = None

        self.after(300, self.draw_3d)

# ===================== GUI Helpers =====================
    def _section(self, parent, text):
        """Creates a section header."""
        lbl = ctk.CTkLabel(
            parent,
            text=text,
            font=("Arial", 10, "bold"),
            fg_color="transparent",
            text_color="#5dade2",
            anchor="w",
            height=20,
        )
        lbl.pack(fill="x", padx=2, pady=(4, 1))

    def _switch_tab(self, key, name):
        """Switch to a different tab."""
        # Hide current tab
        if hasattr(self, 'current_tab') and self.current_tab in self.tab_frames:
            self.tab_frames[self.current_tab].pack_forget()
        
        # Show new tab
        self.tab_frames[key].pack(fill="both", expand=True)
        self.current_tab = key
        
        # Update header
        self.current_tab_label.configure(text=name)
        
        # Update button colors
        for k, btn in self.tab_buttons.items():
            if k == key:
                btn.configure(fg_color="#5dade2")
            else:
                btn.configure(fg_color="#1a1a2e")

    def _row(self, parent, auto_pack=True):
        """Creates a container frame for a row of inputs."""
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        if auto_pack:
            frame.pack(fill="x", padx=2, pady=1)
        # Make entry columns expand
        frame.grid_columnconfigure(1, weight=1, minsize=60)
        frame.grid_columnconfigure(3, weight=1, minsize=60)
        return frame

    def _entry(self, parent, label, default, col, label_width=55):
        """Creates a compact Label + Entry pair."""
        # Shorten labels
        label = re.sub(r"\s*(\[optional\]|\(optional\))\s*", "", label, flags=re.I)
        label = label.replace(" (mm)", "")
        label = label.replace(" (-)", "")
        label = label.replace(" (MPa)", "")
        label = re.sub(r"\s+", " ", label).strip()
        
        # Label
        lbl = ctk.CTkLabel(
            parent,
            text=label,
            font=("Arial", 10),
            width=label_width,
            anchor="w",
            text_color="#888",
        )
        lbl.grid(row=0, column=col, sticky="w", padx=(2, 2))

        # Entry - wider to show numbers
        e = ctk.CTkEntry(
            parent,
            width=65,
            height=24,
            fg_color="#0d1b2a",
            border_color="#333",
            border_width=1,
            text_color="#fff",
            font=("Arial", 10),
        )
        e.insert(0, str(default))
        e.grid(row=0, column=col + 1, sticky="ew", padx=(0, 4))

        e.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        e.bind("<FocusOut>", lambda _: self._schedule_redraw(200))
        return e

    def _option(self, parent, label, values, default, col, label_width=55):
        """Creates a compact Label + OptionMenu pair."""
        label = re.sub(r"\s*(\[optional\]|\(optional\))\s*", "", label, flags=re.I)
        label = label.replace(" (mm)", "")
        label = re.sub(r"\s+", " ", label).strip()
        
        # Label
        ctk.CTkLabel(
            parent,
            text=label,
            font=("Arial", 10),
            width=label_width,
            anchor="w",
            text_color="#888",
        ).grid(row=0, column=col, sticky="w", padx=(2, 2))

        # Dropdown
        o = ctk.CTkOptionMenu(
            parent,
            values=values,
            width=65,
            height=22,
            fg_color="#0d1b2a",
            button_color="#333",
            dropdown_fg_color="#0d1b2a",
            text_color="#fff",
            font=("Arial", 10),
            command=lambda _: self._schedule_redraw(),
        )
        o.set(default)
        o.grid(row=0, column=col + 1, sticky="ew", padx=(0, 4))
        return o
# =======================================================


    # ========== BUILD TABS ==========
    def _build_beam_tab(self):
        """Beam geometry and view settings"""
        parent = self.beam_scroll
        
        self._section(parent, "Beam Dimensions")
        
        f1 = self._row(parent)
        # Default (editable) demo geometry
        self.in_H = self._entry(f1, "H", 250, 0, label_width=30)
        self.in_b = self._entry(f1, "b", 150, 2, label_width=30)
        
        f2 = self._row(parent)
        self.in_span = self._entry(f2, "Span", 3000, 0, label_width=50)
        self.in_cover = self._entry(f2, "Cover", 25, 2, label_width=50)
        
        f3 = self._row(parent)
        self.os_endoff = self._entry(f3, "End Offset", 100, 0, label_width=70)

        # ---- Reinforcement (merged) ----
        self._section(parent, "Reinforcement")

        # Layer gap row - initially hidden
        f4 = self._row(parent, auto_pack=False)
        self.row_layer_gap = f4
        self.in_layer_gap = self._entry(f4, "Layer gap", 25, 0, label_width=60)

        self._section(parent, "[CHART] Hogging (Top Tension)")
        f5 = self._row(parent)
        self.in_hog_layers = self._option(f5, "Layers", ["1", "2"], "1", 0, label_width=45)
        # Default (editable) demo reinforcement
        self.in_hog_length = self._entry(f5, "Length", 1200, 2, label_width=45)
        
        f6 = self._row(parent)
        self.in_hog_n1 = self._entry(f6, "L1 n", 2, 0, label_width=35)
        self.in_hog_d1 = self._entry(f6, "L1 Ø", 20, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f7 = self._row(parent, auto_pack=False)
        self.row_hog_layer2 = f7
        self.in_hog_n2 = self._entry(f7, "L2 n", 4, 0, label_width=35)
        self.in_hog_d2 = self._entry(f7, "L2 Ø", 16, 2, label_width=35)
        
        f8 = self._row(parent)
        self.row_hog_comp = f8
        self.in_hog_comp_n = self._entry(f8, "Comp n", 2, 0, label_width=45)
        self.in_hog_comp_d = self._entry(f8, "Comp Ø", 10, 2, label_width=45)

        f8b = self._row(parent)
        self.in_hog_comp_len = self._entry(f8b, "Comp Len", 1100, 0, label_width=55)

        self._section(parent, "Sagging (Bottom Tension)")
        f9 = self._row(parent)
        self.in_sag_layers = self._option(f9, "Layers", ["1", "2"], "1", 0, label_width=45)
        self.in_sag_length = self._entry(f9, "Length", 1900, 2, label_width=45)
        
        # Configure layer change callbacks
        self.in_hog_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        self.in_sag_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        
        f10 = self._row(parent)
        self.in_sag_n1 = self._entry(f10, "L1 n", 2, 0, label_width=35)
        self.in_sag_d1 = self._entry(f10, "L1 Ø", 20, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f11 = self._row(parent, auto_pack=False)
        self.row_sag_layer2 = f11
        self.in_sag_n2 = self._entry(f11, "L2 n", 4, 0, label_width=35)
        self.in_sag_d2 = self._entry(f11, "L2 Ø", 16, 2, label_width=35)
        
        f12 = self._row(parent)
        self.row_sag_comp = f12
        self.in_sag_comp_n = self._entry(f12, "Comp n", 2, 0, label_width=45)
        self.in_sag_comp_d = self._entry(f12, "Comp Ø", 10, 2, label_width=45)

        f12b = self._row(parent)
        self.in_sag_comp_len = self._entry(f12b, "Comp Len", 1800, 0, label_width=55)
        

        # Initialize visibility
        self._update_rebar_layer_visibility()

    def _build_conn_tab(self):
        """Connection details: steel plates & bolts"""
        parent = self.conn_scroll
        
        self._section(parent, "[BOLT] Steel Plates")
        f1 = self._row(parent)
        # Default (editable) demo plate
        self.in_p_len = self._entry(f1, "Length", 600, 0, label_width=50)
        self.in_top_t = self._entry(f1, "Top t", 3, 2, label_width=45)
        
        f2 = self._row(parent)
        self.in_side_t = self._entry(f2, "Side t", 3, 0, label_width=50)
        
        self._section(parent, "Side Fasteners")
        f3 = self._row(parent)
        self.in_edge_x = self._entry(f3, "Edge X", 50, 0, label_width=50)
        self.in_pitch_x = self._entry(f3, "Pitch X", 80, 2, label_width=50)
        
        f4 = self._row(parent)
        self.in_gage_y = self._entry(f4, "Gage Y", 100, 0, label_width=50)
        
        self.in_web_bolt_d = self._entry(f4, "Bolt Ø", 16, 2, label_width=50)
        f5 = self._row(parent)
        ctk.CTkLabel(f5, text="Pattern", font=("Arial", 10), width=90, anchor="w",
                    text_color="#aaa").grid(row=0, column=0, sticky="w", padx=2)
        self.in_pattern = ctk.CTkEntry(f5, width=140, height=24, fg_color="#1a1a2e", border_color="#444", border_width=1, font=("Arial", 10))
        self.in_pattern.insert(0, "2,2,2,2")
        self.in_pattern.grid(row=0, column=1, columnspan=3, sticky="w", padx=2)
        self.in_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())

        self._section(parent, "Top Anchors")
        f7 = self._row(parent)
        self.in_top_edge_x = self._entry(f7, "Edge X", 60, 0, label_width=50)
        self.in_top_pitch_x = self._entry(f7, "Pitch X", 120, 2, label_width=50)

        f8 = self._row(parent)
        self.in_top_gage_z = self._entry(f8, "Gage Z", 150, 0, label_width=50)
        ctk.CTkLabel(f8, text="Pattern", font=("Arial", 10), width=90, anchor="w",
                    text_color="#aaa").grid(row=0, column=2, sticky="w", padx=2)
        self.in_top_pattern = ctk.CTkEntry(f8, width=100, height=24, fg_color="#1a1a2e", border_color="#444", border_width=1, font=("Arial", 10))
        self.in_top_pattern.insert(0, "2,1,2")
        self.in_top_pattern.grid(row=0, column=3, sticky="w", padx=2)
        self.in_top_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        f9 = self._row(parent)
        self.in_anchor_bolt_d = self._entry(f9, "Anchor Ø", 20, 0, label_width=50)
        # Epoxy inputs removed in v21 (concreteCut_noEpoxy)

    def _build_rebar_tab(self):
        """Reinforcement: stirrups and longitudinal bars"""
        parent = self.rebar_scroll

        # Layer gap row - initially hidden
        f4 = self._row(parent, auto_pack=False)
        self.row_layer_gap = f4
        self.in_layer_gap = self._entry(f4, "Layer gap", 25, 0, label_width=60)

        self._section(parent, "[CHART] Hogging (Top Tension)")
        f5 = self._row(parent)
        self.in_hog_layers = self._option(f5, "Layers", ["1", "2"], "1", 0, label_width=45)
        # Default (editable) demo reinforcement
        self.in_hog_length = self._entry(f5, "Length", 1200, 2, label_width=45)
        
        f6 = self._row(parent)
        self.in_hog_n1 = self._entry(f6, "L1 n", 2, 0, label_width=35)
        self.in_hog_d1 = self._entry(f6, "L1 Ø", 20, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f7 = self._row(parent, auto_pack=False)
        self.row_hog_layer2 = f7
        self.in_hog_n2 = self._entry(f7, "L2 n", 4, 0, label_width=35)
        self.in_hog_d2 = self._entry(f7, "L2 Ø", 16, 2, label_width=35)
        
        f8 = self._row(parent)
        self.row_hog_comp = f8
        self.in_hog_comp_n = self._entry(f8, "Comp n", 2, 0, label_width=45)
        self.in_hog_comp_d = self._entry(f8, "Comp Ø", 10, 2, label_width=45)

        f8b = self._row(parent)
        self.in_hog_comp_len = self._entry(f8b, "Comp Len", 1100, 0, label_width=55)

        self._section(parent, "Sagging (Bottom Tension)")
        f9 = self._row(parent)
        self.in_sag_layers = self._option(f9, "Layers", ["1", "2"], "1", 0, label_width=45)
        self.in_sag_length = self._entry(f9, "Length", 1900, 2, label_width=45)
        
        # Configure layer change callbacks
        self.in_hog_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        self.in_sag_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        
        f10 = self._row(parent)
        self.in_sag_n1 = self._entry(f10, "L1 n", 2, 0, label_width=35)
        self.in_sag_d1 = self._entry(f10, "L1 Ø", 20, 2, label_width=35)
        
        # Layer 2 row - initially hidden
        f11 = self._row(parent, auto_pack=False)
        self.row_sag_layer2 = f11
        self.in_sag_n2 = self._entry(f11, "L2 n", 4, 0, label_width=35)
        self.in_sag_d2 = self._entry(f11, "L2 Ø", 16, 2, label_width=35)
        
        f12 = self._row(parent)
        self.row_sag_comp = f12
        self.in_sag_comp_n = self._entry(f12, "Comp n", 2, 0, label_width=45)
        self.in_sag_comp_d = self._entry(f12, "Comp Ø", 10, 2, label_width=45)

        f12b = self._row(parent)
        self.in_sag_comp_len = self._entry(f12b, "Comp Len", 1800, 0, label_width=55)
        
        # Initialize visibility
        self._update_rebar_layer_visibility()
    def _build_materials_tab(self):
        """Materials (single-sample manual entry)."""
        parent = self.materials_scroll

        # Concrete (Concrete02) - simplified inputs
        # Visible fields:
        #   1) fc' (MPa)  - user
        #   2) Ec (MPa)   - auto from fc' but editable
        #   3) ft (MPa)   - auto from fc' but editable
        # Hidden/auto-computed in the builder:
        #   eps0, epsu, lambda, Ets, fcu
        self._section(parent, "Concrete")

        f1 = self._row(parent)
        self.mat_fc = self._entry(f1, "fc'", 35.0, 0, label_width=35)
        self.mat_Ec = self._entry(f1, "Ec", 0.0, 2, label_width=35)

        f2 = self._row(parent)
        self.mat_ft = self._entry(f2, "ft", 0.0, 0, label_width=25)

        # Auto-update Ec and ft when fc changes (unless user overrides)
        self._conc_Ec_override = False
        self._conc_ft_override = False

        def _mark_Ec_override(_=None):
            try:
                txt = (self.mat_Ec.get() or "").strip()
                self._conc_Ec_override = bool(txt)
            except Exception:
                self._conc_Ec_override = True

        def _mark_ft_override(_=None):
            try:
                txt = (self.mat_ft.get() or "").strip()
                self._conc_ft_override = bool(txt)
            except Exception:
                self._conc_ft_override = True

        self.mat_Ec.bind("<KeyRelease>", lambda e: (_mark_Ec_override(), self._schedule_redraw()))
        self.mat_ft.bind("<KeyRelease>", lambda e: (_mark_ft_override(), self._schedule_redraw()))

        def _update_concrete_suggested(_=None):
            # ACI-style suggestions from fc' (MPa)
            try:
                fc_in = float((self.mat_fc.get() or "").strip().replace(',', '.'))
            except Exception:
                return
            fc_abs = abs(fc_in)
            if fc_abs <= 0:
                return
            Ec_s = 4700.0 * (fc_abs ** 0.5)
            ft_s = 0.33 * (fc_abs ** 0.5)
            try:
                if not self._conc_Ec_override:
                    self.mat_Ec.delete(0, "end")
                    self.mat_Ec.insert(0, f"{Ec_s:.3f}")
                if not self._conc_ft_override:
                    self.mat_ft.delete(0, "end")
                    self.mat_ft.insert(0, f"{ft_s:.3f}")
            except Exception:
                pass

        self.mat_fc.bind("<KeyRelease>", lambda e: (_update_concrete_suggested(), self._schedule_redraw()))
        self.mat_fc.bind("<FocusOut>", lambda e: (_update_concrete_suggested(), self._schedule_redraw(200)))
        # Populate initial suggestions
        _update_concrete_suggested()

        # Rebar
        self._section(parent, "Rebar")
        fr1 = self._row(parent)
        self.mat_rebar_fy = self._entry(fr1, "fy", 500.0, 0, label_width=25)
        self.mat_rebar_E = self._entry(fr1, "Es", 200000.0, 2, label_width=25)

        fr2 = self._row(parent)
        self.mat_rebar_b = self._entry(fr2, "b", 0.01, 0, label_width=20)
        self.mat_rebar_R0 = self._entry(fr2, "R0", 18.0, 2, label_width=25)

        fr3 = self._row(parent)
        self.mat_rebar_cR1 = self._entry(fr3, "cR1", 0.925, 0, label_width=30)
        self.mat_rebar_cR2 = self._entry(fr3, "cR2", 0.15, 2, label_width=30)

        # Steel Plate
        self._section(parent, "Steel Plate")
        fp1 = self._row(parent)
        self.mat_plate_fy = self._entry(fp1, "fy", 355.0, 0, label_width=25)
        self.mat_plate_E = self._entry(fp1, "Es", 200000.0, 2, label_width=25)

        fp2 = self._row(parent)
        # For Steel Plate, keep only the properties that are actually used:
        # - fy, Es, b are used for the plate constitutive model
        # - eps_u is used as the failure/stop criterion in moment-curvature plots
        # R0/cR1/cR2 are taken from Rebar (Steel02 calibration) to avoid redundant inputs.
        self.mat_plate_b = self._entry(fp2, "b", 0.01, 0, label_width=20)
        self.mat_plate_eps_u = self._entry(fp2, "eps_u", 0.15, 2, label_width=40)

    def _toggle_mat_fields(self):
        """Deprecated: calibration toggle removed (fields are always visible)."""
        return

    def _build_analysis_tab(self):
        """Analysis settings for OpenSees"""
        parent = self.analysis_scroll        
        # OpenSees Settings
        self._section(parent, "OpenSees Settings")
        
        fr1 = ctk.CTkFrame(parent, fg_color="transparent")
        fr1.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr1, text="OpenSees Path", text_color="#a8dadc").pack(side="left")
        
        # Browse button
        browse_btn = ctk.CTkButton(fr1, text="Browse...", width=70, height=24,
                                    command=self._browse_opensees,
                                    fg_color="#2a6f97", hover_color="#1d4e6e")
        browse_btn.pack(side="right", padx=(4, 0))
        
        self.os_exe_entry = ctk.CTkEntry(fr1, width=180)
        self.os_exe_entry.insert(0, os.path.join("opensees", "OpenSees.exe"))
        self.os_exe_entry.pack(side="right")
        
        # Mesh Settings
        self._section(parent, "Mesh Settings")
        f1 = self._row(parent)
        self.os_nelem = self._entry(f1, "Elements/Span (-)", 12, 0)
        # End Offset moved to Beam Dimensions tab (single source of truth)
        # Load Settings
        self._section(parent, "Load Settings")
        fr2 = ctk.CTkFrame(parent, fg_color="transparent")
        fr2.pack(fill="x", padx=8, pady=4)
        # Default selection is BOTH (pinned), user may change to Left/Right.
        ctk.CTkLabel(fr2, text="Loading Point", text_color="#a8dadc").pack(side="left")
        self.os_loadspan_var = ctk.StringVar(value="Both")
        self.os_loadspan_menu = ctk.CTkOptionMenu(
            fr2,
            values=["Left", "Right", "Both"],
            variable=self.os_loadspan_var,
            width=110,
        )
        self.os_loadspan_menu.pack(side="right")

        # Guided loading: lock axial translation at load point(s)
        self.var_guided_loading = ctk.BooleanVar(value=True)
        self.os_guided_chk = ctk.CTkCheckBox(fr2, text="Guided load (lock X at load points)",
                                             variable=self.var_guided_loading)
        self.os_guided_chk.pack(side="left", padx=(12,0))
        # Visualization export (full-field)
        self._section(parent, "Visualization Export")

        frv0 = self._row(parent)
        self.var_viz_export = ctk.BooleanVar(value=True)  # Auto-enabled for 3D viewing
        ctk.CTkCheckBox(
            frv0,
            text="Export full-field visualization files (NODE_COORDS.out, GLOBAL_DISP.out)",
            variable=self.var_viz_export
        ).pack(side="left", padx=6)

        frv1 = self._row(parent)
        self.in_viz_dt = self._entry(frv1, "Record interval dT (0 = every step)", 2.0, 0)  # Default 2 for balance

        # NOTE:
        # - No "Export Results" button in this tab (per UI spec).
        # - Control node selection removed; control node is fixed to Auto in the config.
        # OpenSees model dimension: this application runs the 3D model only (ndm=3, ndf=6).
        self.var_model3d = ctk.BooleanVar(value=True)
        # Displacement Control (simplified)
        self._section(parent, "Solver Settings (Arc-Length)")
        f2 = self._row(parent)
        self.os_dutarget = self._entry(f2, "Stop Limit δ (mm)", 30, 0)
        self.os_duinc = self._entry(f2, "Init. Arc Radius (mm)", 0.5, 2)

        # Auto numerical settings (recommended) + Advanced (hidden)
        f2a = self._row(parent)
        self.var_os_auto_num = ctk.BooleanVar(value=True)
        self.chk_os_auto_num = ctk.CTkCheckBox(
            f2a, text="Auto (Research defaults)",
            variable=self.var_os_auto_num
        )
        self.chk_os_auto_num.grid(row=0, column=0, columnspan=2, sticky="w", padx=6)

        # Presets (used when Auto is enabled)
        self.os_preset_var = ctk.StringVar(value="Batch / AI (Robust)")
        self.os_preset_menu = ctk.CTkOptionMenu(
            f2a,
            values=["Batch / AI (Robust)", "Thesis Plot (High Precision)"],
            variable=self.os_preset_var,
            width=220,
            command=lambda _=None: (self._update_os_num_label(), self._on_os_auto_num_changed()),
        )
        self.os_preset_menu.grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 0))

        self.btn_os_adv = ctk.CTkButton(f2a, text="Advanced", width=120, command=self._toggle_os_advanced)
        self.btn_os_adv.grid(row=0, column=2, sticky="e", padx=6)

        # Show computed settings for transparency (read-only)
        self.lbl_os_num = ctk.CTkLabel(f2a, text="", text_color="#a8dadc", anchor="e", font=("Arial", 10))
        self.lbl_os_num.grid(row=0, column=3, sticky="e", padx=6)

        # Advanced numerical settings (hidden by default)
        self._os_adv_visible = False
        self._os_adv_rows = []

        f2b = self._row(parent)
        self._os_adv_rows.append(f2b)

        f3 = self._row(parent)
        self.os_tol = self._entry(f3, "Tolerance (-)", 1e-4, 0)
        self.os_maxiter = self._entry(f3, "Max Iter (-)", 100, 2)
        self._os_adv_rows.append(f3)

        # start hidden
        for fr in self._os_adv_rows:
            fr.pack_forget()

        # wire events
        self.chk_os_auto_num.configure(command=self._on_os_auto_num_changed)
        self.os_dutarget.bind("<KeyRelease>", lambda _: self._update_os_num_label())
        self._update_os_num_label()
        # Analysis Name
        self._section(parent, "Analysis Name")
        fr3 = ctk.CTkFrame(parent, fg_color="transparent")
        fr3.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr3, text="Name", text_color="#a8dadc").pack(side="left")
        self.os_analysis_name = ctk.CTkEntry(fr3, width=200, placeholder_text="Auto timestamp if empty")
        self.os_analysis_name.pack(side="right")
        
        # Status
        self.os_status = ctk.CTkLabel(parent, text="Ready to analyze", text_color="#a8dadc", 
                                       wraplength=300, justify="left")
        self.os_status.pack(padx=10, pady=(15, 10), anchor="w")


    def _switch_view(self, view_name: str):
        """
        Switch the right-side view between:
          - "3D"      : main model viewer
          - "Results" : single-run results dashboard
          - "Scientific" : DOE / monitor_points explorer (disabled in SAMPLE-ONLY)
        """
        # Hide view frames (they live in self.view row=1)
        try:
            self.canvas_container.grid_remove()
        except Exception:
            pass
        try:
            self.results_frame.grid_remove()
        except Exception:
            pass
        try:
            self.scientific_frame.grid_remove()
        except Exception:
            pass

        # Show selected
        if view_name == "Results":
            self.results_frame.grid(row=1, column=0, sticky="nsew")
        elif view_name == "Scientific":
            if getattr(self, "scientific_frame", None) is None:
                try:
                    messagebox.showinfo("Scientific", "Scientific view is disabled in SAMPLE-ONLY mode.")
                except Exception:
                    pass
                view_name = "Results"
                self.results_frame.grid(row=1, column=0, sticky="nsew")
            else:
                self.scientific_frame.grid(row=1, column=0, sticky="nsew")
        else:
            # default: 3D
            self.canvas_container.grid(row=1, column=0, sticky="nsew")

        # Update toggle button colors (active / inactive)
        active = "#00d4ff"
        inactive = "#0f3460"
        text_active = "#000"
        text_inactive = "#fff"

        try:
            self.btn_3d.configure(fg_color=active if view_name == "3D" else inactive,
                                  text_color=text_active if view_name == "3D" else text_inactive)
            self.btn_results.configure(fg_color=active if view_name == "Results" else inactive,
                                       text_color=text_active if view_name == "Results" else text_inactive)
            if getattr(self, "btn_scientific", None) is not None:
                self.btn_scientific.configure(fg_color=active if view_name == "Scientific" else inactive,
                                          text_color=text_active if view_name == "Scientific" else text_inactive)
        except Exception:
            pass

    def _build_results_view(self):
        """Build results view with 4 plots and saved analyses list"""
        self.results_frame = ctk.CTkFrame(self.view, fg_color="#0a0a0a", corner_radius=0)
        # Don't grid it yet - will be shown when switching views

        # Layout: fixed left sidebar + plots on the right (original layout)
        self.results_frame.grid_rowconfigure(0, weight=1)
        self.results_frame.grid_columnconfigure(0, weight=0, minsize=260)
        self.results_frame.grid_columnconfigure(1, weight=1)

        # Left sidebar (fixed)
        self.results_sidebar = ctk.CTkFrame(self.results_frame, fg_color="#16213e", corner_radius=0, width=260)
        self.results_sidebar.grid(row=0, column=0, sticky="nsew", padx=(5, 0), pady=5)
        self.results_sidebar.grid_propagate(False)
        self.results_sidebar.grid_rowconfigure(0, weight=1)
        self.results_sidebar.grid_columnconfigure(0, weight=1)

        # Keep the sidebar fixed (non-scroll) and only scroll the saved list.
        sidebar_scroll = ctk.CTkFrame(self.results_sidebar, fg_color="transparent")
        sidebar_scroll.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        
                # Create 4-plot summary figure (2x2) so all summary curves have equal size
        self.results_fig = Figure(figsize=(12, 7.2), facecolor='#0a0a0a')
        self.results_fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.10, hspace=0.35, wspace=0.25)

        # 2x2 summary: P-δ, Middle reaction, Compare, Moment redistribution
        self.ax_pd = self.results_fig.add_subplot(221)
        self.ax_energy = self.results_fig.add_subplot(222)
        self.ax_compare = self.results_fig.add_subplot(223)
        self.ax_beta = self.results_fig.add_subplot(224)

        for ax in [self.ax_pd, self.ax_energy, self.ax_compare, self.ax_beta]:
            ax.set_facecolor('#0a0a0a')
            ax.tick_params(colors='#888')
            ax.spines['bottom'].set_color('#444')
            ax.spines['top'].set_color('#444')
            ax.spines['left'].set_color('#444')
            ax.spines['right'].set_color('#444')
            ax.grid(True, alpha=0.2, color='#444')

        self.ax_pd.set_title("P-δ Curve (Total Load)", color='#00d4ff', fontsize=11)
        self.ax_pd.set_xlabel("δ (mm)", color='#888')
        self.ax_pd.set_ylabel("Total Load P_total (kN)", color='#888')

        self.ax_energy.set_title("Middle Support Reaction vs Total Load", color='#00d4ff', fontsize=11)
        self.ax_energy.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_energy.set_ylabel("Middle Reaction R_mid (kN)", color='#888')

        self.ax_compare.set_title("Compare Analyses", color='#00d4ff', fontsize=11)
        self.ax_compare.set_xlabel("δ (mm)", color='#888')
        self.ax_compare.set_ylabel("P (kN)", color='#888')

        self.ax_beta.set_title("Moment Redistribution (β)", color='#00d4ff', fontsize=11)
        self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_beta.set_ylabel("β (–)", color='#888')
# Scrollable plots area (right)
        self.plots_scroll = ctk.CTkScrollableFrame(self.results_frame, fg_color="#0a0a0a")
        self.plots_scroll.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.plots_scroll.grid_columnconfigure(0, weight=1)
        self.plots_scroll.grid_columnconfigure(1, weight=1)

        # ---- Plot group 1: 2x2 summary figure ----
        results_canvas_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        results_canvas_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=0, pady=(0, 12))

        self.results_canvas = FigureCanvasTkAgg(self.results_fig, master=results_canvas_frame)
        self.results_canvas_widget = self.results_canvas.get_tk_widget()
        self.results_canvas_widget.configure(background='#0a0a0a')
        self.results_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 4: Moment-Curvature (M-κ) for Hogging & Sagging ----
        mk_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        mk_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=0, pady=(0, 8))

        self.mk_fig = Figure(figsize=(12, 5), facecolor='#0a0a0a')
        self.mk_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.15, wspace=0.25)
        
        # Two subplots: Hogging (composite) and Sagging (RC)
        self.ax_mk_hog = self.mk_fig.add_subplot(121)
        self.ax_mk_sag = self.mk_fig.add_subplot(122)
        
        for ax in [self.ax_mk_hog, self.ax_mk_sag]:
            ax.set_facecolor('#0a0a0a')
            ax.tick_params(colors='#888')
            ax.grid(True, alpha=0.2, color='#444')
            ax.spines['bottom'].set_color('#444')
            ax.spines['top'].set_color('#444')
            ax.spines['left'].set_color('#444')
            ax.spines['right'].set_color('#444')
        
        self.ax_mk_hog.set_title("M-κ Hogging (Composite)", color='#ff6b6b', fontsize=11)
        self.ax_mk_hog.set_xlabel("κ (1/mm)", color='#888')
        self.ax_mk_hog.set_ylabel("M (kN·m)", color='#888')
        
        self.ax_mk_sag.set_title("M-κ Sagging (RC)", color='#4ecdc4', fontsize=11)
        self.ax_mk_sag.set_xlabel("κ (1/mm)", color='#888')
        self.ax_mk_sag.set_ylabel("M (kN·m)", color='#888')

        self.mk_canvas = FigureCanvasTkAgg(self.mk_fig, master=mk_frame)
        self.mk_canvas_widget = self.mk_canvas.get_tk_widget()
        self.mk_canvas_widget.configure(background='#0a0a0a')
        self.mk_canvas_widget.pack(fill="both", expand=True)
        
        # Initialize M-κ results storage
        self._mk_results = {"hogging": None, "sagging": None}


        # ---- Plot group 5: Curvature at Critical Points (κ vs P) ----
        kappa_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        kappa_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=(0, 8))

        self.kappa_fig = Figure(figsize=(6, 3.4), facecolor='#0a0a0a')
        self.kappa_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_kappa = self.kappa_fig.add_subplot(111)
        self.ax_kappa.set_facecolor('#0a0a0a')
        self.ax_kappa.tick_params(colors='#888')
        self.ax_kappa.grid(True, alpha=0.2, color='#444')
        self.ax_kappa.set_title("Curvature at Critical Points (κ vs P)", color='#00d4ff', fontsize=11)
        self.ax_kappa.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_kappa.set_ylabel("κ (1/mm)  (absolute, +)", color='#888')

        self.kappa_canvas = FigureCanvasTkAgg(self.kappa_fig, master=kappa_frame)
        self.kappa_canvas_widget = self.kappa_canvas.get_tk_widget()
        self.kappa_canvas_widget.configure(background='#0a0a0a')
        self.kappa_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 6: Rotations (Rz) at Critical Points ----
        rot_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        rot_frame.grid(row=1, column=1, sticky="nsew", padx=(6, 0), pady=(0, 8))

        self.rot_fig = Figure(figsize=(6, 3.4), facecolor='#0a0a0a')
        self.rot_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_rot = self.rot_fig.add_subplot(111)
        self.ax_rot.set_facecolor('#0a0a0a')
        self.ax_rot.tick_params(colors='#888')
        self.ax_rot.grid(True, alpha=0.2, color='#444')
        self.ax_rot.set_title("Rotations at Critical Points (Rz vs P)", color='#00d4ff', fontsize=11)
        self.ax_rot.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_rot.set_ylabel("Rotation Rz (rad)", color='#888')

        self.rot_canvas = FigureCanvasTkAgg(self.rot_fig, master=rot_frame)
        self.rot_canvas_widget = self.rot_canvas.get_tk_widget()
        self.rot_canvas_widget.configure(background='#0a0a0a')
        self.rot_canvas_widget.pack(fill="both", expand=True)

        
        # --- Left sidebar contents (fixed, full-height list) ---
        # Use grid (not pack) so the saved-analyses list can expand to full height.
        sidebar_scroll.grid_rowconfigure(1, weight=1)
        sidebar_scroll.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sidebar_scroll,
            text="Saved Analyses",
            font=("Arial", 12, "bold"),
            text_color="#5dade2"
        ).grid(row=0, column=0, padx=10, pady=(10, 6), sticky="w")

        # Scrollable list that fills the available height
        self.saved_list_frame = ctk.CTkScrollableFrame(sidebar_scroll, fg_color="transparent", height=10)
        self.saved_list_frame.grid(row=1, column=0, padx=8, pady=(0, 6), sticky="nsew")

        self.summary_label = ctk.CTkLabel(
            sidebar_scroll,
            text="No analysis yet",
            text_color="#888",
            wraplength=235,
            justify="left",
            font=("Arial", 9)
        )
        self.summary_label.grid(row=2, column=0, padx=10, pady=(0, 6), sticky="ew")

        # Buttons (kept at the bottom). Add more buttons here when needed.
        btns = ctk.CTkFrame(sidebar_scroll, fg_color="transparent")
        btns.grid(row=3, column=0, padx=8, pady=(0, 6), sticky="ew")
        btns.grid_columnconfigure(0, weight=1)

        # 3D viewer — colored only (no selection dialog)
        self.btn_results_3d = ctk.CTkButton(
            btns,
            text="3D View",
            image=self._icons.get("model3d"),
            compound="left",
            command=self._open_colored_3d_view,
            height=34,
            font=("Arial", 12, "bold"),
            fg_color="#e67e22",
            hover_color="#d35400",
            text_color="#fff",
        )
        self.btn_results_3d.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        # Export Results (Excel)
        self.btn_results_export = ctk.CTkButton(
            btns,
            text="Export Results",
            image=self._icons.get("results"),
            compound="left",
            command=self._export_results_curves_dialog,
            height=34,
            font=("Arial", 12, "bold"),
            fg_color="#27ae60",
            hover_color="#1e8449",
            text_color="#fff",
        )
        self.btn_results_export.grid(row=1, column=0, sticky="ew")


        # Section tool
        self.btn_results_mk = ctk.CTkButton(
            btns,
            text="Compute M-κ",
            command=self._compute_mk_curves,
            height=30,
            font=("Arial", 11),
            fg_color="#e74c3c",
            hover_color="#c0392b",
            text_color="#fff",
        )
        self.btn_results_mk.grid(row=1, column=0, sticky="ew", pady=(0, 4))

        self.mk_status_label = ctk.CTkLabel(
            btns,
            text="",
            text_color="#666",
            wraplength=235,
            justify="left",
            font=("Arial", 9),
        )
        self.mk_status_label.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        # NOTE: No export button here (per UI spec). Results export is intentionally hidden.

    def _build_scientific_results_view(self):
        """
        Scientific Results tab:
        - Browse DOE results folder (default: ./results_doe)
        - Select a sample that contains monitor_points.csv
        - Plot (Load-Deflection), (Moments at P0/P1/S), (Beta at P1R)
        - Show the table and export to CSV/XLSX
        """
        self.scientific_frame = ctk.CTkFrame(self.view, fg_color="#0a0a0a", corner_radius=0)
        parent = self.scientific_frame

        parent.grid_rowconfigure(1, weight=3)
        parent.grid_rowconfigure(2, weight=2)
        parent.grid_columnconfigure(0, weight=1)

        # ------------------------------
        # Controls (top bar)
        # ------------------------------
        ctrl = ctk.CTkFrame(parent)
        ctrl.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        ctrl.grid_columnconfigure(1, weight=1)
        ctrl.grid_columnconfigure(4, weight=1)

        self.sci_results_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "results_doe"))
        self.sci_sample_var = tk.StringVar(value="")

        ctk.CTkLabel(ctrl, text="Results folder:").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        self.sci_dir_entry = ctk.CTkEntry(ctrl, textvariable=self.sci_results_dir_var)
        self.sci_dir_entry.grid(row=0, column=1, padx=8, pady=8, sticky="ew")
        ctk.CTkButton(ctrl, text="Browse", width=90, command=self._sci_browse_results_dir).grid(
            row=0, column=2, padx=6, pady=8, sticky="w"
        )

        ctk.CTkLabel(ctrl, text="Sample:").grid(row=0, column=3, padx=(16, 6), pady=8, sticky="e")
        self.sci_sample_menu = ctk.CTkOptionMenu(ctrl, variable=self.sci_sample_var, values=["(none)"])
        self.sci_sample_menu.grid(row=0, column=4, padx=8, pady=8, sticky="ew")

        ctk.CTkButton(ctrl, text="Refresh", width=90, command=self._sci_refresh_samples).grid(
            row=0, column=5, padx=6, pady=8, sticky="w"
        )
        ctk.CTkButton(ctrl, text="Analyze & Plot", width=130, command=self._sci_load_selected).grid(
            row=0, column=6, padx=6, pady=8, sticky="w"
        )

        self.sci_export_btn = ctk.CTkButton(ctrl, text="Export Table", width=110, command=self._sci_export_current)
        self.sci_export_btn.grid(row=0, column=7, padx=(18, 4), pady=8, sticky="e")
        
        # NEW: Export all curves to Excel
        self.sci_export_curves_btn = ctk.CTkButton(ctrl, text="[CHART] Export Curves", width=130, command=self._sci_export_all_curves)
        self.sci_export_curves_btn.grid(row=0, column=8, padx=4, pady=8, sticky="e")

        self.sci_batch_plot_btn = ctk.CTkButton(ctrl, text="Generate Plots (All)", width=160, command=self._sci_generate_all_plots)
        self.sci_batch_plot_btn.grid(row=0, column=9, padx=6, pady=8, sticky="e")

        # ------------------------------
        # Plot area (3 sub-tabs)
        # ------------------------------
        self.sci_plot_tabs = ctk.CTkTabview(parent)
        self.sci_plot_tabs.grid(row=1, column=0, padx=10, pady=(0, 8), sticky="nsew")

        tab_ld = self.sci_plot_tabs.add("Load–Deflection")
        tab_m  = self.sci_plot_tabs.add("Moments (P0/P1/S)")
        tab_b  = self.sci_plot_tabs.add("Beta (P1R)")

        # Matplotlib figures (one per tab to keep it clean)
        self.sci_fig_ld = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_ld = self.sci_fig_ld.add_subplot(111)
        self.sci_canvas_ld = FigureCanvasTkAgg(self.sci_fig_ld, master=tab_ld)
        self.sci_canvas_ld.get_tk_widget().pack(fill="both", expand=True)

        self.sci_fig_m = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_m = self.sci_fig_m.add_subplot(111)
        self.sci_canvas_m = FigureCanvasTkAgg(self.sci_fig_m, master=tab_m)
        self.sci_canvas_m.get_tk_widget().pack(fill="both", expand=True)

        self.sci_fig_b = Figure(figsize=(8, 4), dpi=100)
        self.sci_ax_b = self.sci_fig_b.add_subplot(111)
        self.sci_canvas_b = FigureCanvasTkAgg(self.sci_fig_b, master=tab_b)
        self.sci_canvas_b.get_tk_widget().pack(fill="both", expand=True)

        # ------------------------------
        # Table area (bottom)
        # ------------------------------
        table_wrap = ctk.CTkFrame(parent)
        table_wrap.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="nsew")
        table_wrap.grid_rowconfigure(0, weight=1)
        table_wrap.grid_columnconfigure(0, weight=1)

        self.sci_tree = ttk.Treeview(table_wrap, show="headings")
        self.sci_tree.grid(row=0, column=0, sticky="nsew")

        yscroll = ttk.Scrollbar(table_wrap, orient="vertical", command=self.sci_tree.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        self.sci_tree.configure(yscrollcommand=yscroll.set)

        xscroll = ttk.Scrollbar(table_wrap, orient="horizontal", command=self.sci_tree.xview)
        xscroll.grid(row=1, column=0, sticky="ew")
        self.sci_tree.configure(xscrollcommand=xscroll.set)

        # internal state
        self._sci_sample_to_csv = {}
        self._sci_current_df = None

        # initial scan
        self._sci_refresh_samples()

    def _sci_browse_results_dir(self):
        d = filedialog.askdirectory(title="Select results folder")
        if d:
            self.sci_results_dir_var.set(d)
            self._sci_refresh_samples()

    def _sci_refresh_samples(self):
        base_dir = self.sci_results_dir_var.get().strip()
        self._sci_sample_to_csv = {}

        if not base_dir or not os.path.isdir(base_dir):
            self.sci_sample_menu.configure(values=["(none)"])
            self.sci_sample_var.set("(none)")
            return

        csv_paths = glob.glob(os.path.join(base_dir, "**", "monitor_points.csv"), recursive=True)

        # build a stable, human-friendly sample id = relative path of its folder
        for p in csv_paths:
            sample_dir = os.path.dirname(p)
            rel = os.path.relpath(sample_dir, base_dir)
            self._sci_sample_to_csv[rel] = p

        samples = sorted(self._sci_sample_to_csv.keys())
        if not samples:
            self.sci_sample_menu.configure(values=["(none)"])
            self.sci_sample_var.set("(none)")
            return

        self.sci_sample_menu.configure(values=samples)
        if self.sci_sample_var.get() not in samples:
            self.sci_sample_var.set(samples[0])

    def _sci_load_selected(self):
        sample = self.sci_sample_var.get()
        csv_path = self._sci_sample_to_csv.get(sample)

        if not csv_path or not os.path.exists(csv_path):
            messagebox.showerror("Scientific Results", "monitor_points.csv not found for the selected sample.")
            return

        try:
            df = (pd.read_excel(csv_path, sheet_name='Samples') if csv_path.lower().endswith('.xlsx') else pd.read_csv(csv_path))
        except Exception as e:
            messagebox.showerror("Scientific Results", f"Failed to read CSV:\n{e}")
            return

        if df is None or df.empty:
            messagebox.showwarning("Scientific Results", "Selected Dataset is empty.")
            return

        self._sci_current_df = df
        self._sci_update_table(df)
        self._sci_update_plots(df, title=sample)

    def _sci_update_table(self, df: pd.DataFrame):
        # expected columns in v45:
        # step, P_kN, delta_mm, M_P0R_kNm, M_P1R_kNm, M_SR_kNm, Beta_P1R
        preferred = ["step", "P_kN", "delta_mm", "M_P0R_kNm", "M_P1R_kNm", "M_SR_kNm", "Beta_P1R"]
        cols = [c for c in preferred if c in df.columns] or list(df.columns)

        # clear existing
        for item in self.sci_tree.get_children():
            self.sci_tree.delete(item)

        self.sci_tree["columns"] = cols
        for c in cols:
            self.sci_tree.heading(c, text=c)
            self.sci_tree.column(c, width=110, anchor="center")

        # limit rows for UI responsiveness
        max_rows = 500
        for _, row in df.head(max_rows).iterrows():
            vals = []
            for c in cols:
                v = row[c]
                try:
                    v = float(v)
                    vals.append(round(v, 6))
                except Exception:
                    vals.append(str(v))
            self.sci_tree.insert("", "end", values=vals)

    def _sci_update_plots(self, df: pd.DataFrame, title: str = ""):
        # Load–Deflection
        self.sci_ax_ld.clear()
        if "delta_mm" in df.columns and "P_kN" in df.columns:
            self.sci_ax_ld.plot(df["delta_mm"], df["P_kN"])
            self.sci_ax_ld.set_xlabel("Deflection (mm)")
            self.sci_ax_ld.set_ylabel("Load (kN)")
            self.sci_ax_ld.set_title(f"Load vs Deflection — {title}")
            self.sci_ax_ld.grid(True, alpha=0.3)
        else:
            self.sci_ax_ld.text(0.5, 0.5, "Missing columns: delta_mm / P_kN", ha="center", va="center")

        self.sci_canvas_ld.draw()

        # Moments
        self.sci_ax_m.clear()
        if "P_kN" in df.columns:
            for col, lab in [("M_P0R_kNm", "P0 (Support)"), ("M_P1R_kNm", "P1R (End-Plate)"), ("M_SR_kNm", "SR (Midspan)")]:
                if col in df.columns:
                    self.sci_ax_m.plot(df["P_kN"], df[col], label=lab)
            self.sci_ax_m.set_xlabel("Load (kN)")
            self.sci_ax_m.set_ylabel("Moment (kN·m)")
            self.sci_ax_m.set_title(f"Moments at P0/P1/S — {title}")
            self.sci_ax_m.grid(True, alpha=0.3)
            self.sci_ax_m.legend(loc="best")
        else:
            self.sci_ax_m.text(0.5, 0.5, "Missing column: P_kN", ha="center", va="center")

        self.sci_canvas_m.draw()

        # Beta
        self.sci_ax_b.clear()
        if "P_kN" in df.columns and "Beta_P1R" in df.columns:
            self.sci_ax_b.plot(df["P_kN"], df["Beta_P1R"])
            self.sci_ax_b.axhline(1.0, linestyle=":", linewidth=1.0)
            self.sci_ax_b.set_xlabel("Load (kN)")
            self.sci_ax_b.set_ylabel("Beta = M_FE / M_elastic")
            self.sci_ax_b.set_title(f"Redistribution Factor β at P1R — {title}")
            self.sci_ax_b.set_ylim(0.0, max(1.5, float(df["Beta_P1R"].max()) * 1.05))
            self.sci_ax_b.grid(True, alpha=0.3)
        else:
            self.sci_ax_b.text(0.5, 0.5, "Missing columns: P_kN / Beta_P1R", ha="center", va="center")

        self.sci_canvas_b.draw()

    def _sci_export_current(self):
        if self._sci_current_df is None or self._sci_current_df.empty:
            messagebox.showinfo("Scientific Results", "Nothing to export. Load a sample first.")
            return

        path = filedialog.asksaveasfilename(
            title="Export table",
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")],
        )
        if not path:
            return

        try:
            if path.lower().endswith(".csv"):
                self._sci_current_df.to_csv(path, index=False)
            else:
                self._sci_current_df.to_excel(path, index=False)
            messagebox.showinfo("Scientific Results", f"Exported table:\n{path}")
        except Exception as e:
            messagebox.showerror("Scientific Results", f"Export failed:\n{e}")

    def _sci_export_all_curves(self):
        """
        Export all available curves from current results directory to a single Excel file.
        User selects which curves to export via checkboxes.
        """
        base_dir = self.sci_results_dir_var.get().strip()
        if not base_dir or not os.path.isdir(base_dir):
            messagebox.showerror("Export Curves", "Please select a valid results directory first.")
            return
        
        # Create selection dialog
        import tkinter as tk
        from tkinter import ttk
        
        dialog = tk.Toplevel(self)
        dialog.title("Export Curves to Excel")
        dialog.geometry("450x500")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()
        
        # Title
        title_label = tk.Label(dialog, text="Select Curves to Export", font=("Arial", 12, "bold"))
        title_label.pack(pady=10)
        
        # Frame for checkboxes
        checkbox_frame = tk.Frame(dialog)
        checkbox_frame.pack(padx=20, pady=10, fill="both", expand=True)
        
        # Define available curves
        curve_options = {
            "P-δ Curve (Displacement)": "curve_disp.out",
            "P-δ Curve (Load)": "curve_load.out",
            "Left Span Displacement": "disp_L.out",
            "Right Span Displacement": "disp_R.out",
            "Indicators (Summary)": "indicators.out",
            "Node Displacements (All)": "Node_displacements.out",
            "Force Reactions": "Node_forceReactions.out",
            "Moment Reactions": "Node_momentReactions.out",
            "Joint Rotation (Rz)": "rot_nMS_Rz.out",
            "Midspan Rotation (Rz)": "rot_midspan_Rz.out",
        }
        
        # Add forensic files if they exist
        forensic_dir = os.path.join(base_dir, "forensic")
        if os.path.isdir(forensic_dir):
            curve_options["Rebar Top Left (σ-ε)"] = "forensic/rebar_topL_ss.out"
            curve_options["Rebar Top Right (σ-ε)"] = "forensic/rebar_topR_ss.out"
            curve_options["Rebar Bottom Left (σ-ε)"] = "forensic/rebar_botL_ss.out"
            curve_options["Rebar Bottom Right (σ-ε)"] = "forensic/rebar_botR_ss.out"
            curve_options["Concrete Top (σ-ε)"] = "forensic/conc_top_ss.out"
        
        # Create checkboxes
        check_vars = {}
        row = 0
        for label, filename in curve_options.items():
            var = tk.BooleanVar(value=False)
            check_vars[label] = (var, filename)
            cb = tk.Checkbutton(checkbox_frame, text=label, variable=var, anchor="w")
            cb.grid(row=row, column=0, sticky="w", pady=2)
            row += 1
        
        # Select/Deselect all buttons
        button_frame = tk.Frame(dialog)
        button_frame.pack(pady=10)
        
        def select_all():
            for var, _ in check_vars.values():
                var.set(True)
        
        def deselect_all():
            for var, _ in check_vars.values():
                var.set(False)
        
        tk.Button(button_frame, text="Select All", command=select_all, width=12).pack(side="left", padx=5)
        tk.Button(button_frame, text="Deselect All", command=deselect_all, width=12).pack(side="left", padx=5)
        
        # Export button
        export_frame = tk.Frame(dialog)
        export_frame.pack(pady=10)
        
        def do_export():
            # Collect selected files
            selected = []
            for label, (var, filename) in check_vars.items():
                if var.get():
                    full_path = os.path.join(base_dir, filename)
                    if os.path.isfile(full_path):
                        selected.append((label, full_path))
            
            if not selected:
                messagebox.showwarning("Export Curves", "No curves selected!")
                return
            
            # Ask for save location
            output_path = filedialog.asksaveasfilename(
                title="Save Curves Excel File",
                defaultextension=".xlsx",
                filetypes=[("Excel files", "*.xlsx")],
                initialfile=f"curves_export_{os.path.basename(base_dir)}.xlsx"
            )
            
            if not output_path:
                return
            
            dialog.destroy()
            
            # Export in background thread
            def _worker():
                try:
                    import pandas as pd
                    from openpyxl import Workbook
                    from openpyxl.utils.dataframe import dataframe_to_rows
                    
                    # Create Excel writer
                    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                        for label, filepath in selected:
                            try:
                                # Read data
                                data = pd.read_csv(filepath, delim_whitespace=True, comment='#')
                                
                                # Clean sheet name (Excel limits: 31 chars, no special chars)
                                sheet_name = label[:31].replace('/', '-').replace('\\', '-').replace(':', '-')
                                
                                # Write to Excel
                                data.to_excel(writer, sheet_name=sheet_name, index=False)
                                
                            except Exception as e:
                                print(f"Warning: Failed to export {label}: {e}")
                                continue
                    
                    self.after(0, lambda: messagebox.showinfo(
                        "Export Curves", 
                        f"Successfully exported {len(selected)} curve(s) to:\n{output_path}"
                    ))
                    
                except Exception as e:
                    self.after(0, lambda msg=str(e): messagebox.showerror(
                        "Export Curves", 
                        f"Export failed:\n{msg}"
                    ))
            
            threading.Thread(target=_worker, daemon=True).start()
        
        tk.Button(export_frame, text="[CHART] Export Selected", command=do_export, 
                 width=20, bg="#2196F3", fg="white", font=("Arial", 10, "bold")).pack()
        
        # Cancel button
        tk.Button(export_frame, text="Cancel", command=dialog.destroy, width=20).pack(pady=5)

    def _sci_generate_all_plots(self):
        """
        Runs the plotting script (plot_results_batch.py) against the selected results directory.
        Saves 'analysis_plots.png' next to each monitor_points.csv.
        """
        base_dir = self.sci_results_dir_var.get().strip()
        if not base_dir or not os.path.isdir(base_dir):
            messagebox.showerror("Scientific Results", "Invalid results folder.")
            return

        def _worker():
            try:
                # Local import to keep GUI startup fast
                from doe_tools.plot_results_batch import plot_all_results
                n = plot_all_results(results_base_dir=base_dir, quiet=True)
                self.after(0, lambda n=n: messagebox.showinfo("Scientific Results", f"Generated plots for {n} sample(s)."))
            except Exception as e:
                err_msg = str(e)
                self.after(0, lambda msg=err_msg: messagebox.showerror("Scientific Results", f"Batch plotting failed:\n{msg}"))
            finally:
                self.after(0, lambda: self.sci_batch_plot_btn.configure(state="normal"))

        self.sci_batch_plot_btn.configure(state="disabled")
        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_redraw(self, delay_ms=1200):
        """Schedule a redraw after delay. Waits for user to finish typing."""
        if self._redraw_job:
            try:
                self.after_cancel(self._redraw_job)
            except Exception:
                pass
        self._redraw_job = self.after(delay_ms, self.draw_3d)

    # ========== REBAR LAYERS VISIBILITY ==========
    def _update_rebar_layer_visibility(self):
        """Show/hide layer 2 rows and layer gap based on selection."""
        try:
            hog_L = int(self.in_hog_layers.get())
        except (ValueError, AttributeError):
            hog_L = 1
        try:
            sag_L = int(self.in_sag_layers.get())
        except (ValueError, AttributeError):
            sag_L = 1

        # Hogging Layer 2
        if hog_L >= 2:
            if not self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack(fill="x", padx=5, pady=2, before=self.row_hog_comp)
        else:
            if self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack_forget()

        # Sagging Layer 2
        if sag_L >= 2:
            if not self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack(fill="x", padx=5, pady=2, before=self.row_sag_comp)
        else:
            if self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack_forget()

        # Show the "Layer gap" input only when at least one zone uses 2 layers.
        try:
            needs_gap = (hog_L >= 2) or (sag_L >= 2)
            if needs_gap:
                if not self.row_layer_gap.winfo_ismapped():
                    # Show at top of rebar section
                    self.row_layer_gap.pack(fill="x", padx=5, pady=2, before=self.in_hog_layers.master.master)
            else:
                if self.row_layer_gap.winfo_ismapped():
                    self.row_layer_gap.pack_forget()
        except Exception:
            pass

        self._schedule_redraw(500)

    # ========== FIGURE SYNC ==========
    def _sync_figsize_to_canvas(self):
        try:
            w = int(self.canvas_widget.winfo_width())
            h = int(self.canvas_widget.winfo_height())
            if w < 50 or h < 50:
                return
            try:
                dpi = float(self.canvas_widget.winfo_fpixels('1i'))
            except Exception:
                dpi = float(self.fig.get_dpi())
            if dpi <= 0:
                dpi = 100.0
            try:
                self.fig.set_dpi(dpi)
            except Exception:
                pass
            self.fig.set_size_inches(w / dpi, h / dpi, forward=True)
            fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
            self.fig.patch.set_facecolor(fig_bg)
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except Exception:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
            except Exception:
                pass
        except Exception:
            pass

    # ========== CANVAS EVENTS ==========
    def _on_canvas_resize(self, event):
        try:
            try:
                self.after_idle(self._sync_figsize_to_canvas)
            except Exception:
                pass
            try:
                canvas_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
                self.canvas._tkcanvas.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
            except Exception:
                pass
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except Exception:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor("C")
                except Exception:
                    pass
            except Exception:
                pass
            self.canvas.draw_idle()
        except Exception:
            pass

    def _on_mouse_move(self, event):
        # Track last cursor position on the main axis for cursor-zoom anchoring
        if event.inaxes == self.ax:
            self._last_mouse_event = event
            # While user rotates/pans the 3D view, keep the orientation triad in sync.
            self._schedule_triad_update(35)

    def _schedule_triad_update(self, delay_ms=35):
        """Throttle triad redraw so it doesn't hurt interaction performance."""
        if self._triad_job:
            try:
                self.after_cancel(self._triad_job)
            except Exception:
                pass
        self._triad_job = self.after(delay_ms, self._update_triad_from_main)

    def _update_triad_from_main(self):
        try:
            elev = getattr(self.ax, 'elev', None)
            azim = getattr(self.ax, 'azim', None)
            if elev is None or azim is None:
                elev, azim = 18, -65
            self._draw_axes_triad(float(elev), float(azim))
            self.canvas.draw_idle()
        except Exception:
            pass

    def _draw_axes_triad(self, elev, azim):
        """Draw an orientation triad (X/Y/Z) as a small overlay in the corner."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        axT = self.ax_triad
        axT.clear()
        try:
            axT.set_navigate(False)
        except Exception:
            pass

        # Match main view orientation
        try:
            axT.view_init(elev=elev, azim=azim)
        except Exception:
            pass

        # Keep it clean/fast
        try:
            axT.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass
        axT.set_xlim(0, 1)
        axT.set_ylim(0, 1)
        axT.set_zlim(0, 1)
        try:
            axT.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        # Draw arrows
        L = 0.85
        try:
            if PLOT_SWAP_YZ:
                # DISPLAY mapping: plot(x,y,z) = (x, z, y)
                # So: engineering Y (vertical) is shown along plot +Z
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y (vertical)
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")  # Z (width)
            else:
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")
        except Exception:
            # Fallback: simple lines if quiver not available
            if PLOT_SWAP_YZ:
                axT.plot([0, L], [0, 0], [0, 0])  # X
                axT.plot([0, 0], [0, 0], [0, L])  # Y
                axT.plot([0, 0], [0, L], [0, 0])  # Z
            else:
                axT.plot([0, L], [0, 0], [0, 0])
                axT.plot([0, 0], [0, L], [0, 0])
                axT.plot([0, 0], [0, 0], [0, L])

        # Labels
        try:
            axT.text(L + 0.05, 0, 0, "X", color="white", fontsize=10, weight="bold")
            if PLOT_SWAP_YZ:
                axT.text(0, 0, L + 0.05, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, L + 0.05, 0, "Z", color="white", fontsize=10, weight="bold")
            else:
                axT.text(0, L + 0.05, 0, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, 0, L + 0.05, "Z", color="white", fontsize=10, weight="bold")
        except Exception:
            pass

        axT.set_axis_off()

    def _anchor_from_cursor(self, event):
        xlim, ylim, zlim = self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d()
        bbox = self.ax.get_window_extent()
        if bbox.width <= 1 or bbox.height <= 1:
            return (0.5*(xlim[0]+xlim[1]), 0.5*(ylim[0]+ylim[1]), 0.5*(zlim[0]+zlim[1]))
        fx = clamp((event.x - bbox.x0) / bbox.width, 0, 1)
        fy = clamp((event.y - bbox.y0) / bbox.height, 0, 1)
        return (xlim[0]+fx*(xlim[1]-xlim[0]), ylim[0]+(1-fy)*(ylim[1]-ylim[0]), 0.5*(zlim[0]+zlim[1]))

    def _zoom_about_point(self, factor, anchor):
        x0, x1 = self.ax.get_xlim3d()
        y0, y1 = self.ax.get_ylim3d()
        z0, z1 = self.ax.get_zlim3d()
        ax_, ay_, az_ = anchor
        self.ax.set_xlim(ax_+(x0-ax_)/factor, ax_+(x1-ax_)/factor)
        self.ax.set_ylim(ay_+(y0-ay_)/factor, ay_+(y1-ay_)/factor)
        self.ax.set_zlim(az_+(z0-az_)/factor, az_+(z1-az_)/factor)

    def _on_scroll_zoom_cursor(self, event):
        if event.inaxes != self.ax: return
        factor = 1.15 if event.button == "up" else 1/1.15
        self._zoom_about_point(factor, self._anchor_from_cursor(event))
        self.canvas.draw_idle()

    def _zoom_button(self, direction):
        factor = 1.2 if direction > 0 else 1/1.2
        if self._last_mouse_event:
            anchor = self._anchor_from_cursor(self._last_mouse_event)
        else:
            x0, x1 = self.ax.get_xlim3d()
            y0, y1 = self.ax.get_ylim3d()
            z0, z1 = self.ax.get_zlim3d()
            anchor = (0.5*(x0+x1), 0.5*(y0+y1), 0.5*(z0+z1))
        self._zoom_about_point(factor, anchor)
        self.canvas.draw_idle()

    def _fit_view(self):
        if self._base_limits:
            (x0,x1), (y0,y1), (z0,z1) = self._base_limits
            self.ax.set_xlim(x0, x1); self.ax.set_ylim(y0, y1); self.ax.set_zlim(z0, z1)
            self.canvas.draw_idle()

    def _reset_view(self):
        try:
            elev, azim = float(self.in_elev.get()), float(self.in_azim.get())
        except (ValueError, AttributeError):
            elev, azim = 18, -65
        self.ax.view_init(elev=elev, azim=azim)
        self._fit_view()

    def _zoom_to_joint(self):
        """Zoom to the joint region to see bolts clearly"""
        try:
            # Get joint dimensions
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            P = self.PROTRUDE
            
            # Joint region limits (centered on joint)
            margin = 50
            x_min, x_max = -p_len/2 - margin, p_len/2 + margin
            y_min, y_max = -margin, H + top_t + P + margin
            z_min, z_max = -b/2 - side_t - P - margin, b/2 + side_t + P + margin
            
            # Make equal aspect ratio
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(z_min, z_max)
                self.ax.set_zlim(y_min, y_max)
            else:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(y_min, y_max)
                self.ax.set_zlim(z_min, z_max)
            
            # Set good viewing angle for joint
            self.ax.view_init(elev=25, azim=-50)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Zoom to joint error: {e}")

    def _quality_params(self):
        """Rendering preset (fixed to Fast)."""
        # Fixed to the Fast preset; the Quality mode and its UI have been removed.
        if ABAQUS_STYLE:
            return dict(n_theta=4, n_arc=3, use_simple=False, stirrup_simple=True)
        return dict(n_theta=4, n_arc=3, use_simple=True, stirrup_simple=True)

    def _update_axes_triad(self, elev=None, azim=None):
        """Draw a small XYZ axes triad in the corner of the 3D viewport."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        ax = self.ax_triad
        ax.clear()
        ax.set_axis_off()

        try:
            if elev is None:
                elev = getattr(self.ax, "elev", 20)
            if azim is None:
                azim = getattr(self.ax, "azim", -60)
            ax.view_init(elev=float(elev), azim=float(azim))
        except Exception:
            pass

        # Keep fixed limits so the triad doesn't auto-scale
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)

        # Draw arrows (quiver) + labels
        try:
            if PLOT_SWAP_YZ:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")  # Z
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0, 0.92, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0.92, 0, "Z", fontsize=10, color="#cce0ff")
            else:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0.92, 0, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0, 0.92, "Z", fontsize=10, color="#cce0ff")
        except Exception:
            # Fallback if quiver fails on some backends
            if PLOT_SWAP_YZ:
                ax.plot([0, 0.85], [0, 0], [0, 0])  # X
                ax.plot([0, 0], [0, 0], [0, 0.85])  # Y
                ax.plot([0, 0], [0, 0.85], [0, 0])  # Z
            else:
                ax.plot([0, 0.85], [0, 0], [0, 0])
                ax.plot([0, 0], [0, 0.85], [0, 0])
                ax.plot([0, 0], [0, 0], [0, 0.85])

    def _safe_float(self, s, default=0.0):
        """Safely convert string to float, return default on error"""
        try:
            return float(s.strip().replace(',', '.'))
        except (ValueError, AttributeError):
            return default
    
    def _normalize_and_validate_materials(self, mats: dict) -> tuple[dict, list[str], list[str]]:
        """Normalize material params to OpenSees conventions and validate common mistakes.

        Returns: (normalized_mats, warnings, errors)
        - Concrete02 expects compressive strengths/strains to be negative (fc, epsc0, fcu, epscu).
        - Ec/Es must be > 0 (otherwise singular stiffness at step 1).
        """
        warnings: list[str] = []
        errors: list[str] = []
        nm = dict(mats) if isinstance(mats, dict) else {}

        # ---- Concrete02 sign conventions ----
        for k in ("fc", "fcu"):
            if k in nm and nm[k] is not None:
                try:
                    v = float(nm[k])
                    if v > 0:
                        nm[k] = -abs(v)
                        warnings.append(f"Concrete02: converted {k} to negative (OpenSees convention).")
                except Exception:
                    pass
        for k in ("epsc0", "epscu"):
            if k in nm and nm[k] is not None:
                try:
                    v = float(nm[k])
                    if v > 0:
                        nm[k] = -abs(v)
                        warnings.append(f"Concrete02: converted {k} to negative (OpenSees convention).")
                except Exception:
                    pass

        # ---- Required stiffness ----
        try:
            if float(nm.get("Ec", 0.0)) <= 0:
                errors.append("Ec (Concrete modulus) must be > 0.")
        except Exception:
            errors.append("Ec (Concrete modulus) must be a valid number > 0.")

        for k in ("rebar_E", "plate_E"):
            if k in nm:
                try:
                    if float(nm.get(k, 0.0)) <= 0:
                        errors.append(f"{k} (Steel modulus) must be > 0.")
                except Exception:
                    errors.append(f"{k} must be a valid number > 0.")

        # ---- Basic sanity for Steel02 ----
        for k in ("rebar_b", "plate_b"):
            if k in nm:
                try:
                    b = float(nm[k])
                    if not (0.0 <= b <= 0.2):
                        warnings.append(f"{k}: unusual b={b} (typical 0.005–0.02).")
                except Exception:
                    pass

        # ---- Concrete strain sanity ----
        try:
            epsc0 = float(nm.get("epsc0", -0.002))
            epscu = float(nm.get("epscu", -0.006))
            if epsc0 >= 0 or epscu >= 0:
                errors.append("Concrete02 strains epsc0 and epscu must be negative.")
            if abs(epsc0) < 1e-6 or abs(epscu) < 1e-6:
                errors.append("Concrete02 strains epsc0/epscu cannot be zero.")
            if abs(epscu) <= abs(epsc0):
                warnings.append("Concrete02: epscu magnitude should be larger than epsc0 (post-peak).")
        except Exception:
            pass

        return nm, warnings, errors

    def _safe_int(self, s, default=0):
        """Safely convert string to int, return default on error"""
        try:
            return int(float(s.strip().replace(',', '.')))
        except (ValueError, AttributeError):
            return default

    # ==========================================================
    # Stability helpers (GUI actions)
    # ==========================================================

    def _browse_opensees(self):
        """Select OpenSees executable and populate the entry."""
        try:
            filetypes = [("OpenSees executable", "OpenSees.exe"), ("Windows executable", "*.exe"), ("All files", "*.*")]
            path = filedialog.askopenfilename(title="Select OpenSees executable", filetypes=filetypes)
            if not path:
                return
            if hasattr(self, "os_exe_entry"):
                self.os_exe_entry.delete(0, "end")
                self.os_exe_entry.insert(0, path)
        except Exception as e:
            try:
                messagebox.showerror("Browse OpenSees", f"Failed to pick OpenSees executable:\n{e}")
            except Exception:
                print("[ERROR] Browse OpenSees:", e)

    def _collect_params(self):
        """Collect current GUI inputs into a single params dict consumed by the 3D OpenSees pipeline.

        IMPORTANT:
        - Keep GUI field names as the single source of truth.
        - Map GUI inputs -> builder keys (opensees/tcl_builder_3d.py).
        """
        # ---- Beam / RC section ----
        beam = {
            "h": self._safe_float(self.in_H.get() if hasattr(self, "in_H") else "", 500.0),
            "b": self._safe_float(self.in_b.get() if hasattr(self, "in_b") else "", 250.0),
            "span": self._safe_float(self.in_span.get() if hasattr(self, "in_span") else "", 1500.0),
            "cover": self._safe_float(self.in_cover.get() if hasattr(self, "in_cover") else "", 35.0),
            "end_offset_mm": self._safe_float(self.os_endoff.get() if hasattr(self, "os_endoff") else "", 0.0),
        }

        # ---- Steel plate ----
        plate_length = self._safe_float(self.in_p_len.get() if hasattr(self, "in_p_len") else "", 800.0)
        t_top = self._safe_float(self.in_top_t.get() if hasattr(self, "in_top_t") else "", 12.0)
        t_side = self._safe_float(self.in_side_t.get() if hasattr(self, "in_side_t") else "", 10.0)
        plate = {
            "length": plate_length,
            "t_top": t_top,
            "t_side": t_side,
        }

        # ---- Connection: web bolts + top anchors ----
        web_pattern = self._parse_int_list(self.in_pattern.get() if hasattr(self, "in_pattern") else "", default=[2, 2, 2, 2])
        web_pattern = [max(1, int(v)) for v in web_pattern] if web_pattern else [2, 2, 2, 2]
        top_pattern = self._parse_int_list(self.in_top_pattern.get() if hasattr(self, "in_top_pattern") else "", default=[2, 2, 2])
        top_pattern = [max(1, int(v)) for v in top_pattern] if top_pattern else [2, 2, 2]

        conn = {
            "web_bolts": {
                "pattern": web_pattern,
                "edge_x": self._safe_float(self.in_edge_x.get() if hasattr(self, "in_edge_x") else "", 50.0),
                "pitch_x": self._safe_float(self.in_pitch_x.get() if hasattr(self, "in_pitch_x") else "", 80.0),
                "gage_y": self._safe_float(self.in_gage_y.get() if hasattr(self, "in_gage_y") else "", 100.0),
                "bolt_d_mm": self._safe_float(self.in_web_bolt_d.get() if hasattr(self, "in_web_bolt_d") else "", 16.0),
                # OK: FIX: Added missing required parameters for tcl_builder_3d.py
            },
            "top_anchors": {
                "pattern": top_pattern,
                "edge_x": self._safe_float(self.in_top_edge_x.get() if hasattr(self, "in_top_edge_x") else "", 60.0),
                "pitch_x": self._safe_float(self.in_top_pitch_x.get() if hasattr(self, "in_top_pitch_x") else "", 120.0),
                "gage_z": self._safe_float(self.in_top_gage_z.get() if hasattr(self, "in_top_gage_z") else "", 120.0),
                "bolt_d_mm": self._safe_float(self.in_anchor_bolt_d.get() if hasattr(self, "in_anchor_bolt_d") else "", 20.0),
                # OK: FIX: Added missing required parameters for tcl_builder_3d.py
            },
        }

        # Optional AI-calibrated knobs (if present)
        if hasattr(self, "ai_bolt_k_var"):
            try:
                conn["bolt_stiffness_factor"] = float(self.ai_bolt_k_var.get())
            except Exception:
                pass
        if hasattr(self, "ai_anchor_shear_var"):
            try:
                conn.setdefault("top_anchors", {})["shear_factor"] = float(self.ai_anchor_shear_var.get())
            except Exception:
                pass

        # ---- Rebar layout (used by the 3D builder fiber section) ----
        def _layer_to_dict(dia_mm: float, n_bars: int):
            return {"n": int(max(0, n_bars)), "dia": float(max(0.0, dia_mm))}

        hog_layers_n = self._safe_int(self.in_hog_layers.get() if hasattr(self, "in_hog_layers") else "1", 1)
        sag_layers_n = self._safe_int(self.in_sag_layers.get() if hasattr(self, "in_sag_layers") else "1", 1)

        hog_top_layers = []
        hog_top_layers.append(_layer_to_dict(self._safe_float(self.in_hog_d1.get() if hasattr(self, "in_hog_d1") else "", 16.0),
                                             self._safe_int(self.in_hog_n1.get() if hasattr(self, "in_hog_n1") else "", 4)))
        if hog_layers_n >= 2:
            hog_top_layers.append(_layer_to_dict(self._safe_float(self.in_hog_d2.get() if hasattr(self, "in_hog_d2") else "", 16.0),
                                                 self._safe_int(self.in_hog_n2.get() if hasattr(self, "in_hog_n2") else "", 4)))
        hog_top_layers = [x for x in hog_top_layers if x["n"] > 0 and x["dia"] > 0]

        hog_bot_layers = []
        hog_comp_n = self._safe_int(self.in_hog_comp_n.get() if hasattr(self, "in_hog_comp_n") else "", 0)
        hog_comp_d = self._safe_float(self.in_hog_comp_d.get() if hasattr(self, "in_hog_comp_d") else "", 12.0)
        if hog_comp_n > 0 and hog_comp_d > 0:
            hog_bot_layers.append(_layer_to_dict(hog_comp_d, hog_comp_n))

        sag_bot_layers = []
        sag_bot_layers.append(_layer_to_dict(self._safe_float(self.in_sag_d1.get() if hasattr(self, "in_sag_d1") else "", 16.0),
                                             self._safe_int(self.in_sag_n1.get() if hasattr(self, "in_sag_n1") else "", 4)))
        if sag_layers_n >= 2:
            sag_bot_layers.append(_layer_to_dict(self._safe_float(self.in_sag_d2.get() if hasattr(self, "in_sag_d2") else "", 16.0),
                                                 self._safe_int(self.in_sag_n2.get() if hasattr(self, "in_sag_n2") else "", 4)))
        sag_bot_layers = [x for x in sag_bot_layers if x["n"] > 0 and x["dia"] > 0]

        sag_top_layers = []
        sag_comp_n = self._safe_int(self.in_sag_comp_n.get() if hasattr(self, "in_sag_comp_n") else "", 0)
        sag_comp_d = self._safe_float(self.in_sag_comp_d.get() if hasattr(self, "in_sag_comp_d") else "", 12.0)
        if sag_comp_n > 0 and sag_comp_d > 0:
            sag_top_layers.append(_layer_to_dict(sag_comp_d, sag_comp_n))

        rebar = {
            "layer_gap_mm": self._safe_float(self.in_layer_gap.get() if hasattr(self, "in_layer_gap") else "", 25.0),
            "hogging": {
                "top_layers": hog_top_layers,
                "bottom_layers": hog_bot_layers,
                "length_mm": self._safe_float(self.in_hog_length.get() if hasattr(self, "in_hog_length") else "", 800.0),
                "comp_len_mm": self._safe_float(self.in_hog_comp_len.get() if hasattr(self, "in_hog_comp_len") else "", 0.0),
            },
            "sagging": {
                "top_layers": sag_top_layers,
                "bottom_layers": sag_bot_layers,
                "length_mm": self._safe_float(self.in_sag_length.get() if hasattr(self, "in_sag_length") else "", 1200.0),
                "comp_len_mm": self._safe_float(self.in_sag_comp_len.get() if hasattr(self, "in_sag_comp_len") else "", 0.0),
            },
        }

        # ---- Materials ----
        # Concrete inputs are simplified: user provides fc', and optionally overrides Ec and ft.
        # Everything else (eps0, epsu, fcu, lambda, Ets) is computed automatically in the builder.
        fc_in = self._safe_float(self.mat_fc.get() if hasattr(self, "mat_fc") else "", 35.0)
        Ec_in = self._safe_float(self.mat_Ec.get() if hasattr(self, "mat_Ec") else "", 0.0)
        ft_in = self._safe_float(self.mat_ft.get() if hasattr(self, "mat_ft") else "", 0.0)
        if Ec_in <= 0 and abs(fc_in) > 0:
            Ec_in = 4700.0 * (abs(fc_in) ** 0.5)
        if ft_in <= 0 and abs(fc_in) > 0:
            ft_in = 0.33 * (abs(fc_in) ** 0.5)

        mats = {
            "fc": fc_in,
            "Ec": Ec_in,
            "ft": ft_in,

            "fy_rebar": self._safe_float(self.mat_rebar_fy.get() if hasattr(self, "mat_rebar_fy") else "", 500.0),
            # OK: FIX: Changed default from 0.0 to proper values to avoid zero-stiffness errors
            "rebar_E": self._safe_float(self.mat_rebar_E.get() if hasattr(self, "mat_rebar_E") else "", 200000.0),
            "rebar_b": self._safe_float(self.mat_rebar_b.get() if hasattr(self, "mat_rebar_b") else "", 0.01),
            "rebar_R0": self._safe_float(self.mat_rebar_R0.get() if hasattr(self, "mat_rebar_R0") else "", 18.0),
            "rebar_cR1": self._safe_float(self.mat_rebar_cR1.get() if hasattr(self, "mat_rebar_cR1") else "", 0.925),
            "rebar_cR2": self._safe_float(self.mat_rebar_cR2.get() if hasattr(self, "mat_rebar_cR2") else "", 0.15),

            "fy_plate": self._safe_float(self.mat_plate_fy.get() if hasattr(self, "mat_plate_fy") else "", 355.0),
            # OK: FIX: Changed default from 0.0 to proper values
            "plate_E": self._safe_float(self.mat_plate_E.get() if hasattr(self, "mat_plate_E") else "", 200000.0),
            "plate_b": self._safe_float(self.mat_plate_b.get() if hasattr(self, "mat_plate_b") else "", 0.01),
            "plate_eps_u": self._safe_float(self.mat_plate_eps_u.get() if hasattr(self, "mat_plate_eps_u") else "", 0.15),
            # OK: FIX: Changed default from 0.0 to proper values
        }
        # Normalize/validate materials (OpenSees conventions). Hard errors will block the run.
        mats_norm, mats_warn, mats_err = self._normalize_and_validate_materials(mats)
        mats = mats_norm
        if mats_warn:
            # show once per collection (non-blocking)
            try:
                print("[Material warnings] " + " | ".join(mats_warn))
            except Exception:
                pass
        if mats_err:
            # mark for runner to block with a clear message
            mats["_validation_errors"] = mats_err


        # ---- Analysis controls ----
        # Prefer the central numeric policy function (used by the Analysis tab label)
        try:
            dU_inc_mm, max_steps, tol, max_iter = self._compute_os_num_settings()
        except Exception:
            dU_inc_mm, max_steps, tol, max_iter = 0.2, 500, 1.0e-4, 100

        analysis = {
            "P_ref": 100000.0,  # N (reference point load), consistent with builder
            "n_elem_per_span": self._safe_int(self.os_nelem.get() if hasattr(self, "os_nelem") else "", 16),
            "dU_mm": float(dU_inc_mm),
            "target_disp_mm": self._safe_float(self.os_dutarget.get() if hasattr(self, "os_dutarget") else "", 30.0),
            "max_steps": int(max_steps),
            "tolerance": float(tol),
            "max_iter": int(max_iter),
            "load_span": (self.os_loadspan_var.get() if hasattr(self, "os_loadspan_var") else "Both"),
            # Control node selection removed from UI: keep fixed to Auto for the whole system.
            "control_node": "Auto",
            "guided_loading": bool(self.var_guided_loading.get()) if hasattr(self, "var_guided_loading") else True,
            "viz_export": {
                "enabled": bool(self.var_viz_export.get()) if hasattr(self, "var_viz_export") else False,
                "dt": self._safe_float(self.in_viz_dt.get() if hasattr(self, "in_viz_dt") else "", 0.0),
            },
        }

        params = {
            "beam": beam,
            "plate": plate,
            "connection": conn,
            "rebar": rebar,
            "materials": mats,
            "analysis": analysis,
        }
        return params

    def _run_analysis(self):
        """Run a single OpenSees analysis using current GUI inputs (threaded)."""
        # Prevent multiple simultaneous runs
        if getattr(self, "_analysis_running", False):
            messagebox.showinfo("Run Analysis", "Analysis is already running.")
            return
        
        try:
            params = self._collect_params()

            # Block run on material validation errors (prevents step-1 convergence due to zero stiffness / wrong signs)
            mats = (params.get("materials") or {})
            errs = mats.get("_validation_errors") if isinstance(mats, dict) else None
            if errs:
                msg = "Material inputs are not valid:\n\n- " + "\n- ".join(errs) + "\n\nFix Materials tab values then run again."
                messagebox.showerror("Invalid material inputs", msg)
                return
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else ""
            if not exe_path:
                raise ValueError("OpenSees executable path is empty. Please set it in the Analysis tab.")

            results_root = "results"
            
            # Disable run button and show progress
            self._analysis_running = True
            if hasattr(self, "run_btn"):
                self.run_btn.configure(state="disabled", text="Running...")
            
            def _worker():
                try:
                    res = run_opensees_case(params, exe_path=exe_path, results_root=results_root)
                    out_dir = res.get("run_dir", "")
                    
                    # Schedule UI updates on main thread
                    def _on_success():
                        self.last_run_dir = out_dir
                        self._store_and_plot_results(res)
                        msg = f"Analysis completed.\n\nOutput folder:\n{out_dir}" if out_dir else "Analysis completed."
                        try:
                            messagebox.showinfo("Run Analysis", msg)
                        except Exception:
                            print(msg)
                        try:
                            self._switch_view("Results")
                        except Exception:
                            pass
                    
                    self.after(0, _on_success)
                    
                except Exception as e:
                    err_msg = str(e)
                    def _on_error():
                        try:
                            messagebox.showerror("Run Analysis", f"Analysis failed:\n{err_msg}")
                        except Exception:
                            print("[ERROR] Analysis failed:", err_msg)
                    self.after(0, _on_error)
                    
                finally:
                    def _cleanup():
                        self._analysis_running = False
                        if hasattr(self, "run_btn"):
                            self.run_btn.configure(state="normal", text="Run")
                    self.after(0, _cleanup)
            
            threading.Thread(target=_worker, daemon=True).start()

        except Exception as e:
            self._analysis_running = False
            if hasattr(self, "run_btn"):
                self.run_btn.configure(state="normal", text="Run")
            try:
                messagebox.showerror("Run Analysis", f"Analysis failed:\n{e}")
            except Exception:
                print("[ERROR] Analysis failed:", e)

    def _store_and_plot_results(self, res: dict):
        """Store analysis results and update plots.
        
        Args:
            res: Dictionary from run_opensees_case containing results
        """
        try:
            from pathlib import Path
            from opensees.post_3d import read_p_delta_3d_dict, read_monitor_points_3d
            
            run_dir = res.get("run_dir", "")
            if not run_dir:
                print("[WARN] No run_dir in results")
                return
            
            run_path = Path(run_dir)
            
            # Read P-δ data
            pdelta = read_p_delta_3d_dict(run_path)
            
            # Validate data quality
            warnings = []
            P_kN = pdelta.get("P_kN", [])
            delta_mm = pdelta.get("delta_mm", [])
            
            if len(P_kN) < 5:
                warnings.append(f"Warning: Very few steps ({len(P_kN)})")
            
            if len(P_kN) > 0:
                P_max = max(abs(p) for p in P_kN)
                if P_max < 1e-3:
                    warnings.append("Warning: Peak load ≈ 0 (possible failure)")
                
                # Check for NaN
                if any(np.isnan(p) for p in P_kN):
                    warnings.append("ERROR: NaN values detected in load")
                if any(np.isnan(d) for d in delta_mm):
                    warnings.append("ERROR: NaN values detected in displacement")
            
            if warnings:
                warn_msg = "\n".join(warnings)
                print(f"[DATA WARNINGS]\n{warn_msg}")
                try:
                    messagebox.showwarning("Data Quality Warning", warn_msg)
                except Exception:
                    pass
            
            # Store current results
            self._current_results = {
                "run_dir": run_dir,
                "pdelta": pdelta,
                "params": res.get("params", {}),
                "warnings": warnings,
            }
            
            # Try to read monitor points
            try:
                monitor = read_monitor_points_3d(run_path)
                self._current_results["monitor"] = monitor
            except Exception as e:
                print(f"[WARN] Could not read monitor points: {e}")
            
            # Update plots
            self._plot_results()
            # Save analysis (use user name; fallback to timestamp)
            base = ""
            try:
                base = self.os_analysis_name.get().strip() if hasattr(self, "os_analysis_name") else ""
            except Exception:
                base = ""
            if not base:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                base = f"Analysis_{timestamp}"

            # Ensure unique name
            name = base
            if name in self._saved_analyses:
                k = 2
                while f"{base} ({k})" in self._saved_analyses:
                    k += 1
                name = f"{base} ({k})"

            self._saved_analyses[name] = self._current_results.copy()
            self._current_analysis_name = name
            try:
                if hasattr(self, "os_analysis_name"):
                    self.os_analysis_name.delete(0, "end")
            except Exception:
                pass
            self._update_saved_list()
            
        except Exception as e:
            print(f"[ERROR] Failed to store/plot results: {e}")
            import traceback
            traceback.print_exc()
    
    def _open_3d_viewer_direct(self):
        """Open 3D viewer directly - redirects to abaqus viewer."""
        self._open_colored_3d_view()

    def _plot_results(self):
        """Update all result plots with current data."""
        try:
            if not hasattr(self, '_current_results') or not self._current_results:
                return
            
            pdelta = self._current_results.get("pdelta", {})
            P_kN = pdelta.get("P_kN", [])
            delta_mm = pdelta.get("delta_mm", [])
            
            if not P_kN or not delta_mm:
                return
            
            # Clear and setup axes
            self.ax_pd.clear()
            self.ax_pd.set_facecolor('#0a0a0a')
            self.ax_pd.tick_params(colors='#888')
            self.ax_pd.grid(True, alpha=0.2, color='#444')
            self.ax_pd.set_title("P-δ & Ductility Analysis", color='#00d4ff', fontsize=11)
            self.ax_pd.set_xlabel("δ (mm)", color='#888')
            self.ax_pd.set_ylabel("Total Load P (kN)", color='#888')
            
            # Convert to numpy arrays for calculations
            arr_P = np.array(P_kN)
            arr_D = np.array(delta_mm)
            
            # Use absolute values (load may be negative)
            abs_P = np.abs(arr_P)
            abs_D = np.abs(arr_D)
            
            # Plot actual response curve
            self.ax_pd.plot(abs_D, abs_P, 'c-', linewidth=2, label='Actual Response', alpha=0.9)
            
            # --- Ductility Calculation Algorithm (General Yield Method) ---
            ductility_info = ""
            if len(abs_P) > 10:
                # 1. Find peak Pmax
                idx_max = np.argmax(abs_P)
                P_max = abs_P[idx_max]
                
                if P_max > 1.0:  # Ensure loading actually started
                    # 2. Find 75% point for secant stiffness
                    P_75 = 0.75 * P_max
                    # Search only in ascending branch (before peak)
                    idx_75 = np.argmin(np.abs(abs_P[:idx_max+1] - P_75))
                    d_75 = abs_D[idx_75]
                    
                    if d_75 > 0.001:
                        # Calculate secant stiffness K_secant
                        K_sec = P_75 / d_75
                        
                        # Calculate yield displacement (theoretical)
                        d_y = P_max / K_sec
                        
                        # 3. Find failure point (50% of peak after descending)
                        fail_ratio = 0.50  # Failure at 50% of Pmax
                        P_fail = fail_ratio * P_max
                        
                        # Search in descending branch (after peak)
                        descending_P = abs_P[idx_max:]
                        descending_D = abs_D[idx_max:]
                        
                        # Check if load dropped below failure threshold
                        if len(descending_P) > 1 and np.min(descending_P) < P_fail:
                            # Find first point crossing failure line
                            idx_fail_local = np.argmax(descending_P < P_fail)
                            d_u = descending_D[idx_fail_local]
                            status_u = "Failure (50%)"
                        else:
                            # If not yet failed, use max displacement
                            d_u = np.max(abs_D)
                            status_u = "Max Run"
                        
                        # 4. Calculate ductility
                        mu = d_u / d_y if d_y > 0.001 else 0.0
                        
                        # --- Plot bilinear idealization ---
                        # (0,0) -> (dy, Pmax) -> (du, Pmax or P_fail)
                        ideal_D = [0, d_y, d_u]
                        if "Failure" in status_u:
                            ideal_P = [0, P_max, P_fail]
                        else:
                            ideal_P = [0, P_max, P_max]
                        
                        self.ax_pd.plot(ideal_D, ideal_P, 'y--', linewidth=2, label='Idealized (Bilinear)')
                        
                        # Mark key points
                        self.ax_pd.plot(d_y, P_max, 'yo', markersize=8, label=f'Yield (δy={d_y:.2f})')
                        self.ax_pd.plot(d_u, P_fail if "Failure" in status_u else abs_P[-1], 
                                       'rx', markersize=10, markeredgewidth=2, label=f'Ultimate (δu={d_u:.1f})')
                        
                        # Text box with results
                        ductility_info = (f"$P_{{max}} = {P_max:.1f}$ kN\n"
                                         f"$K_{{sec}} = {K_sec:.1f}$ kN/mm\n"
                                         f"$\\delta_y = {d_y:.2f}$ mm\n"
                                         f"$\\delta_u = {d_u:.1f}$ mm\n"
                                         f"$\\mu = {mu:.2f}$")
                        
                        props = dict(boxstyle='round', facecolor='#1a1a1a', alpha=0.9, edgecolor='#00ff99')
                        self.ax_pd.text(0.65, 0.25, ductility_info, transform=self.ax_pd.transAxes,
                                       fontsize=10, color='#00ff99', verticalalignment='bottom', 
                                       bbox=props, family='monospace')
            
            # Mark peak on curve
            if len(abs_P) > 0:
                imax = int(np.argmax(abs_P))
                self.ax_pd.plot(abs_D[imax], abs_P[imax], 'ro', markersize=8)
                self.ax_pd.annotate(f'P_max={abs_P[imax]:.1f} kN', 
                                   xy=(abs_D[imax], abs_P[imax]),
                                   xytext=(5, 5), textcoords='offset points',
                                   color='#ff6b6b', fontsize=9)
            
            self.ax_pd.legend(loc='upper right', facecolor='#1a1a1a', 
                             labelcolor='#888', edgecolor='#444', fontsize=8)

            # Support reactions vs total load (middle + end) with static reference
            self.ax_energy.clear()
            self.ax_energy.set_facecolor('#0a0a0a')
            self.ax_energy.tick_params(colors='#888')
            self.ax_energy.grid(True, alpha=0.2, color='#444')
            self.ax_energy.set_title("Support Reactions vs Total Load (Mid & End)", color='#00d4ff', fontsize=11)
            self.ax_energy.set_xlabel("Total Load P_total (kN)", color='#888')
            self.ax_energy.set_ylabel("Reaction R (kN)", color='#888')

            # Reactions from pdelta (if available)
            R_L = pdelta.get("R_Ly_kN", [])
            R_M = pdelta.get("R_My_kN", [])
            R_R = pdelta.get("R_Ry_kN", [])

            nR = min(len(P_kN), len(R_M)) if R_M else 0
            if nR > 0:
                Pabs = [abs(p) for p in P_kN[:nR]]
                Rmid = [abs(r) for r in R_M[:nR]]
                self.ax_energy.plot(Pabs, Rmid, linewidth=2, label="Middle Support (R_mid)")

                # End support (average of left & right)
                if R_L and R_R:
                    nE = min(nR, len(R_L), len(R_R))
                    Rend = [abs((R_L[i] + R_R[i]) * 0.5) for i in range(nE)]
                    self.ax_energy.plot(Pabs[:nE], Rend, linewidth=2, label="End Support (avg)")

                    # Static reference (one-point load per side): P_one = P_total / 2
                    # R_mid_ref = 11*P_one/8 = 11*P_total/16
                    # R_end_ref = 5*P_one/16 = 5*P_total/32
                    Rmid_ref = [(11.0/16.0) * p for p in Pabs[:nE]]
                    Rend_ref = [(5.0/32.0) * p for p in Pabs[:nE]]
                    self.ax_energy.plot(Pabs[:nE], Rmid_ref, linewidth=1.2, linestyle=':', alpha=0.6, label="Static ref: R_mid")
                    self.ax_energy.plot(Pabs[:nE], Rend_ref, linewidth=1.2, linestyle=':', alpha=0.6, label="Static ref: R_end")

            if self.ax_energy.lines:
                self.ax_energy.legend(loc='best', facecolor='#1a1a1a',
                                     labelcolor='#888', edgecolor='#444')

            # Comparison plot (P–δ) for selected saved analyses
            try:
                self._update_compare_plot()
            except Exception as _e:
                print(f"[WARN] compare plot update failed: {_e}")

            try:
                if hasattr(self, "ax_beta"):
                    self.ax_beta.clear()
                    self.ax_beta.set_facecolor('#0a0a0a')
                    self.ax_beta.tick_params(colors='#888')
                    self.ax_beta.grid(True, alpha=0.2, color='#444')
                    self.ax_beta.set_title("Moment Redistribution (β = M / M_elastic)", color='#00d4ff', fontsize=11)
                    self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
                    self.ax_beta.set_ylabel("β (–)", color='#888')

                    monitor = self._current_results.get("monitor", {}) if hasattr(self, "_current_results") else {}
                    if isinstance(monitor, dict):
                        M_hog = (monitor.get("P0R") or {}).get("M_major_kNm") if isinstance(monitor.get("P0R"), dict) else None
                        M_sag = (monitor.get("SR") or {}).get("M_major_kNm") if isinstance(monitor.get("SR"), dict) else None

                        def _beta_series_local(M_series):
                            n = min(len(P_kN), len(M_series))
                            if n < 3:
                                return [], []
                            P_abs_peak = max((abs(P_kN[i]) for i in range(n)), default=0.0)
                            if P_abs_peak <= 1e-12:
                                return [], []
                            target = 0.10 * P_abs_peak
                            ref_idx = 0
                            for i in range(n):
                                if abs(P_kN[i]) >= target:
                                    ref_idx = i
                                    break
                            P_ref = float(P_kN[ref_idx])
                            M_ref = float(M_series[ref_idx])
                            if abs(P_ref) <= 1e-12 or abs(M_ref) <= 1e-12:
                                return [], []
                            beta = []
                            Pabs = []
                            for pi, mi in zip(P_kN[:n], M_series[:n]):
                                M_el = (pi / P_ref) * M_ref
                                beta.append(mi / M_el if abs(M_el) > 1e-12 else 0.0)
                                Pabs.append(abs(pi))
                            return Pabs, beta

                        if isinstance(M_hog, list) and M_hog:
                            x, y = _beta_series_local(M_hog)
                            if y:
                                self.ax_beta.plot(x, y, linewidth=2, label="Hogging @ P0R (Mid-plate)")
                        if isinstance(M_sag, list) and M_sag:
                            x, y = _beta_series_local(M_sag)
                            if y:
                                self.ax_beta.plot(x, y, linewidth=2, label="Sagging @ SR (Midspan)")

                        beta_p1 = monitor.get("Beta_P1R")
                        if isinstance(beta_p1, list) and beta_p1:
                            n = min(len(beta_p1), len(P_kN))
                            self.ax_beta.plot([abs(p) for p in P_kN[:n]], beta_p1[:n], linewidth=1.2, linestyle='--', label="P1R (Plate End)")

                        self.ax_beta.axhline(1.0, linewidth=1.0, linestyle=':', alpha=0.6)

                        if self.ax_beta.lines:
                            self.ax_beta.legend(loc="best", facecolor="#1a1a1a", labelcolor="#888", edgecolor="#444")
            except Exception as _e:
                print(f"[WARN] β plot failed: {_e}")

            # ---- Curvature κ vs P (all positive) ----
            try:
                if hasattr(self, "ax_kappa"):
                    self.ax_kappa.clear()
                    self.ax_kappa.set_facecolor('#0a0a0a')
                    self.ax_kappa.tick_params(colors='#888')
                    self.ax_kappa.grid(True, alpha=0.2, color='#444')
                    self.ax_kappa.set_title("Curvature at Critical Points (κ vs P)", color='#00d4ff', fontsize=11)
                    self.ax_kappa.set_xlabel("Total Load P_total (kN)", color='#888')
                    self.ax_kappa.set_ylabel("κ (1/mm)  (absolute, +)", color='#888')

                    monitor = self._current_results.get("monitor", {}) if hasattr(self, "_current_results") else {}
                    if isinstance(monitor, dict):
                        k_p0 = monitor.get("Kappa_P0R_1_per_mm", [])
                        k_sr = monitor.get("Kappa_SR_1_per_mm", [])
                        k_p1 = monitor.get("Kappa_P1R_1_per_mm", [])
                        if k_p0:
                            self.ax_kappa.plot(P_kN[:len(k_p0)], k_p0, linewidth=2, label="P0R (Joint Face)")
                        if k_sr:
                            self.ax_kappa.plot(P_kN[:len(k_sr)], k_sr, linewidth=2, label="SR (Midspan/Load)")
                        if k_p1:
                            self.ax_kappa.plot(P_kN[:len(k_p1)], k_p1, linewidth=2, label="P1R (Plate End in Concrete)")
                        if k_p0 or k_sr or k_p1:
                            self.ax_kappa.legend(loc="best", facecolor="#1a1a1a", labelcolor="#888", edgecolor="#444")
                    if hasattr(self, "kappa_canvas"):
                        self.kappa_canvas.draw_idle()
            except Exception as _e:
                print(f"[WARN] κ plot failed: {_e}")

            # ---- Rotations Rz vs P ----
            try:
                if hasattr(self, "ax_rot"):
                    self.ax_rot.clear()
                    self.ax_rot.set_facecolor('#0a0a0a')
                    self.ax_rot.tick_params(colors='#888')
                    self.ax_rot.grid(True, alpha=0.2, color='#444')
                    self.ax_rot.set_title("Rotations at Critical Points (Rz vs P)", color='#00d4ff', fontsize=11)
                    self.ax_rot.set_xlabel("Total Load P_total (kN)", color='#888')
                    self.ax_rot.set_ylabel("Rotation Rz (rad)", color='#888')

                    monitor = self._current_results.get("monitor", {}) if hasattr(self, "_current_results") else {}
                    if isinstance(monitor, dict):
                        r_ms = monitor.get("Rot_nMS_Rz_rad", [])
                        r_mid = monitor.get("Rot_midspan_Rz_rad", [])
                        r_p1 = monitor.get("Rot_P1R_conc_Rz_rad", [])
                        if r_ms:
                            self.ax_rot.plot(P_kN[:len(r_ms)], r_ms, linewidth=2, label="nMS (Middle Support)")
                        if r_mid:
                            self.ax_rot.plot(P_kN[:len(r_mid)], r_mid, linewidth=2, label="Midspan/Load")
                        if r_p1:
                            self.ax_rot.plot(P_kN[:len(r_p1)], r_p1, linewidth=2, label="Concrete under Plate End (P1R)")
                        if r_ms or r_mid or r_p1:
                            self.ax_rot.legend(loc="best", facecolor="#1a1a1a", labelcolor="#888", edgecolor="#444")
                    if hasattr(self, "rot_canvas"):
                        self.rot_canvas.draw_idle()
            except Exception as _e:
                print(f"[WARN] Rotation plot failed: {_e}")

            self.results_canvas.draw_idle()
            
            # Update summary with equilibrium check
            if len(P_kN) > 0:
                P_max = max(np.abs(P_kN))
                delta_at_max = delta_mm[int(np.argmax(np.abs(P_kN)))]
                
                # Equilibrium check at peak load
                equil_err = "N/A"
                if R_L and R_M and R_R and len(R_L) > 0:
                    imax = int(np.argmax(np.abs(P_kN)))
                    sum_R = abs(R_L[imax]) + abs(R_M[imax]) + abs(R_R[imax])
                    P_at_max = abs(P_kN[imax])
                    if P_at_max > 1e-6:
                        err_pct = abs(sum_R - P_at_max) / P_at_max * 100
                        if err_pct < 1.0:
                            equil_err = f"OK: {err_pct:.2f}%"
                        elif err_pct < 5.0:
                            equil_err = f"WARN: {err_pct:.2f}%"
                        else:
                            equil_err = f"ERROR: {err_pct:.1f}%"
                
                summary = f"P_max = {P_max:.1f} kN\nδ @ P_max = {delta_at_max:.2f} mm\nSteps = {len(P_kN)}\nEquil. err: {equil_err}"
                self.summary_label.configure(text=summary)
            
        except Exception as e:
            print(f"[ERROR] Failed to update plots: {e}")
            import traceback
            traceback.print_exc()

    def _update_saved_list(self):
        """Update the saved analyses list in sidebar (select for compare, right-click rename/delete)."""
        try:
            # Clear existing
            for See in self.saved_list_frame.winfo_children():
                See.destroy()

            # Clean vars for deleted analyses
            for k in list(getattr(self, "_compare_vars", {}).keys()):
                if k not in self._saved_analyses:
                    try:
                        del self._compare_vars[k]
                    except Exception:
                        pass

            names = sorted(self._saved_analyses.keys(), reverse=True)
            for name in names:
                row = ctk.CTkFrame(self.saved_list_frame, fg_color="transparent")
                row.pack(fill="x", pady=2, padx=2)

                # Compare checkbox
                var = None
                try:
                    var = self._compare_vars.get(name)
                except Exception:
                    var = None
                if var is None:
                    # Default: only the current analysis is selected
                    default_on = (name == getattr(self, "_current_analysis_name", None))
                    var = tk.BooleanVar(value=bool(default_on))
                    if hasattr(self, "_compare_vars"):
                        self._compare_vars[name] = var

                cb = ctk.CTkCheckBox(
                    row,
                    text="",
                    width=22,
                    variable=var,
                    command=self._update_compare_plot
                )
                cb.pack(side="left", padx=(2, 0))

                btn = ctk.CTkButton(
                    row,
                    text=name,
                    height=28,
                    font=("Arial", 10),
                    fg_color="#1e3a5f",
                    hover_color="#2a5298",
                    anchor="w",
                    command=lambda n=name: self._load_saved_analysis(n)
                )
                btn.pack(side="left", fill="x", expand=True, padx=(6, 2))

                # Right-click menu
                for w in (row, btn):
                    try:
                        w.bind("<Button-3>", lambda e, n=name: self._show_task_context_menu(e, n))
                    except Exception:
                        pass

        except Exception as e:
            print(f"[WARN] Could not update saved list: {e}")


    def _load_saved_analysis(self, name: str):
        """Load a previously saved analysis."""
        try:
            if name in self._saved_analyses:
                self._current_results = self._saved_analyses[name].copy()
                self._current_analysis_name = name
                self._plot_results()
        except Exception as e:
            print(f"[ERROR] Failed to load analysis {name}: {e}")

    def _show_task_context_menu(self, event, name: str):
        """Right-click menu for saved analyses list."""
        try:
            menu = tk.Menu(self, tearoff=0)
            menu.add_command(label="Rename", command=lambda n=name: self._rename_saved_analysis(n))
            menu.add_command(label="Delete", command=lambda n=name: self._delete_saved_analysis(n))
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def _rename_saved_analysis(self, old_name: str):
        try:
            if old_name not in self._saved_analyses:
                return
            new_name = simpledialog.askstring("Rename analysis", "New name:", initialvalue=old_name)
            if not new_name:
                return
            new_name = new_name.strip()
            if not new_name:
                return

            base = new_name
            if new_name in self._saved_analyses and new_name != old_name:
                k = 2
                while f"{base} ({k})" in self._saved_analyses:
                    k += 1
                new_name = f"{base} ({k})"

            if new_name == old_name:
                return

            self._saved_analyses[new_name] = self._saved_analyses.pop(old_name)

            # Move compare selection var if exists
            try:
                if old_name in self._compare_vars:
                    self._compare_vars[new_name] = self._compare_vars.pop(old_name)
            except Exception:
                pass

            if getattr(self, "_current_analysis_name", None) == old_name:
                self._current_analysis_name = new_name

            self._update_saved_list()
            self._update_compare_plot()

        except Exception as e:
            print(f"[WARN] Rename failed: {e}")

    def _delete_saved_analysis(self, name: str):
        try:
            if name not in self._saved_analyses:
                return
            ok = messagebox.askyesno("Delete analysis", f"Delete saved analysis?\n\n{name}")
            if not ok:
                return

            try:
                del self._saved_analyses[name]
            except Exception:
                pass
            try:
                if name in self._compare_vars:
                    del self._compare_vars[name]
            except Exception:
                pass

            if getattr(self, "_current_analysis_name", None) == name:
                self._current_analysis_name = None

            self._update_saved_list()
            self._update_compare_plot()

        except Exception as e:
            print(f"[WARN] Delete failed: {e}")

    def _update_compare_plot(self):
        """Update the compare subplot (P–δ) based on selected tasks in the left list."""
        try:
            if not hasattr(self, "ax_compare"):
                return

            self.ax_compare.clear()
            self.ax_compare.set_facecolor('#0a0a0a')
            self.ax_compare.tick_params(colors='#888')
            self.ax_compare.grid(True, alpha=0.2, color='#444')
            self.ax_compare.set_title("Compare Analyses (selected)", color='#00d4ff', fontsize=11)
            self.ax_compare.set_xlabel("δ (mm)", color='#888')
            self.ax_compare.set_ylabel("P (kN)", color='#888')

            selected = []
            try:
                for n, v in self._compare_vars.items():
                    if n in self._saved_analyses and bool(v.get()):
                        selected.append(n)
            except Exception:
                selected = []

            # Fallback: current analysis only
            if not selected:
                cur = getattr(self, "_current_analysis_name", None)
                if cur and cur in self._saved_analyses:
                    selected = [cur]
                elif self._saved_analyses:
                    # most recent (sorted reverse already in list view)
                    selected = [sorted(self._saved_analyses.keys(), reverse=True)[0]]

            # Plot each selected analysis
            for n in selected:
                try:
                    pd = (self._saved_analyses[n] or {}).get("pdelta", {})
                    P = pd.get("P_kN", [])
                    d = pd.get("delta_mm", [])
                    if P and d:
                        m = min(len(P), len(d))
                        self.ax_compare.plot(d[:m], P[:m], linewidth=1.8, label=n)
                except Exception:
                    continue

            if self.ax_compare.lines:
                self.ax_compare.legend(loc='best', facecolor='#1a1a1a',
                                       labelcolor='#888', edgecolor='#444', fontsize=8)

            try:
                if hasattr(self, "results_canvas"):
                    self.results_canvas.draw_idle()
            except Exception:
                pass

        except Exception as e:
            print(f"[WARN] Compare plot failed: {e}")


    def _compute_mk_curves(self):
        """Compute M-κ curves for Hogging (composite) and Sagging (RC) sections."""
        try:
            # Get OpenSees executable path
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else ""
            if not exe_path:
                messagebox.showerror("M-κ Analysis", "Please set OpenSees executable path in the Analysis tab.")
                return
            
            from pathlib import Path
            if not Path(exe_path).exists():
                messagebox.showerror("M-κ Analysis", f"OpenSees executable not found:\n{exe_path}")
                return
            
            # Update status
            self.mk_status_label.configure(text="M-κ: Computing...")
            self.update_idletasks()
            
            # Collect parameters from GUI
            params = self._collect_params()
            
            # Extract section parameters
            composite_params = extract_composite_params_from_gui(params)
            rc_params = extract_rc_params_from_gui(params)
            
            # Create working directory
            import tempfile
            work_dir = Path(tempfile.mkdtemp(prefix="mk_analysis_"))
            
            # Run both analyses
            results = compute_both_mk(composite_params, rc_params, exe_path, work_dir)
            
            # Store results
            self._mk_results = results
            
            # Update plots
            self._update_mk_plots()
            
            # Update status with results
            hog_ok = results["hogging"]["success"]
            sag_ok = results["sagging"]["success"]
            
            status_parts = []
            if hog_ok:
                M_hog = results["hogging"]["M_max_kNm"]
                status_parts.append(f"Hog: M_max={M_hog:.1f} kN·m")
            else:
                status_parts.append(f"Hog: Failed ({results['hogging'].get('error', 'unknown')})")
            
            if sag_ok:
                M_sag = results["sagging"]["M_max_kNm"]
                status_parts.append(f"Sag: M_max={M_sag:.1f} kN·m")
            else:
                status_parts.append(f"Sag: Failed ({results['sagging'].get('error', 'unknown')})")
            
            self.mk_status_label.configure(text="M-κ: " + " | ".join(status_parts))
            
            if hog_ok or sag_ok:
                messagebox.showinfo("M-κ Analysis", 
                    f"M-κ Analysis completed!\n\n"
                    f"Hogging (Composite):\n"
                    f"  M_max = {results['hogging']['M_max_kNm']:.2f} kN·m\n"
                    f"  κ @ M_max = {results['hogging']['kappa_at_Mmax']:.2e} 1/mm\n\n"
                    f"Sagging (RC):\n"
                    f"  M_max = {results['sagging']['M_max_kNm']:.2f} kN·m\n"
                    f"  κ @ M_max = {results['sagging']['kappa_at_Mmax']:.2e} 1/mm\n\n"
                    f"Work folder: {work_dir}")
            else:
                messagebox.showwarning("M-κ Analysis", 
                    f"M-κ Analysis had issues:\n\n"
                    f"Hogging: {results['hogging'].get('error', 'OK')}\n"
                    f"Sagging: {results['sagging'].get('error', 'OK')}")
            
        except Exception as e:
            self.mk_status_label.configure(text=f"M-κ: Error - {str(e)[:50]}")
            messagebox.showerror("M-κ Analysis", f"M-κ Analysis failed:\n{e}")
            import traceback
            traceback.print_exc()

    def _update_mk_plots(self):
        """Update M-κ plots with Section Tool results AND 3D analysis results for comparison."""
        try:
            # Clear previous plots
            self.ax_mk_hog.clear()
            self.ax_mk_sag.clear()
            
            # Setup axes
            for ax in [self.ax_mk_hog, self.ax_mk_sag]:
                ax.set_facecolor('#0a0a0a')
                ax.tick_params(colors='#888')
                ax.grid(True, alpha=0.2, color='#444')
                ax.spines['bottom'].set_color('#444')
                ax.spines['top'].set_color('#444')
                ax.spines['left'].set_color('#444')
                ax.spines['right'].set_color('#444')
            
            self.ax_mk_hog.set_title("M-κ Hogging (Composite)", color='#ff6b6b', fontsize=11)
            self.ax_mk_hog.set_xlabel("κ (1/mm)", color='#888')
            self.ax_mk_hog.set_ylabel("M (kN·m)", color='#888')
            
            self.ax_mk_sag.set_title("M-κ Sagging (RC)", color='#4ecdc4', fontsize=11)
            self.ax_mk_sag.set_xlabel("κ (1/mm)", color='#888')
            self.ax_mk_sag.set_ylabel("M (kN·m)", color='#888')
            
            # ========== SECTION TOOL RESULTS (Theoretical - Red/Cyan solid) ==========
            # Plot Hogging curve from Section Tool
            if self._mk_results and self._mk_results.get("hogging"):
                hog = self._mk_results["hogging"]
                if hog.get("success") and len(hog.get("kappa", [])) > 0:
                    kappa = hog["kappa"]
                    moment = hog["moment"] / 1e6  # Convert N·mm to kN·m
                    self.ax_mk_hog.plot(kappa, moment, 'r-', linewidth=2.5, 
                                       label='Section Tool (Theoretical)')
                    
                    # Mark peak
                    imax = int(np.argmax(moment))
                    self.ax_mk_hog.plot(kappa[imax], moment[imax], 'ro', markersize=10)
                    self.ax_mk_hog.annotate(f'M_sec={moment[imax]:.1f}', 
                                           xy=(kappa[imax], moment[imax]),
                                           xytext=(5, 10), textcoords='offset points',
                                           color='#ff6b6b', fontsize=9)
            
            # Plot Sagging curve from Section Tool
            if self._mk_results and self._mk_results.get("sagging"):
                sag = self._mk_results["sagging"]
                if sag.get("success") and len(sag.get("kappa", [])) > 0:
                    kappa = sag["kappa"]
                    moment = sag["moment"] / 1e6  # Convert N·mm to kN·m
                    self.ax_mk_sag.plot(kappa, moment, 'c-', linewidth=2.5, 
                                       label='Section Tool (Theoretical)')
                    
                    imax = int(np.argmax(moment))
                    self.ax_mk_sag.plot(kappa[imax], moment[imax], 'co', markersize=10)
                    self.ax_mk_sag.annotate(f'M_sec={moment[imax]:.1f}', 
                                           xy=(kappa[imax], moment[imax]),
                                           xytext=(5, 10), textcoords='offset points',
                                           color='#4ecdc4', fontsize=9)
            
            # ========== 3D ANALYSIS RESULTS (Actual - Yellow dashed) ==========
            # Try to load 3D M-κ results if available
            run_dir = getattr(self, 'last_run_dir', None)
            if run_dir:
                try:
                    from pathlib import Path
                    from opensees.post_3d import read_mphi_3d
                    
                    mphi_3d = read_mphi_3d(Path(run_dir), make_positive=True)
                    
                    # Plot 3D Hogging
                    hog_3d = mphi_3d.get("hogging", {})
                    phi_3d = hog_3d.get("phi_1_per_mm", [])
                    M_3d = hog_3d.get("M_kNm", [])
                    
                    if len(phi_3d) > 5 and len(M_3d) > 5:
                        self.ax_mk_hog.plot(phi_3d, M_3d, 'y--', linewidth=2, 
                                           label='3D Analysis (Actual)', alpha=0.9)
                        
                        # Mark 3D peak
                        imax_3d = int(np.argmax(M_3d))
                        self.ax_mk_hog.plot(phi_3d[imax_3d], M_3d[imax_3d], 'y^', 
                                           markersize=10)
                        self.ax_mk_hog.annotate(f'M_3D={M_3d[imax_3d]:.1f}', 
                                               xy=(phi_3d[imax_3d], M_3d[imax_3d]),
                                               xytext=(5, -15), textcoords='offset points',
                                               color='#ffd700', fontsize=9)
                    
                    # Plot 3D Sagging
                    sag_3d = mphi_3d.get("sagging", {})
                    phi_3d_s = sag_3d.get("phi_1_per_mm", [])
                    M_3d_s = sag_3d.get("M_kNm", [])
                    
                    if len(phi_3d_s) > 5 and len(M_3d_s) > 5:
                        self.ax_mk_sag.plot(phi_3d_s, M_3d_s, 'y--', linewidth=2, 
                                           label='3D Analysis (Actual)', alpha=0.9)
                        
                        imax_3d_s = int(np.argmax(M_3d_s))
                        self.ax_mk_sag.plot(phi_3d_s[imax_3d_s], M_3d_s[imax_3d_s], 'y^', 
                                           markersize=10)
                        self.ax_mk_sag.annotate(f'M_3D={M_3d_s[imax_3d_s]:.1f}', 
                                               xy=(phi_3d_s[imax_3d_s], M_3d_s[imax_3d_s]),
                                               xytext=(5, -15), textcoords='offset points',
                                               color='#ffd700', fontsize=9)
                    
                except Exception as e:
                    print(f"[INFO] Could not load 3D M-κ data: {e}")
            
            # Add legends
            self.ax_mk_hog.legend(loc='lower right', facecolor='#1a1a1a', 
                                 labelcolor='#888', edgecolor='#444', fontsize=8)
            self.ax_mk_sag.legend(loc='lower right', facecolor='#1a1a1a',
                                 labelcolor='#888', edgecolor='#444', fontsize=8)
            
            # Refresh canvas
            self.mk_canvas.draw_idle()
            
        except Exception as e:
            print(f"[ERROR] Failed to update M-κ plots: {e}")
            import traceback
            traceback.print_exc()

    # NOTE: "Verify" and the legacy "Simple 3D Viewer" were removed intentionally.
    # The workflow is now:
    #   1) Compute M-κ (section tool)
    #   2) Open viewers from the 3D animation button (animation / contours / section / bolts)
    def _open_colored_3d_view(self):
        """Open the 3D viewer."""
        try:
            run_dir = getattr(self, "last_run_dir", None)
            
            if not run_dir:
                messagebox.showwarning("3D View", "No analysis results.\n\nRun analysis first.")
                return

            from pathlib import Path
            import os
            runp = Path(run_dir).resolve()  # Get absolute path
            
            if not runp.exists():
                messagebox.showerror("3D View", f"Directory not found:\n{run_dir}")
                return

            # Check files
            from viewer.abaqus_viewer import check_viz_files
            ok, msg = check_viz_files(runp)

            if not ok:
                messagebox.showwarning("3D View", f"Cannot open 3D viewer:\n\n{msg}")
                return

            # Generate and open viewer
            from viewer.abaqus_viewer import generate_abaqus_viewer
            import webbrowser
            
            html_path = generate_abaqus_viewer(runp)
            
            # Convert to proper file:// URL
            # Must be absolute path starting from drive letter on Windows
            abs_path = Path(html_path).resolve()
            
            # Build URL manually to ensure correct format
            import sys
            if sys.platform == 'win32':
                # Windows: C:\path\file.html -> file:///C:/path/file.html
                drive = abs_path.drive
                path_without_drive = str(abs_path)[len(drive):]
                url = f"file:///{drive}{path_without_drive}".replace("\\", "/")
            else:
                # Linux/Mac: /path/file.html -> file:///path/file.html
                url = f"file://{abs_path}"
            
            print(f"[3D View] HTML file: {abs_path}")
            print(f"[3D View] URL: {url}")
            
            # Also show the path to user in case auto-open fails
            if not webbrowser.open(url):
                messagebox.showinfo("3D View", 
                    f"Browser could not open automatically.\n\n"
                    f"Please open this file manually:\n{abs_path}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            messagebox.showerror("3D View", f"Error:\n{e}")


    def _open_interactive_3d_plotly(self):
        """Backward-compatible alias: open the colored 3D view."""
        return self._open_colored_3d_view()


    def _export_results_curves_dialog(self):
        """Export selected result curves (Load/Deflection, Moments, Beta, Rotations, Curvatures) to Excel."""
        if not getattr(self, "_current_results", None):
            messagebox.showinfo("Export Results", "No results loaded yet. Run an analysis first.")
            return

        res = self._current_results if isinstance(self._current_results, dict) else {}
        pdelta = res.get("pdelta", {}) if isinstance(res.get("pdelta"), dict) else {}
        monitor = res.get("monitor", {}) if isinstance(res.get("monitor"), dict) else {}

        P_kN = list(pdelta.get("P_kN", []) or [])
        delta_mm = list(pdelta.get("delta_mm", []) or [])

        def _is_series(x) -> bool:
            return isinstance(x, (list, tuple)) and len(x) > 0

        def _add(group: str, label: str, key: str, data):
            if _is_series(data):
                groups.setdefault(group, []).append((label, key, list(data)))

        # Collect available curves
        groups = {}

        # Load / deflection
        _add("Load–Deflection", "Total Load", "P_kN", P_kN)
        _add("Load–Deflection", "Deflection", "delta_mm", delta_mm)
        _add("Load–Deflection", "Left Reaction", "R_Ly_kN", pdelta.get("R_Ly_kN", []))
        _add("Load–Deflection", "Mid Reaction", "R_My_kN", pdelta.get("R_My_kN", []))
        _add("Load–Deflection", "Right Reaction", "R_Ry_kN", pdelta.get("R_Ry_kN", []))

        # Moments at monitoring points
        mp_P0R = (monitor.get("P0R") or {}) if isinstance(monitor.get("P0R"), dict) else {}
        mp_P1R = (monitor.get("P1R") or {}) if isinstance(monitor.get("P1R"), dict) else {}
        mp_SR  = (monitor.get("SR")  or {}) if isinstance(monitor.get("SR"), dict) else {}
        _add("Moments", "M_major @ P0R (Joint Face)", "M_P0R_major_kNm", mp_P0R.get("M_major_kNm"))
        _add("Moments", "M_major @ P1R (Plate End)", "M_P1R_major_kNm", mp_P1R.get("M_major_kNm"))
        _add("Moments", "M_major @ SR (Midspan/Load)", "M_SR_major_kNm", mp_SR.get("M_major_kNm"))

        # Beta (moment redistribution)
        beta_p1 = monitor.get("Beta_P1R")
        _add("Beta", "Beta @ P1R", "Beta_P1R", beta_p1)

        # Optional: compute beta for hogging and sagging from moment series (same method used in plot)
        def _beta_series_from_M(M_series):
            try:
                if not _is_series(M_series) or not _is_series(P_kN):
                    return []
                n = min(len(P_kN), len(M_series))
                if n < 3:
                    return []
                P_abs_peak = max((abs(float(P_kN[i])) for i in range(n)), default=0.0)
                if P_abs_peak <= 1e-12:
                    return []
                target = 0.10 * P_abs_peak
                ref_idx = 0
                for i in range(n):
                    if abs(float(P_kN[i])) >= target:
                        ref_idx = i
                        break
                P_ref = float(P_kN[ref_idx])
                M_ref = float(M_series[ref_idx])
                if abs(P_ref) <= 1e-12 or abs(M_ref) <= 1e-12:
                    return []
                out = []
                for pi, mi in zip(P_kN[:n], M_series[:n]):
                    M_el = (float(pi) / P_ref) * M_ref
                    out.append(float(mi) / M_el if abs(M_el) > 1e-12 else 0.0)
                return out
            except Exception:
                return []

        beta_hog = _beta_series_from_M(mp_P0R.get("M_major_kNm"))
        beta_sag = _beta_series_from_M(mp_SR.get("M_major_kNm"))
        _add("Beta", "Beta from Hogging @ P0R", "Beta_P0R", beta_hog)
        _add("Beta", "Beta from Sagging @ SR", "Beta_SR", beta_sag)

        # Rotations
        _add("Rotations", "Rz @ nMS", "Rot_nMS_Rz_rad", monitor.get("Rot_nMS_Rz_rad"))
        _add("Rotations", "Rz @ Midspan", "Rot_midspan_Rz_rad", monitor.get("Rot_midspan_Rz_rad"))
        _add("Rotations", "Rz @ P1R (Concrete)", "Rot_P1R_conc_Rz_rad", monitor.get("Rot_P1R_conc_Rz_rad"))
        _add("Rotations", "Rz @ P0R (Plate)", "Rot_P0R_plate_Rz_rad", monitor.get("Rot_P0R_plate_Rz_rad"))
        _add("Rotations", "Rz @ P1R (Plate)", "Rot_P1R_plate_Rz_rad", monitor.get("Rot_P1R_plate_Rz_rad"))

        # Curvatures
        _add("Curvature", "κ @ P0R", "Kappa_P0R_1_per_mm", monitor.get("Kappa_P0R_1_per_mm"))
        _add("Curvature", "κ @ SR", "Kappa_SR_1_per_mm", monitor.get("Kappa_SR_1_per_mm"))
        _add("Curvature", "κ @ P1R", "Kappa_P1R_1_per_mm", monitor.get("Kappa_P1R_1_per_mm"))

        # Plate point displacements (if recorded)
        _add("Displacements", "Uy @ P0R (Plate)", "Disp_P0R_plate_Uy_mm", monitor.get("Disp_P0R_plate_Uy_mm"))
        _add("Displacements", "Uy @ P1R (Plate)", "Disp_P1R_plate_Uy_mm", monitor.get("Disp_P1R_plate_Uy_mm"))

        # Flatten availability
        any_items = sum(len(v) for v in groups.values())
        if any_items == 0:
            messagebox.showwarning("Export Results", "No curve data is available in the current results.")
            return

        import tkinter as tk

        dialog = tk.Toplevel(self)
        dialog.title("Export Results")
        dialog.geometry("560x640")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        tk.Label(dialog, text="Select results to export:", font=("Arial", 11, "bold")).pack(pady=(12, 8))

        # Scrollable checkbox list
        wrap = tk.Frame(dialog)
        wrap.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        canvas = tk.Canvas(wrap, borderwidth=0, highlightthickness=0)
        scroll = tk.Scrollbar(wrap, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)

        inner = tk.Frame(canvas)
        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_config(_):
            canvas.configure(scrollregion=canvas.bbox("all"))

        inner.bind("<Configure>", _on_inner_config)

        def _on_canvas_config(event):
            canvas.itemconfig(inner_id, width=event.width)

        canvas.bind("<Configure>", _on_canvas_config)

        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        check_vars = {}  # column_key -> BooleanVar
        series_data = {}  # column_key -> list

        # Render groups
        for gname in ["Load–Deflection", "Moments", "Beta", "Rotations", "Curvature", "Displacements"]:
            items = groups.get(gname, [])
            if not items:
                continue
            tk.Label(inner, text=gname, font=("Arial", 10, "bold"), anchor="w").pack(fill="x", pady=(10, 4))
            for lab, key, data in items:
                v = tk.BooleanVar(value=True)
                check_vars[key] = v
                series_data[key] = data
                tk.Checkbutton(inner, text=f"{lab}", variable=v, anchor="w", justify="left").pack(fill="x", pady=2, anchor="w")

        def _select_all(val: bool):
            for v in check_vars.values():
                v.set(val)

        btn_row = tk.Frame(dialog)
        btn_row.pack(pady=(0, 10))
        tk.Button(btn_row, text="Select All", width=12, command=lambda: _select_all(True)).pack(side="left", padx=6)
        tk.Button(btn_row, text="Clear", width=12, command=lambda: _select_all(False)).pack(side="left", padx=6)

        def _do_export():
            keys = [k for k, v in check_vars.items() if v.get()]
            if not keys:
                messagebox.showwarning("Export Results", "No curves selected.")
                return

            out_path = filedialog.asksaveasfilename(
                title="Save Excel file",
                defaultextension=".xlsx",
                filetypes=[("Excel", "*.xlsx")],
                initialfile="results_export.xlsx",
            )
            if not out_path:
                return

            # Build a single table with aligned columns
            nmax = 1
            for k in keys:
                nmax = max(nmax, len(series_data.get(k, []) or []))

            series = {"step": list(range(1, nmax + 1))}
            for k in keys:
                v = list(series_data.get(k, []) or [])
                if len(v) < nmax:
                    v = v + [np.nan] * (nmax - len(v))
                series[k] = v

            df = pd.DataFrame(series)

            try:
                with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="Results", index=False)
                dialog.destroy()
                messagebox.showinfo("Export Results", f"Exported to:\n{out_path}")
            except Exception as e:
                messagebox.showerror("Export Results", f"Export failed:\n{e}")

        action = tk.Frame(dialog)
        action.pack(pady=(0, 14))
        tk.Button(action, text="Export to Excel", command=_do_export, width=18, bg="#4CAF50", fg="white",
                  font=("Arial", 10, "bold")).pack(side="left", padx=8)
        tk.Button(action, text="Cancel", command=dialog.destroy, width=12).pack(side="left", padx=8)






    def _find_zero_numeric_paths(self, obj, prefix=""):
        """Recursively find any numeric values equal to 0 inside nested dict/list structures.
        Booleans are ignored (because bool is a subclass of int in Python).
        Returns a list of dotted paths, e.g.:
          materials.confinement.spacing_mm
          rebar_layers[0].dia_mm
        """
        paths = []

        def _walk(x, p):
            # Ignore booleans explicitly
            if isinstance(x, bool) or x is None:
                return
            # Numbers
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                if float(x) == 0.0:
                    paths.append(p if p else "<root>")
                return
            # Dict
            if isinstance(x, dict):
                for k, v in x.items():
                    kk = str(k)
                    np = f"{p}.{kk}" if p else kk
                    _walk(v, np)
                return
            # List / tuple
            if isinstance(x, (list, tuple)):
                for i, v in enumerate(x):
                    np = f"{p}[{i}]" if p else f"[{i}]"
                    _walk(v, np)
                return
            # Other types: ignore (strings, etc.)
            return

        _walk(obj, prefix)
        # Sort for stable display
        return sorted(set(paths))

    def _parse_int_list(self, text, default=None, allowed=None):
        """Parse a comma/space-separated list of ints.
        - default: list returned if parsing yields nothing/invalid
        - allowed: optional set/tuple of allowed values (e.g., {1,2})
        """
        if default is None:
            default = []
        try:
            raw = str(text).strip()
            if not raw:
                return list(default)
            parts = [p for p in re.split(r"[\s,]+", raw) if p]
            vals = [int(p) for p in parts]
        except Exception:
            return list(default)
        if allowed is not None:
            vals = [v for v in vals if v in allowed]
        return vals if vals else list(default)

    def _get_layers(self, layers_opt, n1, d1, n2, d2, length, comp_n, comp_d, comp_len):
        L = self._safe_int(layers_opt.get(), 1)
        layers = [(self._safe_float(d1.get(), 16), max(1, self._safe_int(n1.get(), 3)))]
        if L == 2: 
            layers.append((self._safe_float(d2.get(), 16), max(1, self._safe_int(n2.get(), 2))))
        return layers, self._safe_float(length.get(), 2000), self._safe_int(comp_n.get(), 2), self._safe_float(comp_d.get(), 12), self._safe_float(comp_len.get(), 800)

    def _stirrup_positions_left(self, x_support, x_joint, s_support, s_joint):
        """
        Stirrup spacing in the left span:
        x_support < x_joint (support on the left, joint on the right)
        """
        if x_joint <= x_support or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_support + x_joint) / 2.0
        pts = set()
        
        # From support: 50, 100, then every s_support
        pts.add(x_support + 50)
        pts.add(x_support + 100)
        x = x_support + 100 + s_support
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_support
        
        # From joint: 50, then every s_joint
        pts.add(x_joint - 50)
        x = x_joint - 50 - s_joint
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_joint
        
        return np.array(sorted([p for p in pts if x_support <= p <= x_joint]))
    
    def _stirrup_positions_right(self, x_joint, x_support, s_support, s_joint):
        """
        Stirrup spacing in the right span:
        x_joint < x_support (joint on the left, support on the right)
        """
        if x_support <= x_joint or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_joint + x_support) / 2.0
        pts = set()
        
        # From joint: 50, then every s_joint
        pts.add(x_joint + 50)
        x = x_joint + 50 + s_joint
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_joint
        
        # From support: 50, 100, then every s_support
        pts.add(x_support - 50)
        pts.add(x_support - 100)
        x = x_support - 100 - s_support
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_support
        
        return np.array(sorted([p for p in pts if x_joint <= p <= x_support]))

    # ========== DRAW ==========
    def draw_3d(self):
        try:
            self._sync_figsize_to_canvas()

            # Read values with safe conversion
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            gap =  10.0  # FIXED GAP (mm) for preview
            span = self._safe_float(self.in_span.get(), 5000)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            edge_x = self._safe_float(self.in_edge_x.get(), 50)
            pitch_x = self._safe_float(self.in_pitch_x.get(), 80)
            gage_y = self._safe_float(self.in_gage_y.get(), 80)
            try:
                pattern = [int(x.strip()) for x in self.in_pattern.get().split(",") if x.strip().isdigit()]
                if not pattern:
                    pattern = [2, 2, 2, 2]
            except (ValueError, AttributeError):
                pattern = [2, 2, 2, 2]
            side_bolt_d = self._safe_float(self.in_web_bolt_d.get() if hasattr(self, "in_web_bolt_d") else "", 16.0)
            embed = 100.0  # fixed (input removed)
            top_edge_x = self._safe_float(self.in_top_edge_x.get(), 60)
            top_pitch_x = self._safe_float(self.in_top_pitch_x.get(), 120)
            top_gage_z = self._safe_float(self.in_top_gage_z.get(), 140)
            try:
                top_pattern = [int(x.strip()) for x in self.in_top_pattern.get().split(",") if x.strip().lstrip("-").isdigit()]
                if not top_pattern:
                    top_pattern = [2, 1, 2]
            except (ValueError, AttributeError):
                top_pattern = [2, 1, 2]
            top_bolt_d = self._safe_float(self.in_anchor_bolt_d.get() if hasattr(self, "in_anchor_bolt_d") else "", 20.0)
            cover = self._safe_float(self.in_cover.get(), 35)
            stir_d = 0.0  # removed in v21
            stir_s_support = 100.0  # default (inputs removed)
            stir_s_joint = 150.0  # default (inputs removed)
            layer_gap = self._safe_float(self.in_layer_gap.get(), 30)

            hog_layers, hog_L, hog_comp_n, hog_comp_d, hog_comp_L = self._get_layers(self.in_hog_layers, self.in_hog_n1, self.in_hog_d1, self.in_hog_n2, self.in_hog_d2, self.in_hog_length, self.in_hog_comp_n, self.in_hog_comp_d, self.in_hog_comp_len)
            sag_layers, sag_L, sag_comp_n, sag_comp_d, sag_comp_L = self._get_layers(self.in_sag_layers, self.in_sag_n1, self.in_sag_d1, self.in_sag_n2, self.in_sag_d2, self.in_sag_length, self.in_sag_comp_n, self.in_sag_comp_d, self.in_sag_comp_len)
            elev = 18.0  # default (camera UI removed)
            azim = -65.0  # default (camera UI removed)
            qp = self._quality_params()
            n_theta, n_arc, use_simple, stirrup_simple = qp["n_theta"], qp["n_arc"], qp["use_simple"], qp["stirrup_simple"]

            # Preserve current camera before redraw (so edits won't reset zoom)
            self.saved_view = None
            if getattr(self, '_view_initialized', False):
                try:
                    self.saved_view = (self.ax.elev, self.ax.azim, self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d())
                except Exception:
                    self.saved_view = None

            # Clear
            self.ax.clear()
            pal = _get_view_palette()
            self.ax.set_facecolor(pal["bg"])
            self.ax.grid(False)
            try:
                bg = pal["pane"]
                for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                    try:
                        axis.pane.set_facecolor(bg)
                        axis.pane.set_edgecolor((0, 0, 0, 0))
                    except Exception:
                        pass
                    try:
                        axis._axinfo['grid']['color'] = (0, 0, 0, 0)
                    except Exception:
                        pass
            except Exception:
                pass

            y0, y1, z0, z1 = -H/2, H/2, -b/2, b/2
            left_x0, left_x1 = -span, -gap/2
            right_x0, right_x1 = gap/2, span

            # Concrete (Abaqus-like: light grey, more transparent to see bolts)
            add_cuboid(self.ax, left_x0, left_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])
            add_cuboid(self.ax, right_x0, right_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])

            # Plates - more transparent to see bolts through them
            plate_x0, plate_x1 = -p_len/2, p_len/2
            steel = pal["steel"]
            # Very transparent (0.40) so bolts show through
            plate_alpha = 0.40 if ABAQUS_STYLE else 0.35
            add_cuboid(self.ax, plate_x0, plate_x1, y1, y1+top_t, z0, z1, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z0-side_t, z0, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z1, z1+side_t, steel, plate_alpha, edge_color=pal["edge"])

            # Visual aid: show the "effective" required half-length based on bolt/anchor patterns
            # so if the user enters a plate length longer than needed it is obvious in the view.
            try:
                req_side = (gap/2 + edge_x + max(0, len(pattern)-1)*pitch_x)
                req_top = (gap/2 + top_edge_x + max(0, len(top_pattern)-1)*top_pitch_x)
                req_half = max(req_side, req_top) + max(20.0, 0.5*max(side_bolt_d, top_bolt_d))
                if req_half < (p_len/2 - 1e-6):
                    y_vis = y1 + top_t + (0.15*top_t + 2.0)
                    z_vis0, z_vis1 = z0 - 0.15*side_t, z1 + 0.15*side_t
                    xA, xB = -req_half, req_half
                    # dashed frame indicating where fastener lines end
                    X0, Z0, Y0v = p3(xA, y_vis, z_vis0)
                    X1, Z1, Y1v = p3(xA, y_vis, z_vis1)
                    X2, Z2, Y2v = p3(xB, y_vis, z_vis0)
                    X3, Z3, Y3v = p3(xB, y_vis, z_vis1)
                    self.ax.plot([X0, X1], [Z0, Z1], [Y0v, Y1v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X2, X3], [Z2, Z3], [Y2v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X0, X2], [Z0, Z2], [Y0v, Y2v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X1, X3], [Z1, Z3], [Y1v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
            except Exception:
                pass

            P = self.PROTRUDE
            # Real bolt dimensions (no scaling)
            r_side = side_bolt_d / 2.0
            r_nut = side_bolt_d / 2.0 * 1.5  # Nut is 1.5x bolt diameter
            nut_len = side_bolt_d * 0.8
            # Bolts extend through the plates
            z_sh0, z_sh1 = z0 - side_t - P, z1 + side_t + P

            def _centered_positions(n: int, spacing: float):
                """Return n positions centered around 0 with adjacent spacing."""
                try:
                    n = int(n)
                except Exception:
                    return []
                if n <= 0:
                    return []
                if n == 1:
                    return [0.0]
                # positions: (i - (n-1)/2) * spacing
                mid = 0.5 * (n - 1)
                return [float((i - mid) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(pattern):
                    x = side * (gap/2 + edge_x + i*pitch_x)
                    if abs(x) > p_len/2 - 1e-6: continue
                    for yy in _centered_positions(num, gage_y):
                        # Web bolts: force high contrast in Abaqus-style view
                        add_cylinder_z(self.ax, z_sh0, z_sh1, x, yy, r_side, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_z(self.ax, z_sh0, z_sh0+nut_len, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)
                            add_cylinder_z(self.ax, z_sh1-nut_len, z_sh1, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)

            # Top anchors - real dimensions
            r_top = top_bolt_d / 2.0
            r_head = top_bolt_d / 2.0 * 1.5
            head_len = top_bolt_d * 0.8
            y_plate_top, y_sh_top, y_sh_bot = y1 + top_t, y1 + top_t + P, y1 + top_t - embed

            # Top anchors: symmetric about the joint center. Pattern values are number of anchors
            # on the same x-line, distributed in Z symmetrically about z=0 using top_gage_z.

            def _centered_positions_z(n: int, spacing: float):
                if n <= 0:
                    return []
                if n == 1 or spacing <= 0:
                    return [0.0]
                half = 0.5 * (n - 1)
                return [float((i - half) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(top_pattern):
                    x = side * (gap/2 + top_edge_x + i*top_pitch_x)
                    if abs(x) > p_len/2 - 1e-6:
                        continue
                    z_list = _centered_positions_z(int(num), float(top_gage_z))
                    for zz in z_list:
                        # Anchors: dark + visible (avoid blending with background)
                        add_cylinder_y(self.ax, y_sh_bot, y_sh_top, x, zz, r_top, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_y(self.ax, y_plate_top, y_plate_top+head_len, x, zz, r_head, pal["fastener_head"], 1.0, n_theta)

            # Stirrups
            r_st = max(0.7, stir_d/2)
            yB, yT, zL, zR = y0+cover+stir_d/2, y1-cover-stir_d/2, z0+cover+stir_d/2, z1-cover-stir_d/2
            rf = max(0, min(max(2*stir_d, 10), 0.45*(yT-yB), 0.45*(zR-zL)))

            def stirrup_pts(xc):
                if use_simple: return [(xc,yB,zL), (xc,yB,zR), (xc,yT,zR), (xc,yT,zL), (xc,yB,zL)]
                pts = [(xc, yB, zL+rf), (xc, yB, zR-rf)]
                for th in np.linspace(-np.pi/2, 0, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT-rf, zR))
                for th in np.linspace(0, np.pi/2, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT, zL+rf))
                for th in np.linspace(np.pi/2, np.pi, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB+rf, zL))
                for th in np.linspace(np.pi, 3*np.pi/2, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB, zL+rf))
                return pts

            def draw_stirrups_left(x_support, x_joint):
                """Draw stirrups in the left span"""
                xs = self._stirrup_positions_left(x_support, x_joint, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            def draw_stirrups_right(x_joint, x_support):
                """Draw stirrups in the right span"""
                xs = self._stirrup_positions_right(x_joint, x_support, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            # Left span: left_x0 = support, left_x1 = joint
            draw_stirrups_left(left_x0, left_x1)
            # Right span: right_x0 = joint, right_x1 = support
            draw_stirrups_right(right_x0, right_x1)

            # Longitudinal bars
            def draw_layers(xa, xb, is_top, layers, color):
                if xb <= xa or not layers: return
                offsets, d_prev = [], None
                for k, (d, n) in enumerate(layers):
                    # 'cover' is clear cover to bar surface (layer-1).
                    # 'layer_gap' is clear distance between bar surfaces (vertical).
                    offsets.append(cover + d/2 if k == 0 else cover + d_prev + layer_gap + d/2)
                    d_prev = d
                for (d, n), off in zip(layers, offsets):
                    if n <= 0 or d <= 0: continue
                    r, y = max(0.7, d/2), (y1-off) if is_top else (y0+off)
                    for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                        add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.98 if ABAQUS_STYLE else 0.93, n_theta, use_simple)

            def draw_face(xa, xb, is_top, n, d, color):
                if xb <= xa or n <= 0 or d <= 0: return
                r, off = max(0.7, d/2), cover + d/2
                y = (y1-off) if is_top else (y0+off)
                for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                    add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.93, n_theta, use_simple)

            xL_hog_a, xL_hog_b = max(left_x0+cover, left_x1-cover-hog_L), left_x1-cover
            xR_hog_a, xR_hog_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_L)
            xL_sag_a, xL_sag_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_L)
            xR_sag_a, xR_sag_b = max(right_x0+cover, right_x1-cover-sag_L), right_x1-cover

            # Set compression zone length to tension zone length if not specified
            if hog_comp_L <= 0:
                hog_comp_L = hog_L
            if sag_comp_L <= 0:
                sag_comp_L = sag_L

            xL_hogc_a, xL_hogc_b = max(left_x0+cover, left_x1-cover-hog_comp_L), left_x1-cover
            xR_hogc_a, xR_hogc_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_comp_L)
            xL_sagc_a, xL_sagc_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_comp_L)
            xR_sagc_a, xR_sagc_b = max(right_x0+cover, right_x1-cover-sag_comp_L), right_x1-cover

            draw_layers(xL_hog_a, xL_hog_b, True, hog_layers, pal["rebar"])
            draw_layers(xR_hog_a, xR_hog_b, True, hog_layers, pal["rebar"])
            draw_face(xL_hogc_a, xL_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_face(xR_hogc_a, xR_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_layers(xL_sag_a, xL_sag_b, False, sag_layers, pal["rebar"])
            draw_layers(xR_sag_a, xR_sag_b, False, sag_layers, pal["rebar"])
            draw_face(xL_sagc_a, xL_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])
            draw_face(xR_sagc_a, xR_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])

            # View
            self.ax.view_init(elev=elev, azim=azim)
            x_min, x_max = left_x0-140, right_x1+140
            y_min, y_max = y0-160, y1+top_t+P+220
            z_min, z_max = z0-side_t-P-220, z1+side_t+P+220
            
            # Make equal aspect ratio - same scale in all directions
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            # Center and expand each axis to max_range
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self._base_limits = ((x_min, x_max), (z_min, z_max), (y_min, y_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(z_min, z_max); self.ax.set_zlim(y_min, y_max)
            else:
                self._base_limits = ((x_min, x_max), (y_min, y_max), (z_min, z_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(y_min, y_max); self.ax.set_zlim(z_min, z_max)
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor('C')
                except Exception:
                    pass
            except Exception:
                pass
            try:
                # Equal aspect ratio - 1mm = 1mm in all directions
                self.ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            self.ax.set_axis_off()
            if not getattr(self, '_view_initialized', False):
                self._view_initialized = True

            # Update orientation triad (corner axes)
            try:
                self._draw_axes_triad(elev, azim)
            except Exception:
                pass
            self.canvas.draw_idle()

        except Exception as e:
            # Never leave an empty canvas silently.
            try:
                self.ax.clear()
                self.ax.set_axis_off()
                self.ax.text2D(
                    0.5,
                    0.5,
                    f"3D preview failed:\n{e}",
                    transform=self.ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                )
                self.canvas.draw_idle()
            except Exception:
                pass
            try:
                messagebox.showerror("3D Preview", f"Could not render the 3D preview.\n\n{e}")
            except Exception:
                pass
            print(f"Draw error: {e}")
            import traceback; traceback.print_exc()

    # ---------- OpenSees displacement-control UI helpers ----------
    def _toggle_os_advanced(self):
        """Show/hide advanced numerical inputs (UI only)."""
        self._os_adv_visible = not getattr(self, "_os_adv_visible", False)
        for fr in getattr(self, "_os_adv_rows", []):
            try:
                if self._os_adv_visible and (not getattr(self, "var_os_auto_num", None) or not self.var_os_auto_num.get()):
                    fr.pack(fill="x", padx=8, pady=3)
                else:
                    fr.pack_forget()
            except Exception:
                pass
        self._schedule_redraw()

    def _on_os_auto_num_changed(self):
        """Auto on: hide advanced and use recommended values. Auto off: allow advanced."""
        auto = True
        try:
            auto = bool(self.var_os_auto_num.get())
        except Exception:
            auto = True

        if auto:
            self._os_adv_visible = False
            for fr in getattr(self, "_os_adv_rows", []):
                try:
                    fr.pack_forget()
                except Exception:
                    pass

        try:
            state = "disabled" if auto else "normal"
            self.os_duinc.configure(state=state)
            self.os_tol.configure(state=state)
            self.os_maxiter.configure(state=state)
        except Exception:
            pass

        self._update_os_num_label()
        self._schedule_redraw()
    def _compute_os_num_settings(self):
        """Compute effective Arc-Length solver settings.

        In Arc-Length mode, the GUI fields keep their historical names but meanings are:
        - Stop Limit δ (mm): stop criterion only
        - Init. Arc Radius (mm): initial arc-length radius s0
        """
        target = self._safe_float(self.os_dutarget.get(), 30.0)
        auto = bool(self.var_os_auto_num.get()) if hasattr(self, "var_os_auto_num") else True
        preset = "Batch / AI (Robust)"
        if hasattr(self, "os_preset_var"):
            try:
                preset = str(self.os_preset_var.get())
            except Exception:
                preset = "Batch / AI (Robust)"

        if auto:
            if "Thesis" in preset:
                dU_abs, tol, max_iter = 0.1, 1.0e-6, 50
            else:
                dU_abs, tol, max_iter = 0.5, 1.0e-4, 100
        else:
            dU_abs = abs(self._safe_float(self.os_duinc.get(), 0.5))
            tol = float(self._safe_float(self.os_tol.get(), 1.0e-4))
            max_iter = int(max(1, round(self._safe_float(self.os_maxiter.get(), 100))))

        # Keep sign of the current Arc Radius input (if user wants negative direction displayed)
        cur_du = self._safe_float(self.os_duinc.get(), -dU_abs)
        sign = -1.0 if cur_du < 0 else 1.0
        dU_inc = sign * dU_abs

        # For Arc-Length, tcl_builder enforces a large minimum max_steps.
        # Here we estimate steps for display purposes only.
        if dU_abs > 1e-12:
            max_steps = int(max(60, min(5000, round(abs(target) / dU_abs) * 2)))
        else:
            max_steps = 5000

        return float(dU_inc), int(max_steps), float(tol), int(max_iter)

    def _update_os_num_label(self):
        """Update label showing effective solver settings."""
        try:
            dU_inc, max_steps, tol, max_iter = self._compute_os_num_settings()
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(
                    text=f"s0={abs(dU_inc):.3g} mm | tol={tol:.1e} | iter={max_iter} | steps≈{max_steps}"
                )
        except Exception:
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(text="solver settings: (invalid input)")

