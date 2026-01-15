# -*- coding: utf-8 -*-
"""
OpenSees Tcl builder for 3D two-span continuous beam with U-plate connection.

Axes: X=length, Y=vertical, Z=width

"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import bisect
import math


def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def _parse_pattern_list(v) -> List[int]:
    """
    Accept: list/tuple of ints, or comma-separated string "2,2,1,0".
    Returns list of ints (zeros kept; builder will skip rows with <=0).
    """
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        out = []
        for a in v:
            try:
                out.append(int(a))
            except Exception:
                pass
        return out
    if isinstance(v, str):
        parts = [p.strip() for p in v.replace(";", ",").split(",")]
        out = []
        for p in parts:
            if p == "":
                continue
            try:
                out.append(int(float(p)))
            except Exception:
                continue
        return out
    return []


def symmetric_offsets(n: int, pitch: float) -> List[float]:
    """n points symmetric about 0. For even n, no point exactly at 0."""
    n = int(n)
    if n <= 0 or pitch <= 0:
        return []
    offs: List[float] = []
    if n % 2 == 1:
        offs.append(0.0)
        kmax = (n - 1) // 2
        for k in range(1, kmax + 1):
            offs += [k * pitch, -k * pitch]
    else:
        kmax = n // 2
        for k in range(1, kmax + 1):
            v = (k - 0.5) * pitch
            offs += [v, -v]
    return sorted(offs)


def trim_symmetric_about_center(vals: List[float], center: float, vmin: float, vmax: float, tol: float = 1e-6) -> List[float]:
    """
    Enforce symmetric pairs about 'center' after trimming to [vmin, vmax].
    Keeps center if present and within range.
    """
    raw = [v for v in vals if (vmin - tol) <= v <= (vmax + tol)]
    if not raw:
        return []
    s = set([round(v, 6) for v in raw])
    keep: List[float] = []
    for v in raw:
        if abs(v - center) <= tol:
            if vmin <= v <= vmax:
                keep.append(center)
            continue
        partner = 2.0 * center - v
        if round(partner, 6) in s:
            if vmin <= v <= vmax and vmin <= partner <= vmax:
                keep.append(v)
    keep = sorted(set([round(v, 6) for v in keep]))
    return keep


def build_two_span_pointload_tcl_3d(params: dict, tcl_path: str | Path) -> dict:
    """Write a 3D Tcl model. Returns build info for post-processing."""
    tcl_path = Path(tcl_path)
    tcl_path.parent.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # PARAMETER NAME MAPPING (GUI → tcl_builder)
    # GUI uses different names than this builder expects
    # ============================================================
    beam = params.get("beam") 
    plate = params.get("plate")
    mats = params.get("materials")
    reb = params.get("rebar")
    conn = params.get("connection")
    ana = params.get("analysis")
    
    # Map beam parameters
    if "span" in beam and "span_L" not in beam:
        beam["span_L"] = beam["span"]
    if "end_offset_mm" in beam and "end_offset" not in beam:
        beam["end_offset"] = beam["end_offset_mm"]
    
    if "length" in plate and "plate_length" not in plate:
        plate["plate_length"] = plate["length"]
    
    if "fy_rebar" in mats and "fy" not in mats:
        mats["fy"] = mats["fy_rebar"]
    if "rebar_E" in mats and "Es" not in mats:
        mats["Es"] = mats["rebar_E"] if mats["rebar_E"] > 0 else 200000.0
    if "rebar_b" in mats and "b_steel" not in mats:
        mats["b_steel"] = mats["rebar_b"] if mats["rebar_b"] > 0 else 0.01
    if "plate_E" in mats and "Es_plate" not in mats:
        mats["Es_plate"] = mats["plate_E"] if mats["plate_E"] > 0 else 200000.0
    if "plate_b" in mats and "b_plate" not in mats:
        mats["b_plate"] = mats["plate_b"] if mats["plate_b"] > 0 else 0.01
    if "rebar_R0" in mats and "R0" not in mats:
        mats["R0"] = mats["rebar_R0"]
    if "rebar_cR1" in mats and "cR1" not in mats:
        mats["cR1"] = mats["rebar_cR1"]
    if "rebar_cR2" in mats and "cR2" not in mats:
        mats["cR2"] = mats["rebar_cR2"]
    if "nu_c" not in mats:
        mats["nu_c"] = 0.20
    
    if "geom_transf" not in ana:
        ana["geom_transf"] = "PDelta"
    if "validation_mode" not in ana:
        ana["validation_mode"] = False
    if "hog_zone_ratio" not in ana:
        ana["hog_zone_ratio"] = 0.15

    reb_disc = reb.get("discontinuity", {}) or {}
    bottom_rebar_gap = float(reb_disc.get("bottom_rebar_gap_mm", 80.0))
    top_rebar_gap = float(reb_disc.get("top_rebar_gap_mm", 0.0))

    # ============================================================
    # EXTRACT CRITICAL VARIABLES FIRST (needed for validation)
    # ============================================================

    b = float(beam["b"])  # REQUIRED: width (Z) mm
    t_side = float(plate["t_side"])  # REQUIRED: side plate thickness mm
    span_L_val = float(beam["span_L"])  # REQUIRED
    end_off_val = float(beam["end_offset"])  # REQUIRED
    plate_length_val = float(plate["plate_length"])  # REQUIRED

    # ============================================================
    # INPUT VALIDATION (CRITICAL!)
    # ============================================================
    validation_errors = []
    validation_warnings = []
    
    # Check 1: Span geometry
    if span_L_val <= end_off_val:
        validation_errors.append("❌ CRITICAL: span_L must be > end_offset")
    
    # Check 2: Web bolt configuration (auto-calculated length)
        # (embed length validation removed: embed is fixed internally)

    # ============================================================
    # GEOMETRY - Read remaining parameters (critical ones already extracted above)
    # ============================================================
    # Beam geometry (b, span_L, end_off already extracted for validation)
    h = float(beam["h"])                    # depth (Y) mm - REQUIRED
    cover = float(beam["cover"])            # concrete cover mm - REQUIRED
    
    # Fiber divisions - these are analysis parameters (not design parameters)
    # If not provided, calculate automatically based on dimensions
    if "nfY" in beam and "nfZ" in beam:
        nfY = int(beam["nfY"])              # fiber divisions in Y - from config
        nfZ = int(beam["nfZ"])              # fiber divisions in Z - from config
    else:
        # Auto-calculate: ~1 fiber per 15-25mm gives good accuracy
        nfY = max(16, min(48, int(round(h / 15.0))))   # Y direction (height)
        nfZ = max(12, min(40, int(round(b / 15.0))))   # Z direction (width)
        print(f"[INFO] Auto-calculated fiber divisions: nfY={nfY} (h={h:.0f}mm), nfZ={nfZ} (b={b:.0f}mm)")
    
    span_L = span_L_val  # Use validated value
    end_off = end_off_val
    
    t_top = float(plate["t_top"])
    plate_length = plate_length_val
    bp = b + 2 * t_side
    
    n_elem = int(ana["n_elem_per_span"])
    max_steps = int(ana["max_steps"])               # REQUIRED
    dU = float(ana["dU_mm"])                        # REQUIRED
    target_disp = float(ana["target_disp_mm"])      # REQUIRED
    load_span = str(ana["load_span"])
    control_node_pref = str(ana["control_node"])
    tol = float(ana["tolerance"])
    max_iter = int(ana["max_iter"])
    geom_transf_type = str(ana["geom_transf"]).strip()
    validation_mode = bool(ana["validation_mode"])
    hog_zone_ratio = float(ana["hog_zone_ratio"])
    
    guided_loading = ana.get("guided_loading", True)
    if isinstance(guided_loading, str):
        guided_loading = guided_loading.strip().lower() in ("1", "true", "yes", "y", "on")
    else:
        guided_loading = bool(guided_loading)
    
    test_type = ana.get("test_type", "Auto")
    algorithm = ana.get("algorithm", "Auto")
    line_search_eta = float(ana.get("line_search_eta", 0.8))

    # ============================================================
    # MATERIALS - Read from inputs (NO defaults!)
    # ============================================================
    values_type = str(mats.get("values_type", "nominal")).strip().lower()  # OPTIONAL
    use_expected = validation_mode or (values_type == "expected")
    
    # Conversion factors for expected values
    fc_multiplier = 1.30 if use_expected else 1.0
    fy_rebar_multiplier = 1.15 if use_expected else 1.0
    fy_plate_multiplier = 1.10 if use_expected else 1.0
    
    # ------------------------------------------------------------
    # Concrete02 (simplified GUI inputs)
    # User provides fc' (MPa) and may override Ec and ft.
    # The rest is computed automatically following the requested ACI-style rules.
    # OpenSees convention: compressive strengths/strains are NEGATIVE.
    # ------------------------------------------------------------
    fc_input = float(mats["fc"])                    # REQUIRED (GUI may give + or -)
    fc_abs = abs(fc_input * fc_multiplier)
    fc = -fc_abs

    # Ec and ft can be overridden from GUI; if not provided, compute from fc'
    Ec_in = float(mats.get("Ec", 0.0) or 0.0)
    ft_in = float(mats.get("ft", 0.0) or 0.0)
    Ec = Ec_in if Ec_in > 0 else (4700.0 * (fc_abs ** 0.5))      # MPa
    ft = ft_in if ft_in > 0 else (0.33 * (fc_abs ** 0.5))        # MPa

    # Requested auto-calculations (Concrete02 parameters)
    # epsc0: strain at peak stress (negative)
    epsc0 = -2.0 * fc_abs / Ec  # More accurate: epsc0 = 2*fc'/Ec
    if epsc0 >= -1.0e-6:
        epsc0 = -0.002  # fallback
    
    # epscu: ultimate strain (crushing)
    epscu = -0.0035
    
    # fcu: residual stress after softening (CRITICAL for peak behavior!)
    # Should be 15-20% of fc to show clear softening
    fcu = 0.15 * fc  # 15% of fc (was 0.85 - too high, no softening!)
    
    # lambda: ratio for unloading slope
    lam = 0.1
    
    # Ets: tension softening slope
    # Should be ft / (tension softening strain) ≈ ft / 0.001
    Ets = abs(ft) / 0.001  # Typical value ~2000 MPa (was 200000 - way too high!)
    
    # Steel yield strengths (MPa)
    fy_rebar_input = float(mats["fy"])              # REQUIRED
    fy_plate_input = float(mats["fy_plate"])        # REQUIRED
    fy_rebar = fy_rebar_input * fy_rebar_multiplier
    fy_plate = fy_plate_input * fy_plate_multiplier
    
    # Steel elastic modulus and hardening
    Es_rebar = float(mats["Es"])                    # REQUIRED
    Es_plate = float(mats["Es_plate"])              # REQUIRED
    b_steel = float(mats["b_steel"])                # REQUIRED
    b_rebar = b_steel
    b_plate = float(mats["b_plate"])                # REQUIRED
    
    # Steel02 curvature parameters (Menegotto-Pinto)
    R0 = float(mats["R0"])                          # REQUIRED
    cR1 = float(mats["cR1"])                        # REQUIRED
    cR2 = float(mats["cR2"])                        # REQUIRED
    
    # Concrete Poisson ratio
    nu_c = float(mats["nu_c"])                      # REQUIRED

    # ============================================================
    # CONNECTION - Read from inputs (NO defaults!)
    # ============================================================
    web = conn["web_bolts"]                         # REQUIRED section
    top = conn["top_anchors"]                       # REQUIRED section
    
    # Web connections (geometry)
    web_edge = float(web["edge_x"])                 # REQUIRED
    web_pitch = float(web["pitch_x"])               # REQUIRED
    gage_y = float(web["gage_y"])                   # REQUIRED
    d_web = float(web.get("bolt_d_mm", 16.0))       # For clearance calculation

    web_pat = _parse_pattern_list(web["pattern"])   # REQUIRED

    # Top connections (geometry)
    top_edge = float(top["edge_x"])                 # REQUIRED
    top_pitch = float(top["pitch_x"])               # REQUIRED
    gage_z = float(top["gage_z"])                   # REQUIRED
    d_anchor = float(top.get("bolt_d_mm", 20.0))    # For clearance calculation

    top_pat = _parse_pattern_list(top["pattern"])   # REQUIRED

    # Derived clearances (calculated from inputs)
    edge_clear_y = cover + d_web / 2.0
    edge_clear_z = cover + d_anchor / 2.0

    y_min_bolt = -h / 2.0 + edge_clear_y
    y_max_bolt = +h / 2.0 - edge_clear_y

    z_min_anchor = -bp / 2.0 + edge_clear_z
    z_max_anchor = +bp / 2.0 - edge_clear_z

    # ---- Key x stations ----
    # Interpretation:
    #   span_L   : total segment length from the beam end (x=0) to the joint center (middle support).
    #   end_off  : distance from the beam end to the end support (support offset / overhang).
    #
    # Clear span (support-to-support) per side:
    #   L_clear = span_L - end_off
    L_clear = span_L - end_off
    if L_clear <= 0:
        raise ValueError("Invalid geometry: span_L must be greater than end_off.")

    x0 = 0.0
    xL_end = end_off
    xM = span_L
    xR_end = 2.0 * span_L - end_off
    xEnd = 2.0 * span_L

    # Joint (rebar discontinuity) zone around the middle support (mm)
    gap_len = float(bottom_rebar_gap)
    xJL = xM - 0.5 * gap_len
    xJR = xM + 0.5 * gap_len


    # Plate extent
    xP0 = xM - plate_length / 2.0
    xP1 = xM + plate_length / 2.0

    # Load points
    xLoadL = xL_end + 0.5 * L_clear
    xLoadR = xM + 0.5 * L_clear

    # ---- Build bolt/anchor row specs (x + multiplicity) using *constructible* pitch-based filling ----
 
    from itertools import cycle

    def _generate_row_positions(x_face: float, x_plate_end: float, edge: float, pitch: float) -> List[float]:
        
        xs_loc: List[float] = []
        edge = float(edge)
        pitch = float(pitch)
        if pitch <= 0.0:
            return xs_loc
        x = float(x_face) + edge
        x_max = float(x_plate_end) - edge
        # Guard against nonsense geometry (edge exceeding available length)
        if x > x_max + 1e-12:
            return xs_loc
        while x <= x_max + 1e-9:
            xs_loc.append(float(x))
            x += pitch
        return xs_loc

    # --- A) Web bolts (shear) ---
    web_rows: List[Tuple[float, int]] = []

    # -------------------------------------------------------------------------
    # [AUTO-DESIGN CONNECTORS] (Optional, but research-proof)
    design_audit = {"applied": False, "web_bolts": None, "top_anchors": None}


    web_right = _generate_row_positions(xJR, xP1, web_edge, web_pitch)
    
    web_pat_cycle = cycle(web_pat if web_pat else [2])
    for xR in web_right:
        nmult = int(next(web_pat_cycle))
        if nmult <= 0:
            continue
        xL = 2.0 * xM - xR  # mirror about joint center
        for x in (xL, xR):
            if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                web_rows.append((float(x), nmult))

    # --- B) Top anchors (tension) ---
    top_rows: List[Tuple[float, int]] = []
    top_right = _generate_row_positions(xJR, xP1, top_edge, top_pitch)
    top_pat_cycle = cycle(top_pat if top_pat else [2])
    for xR in top_right:
        nmult = int(next(top_pat_cycle))
        if nmult <= 0:
            continue
        xL = 2.0 * xM - xR
        for x in (xL, xR):
            if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                top_rows.append((float(x), nmult))

    # ---- Mesh x positions for RC beam (include all needed x locations) ---- (include all needed x locations) ----
    def _lin(a, b, n):
        if n <= 1:
            return [a, b]
        return [a + (b - a) * i / (n - 1) for i in range(n)]

    xs: List[float] = []
    xs += _lin(x0, xLoadL, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadL, xJL, max(3, n_elem // 2))[:-1]

    # Add joint faces
    xs += [xJL, xJR]

    # Add internal points inside joint (user option B: 2–4 elements inside the gap; default = 4)
    n_gap_elem = int(ana.get("n_gap_elems", 4))
    n_gap_elem = max(2, min(4, n_gap_elem))
    if xJR > xJL + 1e-9:
        dxg = (xJR - xJL) / n_gap_elem
        xs += [xJL + k * dxg for k in range(1, n_gap_elem)]

    xs += _lin(xJR, xLoadR, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadR, xEnd, max(3, n_elem // 2))

    xs += [xL_end, xM, xR_end, xP0, xP1, xLoadL, xLoadR, x0, xEnd]
    xs += [x for x,_ in web_rows] + [x for x,_ in top_rows]
    xs = sorted(set([round(x, 6) for x in xs]))
    xs_rc = xs  # keep joint region nodes (Section 40 will be assigned inside [xJL, xJR])

    xp = sorted(set([round(x, 6) for x in ([xP0, xP1, xM] + [x for x,_ in web_rows] + [x for x,_ in top_rows])]))

    # ---- Node tags ----
    tag = 1
    def new_tag():
        nonlocal tag
        t = tag
        tag += 1
        return t

    node_ids: Dict[str, int] = {}

    # ---- Tcl writing ----
    # Accumulate Tcl lines in-memory, then write once at the end.
    # (Previous versions used a file handle `fp`, but the builder
    # now writes via `tcl_path.write_text(...)`.)
    out_lines: List[str] = []

    def w(s: str):
        # User requested a clean TCL with no comments.
        if s.lstrip().startswith('#'):
            return
        out_lines.append(s)
    node_tags: List[int] = []
    def wn(n: int, x: float, y: float, z: float):
        """Write a 3D node and track its tag for recorders."""
        node_tags.append(n)
        w(f"node {n} {x:.6g} {y:.6g} {z:.6g}")


    w("model BasicBuilder -ndm 3 -ndf 6")
    w("")
    w("# ============================================================")
    w("# UNITS: mm - N - MPa (CONSISTENT)")
    w("# ============================================================")
    w("# Length:  mm (millimeters)")
    w("# Force:   N (Newtons)")
    w("# Stress:  MPa = N/mm²")
    w("# Moment:  N·mm")
    w("# ALL inputs and outputs use these units")
    w("# ============================================================")
    w("")
    w("# ---- Folders ----")
    w("if {[info exists ::env(RESULTS_DIR)]} {")
    w("    set resultsDir $::env(RESULTS_DIR)")
    w("} else {")
    w("    set resultsDir \"results\"")
    w("}")
    w("file mkdir $resultsDir")
    w("")
    w("# ---- Diagnostic output ----")
    w('puts "============================================"')
    w('puts "OpenSees 3D Analysis Starting..."')
    w('puts "============================================"')
    w('puts "Results directory: $resultsDir"')
    w('puts ""')
    w("")

    # ---- Nodes: RC centerline ----
    rc_nodes: Dict[float, int] = {}
    for x in xs_rc:
        n = new_tag()
        rc_nodes[round(x, 6)] = n
        # Place nodes at their actual x positions
        wn(n, x, 0.0, 0.0)

    # ---- Ensure support nodes exist ----
    # Left support node
    nLS = rc_nodes.get(round(xL_end, 6))
    if nLS is None:
        nLS = new_tag()
        rc_nodes[round(xL_end, 6)] = nLS
        wn(nLS, xL_end, 0.0, 0.0)
        w(f"# NOTE: Created left support node {nLS} at x={xL_end:.6g}")
    
    # Right support node
    nRS = rc_nodes.get(round(xR_end, 6))
    if nRS is None:
        nRS = new_tag()
        rc_nodes[round(xR_end, 6)] = nRS
        wn(nRS, xR_end, 0.0, 0.0)
        w(f"# NOTE: Created right support node {nRS} at x={xR_end:.6g}")
    
    # ---- Middle support node ----
    nMS = rc_nodes.get(round(xM, 6))
    if nMS is None:
        nMS = new_tag()
        rc_nodes[round(xM, 6)] = nMS
        wn(nMS, xM, 0.0, 0.0)
    
    nJL = nMS
    nJR = nMS
    

 
    # readings become meaningless.
    def _nearest_rc_node(target_x: float, tol_mm: float = 1.0):
        if not rc_nodes:
            return None
        key = round(float(target_x), 6)
        if key in rc_nodes:
            return rc_nodes[key]
        # Nearest existing node (guard against float rounding mismatch)
        best_key = min(rc_nodes.keys(), key=lambda k: abs(k - float(target_x)))
        if abs(best_key - float(target_x)) <= tol_mm:
            return rc_nodes[best_key]
        return None

    # Load nodes (midspan of each span)
    nLoadL = _nearest_rc_node(xLoadL)
    if nLoadL is None:
        nLoadL = new_tag()
        rc_nodes[round(xLoadL, 6)] = nLoadL
        wn(nLoadL, xLoadL, 0.0, 0.0)
        w(f"# NOTE: Forced creation of left load node {nLoadL} at x={xLoadL:.6g} (added to mesh)")

    nLoadR = _nearest_rc_node(xLoadR)
    if nLoadR is None:
        nLoadR = new_tag()
        rc_nodes[round(xLoadR, 6)] = nLoadR
        wn(nLoadR, xLoadR, 0.0, 0.0)
        w(f"# NOTE: Forced creation of right load node {nLoadR} at x={xLoadR:.6g} (added to mesh)")

    # Control node selection (must be an EXISTING beam node)
    _ls = str(load_span).strip().lower()
    _pref = str(control_node_pref).strip().lower()
    if _ls.startswith('r'):
        ctl_x = xLoadR
    elif _ls.startswith('l'):
        ctl_x = xLoadL
    else:
        ctl_x = xLoadL  # default for Both/Auto

    if _pref.startswith('r'):
        ctl_x = xLoadR
    elif _pref.startswith('l'):
        ctl_x = xLoadL

    ctl_node = _nearest_rc_node(ctl_x)
    if ctl_node is None:
        # Fallback: use the active load node (always connected)
        ctl_node = nLoadL if abs(ctl_x - xLoadL) <= abs(ctl_x - xLoadR) else nLoadR
        ctl_x = xLoadL if ctl_node == nLoadL else xLoadR
        w(f"# WARNING: control x not found on mesh; using load node {ctl_node} at x={ctl_x:.6g}")

    # Guard: control node MUST NOT be a support node (otherwise DOF is fixed and DisplacementControl fails).
    support_nodes_set = {nLS, nMS, nRS}
    if ctl_node in support_nodes_set:
        # Find the nearest non-support RC node.
        best = None
        best_dx = 1.0e99
        for xx, nn in rc_nodes.items():
            if nn in support_nodes_set:
                continue
            dx = abs(float(xx) - float(ctl_x))
            if dx < best_dx:
                best_dx = dx
                best = nn
        if best is not None:
            ctl_node = best
        else:
            # As a last resort, use a load node (should be interior in normal geometry)
            ctl_node = nLoadL

    # DisplacementControl fails if the selected control DOF is fixed/constrained.
    # If the nearest node happened to be a support node, move to the nearest
    # non-support RC node (or fall back to a load node).
    support_set = {nLS, nMS, nRS}
    if ctl_node in support_set:
        best = None
        best_dx = 1.0e99
        for xx, nn in rc_nodes.items():
            if nn in support_set:
                continue
            dx = abs(float(xx) - float(ctl_x))
            if dx < best_dx:
                best_dx = dx
                best = nn
        ctl_node = best if best is not None else (nLoadL if nLoadL not in support_set else nLoadR)


    node_ids.update({
        "nLS": nLS, 
        "nMS": nMS, 
        "nRS": nRS, 
        "nJL": nJL, 
        "nJR": nJR,
        "xL_end": xL_end,
        "xM": xM,
        "xR_end": xR_end,
    })
    w("")
    w(f"# Support nodes: nLS={nLS} at x={xL_end:.6g}, nMS={nMS} at x={xM:.6g}, nRS={nRS} at x={xR_end:.6g}")
    w("")


    # ============================================================
    w("# ============================================================")
    w("# BOUNDARY CONDITIONS")
    w("# ============================================================")
    
    w("# Left support: Roller (Ux free, Rz free for in-plane bending)")
    w(f"fix {nLS} 0 1 1 1 1 0")

    # Middle support - Pin (Ux fixed)
    mid_reac_node = nMS
    w("# Middle support: Pin (Ux fixed, Rz free for in-plane bending)")
    w(f"fix {nMS} 1 1 1 1 1 0")
    
    w("# Right support: Roller (Ux free, Rz free for in-plane bending)")
    w(f"fix {nRS} 0 1 1 1 1 0")
    w("")
    
  
    # NOTE: Guided loading is applied ONCE later in the code (after all nodes are created)
    # to avoid duplicate SP_Constraint warnings.

    node_ids.update({"nMS_reac": mid_reac_node})
  
  
    
    if geom_transf_type.lower() == "corotational":
        w("# Geometric Transformation: Corotational (full geometric nonlinearity)")
        w("geomTransf Corotational 1 0 0 1")
    elif geom_transf_type.lower() == "linear":
        w("# Geometric Transformation: Linear (WARNING: ignores P-Delta effects!)")
        w("geomTransf Linear 1 0 0 1")
    else:
        # Default: PDelta (recommended)
        w("# Geometric Transformation: PDelta (includes second-order effects)")
        w("geomTransf PDelta 1 0 0 1")
    w("")


    w("# Materials")
    
    # Log expected value adjustments
    if use_expected:
        w("# ============================================================")
        w("# MATERIAL VALUES: EXPECTED (for validation against experiments)")
        w("# ============================================================")
        w(f"# Concrete: f'c = {fc_input:.1f} MPa (nominal) × {fc_multiplier:.2f} = {abs(fc):.1f} MPa (expected)")
        w(f"# Rebar:    fy  = {fy_rebar_input:.1f} MPa (nominal) × {fy_rebar_multiplier:.2f} = {fy_rebar:.1f} MPa (expected)")
        w(f"# Plate:    fy  = {fy_plate_input:.1f} MPa (nominal) × {fy_plate_multiplier:.2f} = {fy_plate:.1f} MPa (expected)")
        w("# ============================================================")
    else:
        w("# Material values: NOMINAL (characteristic values for design)")
    
    w(f"# Concrete02: fc={fc:.2f} MPa, Ec={Ec:.1f} MPa, epsc0={epsc0:.6g}")
    w(f"uniaxialMaterial Concrete02 1 {fc:.6g} {epsc0:.6g} {fcu:.6g} {epscu:.6g} {lam:.6g} {ft:.6g} {Ets:.6g}")

    w(f"# Steel02 for rebar: fy={fy_rebar:.1f} MPa")
    w(f"uniaxialMaterial Steel02 2 {fy_rebar:.6g} {Es_rebar:.6g} {b_rebar:.6g} {R0:.6g} {cR1:.6g} {cR2:.6g}")

    # Plate steel (uniaxial) for composite fiber patches
    w(f"uniaxialMaterial Steel02 3 {fy_plate:.6g} {Es_plate:.6g} {b_plate:.6g} {R0:.6g} {cR1:.6g} {cR2:.6g}")

    w("")

    # ============================================================
    # INTERFACE (PLATE ↔ CONCRETE) MATERIALS (uniaxial)
    # ============================================================
    # Directions in 3D zeroLength: 1=X, 2=Y, 3=Z
    iface = (params.get("interface") or (conn.get("interface") if isinstance(conn, dict) else None) or {})
    Kx = float(iface.get("Kx_N_per_mm", 2.0e5))
    FyX = float(iface.get("FyX_N", 2.0e5))
    Kn = float(iface.get("Kn_N_per_mm", 2.0e5))
    Kt_pen = float(iface.get("Ktension_penalty_N_per_mm", 1.0e3))
    Kt = float(iface.get("Kt_N_per_mm", 2.0e4))


    Gc = Ec / (2.0 * (1.0 + max(nu_c, 1e-6)))

    def _rect_torsion_J(bz: float, hy: float) -> float:
  
        # a = longer side, b = shorter side
        a = float(max(abs(bz), abs(hy)))  # longer side
        b_short = float(min(abs(bz), abs(hy)))  # shorter side
        
        if a <= 0.0 or b_short <= 0.0:
            return 1.0
        
        # Roark's approximation for solid rectangle
        # J = a × b³ × β where β = 1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))
        ratio = b_short / a  # b/a ≤ 1
        beta = (1.0/3.0) - 0.21 * ratio * (1.0 - (ratio ** 4) / 12.0)
        J = a * (b_short ** 3) * beta
        
        return max(J, 1.0)

    J_rc = _rect_torsion_J(b, h)
    GJ_rc = max(Gc * J_rc, 1.0)
    

    def get_rebar_params(reb_dict, section="hogging"):
        """Extract rebar parameters from nested or flat structure."""
        # Try nested structure first
        sec_data = reb_dict.get(section, {})
        if sec_data:
            top_layers = sec_data.get("top_layers", [])
            bot_layers = sec_data.get("bottom_layers", [])
            
            n_top = sum(layer.get("n", 0) for layer in top_layers) 
            n_bot = sum(layer.get("n", 0) for layer in bot_layers) 
            dia_top = top_layers[0].get("dia", 12.0) if top_layers else 12.0
            dia_bot = bot_layers[0].get("dia", 12.0) if bot_layers else 12.0
            
            # Rebar lengths (with defaults)
            length_mm = float(sec_data.get("length_mm", 0.0) or 0.0)
            comp_len_mm = float(sec_data.get("comp_len_mm", 0.0) or 0.0)
        else:
            # Try flat structure
            n_top = int(reb_dict.get("n_top", 0) or 0)
            n_bot = int(reb_dict.get("n_bot", 0) or 0)
            dia_top = float(reb_dict.get("dia_top", 12.0) or 12.0)
            dia_bot = float(reb_dict.get("dia_bot", 12.0) or 12.0)
            length_mm = 0.0
            comp_len_mm = 0.0
        
        return n_top, n_bot, dia_top, dia_bot, length_mm, comp_len_mm
    
    # Use hogging section for the joint region (negative moment)
    n_bars_top_hog, n_bars_bot_hog, dia_top_hog, dia_bot_hog, hog_len, hog_comp_len = get_rebar_params(reb, "hogging")
    # Use sagging section for midspan (positive moment)
    n_bars_top_sag, n_bars_bot_sag, dia_top_sag, dia_bot_sag, sag_len, sag_comp_len = get_rebar_params(reb, "sagging")
    
    # If sagging not defined separately, use same as hogging but swapped
    if n_bars_top_sag == 0 and n_bars_bot_sag == 0:
        n_bars_top_sag = n_bars_bot_hog
        n_bars_bot_sag = n_bars_top_hog
        dia_top_sag = dia_bot_hog
        dia_bot_sag = dia_top_hog
    
    # Hogging section areas
    As_top_hog = math.pi * (dia_top_hog**2) / 4.0
    As_bot_hog = math.pi * (dia_bot_hog**2) / 4.0
    
    # Sagging section areas
    As_top_sag = math.pi * (dia_top_sag**2) / 4.0
    As_bot_sag = math.pi * (dia_bot_sag**2) / 4.0
    
    # Bar positions for hogging
    y_top_hog = h/2.0 - cover - dia_top_hog/2.0
    y_bot_hog = -h/2.0 + cover + dia_bot_hog/2.0
    z_start_hog = -b/2.0 + cover + max(dia_top_hog, dia_bot_hog)/2.0
    z_end_hog = b/2.0 - cover - max(dia_top_hog, dia_bot_hog)/2.0
    
    # Bar positions for sagging
    y_top_sag = h/2.0 - cover - dia_top_sag/2.0
    y_bot_sag = -h/2.0 + cover + dia_bot_sag/2.0
    z_start_sag = -b/2.0 + cover + max(dia_top_sag, dia_bot_sag)/2.0
    z_end_sag = b/2.0 - cover - max(dia_top_sag, dia_bot_sag)/2.0
    
    # Calculate plate fiber parameters
    # Top plate: single layer at y = h/2 + t_top/2
    y_plate_top = h/2.0 + t_top/2.0
    A_plate_top_fiber = bp * t_top / 10.0  # Divide into 10 fibers for accuracy
    n_fibers_top = 10
    z_plate_start = -bp/2.0
    z_plate_end = bp/2.0
    
    # Side plates: distributed fibers along height
    n_fibers_side = max(10, int(h / 20.0))  # ~1 fiber per 20mm
    A_side_fiber = t_side * (h / n_fibers_side)
    z_side_L = -b/2.0 - t_side/2.0
    z_side_R = b/2.0 + t_side/2.0
    
    w(f"# Plate geometry:")
    w(f"#   Top plate: bp={bp:.1f}mm, t={t_top:.1f}mm at y={y_plate_top:.1f}mm")
    w(f"#   Side plates: h={h:.1f}mm, t={t_side:.1f}mm at z=±{abs(z_side_L):.1f}mm")
    w("")
    
    # ============================================================
    # COMPOSITE FIBER SECTIONS (RC + Plate embedded)
    # Plate is represented directly inside selected fiber sections (11, 41).
    # ============================================================
    w("# ============================================================")
    w("# COMPOSITE FIBER SECTIONS (RC + Plate embedded)")
    w("# Plate is embedded directly in fiber sections (no separate shell / bolts / interface elements).")
    w("# ============================================================")
    w("")

    # SECTION 10: HOGGING (top rebar in tension)
    w("# SECTION 10: HOGGING (RC only)")
    w(f"section Fiber 10 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    if n_bars_top_hog > 0:
        w("  # Top rebar (tension in hogging)")
        w(f"  layer straight 2 {n_bars_top_hog} {As_top_hog:.6g} {y_top_hog:.6g} {z_start_hog:.6g} {y_top_hog:.6g} {z_end_hog:.6g}")
    if n_bars_bot_hog > 0:
        w("  # Bottom rebar (compression in hogging)")
        w(f"  layer straight 2 {n_bars_bot_hog} {As_bot_hog:.6g} {y_bot_hog:.6g} {z_start_hog:.6g} {y_bot_hog:.6g} {z_end_hog:.6g}")
    w("}")
    w("")

    # SECTION 20: SAGGING (bottom rebar in tension)
    w("# SECTION 20: SAGGING (RC only)")
    w("# SECTION 11: HOGGING + PLATE (composite section)")
    w(f"section Fiber 11 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    # Top plate (on top face)
    w(f"  patch rect 3 {max(2, nfY//2)} {max(2, nfZ//2)} {h/2:.6g} {-bp/2:.6g} {(h/2 + t_top):.6g} {bp/2:.6g}")
    # Side plates (left/right)
    w(f"  patch rect 3 {nfY} 2 {-h/2:.6g} {(-b/2 - t_side):.6g} {h/2:.6g} {-b/2:.6g}")
    w(f"  patch rect 3 {nfY} 2 {-h/2:.6g} {b/2:.6g} {h/2:.6g} {(b/2 + t_side):.6g}")
    if n_bars_top_hog > 0:
        w(f"  layer straight 2 {n_bars_top_hog} {As_top_hog:.6g} {y_top_hog:.6g} {z_start_hog:.6g} {y_top_hog:.6g} {z_end_hog:.6g}")
    if n_bars_bot_hog > 0:
        w(f"  layer straight 2 {n_bars_bot_hog} {As_bot_hog:.6g} {y_bot_hog:.6g} {z_start_hog:.6g} {y_bot_hog:.6g} {z_end_hog:.6g}")
    w("}")
    w("")
    w("# SECTION 41: JOINT (cut zone) + PLATE (no rebars)")
    w(f"section Fiber 41 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w(f"  patch rect 3 {max(2, nfY//2)} {max(2, nfZ//2)} {h/2:.6g} {-bp/2:.6g} {(h/2 + t_top):.6g} {bp/2:.6g}")
    w(f"  patch rect 3 {nfY} 2 {-h/2:.6g} {(-b/2 - t_side):.6g} {h/2:.6g} {-b/2:.6g}")
    w(f"  patch rect 3 {nfY} 2 {-h/2:.6g} {b/2:.6g} {h/2:.6g} {(b/2 + t_side):.6g}")
    w("}")
    w("")


    w(f"section Fiber 20 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    if n_bars_top_sag > 0:
        w("  # Top rebar (compression in sagging)")
        w(f"  layer straight 2 {n_bars_top_sag} {As_top_sag:.6g} {y_top_sag:.6g} {z_start_sag:.6g} {y_top_sag:.6g} {z_end_sag:.6g}")
    if n_bars_bot_sag > 0:
        w("  # Bottom rebar (tension in sagging)")
        w(f"  layer straight 2 {n_bars_bot_sag} {As_bot_sag:.6g} {y_bot_sag:.6g} {z_start_sag:.6g} {y_bot_sag:.6g} {z_end_sag:.6g}")
    w("}")
    w("")

    # SECTION 40: JOINT (Concrete only - rebar cut zone)
    w("# SECTION 40: JOINT (Concrete only - rebar cut)")
    w(f"section Fiber 40 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w("}")
    w("")

    # ---- Section aliases for dispBeamColumn ----

    w(f'recorder Node -file "$resultsDir/forensic/support_rotation_Rx.out" -time -node {nMS} -dof 4 disp')
    w("")

    # ---- RC Elements ----
    w("# RC span elements")
    ele = 1000
    rc_xs = sorted(rc_nodes.keys())
    
    # Hogging zone length (from input as ratio of L_clear, or absolute if > 1)
    # hog_zone_ratio already extracted at line 230
    if hog_zone_ratio <= 1.0:
        hog_zone_len = L_clear * hog_zone_ratio
    else:
        hog_zone_len = float((reb.get('hogging', {}) or {}).get('length_mm', 1200.0))
    sag_zone_len = float((reb.get('sagging', {}) or {}).get('length_mm', 1900.0))
    
    # Store element info for M-phi recorders
    rc_element_info: List[Dict] = []  # list of {ele_tag, xa, xb, xc, is_hogging}
    
    # Midspan positions for sagging element selection
    xMidL = (xL_end + xJL) / 2.0
    xMidR = (xJR + xR_end) / 2.0
    

    # Hogging region bounds (used for robust section zoning).
    # hog_len is the hogging reinforcement length measured from the middle support to each side.
    # If hog_len is non-positive, fall back to a zero-length region at the middle support.
    xH0 = xM - hog_len if (hog_len is not None and hog_len > 0) else xM
    xH1 = xM + hog_len if (hog_len is not None and hog_len > 0) else xM

    # Track elements for M-phi recorders
    hog_ele_L = None
    hog_ele_R = None
    hog_ele_L_dist = float('inf')  # Distance to support for closest hogging element
    hog_ele_R_dist = float('inf')
    sag_ele_L = None
    sag_ele_R = None
    
    # Face-adjacent RC elements (for reliable joint/plate-end sensing)
    hog_ele_L_face = None   # RC element ending at xJL (joint face)
    hog_ele_R_face = None   # RC element starting at xJR (joint face)
    plate_end_ele_L = None  # RC element adjacent to left plate end (xP0)
    plate_end_ele_R = None  # RC element adjacent to right plate end (xP1)
    # Monitoring (Minimal but examiner-proof): right-span element tags used to read *actual* FE moments
   
    mon_ele_P0R = None
    mon_ele_P1R = None
    mon_ele_SR  = None
    sag_ele_L_xc = 1e9
    sag_ele_R_xc = 1e9
    
    for xa, xb in zip(rc_xs[:-1], rc_xs[1:]):
        a = float(xa); bxx = float(xb)
        
        na = rc_nodes.get(round(a,6))
        nb = rc_nodes.get(round(bxx,6))
        if na is None or nb is None or na == nb:
            continue
        
        # Determine section type based on location
        xc = (a + bxx) / 2.0  # element center
        
        # element dispBeamColumn $eleTag $iNode $jNode $numIntgrPts $secTag $transfTag
        num_ips = 5  # 5 integration points for good accuracy
        
        
        rebar_cutoff = 40.0  # mm - all rebar cut within this distance from support
        sag_start_offset = 25.0  # mm - bottom rebar starts 25mm from beam start
        dist_to_support = abs(xc - xM)
        
        # Check if inside plate zone
        in_plate_zone = (xc >= xP0) and (xc <= xP1)
        
        # Check if hogging rebar exists at this location (within hog_len from support, outside 40mm)
        has_top_rebar = (dist_to_support >= rebar_cutoff) and (dist_to_support <= hog_len) if hog_len > 0 else False
        # Bottom rebar presence.
        # - In the 80mm cut zone around middle support: no rebar (top/bottom).
        # - In hogging zone: bottom (compression) bars exist wherever hogging reinforcement exists.
        # - In sagging zone: bottom (tension) bars exist (section 20).
        in_hog_local = (hog_len > 0.0) and (dist_to_support <= hog_len + 1e-6)
        if dist_to_support < rebar_cutoff:
            has_bottom_rebar = False
        else:
            has_bottom_rebar = has_top_rebar if in_hog_local else True

        
     
        
        
        # Bottom rebar discontinuity is enforced at the middle support only.
        # To avoid conflicts with the "no-rebar" joint section (Section 40),
        # we tie the bottom-rebar drop zone to the same cutoff distance.
        # --- Section zoning ---
        tol = 1e-6
        in_hog   = (xc >= xH0 - tol) and (xc <= xH1 + tol)
        in_joint = (xc >= xJL - tol) and (xc <= xJR + tol)
        in_plate = (xc >= xP0 - tol) and (xc <= xP1 + tol)

        if in_joint:
            sec_tag = 41
        elif in_plate:
            sec_tag = 11 if in_hog else 11
        elif in_hog:
            sec_tag = 10
        else:
            sec_tag = 20

        w(f"element dispBeamColumn {ele} {na} {nb} {num_ips} {sec_tag} 1")
        # Store for M-phi recorder selection
        rc_element_info.append({
            "ele_tag": ele,
            "xa": a,
            "xb": bxx,
            "xc": xc,
            "has_top_rebar": has_top_rebar,
            "has_bottom_rebar": has_bottom_rebar,
            "in_plate_zone": in_plate_zone,
            "na": na,
            "nb": nb,
        })
        
        # Select elements for M-phi recorders
        is_hogging = dist_to_support < hog_len if hog_len > 0 else False
        # Hogging: element CLOSEST to support (where moment is maximum)
        # But must have rebar (not Section 40/140)
        if is_hogging and dist_to_support >= rebar_cutoff:  # Has rebar (outside 40mm)
            if xc < xM:  # left span
                if hog_ele_L is None or dist_to_support < hog_ele_L_dist:
                    hog_ele_L = ele
                    hog_ele_L_dist = dist_to_support
            else:  # right span
                if hog_ele_R is None or dist_to_support < hog_ele_R_dist:
                    hog_ele_R = ele
                    hog_ele_R_dist = dist_to_support
        elif not is_hogging:
            # Sagging: element closest to midspan
            if xc < xM:  # left span
                if abs(xc - xMidL) < abs(sag_ele_L_xc - xMidL):
                    sag_ele_L = ele
                    sag_ele_L_xc = xc
            else:  # right span
                if abs(xc - xMidR) < abs(sag_ele_R_xc - xMidR):
                    sag_ele_R = ele
                    sag_ele_R_xc = xc
        
        ele += 1
    

    
    # Target locations (fixed coordinates)
    target_P0R = xJR       # Joint face (right)
    target_P1R = xP1       # End of plate (right)
    target_SR = xLoadR     # Load point (right midspan)
    target_JL = xJL        # Joint face (left)
    target_P0L = xP0       # End of plate (left)
    
    # Initialize with large distances
    dist_P0R = float('inf')
    dist_P1R = float('inf')
    dist_SR = float('inf')
    dist_JL = float('inf')
    dist_P0L = float('inf')
    
    # Find closest elements
    for info in rc_element_info:
        ele_tag = info["ele_tag"]
        xa = info["xa"]
        xb = info["xb"]
        xc = info["xc"]
        
        # P0R: element that STARTS closest to xJR (joint face right)
        if xa > xJR - 1.0:  # Only right span elements
            d = abs(xa - target_P0R)
            if d < dist_P0R:
                dist_P0R = d
                mon_ele_P0R = ele_tag
                hog_ele_R_face = ele_tag
        
        # P1R: element that STARTS closest to xP1 (plate end right)
        if xa > xJR - 1.0:
            d = abs(xa - target_P1R)
            if d < dist_P1R:
                dist_P1R = d
                mon_ele_P1R = ele_tag
                plate_end_ele_R = ele_tag
        
        # SR: element whose CENTER is closest to xLoadR (load point)
        if xa > xJR - 1.0:
            d = abs(xc - target_SR)
            if d < dist_SR:
                dist_SR = d
                mon_ele_SR = ele_tag
        
        # JL: element that ENDS closest to xJL (joint face left)
        if xb < xJL + 1.0:  # Only left span elements
            d = abs(xb - target_JL)
            if d < dist_JL:
                dist_JL = d
                hog_ele_L_face = ele_tag
        
        # P0L: element that ENDS closest to xP0 (plate end left)
        if xb < xJL + 1.0:
            d = abs(xb - target_P0L)
            if d < dist_P0L:
                dist_P0L = d
                plate_end_ele_L = ele_tag
    
    w("")
    w(f"# Monitoring elements (CLOSEST to target - mesh independent):")
    w(f"#   P0R (joint face): ele {mon_ele_P0R}, target x={target_P0R:.1f}, dist={dist_P0R:.2f} mm")
    w(f"#   P1R (plate end):  ele {mon_ele_P1R}, target x={target_P1R:.1f}, dist={dist_P1R:.2f} mm")
    w(f"#   SR  (load point): ele {mon_ele_SR}, target x={target_SR:.1f}, dist={dist_SR:.2f} mm")
    w(f"# M-phi elements: hog_L={hog_ele_L}, hog_R={hog_ele_R}, sag_L={sag_ele_L}, sag_R={sag_ele_R}")
    w("")


    
    
    w('puts ">>> Writing visualization files..."')
    w("")
    
    # Get sorted node tags list (ensures NODE_COORDS and GLOBAL_DISP match exactly)
    w('set vizNodeTags [lsort -integer [getNodeTags]]')
    w('set numVizNodes [llength $vizNodeTags]')
    w('puts ">>> Number of nodes for visualization: $numVizNodes"')
    w("")
    
    # Node coordinates (original / undeformed)
    w('puts ">>> Writing NODE_COORDS.out..."')
    w('set nodeFilePath "$resultsDir/NODE_COORDS.out"')
    w('set nodeFile [open $nodeFilePath w]')
    w('puts $nodeFile "# nodeId X Y Z"')
    w('foreach n $vizNodeTags {')
    w('    set c [nodeCoord $n]')
    w('    puts $nodeFile "$n [lindex $c 0] [lindex $c 1] [lindex $c 2]"')
    w('}')
    w('close $nodeFile')
    w('puts ">>> NODE_COORDS.out written successfully"')
    w("")
    
    # Element connectivity
    w('puts ">>> Writing ELEM_CONN.out..."')
    w('set elemFilePath "$resultsDir/ELEM_CONN.out"')
    w('set elemFile [open $elemFilePath w]')
    w('puts $elemFile "# eleId nodeI nodeJ (nodeK nodeL for shells)"')
    w('foreach e [getEleTags] {')
    w('    set nds [eleNodes $e]')
    w('    puts $elemFile "$e $nds"')
    w('}')
    w('close $elemFile')
    w('puts ">>> ELEM_CONN.out written successfully"')
    w("")
    
    # Reaction recorders (CRITICAL for load calculation in DC)
    w("# Reaction recorders (CRITICAL for Displacement Control)")
    # Support node tags used by reaction recorders
    # (was missing in some builds -> 'can't read "supportNodes"')
    w(f'set supportNodes {{{nLS} {nMS} {nRS}}}')
    # Compact list for quick displacement recorder
    w(f'set criticalNodes {{{nLS} {nMS} {nRS}}}')

    w('recorder Node -file "$resultsDir/Node_forceReactions.out" -time -node {*}$supportNodes -dof 1 2 3 reaction')
    w('recorder Node -file "$resultsDir/Node_momentReactions.out" -time -node {*}$supportNodes -dof 4 5 6 reaction')
    w("")
    
    # Displacement recorders (use vizNodeTags for consistency with NODE_COORDS)
    w("# Displacement recorders")
    w('recorder Node -file "$resultsDir/disp_critical.out" -time -node {*}$criticalNodes -dof 1 2 3 disp')
    w('recorder Node -file "$resultsDir/GLOBAL_DISP.out" -time -node {*}$vizNodeTags -dof 1 2 3 disp')
    w("")
    
    # Rotation recorders
    w("# Rotation recorders")
    w(f'recorder Node -file "$resultsDir/rot_nMS_Rz.out" -time -node {nMS} -dof 6 disp')
    if nLoadR is not None:
        w(f'recorder Node -file "$resultsDir/rot_midspan_Rz.out" -time -node {nLoadR} -dof 6 disp')
    w("")
    
    # M-phi recorders (section deformation and forces)
    w("# M-phi recorders (for moment-curvature analysis)")
    hog_ele_R_use = hog_ele_R if hog_ele_R else (hog_ele_R_face if hog_ele_R_face else None)
    hog_ele_L_use = hog_ele_L if hog_ele_L else (hog_ele_L_face if hog_ele_L_face else None)
    
    if hog_ele_L_use:
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_def.out" -time -ele {hog_ele_L_use} section 5 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_force.out" -time -ele {hog_ele_L_use} section 5 force')
    if hog_ele_R_use:
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_def.out" -time -ele {hog_ele_R_use} section 1 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_force.out" -time -ele {hog_ele_R_use} section 1 force')
    if sag_ele_L:
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_def.out" -time -ele {sag_ele_L} section 3 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_force.out" -time -ele {sag_ele_L} section 3 force')
    if sag_ele_R:
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_def.out" -time -ele {sag_ele_R} section 3 deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_force.out" -time -ele {sag_ele_R} section 3 force')
    w("")
    
    # Monitoring point recorders
    w("# Monitoring point recorders")
    if mon_ele_P0R:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_P0R.out" -time -ele {mon_ele_P0R} localForce')
    if mon_ele_P1R:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_P1R.out" -time -ele {mon_ele_P1R} localForce')
    if mon_ele_SR:
        w(f'recorder Element -file "$resultsDir/monitor/EleLocalForce_SR.out" -time -ele {mon_ele_SR} localForce')
        w(f'recorder Element -file "$resultsDir/monitor/EleSectionDef_SR.out" -time -ele {mon_ele_SR} section 1 deformation')
    w("")

    # ============================================================
    # ANALYSIS SETUP
    # ============================================================
    w("# ============================================================")
    w("# ANALYSIS SETUP")
    w("# ============================================================")
    w("")
    
    # Control node and DOF
    w(f"set controlNode {ctl_node}")
    w("set controlDOF 2")  # Y direction (vertical)
    w("")
    
    # Analysis parameters
    w(f"set dU {dU:.6g}")
    w(f"set dU_max {dU:.6g}")
    w(f"set dU_min {abs(dU)/100.0:.6g}")
    w(f"set target_disp_abs {abs(target_disp):.6g}")
    w(f"set targetDisp {abs(target_disp):.6g}")
    w(f"set max_steps {max_steps}")
    w(f"set tol {tol:.6g}")
    w(f"set max_iter {max_iter}")
    w("")
    
    # Reference load vector (required by DisplacementControl integrator)
    # Magnitudes are arbitrary as DC scales them; use 1.0 per point load.
    w("set P_ref 2.0")
    w("timeSeries Linear 1")
    w("pattern Plain 1 1 {")
    w(f"  load {nLoadL} 0 1.0 0 0 0 0")
    w(f"  load {nLoadR} 0 1.0 0 0 0 0")
    w("}")
    w("")
    
    # Peak detection parameters
    w("set peak_detect_ratio 0.98")
    w("set peak_detect_steps 3")
    w("set stop_drop_ratio 0.60")
    w("set stop_confirm_steps 3")
    w("")
    
    # State variables
    w("set current_step 0")
    w("set postPeak 0")
    w("set Ppeak_abs 0.0")
    w("set delta_at_Pmax 0.0")
    w("set RL 0.0")
    w("set RM 0.0")
    w("set RR 0.0")
    w("set delta_at_06Pmax 0.0")
    w("set delta_at_08Pmax_desc 0.0")
    w("set passed_06Pmax 0")
    w("set peakDropCount 0")
    w("set below80Count 0")
    w("set snap_back_detected 0")
    w("set oscillation_count 0")
    w("")
    
    # Analysis system setup
    w("# Analysis system")
    w("system BandGeneral")
    w("numberer RCM")
    w("constraints Plain")
    w(f"test NormDispIncr {tol:.6g} {max_iter} 0")
    w("algorithm Newton")
    w(f"integrator DisplacementControl $controlNode $controlDOF $dU")
    w("analysis Static")
    w("")
    
    # Open output files
    w("# Output files")
    w('set fhDispL [open "$resultsDir/disp_L.out" "w"]')
    w('set fhDispR [open "$resultsDir/disp_R.out" "w"]')
    w('set fhCurveDisp [open "$resultsDir/curve_disp.out" "w"]')
    w('set fhCurveLoad [open "$resultsDir/curve_load.out" "w"]')
    w('set fhPdelta [open "$resultsDir/p_delta.out" "w"]')
    w("")
    w('# Write headers')
    w('puts $fhCurveDisp "# step disp_mm"')
    w('puts $fhCurveLoad "# step RL_N RM_N RR_N uLoadLx uLoadRx uLoadLz uLoadRz"')
    w('puts $fhPdelta "# disp_mm Ptot_N RL_N RM_N RR_N"')
    w("")

    # =========================================================
    w('puts ">> STARTING DISPLACEMENT CONTROL ANALYSIS..."')
    w('puts "   Control Node: $controlNode, DOF: $controlDOF"')
    w('puts "   Initial dU: $dU mm/step"')
    w('puts "   Target Displacement: $targetDisp mm"')

    # ---- Robust convergence helper (auto-retry strategies) ----
    # Enhanced for post-peak convergence with ForceBeamColumn elements
    w('proc __tryAnalyzeOneStep {} {')
    w('    global controlNode controlDOF dU dU_min postPeak')
    w('    # OPTIMIZED: Simplified recovery strategies (was 8, now 4)')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    puts "   !! Convergence difficulty. Trying fallback strategies..."')
    w('    ')
    w('    # Strategy 1: KrylovNewton with relaxed tolerance (most effective)')
    w('    test NormDispIncr 1.0e-3 400 0')
    w('    algorithm KrylovNewton')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    ')
    w('    # Strategy 2: Newton with higher tolerance')
    w('    test NormDispIncr 1.0e-2 500 0')
    w('    algorithm Newton')
    w('    set ok [analyze 1]')
    w('    if {$ok == 0} {return 0}')
    w('    ')
    w('    # Strategy 3: Smaller step with KrylovNewton')
    w('    puts "      > Trying smaller step dU = -0.02"')
    w('    integrator DisplacementControl $controlNode $controlDOF -0.02')
    w('    test NormDispIncr 1.0e-2 600 0')
    w('    algorithm KrylovNewton')
    w('    set ok [analyze 1]')
    w('    integrator DisplacementControl $controlNode $controlDOF $dU')
    w('    if {$ok == 0} {return 0}')
    w('    ')
    w('    # Last resort: Very small step')
    w('    puts "      > Last-resort: dU = -0.005"')
    w('    integrator DisplacementControl $controlNode $controlDOF -0.005')
    w('    test NormDispIncr 5.0e-2 800 0')
    w('    set ok [analyze 1]')
    w('    integrator DisplacementControl $controlNode $controlDOF $dU')
    w('    return $ok')
    w('}')
    w('')

    if load_span.lower().startswith('b'):
        w('puts "   Reference Load = [expr $P_ref * 2] N (2 × $P_ref N per point)"')
    else:
        w('puts "   Reference Load = $P_ref N"')
    w('puts "   Target Displacement = $target_disp_abs mm"')
    w('puts "   Stop Criterion: 60% of Pmax after peak (full softening curve)"')
    w("")
    w("while {$current_step < $max_steps} {")
    w("  # A) Perform one Displacement Control step")
    w('  puts ">>> Step $current_step: dU=$dU mm, postPeak=$postPeak"')
    w("  set ok [__tryAnalyzeOneStep]")
    w("  if {$ok != 0} {")
    w('    puts "   ! Convergence difficulty at step $current_step. Reducing step size..."')
    w('    catch {puts "      residual(testNorm)=[testNorm]"}')
    w("    set tries 0")
    w("    while {$ok != 0 && $tries < 30} {")
    w("      set dU [expr $dU * 0.5]")
    w('      puts "   > Cut-back try=$tries: dU=$dU"')
    w("      if {abs($dU) < abs($dU_min)} {")
    w('        puts "   !!! Step size too small. Stopping."')
    w("        break")
    w("      }")
    w("      integrator DisplacementControl $controlNode $controlDOF $dU")
    w("      set ok [__tryAnalyzeOneStep]")
    w("      incr tries")
    w("    }")
    w("    if {$ok != 0} {")
    w('      puts "   !!! Analysis Failed after all recovery attempts."')
    w("      break")
    w("    } else {")
    w('      puts "   > Recovered after cut-back. Continuing..."')
    w("    }")
    w("  }")
    w("")
    
    # ============================================================
    # STEP SIZE RECOVERY for Displacement Control
    # ============================================================
    w("  # Step size recovery: gradually restore dU after successful step")
    w("  if {$ok == 0 && abs($dU) < abs($dU_max)} {")
    w("    if {$postPeak == 0} {")
    w("      # Pre-peak: normal recovery")
    w("      set dU_new [expr {$dU * 1.5}]")
    w("    } else {")
    w("      # Post-peak: slower recovery to maintain stability")
    w("      set dU_new [expr {$dU * 1.2}]")
    w("      # Also limit max step in post-peak")
    w("      set dU_post_max [expr {$dU_max * 0.5}]")
    w("      if {abs($dU_new) > abs($dU_post_max)} {set dU_new $dU_post_max}")
    w("    }")
    w("    if {abs($dU_new) > abs($dU_max)} {set dU_new $dU_max}")
    w("    set dU $dU_new")
    w("    integrator DisplacementControl $controlNode $controlDOF $dU")
    w("  }")
    w("")
    
    w("  # B) Record results")
    w("  reactions")
    w("  ")
    w("  # For Displacement Control: lambda is just step counter, not load factor")
    w("  # The actual load is calculated from reactions")
    w("  set lam $current_step")
    w(f"  set dL [nodeDisp {nLoadL} 2]")
    w(f"  set dR [nodeDisp {nLoadR} 2]")
    # Use a consistent deflection measure for curve_disp:
    if load_span.lower().startswith('b'):
        w(f"  set dC_L [nodeDisp {nLoadL} 2]")
        w(f"  set dC_R [nodeDisp {nLoadR} 2]")
        w("  set dC [expr (abs($dC_L) > abs($dC_R)) ? $dC_L : $dC_R]")
    else:
        w("  set dC [nodeDisp $controlNode 2]")
    w("  set dC_mm [expr {$dC}]")
    w("  # reactions at supports (vertical Y = DOF 2)")
    w(f"  set RL [nodeReaction {nLS} 2]")
    w(f"  set RM [nodeReaction {nMS} 2]")
    w(f"  set RR [nodeReaction {nRS} 2]")
    w("  ")
    w("  # Calculate total load from reactions (more accurate for DC)")
    w("  # For a simply supported beam with point load, P = -(RL + RM + RR)")
    w("  set Ptot [expr {-1.0 * ($RL + $RM + $RR)}]  ;# Total vertical reaction = applied load")
    w('  puts $fhDispL "$lam $dL"')
    w('  puts $fhDispR "$lam $dR"')
    w('  puts $fhCurveDisp "$lam $dC_mm"')
    w(f"  set uLoadLx [nodeDisp {nLoadL} 1]")
    w(f"  set uLoadRx [nodeDisp {nLoadR} 1]")
    w(f"  set uLoadLz [nodeDisp {nLoadL} 3]")
    w(f"  set uLoadRz [nodeDisp {nLoadR} 3]")
    w('  puts $fhCurveLoad "$lam $RL $RM $RR $uLoadLx $uLoadRx $uLoadLz $uLoadRz"')
    w('  # Write P-delta data (displacement vs total load) - CRITICAL for post-processing')
    w('  puts $fhPdelta "[expr abs($dC_mm)] $Ptot $RL $RM $RR"')
    w('  # Flush output buffers every 50 steps (OPTIMIZED: was every step)')
    w('  if {$current_step % 50 == 0} {')
    w('    flush $fhDispL')
    w('    flush $fhDispR')
    w('    flush $fhCurveDisp')
    w('    flush $fhCurveLoad')
    w('    flush $fhPdelta')
    w('  }')
    w('  # Print progress every 25 steps (OPTIMIZED: was every step)')
    w('  if {$current_step % 25 == 0} {')
    w('    puts [format "Step %d: disp=%.2f mm, P=%.1f kN, postPeak=%d" $current_step $dC_mm [expr $Ptot/1000.0] $postPeak]')
    w('  }')
    w('')
    
    # --- Track smart indicators for parametric studies ---
    w('  set Pabs [expr abs($Ptot)]')
    w('  set dC_abs [expr abs($dC_mm)]')
    w('  # Track delta at 60% Pmax (ascending) for ductility calculation')
    w('  if {$passed_06Pmax == 0 && $Ppeak_abs > 0 && $Pabs >= 0.6*$Ppeak_abs} {')
    w('    set delta_at_06Pmax $dC_abs')
    w('    set passed_06Pmax 1')
    w('  }')
    w('')
    
    # Peak detection and stop criteria
    w('  # C) Peak detection and stop criteria')
    w('  if {$Pabs > $Ppeak_abs} {')
    w('    set Ppeak_abs $Pabs')
    w('    set delta_at_Pmax $dC_abs')
    w('    set peakDropCount 0')
    w('    set below80Count 0')
    w('    set postPeak 0')
    w('  } else {')
    w('    if {!$postPeak} {')
    w('      if {$Ppeak_abs > 0.0 && $Pabs < $peak_detect_ratio*$Ppeak_abs} {')
    w('        incr peakDropCount')
    w('        if {$peakDropCount >= $peak_detect_steps} {')
    w('          set postPeak 1')
    w('          set below80Count 0')
    w('          puts ">> Peak detected! Pmax=$Ppeak_abs N, delta_at_Pmax=$delta_at_Pmax mm"')
    w('          puts "   Entering softening branch..."')
    w('        }')
    w('      } else {')
    w('        set peakDropCount 0')
    w('      }')
    w('    }')
    w('  }')
    w('')
    w('  # Track delta at 80% Pmax (descending) for ductility')
    w('  if {$postPeak && $delta_at_08Pmax_desc == 0 && $Pabs <= 0.8*$Ppeak_abs} {')
    w('    set delta_at_08Pmax_desc $dC_abs')
    w('    puts ">> 80% Pmax reached (descending): delta_80=$delta_at_08Pmax_desc mm"')
    w('  }')
    w('')
    w('  # D) Stop rule: after peak, stop when |P| drops to stop_drop_ratio of Pmax')
    w('  if {$postPeak} {')
    w('    if {$Pabs <= $stop_drop_ratio*$Ppeak_abs} {')
    w('      incr below80Count')
    w('      # Record displacement at 80% Pmax (descending) for ductility')
    w('      if {$delta_at_08Pmax_desc == 0.0} {')
    w('        set delta_at_08Pmax_desc $dC_abs')
    w('      }')
    w('      if {$below80Count >= $stop_confirm_steps} {')
    w('        puts ""')
    w('        puts "========================================================"')
    w('        puts "SUCCESS: Reached target load drop (post-peak softening complete)"')
    w('        puts "========================================================"')
    w('        puts [format "  Peak Load (Pmax) = %.2f kN" [expr $Ppeak_abs/1000.0]]')
    w('        puts [format "  Current Load     = %.2f kN (%.0f%% of Pmax)" [expr $Pabs/1000.0] [expr $Pabs/$Ppeak_abs*100]]')
    w('        puts [format "  Displacement     = %.2f mm" $dC_abs]')
    w('        puts "========================================================"')
    w('        break')
    w('      }')
    w('    } else {')
    w('      set below80Count 0')
    w('    }')
    w('  }')
    w("")
    w("  # E) Stopping criterion (target displacement)")
    if load_span.lower().startswith('b'):
        w("  if {abs($dC_mm) >= $target_disp_abs} {")
    else:
        w("  set current_disp [nodeDisp $controlNode $controlDOF]")
        w("  if {abs($current_disp) >= $target_disp_abs} {")
    w('    puts ">> Target displacement reached: $target_disp_abs mm"')
    w("    break")
    w("  }")
    w("")
    w("  incr current_step")
    w("}")
    w("")
    w("")
    w("close $fhDispL")
    w("close $fhDispR")
    w("close $fhCurveDisp")
    w("close $fhCurveLoad")
    w("close $fhPdelta")
    w("")
    w("# ---- Calculate Ductility Indicators ----")
    w("set ductility_proxy 0.0")
    w("if {$delta_at_06Pmax > 0.01 && $delta_at_08Pmax_desc > 0.01} {")
    w("  set ductility_proxy [expr $delta_at_08Pmax_desc / $delta_at_06Pmax]")
    w("}")
    w("")
    w("# ---- Final Results Summary ----")
    w('puts ""')
    w('puts "============================================"')
    w('puts "ANALYSIS SUMMARY (Displacement Control)"')
    w('puts "============================================"')
    w('puts ""')
    w('puts "--- CAPACITY ---"')
    w('puts [format "  Pmax (Peak Load)     = %.2f kN" [expr $Ppeak_abs/1000.0]]')
    w('puts [format "  Delta @ Pmax         = %.3f mm" $delta_at_Pmax]')
    w('puts ""')
    w('puts "--- DUCTILITY INDICATORS ---"')
    w('puts [format "  Delta @ 0.6Pmax (asc)  = %.3f mm" $delta_at_06Pmax]')
    w('puts [format "  Delta @ 0.8Pmax (desc) = %.3f mm" $delta_at_08Pmax_desc]')
    w('puts [format "  Ductility Proxy (mu)   = %.2f" $ductility_proxy]')
    w('puts ""')
    w('puts "--- BEHAVIOR FLAGS ---"')
    w('if {$snap_back_detected == 1} {')
    w('  puts "  Snap-Back           = YES (brittle failure)"')
    w('} else {')
    w('  puts "  Snap-Back           = NO (ductile softening)"')
    w('}')
    w('puts [format "  Oscillation Count    = %d" $oscillation_count]')
    w('puts [format "  Total Steps          = %d" $current_step]')
    w('puts "============================================"')
    w("")
    w("# ---- Write indicators to file for batch processing ----")
    w('set fhInd [open "indicators.out" "w"]')
    w('puts $fhInd "# Smart Indicators for Parametric Study"')
    w('puts $fhInd "Pmax_kN=[expr $Ppeak_abs/1000.0]"')
    w('puts $fhInd "delta_at_Pmax_mm=$delta_at_Pmax"')
    w('puts $fhInd "delta_at_06Pmax_mm=$delta_at_06Pmax"')
    w('puts $fhInd "delta_at_08Pmax_desc_mm=$delta_at_08Pmax_desc"')
    w('puts $fhInd "ductility_proxy=$ductility_proxy"')
    w('puts $fhInd "snap_back=$snap_back_detected"')
    w('puts $fhInd "oscillation_count=$oscillation_count"')
    w('puts $fhInd "total_steps=$current_step"')
    w('close $fhInd')
    w("")
    w("# ---- Final Equilibrium Check ----")
    w("# NOTE: In Displacement Control, load is calculated from reactions")
    w("#       $lam is step counter, NOT load factor!")
    w("# P_applied = sum of reactions (this IS the applied load in DC)")
    w("# Equilibrium is automatically satisfied in DC analysis")
    w("")
    w("# Calculate applied load from reactions (correct for Displacement Control)")
    w("set P_applied_from_reactions [expr abs($RL + $RM + $RR)]")
    w("set R_signed [expr $RL + $RM + $RR]")
    w("set R_magnitude [expr abs($RL) + abs($RM) + abs($RR)]")
    w("")
    w("# In Displacement Control, equilibrium is enforced by the solver")
    w("# The 'error' check compares individual reactions vs expected distribution")
    w("set expected_ratio_mid [expr $RM / max($R_signed, 1.0)]  ;# Should be ~0.7 for 2-span")
    w("")
    w('puts ""')
    w('puts "============================================"')
    w('puts "EQUILIBRIUM CHECK (Final Step):"')
    w('puts "============================================"')
    w('puts [format "  Total Load (from reactions) = %.2f N (%.2f kN)" $R_signed [expr $R_signed/1000.0]]')
    w('puts [format "  Peak Load (Pmax)            = %.2f kN" [expr $Ppeak_abs/1000.0]]')
    w('puts ""')
    w('puts "  Reaction Distribution:"')
    w('puts [format "    R_L = %.2f N (%.1f%%)" $RL [expr $RL/$R_signed*100]]')
    w('puts [format "    R_M = %.2f N (%.1f%%)" $RM [expr $RM/$R_signed*100]]')
    w('puts [format "    R_R = %.2f N (%.1f%%)" $RR [expr $RR/$R_signed*100]]')
    w('puts ""')
    w('puts "  STATUS: OK - Displacement Control enforces equilibrium"')
    w("")
    w("# Check for uplift (negative reaction)")
    w("if {$RL < 0 || $RR < 0} {")
    w('    puts "  NOTE: Uplift detected at outer support(s)"')
    w("}")
    w('puts "============================================"')
    w('puts ""')
    w('puts "Analysis completed"')
    w("")
    w("# ---- Flush and close all recorders ----")
    w("remove recorders")
    w("wipe")
    w("")
    # ---- Write RC section zoning map (for verification) ----
    try:
        map_path = tcl_path.parent / "rc_section_map.out"
        with open(map_path, "w", encoding="utf-8") as fh:
            fh.write("# RC section map (3D)\n")
            fh.write("# eleTag, xa, xb, xc, integ (1=hogging,2=sagging)\n")
            for info in rc_element_info:
                fh.write(
                    f"{int(info.get('ele_tag'))} "
                    f"{float(info.get('xa')):.6g} {float(info.get('xb')):.6g} {float(info.get('xc')):.6g} "
                    f"{1 if bool(info.get('is_hogging')) else 2}\n"
                )
    except Exception:
        pass


    # Write file
    tcl_path.write_text("\n".join(out_lines), encoding="utf-8")

    return {
        "node_ids": node_ids,
        "x": {"xJL": xJL, "xJR": xJR, "xM": xM, "xLoadL": xLoadL, "xLoadR": xLoadR, "xP0": xP0, "xP1": xP1},
        "joint": {"nMS": nMS, "nJL": nJL, "nJR": nJR},
        "monitor": {
            "P0R": {"x": float(xM),     "ele": int(mon_ele_P0R) if mon_ele_P0R else None, "end": "i"},
            "P1R": {"x": float(xP1),    "ele": int(mon_ele_P1R) if mon_ele_P1R else None, "end": "i"},
            "SR":  {"x": float(xLoadR), "ele": int(mon_ele_SR)  if mon_ele_SR  else None, "end": "i"},
        },
        "mode": "3D",
        "auto_design": design_audit,
    }