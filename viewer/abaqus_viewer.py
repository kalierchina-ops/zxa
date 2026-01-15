# -*- coding: utf-8 -*-
"""
Abaqus-Style 3D Viewer for OpenSees Results.
- Clean background (no grid lines)
- Color contours for displacement magnitude (like Abaqus)
- Color bar showing displacement scale
- P-δ curve synchronized with animation
- Animation with play/pause
"""
from __future__ import annotations

from pathlib import Path
import webbrowser
import re
from typing import Dict, List, Tuple
import numpy as np


def load_model_geometry(tcl_path: Path) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int, int]]]:
    """Parse model.tcl to get beam and shell elements."""
    if not tcl_path.exists():
        return [], []
    
    beam_elems = []
    shell_quads = []
    
    beam_re = re.compile(r"^\s*element\s+(?:dispBeamColumn|forceBeamColumn|elasticBeamColumn)\s+(\d+)\s+(\d+)\s+(\d+)", re.IGNORECASE)
    shell_re = re.compile(r"^\s*element\s+ShellMITC4\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", re.IGNORECASE)
    
    for line in tcl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = beam_re.search(line)
        if m:
            ni, nj = int(m.group(2)), int(m.group(3))
            beam_elems.append((ni, nj))
            continue
        
        m = shell_re.search(line)
        if m:
            n1, n2, n3, n4 = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            shell_quads.append((n1, n2, n3, n4))
    
    return beam_elems, shell_quads


def load_nodes_and_displacements(results_dir: Path) -> Tuple[np.ndarray, np.ndarray, Dict[int, int], np.ndarray]:
    """Load node coordinates and displacements."""
    coords_file = results_dir / "NODE_COORDS.out"
    disp_file = results_dir / "GLOBAL_DISP.out"
    
    if not coords_file.exists():
        raise FileNotFoundError(f"Missing NODE_COORDS.out at {coords_file}")
    
    if coords_file.stat().st_size == 0:
        raise ValueError("NODE_COORDS.out is empty!")
    
    # Load nodes
    nodes_arr = np.loadtxt(coords_file, comments='#')
    if nodes_arr.ndim == 1:
        nodes_arr = nodes_arr.reshape(1, -1)
    
    node_ids = nodes_arr[:, 0].astype(int)
    xyz0 = nodes_arr[:, 1:4].astype(float)
    id_to_index = {nid: i for i, nid in enumerate(node_ids.tolist())}
    n_nodes = len(node_ids)
    
    # Check disp file
    if not disp_file.exists() or disp_file.stat().st_size == 0:
        disps = np.zeros((1, n_nodes, 3))
        times = np.array([0.0])
        return xyz0, disps, id_to_index, times
    
    # Load displacements
    try:
        disp_arr = np.loadtxt(disp_file, comments='#')
        if disp_arr.ndim == 1:
            disp_arr = disp_arr.reshape(1, -1)
        
        times = disp_arr[:, 0]
        flat = disp_arr[:, 1:]
        
        n_steps = len(times)
        expected_cols = n_nodes * 3
        if flat.shape[1] < expected_cols:
            pad = np.zeros((n_steps, expected_cols - flat.shape[1]))
            flat = np.hstack([flat, pad])
        
        disps = flat[:, :expected_cols].reshape(n_steps, n_nodes, 3)
    except:
        disps = np.zeros((1, n_nodes, 3))
        times = np.array([0.0])
    
    return xyz0, disps, id_to_index, times


def load_pdelta_curve(results_dir: Path) -> Tuple[List[float], List[float]]:
    """Load P-δ curve from results.
    
    Priority:
    1. p_delta.out (new format: disp_mm Ptot_N RL RM RR) - PREFERRED
    2. curve_load.out + curve_disp.out (legacy: compute Ptot = RL + RM + RR)
    """
    
    # ============================================================
    # PRIORITY 1: Try p_delta.out (new format - direct P and delta)
    # Format: disp_mm Ptot_N RL_N RM_N RR_N
    # ============================================================
    pdelta_file = results_dir / "p_delta.out"
    if pdelta_file.exists() and pdelta_file.stat().st_size > 0:
        try:
            arr = np.loadtxt(pdelta_file, comments='#')
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            
            if arr.shape[1] >= 2:
                delta = arr[:, 0].tolist()  # Already in mm
                Ptot_N = arr[:, 1].tolist()  # Total load in N
                P_kN = [abs(p) / 1000.0 for p in Ptot_N]  # Convert to kN
                delta = [abs(d) for d in delta]
                print(f"[Viewer] Loaded P-delta from p_delta.out: {len(P_kN)} points, Pmax={max(P_kN):.1f} kN")
                return P_kN, delta
        except Exception as e:
            print(f"[Viewer] Warning: Failed to read p_delta.out: {e}")
    
    # ============================================================
    # FALLBACK: Legacy format (curve_load.out + curve_disp.out)
    # curve_load.out: step RL RM RR ...
    # Ptot = -(RL + RM + RR) for downward loading
    # ============================================================
    load_file = None
    for fname in ["curve_load.out", "load.out"]:
        f = results_dir / fname
        if f.exists() and f.stat().st_size > 0:
            load_file = f
            break
    
    disp_file = None
    for fname in ["curve_disp.out", "disp.out"]:
        f = results_dir / fname
        if f.exists() and f.stat().st_size > 0:
            disp_file = f
            break
    
    if not load_file or not disp_file:
        return [], []
    
    try:
        load_arr = np.loadtxt(load_file, comments='#')
        disp_arr = np.loadtxt(disp_file, comments='#')
        
        if load_arr.ndim == 1:
            load_arr = load_arr.reshape(1, -1)
        if disp_arr.ndim == 1:
            disp_arr = disp_arr.reshape(1, -1)
        
        # curve_load.out format: step RL RM RR [uLoadLx uLoadRx uLoadLz uLoadRz]
        # Ptot = -(RL + RM + RR) for downward loading
        if load_arr.shape[1] >= 4:
            RL = load_arr[:, 1]
            RM = load_arr[:, 2]
            RR = load_arr[:, 3]
            Ptot_N = -(RL + RM + RR)  # Total applied load (sign correction)
            P_kN = [abs(p) / 1000.0 for p in Ptot_N.tolist()]
        elif load_arr.shape[1] >= 2:
            # Old format: just use column 1 (but this is likely wrong)
            P_kN = [abs(p) / 1000.0 for p in load_arr[:, 1].tolist()]
        else:
            P_kN = []
        
        delta = disp_arr[:, 1].tolist() if disp_arr.shape[1] > 1 else []
        delta = [abs(d) for d in delta]
        
        print(f"[Viewer] Loaded P-delta from curve_*.out: {len(P_kN)} points")
        if P_kN:
            print(f"         Pmax={max(P_kN):.1f} kN, delta_max={max(delta):.1f} mm")
        
        return P_kN, delta
    except Exception as e:
        print(f"[Viewer] Error loading P-delta: {e}")
        return [], []


def generate_abaqus_viewer(run_dir: str | Path, scale_factor: float = 10.0) -> str:
    """Generate Abaqus-style HTML viewer with P-δ curve."""
    run_dir = Path(run_dir).resolve()  # Get absolute path
    results_dir = run_dir / "results"
    tcl_path = run_dir / "model.tcl"
    
    print(f"[Viewer] Run directory: {run_dir}")
    print(f"[Viewer] Results directory: {results_dir}")
    
    # Check if results directory exists
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    
    # Load data
    xyz0, disps, id_to_index, times = load_nodes_and_displacements(results_dir)
    beam_elems, shell_quads = load_model_geometry(tcl_path)
    P_kN, delta_mm = load_pdelta_curve(results_dir)
    
    n_steps, n_nodes, _ = disps.shape
    
    # Displacement magnitude
    disp_mag = np.linalg.norm(disps, axis=2)
    max_disp_overall = float(np.max(disp_mag)) if np.max(disp_mag) > 0 else 1.0
    
    # Coordinates (swap Y/Z for display)
    x0 = xyz0[:, 0].tolist()
    y0 = xyz0[:, 2].tolist()
    z0 = xyz0[:, 1].tolist()
    
    # Frame data
    frames_data = []
    for step in range(n_steps):
        dx = disps[step, :, 0]
        dy = disps[step, :, 2]
        dz = disps[step, :, 1]
        mag = disp_mag[step, :]
        
        frames_data.append({
            'dx': dx.tolist(),
            'dy': dy.tolist(),
            'dz': dz.tolist(),
            'mag': mag.tolist(),
            'time': float(times[step]),
            'maxMag': float(np.max(mag))
        })
    
    # Beam connectivity
    beam_lines = []
    for ni, nj in beam_elems:
        if ni in id_to_index and nj in id_to_index:
            beam_lines.append([id_to_index[ni], id_to_index[nj]])
    
    # Shell connectivity
    shell_i, shell_j, shell_k = [], [], []
    for n1, n2, n3, n4 in shell_quads:
        if all(n in id_to_index for n in [n1, n2, n3, n4]):
            i1, i2, i3, i4 = id_to_index[n1], id_to_index[n2], id_to_index[n3], id_to_index[n4]
            shell_i.extend([i1, i1])
            shell_j.extend([i2, i3])
            shell_k.extend([i3, i4])
    
    html = f'''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>OpenSees 3D Viewer</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: Arial, sans-serif; background: #1a1a1a; color: #fff; overflow: hidden; }}
        #container {{ display: flex; flex-direction: column; height: 100vh; }}
        #header {{ background: #2a2a2a; padding: 10px 20px; display: flex; align-items: center; justify-content: space-between; }}
        #header h1 {{ font-size: 16px; color: #00bcd4; }}
        #controls {{ display: flex; gap: 15px; align-items: center; }}
        .ctrl {{ display: flex; align-items: center; gap: 6px; }}
        .ctrl label {{ font-size: 12px; color: #888; }}
        button {{ background: #00bcd4; color: #000; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; }}
        button:hover {{ background: #26c6da; }}
        select {{ background: #333; color: #fff; border: 1px solid #555; padding: 6px; border-radius: 4px; }}
        #slider-box {{ background: #222; padding: 10px 20px; }}
        #step-slider {{ width: 100%; }}
        #main {{ display: flex; flex: 1; }}
        #plot3d {{ flex: 1; }}
        #sidebar {{ width: 380px; background: #222; display: flex; flex-direction: column; }}
        #pdelta {{ height: 280px; }}
        #colorbar {{ padding: 15px; background: #2a2a2a; }}
        #colorbar-title {{ font-size: 11px; color: #888; margin-bottom: 8px; }}
        #colorbar-grad {{ height: 20px; background: linear-gradient(to right, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000); border-radius: 3px; }}
        #colorbar-labels {{ display: flex; justify-content: space-between; font-size: 11px; color: #aaa; margin-top: 4px; }}
        #info {{ padding: 15px; }}
        .info-row {{ display: flex; justify-content: space-between; padding: 6px 0; font-size: 13px; border-bottom: 1px solid #333; }}
        .info-label {{ color: #888; }}
        .info-val {{ color: #00bcd4; font-weight: bold; }}
    </style>
</head>
<body>
<div id="container">
    <div id="header">
        <h1>🔬 OpenSees 3D Deformation Viewer</h1>
        <div id="controls">
            <div class="ctrl"><button id="playBtn" onclick="togglePlay()">▶ Play</button></div>
            <div class="ctrl">
                <label>Scale:</label>
                <select id="scaleSelect" onchange="updatePlot()">
                    <option value="1">1x</option><option value="5">5x</option><option value="10" selected>10x</option>
                    <option value="20">20x</option><option value="50">50x</option><option value="100">100x</option>
                </select>
            </div>
            <div class="ctrl">
                <label>Speed:</label>
                <select id="speedSelect"><option value="200">Slow</option><option value="100" selected>Normal</option><option value="50">Fast</option></select>
            </div>
        </div>
    </div>
    <div id="slider-box"><input type="range" id="step-slider" min="0" max="{n_steps-1}" value="0" oninput="goToStep(this.value)"></div>
    <div id="main">
        <div id="plot3d"></div>
        <div id="sidebar">
            <div id="pdelta"></div>
            <div id="colorbar">
                <div id="colorbar-title">Displacement (mm)</div>
                <div id="colorbar-grad"></div>
                <div id="colorbar-labels"><span>0</span><span id="cmax">{max_disp_overall:.2f}</span></div>
            </div>
            <div id="info">
                <div class="info-row"><span class="info-label">Step:</span><span class="info-val" id="vStep">0/{n_steps-1}</span></div>
                <div class="info-row"><span class="info-label">Max Disp:</span><span class="info-val" id="vDisp">0.00 mm</span></div>
                <div class="info-row"><span class="info-label">Load P:</span><span class="info-val" id="vLoad">0.00 kN</span></div>
                <div class="info-row"><span class="info-label">Deflection δ:</span><span class="info-val" id="vDelta">0.00 mm</span></div>
            </div>
        </div>
    </div>
</div>
<script>
const x0={x0};
const y0={y0};
const z0={z0};
const frames={frames_data};
const beams={beam_lines};
const sI={shell_i};
const sJ={shell_j};
const sK={shell_k};
const P_kN={P_kN if P_kN else []};
const delta_mm={delta_mm if delta_mm else []};
const maxD={max_disp_overall};

let step=0, playing=false, timer=null;

const jet=[[0,'#0000ff'],[0.25,'#00ffff'],[0.5,'#00ff00'],[0.75,'#ffff00'],[1,'#ff0000']];

function getColor(v,mx){{
    const t=Math.min(1,v/mx);
    if(t<0.25)return`rgb(0,${{Math.round(t/0.25*255)}},255)`;
    if(t<0.5)return`rgb(0,255,${{Math.round(255-(t-0.25)/0.25*255)}})`;
    if(t<0.75)return`rgb(${{Math.round((t-0.5)/0.25*255)}},255,0)`;
    return`rgb(255,${{Math.round(255-(t-0.75)/0.25*255)}},0)`;
}}

function updatePlot(){{
    const f=frames[step];
    const s=parseFloat(document.getElementById('scaleSelect').value);
    const xD=x0.map((v,i)=>v+f.dx[i]*s);
    const yD=y0.map((v,i)=>v+f.dy[i]*s);
    const zD=z0.map((v,i)=>v+f.dz[i]*s);
    
    let traces=[];
    if(sI.length>0){{
        traces.push({{type:'mesh3d',x:xD,y:yD,z:zD,i:sI,j:sJ,k:sK,intensity:f.mag,colorscale:jet,cmin:0,cmax:maxD,showscale:false,flatshading:true,lighting:{{ambient:0.8}},hovertemplate:'%{{intensity:.2f}} mm<extra></extra>'}});
    }}
    for(const[i,j]of beams){{
        const c=getColor((f.mag[i]+f.mag[j])/2,maxD);
        traces.push({{type:'scatter3d',mode:'lines',x:[xD[i],xD[j]],y:[yD[i],yD[j]],z:[zD[i],zD[j]],line:{{color:c,width:7}},showlegend:false,hoverinfo:'skip'}});
    }}
    
    Plotly.react('plot3d',traces,{{
        scene:{{xaxis:{{visible:false}},yaxis:{{visible:false}},zaxis:{{visible:false}},bgcolor:'#1a1a1a',aspectmode:'data',camera:{{eye:{{x:1.5,y:1.2,z:0.8}}}}}},
        paper_bgcolor:'#1a1a1a',margin:{{l:0,r:0,t:0,b:0}}
    }},{{responsive:true}});
    
    document.getElementById('vStep').textContent=step+'/'+(frames.length-1);
    document.getElementById('vDisp').textContent=f.maxMag.toFixed(2)+' mm';
    document.getElementById('step-slider').value=step;
    
    const idx=Math.min(step,P_kN.length-1,delta_mm.length-1);
    if(P_kN.length>0)document.getElementById('vLoad').textContent=Math.abs(P_kN[idx]).toFixed(2)+' kN';
    if(delta_mm.length>0)document.getElementById('vDelta').textContent=delta_mm[idx].toFixed(2)+' mm';
    
    if(P_kN.length>0)Plotly.restyle('pdelta',{{x:[[delta_mm[idx]]],y:[[Math.abs(P_kN[idx])]]}},1);
}}

function initPD(){{
    if(P_kN.length===0){{document.getElementById('pdelta').innerHTML='<div style="padding:40px;color:#666;text-align:center">No P-δ data</div>';return;}}
    const tr1={{x:delta_mm,y:P_kN.map(p=>Math.abs(p)),type:'scatter',mode:'lines',line:{{color:'#00bcd4',width:2}}}};
    const tr2={{x:[delta_mm[0]],y:[Math.abs(P_kN[0])],type:'scatter',mode:'markers',marker:{{color:'#ff5722',size:12}}}};
    Plotly.newPlot('pdelta',[tr1,tr2],{{
        title:{{text:'Load - Deflection',font:{{size:13,color:'#888'}}}},
        xaxis:{{title:'δ (mm)',color:'#666',gridcolor:'#333',titlefont:{{size:11}}}},
        yaxis:{{title:'P (kN)',color:'#666',gridcolor:'#333',titlefont:{{size:11}}}},
        paper_bgcolor:'#222',plot_bgcolor:'#222',margin:{{l:50,r:20,t:40,b:45}},showlegend:false
    }},{{responsive:true}});
}}

function goToStep(s){{step=parseInt(s);updatePlot();}}
function togglePlay(){{
    playing=!playing;
    document.getElementById('playBtn').textContent=playing?'⏸ Pause':'▶ Play';
    if(playing)timer=setInterval(()=>{{step=(step+1)%frames.length;updatePlot();}},parseInt(document.getElementById('speedSelect').value));
    else clearInterval(timer);
}}

initPD();
updatePlot();
</script>
</body>
</html>'''
    
    output_path = results_dir / "viewer_3d.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"[Viewer] Saved: {output_path}")
    return str(output_path)


def open_viewer(run_dir: str | Path) -> bool:
    """Generate and open the 3D viewer."""
    try:
        html_path = generate_abaqus_viewer(run_dir)
        
        # Convert to absolute path
        abs_path = Path(html_path).resolve()
        
        # Build proper file:// URL
        import platform
        if platform.system() == "Windows":
            # Windows: C:\path\file.html -> file:///C:/path/file.html
            url = abs_path.as_uri()
        else:
            # Linux/Mac: /path/file.html -> file:///path/file.html
            url = abs_path.as_uri()
        
        print(f"[Viewer] HTML file: {abs_path}")
        print(f"[Viewer] Opening URL: {url}")
        webbrowser.open(url)
        return True
    except Exception as e:
        print(f"[Viewer] Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def get_viewer_path(run_dir: str | Path) -> str:
    """Get the path to viewer_3d.html (generates if needed)."""
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    viewer_path = results_dir / "viewer_3d.html"
    
    if not viewer_path.exists():
        generate_abaqus_viewer(run_dir)
    
    return str(viewer_path.resolve())


def check_viz_files(run_dir: str | Path) -> Tuple[bool, str]:
    """Check if visualization files exist."""
    run_dir = Path(run_dir).resolve()
    results_dir = run_dir / "results"
    
    print(f"[Viewer Check] Run dir: {run_dir}")
    print(f"[Viewer Check] Results dir: {results_dir}")
    
    if not results_dir.exists():
        return False, f"Results directory not found:\n{results_dir}"
    
    # Check required files
    required_files = {
        "NODE_COORDS.out": "Node coordinates",
        "GLOBAL_DISP.out": "Displacement data",
    }
    
    missing = []
    empty = []
    
    for fname, desc in required_files.items():
        fpath = results_dir / fname
        if not fpath.exists():
            missing.append(f"{fname} ({desc})")
        elif fpath.stat().st_size == 0:
            empty.append(f"{fname} ({desc})")
    
    if missing:
        return False, f"Missing files:\n" + "\n".join(f"  - {f}" for f in missing)
    
    if empty:
        return False, f"Empty files (analysis may have failed):\n" + "\n".join(f"  - {f}" for f in empty)
    
    # Check for P-delta data
    pdelta_files = ["p_delta.out", "curve_load.out", "curve_disp.out"]
    has_pdelta = any((results_dir / f).exists() and (results_dir / f).stat().st_size > 0 for f in pdelta_files)
    
    if not has_pdelta:
        print("[Viewer Check] Warning: No P-delta data found, curve will be empty")
    
    return True, "OK"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        open_viewer(sys.argv[1])
