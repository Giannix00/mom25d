"""3-D page of the FDTD cross-check model (from results/fdtd_<case>.json, written by fdtd.py <case> --view)."""
import json
import sys
from pathlib import Path

import plotly.graph_objects as go

OUT = Path(__file__).resolve().parents[1] / "results"
case = sys.argv[1]
m = json.loads((OUT / f"fdtd_{case}.json").read_text())


def box(x0, x1, y0, y1, z0, z1, color, name, op=1.0, show=True):
    X, Y, Z = [x0, x1, x1, x0] * 2, [y0, y0, y1, y1] * 2, [z0] * 4 + [z1] * 4
    I = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    J = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    K = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, color=color, opacity=op, name=name, legendgroup=name,
                     showlegend=show, flatshading=True, hovertemplate=f"{name}<br>x %{{x:.3f}} mm<br>y %{{y:.3f}} mm<br>z %{{z:.3f}} mm")


T, seen = [], set()
for lev, x0, x1, y0, y1 in m["strips"]:
    z = m["Z"][lev]
    T.append(box(x0, x1, y0, y1, z, z + 1e-3, "#c8692f" if lev == "C1" else "#b08a2e", f"{lev} strips (PEC, zero thickness)", 1, lev not in seen))
    seen.add(lev)
for k, (x0, x1, y0, y1) in enumerate(m["vias"]):
    T.append(box(x0, x1, y0, y1, 7.0, 7.51, "#8fa3b8", "Vias (PEC)", 1, k == 0))
for k, (x0, x1, y0, y1) in enumerate(m["ports"]):
    T.append(box(min(x0, x1), max(x0, x1), y0, y1, 6.98, 7.02, "#ff4d4d", "Ports 1 (left), 2 (right): 50 Ω lumped, wall to strip", 1, k == 0))
T.append(box(0, m["A"], 0, m["B"], 7.0, 7.51, "#4f8f6a", "Dielectric εr 2.33, 0.51 mm", 0.15))
A, B, H = m["A"], m["B"], m["H"]
p = [(0, 0, 0), (A, 0, 0), (A, B, 0), (0, B, 0), (0, 0, 0), (0, 0, H), (A, 0, H), (A, B, H), (0, B, H), (0, 0, H), None,
     (A, 0, 0), (A, 0, H), None, (A, B, 0), (A, B, H), None, (0, B, 0), (0, B, H)]
T.append(go.Scatter3d(**{k: [q[i] if q else None for q in p] for i, k in enumerate("xyz")}, mode="lines",
                      line=dict(color="#9db4ff", width=4), name="Closed PEC box (domain walls)"))
title = {"filter": "no vias (Fig. 7)", "posts": "three square posts per joint (Fig. 9, as in the MoM2.5 model)",
         "wall": "one 0.3 × 1.0 mm via block per joint (Fig. 9, as drawn)"}[case]
fig = go.Figure(T)
fig.update_layout(template="plotly_dark", paper_bgcolor="#111418", height=880, margin=dict(l=0, r=0, t=60, b=0),
                  title=dict(text=f"Boxed filter, FDTD (openEMS) model: {title}"),
                  scene=dict(aspectmode="data", camera=dict(projection=dict(type="orthographic")), xaxis=dict(title=dict(text="x (mm)")),
                             yaxis=dict(title=dict(text="y (mm)")), zaxis=dict(title=dict(text="z (mm)"))))
page = OUT / f"fdtd_{case}_model_3d.html"
html = fig.to_html(include_plotlyjs=True, default_height="94vh")
page.write_text(html.replace("<body>", '<body style="background:#111418;margin:0">'), encoding="utf-8")
print(page)
