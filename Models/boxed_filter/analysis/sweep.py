"""Sweep of the boxed filter against the paper's curves: sweep.py [--vias] [--max-cell mm] [--edge-cell mm] [--view]"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Engine"), str(Path(__file__).resolve().parents[1] / "geometry")]
import boxed_filter as bf  # noqa: E402
from mom25d import GHz, Solver, mm, view3d  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--vias", action="store_true")
p.add_argument("--max-cell", type=float, default=0.75)
p.add_argument("--edge-cell", type=float, default=0.15)
p.add_argument("--n", type=int, default=121)
p.add_argument("--view", action="store_true", help="write the 3-D model page and stop")
a = p.parse_args()
out = Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
tag = ("vias" if a.vias else "filter")
s = Solver(bf.layout(a.vias).mesh(a.max_cell * mm, a.edge_cell * mm), bf.stackup())
if a.view:
    page = Path(view3d.model_view(s, out / f"{tag}_model_3d.html", title="Boxed filter" + (" with vias" if a.vias else ""),
                            subtitle=f"MoM2.5 (mom25d) model as simulated, N = {s.mesh.n_unknowns} (arXiv:2605.18492, "
                                     f"Fig. {9 if a.vias else 7}); true 1:1:1 scale",
                            notes=["Strips that touch a side wall are connected to it. Ports 1 and 2 are delta gaps "
                                   "between a C2 strip and the wall.", "Lossless, copper of zero thickness."], theme="dark"))
    try:  # self-contained page: plotly inlined
        import re

        from plotly.offline import get_plotlyjs
        t = page.read_text(encoding="utf-8")
        t = re.sub(r'<script src="https://cdn[^"]*plotly[^"]*"></script>', lambda m: f"<script>{get_plotlyjs()}</script>", t)
        page.write_text(t, encoding="utf-8")
    except ImportError:
        pass
    print(page)
    sys.exit()
res = s.sweep(np.linspace(1, 4, a.n) * GHz)
f = out / f"{tag}_{a.max_cell:g}_{a.edge_cell:g}.s2p"
res.write_touchstone(str(f))
print("wrote", f, " max | sum|S|^2 - 1 |", np.abs(np.sum(np.abs(res.S) ** 2, 1) - 1).max())
