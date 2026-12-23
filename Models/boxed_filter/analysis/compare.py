"""Result pages: the sweeps (sweep.py) over the paper's digitised curves (digitise.py), and the numbers."""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Engine"))
from mom25d import view3d  # noqa: E402
from mom25d.lumped import Touchstone  # noqa: E402

out = Path(__file__).resolve().parents[1] / "results"
for tag, fig, geo in (("filter", 8, "Fig. 7"), ("vias", 10, "Fig. 9, with vias")):
    q = np.genfromtxt(out / f"paper_fig{fig}.csv", delimiter=",", skip_header=1)
    T = Touchstone(str(next(out.glob(f"{tag}_*.s2p"))))
    f, db = T.f / 1e9, 20 * np.log10(np.abs(T.s_data))
    ok = ~np.isnan(q[:, 2])
    on = np.array([np.min(np.abs(q[ok, 0] - x)) < 0.01 for x in f])
    d = db[on, 1, 0] - np.interp(f[on], q[ok, 0], q[ok, 2])
    print(f"{geo}: S21 minus the paper's, {on.sum()} points: rms {np.sqrt(np.mean(d ** 2)):.2f} dB, "
          f"max {np.abs(d).max():.2f} dB at {f[on][np.abs(d).argmax()]:.3f} GHz")
    ok = ~np.isnan(q).any(1)
    P = 10 ** (q[ok, 1:] / 20)
    S = np.stack([np.stack([P[:, 0], P[:, 1]], 1), np.stack([P[:, 1], P[:, 0]], 1)], 1).astype(complex)
    curves = [dict(name="MoM2.5 (mom25d)", f=T.f, S=T.s_data)]
    for case, nm in (("filter", ""), ("posts", ", three posts per joint"), ("wall", ", one block per joint")):
        c = out / f"fdtd_{case}_0.1.csv"
        if (case == "filter") == (tag == "filter") and c.exists():
            r = np.genfromtxt(c, delimiter=",", skip_header=1)
            a, b = r[:, 1] + 1j * r[:, 2], r[:, 3] + 1j * r[:, 4]
            curves.append(dict(name=f"FDTD (openEMS){nm}", f=r[:, 0] * 1e9, S=np.stack([np.stack([a, b], 1), np.stack([b, a], 1)], 1)))
            d = db[:, 1, 0] - np.interp(f, r[:, 0], 20 * np.log10(np.abs(b)))
            print(f"  minus FDTD {case}: rms {np.sqrt(np.mean(d ** 2)):.2f} dB, max {np.abs(d).max():.2f} dB")
    page = Path(view3d.sparams_view(
        curves + [
         dict(name=f"Paper, Fig. {fig} (read off the plot)", f=q[ok, 0] * 1e9, S=S, kind="ref")],
        out / f"{tag}_response.html", title=f"Boxed filter ({geo})", theme="dark", key=[(0, 0), (1, 0)],
        subtitle="arXiv:2605.18492; S at the box walls, 50 ohm, not de-embedded",
        notes=["The paper's curves hold magnitudes only (their phase here is meaningless). In them and in the FDTD runs (port 1 driven) S22 is set to S11."]))
    try:
        from plotly.offline import get_plotlyjs
        t = page.read_text(encoding="utf-8")
        t = re.sub(r'<script src="https://cdn[^"]*plotly[^"]*"></script>', lambda m: f"<script>{get_plotlyjs()}</script>", t)
        page.write_text(t, encoding="utf-8")
    except ImportError:
        pass
