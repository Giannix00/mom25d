"""Read the S11 (red) / S12 (green) curves off the paper's Fig. 8 / Fig. 10 images (1800 x 1500 px, pdfimages -png)
into CSV (frequency GHz, S11 dB, S12 dB): digitise.py <image> <y tick step px> <out.csv>. 0 dB is at y = 232 px,
1 GHz at x = 225 px, 0.5 GHz per 232.4 px, 10 dB per tick step."""
import sys

import numpy as np
from PIL import Image

img, dy, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
A = np.asarray(Image.open(img).convert("RGB")).astype(int)
r, g, b = A[..., 0], A[..., 1], A[..., 2]
x0, dx = 225.0, (float(sys.argv[4]) if len(sys.argv) > 4 else 232.4)
fig8 = dy < 175
rows = []
for x in range(228, 1618):
    row = [1 + 0.5 * (x - x0) / dx]
    for m in ((r > 180) & (g < 110) & (b < 110), (g > 90) & (r < 110) & (b < 110)):
        y = np.nonzero(m[182:1333, x])[0] + 182
        if y.size:  # leave out the legends (Fig. 8: lower left, Fig. 10: lower right)
            y = y[~((y > 1140) & (x < 480 if fig8 else x > 1150))]
        # steep parts: a vertical run of pixels -- its middle
        row.append(-(y.mean() - 232) / dy * 10 if y.size else np.nan)
    rows.append(row)
np.savetxt(out, rows, delimiter=",", header="Frequency (GHz),S11 (dB),S12 (dB)", comments="", fmt="%.4f")
