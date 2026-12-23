"""Shielded two-level coupled-strip filter of arXiv:2605.18492 (Makarenko et al.), Fig. 7, and Fig. 9 with vias.

Box 30 x 25 mm, PEC walls, floor and cover; air 7 mm / eps_r 2.33, 0.51 mm / air 7 mm. Four strips on C1 (top of the
dielectric), each connected to one side wall; two feed strips on C2 (its bottom) from ports in the side walls.
y runs from the bottom of the paper's drawings."""

from mom25d import Dielectric, Layout, Stackup, mm

A, B, W = 30.0, 25.0, 1.5
C1 = [(13.0, 30.0, 3.8), (0.0, 27.0, 8.4), (3.0, 30.0, 15.1), (0.0, 17.0, 19.7)]  # x0, x1, distance from the top edge
C2 = [(0.0, 16.8, 3.3), (13.2, 30.0, 20.2)]


def stackup():
    return Stackup([Dielectric(7 * mm, 1.0), Dielectric(0.51 * mm, 2.33), Dielectric(7 * mm, 1.0)],
                   {"C2": 1, "C1": 2}, top="pec")


def layout(vias=False):
    lay = Layout()
    for lev, strips in (("C1", C1), ("C2", C2)):
        for x0, x1, t in strips:
            lay.add_rect(x0 * mm, (B - t - W) * mm, x1 * mm, (B - t) * mm, layer=lev)
    lay.add_box(0, 0, A * mm, B * mm)
    lay.add_box_port("1", (0, (B - 3.3 - W / 2) * mm), W * mm, "C2")
    lay.add_box_port("2", (A * mm, (B - 20.2 - W / 2) * mm), W * mm, "C2")
    if vias:  # Fig. 9: a row of posts over the 1.0 mm overlap width, at the end of each C2 strip
        for x, y0 in ((16.6, B - 4.8), (13.4, B - 21.2)):
            for k in range(3):
                lay.add_via(x * mm, (y0 + 1 / 6 + k / 3) * mm, drill=0.2 * mm, pad=0.2 * mm, top="C1", bottom="C2")
    return lay
