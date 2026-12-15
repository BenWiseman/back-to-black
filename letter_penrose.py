"""Schematic conformal diagram of one vacuole of the quantum Swiss cheese (Fig. 2 of the letter).

The geometry follows the Reissner-Nordstrom-like extension of the vacuum metric: static region I, black-hole
region II, inner region III (left copy) with its timelike singularity, white-hole region II', static region I'.
The edge is drawn as a timelike curve (|dx/dy| < 1 is checked); the star is the same path shifted earlier,
drawn up to the point where it meets the edge inside r_-.  Not to scale.

Run: .venv/bin/python letter_penrose.py   (writes fig_penrose.pdf and fig_penrose.png)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})
INK, GREY, EDGE, STAR, DUST = "#222222", "#888888", "#1f4e9a", "#b5452b", "#d9d9d9"

x_arc = lambda y: -1 + 0.62 * np.cos(np.pi * (y - 2) / 2)            # r = r_b inside the left region III
dx_arc = lambda y: -0.62 * (np.pi / 2) * np.sin(np.pi * (y - 2) / 2)

# (y, x, dx/dy) nodes; y increases along every timelike curve
edge_nodes = [(-1.00, 1.00, 0.00), (0.62, 0.62, -0.55), (1.80, -0.20, -0.62), (2.18, x_arc(2.18), dx_arc(2.18)),
              (2.40, -0.40, 0.55), (3.50, 0.50, 0.62), (5.00, 1.00, 0.00)]
star_nodes = [(-0.80, 0.90, -0.40), (0.30, 0.30, -0.55), (1.62, -0.38, -0.30), (1.82, x_arc(1.82), dx_arc(1.82)),
              (2.30, -0.12, 0.62)]


def spline(nodes):
    y, x, d = (np.array(v) for v in zip(*nodes))
    return CubicHermiteSpline(y, x, d), y[0], y[-1]


edge, e0, e1 = spline(edge_nodes)
star, s0, s1 = spline(star_nodes)
for name, sp_, a, b in (("edge", edge, e0, e1), ("star", star, s0, s1)):
    yy = np.linspace(a, b, 4000)
    worst = np.max(np.abs(sp_.derivative()(yy)))
    assert worst < 1, f"{name} is not timelike: max |dx/dy| = {worst:.3f}"
    sel = (yy > 1.0) & (yy < 3.0) & (sp_(yy) < -np.abs(yy - 2))          # inside the left region III
    assert np.all(sp_(yy[sel]) >= x_arc(yy[sel]) - 1e-9), f"{name} goes below r_b"
y_meet = brentq(lambda y: edge(y) - star(y), 1.9, 2.25)
x_meet = float(edge(y_meet))
yb = np.linspace(s0, y_meet - 1e-3, 2000)
assert np.all(star(yb) < edge(yb)), "the star must stay inside the edge until they meet"
in_I = lambda x, y: abs(x - 1) + abs(y) < 1                              # the static region of the vacuum geometry

fig, ax = plt.subplots(figsize=(3.4, 5.6))
ax.set_aspect("equal")
ax.axis("off")

# dust: a band along the outside of the edge; the vacuum geometry beyond the edge is not drawn
from matplotlib.patches import Polygon
yy = np.linspace(e0, e1, 800)
band = 0.30 * np.sin(np.pi * (yy - e0) / (e1 - e0))**0.5
ax.fill_betweenx(yy, edge(yy), edge(yy) + band, color=DUST, lw=0, zorder=0)
ax.text(float(edge(1.0)) + 0.48, 1.0, "dust", color="#555555", ha="center", va="center", fontsize=9, rotation=-52)
ax.text(float(edge(3.0)) + 0.48, 3.0, "dust", color="#555555", ha="center", va="center", fontsize=9, rotation=52)
vac = Polygon(np.vstack([[[1.0, -2.3]], np.column_stack([edge(yy), yy]), [[1.0, 5.3], [-2.3, 5.3], [-2.3, -2.3]]]),
              closed=True, transform=ax.transData, fc="none", ec="none")
ax.add_patch(vac)

# null boundaries: outer horizons r_+ and inner horizons r_-
def seg(p, q, **kw):
    for ln in ax.plot([p[0], q[0]], [p[1], q[1]], **kw):
        ln.set_clip_path(vac)

for p, q in [((0, 0), (1, 1)), ((0, 0), (-1, 1)), ((0, 4), (1, 3)), ((0, 4), (-1, 3)),
             ((0, 0), (1, -1)), ((0, 0), (-1, -1)), ((0, 4), (1, 5))]:
    seg(p, q, color=INK, lw=0.9)                                       # r_+
for p, q in [((-1, 1), (0, 2)), ((0, 2), (1, 1)), ((-1, 3), (0, 2)), ((0, 2), (1, 3))]:
    seg(p, q, color=INK, lw=0.9, ls=(0, (4, 2)))                       # r_-
for p, q in [((1, -1), (2, 0)), ((2, 0), (1, 1)), ((1, 3), (2, 4)), ((2, 4), (1, 5)),
             ((-1, -1), (-2, 0)), ((-2, 0), (-1, 1)), ((-1, 3), (-2, 4)), ((-2, 4), (-1, 5)),
             ((0, -2), (1, -1)), ((0, -2), (-1, -1)), ((0, 4), (-1, 5))]:
    seg(p, q, color=GREY, lw=0.6)                                      # infinities and the rest of the extension
# timelike singularities r = 0
ys = np.linspace(1, 3, 200)
for x0 in (-1, 1):
    for ln in ax.plot(x0 + 0.035 * np.sin(ys * 40), ys, color=INK, lw=0.8):
        ln.set_clip_path(vac)
ax.text(-1.12, 2.0, r"$r=0$", rotation=90, ha="right", va="center")
# r = r_b inside the left region III
ax.plot(x_arc(ys), ys, color=GREY, lw=0.8, ls=":")

# worldlines
ye = np.linspace(e0, e1, 600)
ax.plot(edge(ye), ye, color=EDGE, lw=1.8, zorder=3)
yst = np.linspace(s0, y_meet, 400)
ax.plot(star(yst), yst, color=STAR, lw=1.4, ls=(0, (5, 2)), zorder=3)
ax.plot([x_meet], [y_meet], "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=4)
ax.annotate("edge", xy=(float(edge(-0.35)), -0.35), xytext=(1.30, -0.75), color=EDGE, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.6))
ax.annotate("star", xy=(float(star(0.7)), 0.7), xytext=(-0.45, 0.05), color=STAR, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=STAR, lw=0.6))

# region labels
labels = [(0.62, 0.10, "I"), (0.0, 1.0, "II"), (-0.78, 2.0, "III"), (0.0, 3.0, "II$'$"), (0.55, 3.75, "I$'$"),
          (-1.0, 0.0, "I$_L$"), (0.0, -1.0, "W")]
for x, y, s in labels:
    assert x < float(edge(min(max(y, e0), e1))) - 0.08, f"label {s} sits on the dust side"
    ax.text(x, y, s, ha="center", va="center", fontsize=10)
ax.text(-0.62, 0.70, r"$r_+$", fontsize=8, rotation=-45)
ax.text(-0.46, 1.24, r"$r_-$", fontsize=8, rotation=45)
ax.set_xlim(-2.1, 2.1)
ax.set_ylim(-2.1, 5.1)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"fig_penrose.{ext}"), dpi=200)
print(f"edge and star meet at y = {y_meet:.3f}, x = {x_meet:.3f} (inside r_-, outside r_b: "
      f"{x_arc(y_meet) < x_meet < -abs(y_meet - 2)})")
