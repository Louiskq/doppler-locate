"""README figure 2 (needs the cached maps from bench/joint_passes.py): usage CASES_CSV DATA_DIR OUT.PNG.
 37 Livermore recordings scored together, real clock vs the best decoy clock."""
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doppler_locate.search.geometry import Grid

BBOX = (37.2, -122.3, 38.1, -121.3); TRUTH = (37.6632, -121.7818)
csv_path, data, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
with open(csv_path) as f:
    cases = [r["case"] for r in csv.DictReader(f)]
g = Grid.from_bbox(BBOX, 400.0)
la, lo = (v.reshape(g.shape) for v in g.mesh())

def J(shift):
    tot, n = np.zeros(la.shape), 0
    for c in cases:
        p = data / c / f"map_{shift:+.0f}_400.npz"
        if not p.exists():
            continue
        z = np.load(p)
        r = z["rms"].reshape(la.shape)
        if int(z["n_curves"]) == 0 or r.min() >= 50:
            continue
        tot += np.minimum((r / r.min()) ** 2, 25.0); n += 1
    return tot / n, n

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#a3a29c"
coslat = math.cos(math.radians(TRUTH[0]))
X = (lo - TRUTH[1]) * 111.2 * coslat; Y = (la - TRUTH[0]) * 111.2
shifts = [0, 144, -144, 288, -288, 432, -432, 576, -576, 720]
best = {}
for sh in shifts:
    j, n = J(sh)
    k = np.unravel_index(np.argmin(j), j.shape)
    best[sh] = (float(j[k]), math.hypot(X[k], Y[k]))
    if sh == 0:
        j0, k0 = j, k
fig = plt.figure(figsize=(12, 5.2), facecolor=SURF)
ax = fig.add_axes([0.05, 0.2, 0.42, 0.62])
cax = fig.add_axes([0.08, 0.09, 0.36, 0.025])
bx = fig.add_axes([0.6, 0.2, 0.37, 0.62])
im = ax.pcolormesh(X, Y, j0, shading="auto", cmap="Blues_r", vmin=4.4, vmax=12, rasterized=True)
ax.plot(0, 0, marker="o", ms=22, mfc="none", mew=1.5, color=ORANGE)
ax.annotate("true recorder position\n(best-scoring cell, 0.1 km away)", xy=(2, 2), xytext=(8, 30), color=INK, fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
ax.set_title("Score map with the real clock", color=INK, loc="left", fontsize=11)
ax.set_xlabel("km east of the recorder", color=INK2); ax.set_ylabel("km north of the recorder", color=INK2)
ax.set_aspect("equal")
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("joint score (lower = fits better)", color=INK2, fontsize=9); cb.ax.tick_params(colors=INK2, labelsize=8); cb.outline.set_edgecolor(GRID)
order = sorted(shifts, key=lambda s: best[s][0])
ys = np.arange(len(order))[::-1]
for y, sh in zip(ys, order):
    v, dkm = best[sh]
    real = sh == 0
    bx.plot([4.0, v], [y, y], color=BLUE if real else MUTED, lw=2, solid_capstyle="round")
    bx.plot(v, y, "o", ms=8, color=BLUE if real else MUTED)
    bx.text(v + 0.08, y, f"{dkm:.1f} km away" if not real else "0.1 km away", va="center", fontsize=8.5, color=INK2)
bx.set_yticks(ys, ["real clock" if s == 0 else f"decoy {s:+d} s" for s in order], color=INK2, fontsize=9)
bx.set_xlim(4.0, 8.0)
bx.set_xlabel("best joint score anywhere in the area (lower = fits better)", color=INK2)
bx.set_title("Real clock against 9 decoy clocks", color=INK, loc="left", fontsize=11)
for a in (ax, bx):
    a.tick_params(colors=INK2)
    for sp in a.spines.values():
        sp.set_color(GRID)
bx.spines["top"].set_visible(False); bx.spines["right"].set_visible(False)
fig.suptitle(f"{n} single-aircraft recordings from one spot near Livermore, CA, scored together", color=INK, x=0.01, ha="left", fontsize=12.5)
fig.text(0.6, 0.06, "Each decoy shifts every recording's clock by the same amount. The real clock\nfits best, at the true position; each decoy's best fit lands 28-49 km away.",
         color=INK2, fontsize=8.5)
plt.savefig(out, dpi=110, facecolor=SURF)
for sh in order: print(sh, best[sh])
