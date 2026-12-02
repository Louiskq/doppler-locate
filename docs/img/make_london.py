"""README figure 1 (needs the London run in out/london/, not in git): London spectrogram, hand-traced tones, and the curves predicted from BAW45EM."""
import json
import sys
from datetime import datetime
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

from doppler_locate.adsb import tracks_from_table
from doppler_locate.audio import SpectrogramConfig, compute_spectrogram
from doppler_locate.audio.ingest import load_wav
from doppler_locate.detect import FitConfig, extract_curves, parse_path
from doppler_locate.detect.manual import extract_path
from doppler_locate.output import predicted_curves
from doppler_locate.physics import speed_of_sound
from doppler_locate.search import curves_from_ridges
from doppler_locate.search.geometry import HeightField

R = "out/london/run1_traced/"
out = sys.argv[1]
with open(R + "analysis.json") as f:
    d = json.load(f)
c = speed_of_sound(15.0)
x, fs = load_wav(R + "Nextr.wav")
spec = compute_spectrogram(x, fs, SpectrogramConfig())
z = spec.normalised()
with open("out/london/paths.txt") as f:
    paths = [parse_path(ln.strip()) for ln in f if ln.strip() and not ln.startswith("#")]
ex = extract_curves(spec, z=z, manual_tracks=[extract_path(spec, z, p, 15, i) for i, p in enumerate(paths)], auto=False, c=c, fit_groups=False)
hop = float(spec.times[1] - spec.times[0])
curves = curves_from_ridges(ex.tracks, FitConfig(c=c, corr_factor=max(1.0, spec.config.win_s / hop), df_hz=float(spec.freqs[1] - spec.freqs[0])))
cd = d["result"]["candidates"][0]
cand = SimpleNamespace(lat=cd["lat"], lon=cd["lon"], delta_s=cd["clock_offset_s"], flights=cd["flights"])
tracks = tracks_from_table(pq.read_table(R + "adsb_slice.parquet"))
t0 = datetime.fromisoformat("2026-12-01T13:34:00+00:00").timestamp()
m = [mm for mm in predicted_curves(cand, curves, tracks, HeightField.load(R + "heights.npz"), t0, c) if mm["flight"] == "BAW45EM"]
print([(mm["label"], round(mm["rms_hz"], 2)) for mm in m])

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PRED = "#eb6834"
ti = (spec.times >= 40) & (spec.times <= 160)
fi = (spec.freqs >= 380) & (spec.freqs <= 1850)
img = spec.db[np.ix_(fi, ti)][::2, ::2]
lo, hi = np.percentile(img, 55), np.percentile(img, 99.6)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURF, sharey=True)
for ax, title in zip(axs, ["What the phone heard", "With the pitch predicted from flight BAW45EM"]):
    ax.pcolormesh(spec.times[ti][::2], spec.freqs[fi][::2], img, shading="auto", cmap="Greys", vmin=lo, vmax=hi, rasterized=True)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel("time into recording (s)", color=INK2)
    ax.tick_params(colors=INK2)
    for sp in ax.spines.values():
        sp.set_color(GRID)
for mm in m:
    axs[1].plot(mm["t"], mm["f_pred"] + 0 * mm["t"], color=PRED, lw=1.6, alpha=0.9)
axs[1].text(146, 1270, "predicted", color=PRED, fontsize=9, ha="left", va="top")
axs[0].set_ylabel("frequency (Hz)", color=INK2)
axs[0].annotate("two tones from one airliner,\nfalling in pitch as it passes", xy=(105, 1500), xytext=(42, 1100),
                color=INK, fontsize=9, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
axs[0].annotate("", xy=(100, 532), xytext=(70, 1060), arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
fig.suptitle("Central London, 1 Dec 2026: an airliner on Heathrow approach, about 2 km away", color=INK, x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, 0.01, "Spectrogram of the recording (darker = louder). Orange: the curve shape is computed from the aircraft's broadcast ADS-B track; only each tone's base pitch and the clock offset are fitted.",
         color=INK2, fontsize=8.5)
plt.tight_layout(rect=(0, 0.04, 1, 0.95))
plt.savefig(out, dpi=110, facecolor=SURF)
