"""Figure 1 of "Black holes older than the Big Bang".

(a) Hubble-sphere mass through a dust bounce, M_HS / M_H(rho_b) = (1 + s^2)^2 / |s|^3 with
    s = tau (6 pi G rho_b)^(1/2) (rho = rho_b / (1 + s^2), swiss_bounce.log P7), and three holes.
(b) Mass against time since the bang: horizon mass c^3 t / G (2.0302e5 Msun at 1 s, pitch_numbers.log
    P1), relic tracks to re-entry t_e = GM/c^3, the Gaussian-PBH limit from 1e5 Msun, QSO1, and the
    Eddington track of a 100 Msun seed born at z = 30 (letter_numbers.log N4).
Colours: first three slots of the dataviz reference palette (validated all-pairs, light mode);
every series is labelled directly.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "serif",
                     "mathtext.fontset": "cm"})

thr = 16 / (3 * np.sqrt(3))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.32})

# ---------------- (a) ----------------
s = np.concatenate([-np.logspace(np.log10(60), np.log10(0.02), 3000), np.logspace(np.log10(0.02), np.log10(60), 3000)])
y = (1 + s**2)**2 / np.abs(s)**3
ax1.plot(s[s < 0], y[s < 0], color=INK, lw=1.6)
ax1.plot(s[s > 0], y[s > 0], color=INK, lw=1.6)
for k, col, lab, dy in [(10.0, BLUE, r"$10\,M_{\min}$", 1.12), (1.2, ORANGE, r"$1.2\,M_{\min}$", 1.12),
                        (0.8, AQUA, r"$0.8\,M_{\min}$", 0.80)]:
    m = k * thr
    ax1.axhline(m, color=col, lw=0.9, alpha=0.9)
    ss = np.where(y < m, s, np.nan)
    ax1.plot(ss, np.full_like(ss, m), color=col, lw=3.2, solid_capstyle="butt")
    ax1.text(-22 if k > 5 else -55, m * dy, lab, color=INK, va="bottom" if dy > 1 else "top", ha="left", fontsize=7.8)
for x0 in (-np.sqrt(3), np.sqrt(3)):
    ax1.plot([x0], [thr], marker="o", ms=4, color=INK)
ax1.text(0, 1.12, r"minimum $16/(3\sqrt{3})=3.08$" "\n" r"at $\rho=\rho_b/4$", fontsize=7.3, color=INK,
         ha="center", va="bottom")
for x0 in (-np.sqrt(3), np.sqrt(3)):
    ax1.annotate("", xy=(x0, thr * 0.94), xytext=(0.95 * np.sign(x0), 1.80),
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax1.text(-3.4, 25.0, "trapped\n(black)", color=BLUE, fontsize=7.2, ha="center", va="top")
ax1.text(3.4, 25.0, "anti-trapped\n(white)", color=BLUE, fontsize=7.2, ha="center", va="top")
ax1.text(0.33, 72, r"bounce, $H=0$", color=INK2, fontsize=7.2, ha="left", va="center")
ax1.set_xscale("symlog", linthresh=2.0, linscale=1.2)
ax1.set_xticks([-50, -10, -2, 0, 2, 10, 50])
ax1.set_xticklabels(["$-50$", "$-10$", "$-2$", "0", "2", "10", "50"])
ax1.minorticks_off()
ax1.set_yscale("log")
ax1.set_ylim(1, 100)
ax1.set_xlim(-60, 60)
ax1.set_xlabel(r"time from the bounce, in units of $(6\pi G\rho_b)^{-1/2}$")
ax1.set_ylabel(r"Hubble-sphere mass $/\,M_H(\rho_b)$")
ax1.set_title("(a) through the bounce", fontsize=9, color=INK, loc="left")

# ---------------- (b) ----------------
MH1 = 2.0302e5                     # horizon mass at 1 s, Msun
tmin, tmax, Mtop = 1e-4, 1e17, 1e11
t_split = 1e5 / MH1
t_low = np.logspace(np.log10(tmin), np.log10(t_split), 200)
t_high = np.logspace(np.log10(t_split), np.log10(Mtop / MH1), 200)
t = np.concatenate([t_low, t_high[1:]])
MH = MH1 * t
ax2.fill_between(t, MH, Mtop, color=BLUE, alpha=0.10, lw=0)
ax2.plot(t_low, MH1 * t_low, color=INK, lw=1.6)
ax2.plot(t_high, MH1 * t_high, color=ORANGE, lw=1.6, ls=(0, (4, 2)))
ax2.text(1.4e-4, 1.5e10, "heavier than the horizon mass", color=INK, fontsize=7.4, va="top")
for M in [1e4, 1e5, 5e7]:
    te = M / MH1
    ax2.plot([tmin, te], [M, M], color=BLUE, lw=1.3)
    ax2.plot([te], [M], marker="o", ms=4, color=BLUE)
ax2.text(1.4e-4, 1.6e4, "relics", color=BLUE, fontsize=7.5)
ax2.text(800, 5e7, r"$t=GM/c^3$", color=INK2, fontsize=7.2, va="center", ha="left")
ax2.text(300, 3e5, "Gaussian primordial holes\nexcluded (dashed)", color=INK, fontsize=7.2, ha="left", va="center")
fig.canvas.draw()
p0 = ax2.transData.transform((1e-3, MH1 * 1e-3))
p1 = ax2.transData.transform((1e-2, MH1 * 1e-2))
ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
ax2.text(1.5e-3, MH1 * 1.5e-3 / 9, r"horizon mass $c^3t/G$", color=INK, fontsize=7.2, rotation=ang,
         rotation_mode="anchor", ha="left", va="center")
Gyr, tau = 3.15576e16, 0.05005 * 3.15576e16
t30, tq = 0.0986 * Gyr, 0.7529 * Gyr
tt = np.linspace(t30, tq, 300)
ax2.plot(tt, 100 * np.exp((tt - t30) / tau), color=AQUA, lw=1.6)
ax2.text(1.5e15, 30, "100 $M_\\odot$ seed at $z=30$,\nEddington limit", color=INK, fontsize=7.2, ha="right")
ax2.plot([tq], [5e7], marker="*", ms=10, color=INK, mec="white", mew=0.6)
ax2.text(tq, 1.6e8, "QSO1", color=INK, fontsize=7.5, ha="center")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(tmin, tmax)
ax2.set_ylim(1, Mtop)
ticks = [1e-3, 1.0, 3600.0, 3.15576e7, 3.15576e16]
ax2.set_xticks(ticks)
ax2.set_xticklabels(["1 ms", "1 s", "1 hr", "1 yr", "1 Gyr"])
ax2.minorticks_off()
ax2.set_xlabel("time since the bang")
ax2.set_ylabel(r"black-hole mass $[M_\odot]$")
ax2.set_title("(b) relics and the horizon mass", fontsize=9, color=INK, loc="left")

for ax in (ax1, ax2):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.savefig(os.path.join(HERE, "fig_letter.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "fig_letter.png"), bbox_inches="tight", dpi=220)
print("written fig_letter.pdf and fig_letter.png")
