"""Arithmetic behind the adjudication of MiMo's first-pass report on the letter (letter_mimo_pass1.md).

Every number printed is computed here or parsed from a log named next to it. Each check that could
pass while matching nothing has a deliberate failure beside it, which must be caught.

Lattice g*: Borsanyi et al., arXiv:1606.07494, Table S2 (16 rows, log10(T/MeV) and g_rho), read
verbatim from the ar5iv HTML on 14 Dec 2026. Its caption says the table is meant for simple cubic
spline interpolation, with a typical deviation of about 1%.
"""
import contextlib
import io
import re

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

with contextlib.redirect_stdout(io.StringIO()):
    import closing_numbers as cn

G, c, Msun, Mpc, GeV = cn.G, cn.c, cn.Msun, cn.Mpc, cn.GeV
kpc = Mpc / 1000
fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    fails += not ok


def plant(name, wrong_passes, detail=""):
    """A deliberate failure: the wrong claim must not pass."""
    global fails
    print(f"  deliberate failure, {name}: {'caught' if not wrong_passes else 'NOT CAUGHT'}  {detail}")
    fails += bool(wrong_passes)


def log(path, pattern):
    m = re.search(pattern, open(path).read())
    if m is None:
        raise SystemExit(f"log line missing in {path}: {pattern}")
    return m


# ---------------------------------------------------------------- 1. lattice g* (objection A13, A14)
print("1. g* across the QCD crossover (Borsanyi et al. Table S2)")
S2 = [(0.00, 10.71), (0.50, 10.74), (1.00, 10.76), (1.25, 11.09), (1.60, 13.68), (2.00, 17.61),
      (2.15, 24.07), (2.20, 29.84), (2.40, 47.83), (2.50, 53.04), (3.00, 73.48), (4.00, 83.10),
      (4.30, 85.56), (4.60, 91.97), (5.00, 102.17), (5.45, 104.98)]
lx, gy = np.array(S2).T
spl = CubicSpline(lx, gy)                          # not-a-knot
spl_nat = CubicSpline(lx, gy, bc_type="natural")


def g_lat(T_MeV):
    return float(spl(np.log10(T_MeV)))


for T in (4.0, 6.8, 150.0, 1000.0):
    print(f"  g_rho({T:7.1f} MeV): spline {g_lat(T):6.2f}, natural spline {float(spl_nat(np.log10(T))):6.2f}, "
          f"linear in log T {np.interp(np.log10(T), lx, gy):6.2f}")


def rho_rad(T_MeV, g):
    """radiation mass density in kg/m^3 at temperature T (MeV) with g relativistic species"""
    T = T_MeV * 1e-3
    return (np.pi**2 / 30) * g * T**4 / cn.hbarc_GeV_m**3 * GeV / c**2


def M_H(rho):
    """classical horizon mass c^3/(2 G H_cl) in Msun"""
    return c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun


K = 16 / (3 * np.sqrt(3))


def M_min(T_MeV, g):
    return K * M_H(rho_rad(T_MeV, g))


coef = log("letter_numbers_fold1.log", r"M_min\(4 MeV, g\* 10\.75\) = (?P<L>[\d.]+) Msun")
check("M_min(4 MeV, g* 10.75) reproduces letter_numbers_fold1.log", abs(M_min(4, 10.75) / float(coef["L"]) - 1) < 5e-4,
      f"{M_min(4, 10.75):.1f} vs {coef['L']}")
for T in (4.0, 6.8, 150.0, 1000.0):
    print(f"  M_min({T:7.1f} MeV) with lattice g* {g_lat(T):6.2f}: {M_min(T, g_lat(T)):.4g} Msun")
g150 = g_lat(150.0)
check("lattice g*(150 MeV) lies between the bracketing rows 24.07 and 29.84", 24.07 < g150 < 29.84, f"{g150:.2f}")
check("lattice M_min(150 MeV) is about 13 Msun", 12.5 < M_min(150, g150) < 13.5, f"{M_min(150, g150):.2f}")
plant("the letter's 'about 17 at 150 MeV' read as the lattice value", abs(g150 - 17) < 2, f"lattice {g150:.1f}")
check("pion-gas g* 16.836 gives the old 16 Msun", abs(M_min(150, 16.836) - 16.39) < 0.02, f"{M_min(150, 16.836):.2f}")
check("lattice M_min(1 GeV) is about 0.18 Msun", 0.17 < M_min(1000, g_lat(1000)) < 0.19, f"{M_min(1000, g_lat(1000)):.4f}")

print("  GW230529: least bounce density for each primary mass, and the temperature with lattice g*(T)")
for m, key in ((4.5, "4.5"), (2.5, "2.5")):
    rho_b = 3 * (c**3 / (2 * G * (m / K) * Msun))**2 / (8 * np.pi * G)
    old = log("letter_numbers_fold1.log", rf"m = {key} Msun: rho_b > (?P<R>[\d.e+]+) kg/m\^3; T_b > (?P<T>[\d.]+) MeV \(g\* 61\.75\)")
    check(f"rho_b for {m} Msun reproduces letter_numbers_fold1.log", abs(rho_b / float(old["R"]) - 1) < 5e-4,
          f"{rho_b:.4e}")
    T_free = brentq(lambda T: rho_rad(T, 61.75) - rho_b, 50, 2000)
    T_lat = brentq(lambda T: rho_rad(T, g_lat(T)) - rho_b, 50, 2000)
    print(f"    m = {m} Msun: T_b > {T_free:.1f} MeV (g* 61.75), {T_lat:.1f} MeV (lattice g*(T) = {g_lat(T_lat):.2f})")
    check(f"    lattice bound for {m} Msun is hotter than the free-gas bound", T_lat > T_free)

# ---------------------------------------------------------------- 2. entropy ratio (A4)
print("\n2. Entropy of the seeds against photons and neutrinos (letter_numbers.log)")
e = log("letter_numbers.log", r"M = 1e\+04 Msun: f_DM = (?P<F1>[\d.e-]+) .*entropy / photons\+neutrinos = (?P<E1>[\d.e+]+);"
                              r"[^\n]*\n\s+M = 1e\+05 Msun: f_DM = (?P<F2>[\d.e-]+) .*entropy / photons\+neutrinos = (?P<E2>[\d.e+]+);")
fr, er = float(e["F2"]) / float(e["F1"]), float(e["E2"]) / float(e["E1"])
check("seeds are counted one per little red dot (f_DM rises 10x from 1e4 to 1e5 Msun)", abs(fr - 10) < 0.01, f"{fr:.4f}")
check("so the entropy ratio rises 100x, S ~ M^2 at fixed number", abs(er - 100) < 0.1, f"{er:.3f}")
plant("MiMo's fixed-total-mass reading (10x)", abs(er - 10) < 0.1, f"ratio {er:.1f}")

# ---------------------------------------------------------------- 3. Weyl invariant (A5)
print("\n3. Weyl invariant of f = 1 - 2m/r + q/r^4 (G = c = 1), computed from the metric")
t, r, th, ph, m, q, Q, al = sp.symbols("t r theta phi m q Q alpha", positive=True)
X = [t, r, th, ph]


def weyl_sq(f):
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
    gi = g.inv()
    n = 4
    Gam = [[[sp.simplify(sum(gi[a, d] * (sp.diff(g[d, b], X[cc]) + sp.diff(g[d, cc], X[b]) - sp.diff(g[b, cc], X[d]))
                             for d in range(n)) / 2) for cc in range(n)] for b in range(n)] for a in range(n)]
    Rup = [[[[sp.simplify(sp.diff(Gam[a][b][d], X[cc]) - sp.diff(Gam[a][b][cc], X[d])
                          + sum(Gam[a][cc][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][cc] for e in range(n)))
              for d in range(n)] for cc in range(n)] for b in range(n)] for a in range(n)]
    Rdn = [[[[sp.simplify(sum(g[a, e] * Rup[e][b][cc][d] for e in range(n))) for d in range(n)] for cc in range(n)]
            for b in range(n)] for a in range(n)]
    Ric = sp.Matrix(n, n, lambda b, d: sp.simplify(sum(Rup[a][b][a][d] for a in range(n))))
    Rs = sp.simplify(sum(gi[b, d] * Ric[b, d] for b in range(n) for d in range(n)))
    tot = 0
    for a in range(n):
        for b in range(n):
            for cc in range(n):
                for d in range(n):
                    C = (Rdn[a][b][cc][d]
                         - (g[a, cc] * Ric[b, d] - g[a, d] * Ric[b, cc] - g[b, cc] * Ric[a, d] + g[b, d] * Ric[a, cc]) / 2
                         + Rs / 6 * (g[a, cc] * g[b, d] - g[a, d] * g[b, cc]))
                    if C != 0:
                        tot += C**2 * gi[a, a] * gi[b, b] * gi[cc, cc] * gi[d, d]
    return sp.simplify(tot)


sch = weyl_sq(1 - 2 * m / r)
check("Schwarzschild gives 48 m^2/r^6", sp.simplify(sch - 48 * m**2 / r**6) == 0, str(sch))
rn = weyl_sq(1 - 2 * m / r + Q**2 / r**2)
check("Reissner-Nordstrom gives 48 (m r - Q^2)^2 / r^8", sp.simplify(rn - 48 * (m * r - Q**2)**2 / r**8) == 0)
lm = weyl_sq(1 - 2 * m / r + q / r**4)
target = 48 * m**2 / r**6 - 240 * m * q / r**9 + 300 * q**2 / r**12
check("LMYZ exterior gives 48m^2/r^6 - 240mq/r^9 + 300q^2/r^12 (MiMo's formula)", sp.simplify(lm - target) == 0)
plant("Schwarzschild value for the LMYZ exterior", sp.simplify(lm - 48 * m**2 / r**6) == 0)
rb = (al * m / 2)**sp.Rational(1, 3)
ratio_rb = sp.simplify((lm / sch).subs(q, al * m**2).subs(r, rb))
check("at the dust bounce radius r_b = (alpha m/2)^(1/3) the invariant is 16x Schwarzschild", ratio_rb == 16, str(ratio_rb))
a, rv = sp.symbols("a r_v", positive=True)
resc0 = sp.simplify(a**4 * sch.subs(r, a * rv))
resc1 = sp.limit(a**8 * a**4 * lm.subs(r, a * rv), a, 0)
check("GR hole: rescaled invariant a^4 C^2 at the edge = 48 m^2/(a^2 r_v^6), diverges as a -> 0",
      sp.simplify(resc0 - 48 * m**2 / (a**2 * rv**6)) == 0)
check("with the q/r^4 term it diverges faster, as a^-8 (limit of a^8 x rescaled invariant is finite, nonzero)",
      sp.simplify(resc1 - 300 * q**2 / rv**12) == 0, str(resc1))

# ---------------------------------------------------------------- 4. the ceiling as horizon masses (A7)
print("\n4. Inflation ceiling (S2) against the horizon mass at reheating")
V_H0 = 4 / 3 * np.pi * (c / cn.H0)**3
n_hub = cn.V_obs / V_H0
print(f"  today's Hubble volumes inside our particle horizon: (chi_0 H0/c)^3 = {n_hub:.3f}")
for T in (4e-3, 1e-2, 0.1):
    H_reh = 1.66 * np.sqrt(cn.gstar(T)) * T**2 / cn.M_Pl_GeV / cn.hbar_GeV_s          # 1/s, as in closing_numbers.py
    MHr = c**3 / (2 * G * H_reh) / Msun
    rel = cn.M_lim(T) / MHr / n_hub - 1
    check(f"M_lim = M_H(T_reh) (chi_0 H0/c)^3 at T_reh = {T * 1e3:g} MeV", abs(rel) < 1e-3,
          f"M_H = {MHr:.4g} Msun, M_lim = {cn.M_lim(T):.4g} Msun, relative difference {rel:.1e}")
H4 = 1.66 * np.sqrt(cn.gstar(4e-3)) * 4e-3**2 / cn.M_Pl_GeV / cn.hbar_GeV_s
plant("the same identity with the distance to last scattering in place of chi_0",
      abs(cn.M_lim(4e-3) / (c**3 / (2 * G * H4) / Msun) / ((cn.chi_star * Mpc * cn.H0 / c)**3) - 1) < 1e-3)

# ---------------------------------------------------------------- 5. floor: domain, direction, bounce (B(c), A9)
print("\n5. Contraction floor (S3)")
k0 = cn.hubble_Mpc / cn.chi_need
print(f"  coefficient (c/H0)/chi_need = {k0:.4f}; the bound is empty below X = {k0**3:.4f}")
check("floor's X^(-1/3) coefficient is the closing's 0.33", abs(k0 - 0.33) < 0.005, f"{k0:.4f}")
fl = log("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+(?P<P>[\d.]+) Gyr\s+(?P<F>[\d.]+) Gyr")
check("more radiation in the parent (F = 1) raises the floor above pure matter (F -> infinity)",
      float(fl["F"]) > float(fl["P"]), f"{fl['F']} > {fl['P']} Gyr")


def bounce_integrals():
    # substitution x = 1 + u^2 removes the inverse-square-root endpoint
    Im = quad(lambda u: 2 * u * (1 + u * u)**-0.5 * ((1 - (1 + u * u)**-3)**-0.5 - 1), 0, np.inf, limit=400)[0]
    Ir = quad(lambda u: 2 * u * ((1 - (1 + u * u)**-4)**-0.5 - 1), 0, np.inf, limit=400)[0]
    Jm = quad(lambda u: 2 * u * (1 + u * u)**0.5 * ((1 - (1 + u * u)**-3)**-0.5 - 1), 0, np.inf, limit=400)[0]
    Jr = quad(lambda u: 2 * u * (1 + u * u) * ((1 - (1 + u * u)**-4)**-0.5 - 1), 0, np.inf, limit=400)[0]
    return Im, Ir, Jm, Jr


Im, Ir, Jm, Jr = bounce_integrals()
print(f"  integrals: I_matter {Im:.4f}, I_radiation {Ir:.4f}, J_matter {Jm:.4f}, J_radiation {Jr:.4f}")
# direct check of the matter formula: chi with the bounce factor from a_b, minus GR from 0, out to 1000 a_b
direct = (quad(lambda x: x**-0.5 * (1 - x**-3)**-0.5, 1, 2, limit=400)[0]
          + quad(lambda x: x**-0.5 * (1 - x**-3)**-0.5, 2, 1000, limit=400)[0] - 2 * 1000**0.5)
tail = quad(lambda x: x**-0.5 * ((1 - x**-3)**-0.5 - 1), 1000, np.inf)[0]
check("matter: direct integration from the bounce reproduces I - 2", abs(direct + tail - (Im - 2)) < 1e-6,
      f"{direct + tail:.6f} vs {Im - 2:.6f}")
plant("the same with the GR stretch from a = 0 left out", abs(direct + tail + 2 - (Im - 2)) < 1e-6)
for T_b in (4.0, 40.0):
    rho_b = rho_rad(T_b, 10.75 if T_b < 10 else g_lat(T_b))
    H_b = np.sqrt(8 * np.pi * G * rho_b / 3)
    a_m = (cn.Om * cn.rho_crit / rho_b)**(1 / 3)
    a_r = (cn.gs0 / (10.75 if T_b < 10 else g_lat(T_b)))**(1 / 3) * cn.T0_GeV / (T_b * 1e-3)
    dchi_m, dchi_r = c / (H_b * a_m) * (Im - 2) / kpc, c / (H_b * a_r) * (Ir - 1) / kpc
    dt_m, dt_r = (Jm - 2 / 3) / H_b, (Jr - 0.5) / H_b
    print(f"  bounce at {T_b:g} MeV: horizon change {dchi_m:+.3g} kpc (matter), {dchi_r:+.3g} kpc (radiation); "
          f"time change {dt_m:+.3g} s, {dt_r:+.3g} s; largest |change| / chi_need = "
          f"{max(abs(dchi_m), abs(dchi_r)) / (cn.chi_need * 1000):.1e}")
    if T_b == 4.0:
        check("the factor 1 - rho/rho_b changes chi by under 10 kpc for a 4 MeV bounce", max(abs(dchi_m), abs(dchi_r)) < 10)
        check("and the floor's time by under a second", max(abs(dt_m), abs(dt_r)) < 1)

# matter and radiation mixed at the bounce: the matter fixes a_b, so the pure-matter case is the widest
T_b = 4.0
rho_b = rho_rad(T_b, 10.75)
H_b = np.sqrt(8 * np.pi * G * rho_b / 3)
worst = 0.0
for wm in (1.0, 0.75, 0.5, 0.25, 0.1, 0.01):
    wr = 1 - wm
    E = lambda x: wm * x**-3 + wr * x**-4
    bump = quad(lambda u: 2 * u / ((1 + u * u)**2 * np.sqrt(E(1 + u * u))) * ((1 - E(1 + u * u))**-0.5 - 1), 0, np.inf, limit=400)[0]
    gr = quad(lambda x: 1 / (x * x * np.sqrt(E(x))), 0, 1, limit=400)[0]
    a_b = (cn.Om * cn.rho_crit / (wm * rho_b))**(1 / 3)
    d = c / (H_b * a_b) * (bump - gr) / kpc
    worst = max(worst, abs(d))
    print(f"  4 MeV bounce, matter share {wm:4.2f} of rho_b: horizon change {d:+.3f} kpc")
check("every mix of matter and radiation at a 4 MeV bounce shortens chi by under 6 kpc", worst < 6, f"largest {worst:.2f} kpc")

# ---------------------------------------------------------------- 6. region width (A10)
print("\n6. Width of the parent region that shaped our sky")
w = (cn.chi_0 + cn.chi_need) / cn.chi_0
print(f"  (chi_0 + chi_need)/chi_0 = ({cn.chi_0:.1f} + {cn.chi_need:.1f})/{cn.chi_0:.1f} = {w:.4f}, cubed {w**3:.3f}")
print(f"  MiMo's reading 2 chi_need / D = 2 x {cn.chi_need:.1f}/{cn.chi_star:.1f} = {2 * cn.chi_need / cn.chi_star:.4f}"
      " (a diameter over a radius; it agrees only by coincidence)")
check("the letter's 1.96 is a radius over a radius", abs(w - 1.96) < 0.005)

# ---------------------------------------------------------------- 7. second-pass points (letter_mimo_pass2.md)
print("\n7. Points raised in MiMo's second pass")
Gs, cs, Ms, rb_ = sp.symbols("G c M rho_b", positive=True)
Rs = 2 * Gs * Ms / cs**2
M_cc = sp.solve(sp.Eq(3 * Ms / (4 * sp.pi * Rs**3), rb_), Ms)[0]
M_H_sym = cs**3 / (2 * Gs * sp.sqrt(sp.Rational(8, 3) * sp.pi * Gs * rb_))
check("Carr-Coley: mean density 3M/(4 pi R_S^3) = rho_b gives exactly M_H(rho_b)", sp.simplify(M_cc - M_H_sym) == 0, str(M_cc))
plant("the same with R_S = GM/c^2", sp.simplify(sp.solve(sp.Eq(3 * Ms / (4 * sp.pi * (Gs * Ms / cs**2)**3), rb_), Ms)[0] - M_H_sym) == 0)
# horizon area of the LMYZ exterior against Schwarzschild, M = mu M_min, units M_min = 1 so alpha = 27/16
for mu in (1.0, 1.01, 2.0, 10.0, 3000.0):
    fr = lambda r: 1 - 2 * mu / r + (27 / 16) * mu**2 / r**4
    rr = np.linspace(0.3, 2.2 * mu + 1, 200001)
    vals = fr(rr)
    neg = np.where(vals <= 0)[0]
    r_plus = brentq(fr, rr[neg[-1]], rr[neg[-1]] + (rr[1] - rr[0])) if len(neg) else float(rr[np.argmin(vals)])
    print(f"  M = {mu:g} M_min: outer horizon area / Schwarzschild area = {(r_plus / (2 * mu))**2:.6f}")
    if mu == 1.0:
        check("at the threshold the area ratio is MiMo's 9/16", abs((r_plus / 2)**2 - 9 / 16) < 1e-3, f"{(r_plus / 2)**2:.4f}")
    if mu == 2.0:
        check("at twice the threshold the Bekenstein-Hawking formula is within 6%", (r_plus / 4)**2 > 0.94)

print(f"\nfailures: {fails}")
raise SystemExit(1 if fails else 0)
