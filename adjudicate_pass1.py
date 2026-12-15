#!/usr/bin/env python3
"""Arithmetic for adjudicating the outside referee passes on the letter's claims (13 Dec 2026).

Claims: pitch_prompt_pass1.md. Each block takes one objection from a referee pass, states it in one
line, and prints the number that decides it. Plants (P) must pass; deliberate failures (D) must be
caught, which shows the check can fail.
"""
import numpy as np
import sympy as sp

fails = 0
def check(name, ok, detail=""):
    global fails
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        fails += 1
def caught(name, wrong_passes, detail=""):
    global fails
    print(f"  {name} caught: {'YES' if not wrong_passes else 'NO'}  {detail}")
    if wrong_passes:
        fails += 1

G = 6.67430e-11; c = 2.99792458e8; hbar = 1.054571817e-34; kB = 1.380649e-23
Msun = 1.98847e30; Mpc = 3.0856775814913673e22; MeV = 1.602176634e-13; T0 = 2.7255

print("O1 (C3a). Objection: LQC has rho_c = 3/(8 pi G gamma^2 l_p^2), so alpha = 3/(2 pi G rho_c) fails.")
gam = 0.2375
rho_LMY = np.sqrt(3) / (32 * np.pi**2 * gam**3)          # G = hbar = 1, the paper's own value
alpha_LMY = 16 * np.sqrt(3) * np.pi * gam**3
rho_obj = 3 / (8 * np.pi * gam**2)
gap = 4 * np.sqrt(3) * np.pi * gam                        # LQC area gap, units of l_p^2
print(f"  objection's rho_c / paper's rho_c = {rho_obj/rho_LMY:.6f}; area gap 4 sqrt3 pi gamma = {gap:.6f}")
check("P rho_c = 3/(8 pi G gamma^2 Delta), Delta the area gap, gives the paper's rho_c",
      abs(3 / (8 * np.pi * gam**2 * gap) / rho_LMY - 1) < 1e-12)
check("P alpha = 3/(2 pi G rho_c) with the paper's own rho_c and alpha",
      abs(3 / (2 * np.pi * rho_LMY) / alpha_LMY - 1) < 1e-12)
caught("D same relation with the objection's rho_c", abs(3 / (2 * np.pi * rho_obj) / alpha_LMY - 1) < 1e-3)

print("\nO2 (C3d). Objection: H_max^2 = (4 pi G/3) rho_c, so M_min = (8 sqrt2/(3 sqrt3)) c^3/(2 G H_max).")
rho_b = 1.0
H2 = lambda rho: (8 * np.pi / 3) * rho * (1 - rho / rho_b)
rr = np.linspace(0, 1, 2000001)
i = np.argmax(H2(rr)); Hmax = np.sqrt(H2(rr[i])); Hcl = np.sqrt(8 * np.pi / 3 * rho_b)
alpha = 3 / (2 * np.pi * rho_b); Mmin = 4 / (3 * np.sqrt(3)) * np.sqrt(alpha)
print(f"  peak at rho = {rr[i]:.6f} rho_b; H_max/H_cl(rho_b) = {Hmax/Hcl:.6f} "
      f"(letter 1/2; objection 1/sqrt2 = {1/np.sqrt(2):.6f})")
check("P H_max = c/sqrt(alpha)", abs(Hmax * np.sqrt(alpha) - 1) < 1e-9)
check("P M_min = (8/(3 sqrt3)) c^3/(2 G H_max)", abs(8 / (3 * np.sqrt(3)) / (2 * Hmax) / Mmin - 1) < 1e-9)
check("P M_min = (16/(3 sqrt3)) c^3/(2 G H_cl)", abs(16 / (3 * np.sqrt(3)) / (2 * Hcl) / Mmin - 1) < 1e-12)
caught("D objection's coefficient 8 sqrt2/(3 sqrt3)",
       abs(8 * np.sqrt(2) / (3 * np.sqrt(3)) / (2 * Hmax) / Mmin - 1) < 1e-3)

print("\nO3 (C2). Objection: the Einstein-Straus edge criterion depends on density contrast and initial radius.")
print("  Junction: the vacuole mass is the dust removed, M = (4 pi/3) rho R^3; the edge is comoving.")
rng = np.random.default_rng(2)
w1 = w2 = 0.0
for _ in range(1000):
    rho = 10**rng.uniform(-5, 5); R = 10**rng.uniform(-3, 3)
    M = 4 * np.pi / 3 * rho * R**3; H = np.sqrt(8 * np.pi * rho / 3)
    w1 = max(w1, abs(2 * M / R / (R * H)**2 - 1))
    MH = 1 / (2 * H)                                       # c^3/(2GH), G = c = 1
    w2 = max(w2, abs((M / MH) / (R * H)**3 - 1))
check("P 2GM/(c^2 R) = (R H/c)^2 at the edge, any rho and R", w1 < 1e-12, f"max rel diff {w1:.1e}")
check("P M/M_H = (R H/c)^3, so M > M_H iff R > c/H", w2 < 1e-12, f"max rel diff {w2:.1e}")

print("\nO4 (C4). Objection: a 5e7 Msun hole re-enters in the matter era, so about 5.5 minutes.")
H100 = 100e3 / Mpc
rho_crit_h1 = 3 * H100**2 / (8 * np.pi * G)
omega_g = (np.pi**2 / 15) * (kB * T0)**4 / (hbar * c)**3 / c**2 / rho_crit_h1
omega_r = omega_g * (1 + 0.22710 * 3.044); omega_m = 0.1430
zeq = omega_m / omega_r - 1
Heq = H100 * np.sqrt(omega_m * (1 + zeq)**3 + omega_r * (1 + zeq)**4)
MHeq = c**3 / (2 * G * Heq) / Msun
te = G * 5e7 * Msun / c**3
print(f"  omega_gamma = {omega_g:.4e}; z_eq = {zeq:.0f}; horizon mass at equality = {MHeq:.2e} Msun")
print(f"  5e7 Msun: M_H(t) = c^3 t/G reaches it at t = {te:.0f} s, horizon mass {MHeq/5e7:.1e} times smaller than at equality")
check("P omega_gamma = 2.47e-5 for T0 = 2.7255 K", abs(omega_g / 2.4728e-5 - 1) < 2e-3, f"{omega_g:.5e}")
check("5e7 Msun re-enters deep in the radiation era", MHeq / 5e7 > 1e6)

print("\nO5 (C6). Objection: the conformal Weyl square scales as Omega^-2, so no divergence follows.")
t, r, th, ph, Ms = sp.symbols('t r theta phi M', real=True)
X = [t, r, th, ph]
f = 1 - 2 * Ms / r
def weyl_sq(Om):
    gd = [-f * Om**2, Om**2 / f, r**2 * Om**2, r**2 * sp.sin(th)**2 * Om**2]
    gi = [1 / x for x in gd]
    n = 4
    Gam = [[[sp.Rational(1, 2) * gi[a] * ((sp.diff(gd[a], X[cc]) if a == b else 0)
                                          + (sp.diff(gd[a], X[b]) if a == cc else 0)
                                          - (sp.diff(gd[b], X[a]) if b == cc else 0))
             for cc in range(n)] for b in range(n)] for a in range(n)]
    def Rup(a, b, cc, d):
        e = sp.diff(Gam[a][d][b], X[cc]) - sp.diff(Gam[a][cc][b], X[d])
        return e + sum(Gam[a][cc][k] * Gam[k][d][b] - Gam[a][d][k] * Gam[k][cc][b] for k in range(n))
    Rdn = {}
    for a in range(n):
        for b in range(n):
            for cc in range(n):
                for d in range(n):
                    Rdn[a, b, cc, d] = gd[a] * Rup(a, b, cc, d)
    Ric = [[sum(Rup(a, b, a, d) for a in range(n)) for d in range(n)] for b in range(n)]
    Rs = sum(gi[b] * Ric[b][b] for b in range(n))
    g = lambda x, y: gd[x] if x == y else 0
    C2 = 0
    for a in range(n):
        for b in range(n):
            for cc in range(n):
                for d in range(n):
                    Cabcd = (Rdn[a, b, cc, d]
                             - sp.Rational(1, 2) * (g(a, cc) * Ric[b][d] - g(a, d) * Ric[b][cc]
                                                    - g(b, cc) * Ric[a][d] + g(b, d) * Ric[a][cc])
                             + Rs / 6 * (g(a, cc) * g(b, d) - g(a, d) * g(b, cc)))
                    C2 += Cabcd**2 * gi[a] * gi[b] * gi[cc] * gi[d]
    return sp.lambdify((t, r, th, Ms), C2, "numpy")
pts = [(0.3, 5.0, 1.1, 1.0), (1.7, 3.2, 0.7, 0.8), (-0.9, 9.0, 2.0, 1.3)]
flat = weyl_sq(sp.Integer(1))
Om_expr = (1 + t**2 / 4) * (1 + r / 3)
Om_num = sp.lambdify((t, r), Om_expr, "numpy")
resc = weyl_sq(Om_expr)
okP = all(abs(flat(*p) / (48 * p[3]**2 / p[1]**6) - 1) < 1e-10 for p in pts)
check("P Schwarzschild Weyl square = 48 M^2/r^6", okP)
okS = all(abs(resc(*p) / (Om_num(p[0], p[1])**-4 * 48 * p[3]**2 / p[1]**6) - 1) < 1e-9 for p in pts)
check("P metric Omega^2 g: Weyl square = Omega^-4 x 48 M^2/r^6 (Omega depends on t and r)", okS,
      "; ".join(f"ratio {resc(*p)/(48*p[3]**2/p[1]**6):.6g} vs Omega^-4 {Om_num(p[0],p[1])**-4:.6g}" for p in pts))
caught("D objection's Omega^-2", all(abs(resc(*p) / (Om_num(p[0], p[1])**-2 * 48 * p[3]**2 / p[1]**6) - 1) < 1e-6
                                     for p in pts))
print("  Vacuole edge at R = a r_v, conformal metric g/a^2: Weyl square = a^4 x 48 M^2/(a r_v)^6 = 48 M^2/(a^2 r_v^6)")
for a in (1e-1, 1e-2, 1e-3, 1e-4):
    print(f"    a = {a:.0e}: {a**4 * 48 / (a**6):.3e} (M = r_v = 1)")

print("\nO6 (C8). Objection: S_BH(1e4 Msun) = 1.0e77 k_B, so one hole is 4e-11 of the photon+neutrino entropy.")
S = lambda M: 4 * np.pi * G * (M * Msun)**2 / (hbar * c)
s0 = (2 * np.pi**2 / 45) * (43 / 11) * (kB * T0 / (hbar * c))**3       # per m^3
check("P S_BH(1 Msun) = 1.05e77", abs(S(1) / 1.0495e77 - 1) < 2e-3, f"{S(1):.4e}")
check("P s_0 = 2891 per cm^3", abs(s0 / 1e6 / 2891 - 1) < 2e-3, f"{s0/1e6:.1f}")
print(f"  S_BH(1e4 Msun) = {S(1e4):.3e} k_B; S_BH(1e5 Msun) = {S(1e5):.3e} k_B")
caught("D entropy linear in M (S(1e4) = 1e4 S(1))", abs(1e4 * S(1) / S(1e4) - 1) < 1e-3)
for M, n in ((1e4, 1e-6), (1e5, 1e-4)):
    print(f"  seeds {M:.0e} Msun at {n:.0e}/Mpc^3: n S_BH / s_0 = {n * S(M) / (s0 * Mpc**3):.3g} (same volume)")

print("\nO7 (C3f). Objection: rho ~ 1.9e19 kg/m^3 means a radiation temperature of 0.6-0.8 GeV.")
rho_need = 1.941e19
for gs in (1.0, 2.0, 10.75, 17.25, 61.75):
    T = (rho_need * c**2 * 30 / (np.pi**2 * gs) * (hbar * c)**3)**0.25 / MeV
    print(f"  g* = {gs:5.2f}: T = {T:.0f} MeV")

print("\n=== Objections new in the self-attack pass (pitch_m31f_pass2.md) ===")
print("\nO8 (C6). Pass 2: raising four indices gives Omega^-8, so the Weyl square scales as Omega^-6.")
caught("D pass-2 Omega^-6", all(abs(resc(*p) / (Om_num(p[0], p[1])**-6 * 48 * p[3]**2 / p[1]**6) - 1) < 1e-6
                                for p in pts))
print("  (raising four indices gives Omega^-8, but C~_abcd already carries Omega^2: net Omega^-6 on C^abcd, Omega^-4 on C^2)")

print("\nO9 (C5). Pass 2: rho_m/rho_r ~ a_eq/a_e, so the letter's f_m (a_e/a_eq) is inverted;"
      " and 2e-12 misses the full-grown relic.")
H0s = 67.36e3 / Mpc; h = 0.6736
Om, Orr = omega_m / h**2, omega_r / h**2
OL = 1 - Om - Orr
Hof = lambda a: H0s * np.sqrt(Om / a**3 + Orr / a**4 + OL)
aeq = Orr / Om
from scipy.optimize import brentq
from scipy.integrate import quad
rho_m0 = 2.775e11 * omega_m                               # Msun/Mpc^3 (comoving)
for M, n in ((1e4, 1e-6), (1e5, 1e-4), (5e7, 1e-4)):
    ae = brentq(lambda a: c**3 / (2 * G * Hof(a)) - M * Msun, 1e-14, aeq)   # re-entry: M_H(a_e) = M
    te_num = quad(lambda a: 1 / (a * Hof(a)), 0, ae, limit=200)[0]
    ratio = (Om / ae**3) / (Orr / ae**4)
    fm = n * M / rho_m0
    print(f"  M = {M:.0e}: a_e/a_eq = {ae/aeq:.3e}; rho_m/rho_r at a_e = {ratio:.3e}; t_e = {te_num:.4g} s; "
          f"f_m (a_e/a_eq) = {fm*ae/aeq:.2e}; pass-2 form f_m (a_eq/a_e) = {fm*aeq/ae:.2e}")
check("P rho_m/rho_r = a/a_eq (matter dilutes one power of a slower)",
      abs((Om / (1e-3 * aeq)**3) / (Orr / (1e-3 * aeq)**4) / 1e-3 - 1) < 1e-12)

print("\nO10 (C7). Pass 2: LRD numbers are comoving, so divide by the dark-matter density at z = 4-9.")
rho_dm0 = 2.775e11 * 0.1200
for z in (4, 9):
    nM = 1e-4 * 1e5
    f_same = nM / rho_dm0                                  # comoving / comoving
    f_prop = nM * (1 + z)**3 / (rho_dm0 * (1 + z)**3)      # proper / proper
    f_mix = nM / (rho_dm0 * (1 + z)**3)                    # comoving / proper (pass 2)
    print(f"  z = {z}: comoving/comoving {f_same:.3e}; proper/proper {f_prop:.3e}; pass-2 mix {f_mix:.3e}")
check("P fraction of a conserved population is the same at every epoch", abs(f_same / f_prop - 1) < 1e-12)

print(f"\nplant failures: {fails}")
