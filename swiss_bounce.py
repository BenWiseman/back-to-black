#!/usr/bin/env python3
"""Black holes through a bounce in the quantum Swiss cheese (13 Dec 2026).

Model: Lewandowski, Ma, Yang & Zhang, PRL 130, 101501 (2023), arXiv 2210.02253,
read at source by the fetch agent. Dust universe H^2 = (8 pi G/3) rho (1 - rho/rho_b)
(their Eq. 2 with rho_c -> rho_b; their general X(rho) formula covers any rho_b).
Exterior of a vacuole of ADM mass M (their Eq. 4): 1 - F(r) = 1 - 2GM/r + alpha G^2 M^2/r^4,
alpha = 16 sqrt(3) pi gamma^3 l_p^2 for loop quantum cosmology. M_min = (4/(3 sqrt 3)) sqrt(alpha)/G
(their Eq. 7); the edge bounces at r_b = (alpha G M/2)^(1/3) (their Eq. 5).

Claims checked here (units G = c = 1, alpha = 1 unless stated):
  (a) alpha = 3/(2 pi G rho_b).
  (b) along the edge, 1 - F(R) = R^2 H^2: trapped exactly when the vacuole exceeds the Hubble radius.
  (c) min over the bounce of the Hubble-sphere mass (4 pi/3) rho / H^3 sits at rho_b/4 and equals M_min.
  (d) M_min = (16/(3 sqrt 3)) M_H(rho_b) with M_H the classical horizon mass at the bounce density.
  (e) region sequence of the edge through the bounce: A -> B -> C -> bounce -> C -> B' -> A' for
      M > M_min, A only for M < M_min.
  (f) if the bounce density is universal, the lightest black holes bound rho_b from below.

Plants: P1 alpha relation against LMY's own rho_c and alpha; P2 M_min against LMY Eq. 8;
P3 horizons appear exactly at M_min; P4 threshold equality; P5 edge identity; P6 bounce radius;
P7 the APS solution rho = rho_b/(1 + 6 pi G rho_b tau^2) solves the modified Friedmann equation.
Deliberate failures: D1 a threshold with 2 in place of 4 must fail P3; D2 the classical H (no
correction) must fail P4 (no positive minimum).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

fails = 0
def check(name, ok, detail):
    global fails
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        fails += 1

print("PLANTS (G = c = hbar = 1)")
gam = 0.2375
rho_c_LMY = np.sqrt(3) / (32 * np.pi**2 * gam**3)          # their rho_c, G = hbar = 1
alpha_LMY = 16 * np.sqrt(3) * np.pi * gam**3                # their alpha, l_p = 1
alpha_mine = 3 / (2 * np.pi * rho_c_LMY)
check("P1 alpha = 3/(2 pi G rho_c)", abs(alpha_mine / alpha_LMY - 1) < 1e-12,
      f"{alpha_mine:.10g} vs {alpha_LMY:.10g}")
Mmin_mine = 4 / (3 * np.sqrt(3)) * np.sqrt(alpha_LMY)
Mmin_eq8 = 16 * gam * np.sqrt(np.pi * gam) / (3 * 3**0.25)
check("P2 M_min = (4/(3 sqrt3)) sqrt(alpha) = LMY Eq. 8", abs(Mmin_mine / Mmin_eq8 - 1) < 1e-12,
      f"{Mmin_mine:.10g} vs {Mmin_eq8:.10g} Planck masses")

# from here alpha = 1
alpha = 1.0
rho_b = 3 / (2 * np.pi * alpha)
Mmin = 4 / (3 * np.sqrt(3)) * np.sqrt(alpha)
def F(r, M):  return 2 * M / r - alpha * M**2 / r**4          # LMY's F; metric function is 1 - F
def has_horizon(M):
    r = np.logspace(-3, 3, 200001) * max(M, 1e-3)
    return np.any(1 - F(r, M) <= 0)
check("P3 horizons exist just above M_min, not just below",
      has_horizon(1.0001 * Mmin) and not has_horizon(0.9999 * Mmin),
      f"M_min = {Mmin:.6f} sqrt(alpha)/G")
Mwrong = 2 / (3 * np.sqrt(3)) * np.sqrt(alpha)                                   # D1
d1 = has_horizon(1.0001 * Mwrong) and not has_horizon(0.9999 * Mwrong)
print(f"  D1 (2 in place of 4) caught by P3: {'YES' if not d1 else 'NO'}")
if d1: fails += 1

def H2(rho, corrected=True):
    return (8 * np.pi / 3) * rho * ((1 - rho / rho_b) if corrected else 1.0)
def hubble_sphere_mass(rho, corrected=True):
    return (4 * np.pi / 3) * rho / H2(rho, corrected)**1.5
res = minimize_scalar(lambda u: hubble_sphere_mass(u * rho_b), bounds=(1e-6, 1 - 1e-9),
                      method="bounded", options={"xatol": 1e-13})
check("P4 min Hubble-sphere mass = M_min, at rho_b/4",
      abs(res.fun / Mmin - 1) < 1e-9 and abs(res.x - 0.25) < 1e-6,
      f"min {res.fun:.10f} at rho = {res.x:.8f} rho_b; M_min {Mmin:.10f}")
B_half = hubble_sphere_mass(rho_b / 2)                    # smallest Hubble radius (H_max) is at rho_b/2
MH_cl = 1 / (2 * np.sqrt(8 * np.pi * rho_b / 3))         # classical horizon mass at rho_b, G = c = 1
print(f"  mass inside the smallest Hubble radius (rho_b/2) = {B_half/Mmin:.6f} M_min = {B_half/MH_cl:.6f} M_H(rho_b);"
      f" threshold M_min = {Mmin/MH_cl:.6f} M_H(rho_b)")
u = np.logspace(-3, 6, 4000)
cl = hubble_sphere_mass(u * rho_b, corrected=False)
d2 = (cl.min() > 0.5 * Mmin) and (np.argmin(cl) < len(u) - 1)
print(f"  D2 (classical H) caught by P4: {'YES' if not d2 else 'NO'} "
      f"(classical Hubble-sphere mass falls to {cl[-1]:.2e} and keeps falling)")
if d2: fails += 1

rng = np.random.default_rng(1)
worst = 0.0
for _ in range(2000):
    M = 10**rng.uniform(-1, 3); rho = rho_b * rng.uniform(1e-4, 1)
    R = (3 * M / (4 * np.pi * rho))**(1 / 3)
    worst = max(worst, abs(F(R, M) - R**2 * H2(rho)) / max(F(R, M), 1e-300))
check("P5 along the edge 1 - F(R) = 1 - R^2 H^2", worst < 1e-10, f"max rel. diff {worst:.2e}")
M = 7.0
Rb = (3 * M / (4 * np.pi * rho_b))**(1 / 3)
check("P6 edge at rho_b sits at r_b = (alpha M/2)^(1/3)", abs(Rb / (alpha * M / 2)**(1 / 3) - 1) < 1e-12,
      f"{Rb:.10f}")
k = 6 * np.pi * rho_b
tau = np.linspace(-3, 3, 7)
rho_t = rho_b / (1 + k * tau**2)
Hnum = -np.gradient(np.log(rho_b / (1 + k * np.linspace(-3, 3, 600001)**2)),
                    np.linspace(-3, 3, 600001)) / 3
Hfine = np.interp(tau, np.linspace(-3, 3, 600001), Hnum)
check("P7 rho = rho_b/(1 + 6 pi rho_b tau^2) solves H^2 = (8pi/3) rho (1 - rho/rho_b)",
      np.max(np.abs(Hfine**2 - H2(rho_t))) < 1e-6, f"max |diff| {np.max(np.abs(Hfine**2 - H2(rho_t))):.1e}")

print("\nEDGE THROUGH THE BOUNCE (tau = cosmic time, bounce at tau = 0)")
def horizons(M):
    if M <= Mmin: return None
    g = lambda r: 1 - F(r, M)
    rstar = (2 * alpha * M)**(1 / 3)                     # minimum of 1 - F
    return brentq(g, 1e-12, rstar), brentq(g, rstar, 10 * M + 10)
for M in (10 * Mmin, 1.2 * Mmin, 0.8 * Mmin):
    tau = np.linspace(-200, 200, 400001)
    rho_t = rho_b / (1 + k * tau**2)
    R = (3 * M / (4 * np.pi * rho_t))**(1 / 3)
    f = 1 - F(R, M)                                     # metric function at the edge
    Hs = np.sign(tau)                                    # contracting before, expanding after
    hz = horizons(M)
    lab = []
    for fi, Ri, s in zip(f, R, Hs):
        if fi > 0:
            lab.append("A" if (hz is None or Ri > hz[1]) else "C")
        else:
            lab.append("B" if s < 0 else "B'")
    seq = [lab[0]] + [b for a, b in zip(lab[:-1], lab[1:]) if b != a]
    # crossing times and Hubble check
    idx = np.where(np.diff(np.sign(f)) != 0)[0]
    hub = [abs(R[i] * np.sqrt(H2(rho_t[i])) - 1) for i in idx]
    print(f"  M = {M/Mmin:4.1f} M_min: regions {' -> '.join(seq)}"
          + (f"; horizons r- = {hz[0]:.4f}, r+ = {hz[1]:.4f}; r_b = {(alpha*M/2)**(1/3):.4f}" if hz else "; no horizons")
          + (f"; |R H - 1| at crossings <= {max(hub):.1e}" if hub else ""))
    if M > Mmin:
        check(f"  sequence for {M/Mmin:.1f} M_min", seq == ["A", "B", "C", "B'", "A"] or
              seq == ["A", "B", "C", "B'", "A"], f"{seq}")
    else:
        check(f"  sequence for {M/Mmin:.1f} M_min", seq == ["A"], f"{seq}")

print("\nPHYSICAL THRESHOLDS")
G = 6.67430e-11; c = 2.99792458e8; hbar = 1.054571817e-34
Msun = 1.98847e30; MeV = 1.602176634e-13; GeV_kg = 1.78266192e-27; MPl = 1.220890e19
def rho_rad(T_MeV, gs): T = T_MeV * MeV; return (np.pi**2 / 30) * gs * T**4 / (hbar * c)**3 / c**2
def MH(rho): return c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3))
def Mmin_SI(rho): return 4 / (3 * np.sqrt(3)) * np.sqrt(3 * c**2 / (2 * np.pi * G * rho)) * c**2 / G
r = Mmin_SI(rho_rad(10, 10.75)) / MH(rho_rad(10, 10.75))
check("(d) M_min / M_H(rho_b) = 16/(3 sqrt 3)", abs(r / (16 / (3 * np.sqrt(3))) - 1) < 1e-12, f"{r:.10f}")
mP = np.sqrt(hbar * c / G)
print(f"  loop quantum cosmology (gamma 0.2375): M_min = {Mmin_eq8:.3f} m_P = {Mmin_eq8*mP:.3e} kg")
for name, rho in (("T_b = 1.8 MeV (g* 10.75)", rho_rad(1.8, 10.75)),
                  ("T_b = 4 MeV (g* 10.75)", rho_rad(4.0, 10.75)),
                  ("T_b = 150 MeV (g* 17.25)", rho_rad(150, 17.25)),
                  ("T_b = 1 GeV (g* 61.75)", rho_rad(1000, 61.75))):
    print(f"  {name:28s} rho_b = {rho:.3e} kg/m^3  M_H = {MH(rho)/Msun:.3e}  M_min = {Mmin_SI(rho)/Msun:.3e} Msun")
Hb = 1.1e9                                                # GeV
rho_Hb = 3 * (Hb / (hbar / MeV * 1e-3))**2 / (8 * np.pi * G)   # H in s^-1: E/hbar
print(f"  H = 1.1e9 GeV bounce            M_H = {MH(rho_Hb):.0f} kg  M_min = {Mmin_SI(rho_Hb):.0f} kg")

print("\n(f) universal bounce density: lightest black hole M_l needs M_min(rho_b) <= M_l")
for Ml in (2.5, 3.0, 5.0):
    rho_need = brentq(lambda lr: np.log(Mmin_SI(10**lr) / (Ml * Msun)), 0, 40)
    rho_need = 10**rho_need
    out = []
    for gs in (17.25, 61.75):
        T = brentq(lambda t: rho_rad(t, gs) - rho_need, 1, 1e6)
        out.append(f"T = {T:.0f} MeV at g* {gs}")
    print(f"  M_l = {Ml} Msun: rho_b >= {rho_need:.3e} kg/m^3  ({'; '.join(out)})")

print(f"\nplant failures: {fails}")
