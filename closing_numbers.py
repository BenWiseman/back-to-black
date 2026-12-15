"""Numbers for the letter's closing paragraph (14 Dec 2026).

Ben, 14 Dec: "close the letter with it" (R1 + R2 of IDEATION_20261213.md).

Sections
  PLANTS  reproduce ideation_routes.log / ideation_routes2.log values; each with a deliberate wrong
          version that must be caught
  L1  inflation after the bounce as a ceiling on the TOTAL relic mass in our visible universe
      (the relic mass drops out), against the reheating floor from nucleosynthesis and against the
      black hole at the centre of our Galaxy
  L2  relics X times heavier than that ceiling leave inflation at most (c/H0) X^(-1/3) of the
      comoving horizon; the contraction floor, total age and region size as functions of X
  L3  census case (abundance UNVERIFIED at source): how far above the ceiling it sits

Same cosmology and helper functions as ideation_routes2.py (copied so this file runs alone):
H0 = 67.4, Omega_m = 0.315, T_cmb = 2.7255 K, N_eff = 3.046, Omega_b h^2 = 0.0224, Omega_c h^2 = 0.120.
Outside numbers: T_RH > 4.1 MeV (BBN alone), 4.3-4.7 MeV (Planck), de Salas et al., PRD 92, 123534
(2015), arXiv 1511.00672; T_RH > 5.96 MeV (BBN + CMB + galaxy surveys), Barbieri et al. 2025,
arXiv 2501.01369 (both abstracts read at source, 14 Dec). Sgr A*: 4.297e6 Msun (GRAVITY, MPE 2023).
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
kB = 1.380649e-23
Msun = 1.98847e30
Mpc = 3.0856775814913673e22
Gyr = 3.15576e16
GeV = 1.602176634e-10
hbar_GeV_s = 6.582119569e-25
hbarc_GeV_m = 1.973269804e-16
M_Pl_GeV = 1.220890e19

H0 = 67.4e3 / Mpc
h = 0.674
Om = 0.315
Tcmb = 2.7255
Neff = 3.046
rho_crit = 3 * H0**2 / (8 * np.pi * G)
rho_gamma = (np.pi**2 / 15) * (kB * Tcmb)**4 / (hbar * c)**3 / c**2
Og = rho_gamma / rho_crit
Or = Og * (1 + 0.2271 * Neff)
OL = 1 - Om - Or
T0_GeV = kB * Tcmb / GeV
H0_GeV = hbar_GeV_s * H0
Msun_GeV = Msun * c**2 / GeV
gs0 = 2 + (7 / 8) * 2 * 3 * (4 / 11)
s0 = (2 * np.pi**2 / 45) * gs0 * (T0_GeV / hbarc_GeV_m)**3          # per m^3
M_SgrA = 4.297e6                                                   # Msun

fails = 0
def check(name, val, lo, hi, fmt="{:.4g}"):
    global fails
    ok = lo <= val <= hi
    if not ok:
        fails += 1
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  " + fmt.format(val))

def caught(name, val, lo, hi):
    global fails
    ok = not (lo <= val <= hi)
    if not ok:
        fails += 1
    print(f"  {name} caught: {'YES' if ok else 'NO'}  ({val:.4g})")

def gstar(T):
    if T < 1e-4:  return 3.909
    if T < 0.1:   return 10.75
    if T < 1.0:   return 61.75
    if T < 100.0: return 86.25
    return 106.75

def N_required(T_reh):
    g = gstar(T_reh)
    H_e = 1.66 * np.sqrt(g) * T_reh**2 / M_Pl_GeV
    a_ratio = (gs0 / g)**(1 / 3) * T0_GeV / T_reh
    return np.log(a_ratio * H_e / H0_GeV)

def E_lcdm(a):
    return Or / a**4 + Om / a**3 + OL

def chi_int(a1, E):
    return quad(lambda a: c / (a * a * H0 * np.sqrt(E(a))), 0, a1, limit=400, epsrel=1e-11)[0] / Mpc

def t_int(a1, E):
    return quad(lambda a: 1 / (a * H0 * np.sqrt(E(a))), 0, a1, limit=400, epsrel=1e-11)[0] / Gyr

chi_star = quad(lambda a: c / (a * a * H0 * np.sqrt(E_lcdm(a))), 1 / 1090.9, 1, limit=400, epsrel=1e-11)[0] / Mpc
chi_0 = chi_int(1.0, E_lcdm)
chi_rec = chi_0 - chi_star
chi_need = chi_star - chi_rec
age_0 = t_int(1.0, E_lcdm)
V_obs = 4 / 3 * np.pi * (chi_0 * Mpc)**3
hubble_Mpc = c / H0 / Mpc

def M_lim(T_reh, power=3):
    """Most relic mass (Msun, counted at the start of inflation) that horizon-solving inflation
    reheating at T_reh can leave in our visible universe: (3/4) T_reh s0 V e^(-3 N_req)."""
    return 0.75 * T_reh * s0 * V_obs * np.exp(-power * N_required(T_reh)) / Msun_GeV

def floor_matter(chi_Mpc):
    """Pure-matter contraction (r = 1, F -> infinity), closed form: a_c = (chi H0 sqrt(Om)/(2c))^2,
    t = 2 a_c^(3/2) / (3 H0 sqrt(Om))."""
    a_c = (chi_Mpc * Mpc * H0 * np.sqrt(Om) / (2 * c))**2
    return 2 * a_c**1.5 / (3 * H0 * np.sqrt(Om)) / Gyr

E_rm = lambda a: Or / a**4 + Om / a**3                               # r = 1, F = 1, no vacuum energy
def floor_rm(chi_Mpc):
    a_c = brentq(lambda a: chi_int(a, E_rm) - chi_Mpc, 1e-3, 5.0, xtol=1e-14)
    return t_int(a_c, E_rm)

print("PLANTS")
check("K1 age today 13.77-13.81 Gyr (ideation_routes.log P1 13.7907)", age_0, 13.77, 13.81, "{:.4f} Gyr")
check("K2 chi_* - chi_rec = 13584.2 Mpc (ideation_routes.log B)", chi_need, 13583.7, 13584.7, "{:.1f} Mpc")
check("K3 observable volume 1.1853e13 Mpc^3 (ideation_routes2.log A3)", V_obs / Mpc**3, 1.1850e13, 1.1856e13, "{:.4e}")
n_rel_1e4 = M_lim(4e-3) / 1e4
check("K4 relics of 1e4 Msun that shut the window at 4 MeV, A3 gives 30.1", n_rel_1e4, 29.9, 30.3, "{:.2f}")
caught("K4 wrong (e^-2N for e^-3N)", M_lim(4e-3, power=2) / 1e4, 29.9, 30.3)
lgT = brentq(lambda x: M_lim(10**x) - 1e4, -4.0, 0.0)
check("K5 single 1e4 Msun relic crossing, A3 gives 21.96 MeV", 10**lgT * 1e3, 21.9, 22.0, "{:.2f} MeV")
check("K6 pure-matter floor closed form, B2 gives 10.848 Gyr", floor_matter(chi_need), 10.84, 10.86, "{:.3f} Gyr")
caught("K6 wrong (a_c linear in chi)", 2 * (chi_need * Mpc * H0 * np.sqrt(Om) / (2 * c))**1.5
       / (3 * H0 * np.sqrt(Om)) / Gyr, 10.84, 10.86)
check("K7 radiation + matter floor at F = 1, B gives 11.497 Gyr", floor_rm(chi_need), 11.49, 11.51, "{:.3f} Gyr")
check("K8 pure-matter floor numeric = closed form (ratio)",
      t_int(brentq(lambda a: chi_int(a, lambda b: Om / b**3) - chi_need, 1e-3, 5.0, xtol=1e-14),
            lambda b: Om / b**3) / floor_matter(chi_need), 0.9999, 1.0001, "{:.6f}")

print("\nL1: CEILING ON THE TOTAL RELIC MASS THAT HORIZON-SOLVING INFLATION AFTER THE BOUNCE LEAVES")
print("  M_lim = (3/4) T_reh s0 V_obs e^(-3 N_req(T_reh)), counted at the relics' mass when inflation began;")
print("  the relic mass drops out (same ceiling for 3, 1e4 or 1e9 Msun relics)")
for M in [3.0, 1e9]:
    MG = M * Msun_GeV
    n = 0.75 * 4e-3 / MG * s0 * V_obs * np.exp(-3 * N_required(4e-3))
    print(f"    check: relics of {M:.0e} Msun at 4 MeV: number {n:.3e}, mass {n * M:.4e} Msun")
print("  T_reh (MeV)   M_lim (Msun)   M_lim / Sgr A* (4.297e6 Msun)")
for T_MeV in [1.0, 2.0, 4.0, 4.1, 4.3, 4.7, 5.96, 10.0, 21.96, 100.0, 1000.0]:
    m = M_lim(T_MeV * 1e-3)
    print(f"  {T_MeV:9.2f}    {m:12.4e}    {m / M_SgrA:9.4f}")
slope = np.log(M_lim(1e-2) / M_lim(4e-3)) / np.log(1e-2 / 4e-3)
print(f"  slope d ln M_lim / d ln T_reh between 4 and 10 MeV: {slope:.4f} (expect -2 while g* is fixed)")
lgS = brentq(lambda x: M_lim(10**x) - M_SgrA, -4.0, 0.0)
print(f"  M_lim equals Sgr A* at T_reh = {10**lgS * 1e3:.3f} MeV; below 1/10 of Sgr A* above "
      f"{10**brentq(lambda x: M_lim(10**x) - 0.1 * M_SgrA, -4.0, 0.0) * 1e3:.3f} MeV")

print("\nL2: RELICS X TIMES THE CEILING: INFLATION'S SHARE OF THE HORIZON AND THE CONTRACTION FLOOR")
print(f"  chi_infl <= (c/H0) X^(-1/3), c/H0 = {hubble_Mpc:.1f} Mpc = {hubble_Mpc / chi_need:.4f} of chi_need")
# direct check of the identity: horizon made by N e-folds of inflation = c e^N / (a_e H_e)
T = 4e-3
g = gstar(T)
H_e = 1.66 * np.sqrt(g) * T**2 / M_Pl_GeV / hbar_GeV_s                # 1/s
a_e = (gs0 / g)**(1 / 3) * T0_GeV / T
for X in [10.0, 1e3]:
    N = N_required(T) - np.log(X) / 3
    chi_direct = c * np.exp(N) / (a_e * H_e) / Mpc
    check(f"K9 direct horizon of N_max e-folds = (c/H0) X^(-1/3) at X = {X:.0e} (ratio)",
          chi_direct / (hubble_Mpc * X**(-1 / 3)), 0.9999, 1.0001, "{:.6f}")
print("  X          chi_infl max   chi_contr min   floor pure matter   floor F = 1   total (pure matter)  region radius")
for X in [1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 4.0e5, 1e6, 1e9, np.inf]:
    chi_i = hubble_Mpc * X**(-1 / 3) if np.isfinite(X) else 0.0
    chi_c = chi_need - chi_i
    fm = floor_matter(chi_c)
    fr = floor_rm(chi_c)
    ratio = (chi_0 + chi_c) / chi_0
    print(f"  {X:8.1e}   {chi_i:9.1f} Mpc   {chi_c:9.1f} Mpc   {fm:9.3f} Gyr   {fr:9.3f} Gyr   "
          f"{age_0 + fm:9.3f} Gyr   {ratio:.4f} x ({ratio**3:.3f} x volume)")
print(f"  formula check, pure matter: 10.848 x (1 - {hubble_Mpc / chi_need:.4f} X^(-1/3))^3 is exact")
print(f"  particle horizon after the bang chi_0 = {chi_0:.1f} Mpc; chi_need / chi_0 = {chi_need / chi_0:.4f}")

print("\nL3: CENSUS CASE (LRD abundance 1e-6 to 1e-4 per Mpc^3 is UNVERIFIED at source)")
for n_c in [1e-6, 1e-4]:
    m_tot = n_c * V_obs / Mpc**3 * 1e4
    X4 = m_tot / M_lim(4e-3)
    X6 = m_tot / M_lim(5.96e-3)
    lgC = brentq(lambda x: M_lim(10**x) - m_tot, -7.0, 0.0)
    print(f"  1e4 Msun seeds at {n_c:.0e}/Mpc^3: total {m_tot:.3e} Msun; X = {X4:.2e} at 4 MeV, "
          f"{X6:.2e} at 5.96 MeV; ceiling meets it at T_reh = {10**lgC * 1e6:.2f} keV")

print("\nL4: CLOSED CURVATURE AS LARGE AS OURS MAY BE (|Omega_k| <= 2e-3, same comoving value both sides)")
print("  curvature enters as -|Omega_k| a^-2, a negative term, so it can only shorten the floor; by how much?")
for Ok in [2e-3, 5e-4]:
    E_mk = lambda a, Ok=Ok: Om / a**3 - Ok / a**2
    E_rmk = lambda a, Ok=Ok: Or / a**4 + Om / a**3 - Ok / a**2
    for name, E, base in [("pure matter", E_mk, floor_matter(chi_need)), ("F = 1", E_rmk, floor_rm(chi_need))]:
        a_c = brentq(lambda a: chi_int(a, E) - chi_need, 1e-3, 5.0, xtol=1e-14)
        t = t_int(a_c, E)
        print(f"  |Omega_k| = {Ok:.0e}, {name:11s}: floor {t:.3f} Gyr (flat {base:.3f}), change {100 * (t / base - 1):+.2f}%")

print(f"\nplant failures: {fails}")
