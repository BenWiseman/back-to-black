"""Numbers for the staged fold 1 of letter_bh_older.tex (14 Dec 2026), answering the MiniMax referee passes.
Sections
  F1  effective relativistic species g*(T) for free standard-model particles (exact Bose/Fermi integrals;
      hadron gas of pions below the 155 MeV crossover, free quarks and gluons above it)
  F2  survival threshold M_min(T_b) with that g*, and the scaling formula quoted in the text
  F3  GW230529: lowest bounce temperature with g*(T) solved self-consistently, and with g* = 61.75
  F4  matter-radiation equality: the largest relic that re-enters while radiation dominates
Same cosmology and constants as letter_numbers_extra.py. Every check has a deliberate wrong version that
must be caught.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
kB = 1.380649e-23
eV = 1.602176634e-19
Msun = 1.98847e30
Mpc = 3.0856775814913673e22
H0 = 67.4e3 / Mpc
Om = 0.315
Tcmb = 2.7255
Neff = 3.046
rho_crit = 3 * H0**2 / (8 * np.pi * G)
rho_gamma = (np.pi**2 / 15) * (kB * Tcmb)**4 / (hbar * c)**3 / c**2
Or = rho_gamma / rho_crit * (1 + 0.2271 * Neff)
OL = 1 - Om - Or
THR = 16 / (3 * np.sqrt(3))
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")


def caught(name, wrong_passes):
    global fails
    fails += wrong_passes
    print(f"  deliberate failure, {name}: {'NOT CAUGHT' if wrong_passes else 'caught'}")


LEPTONS = [("photon", 2, 0.0, -1), ("e", 4, 0.511, 1), ("mu", 4, 105.66, 1), ("tau", 4, 1776.86, 1),
           ("nu", 6, 0.0, 1)]
HADRONS = [("pi+-", 2, 139.57, -1), ("pi0", 1, 134.98, -1)]
PARTONS = [("u", 12, 2.2, 1), ("d", 12, 4.7, 1), ("s", 12, 93.5, 1), ("c", 12, 1270.0, 1), ("b", 12, 4180.0, 1),
           ("gluon", 16, 0.0, -1)]
T_QCD = 155.0


def g_star(T, species=None):
    sp = species if species is not None else LEPTONS + (HADRONS if T < T_QCD else PARTONS)
    tot = 0.0
    for _, g, m, s in sp:
        x = m / T
        f = lambda y: y * y * np.sqrt(y * y + x * x) / (np.exp(np.sqrt(y * y + x * x)) + s)
        tot += g / (2 * np.pi**2) * quad(f, 0, 60 + 2 * x, limit=200)[0]
    return tot / (np.pi**2 / 30)


def rho_of_T(T_MeV, g):
    return (np.pi**2 / 30) * g * (T_MeV * 1e6 * eV)**4 / (hbar * c)**3 / c**2


def T_of_rho(rho, g):
    return (rho * c**2 * (hbar * c)**3 * 30 / (np.pi**2 * g))**0.25 / (1e6 * eV)


def M_min(rho):
    return THR * c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun


def rho_for(m):
    return 3 / (8 * np.pi * G) * (c**3 / (2 * G * m * Msun / THR))**2


print("F1: free-particle g*(T)")
table = {T: g_star(T) for T in [1.0, 4.0, 6.8, 30.0, 100.0, 150.0, 250.0, 300.0, 1000.0]}
for T, g in table.items():
    print(f"  g*({T:7.1f} MeV) = {g:7.3f}")
g_udsg = g_star(250.0, LEPTONS + [p for p in PARTONS if p[0] in ("u", "d", "s", "gluon")])
print(f"  u, d, s, gluons and leptons only (no c, b, tau) at 250 MeV: {g_udsg:.3f} (textbook 61.75)")
check("g*(4 MeV) = 10.75 to 0.01", abs(table[4.0] - 10.75) < 0.01, f"{table[4.0]:.4f}")
check("g*(150 MeV) about 17", 16.5 < table[150.0] < 17.5, f"{table[150.0]:.3f}")
check("g*(1 GeV) between 62 and 77", 62.0 < table[1000.0] < 77.0, f"{table[1000.0]:.3f}")
caught("photons, electrons and neutrinos only at 150 MeV pass 'about 17'",
       16.5 < g_star(150.0, LEPTONS[:2] + LEPTONS[4:]) < 17.5)

print("\nF2: threshold against bounce temperature")
coef = M_min(rho_of_T(4.0, 10.75))
print(f"  M_min(4 MeV, g* 10.75) = {coef:.1f} Msun; text: 2.9e4 (4 MeV/T_b)^2 (10.75/g*)^(1/2) Msun")
check("coefficient 28841 (letter_numbers_extra K1)", abs(coef - 28841) < 1, f"{coef:.1f}")
for T in [4.0, 6.8, 150.0, 1000.0]:
    g = table[T]
    exact = M_min(rho_of_T(T, g))
    formula = coef * (4.0 / T)**2 * (10.75 / g)**0.5
    print(f"  T_b = {T:6.1f} MeV, g* {g:6.2f}: M_min = {exact:.4g} Msun (formula {formula:.4g}); "
          f"with g* 61.75: {M_min(rho_of_T(T, 61.75)):.4g}")
    check(f"formula equals the direct value at {T} MeV", abs(formula / exact - 1) < 1e-9, "")
check("1 GeV threshold is about 0.2 Msun for any g* from 61.75 to 76.4",
      0.15 <= M_min(rho_of_T(1000.0, table[1000.0])) and M_min(rho_of_T(1000.0, 61.75)) < 0.25,
      f"{M_min(rho_of_T(1000.0, table[1000.0])):.4f} to {M_min(rho_of_T(1000.0, 61.75)):.4f}")
caught("a 1/T scaling reproduces the 1 GeV value",
       abs(coef * (4.0 / 1000.0) * (10.75 / table[1000.0])**0.5 - M_min(rho_of_T(1000.0, table[1000.0]))) < 0.05)

print("\nF3: GW230529 bounce temperature, if its 2.5-4.5 Msun primary is a black hole")
for m in [4.5, 2.5]:
    r = rho_for(m)
    T_sc = brentq(lambda T: T_of_rho(r, g_star(T)) - T, 160.0, 600.0)
    print(f"  m = {m} Msun: rho_b > {r:.4e} kg/m^3; T_b > {T_of_rho(r, 61.75):.1f} MeV (g* 61.75), "
          f"{T_sc:.1f} MeV (free g*(T) solved, g* {g_star(T_sc):.2f}), {T_of_rho(r, 50.0):.1f} MeV (g* 50)")
    check(f"self-consistent value rounds with 61.75 value to the same 2 figures at {m} Msun",
          round(T_sc, -1) == round(T_of_rho(r, 61.75), -1), f"{T_sc:.1f}")
caught("g* 10.75 above the crossover gives the text's 210-280",
       abs(T_of_rho(rho_for(4.5), 10.75) - 210) < 10)

print("\nF4: matter-radiation equality")
a_eq = Or / Om
E = lambda a: np.sqrt(Or / a**4 + Om / a**3 + OL)
t_eq = quad(lambda a: 1 / (a * H0 * E(a)), 0, a_eq, epsrel=1e-12)[0]
M_eq = c**3 * t_eq / G / Msun
print(f"  z_eq = {1 / a_eq - 1:.1f}; t_eq = {t_eq:.4e} s = {t_eq / 3.15576e7:.0f} yr; c^3 t_eq/G = {M_eq:.4e} Msun")
check("every relic below ~3e17 Msun re-enters before equality", 2.5e17 < M_eq < 3.5e17, f"{M_eq:.3e}")
t_mat = 2 / (3 * H0 * np.sqrt(Om)) * a_eq**1.5
caught("matter-only age formula at equality gives the same mass", abs(c**3 * t_mat / G / Msun / M_eq - 1) < 0.05)

print(f"\nfailures: {fails}")
