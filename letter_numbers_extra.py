"""Numbers the letter draft needs that letter_numbers.log and closing_numbers.log do not print (14 Dec 2026).
Sections
  PLANTS  reproduce earlier logged values, each with a deliberate wrong version that must be caught
  E1  GW230529: bounce density and temperature if its 2.5-4.5 Msun primary is a black hole and the
      bounce density is universal (M_min <= m)
  E2  relic seeds for the little red dots against the inflation ceiling: X and inflation's share of the
      comoving horizon the microwave sky needs
  E3  contraction floors with our own Lambda in the parent, with and without entropy made at the bounce
Same cosmology as closing_numbers.py (copied so this file runs alone).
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
Gyr = 3.15576e16
GeV = 1.602176634e-10
hbar_GeV_s = 6.582119569e-25
hbarc_GeV_m = 1.973269804e-16
M_Pl_GeV = 1.220890e19
H0 = 67.4e3 / Mpc
Om = 0.315
Tcmb = 2.7255
Neff = 3.046
rho_crit = 3 * H0**2 / (8 * np.pi * G)
rho_gamma = (np.pi**2 / 15) * (kB * Tcmb)**4 / (hbar * c)**3 / c**2
Or = rho_gamma / rho_crit * (1 + 0.2271 * Neff)
OL = 1 - Om - Or
T0_GeV = kB * Tcmb / GeV
H0_GeV = hbar_GeV_s * H0
Msun_GeV = Msun * c**2 / GeV
gs0 = 2 + (7 / 8) * 2 * 3 * (4 / 11)
s0 = (2 * np.pi**2 / 45) * gs0 * (T0_GeV / hbarc_GeV_m)**3
THR = 16 / (3 * np.sqrt(3))

fails = 0


def check(name, val, lo, hi, fmt="{:.4g}"):
    global fails
    ok = lo <= val <= hi
    fails += not ok
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  " + fmt.format(val))


def caught(name, val, lo, hi):
    global fails
    ok = not (lo <= val <= hi)
    fails += not ok
    print(f"  {name} caught: {'YES' if ok else 'NO'}  ({val:.4g})")


def rho_of_T(T_MeV, g):
    u = (np.pi**2 / 30) * g * (T_MeV * 1e6 * eV)**4 / (hbar * c)**3
    return u / c**2


def T_of_rho(rho, g):
    u = rho * c**2
    return (u * (hbar * c)**3 * 30 / (np.pi**2 * g))**0.25 / (1e6 * eV)


def M_H(rho):
    return c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun


def rho_for_Mmin(m_sun, coeff=THR):
    MH = m_sun / coeff * Msun
    return 3 / (8 * np.pi * G) * (c**3 / (2 * G * MH))**2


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


E_lcdm = lambda a: Or / a**4 + Om / a**3 + OL


def chi_int(a1, E):
    return quad(lambda a: c / (a * a * H0 * np.sqrt(E(a))), 0, a1, limit=400, epsrel=1e-11)[0] / Mpc


def t_int(a1, E):
    return quad(lambda a: 1 / (a * H0 * np.sqrt(E(a))), 0, a1, limit=400, epsrel=1e-11)[0] / Gyr


chi_star = quad(lambda a: c / (a * a * H0 * np.sqrt(E_lcdm(a))), 1 / 1090.9, 1, limit=400, epsrel=1e-11)[0] / Mpc
chi_0 = chi_int(1.0, E_lcdm)
chi_need = chi_star - (chi_0 - chi_star)
V_obs = 4 / 3 * np.pi * (chi_0 * Mpc)**3
hubble_Mpc = c / H0 / Mpc


def M_lim(T_reh):
    return 0.75 * T_reh * s0 * V_obs * np.exp(-3 * N_required(T_reh)) / Msun_GeV


def floor(E, chi=None):
    chi = chi_need if chi is None else chi
    a_c = brentq(lambda a: chi_int(a, E) - chi, 1e-3, 50.0, xtol=1e-14)
    return t_int(a_c, E)


print("PLANTS")
check("K1 M_min at 4 MeV, g* 10.75 = 2.8841e4 Msun (letter_numbers.log K1)",
      THR * M_H(rho_of_T(4.0, 10.75)), 2.8836e4, 2.8846e4, "{:.5g}")
caught("K1 wrong (4/(3 sqrt3) for 16/(3 sqrt3))", 4 / (3 * np.sqrt(3)) * M_H(rho_of_T(4.0, 10.75)), 2.8836e4, 2.8846e4)
check("K2 rho_b for M_min = 2.956 Msun is 2e19 kg/m^3 (letter_numbers.log N1 example)",
      rho_for_Mmin(2.956), 1.999e19, 2.001e19, "{:.4e}")
caught("K2 wrong (rho proportional to 1/M, not 1/M^2)", 2e19 * (2.956 / 2.5), 2.7e19, 2.9e19)
check("K3 T_of_rho inverts rho_of_T at 150 MeV, g* 17.25", T_of_rho(rho_of_T(150.0, 17.25), 17.25), 149.999, 150.001, "{:.4f}")
check("K4 pure-matter floor 10.848 Gyr (closing_numbers.log K6)", floor(lambda a: Om / a**3), 10.84, 10.86, "{:.3f}")
check("K5 F = 1 with our Lambda, 12.072 Gyr (ideation_routes2.log line 64)", floor(E_lcdm), 12.06, 12.08, "{:.3f}")
caught("K5 wrong (Lambda dropped)", floor(lambda a: Or / a**4 + Om / a**3), 12.06, 12.08)
check("K6 X for 1e4 Msun seeds at 4.1 MeV = 4.133e6 (letter_numbers.log N3)",
      1e-5 * V_obs / Mpc**3 * 1e4 / M_lim(4.1e-3), 4.128e6, 4.138e6, "{:.4e}")

print("\nE1: GW230529 PRIMARY AS A BLACK HOLE, WITH ONE BOUNCE DENSITY FOR COSMOLOGY AND COLLAPSE")
print("  rho_b >= rho(M_min = m); temperature for g* 61.75 (free quarks and gluons, valid above ~155 MeV)")
print("  and g* 17.25 (hadron gas, valid below it), to show which is self-consistent")
for m in [2.5, 3.0, 4.5, 5.0]:
    rb = rho_for_Mmin(m)
    T61 = T_of_rho(rb, 61.75)
    T17 = T_of_rho(rb, 17.25)
    print(f"  m = {m:3.1f} Msun: rho_b >= {rb:.3e} kg/m^3; T_b >= {T61:6.1f} MeV (g* 61.75, "
          f"{'consistent' if T61 > 155 else 'INCONSISTENT'}) or {T17:6.1f} MeV (g* 17.25, "
          f"{'consistent' if T17 < 155 else 'INCONSISTENT'})")
for g in [40.0, 50.0]:
    print(f"  spread near the crossover, g* = {g:.0f}: T_b >= {T_of_rho(rho_for_Mmin(4.5), g):.1f} MeV (4.5 Msun), "
          f"{T_of_rho(rho_for_Mmin(2.5), g):.1f} MeV (2.5 Msun)")

print("\nE2: SEEDS FOR THE LITTLE RED DOTS AGAINST THE INFLATION CEILING")
n_LRD = 1e-5
for Mseed in [1e4, 1e5]:
    total = n_LRD * V_obs / Mpc**3 * Mseed
    for T in [4.1, 5.96]:
        X = total / M_lim(T * 1e-3)
        share = hubble_Mpc * X**(-1 / 3)
        print(f"  seeds of {Mseed:.0e} Msun, T_reh {T:4.2f} MeV: total {total:.4e} Msun, X = {X:.4e}; inflation's share "
              f"at most {share:.2f} Mpc of {chi_need:.1f} Mpc = {100 * share / chi_need:.3f} per cent")

print("\nE3: CONTRACTION FLOORS WITH OUR OWN LAMBDA IN THE PARENT (r = 1)")
f_pm = floor(lambda a: Om / a**3)
f_pmL = floor(lambda a: Om / a**3 + OL)
f_rm = floor(lambda a: Or / a**4 + Om / a**3)
f_rmL = floor(E_lcdm)
print(f"  no Lambda: F -> infinity {f_pm:.3f} Gyr; F = 1 {f_rm:.3f} Gyr")
print(f"  our Lambda: F -> infinity {f_pmL:.3f} Gyr; F = 1 {f_rmL:.3f} Gyr")

print(f"\nplant failures: {fails}")
