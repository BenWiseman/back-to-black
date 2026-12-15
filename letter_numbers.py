"""Numbers for the letter "Black holes older than the Big Bang" that no earlier log gives (14 Dec 2026).

Earlier logs carry most of the letter's numbers (swiss_bounce.log, pitch_numbers.log,
radiation_estimate.log, adjudicate_pass1.log, ideation_routes.log, ideation_routes2.log,
closing_numbers.log). This script reproduces a few of them as plants and adds:
  N1  threshold mass against bounce temperature, and the temperatures that pass 1e4 and 1e5 Msun
  N2  census at the little-red-dot density read at source, 1e-5 per comoving Mpc^3
      (Matthee et al. 2024, arXiv 2306.05448, abstract): dark-matter share, entropy, heat at re-entry
  N3  that census against the closing paragraph's inflation ceiling (X and the contraction floor)
  N4  Eddington growth: a 100 Msun seed born at z = 30, and the seed at the bang that QSO1 needs
Cosmology as in ideation_routes.py: H0 = 67.4, Omega_m = 0.315, T_cmb = 2.7255 K, N_eff = 3.046.
"""
import numpy as np
from scipy.integrate import quad

G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
kB = 1.380649e-23
Msun = 1.98847e30
Mpc = 3.0856775814913673e22
Gyr = 3.15576e16
eV = 1.602176634e-19
m_p = 1.67262192e-27
sigma_T = 6.6524587321e-29

H0 = 67.4e3 / Mpc
h = 0.674
Om = 0.315
Oc = 0.120 / h**2
Tcmb = 2.7255
Neff = 3.046
rho_crit = 3 * H0**2 / (8 * np.pi * G)
rho_gamma = (np.pi**2 / 15) * (kB * Tcmb)**4 / (hbar * c)**3 / c**2
Og = rho_gamma / rho_crit
Or = Og * (1 + 0.2271 * Neff)
OL = 1 - Om - Or
gs0 = 2 + (7 / 8) * 2 * 3 * (4 / 11)
s0 = (2 * np.pi**2 / 45) * gs0 * (kB * Tcmb / (hbar * c))**3        # entropy density today, k_B per m^3
rho_m0 = Om * rho_crit
rho_dm0 = Oc * rho_crit
a_eq = Or / Om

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

def rho_of_T(T_MeV, g):
    u = (np.pi**2 / 30) * g * (T_MeV * 1e6 * eV)**4 / (hbar * c)**3
    return u / c**2

def M_H(rho):                      # mass inside the classical Hubble sphere at density rho, Msun
    return c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun

def M_min(T_MeV, g, coeff=16 / (3 * np.sqrt(3))):
    return coeff * M_H(rho_of_T(T_MeV, g))

def S_BH(M_sun):                   # Bekenstein-Hawking entropy in k_B
    return 4 * np.pi * G * (M_sun * Msun)**2 / (hbar * c)

def E(a):
    return Or / a**4 + Om / a**3 + OL

def age_Gyr(z):
    return quad(lambda a: 1 / (a * H0 * np.sqrt(E(a))), 0, 1 / (1 + z), limit=400, epsrel=1e-11)[0] / Gyr

def t_of_a_rad(a):                 # radiation + matter, exact Friedmann integral, seconds
    return quad(lambda x: 1 / (x * H0 * np.sqrt(E(x))), 0, a, limit=400, epsrel=1e-12)[0]

print("PLANTS")
check("K1 M_min at T_b = 4 MeV, g* 10.75, swiss_bounce.log gives 2.884e4 Msun", M_min(4.0, 10.75), 2.88e4, 2.89e4, "{:.4e}")
caught("K1 wrong (coefficient 8/(3 sqrt3), the H_max form used with H_cl)", M_min(4.0, 10.75, 8 / (3 * np.sqrt(3))), 2.88e4, 2.89e4)
check("K2 S_BH(1 Msun) = 1.049e77 k_B (pitch_numbers.log P3)", S_BH(1.0), 1.048e77, 1.050e77, "{:.4e}")
check("K3 census f_DM, 1e4 Msun at 1e-4/Mpc^3, pitch_numbers.log gives 3.003e-11",
      1e-4 * 1e4 * Msun / Mpc**3 / rho_dm0, 3.00e-11, 3.01e-11, "{:.4e}")
check("K4 entropy ratio, 1e4 Msun at 1e-6/Mpc^3, pitch_numbers.log gives 123",
      1e-6 / Mpc**3 * S_BH(1e4) / s0, 122.5, 123.5, "{:.1f}")
caught("K4 wrong (entropy linear in M)", 1e-6 / Mpc**3 * 1e4 * S_BH(1.0) / s0, 122.5, 123.5)
check("K5 re-entry t_e = GM/c^3 for 5e7 Msun, 246.3 s", G * 5e7 * Msun / c**3, 246.2, 246.4, "{:.2f} s")
from scipy.optimize import brentq
a_e = brentq(lambda a: t_of_a_rad(a) - G * 5e7 * Msun / c**3, 1e-12, 1e-6, xtol=1e-20)
check("K6 a_e/a_eq at re-entry of 5e7 Msun, adjudicate_pass1.log O9 gives 1.099e-5", a_e / a_eq, 1.09e-5, 1.11e-5, "{:.4e}")
t_edd = sigma_T * c / (4 * np.pi * G * m_p) / Gyr
tau = t_edd * 0.1 / 0.9
check("K7 e-folding time at eps = 0.1, 50.1 Myr", tau * 1e3, 50.0, 50.2, "{:.2f} Myr")
t_q = age_Gyr(7.04)
check("K8 age at z = 7.04, ideation_routes.log F gives 0.7529 Gyr", t_q, 0.7524, 0.7534, "{:.4f} Gyr")
check("K9 QSO1 seed at the bang, eps = 0.1, ideation_routes.log F gives 14.7 Msun", 5e7 * np.exp(-t_q / tau), 14.6, 14.8, "{:.2f}")

print("\nN1: THRESHOLD AGAINST BOUNCE TEMPERATURE (g* 10.75 below 100 MeV)")
for T, g in [(4.0, 10.75), (4.1, 10.75), (10.0, 10.75), (150.0, 17.25), (1000.0, 61.75)]:
    rb = rho_of_T(T, g)
    print(f"  T_b = {T:7.1f} MeV (g* {g:5.2f}): rho_b = {rb:.3e} kg/m^3, M_H = {M_H(rb):.4e}, M_min = {M_min(T, g):.4e} Msun")
for M in [1e4, 1e5]:
    T = brentq(lambda T: M_min(T, 10.75) - M, 1.0, 99.0)
    print(f"  M_min = {M:.0e} Msun at T_b = {T:.3f} MeV: every heavier hole comes through any hotter bounce")
rb = 2e19
R_H = c / np.sqrt(8 * np.pi * G * rb / 3)
print(f"  example rho_b = 2e19 kg/m^3: classical Hubble radius {R_H / 1e3:.3f} km, M_min {3.0792 * M_H(rb):.3f} Msun, "
      f"its Schwarzschild radius {2 * G * 3.0792 * M_H(rb) * Msun / c**2 / 1e3:.3f} km")

print("\nN2: CENSUS AT n = 1e-5 PER COMOVING Mpc^3 (Matthee et al. 2024, abstract)")
n = 1e-5 / Mpc**3
for M in [1e4, 1e5, 5e7]:
    f_dm = n * M * Msun / rho_dm0
    f_m = n * M * Msun / rho_m0
    ent = n * S_BH(M) / s0
    a_e = brentq(lambda a: t_of_a_rad(a) - G * M * Msun / c**3, 1e-14, 1e-4, xtol=1e-22)
    print(f"  M = {M:.0e} Msun: f_DM = {f_dm:.3e} (3e-9 bound / f_DM = {3e-9 / f_dm:.3g}); entropy / photons+neutrinos = "
          f"{ent:.3e}; t_e = {G * M * Msun / c**3:.4g} s; heat at re-entry <= f_m a_e/a_eq = {f_m * a_e / a_eq:.2e}")

print("\nN3: THAT CENSUS AGAINST THE INFLATION CEILING OF closing_numbers.log")
# ceiling at T_reh (closing_numbers.log L1): 3.0128e5 (4 MeV/T)^2 Msun while g* = 10.75
V_obs = 1.1853e13                                                   # Mpc^3, closing_numbers.log K3
for M in [1e4, 1e5]:
    m_tot = 1e-5 * V_obs * M
    for T in [4.1, 5.96]:
        X = m_tot / (3.0128e5 * (4.0 / T)**2)
        floor = 10.848 * (1 - 0.3274 * X**(-1 / 3))**3
        print(f"  seeds of {M:.0e} Msun: total {m_tot:.3e} Msun; T_reh {T} MeV: X = {X:.3e}; "
              f"floor {floor:.3f} Gyr; whole history {13.7907 + floor:.3f} Gyr")

print("\nN4: EDDINGTON GROWTH (eps = 0.1, duty cycle 1)")
t30 = age_Gyr(30.0)
for z_seed, M_seed in [(30.0, 100.0), (20.0, 100.0), (25.0, 100.0)]:
    ts = age_Gyr(z_seed)
    print(f"  {M_seed:.0f} Msun seed born at z = {z_seed:.0f} (t = {ts:.4f} Gyr) reaches {M_seed * np.exp((t_q - ts) / tau):.3e} Msun by z = 7.04")
print(f"  QSO1 needs, at the Eddington limit, a seed at the bang of {5e7 * np.exp(-t_q / tau):.2f} Msun; "
      f"a seed born at z = 30 of {5e7 * np.exp(-(t_q - t30) / tau):.1f} Msun")

print(f"\nplant failures: {fails}")
