#!/usr/bin/env python3
"""Numbers for the 13 Dec 2026 paper pitch (PAPER_PITCH_20261213.md).

A. Re-entry time. In the radiation era H = 1/(2t), so the horizon mass is
   M_H(t) = c^3/(2 G H) = c^3 t / G. A relic of mass M rejoins the universe
   when M_H(t) = M, at t_e = G M / c^3: the time a primordial hole of the same
   mass would form.
B. Census. Mass fraction f_m = n M / rho_m for seed holes at the little-red-dot
   number density n (review 2512.03130: 1e-6 to 1e-4 per Mpc^3 at z ~ 4-9),
   and as a fraction of dark matter, f_DM = f_m * omega_m / omega_c, against
   the CMB accretion ceiling f_PBH < 3e-9 near 1e4 Msun (Serpico et al. 2020,
   2002.10771, abstract).
C. Entropy. Bekenstein-Hawking entropy of the relics per comoving Mpc^3
   against the entropy of today's photons and neutrinos.
D. Spectral distortion. Upper estimate of the energy a relic population
   disturbs at re-entry, as a fraction of the radiation: f_m * (a_e/a_eq),
   taking the whole relic mass as disturbance energy (an overestimate).

Plants: P1 M_H(1 s) = 2.0302e5 Msun (parent_feeding.log P2); P2 rho_crit =
2.7754e11 h^2 Msun/Mpc^3; P3 S_BH(1 Msun) = 1.05e77 k_B; P4 s_0 = 2891 per cm^3
(T0 = 2.7255 K, g*s = 43/11). Deliberate failures: D1 M_H = c^3 t/(2G) must
fail P1; D2 entropy linear in M must fail P3.
"""
import numpy as np

G = 6.67430e-11; c = 2.99792458e8; hbar = 1.054571817e-34; kB = 1.380649e-23
Msun = 1.98847e30; Mpc = 3.0856775814913673e22; yr = 3.15576e7
h = 0.6736; omega_m = 0.1430; omega_c = 0.1200      # Planck 2018 TT,TE,EE+lowE+lensing
T0 = 2.7255

fails = 0
def check(name, ok, detail):
    global fails
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        fails += 1

def M_H_of_t(t):        return c**3 * t / G
def M_H_wrong(t):       return c**3 * t / (2 * G)          # D1
def S_BH(M):            return 4 * np.pi * G * M**2 / (hbar * c)    # in units of k_B
def S_wrong(M):         return 4 * np.pi * G * M * Msun / (hbar * c)  # D2: linear in M

print("PLANTS")
check("P1 M_H(1 s) = 2.0302e5 Msun", abs(M_H_of_t(1.0) / Msun / 2.0302e5 - 1) < 1e-4,
      f"{M_H_of_t(1.0)/Msun:.5e}")
d1 = abs(M_H_wrong(1.0) / Msun / 2.0302e5 - 1) < 1e-4
print(f"  D1 (factor 2 wrong) caught by P1: {'YES' if not d1 else 'NO'}")
if d1: fails += 1
H100 = 100e3 / Mpc
rho_crit_h2 = 3 * H100**2 / (8 * np.pi * G) / Msun * Mpc**3
check("P2 rho_crit = 2.7754e11 h^2 Msun/Mpc^3", abs(rho_crit_h2 / 2.7754e11 - 1) < 1e-3,
      f"{rho_crit_h2:.5e}")
check("P3 S_BH(1 Msun) = 1.05e77 k_B", abs(S_BH(Msun) / 1.05e77 - 1) < 0.01,
      f"{S_BH(Msun):.4e}")
d2 = abs(S_wrong(10 * Msun) / (100 * 1.05e77) - 1) < 0.01
print(f"  D2 (entropy linear in M) caught at 10 Msun: {'YES' if not d2 else 'NO'}")
if d2: fails += 1
gs = 43 / 11
s0_cm3 = (2 * np.pi**2 / 45) * gs * (kB * T0 / (hbar * c))**3 / 1e6
check("P4 s_0 = 2891 per cm^3", abs(s0_cm3 / 2891 - 1) < 0.002, f"{s0_cm3:.1f}")

rho_m = rho_crit_h2 * omega_m                    # Msun per comoving Mpc^3
s0_Mpc = s0_cm3 * (Mpc * 100)**3                  # k_B per comoving Mpc^3
print(f"\n  rho_m = {rho_m:.4e} Msun/Mpc^3,  s_0 = {s0_Mpc:.4e} k_B/Mpc^3")

print("\nA. RE-ENTRY TIME t_e = G M / c^3 (radiation era)")
for M in (1e4, 1e5, 5e7, 1e10):
    te = G * M * Msun / c**3
    print(f"  M = {M:.0e} Msun   t_e = {te:.4g} s  ({te/60:.3g} min, {te/3600:.3g} h)")

print("\nB. CENSUS: seeds at the little-red-dot number density")
print("   n [Mpc^-3]  M [Msun]   f_m (of matter)   f_DM (of dark matter)   ceiling/f_DM")
for n in (1e-6, 1e-4):
    for M in (1e4, 1e5, 5e7):
        fm = n * M / rho_m
        fdm = fm * omega_m / omega_c
        print(f"   {n:.0e}      {M:.0e}    {fm:.3e}         {fdm:.3e}              {3e-9/fdm:.3g}")
print("   (ceiling 3e-9 is quoted near 1e4 Msun only; its value at 5e7 Msun is not read)")

print("\nC. ENTROPY of the relics per comoving Mpc^3 over photons + neutrinos today")
for n in (1e-6, 1e-4):
    for M in (1e4, 1e5, 5e7):
        print(f"   n = {n:.0e}, M = {M:.0e}:  S_relics/S_light = {n*S_BH(M*Msun)/s0_Mpc:.3g}")

print("\nD. DISTURBED ENERGY at re-entry, upper estimate f_m * a_e/a_eq")
# radiation era: a proportional to t^(1/2); t_eq ~ 5.1e4 yr (order-one accuracy is enough here)
t_eq = 5.1e4 * yr
for n, M in ((1e-4, 1e5), (1e-6, 5e7), (1e-4, 5e7)):
    fm = n * M / rho_m
    te = G * M * Msun / c**3
    print(f"   n = {n:.0e}, M = {M:.0e}: t_e = {te:.3g} s, a_e/a_eq = {np.sqrt(te/t_eq):.3g}, "
          f"fraction <= {fm*np.sqrt(te/t_eq):.2g}  (FIRAS mu limit ~ 1e-4)")

print(f"\nplant failures: {fails}")
