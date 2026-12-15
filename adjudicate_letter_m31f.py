"""Adjudicate the numerical objections in letter_m31f_pass1.md (MiniMax M3.1-Flash, pass 1, 14 Dec 2026).
Each block recomputes the disputed number from scratch and plants the objection's own arithmetic, which
must reproduce the objection's figure (so we know exactly which step differs).
"""
import numpy as np
from scipy.integrate import quad

G, c, hbar, kB, eV = 6.67430e-11, 2.99792458e8, 1.054571817e-34, 1.380649e-23, 1.602176634e-19
Msun, Mpc, Gyr = 1.98847e30, 3.0856775814913673e22, 3.15576e16
H0 = 67.4e3 / Mpc
Om, Tcmb, Neff = 0.315, 2.7255, 3.046
THR = 16 / (3 * np.sqrt(3))
fails = 0


def check(name, ok, detail):
    global fails
    fails += not ok
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")


def rho_T(T_MeV, g):
    return (np.pi**2 / 30) * g * (T_MeV * 1e6 * eV)**4 / (hbar * c)**3 / c**2


def T_rho(rho, g):
    return (rho * c**2 * (hbar * c)**3 * 30 / (np.pi**2 * g))**0.25 / (1e6 * eV)


def Mmin(rho):
    return THR * c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun


def rho_for(m):
    return 3 / (8 * np.pi * G) * (c**3 / (2 * G * m * Msun / THR))**2


print("O5: thresholds at 150 MeV and 1 GeV depend on g*")
for T, g_true in [(150.0, 17.25), (1000.0, 61.75)]:
    print(f"  T = {T:6.0f} MeV: M_min = {Mmin(rho_T(T, g_true)):.4g} Msun with g* {g_true} (letter); "
          f"{Mmin(rho_T(T, 10.75)):.4g} Msun with g* 10.75 (objection)")
check("objection's 20.5 and 0.46 reproduced by g* 10.75",
      abs(Mmin(rho_T(150.0, 10.75)) - 20.5) < 0.3 and abs(Mmin(rho_T(1000.0, 10.75)) - 0.46) < 0.01, "")

print("\nO6: GW230529 temperature depends on g*")
for m in [4.5, 2.5]:
    r = rho_for(m)
    print(f"  m = {m} Msun: rho_b = {r:.3e} kg/m^3; T = {T_rho(r, 61.75):.1f} MeV (g* 61.75, free quarks and gluons), "
          f"{T_rho(r, 10.75):.1f} MeV (g* 10.75, objection)")
check("objection's 320 and 430 MeV reproduced by g* 10.75",
      abs(T_rho(rho_for(4.5), 10.75) - 320) < 5 and abs(T_rho(rho_for(2.5), 10.75) - 430) < 5, "")

# g*(T) for free species, exact Bose/Fermi energy integrals; hadron gas below 155 MeV, quarks and gluons above
SPECIES_ALL = [("photon", 2, 0.0, -1), ("e", 4, 0.511, 1), ("mu", 4, 105.66, 1), ("tau", 4, 1776.86, 1),
               ("nu", 6, 0.0, 1)]
HADRONS = [("pi+-", 2, 139.57, -1), ("pi0", 1, 134.98, -1)]
PARTONS = [("u", 12, 2.2, 1), ("d", 12, 4.7, 1), ("s", 12, 93.5, 1), ("c", 12, 1270.0, 1), ("b", 12, 4180.0, 1),
           ("gluon", 16, 0.0, -1)]


def g_star(T, species=None):
    sp = species if species is not None else SPECIES_ALL + (HADRONS if T < 155.0 else PARTONS)
    tot = 0.0
    for _, g, m, s in sp:
        x = m / T
        integrand = lambda y: y * y * np.sqrt(y * y + x * x) / (np.exp(np.sqrt(y * y + x * x)) + s)
        tot += g / (2 * np.pi**2) * quad(integrand, 0, 60 + 2 * x, limit=200)[0]
    return tot / (np.pi**2 / 30)


for T in [4.0, 6.8, 150.0, 250.0, 1000.0]:
    print(f"  free-species g*({T:6.1f} MeV) = {g_star(T):6.2f}")
check("g* is about 10.75 at 4 MeV (sanity)", abs(g_star(4.0) - 10.75) < 0.1, f"{g_star(4.0):.3f}")
check("g* at 150 MeV is well above 10.75 (muons and pions)", g_star(150.0) > 14.0, f"{g_star(150.0):.2f}")
check("g* at 250 MeV and 1 GeV is near or above 61.75 (free quark-gluon plasma)",
      g_star(250.0) > 60.0 and g_star(1000.0) > 60.0, f"{g_star(250.0):.2f}, {g_star(1000.0):.2f}")
# deliberate failure: photons, electrons and neutrinos alone must NOT pass the 150 MeV test
g_wrong = g_star(150.0, SPECIES_ALL[:2] + SPECIES_ALL[4:])
print(f"  deliberate failure, photons + e + nu only at 150 MeV: {g_wrong:.2f} "
      f"({'caught' if not g_wrong > 14.0 else 'NOT CAUGHT'})")
fails += g_wrong > 14.0
print(f"  GW230529 with g* from this table: 4.5 Msun -> {T_rho(rho_for(4.5), g_star(250.0)):.1f} MeV, "
      f"2.5 Msun -> {T_rho(rho_for(2.5), g_star(250.0)):.1f} MeV; a smaller g* (lattice QCD near the crossover) "
      f"only raises these: g* 50 gives {T_rho(rho_for(4.5), 50):.1f} and {T_rho(rho_for(2.5), 50):.1f} MeV")

print("\nO9: visible volume and total seed mass")
V = 4 / 3 * np.pi * 14.4e3**3
print(f"  (4 pi/3)(14,400 Mpc)^3 = {V:.3e} Mpc^3 (objection: 1.25e22); seeds at 1e-5/Mpc^3: {1e-5 * V:.3e}; "
      f"total for 1e4 Msun each: {1e-5 * V * 1e4:.3e} Msun (letter: 1.2e12)")
check("objection's volume is 1e9 too large", abs(np.log10(1.25e22 / V) - 9) < 0.05, f"ratio {1.25e22 / V:.3e}")

print("\nO10: Bekenstein-Hawking entropy scales as M^2")
S1 = 4 * np.pi * G * Msun**2 / (hbar * c)
print(f"  S(1 Msun) = {S1:.4e} k_B; S(1e4 Msun) = {S1 * 1e8:.4e} k_B (letter 1.05e85); objection's x1e4 gives {S1 * 1e4:.3e}")
check("letter's 1.05e85 = S(1 Msun) x (1e4)^2", abs(S1 * 1e8 / 1.05e85 - 1) < 0.01, "")
s_gamma_nu = (2 * np.pi**2 / 45) * (2 + (7 / 8) * 2 * 3 * (4 / 11)) * (kB * Tcmb / (hbar * c))**3   # per m^3, units of k_B
s_seeds = 1e-5 / Mpc**3 * S1 * 1e8
print(f"  photon + neutrino entropy today: {s_gamma_nu * 1e-6:.1f} per cm^3; seeds of 1e4 Msun at 1e-5/Mpc^3: "
      f"{s_seeds * 1e-6:.3e} per cm^3; ratio {s_seeds / s_gamma_nu:.4g} (letter 1.2e3)")
check("same-volume ratio 1.2e3 for 1e4 Msun seeds", abs(s_seeds / s_gamma_nu / 1.235e3 - 1) < 0.01, "")

print("\nO11: radiation inside the Hubble sphere at re-entry")
# radiation era: H = 1/(2t), Hubble radius c/H = 2ct, rho = 3/(32 pi G t^2)
t = 1.0
M_HS = 4 / 3 * np.pi * 3 / (32 * np.pi * G * t**2) * (2 * c * t)**3
M_ct = 4 / 3 * np.pi * 3 / (32 * np.pi * G * t**2) * (c * t)**3
print(f"  mass inside c/H = 2ct: {M_HS / (c**3 * t / G):.4f} c^3 t/G; inside ct (objection): {M_ct / (c**3 * t / G):.4f} c^3 t/G")
check("Hubble-sphere mass equals c^3 t/G, so a relic at re-entry equals the radiation in its own Hubble sphere (ratio 1, "
      "not 8); the letter's 1e-16 is the mean over the universe", abs(M_HS / (c**3 * t / G) - 1) < 1e-12, "")

print("\nO13: the counterexample hole of 1.2e22 Msun at t = 6.2e16 s")
E = lambda a: (8.5e-5 / a**4 + Om / a**3 + (1 - Om)) ** 0.5
t_of_a = lambda a: quad(lambda x: 1 / (x * H0 * E(x)), 0, a, epsrel=1e-10)[0]
from scipy.optimize import brentq
a_t = brentq(lambda a: t_of_a(a) - 6.2e16, 1e-3, 1.0)
chi_p = quad(lambda x: c / (x * x * H0 * E(x)), 0, a_t, epsrel=1e-10)[0]            # comoving particle horizon
rho_m0 = Om * 3 * H0**2 / (8 * np.pi * G)
M_causal = rho_m0 * 4 / 3 * np.pi * chi_p**3 / Msun
M_bh = 1e5 * np.exp((6.2e16 - 0.492) / (0.05005 * Gyr))
print(f"  t = 6.2e16 s is z = {1 / a_t - 1:.2f}; Eddington track gives {M_bh:.3e} Msun; c^3 t/G = {2.0302e5 * 6.2e16:.3e} Msun")
print(f"  all matter inside the particle horizon then: {M_causal:.3e} Msun; the hole would hold {M_bh / M_causal:.1%} of it")
check("counterexample needs the hole to swallow a large fraction of all matter in its causal past", M_bh / M_causal > 0.1, "")

print("\n===== PASS 2 (MiniMax self-attack, letter_m31f_pass2.md) =====")

print("\nN1: is the r^-4 term in f(r) dimensionless? exponents (L, T, M)")
dim = lambda L=0, T=0, M=0: np.array([L, T, M], float)
c_d, G_d, rho_d, M_d, r_d = dim(1, -1), dim(3, -2, -1), dim(-3, 0, 1), dim(0, 0, 1), dim(1)
alpha_d = 2 * c_d - (G_d + rho_d)
term4 = alpha_d + 2 * G_d + 2 * M_d - 4 * c_d - 4 * r_d
term6 = alpha_d + 2 * G_d + 2 * M_d - 4 * c_d - 6 * r_d
print(f"  [alpha] = {alpha_d}, [alpha G^2 M^2/(c^4 r^4)] = {term4}, [... r^6] = {term6}")
check("r^4 term dimensionless (the letter's form)", np.all(term4 == 0), "")
check("r^6 term (pass 2's proposal) is NOT dimensionless", not np.all(term6 == 0), "")
import sympy as sp
Gs, cs, Ms, Rs, rb, x = sp.symbols("G c M R rho_b x", positive=True)
Hcl2 = 8 * sp.pi * Gs * rb / 3
al = 3 * cs**2 / (2 * sp.pi * Gs * rb)
rho = x * rb
Msub = sp.Rational(4, 3) * sp.pi * rho * Rs**3
H2 = Hcl2 * x * (1 - x)
f4 = 1 - 2 * Gs * Msub / (cs**2 * Rs) + al * Gs**2 * Msub**2 / (cs**4 * Rs**4)
f6 = 1 - 2 * Gs * Msub / (cs**2 * Rs) + al * Gs**2 * Msub**2 / (cs**4 * Rs**6)
check("sympy: with r^4, f(R) - (1 - H^2 R^2/c^2) = 0", sp.simplify(f4 - (1 - H2 * Rs**2 / cs**2)) == 0, "")
check("sympy: with r^6 the edge identity fails", sp.simplify(f6 - (1 - H2 * Rs**2 / cs**2)) != 0, "")

print("\n#9 pass 2: visible volume")
print(f"  pass 2 took 14.4 Gpc = 1.44e10 Mpc: (4 pi/3)(1.44e10)^3 = {4 / 3 * np.pi * 1.44e10**3:.3e} Mpc^3; "
      f"14.4 Gpc is 1.44e4 Mpc: {4 / 3 * np.pi * 1.44e4**3:.3e} Mpc^3")
check("pass 2's 1.25e31 comes from a 1e6 unit slip", abs(4 / 3 * np.pi * 1.44e10**3 / 1.2509e31 - 1) < 1e-3, "")

print("\n#7: the exterior metric (2) has horizons iff M > M_* = (4/(3 sqrt3)) c^2 sqrt(alpha)/G, for any collapse")
rho_b = 2e19
alpha = 3 * c**2 / (2 * np.pi * G * rho_b)
M_star = 4 / (3 * np.sqrt(3)) * c**2 * np.sqrt(alpha) / G
fmin = lambda M: min(1 - 2 * G * M / (c**2 * r) + alpha * G**2 * M**2 / (c**4 * r**4)
                     for r in np.geomspace(1e1, 1e6, 20001))
print(f"  M_* = {M_star / Msun:.4f} Msun; M_min(2e19) = {Mmin(rho_b):.4f} Msun; min f at 0.99 M_*: {fmin(0.99 * M_star):+.4f}, "
      f"at 1.01 M_*: {fmin(1.01 * M_star):+.4f}")
check("M_* equals the Hubble-sphere threshold, and f has a zero only above it",
      abs(M_star / Msun / Mmin(rho_b) - 1) < 1e-9 and fmin(0.99 * M_star) > 0 > fmin(1.01 * M_star), "")

print("\n#13/N2: which horizon mass is c^3 t/G?")
# radiation era a ~ t^(1/2): particle horizon a int c dt/a = 2ct = Hubble radius c/H; mass inside = c^3 t/G
# matter era a ~ t^(2/3): particle horizon 3ct, Hubble radius 3ct/2, rho = 1/(6 pi G t^2)
t = 1.0
M_rad = 4 / 3 * np.pi * 3 / (32 * np.pi * G * t**2) * (2 * c * t)**3 / (c**3 * t / G)
M_mat_ph = 4 / 3 * np.pi / (6 * np.pi * G * t**2) * (3 * c * t)**3 / (c**3 * t / G)
M_mat_hs = 4 / 3 * np.pi / (6 * np.pi * G * t**2) * (1.5 * c * t)**3 / (c**3 * t / G)
print(f"  radiation era: mass inside the particle horizon = {M_rad:.4f} c^3t/G (= Hubble sphere); "
      f"matter era: particle horizon {M_mat_ph:.3f}, Hubble sphere {M_mat_hs:.3f} c^3t/G")
check("c^3 t/G is the particle-horizon mass in the radiation era only", abs(M_rad - 1) < 1e-12 and abs(M_mat_ph - 6) < 1e-12, "")
t_eq = t_of_a(8.5e-5 / Om)
print(f"  equality at t = {t_eq:.3e} s, where c^3 t/G = {2.0302e5 * t_eq:.3e} Msun: every relic below that re-enters, "
      f"and is tested, in the radiation era")
print(f"  pass-2 counterexample at z = 3.24: hole {M_bh:.2e} Msun against {M_causal:.2e} Msun of matter alone inside the particle horizon")
check("counterexample stays below the particle-horizon mass", M_bh < M_causal, "")

print("\nSupplement S2: rebuild the inflation ceiling from the text's own formula")
MeV = 1e6 * eV
s0 = s_gamma_nu                                   # per m^3, k_B units
chi0 = 14144.4 * Mpc                              # closing_numbers.log line 49
Vobs = 4 / 3 * np.pi * chi0**3
T0 = kB * Tcmb
MPl_GeV = 1.22089e19
hbar_GeV_s = 6.582119569e-25
for Treh in [4.0, 10.0]:
    g = g_star(Treh)
    a_ratio = (3.909 / g)**(1 / 3) * T0 / (Treh * MeV)
    H_reh = 1.66 * np.sqrt(g) * (Treh * 1e-3)**2 / MPl_GeV / hbar_GeV_s
    e3N = (a_ratio * H_reh / H0)**3
    M_lim = 0.75 * Treh * MeV / c**2 * s0 * Vobs / e3N / Msun
    formula = 3.0128e5 * (4 / Treh)**2 * (10.75 / g)**0.5
    print(f"  T_reh = {Treh} MeV (g* {g:.2f}): M_lim = {M_lim:.4e} Msun; 3.0128e5 (4 MeV/T)^2 (10.75/g*)^(1/2) = {formula:.4e}")
    check(f"S2 formula reproduces closing_numbers at {Treh} MeV", abs(M_lim / formula - 1) < 0.01, "")
print("  any inflation scale rho_i >= rho_reh: supplied horizon <= (c/H0) X^(-1/3) (rho_reh/rho_i)^(1/6)")
check("(rho_reh/rho_i)^(1/6) <= 1 for rho_i >= rho_reh", all((1 / q)**(1 / 6) <= 1 for q in [1, 10, 1e40]), "")

print("\nSupplement S1: growth factors")
lim = 2 / (3 * np.sqrt(3))
s_end = brentq(lambda s: 1 / (1 / 1.0 - (81 / 32) * (1 / s)) / s - lim, 2.6, 1e3)
M_end = 1 / (1 - (81 / 32) / s_end)
print(f"  sub-Hubble capture from far inside to M/M_H = {lim:.4f}: factor {M_end:.3f}; inflow caps "
      f"{(1 + np.sqrt(3) / 2)**3:.3f} (sound), {2.5**3:.3f} (light)")
check("S1 factors match the letter (1.97, 6.5, 16)", abs(M_end - 1.974) < 0.002 and abs((1 + np.sqrt(3) / 2)**3 - 6.498) < 1e-3, "")

print("\nSupplement S3: closed-form floor")
chi_need = 13584.2 * Mpc
tau = Om * H0**2 * chi_need**3 / (12 * c**3) / Gyr
E_pm = lambda a: (Om / a**3) ** 0.5
a_c = brentq(lambda a: quad(lambda y: c / (y * y * H0 * E_pm(y)), 0, a)[0] - chi_need, 1e-6, 10)
tau_num = quad(lambda y: 1 / (y * H0 * E_pm(y)), 0, a_c)[0] / Gyr
print(f"  Omega_m H0^2 chi^3/(12 c^3) = {tau:.4f} Gyr; numerical pure-matter contraction {tau_num:.4f} Gyr (log 10.848)")
check("S3 closed form", abs(tau - 10.848) < 0.002 and abs(tau_num / tau - 1) < 1e-6, "")

print(f"\nfailures: {fails}")
