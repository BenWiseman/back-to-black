"""Adjudication of the forward routes for "Black holes older than the Big Bang" (13 Dec 2026).

Questions: how to prove a hole predates the bang, how to falsify it, and what relic holes imply about how
old the whole history is and how large.

Sections
  PLANTS  checks against known numbers, each with a deliberate wrong version that must be caught
  A  relics versus inflation after the bounce (dilution against the e-folds the horizon problem needs)
  B  least duration of a contracting phase that makes the sky uniform without inflation
  C  black-hole-universe test: smooth dust edge versus our own cosmological constant (Nariai)
  D  census against the local black-hole density (how mature the earlier phase could have been)
  E  growth clock for the previous phase (Eddington, efficiency and duty cycle)
  F  discovery zone: masses at redshift z that no post-bang seed reaches at the Eddington limit
  G  universal bounce density: lightest black hole -> bounce density and temperature

Inputs from sources (read 13 Dec 2026, ar5iv HTML):
  Serpico, Poulin, Inman, Kohri 2020 (2002.10771): abstract "reaching the level fPBH<3x10^-9 around
    M~10^4 Msun"; Sec. II.A: Eddington-limited bounds "should be independent of M"; Sec. II.C: results
    stop at "M <~ few x 10^4 Msun".
  Marconi et al. 2004 (astro-ph/0311619) abstract: rho_BH = 4.6 (+1.9/-1.4) h_0.7^2 x 10^5 Msun/Mpc^3.
  Byrnes, Lesgourgues, Sharma 2024 (2404.18475): Gaussian perturbations exclude even one PBH above
    about 1e4 Msun (read earlier this session).
Cosmology: Planck 2018-like H0 = 67.4, Omega_m = 0.315, T_cmb = 2.7255 K, N_eff = 3.046.
"""
import numpy as np
from scipy.integrate import quad
import sympy as sp

# ---------------- constants (SI) ----------------
G = 6.67430e-11
c = 2.99792458e8
hbar = 1.054571817e-34
kB = 1.380649e-23
Msun = 1.98847e30
Mpc = 3.0856775814913673e22
Gyr = 3.15576e16
m_p = 1.67262192e-27
sigT = 6.6524587e-29
GeV = 1.602176634e-10          # J
hbar_GeV_s = 6.582119569e-25   # GeV s
hbarc_GeV_m = 1.973269804e-16  # GeV m
M_Pl_GeV = 1.220890e19         # Planck mass, GeV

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
gs0 = 2 + (7 / 8) * 2 * 3 * (4 / 11)          # 3.909
s0 = (2 * np.pi**2 / 45) * gs0 * (T0_GeV / hbarc_GeV_m)**3   # entropy density today, per m^3

def Hexp(a, Om_=Om, Or_=Or, OL_=OL):
    return H0 * np.sqrt(Or_ / a**4 + Om_ / a**3 + OL_)

def age(z, **kw):
    a1 = 1 / (1 + z)
    return quad(lambda a: 1 / (a * Hexp(a, **kw)), 0, a1, limit=400, epsabs=0, epsrel=1e-10)[0]

def chi(z1, z2=0.0):
    """comoving distance between redshifts z2 < z1 (metres)"""
    return quad(lambda a: c / (a * a * Hexp(a)), 1 / (1 + z1), 1 / (1 + z2), limit=400, epsrel=1e-10)[0]

fails = 0
def check(name, val, lo, hi, fmt="{:.4g}"):
    global fails
    ok = lo <= val <= hi
    if not ok:
        fails += 1
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  " + fmt.format(val))
    return ok

def caught(name, val, lo, hi):
    global fails
    ok = not (lo <= val <= hi)
    if not ok:
        fails += 1
    print(f"  {name} caught: {'YES' if ok else 'NO'}")

print("PLANTS")
print(f"  (Omega_r = {Or:.4e}, Omega_Lambda = {OL:.5f}, s0 = {s0:.4e} per m^3)")
t0 = age(0) / Gyr
check("P1 age today 13.77-13.81 Gyr", t0, 13.77, 13.81, "{:.4f} Gyr")
t_rec = age(1089.9) / Gyr * 1e3
check("P2 age at z = 1089.9, 0.36-0.39 Myr", t_rec, 0.36, 0.39, "{:.4f} Myr")
t_rec_norad = age(1089.9, Or_=0.0, OL_=1 - Om) / Gyr * 1e3
caught("D1 radiation dropped (" + f"{t_rec_norad:.3f} Myr)", t_rec_norad, 0.36, 0.39)
chi_star = chi(1089.9) / Mpc
check("P3 comoving distance to last scattering 13.75-14.05 Gpc", chi_star / 1e3, 13.75, 14.05, "{:.4f} Gpc")
chi_0 = quad(lambda a: c / (a * a * Hexp(a)), 0, 1, limit=400, epsrel=1e-10)[0] / Mpc
check("P4 particle horizon 14.0-14.4 Gpc", chi_0 / 1e3, 14.0, 14.4, "{:.4f} Gpc")
t_edd = sigT * c / (4 * np.pi * G * m_p) / Gyr
check("P5 Eddington time 0.4505 Gyr", t_edd, 0.4500, 0.4510, "{:.5f} Gyr")
caught("D2 (2 pi for 4 pi)", sigT * c / (2 * np.pi * G * m_p) / Gyr, 0.4500, 0.4510)

def gstar(T):  # crude step function in GeV; effects enter only through logarithms
    if T < 1e-4:  return 3.909
    if T < 0.1:   return 10.75
    if T < 1.0:   return 61.75
    if T < 100.0: return 86.25
    return 106.75

def N_required(T_reh):
    """e-folds for inflation ending at energy scale ~T_reh, instant reheating, to put today's Hubble
    sphere inside one Hubble patch at the start of inflation: e^N = a_e H_e / (a_0 H_0)."""
    g = gstar(T_reh)
    H_e = 1.66 * np.sqrt(g) * T_reh**2 / M_Pl_GeV
    a_ratio = (gs0 / g)**(1 / 3) * T0_GeV / T_reh
    return np.log(a_ratio * H_e / H0_GeV)

Nreq_gut = N_required(1e15)
check("P6 e-folds needed for 1e15 GeV inflation, 55-62", Nreq_gut, 55, 62, "{:.2f}")
g = gstar(1e15)
caught("D3 (scale-factor ratio left out)", np.log(1.66 * np.sqrt(g) * 1e30 / M_Pl_GeV / H0_GeV), 55, 62)

# ---------------- A. relics versus inflation ----------------
print("\nA: RELICS VERSUS INFLATION AFTER THE BOUNCE")
print("  Inflation of N e-folds after the bounce divides the relics' number per unit entropy by e^(3N)")
print("  (reheating to a lower temperature lowers N_required and N_max by the same amount).")
print("  Most generous start: relic mass density equal to the radiation density at the bounce, f = 1,")
print("  so Y_b = n/s <= (3/4) T_b / M. Today: Y_0 = n_0/s_0.")
V_obs = 4 / 3 * np.pi * (chi_0 * Mpc)**3
Y0_one = 1 / (s0 * V_obs)
Y0_census = 1e-6 / Mpc**3 / s0
print(f"  observable volume {V_obs / Mpc**3:.3e} Mpc^3; one relic in it: Y_0 = {Y0_one:.2e};"
      f" census low end 1e-6/Mpc^3: Y_0 = {Y0_census:.2e}")
print("  T_b (GeV)   N_req   N_max(one 1e4 Msun relic)  gap   N_max(census, 1e4 Msun)  gap")
for Tb in [3e-3, 1e-2, 0.25, 1.0, 1e3, 1e10, 1e16, 1e19]:
    Nr = N_required(Tb)
    M = 1e4 * Msun_GeV
    Yb = 0.75 * Tb / M
    Nm1 = np.log(Yb / Y0_one) / 3
    Nm2 = np.log(Yb / Y0_census) / 3
    print(f"  {Tb:9.0e}   {Nr:6.2f}   {Nm1:6.2f}                    {Nr - Nm1:+6.2f}   {Nm2:6.2f}"
          f"                   {Nr - Nm2:+6.2f}")
# crossing temperature for one relic
from scipy.optimize import brentq
def gap1(lgT):
    Tb = 10**lgT
    return N_required(Tb) - np.log(0.75 * Tb / (1e4 * Msun_GeV) / Y0_one) / 3
lgTx = brentq(gap1, -6, 0)
print(f"  one 1e4 Msun relic: inflation cannot have made the sky uniform for any bounce hotter than"
      f" {10**lgTx * 1e3:.2f} MeV (f = 1, the most generous case)")
# realistic parent: entropy the bounce may add if the parent's heavy holes were at most one per galaxy
n_gal = 1e-2 / Mpc**3
for n_obs in [1e-6, 1e-4]:
    fac = n_gal / (n_obs / Mpc**3)
    print(f"  parent with one heavy hole per galaxy (1e-2/Mpc^3 at its own T = 2.7 K) and n_0 = {n_obs:.0e}:"
          f" entropy may grow at most {fac:.0e} times, so N <= {np.log(fac) / 3:.2f}")

# ---------------- B. least duration of a contracting phase ----------------
print("\nB: LEAST DURATION OF A CONTRACTING PHASE THAT MAKES THE SKY UNIFORM WITHOUT INFLATION")
print("  Entropy conserved through the bounce, so a = T0/T on both sides below ~100 keV.")
print("  Contracting phase: H^2 = H0^2 (Or a^-4 + r Om a^-3), r = its matter per photon / ours")
print("  (r = 1 if dark matter and baryons came through the bounce). Opposite points of the last")
print("  scattering sphere share a past if the comoving horizon made before the bang is at least")
chi_rec = (chi_0 * Mpc - chi(1089.9) ) / Mpc   # comoving horizon from bang to recombination
chi_need = chi_star - chi_rec
print(f"  chi_* - chi_rec = {chi_star:.1f} - {chi_rec:.1f} = {chi_need:.1f} Mpc")

def chi_contract(a_s, r):
    return quad(lambda a: c / (a * a * H0 * np.sqrt(Or / a**4 + r * Om / a**3)), 0, a_s, limit=400,
                epsrel=1e-11)[0] / Mpc

def t_contract(a_s, r):
    return quad(lambda a: 1 / (a * H0 * np.sqrt(Or / a**4 + r * Om / a**3)), 0, a_s, limit=400,
                epsrel=1e-11)[0] / Gyr

def chi_analytic(a_s, r):
    if r == 0:
        return c * a_s / (H0 * np.sqrt(Or)) / Mpc
    k = r * Om
    return 2 * c / (H0 * k) * (np.sqrt(Or + k * a_s) - np.sqrt(Or)) / Mpc

def t_analytic(a_s, r):
    if r == 0:
        return a_s**2 / (2 * H0 * np.sqrt(Or)) / Gyr
    k = r * Om
    F = lambda u: (2 / 3) * u**1.5 - 2 * Or * u**0.5
    return (F(Or + k * a_s) - F(Or)) / (H0 * k * k) / Gyr

check("P7 numeric horizon integral = closed form (r = 1, a = 0.5), ratio", chi_contract(0.5, 1) /
      chi_analytic(0.5, 1), 0.9999, 1.0001, "{:.6f}")
check("P8 numeric time integral = closed form (r = 0.3, a = 0.2), ratio", t_contract(0.2, 0.3) /
      t_analytic(0.2, 0.3), 0.9999, 1.0001, "{:.6f}")
wrong = quad(lambda a: c / (a * H0 * np.sqrt(Or / a**4 + Om / a**3)), 0, 0.5, limit=400)[0] / Mpc
caught("D4 (1/a for 1/a^2 in the horizon integrand)", wrong / chi_analytic(0.5, 1), 0.9999, 1.0001)

print("   r      coldest T needed   time from then to the bounce   phys. Hubble radius then")
for r in [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]:
    a_s = brentq(lambda a: chi_contract(a, r) - chi_need, 1e-6, 50)
    Tst = Tcmb / a_s
    tc = t_contract(a_s, r)
    Hs = H0 * np.sqrt(Or / a_s**4 + r * Om / a_s**3)
    print(f"  {r:5.2f}   T <= {Tst:8.3f} K        >= {tc:7.3f} Gyr"
          f"                    {c / Hs / (9.4607e15 * 1e9):7.2f} Gly")
    if r == 1.0:
        t_r1, a_r1 = tc, a_s
print(f"  r = 1: the whole history is at least {t0:.2f} + {t_r1:.2f} = {t0 + t_r1:.1f} Gyr;"
      f" the region causally tied to us then has comoving radius >= {chi_0:.0f} + {chi_need:.0f} Mpc"
      f" = {(chi_0 + chi_need) / chi_0:.2f} x the observable radius")

# ---------------- C. black-hole universe and our Lambda ----------------
print("\nC: BLACK-HOLE UNIVERSE WITH A SMOOTH DUST EDGE")
Gs, M_, R_, rho_, L_, Lx_ = sp.symbols('G M R rho Lambda Lambda_x', positive=True)
# exterior geodesic edge: Rdot^2 = 2GM/R + Lambda_x R^2/3 ; interior FRW: Rdot^2 = (8 pi G rho/3 + Lambda/3) R^2
Msol = sp.solve(sp.Eq(2 * Gs * M_ / R_ + Lx_ * R_**2 / 3, (8 * sp.pi * Gs * rho_ / 3 + L_ / 3) * R_**2), M_)[0]
print("  junction gives M =", sp.simplify(Msol))
ok = sp.simplify(Msol.subs(Lx_, L_) - sp.Rational(4, 3) * sp.pi * rho_ * R_**3) == 0
print(f"  P9 equal Lambda inside and out gives M = (4 pi/3) rho R^3: {'PASS' if ok else 'FAIL'}")
if not ok: fails += 1
Mwrong = sp.solve(sp.Eq(2 * Gs * M_ / R_ + Lx_ * R_**2, (8 * sp.pi * Gs * rho_ / 3 + L_ / 3) * R_**2), M_)[0]
okw = sp.simplify(Mwrong.subs(Lx_, L_) - sp.Rational(4, 3) * sp.pi * rho_ * R_**3) == 0
print(f"  D5 (Lambda_x R^2 without the 1/3) caught: {'YES' if not okw else 'NO'}")
if okw: fails += 1
HL = H0 * np.sqrt(OL)
M_N = c**3 / (3 * np.sqrt(3) * G * HL) / Msun
M_obs = 4 / 3 * np.pi * Om * rho_crit * (chi_0 * Mpc)**3 / Msun
print(f"  Nariai maximum for our own Lambda: {M_N:.3e} Msun; matter inside our particle horizon {M_obs:.3e} Msun;"
      f" ratio {M_obs / M_N:.1f}")
print(f"  so with the same Lambda outside (needed for a smooth dust edge) no black hole can hold what we see;")
print(f"  a parent needs Lambda_P/Lambda <= {(M_N / M_obs)**2:.2e} and a wall at the edge (bubble universe)")

# ---------------- D. census versus local black-hole density ----------------
print("\nD: HOW MATURE COULD THE EARLIER PHASE HAVE BEEN")
rho_BH_local = 4.6e5 * (h / 0.7)**2                    # Msun/Mpc^3, Marconi et al. 2004
rho_DM = (Om - 0.0493) * rho_crit * Mpc**3 / Msun       # Omega_b h^2 = 0.0224 -> Omega_b = 0.0493
f_local = rho_BH_local / rho_DM
print(f"  local black-hole density {rho_BH_local:.3e} Msun/Mpc^3 = {f_local:.2e} of the dark matter")
print(f"  Eddington-limited CMB bound 3e-9 (Serpico et al., up to a few 1e4 Msun) is {f_local / 3e-9:.0f} times lower:")
print(f"  a parent as mature as our universe today, carried 1:1, is excluded; it held <= {3e-9 / f_local:.1e}"
      f" of today's black-hole fraction, or the bounce diluted its holes")

# ---------------- E. growth clock ----------------
print("\nE: GROWTH CLOCK (least time to grow a relic from a stellar seed, Eddington limited)")
print("  final mass   seed   eps=0.057  eps=0.1  eps=0.2  eps=0.3   (Gyr, duty cycle 1; halve duty -> double)")
for Mf in [1e5, 5e7, 1e10]:
    for Ms in [10, 100]:
        row = [t_edd * e / (1 - e) * np.log(Mf / Ms) for e in [0.057, 0.1, 0.2, 0.3]]
        print(f"  {Mf:9.0e}   {Ms:4d}   " + "  ".join(f"{x:7.2f}" for x in row))

# ---------------- F. discovery zone ----------------
print("\nF: DISCOVERY ZONE (no post-bang seed reaches it at the Eddington limit, duty cycle 1)")
def tz(z): return age(z) / Gyr
channels = [("Gaussian PBH ceiling 1e4 Msun at the bang", 1e4, 0.0),
            ("direct collapse 1e6 Msun at z = 20", 1e6, tz(20)),
            ("Pop III remnant 100 Msun at z = 30", 1e2, tz(30))]
print("  eps    z     t(z) Gyr   largest post-bang mass reachable (Msun)")
for eps in [0.057, 0.1]:
    tau = t_edd * eps / (1 - eps)
    for z in [7.04, 10, 15, 20, 25]:
        t = tz(z)
        reach = max((Ms * np.exp(max(t - ts, 0) / tau) if t >= ts else 0) for _, Ms, ts in channels)
        print(f"  {eps:5.3f} {z:5.2f}  {t:7.4f}    {reach:.2e}")
t_q = tz(7.04)
tau = t_edd * 0.1 / 0.9
print(f"  QSO1 (5e7 Msun, z = 7.04, t = {t_q:.3f} Gyr) needs a seed at the bang of >= "
      f"{5e7 * np.exp(-t_q / tau):.2e} Msun at eps = 0.1: inside the reachable region, not a proof")

# ---------------- G. universal bounce density ----------------
print("\nG: IF STELLAR COLLAPSE BOUNCES AT THE COSMIC DENSITY: lightest black hole -> bounce")
for Mmin in [2.5, 3.0, 4.5, 5.0]:
    rho_b = 8 * c**6 / (9 * np.pi * G**3 * (Mmin * Msun)**2)
    u = rho_b * c**2 / GeV * hbarc_GeV_m**3          # GeV^4
    for gst in [17.25, 61.75]:
        T = (30 * u / (np.pi**2 * gst))**0.25
        if gst == 17.25:
            T1 = T
    print(f"  M_min {Mmin:3.1f} Msun: rho_b {rho_b:.2e} kg/m^3, T_b {T1 * 1e3:.0f} MeV (g* 17.25) /"
          f" {T * 1e3:.0f} MeV (g* 61.75)")

print(f"\nplant failures: {fails}")
