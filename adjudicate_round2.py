"""Arithmetic behind the answers to the second pair of referees (E, gravity; F, cosmology), 15 Dec 2026.

Each check prints PASS or FAIL; each plant is a deliberate error that must be caught.
Run: TMPDIR=... OPENBLAS_NUM_THREADS=4 .venv/bin/python adjudicate_round2.py > adjudicate_round2.log
"""
import contextlib
import io
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import beta as Beta

with contextlib.redirect_stdout(io.StringIO()):
    import closing_numbers as cn

fails = 0
caught = 0
planted = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")


def plant(name, ok_if_wrong):
    """ok_if_wrong is what the check would say about the planted error; it must be False."""
    global caught, planted
    planted += 1
    caught += not ok_if_wrong
    print(f"  deliberate failure, {name}: {'caught' if not ok_if_wrong else 'MISSED'}")


c, G, Mpc, Gyr = cn.c, cn.G, cn.Mpc, cn.Gyr
Msun = cn.Msun
yr = Gyr / 1e9


def horizons(k):
    """Metric function in units GM/c^2 = 1 for a hole of k times M_min: alpha = 27/(16 k^2)."""
    al = 27 / (16 * k**2)
    f = lambda r: 1 - 2 / r + al / r**4
    fp = lambda r: 2 / r**2 - 4 * al / r**5
    r_min = (2 * al)**(1 / 3)                                  # where f is least
    rm = brentq(f, (al / 2)**(1 / 3) * (1 + 1e-12), r_min, xtol=1e-15, rtol=1e-15)
    rp = brentq(f, r_min, 10.0, xtol=1e-15, rtol=1e-15)
    # factored form, accurate next to the horizons: r^4 - 2 r^3 + al = (r - rm)(r - rp)(r^2 + b r + c0)
    S, P = rm + rp, rm * rp
    bq = S - 2
    c0 = S * bq - P
    f = lambda r: (r - rm) * (r - rp) * (r * r + bq * r + c0) / r**4
    return al, f, fp, rm, rp, (al / 2)**(1 / 3)


# ---------------------------------------------------------------- 1. a star inside a vacuole
print("1. A collapsed star inside a vacuole (E M2 iv, F 1a)")
for k in (1.2, 10.0):
    al, f, fp, rm, rp, rb = horizons(k)
    # Killing time from the turning point r_b out to r on an E = 1 radial geodesic inside r_-:
    # dt/dr = 1 / (f sqrt(1 - f)), with 1 - f = 2 (r - r_b)(r^2 + r r_b + r_b^2) / r^4;
    # substitute r = r_b + (r_- - r_b) sin^2(th) to remove the root at the turning point.
    def T(r):
        th1 = np.arcsin(np.sqrt((r - rb) / (rm - rb)))
        def g(th):
            rr = rb + (rm - rb) * np.sin(th)**2
            return np.sqrt(2 * (rm - rb)) * np.cos(th) * rr * rr / (f(rr) * np.sqrt(rr * rr + rr * rb + rb * rb))
        return quad(g, 0, th1, limit=400, epsabs=1e-12, epsrel=1e-12)[0]
    eps = [1e-3, 1e-6, 1e-9]
    Ts = [T(rm - e * (rm - rb)) for e in eps]
    slope = (Ts[2] - Ts[1]) / np.log(1e3)
    print(f"  k = {k}: r_b = {rb:.4f}, r_- = {rm:.4f}, r_+ = {rp:.4f} GM/c^2; Killing time from the turning point "
          f"to r_- - eps(r_- - r_b): {Ts[0]:.3f}, {Ts[1]:.3f}, {Ts[2]:.3f} for eps = 1e-3, 1e-6, 1e-9")
    check(f"k = {k}: the time grows as ln(1/eps) / |f'(r_-)|, so each geodesic spans all Killing time inside r_-",
          abs(slope * abs(fp(rm)) - 1) < 1e-3, f"slope x |f'(r_-)| = {slope * abs(fp(rm)):.5f}")
    # two such worldlines turning at t_s and t_e meet at the mid time, at r_x with T(r_x) = (t_e - t_s)/2;
    # relative Lorentz factor of an outgoing and an ingoing E = 1 geodesic there: (2 - f)/f
    kappa_m = abs(fp(rm)) / 2
    def meet(dt):
        rx = brentq(lambda r: T(r) - dt / 2, rb + 1e-6 * (rm - rb), rm - 1e-9 * (rm - rb))
        return rx, (2 - f(rx)) / f(rx)
    d1, d2 = 4 / kappa_m, 12 / kappa_m
    (r1, g1), (r2, g2) = meet(d1), meet(d2)
    print(f"    delays {d1:.4g} and {d2:.4g} GM/c^3 (4 and 12 over kappa_-): they meet at r = {r1:.6f} and {r2:.6f} "
          f"GM/c^2, relative Lorentz factors {g1:.4g} and {g2:.4g}")
    rate = np.log(g2 / g1) / (d2 - d1)
    check(f"k = {k}: the Lorentz factor grows as exp(kappa_- x delay)", abs(rate / kappa_m - 1) < 0.02,
          f"growth rate {rate:.4f} against kappa_- = {kappa_m:.4f} c^3/GM")
    if k == 10.0:
        plant("growth as exp(2 kappa_- x delay)", abs(rate / (2 * kappa_m) - 1) < 0.02)

# ---------------------------------------------------------------- 2. surface gravities (E m3)
print("2. Surface gravities at rho_b = 8.629e18 kg/m^3 (M_min = 4.5 Msun), E m3")
for M in (10.0, 1e4, 1e5):
    al, f, fp, rm, rp, rb = horizons(M / 4.5)
    ratio = abs(fp(rm)) / abs(fp(rp))
    print(f"  {M:g} Msun: kappa_-/kappa_+ = {ratio:.3g}, r_b/r_- = {rb / rm:.5f}")
    if M == 1e4:
        check("kappa_-/kappa_+ = 3.9e5 and r_b/r_- = 0.999 at 1e4 Msun", abs(ratio / 3.9e5 - 1) < 0.03 and abs(rb / rm - 0.999) < 1e-3)

# ---------------------------------------------------------------- 3. Appendix A, Misner-Sharp (E M3)
print("3. Mass inside the edge in a radiation contraction (E M3)")
# comoving sphere in radiation FLRW: m = (4 pi/3) rho R^3 with rho ~ a^-4, R ~ a, so dm/dt = -4 pi R^2 p H R
a_, H_ = 0.37, -0.8
rho_ = lambda a: a**-4
m_ = lambda a: (4 * np.pi / 3) * rho_(a) * a**3
dmdt = (m_(a_ * (1 + 1e-7)) - m_(a_ * (1 - 1e-7))) / (2e-7 * a_) * a_ * H_      # dm/da x da/dt, da/dt = aH
pdv = -4 * np.pi * a_**2 * (rho_(a_) / 3) * H_ * a_
check("for an edge moving with the fluid, dm/dt = -4 pi R^2 p H R (compression, no inflow)", abs(dmdt / pdv - 1) < 1e-6,
      f"{dmdt:.6f} vs {pdv:.6f}")
plant("dm/dt = -4 pi R^2 rho H R", abs(dmdt / (pdv * 3) - 1) < 1e-6)
MH_b = 4.5 / (16 / (3 * np.sqrt(3)))
comp = np.sqrt(1e4 / MH_b)
rho_Pl = c**5 / (cn.hbar * G**2)
MH_LQC = c**3 / (2 * G * np.sqrt(8 * np.pi * G * 0.41 * rho_Pl / 3)) / Msun
comp_LQC = np.sqrt(1e4 / MH_LQC)
print(f"  compression alone from M = M_H to the bounce: (M/M_H(rho_b))^(1/2) = {comp:.1f} for 1e4 Msun at "
      f"8.629e18 kg/m^3; {comp_LQC:.3g} at 0.41 rho_Pl")
check("compression factor for 1e4 Msun at rho_b = 8.6e18 is 83", abs(comp - 82.7) < 0.5, f"{comp:.2f}")
plant("compression factor (M/M_H)^(1/4)", abs((1e4 / MH_b)**0.25 - 82.7) < 0.5)
# corrected equation, GR background, G = c = 1, M_H = s, |H| = 1/(2s), R = 2 s (m/s)^(1/3):
# d ln m / d(-s) = 3 c_s / R + |H|; the text's version is 6 c_s / R with no |H| term
cs = 1 / np.sqrt(3)
def grow(coef, comp_term):
    # variables: x = ln s, y = ln m; d ln m / d ln s = -s (coef c_s / R + comp |H|)
    sol = solve_ivp(lambda x, y: [-(coef * cs / (2 * np.exp((y[0] - x) / 3)) + (0.5 if comp_term else 0))],
                    [0.0, np.log(1e-12)], [0.0], dense_output=True, rtol=1e-10, atol=1e-12)
    return [float(np.exp(sol.sol(np.log(q))[0])) for q in (1e-2, 1e-4, 1e-8, 1e-12)]
g_new = grow(3, True)
g_old = grow(6, False)
print(f"  corrected (3 c_s/R + |H|): growth {g_new[0]:.3g}, {g_new[1]:.3g}, {g_new[2]:.3g}, {g_new[3]:.3g} at s/s_e = "
      f"1e-2, 1e-4, 1e-8, 1e-12; text's (6 c_s/R): {g_old[0]:.3g}, {g_old[1]:.3g}, {g_old[2]:.3g}, {g_old[3]:.3g}")
check("the corrected equation has no limit (3.9e6 by s/s_e = 1e-12) while the text's levels off at 20.4",
      abs(g_new[3] / 3.9e6 - 1) < 0.05 and abs(g_old[3] - 20.39) < 0.05)

# ---------------------------------------------------------------- 4. contraction floor and the energy of today's radiation (F 2)
print("4. Contraction floor with the energy of today's radiation in the parent (F 2)")
chi = cn.chi_need
Om, Or, OL, H0 = cn.Om, cn.Or, cn.OL, cn.H0
f_m = cn.floor_matter(chi)
f_r = cn.floor_rm(chi)
rho_c = cn.rho_crit
a_b = (Or * rho_c / 8.629e18)**0.25
print(f"  pure matter {f_m:.3f} Gyr; radiation carried as radiation (F = 1) {f_r:.3f} Gyr")
print(f"  bounce at 8.629e18 kg/m^3 with today's radiation: a_b = {a_b:.3g}, radiation/matter there {Or / (Om * a_b):.3g}")
check("radiation outweighs matter at that bounce by 5.3e8", abs(Or / (Om * a_b) / 5.3e8 - 1) < 0.03)
# stiff carrier: kinetic energy of a scalar (rho ~ a^-6) that equals today's radiation at a_b and turns into it there
Os = Or * a_b**2
E_s = lambda a: Om / a**3 + Os / a**6
def floor_E(E):
    ac = brentq(lambda a: cn.chi_int(a, E) - chi, 1e-3, 50.0, xtol=1e-14)
    return cn.t_int(ac, E), ac
f_s, ac_s = floor_E(E_s)
print(f"  carried by a stiff component released at the bounce: {f_s:.4f} Gyr")
check("a stiff carrier keeps the floor at the matter value (10.848 Gyr)", abs(f_s - f_m) < 1e-3, f"{f_s:.4f} vs {f_m:.4f}")
plant("stiff carrier equal to the radiation floor", abs(f_s - f_r) < 1e-3)
# dust that decays after the bounce at T_d: comoving density Or / a_d
for Td in (1.8e-3, 4e-3):
    a_d = (cn.gs0 / 10.75)**(1 / 3) * cn.T0_GeV / Td
    Od = Om + Or / a_d
    tau = Od * (H0**2) * (chi * Mpc)**3 / (12 * c**3) / yr
    H_d = 1.66 * np.sqrt(10.75) * Td**2 / cn.M_Pl_GeV / cn.hbar_GeV_s
    print(f"  dust decaying at {Td * 1e3:.1f} MeV: comoving density {Od / Om:.3g} Omega_m, floor {tau:.3g} yr, "
          f"lifetime about 1/H = {1 / H_d:.3g} s")
    if Td == 1.8e-3:
        check("a dust reservoir decaying at 1.8 MeV holds 3.1e6 Omega_m and gives about 3.4e16 yr",
              abs(Od / Om / 3.1e6 - 1) < 0.05 and abs(tau / 3.4e16 - 1) < 0.06)
        check("such dust lives under a second, so it cannot last through a contraction of billions of years",
              1 / H_d < 1.0, f"{1 / H_d:.3g} s")
# with our cosmological constant in the parent: most comoving horizon a dust + Lambda contraction can supply
chi_max = lambda Od: (c / H0 / Mpc) * (Od / OL)**(-1 / 3) * OL**-0.5 * Beta(1 / 6, 1 / 3) / 3
chi_num = quad(lambda a: c / (a * a * H0 * np.sqrt(Om / a**3 + OL)), 0, np.inf, limit=400)[0] / Mpc
print(f"  dust + Lambda: most comoving horizon {chi_max(Om) / 1e3:.2f} Gpc (numerical {chi_num / 1e3:.2f}); "
      f"falls below {chi / 1e3:.2f} Gpc once dust exceeds {brentq(lambda x: chi_max(x * Om) - chi, 1, 10):.3f} Omega_m")
check("closed form for the most horizon matches the integral", abs(chi_max(Om) / chi_num - 1) < 1e-6)
# Hubble-radius form of a shared past
ac_H = (chi * Mpc * H0 / c)**2 * Om
tau_H = 2 * ac_H**1.5 / (3 * H0 * np.sqrt(Om)) / Gyr
a_pk = (Om / (2 * OL))**(1 / 3)
rH_max = c / H0 / Mpc / np.sqrt(Om / a_pk + OL * a_pk**2)
print(f"  scale chi_need inside one Hubble radius: a_c = {ac_H:.3f}, floor {tau_H:.2f} Gyr; with Lambda the comoving "
      f"Hubble radius never exceeds {rH_max / 1e3:.3f} Gpc (at a = {a_pk:.3f})")
check("the Hubble-radius form of the floor is 8 times the light-cone form (86.8 Gyr)", abs(tau_H / f_m - 8) < 1e-9 and abs(tau_H - 86.8) < 0.1)
check("with our Lambda the comoving Hubble radius peaks at 5.06 Gpc", abs(rH_max - 5065) < 10, f"{rH_max:.1f} Mpc")
Oc = 0.120 / cn.h**2
print(f"  dark matter alone (Omega_c = {Oc:.4f}): floor {f_m * Oc / Om:.4f} Gyr")
check("dark-matter-only floor rounds to 9.10 Gyr", round(f_m * Oc / Om, 2) == 9.10, f"{f_m * Oc / Om:.4f}")

# ---------------------------------------------------------------- 5. mu-distortion timing (F 4a, E m7)
print("5. When the sound waves of re-entry damp (F 4a)")
n_e0 = (1 - 0.245 / 2) * (0.0224 / cn.h**2) * rho_c / 1.67262192e-27
sigT = 6.6524587e-29
HR = H0 * np.sqrt(Or)
kD_coef = np.sqrt((45 / 8) * 3 * n_e0 * sigT * HR / c) * Mpc                 # Mpc^-1, times (1+z)^(3/2)
print(f"  photon diffusion wavenumber k_D = {kD_coef:.4g} (1+z)^(3/2) Mpc^-1 (radiation era, fully ionised)")
check("k_D coefficient is 4.07e-6 Mpc^-1", abs(kD_coef / 4.066e-6 - 1) < 0.01)
for M in (1e6, 5e7):
    te = G * M * Msun / c**3
    a_e = np.sqrt(2 * HR * te)
    k = a_e / (2 * te) / c * Mpc
    z_d = (k / kD_coef)**(2 / 3) - 1
    print(f"  {M:g} Msun: re-entry at {te:.3g} s, comoving wavenumber {k:.3g} Mpc^-1, damps at 1+z = {z_d + 1:.3g}")
    if M == 5e7:
        check("waves from a QSO1-mass relic damp at 1+z of about 3e5, inside the mu era", abs((z_d + 1) / 3.0e5 - 1) < 0.1)
        z_wrong = (k / kD_coef)**1.0 - 1                                  # planted: k_D growing as (1+z) instead of (1+z)^(3/2)
        plant("diffusion scale growing as (1+z) instead of (1+z)^(3/2)", abs((z_wrong + 1) / 3.0e5 - 1) < 0.1)
import re as _re
_heat = _re.search(r"M = 5e\+07 Msun: .*heat at re-entry <= f_m a_e/a_eq = (?P<H>[\d.e-]+)", open("letter_numbers.log").read())
heat_q = float(_heat.group("H"))
mu_max = 1.4 * heat_q
print(f"  energy bound: heat fraction for QSO1-mass relics {heat_q:.3g} (letter_numbers.log), so mu <= 1.4 x that = {mu_max:.3g}, "
      f"against the FIRAS limit 9e-5")
check("the energy bound keeps mu below 2e-13", mu_max < 2e-13, f"{mu_max:.3g}")

# ---------------------------------------------------------------- 6. Bondi against Eddington at z = 1000 (F minor 3)
print("6. Bondi rate over Eddington rate at z = 1000 (F minor 3)")
rho_gas = (0.0224 / cn.h**2) * rho_c * 1001**3
for M in (1e4, 5e7):
    r = [1.12 * G * M * Msun * rho_gas * 0.1 * c * sigT / (1.67262192e-27 * (v * 1e3)**3) for v in (30, 20)]
    print(f"  {M:g} Msun: {r[0]:.3g} to {r[1]:.3g} (effective speed 30 to 20 km/s, efficiency 0.1)")
    if M == 5e7:
        check("a QSO1-mass relic would accrete at 140 to 470 times the Eddington rate", 130 < r[0] < 150 and 450 < r[1] < 480)

# ---------------------------------------------------------------- 7. numbers for the revised text
print("7. Numbers quoted in the revision")
Mmin_b = 4.5                                                            # Msun at rho_b = 8.629e18 kg/m^3
for M in (10.0, 1e4):
    al, f, fp, rm, rp, rb = horizons(M / Mmin_b)
    km = abs(fp(rm)) / 2
    kp = abs(fp(rp)) / 2
    tM = G * M * Msun / c**3
    print(f"  {M:g} Msun: kappa_- = {km:.4g} c^3/GM = {km / tM:.4g} per second; kappa_+ = {kp:.4g} c^3/GM; ratio {km / kp:.4g}")
    if M == 10.0:
        kappa10 = km / tM
        check("kappa_- for 10 Msun is 8.9e4 per second", abs(kappa10 / 8.9e4 - 1) < 0.01, f"{kappa10:.4g}")
        plant("kappa_- quoted from the outer horizon instead", abs(kp / tM / 8.9e4 - 1) < 0.01)
        check("kappa_-/kappa_+ is 18 at 10 Msun", round(km / kp) == 18, f"{km / kp:.3f}")
rho_sat = 0.16e45 * 1.67492750e-27
def rho_b_of(Mmin_sun):
    MH = Mmin_sun * Msun / (16 / (3 * np.sqrt(3)))
    return (3 / (8 * np.pi * G)) * (c**3 / (2 * G * MH))**2
for Mm in (10.0, 5.0, 4.5, 2.5):
    print(f"  M_min = {Mm} Msun needs rho_b > {rho_b_of(Mm):.4g} kg/m^3 = {rho_b_of(Mm) / rho_sat:.3g} times nuclear saturation "
          f"({rho_sat:.4g} kg/m^3)")
check("10 Msun needs rho_b > 1.75e18 kg/m^3, 6.5 times saturation", abs(rho_b_of(10.0) / 1.75e18 - 1) < 0.01 and round(rho_b_of(10.0) / rho_sat, 1) == 6.5)
check("GW230529 bounds are 32 and 104 times saturation", round(rho_b_of(4.5) / rho_sat) == 32 and round(rho_b_of(2.5) / rho_sat) == 104)
for T in (4e-3, 1.8e-3):
    H_T = 1.66 * np.sqrt(10.75) * T**2 / cn.M_Pl_GeV / cn.hbar_GeV_s
    print(f"  horizon mass c^3/(2GH) at {T * 1e3:.1f} MeV: {c**3 / (2 * G * H_T) / Msun:.4g} Msun")
    if T == 4e-3:
        check("relics above 9.4e3 Msun re-enter after a decay at 4 MeV", abs(c**3 / (2 * G * H_T) / Msun / 9.4e3 - 1) < 0.01)
print(f"  stiff carrier minus pure matter: {(f_s - f_m) * 1e3:.4f} Myr")
check("a stiff carrier reaches the pure-matter floor to within 0.1 Myr", abs(f_s - f_m) < 1e-4)
dc = 1e-5 / 3.56e22
print(f"  a sky smooth to 1e-5 after growth by 3.56e22 needs starting contrasts below {dc:.3g}")
check("starting contrasts below 3e-28", dc < 3e-28)

# ---------------------------------------------------------------- 8. numbers raised by the two outside reviews
print("8. Collision laws, the event horizon, the early expansion and a general inflation bound")


def metric(k):
    """f, r_b and the inner root (or the double root, or None) for a hole of k times M_min, units GM/c^2 = 1."""
    if k > 1:
        al, f, fp, rm, rp, rb = horizons(k)
        return f, rb, rm, abs(fp(rm)) / 2
    al = 27 / (16 * k**2)
    rb = (al / 2)**(1 / 3)
    if k == 1:
        return (lambda r: (r - 1.5)**2 * (r * r + r + 0.75) / r**4), rb, 1.5, 0.0
    return (lambda r: 1 - 2 / r + al / r**4), rb, None, None


def J(r, f, rb, top):
    """Killing time from the turning point r_b out to r on an E = 1 radial geodesic: int dr / (f sqrt(1 - f))."""
    th1 = np.arcsin(np.sqrt((r - rb) / (top - rb)))
    def g(th):
        rr = rb + (top - rb) * np.sin(th)**2
        return np.sqrt(2 * (top - rb)) * np.cos(th) * rr * rr / (f(rr) * np.sqrt(rr * rr + rr * rb + rb * rb))
    return quad(g, 0, th1, limit=800, epsabs=1e-13, epsrel=1e-13)[0]


def contact(k, Delta):
    """Star and edge pass every outer radius a Killing time Delta apart; they meet where 2 J(r_c) = Delta."""
    f, rb, top, kap = metric(k)
    lo, hi = rb * (1 + 1e-12), top - (1e-9 if kap == 0 else 1e-14) * (top - rb)
    r_c = brentq(lambda r: 2 * J(r, f, rb, top) - Delta, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    return r_c, 2 / f(r_c) - 1


k = 1.0                                                                  # double root at r_* = 1.5 GM/c^2
for D in (1e2, 1e3, 1e4):
    r_c, Gam = contact(k, D)
    print(f"  M = M_min, delay {D:g} GM/c^3: contact at r = {r_c:.8f}, Gamma = {Gam:.5g}, Gamma/(Delta/r_*)^2 = {Gam / (D / 1.5)**2:.5f}")
check("at M = M_min the boost grows as (Delta/r_*)^2", abs(Gam / (1e4 / 1.5)**2 - 1) < 0.01, f"{Gam / (1e4 / 1.5)**2:.5f}")
plant("the boost at M = M_min growing as Delta/r_* only", abs(Gam / (1e4 / 1.5) - 1) < 0.01)
k = 0.8                                                                  # no horizon: largest boost over all delays
f8, rb8, _, _ = metric(k)
r_star = 1.5 * k**(-2 / 3)
print(f"  0.8 M_min: f is least at r = {r_star:.5f}, f = {f8(r_star):.5f} = 1 - k^(2/3) = {1 - k**(2 / 3):.5f}; "
      f"largest boost over all delays {2 / f8(r_star) - 1:.4f}")
check("below M_min the boost never exceeds 2/(1 - k^(2/3)) - 1 = 13.47 at k = 0.8", abs(2 / f8(r_star) - 1 - 13.469) < 0.01)

k = 10 / Mmin_b                                                          # 10 Msun at the GW230529 bound
f10, rb10, rm10, kap10 = metric(k)
tM10 = G * 10 * Msun / c**3
Ks = []
for n in (6, 9, 12):
    r_c, Gam = contact(k, n / kap10)
    Ks.append(Gam * np.exp(-n))
    print(f"  10 Msun, delay {n}/kappa_-: Gamma = {Gam:.5g}, Gamma exp(-kappa_- Delta) = {Ks[-1]:.5f}")
check("Gamma exp(-kappa_- Delta) settles to a constant", abs(Ks[2] / Ks[1] - 1) < 1e-3, f"{Ks[1]:.5f}, {Ks[2]:.5f}")
x1ms = kap10 * 1e-3 / tM10
lg = np.log10(Ks[2]) + x1ms / np.log(10)
print(f"  a delay of 1 ms is {1e-3 / tM10:.4g} GM/c^3, kappa_- Delta = {x1ms:.4g}, so Gamma = 10^{lg:.2f}")
check("a 1 ms delay at 10 Msun gives kappa_- Delta = 89 and Gamma near 1e39", round(x1ms) == 89 and 38.5 < lg < 39.5, f"{lg:.2f}")
_h10 = horizons(k)
kp10 = _h10[2](_h10[4]) / 2                                              # kappa_+ in c^3/GM
plant("kappa_- Delta for 1 ms taken from kappa_+ instead", round(kp10 * 1e-3 / tM10) == 89)

print("  ingoing light from the edge's turning sphere reaches r = 0 after a finite Killing time:")
for k in (1.2, 10.0, 10 / Mmin_b):
    f, rb, rm, kap = metric(k)
    vals = [quad(lambda r: 1 / f(r), e * rb, rb, limit=400, epsabs=1e-14, epsrel=1e-12)[0] for e in (1e-3, 1e-6)]
    print(f"    k = {k:.4g}: int_0^r_b dr/f = {vals[1]:.6g} GM/c^3 (from 1e-3 r_b: {vals[0]:.6g})")
    check(f"k = {k:.4g}: the ingoing ray reaches the singularity at finite Killing time", abs(vals[1] - vals[0]) < 1e-6 * max(1, vals[1]))
f, rb, rm, kap = metric(1.2)
outs = [quad(lambda r: 1 / f(r), rb, rm - e * (rm - rb), limit=800)[0] for e in (1e-6, 1e-9)]
plant("the same claim for light reaching the inner horizon from r_b", abs(outs[1] - outs[0]) < 1e-6 * max(1, outs[1]))

rho_over_s = Om * cn.rho_crit * c**2 / cn.s0 / 1.602176634e-19             # eV per unit entropy (k_B = 1)
print(f"  matter per unit entropy today: {rho_over_s:.5f} eV")
for T in (1.8e-3, 4.1e-3):
    g = cn.gstar(T)
    N_max = np.log(0.75 * T * 1e9 / rho_over_s) / 3
    a_reh = (cn.gs0 / g)**(1 / 3) * cn.T0_GeV / T
    H_reh = 1.66 * np.sqrt(g) * T**2 / cn.M_Pl_GeV / cn.hbar_GeV_s
    unit = c / (a_reh * np.exp(-N_max) * H_reh) / Mpc * 1e3               # kpc
    I_full = quad(lambda w: 2 / np.sqrt(1 + w**6), 0, np.exp(N_max / 2), limit=200)[0]
    print(f"  T_reh = {T * 1e3:.1f} MeV: N <= {N_max:.4f}; c/(a H) when matter and vacuum energy were equal = {unit:.4f} kpc; "
          f"bounce to reheating supplies {I_full:.4f} of that = {unit * I_full:.3f} kpc")
    if T == 1.8e-3:
        early = unit * I_full
        check("matter that came through limits the whole early expansion to 18 kpc", abs(early - 18.3) < 0.3, f"{early:.3f}")
        plant("only the accelerating part counted (6.5 kpc)", abs(unit * 1.0 - 18.3) < 0.3)
check("the integral to infinity is B(1/6,1/3)/3 = 2.804", abs(quad(lambda w: 2 / np.sqrt(1 + w**6), 0, np.inf)[0] - Beta(1 / 6, 1 / 3) / 3) < 1e-8)

Q = np.exp(np.linspace(0, 12, 200001))
ratio = (1 + np.log(Q))**3 / Q
print(f"  any accelerating stage with H between H_reh and H_i = Q H_reh: relic mass at most (1 + ln Q)^3 / Q times the "
      f"constant-H value; largest {ratio.max():.5f} at Q = {Q[ratio.argmax()]:.4f} (27/e^2 = {27 / np.e**2:.5f})")
check("the general bound is 27/e^2 = 3.65 times the constant-H ceiling", abs(ratio.max() - 27 / np.e**2) < 1e-6 and abs(np.log(Q[ratio.argmax()]) - 2) < 1e-3)
plant("the bound with (1 + ln Q)^2", abs(((1 + np.log(Q))**2 / Q).max() - 27 / np.e**2) < 1e-6)

for k in (10.0, 100.0):
    f, rb, rm, kap = metric(k)
    rp = horizons(k)[4]
    u_out = np.sqrt((rp / rb)**3 - 1)
    t_out = u_out * np.sqrt(3) / (4 * k)
    print(f"  k = {k:g}: the expanding edge leaves the white region at u = {u_out:.5f}, t = {t_out:.5f} GM/c^3")
check("a heavy hole's white stretch ends at about 4GM/(3c^3) in a dust universe", abs(t_out - 4 / 3) < 0.01, f"{t_out:.5f}")
plant("the white stretch ending at GM/c^3, the radiation-era value", abs(1.0 - t_out) < 0.01)

a_eq = Or / Om
H_eq = H0 * np.sqrt(cn.E_lcdm(a_eq))
print(f"  at matter-radiation equality the Hubble mass c^3/(2GH) is {c**3 / (2 * G * H_eq) / Msun:.4g} Msun and "
      f"c^3 t/G is {c**3 * cn.t_int(a_eq, cn.E_lcdm) * Gyr / G / Msun:.4g} Msun")

Rs = np.array([1.5, 3.0, 10.0])                                         # radiation: rho R^4 = rho_b B^4, B = 1, C = 1
rho_b_r = 3 / (8 * np.pi)
rho_r = rho_b_r / Rs**4
f_edge = 1 - (8 * np.pi / 3) * rho_r * (1 - rho_r / rho_b_r) * Rs**2
f_form = 1 - 1 / Rs**2 + 1 / Rs**6
check("a comoving sphere in a radiation bounce would need f = 1 - C/r^2 + C B^4/r^6", np.allclose(f_edge, f_form, rtol=1e-12))
plant("the same with dust scaling", np.allclose(1 - (8 * np.pi / 3) * (rho_b_r / Rs**3) * (1 - 1 / Rs**3) * Rs**2, f_form, rtol=1e-12))
m_r = lambda r: (1 - 1 / r**4) / (2 * r)
print(f"  its geometric mass C(1 - B^4/r^4)/(2r) at r = 2, 10, 100 B: {m_r(2):.4g}, {m_r(10):.4g}, {m_r(100):.4g} (in C/B)")
check("that mass falls to zero far out, so no hole of fixed positive mass sits there", m_r(100) < m_r(10) < m_r(2) and m_r(1e6) < 1e-6)

# ---------------------------------------------------------------- 9. remaining numbers for the revision
print("9. Helium in the Eddington track, the photon share of relic heat, and the early expansion under the NEC")
sigT, m_p, eta = 6.6524587e-29, 1.67262192e-27, 0.1
tau_H = eta * sigT * c / (4 * np.pi * G * m_p * (1 - eta)) / (1e6 * yr)          # Myr, pure hydrogen
Yp = 0.245
mu_e = 2 / (2 - Yp)
dt = (cn.t_int(1 / 8.04, cn.E_lcdm) - cn.t_int(1 / 31.0, cn.E_lcdm)) * 1e3          # Myr from z = 30 to 7.04
M_H_track, M_He_track = 100 * np.exp(dt / tau_H), 100 * np.exp(dt * mu_e / tau_H)
print(f"  Salpeter time {tau_H:.3f} Myr (hydrogen), {tau_H / mu_e:.3f} Myr with Y_p = {Yp} (mu_e = {mu_e:.4f}); "
      f"z = 30 to 7.04 lasts {dt:.2f} Myr")
print(f"  a 100 Msun seed reaches {M_H_track:.3e} Msun with hydrogen alone and {M_He_track:.3e} Msun with primordial helium")
check("the hydrogen track reproduces letter_numbers.log N4 (4.746e7)", abs(M_H_track / 4.746e7 - 1) < 0.01, f"{M_H_track:.4e}")
check("helium raises the track to about 3e8 Msun", 2.5e8 < M_He_track < 3.5e8, f"{M_He_track:.3e}")
plant("helium lowering the Eddington rate instead", 2.5e8 < 100 * np.exp(dt / (mu_e * tau_H)) < 3.5e8)

Or_over_Og = 1 + (7 / 8) * (4 / 11)**(4 / 3) * 3.046
print(f"  radiation-to-photon energy ratio Omega_r/Omega_gamma = {Or_over_Og:.4f} (N_eff = 3.046)")
check("Omega_r/Omega_gamma rounds to 1.69", round(Or_over_Og, 2) == 1.69, f"{Or_over_Og:.4f}")
plant("Omega_r/Omega_gamma without the (4/11)^(4/3) neutrino temperature factor", round(1 + (7 / 8) * 3.046, 2) == 1.69)
for lab, frac_all in (("1e4 Msun", 3.91e-19), ("1e5 Msun", 1.24e-17), ("5e7 Msun", 1.38e-13)):
    fg = frac_all * Or_over_Og
    print(f"  {lab}: whole mass as heat at the horizon crossing adds {frac_all:.3g} of all radiation = {fg:.3g} of the photons; "
          f"mu at most 1.401 x that = {1.401 * fg:.3g}")
check("photon share for QSO1-mass relics is 2.3e-13 and mu at most 3.3e-13", abs(1.38e-13 * Or_over_Og - 2.33e-13) < 0.02e-13 and 1.401 * 1.38e-13 * Or_over_Og < 3.4e-13)
check("seeds of 1e4 to 1e5 Msun stay below 1e-16 of the photons", 1.24e-17 * Or_over_Og < 1e-16)
mu_c = 1.401
z2, z3, z4 = 1.6449340668, 1.2020569032, 1.0823232337                    # zeta(2), zeta(3), zeta(4)
mu_from_bose = 1 / (4 * z2 / (3 * z3) - z3 / z4)
print(f"  weak injection at fixed photon number: mu = {mu_from_bose:.4f} x (energy added / photon energy)")
check("mu = 1.401 times the fractional energy (Bose-Einstein integrals)", abs(mu_from_bose - 1.401) < 0.001)
plant("mu from the same integrals with zeta(3)/zeta(4) dropped", abs(1 / (4 * z2 / (3 * z3)) - 1.401) < 0.001)

T = 1.8e-3
g = cn.gstar(T)
N_max = np.log(0.75 * T * 1e9 / rho_over_s) / 3
a_reh = (cn.gs0 / g)**(1 / 3) * cn.T0_GeV / T
H_reh = 1.66 * np.sqrt(g) * T**2 / cn.M_Pl_GeV / cn.hbar_GeV_s
unit = c / (a_reh * np.exp(-N_max) * H_reh) / Mpc * 1e3
nec = 3 * unit
print(f"  NEC: H >= H_reh max(1, (a_d/a)^(3/2)) before reheating, so the bounce-to-reheating path is at most 3 c/(a_d H_reh) = {nec:.3f} kpc at 1.8 MeV")
check("any expansion obeying the NEC between the bounce and reheating at 1.8 MeV supplies at most 20 kpc", 19.0 < nec < 20.0, f"{nec:.3f}")
plant("the bound with the decelerating stretch left out (6.5 kpc)", 19.0 < unit < 20.0)
M_H18 = c**3 / (2 * G * H_reh) / Msun
M_lim18 = M_H18 * (cn.chi_0 / cn.chi_need)**3                           # Appendix B: M_H(T_reh) (chi_0/chi_need)^3
print(f"  horizon mass at 1.8 MeV {M_H18:.4g} Msun; (chi_0/chi_need)^3 = {(cn.chi_0 / cn.chi_need)**3:.4f}")
check("the constant-H ceiling at 1.8 MeV is 5.2e4 Msun", abs(M_lim18 / 5.22e4 - 1) < 0.01, f"{M_lim18:.4g}")
plant("the ceiling from the Hubble radius today in place of chi_need", abs(cn.M_lim(1.8e-3) / 5.22e4 - 1) < 0.01)
ratio_seeds = 1.1853e12 / (27 / np.e**2 * M_lim18)
print(f"  constant-H ceiling at 1.8 MeV {M_lim18:.4g} Msun; general NEC ceiling {27 / np.e**2 * M_lim18:.4g} Msun = "
      f"{27 / np.e**2 * M_lim18 / 4.297e6:.4f} of Sgr A*; seeds of 1e4 Msun (1.1853e12 Msun) exceed it {ratio_seeds:.3g} times")
check("seeds of 1e4 Msun exceed the general ceiling at least six million times", 6.0e6 < ratio_seeds < 6.5e6, f"{ratio_seeds:.3g}")
parent_share = 1 - ratio_seeds**(-1 / 3)
print(f"  relic-only parent share 1 - X^(-1/3) = {parent_share:.4f} for X = {ratio_seeds:.3g}")
check("relic seeds alone leave the parent supplying more than 99% of chi_need", parent_share > 0.99, f"{100 * parent_share:.2f}%")
plant("relic-only parent share at X = 1e4 instead of 6.2e6", (1 - 1e4**(-1 / 3)) > 0.99)
print(f"  1/kappa_- for 10 Msun at M_min = 4.5 Msun: {1e6 / 8.924e4:.2f} microseconds")

# ---------------------------------------------------------------- 10. steelman upgrades (bound star, CM Planck breakdown, near-extremal crossover, pre-annihilation DoF)
print("10. Steelman upgrades: proper-time warning, Planck breakdown, bound star, near-extremal crossover, DoF shift")
al10, f10_fn, fp10_fn, rm10, rp10, rb10 = horizons(10.0 / Mmin_b)
tau_c_us = (rm10**2 / 3.0) * tM10 * 1e6
print(f"  10 Msun (M_min = 4.5 Msun): |tau_edge,c| -> r_-^2/(3M) = {tau_c_us:.2f} microseconds")
check("proper-time advance warning at contact is 6.5 microseconds", abs(tau_c_us - 6.50) < 0.1, f"{tau_c_us:.2f}")
plant("proper-time warning using r_+ instead of r_-", abs((rp10**2 / 3.0) * tM10 * 1e6 - 6.50) < 0.1)

rho_c_over_rhob = (rb10 / rm10)**3
rho_Pl_si = c**5 / (cn.hbar * G**2)
rho_b_45 = rho_b_of(4.5)
K10_asymp = Ks[2]
kd_Pl = np.log(rho_Pl_si / (rho_c_over_rhob * rho_b_45 * K10_asymp))
Delta_Pl_ms = kd_Pl / kap10 * tM10 * 1e3
print(f"  rho_c/rho_b at r_- = {rho_c_over_rhob:.4f}; rho_Pl = {rho_Pl_si:.3e} kg/m^3; kappa_- Delta_Pl = {kd_Pl:.2f}, Delta_Pl = {Delta_Pl_ms:.3f} ms")
check("CM energy density reaches Planck density at kappa_- Delta = 179 (2.0 ms)", round(kd_Pl) == 179 and round(Delta_Pl_ms, 1) == 2.0, f"{kd_Pl:.2f}, {Delta_Pl_ms:.3f}")
plant("Planck delay computed with kappa_+ instead of kappa_-", round(kd_Pl / kp10 * tM10 * 1e3, 1) == 2.0)

def J_E(r_hi, E):
    rb_e = brentq(lambda rr: f10_fn(rr) - E**2, rb10 * 0.5, rm10 * (1 - 1e-14), xtol=1e-15) if E != 1.0 else rb10
    def g(th):
        rr = rb_e + (r_hi - rb_e) * np.sin(th)**2
        dr_dth = 2 * (r_hi - rb_e) * np.sin(th) * np.cos(th)
        return E * dr_dth / (f10_fn(rr) * np.sqrt(max(E**2 - f10_fn(rr), 1e-30)))
    return quad(g, 0, np.pi / 2, limit=600, epsabs=1e-12, epsrel=1e-12)[0], rb_e

for E1_val, target_K in ((0.7, 1.560), (0.4, 1.202)):
    Rmax_e = brentq(lambda rr: f10_fn(rr) - E1_val**2, rp10 * (1 + 1e-12), 1e6)
    rb1 = brentq(lambda rr: f10_fn(rr) - E1_val**2, rb10 * 0.5, rm10 * (1 - 1e-14), xtol=1e-15)
    vals_e = []
    for n_kap in (6.0, 9.0, 12.0):
        rc_e = brentq(lambda rr: J_E(rr, E1_val)[0] + J_E(rr, 1.0)[0] - n_kap / kap10, rb1 * (1 + 1e-8), rm10 - 1e-13 * (rm10 - rb1), xtol=1e-14)
        fv_e = f10_fn(rc_e)
        Gam_e = (E1_val * 1.0 + np.sqrt((E1_val**2 - fv_e) * (1.0 - fv_e))) / fv_e
        vals_e.append(Gam_e * np.exp(-n_kap))
    print(f"  bound star E1 = {E1_val} (R_max = {Rmax_e:.2f} GM/c^2): Gamma exp(-kappa_- Delta_III) = {vals_e[0]:.4f}, {vals_e[1]:.4f}, {vals_e[2]:.4f}")
    check(f"bound star E1 = {E1_val} settles to {target_K}", abs(vals_e[2] - target_K) < 0.002, f"{vals_e[2]:.5f}")
    if E1_val == 0.7:
        rate_b = np.log((vals_e[2] * np.exp(12.0)) / (vals_e[0] * np.exp(6.0))) / (6.0 / kap10)
        plant("bound star growth as exp(2 kappa_- Delta_III)", abs(rate_b / (2 * kap10) - 1) < 0.02)

for dk in (1e-4, 1e-6, 1e-8):
    kk = 1.0 + dk
    al_k = 27 / (16 * kk**2)
    rb_k = (al_k / 2)**(1 / 3)
    rs_k = (2 * al_k)**(1 / 3)
    eps_k = kk**(2 / 3) - 1.0
    fk = lambda rr: -eps_k + (rr - rs_k)**2 * (3 * rr**2 + 2 * rr * rs_k + rs_k**2) / (2 * rs_k * rr**4)
    rm_k = brentq(fk, rb_k, rs_k, xtol=1e-15)
    D_q = 2.0 / np.sqrt((3.0 / rs_k**3) * eps_k)
    def Jk(rr):
        def g(th):
            z = rb_k + (rr - rb_k) * np.sin(th)**2
            return 2 * (rr - rb_k) * np.sin(th) * np.cos(th) / (fk(z) * np.sqrt(max(1 - fk(z), 1e-30)))
        return quad(g, 0, np.pi / 2, limit=600, epsabs=1e-12, epsrel=1e-12)[0]
    rc_k = brentq(lambda rr: 2 * Jk(rr) - D_q, rb_k * (1 + 1e-8), rm_k - 1e-12 * (rm_k - rb_k), xtol=1e-14)
    lhs_q = eps_k * (2 / fk(rc_k)) / 2
    print(f"  near-extremal q = 1, k - 1 = {dk:.0e}: eps(Gamma+1)/2 = {lhs_q:.5f} (sinh^2(1) = {np.sinh(1)**2:.5f})")
check("near-extremal crossover approaches sinh^2(q)", abs(lhs_q - np.sinh(1)**2) < 0.01, f"{lhs_q:.5f}")
plant("near-extremal crossover compared with cosh^2(q)", abs(lhs_q - np.cosh(1)**2) < 0.01)

for M_bh in (1e4, 1e5, 5e7):
    te_bh = G * M_bh * Msun / c**3
    g_est = 10.75 if M_bh <= 1e5 else 3.363
    T_mev = np.sqrt((1 / (2 * te_bh)) * cn.hbar_GeV_s * cn.M_Pl_GeV / (1.66 * np.sqrt(g_est))) * 1e3
    print(f"  re-entry {M_bh:g} Msun: t_e = {te_bh:.3g} s, T_e = {T_mev:.3g} MeV")
rho_factor = (10.75 / 3.363) * (3.909 / 10.75)**(4 / 3)
dof_shift = rho_factor**(-3 / 4)
em_share = 10.75 / 5.5
f_em_1e4 = 3.91e-19 * dof_shift * em_share
f_em_1e5 = 1.24e-17 * dof_shift * em_share
print(f"  pre-e+e- DoF shift = {dof_shift:.4f}, em share 10.75/5.5 = {em_share:.4f}; 1e4 Msun {f_em_1e4:.3e}, 1e5 Msun {f_em_1e5:.3e}")
check("pre-e+e- DoF shift 1.15, em share 1.95, and 1e5 Msun below 1e-16", round(dof_shift, 2) == 1.15 and round(em_share, 2) == 1.95 and f_em_1e5 < 3e-17 < 1e-16)
plant("pre-e+e- em share without e+e- pairs (10.75/2)", round(10.75 / 2, 2) == 1.95)

print(f"\nchecks failed: {fails}; deliberate failures caught: {caught}/{planted}")
