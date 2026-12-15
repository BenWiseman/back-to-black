"""Arithmetic behind the adjudication of the two cold referee reports on the staged letter (fold 1),
14 Dec 2026. Every number printed is computed here or parsed from a log named next to it. Each check
that could pass while matching nothing has a deliberate failure beside it, which must be caught.

Sources read at source this round (web, HTML only):
  Harada & Carr, PRD 71, 104009 (2005), astro-ph/0412134: Theorem 6 (hydrodynamically produced PBH,
    0 < k <= 1) bounds the ratio of area radii by (2/(1+3k))^3 [3(1+k)/(2(1+sqrt k))]^(3(1+k)/(1+3k)) k^(3/2),
    "a maximum value of 0.309 at k~0.343"; for 0 < k <= 1/3 a causally produced PBH "could be as large as
    the cosmological particle horizon size".
  Hasegawa et al., JCAP 12 (2019) 012, 1908.10189: T_RH >~ 1.8 MeV for 100% radiative decay.
  de Salas et al., PRD 92, 123534 (2015): T_RH > 4.1 MeV (BBN), 4.7 MeV (Planck, free neutrino masses).
  GRAVITY, 2112.07478: M = 4.30e6 Msun.
"""
import contextlib
import io
import re

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

with contextlib.redirect_stdout(io.StringIO()):
    import closing_numbers as cn

G, c, Msun, Mpc, GeV, Gyr = cn.G, cn.c, cn.Msun, cn.Mpc, cn.GeV, cn.Gyr
kpc = Mpc / 1000
fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    fails += not ok


def plant(name, wrong_passes, detail=""):
    """A deliberate failure: the wrong claim must not pass."""
    global fails
    print(f"  deliberate failure, {name}: {'caught' if not wrong_passes else 'NOT CAUGHT'}  {detail}")
    fails += bool(wrong_passes)


def log(path, pattern):
    m = re.search(pattern, open(path).read())
    if m is None:
        raise SystemExit(f"log line missing in {path}: {pattern}")
    return m


K = 16 / (3 * np.sqrt(3))

# ---------------------------------------------------------------- 1. least black-hole mass and passage
print("1. Horizons of Eq. (2) and the trapped edge give the same threshold (referee A1, B A3)")
Ms, al, r = sp.symbols("M alpha r", positive=True)
f = 1 - 2 * Ms / r + al * Ms**2 / r**4                    # G = c = 1
rstar = sp.solve(sp.diff(f, r), r)
fmin = sp.simplify(f.subs(r, rstar[0]))
Mgap = sp.solve(sp.Eq(fmin, 0), Ms)
check("least value of f is at r = (2 alpha M)^(1/3) and equals 1 - (3/2) M/r", len(rstar) == 1
      and sp.simplify(rstar[0] - (2 * al * Ms)**sp.Rational(1, 3)) == 0
      and sp.simplify(fmin - (1 - sp.Rational(3, 2) * Ms / rstar[0])) == 0, str(fmin))
check("f has a negative stretch (horizons) iff M > (4/(3 sqrt3)) sqrt(alpha)", len(Mgap) == 1
      and sp.simplify(Mgap[0] - sp.Rational(4, 3) / sp.sqrt(3) * sp.sqrt(al)) == 0, str(Mgap))
rb_ = sp.symbols("rho_b", positive=True)
MH_b = 1 / (2 * sp.sqrt(sp.Rational(8, 3) * sp.pi * rb_))
check("with alpha = 3/(2 pi rho_b) that mass is 16/(3 sqrt3) M_H(rho_b), the least Hubble-sphere mass",
      sp.simplify(Mgap[0].subs(al, 3 / (2 * sp.pi * rb_)) - sp.Rational(16, 3) / sp.sqrt(3) * MH_b) == 0)
plant("the same with alpha doubled", sp.simplify(Mgap[0].subs(al, 3 / (sp.pi * rb_)) - sp.Rational(16, 3) / sp.sqrt(3) * MH_b) == 0)
print("  So in the model a vacuole has horizons exactly when its edge is trapped at some moment: no vacuole\n"
      "  lighter than M_min was ever black, and every one heavier crosses the trapped and anti-trapped stretches.")

print("\n   Ricci scalar of Eq. (2) extended to r = 0 (referee A7)")
t_, th, ph = sp.symbols("t theta phi")
q = sp.symbols("q", positive=True)
X = [t_, r, th, ph]


def ricci_scalar(fr):
    g = sp.diag(-fr, 1 / fr, r**2, r**2 * sp.sin(th)**2)
    gi = g.inv()
    Gam = [[[sp.simplify(sum(gi[a, d] * (sp.diff(g[d, b], X[cc]) + sp.diff(g[d, cc], X[b]) - sp.diff(g[b, cc], X[d]))
                             for d in range(4)) / 2) for cc in range(4)] for b in range(4)] for a in range(4)]
    Ric = sp.zeros(4)
    for b in range(4):
        for d in range(4):
            Ric[b, d] = sp.simplify(sum(sp.diff(Gam[a][b][d], X[a]) - sp.diff(Gam[a][b][a], X[d])
                                        + sum(Gam[a][a][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][a] for e in range(4))
                                        for a in range(4)))
    return sp.simplify(sum(gi[b, d] * Ric[b, d] for b in range(4) for d in range(4)))


m_ = sp.symbols("m", positive=True)
Rs_sch = ricci_scalar(1 - 2 * m_ / r)
Rs_lm = ricci_scalar(1 - 2 * m_ / r + q / r**4)
check("Schwarzschild: Ricci scalar 0 (control)", sp.simplify(Rs_sch) == 0)
check("Eq. (2): Ricci scalar -6 q / r^6, singular at r = 0 (q = alpha G^2 M^2 / c^4)", sp.simplify(Rs_lm + 6 * q / r**6) == 0,
      str(Rs_lm))
plant("the same claimed with -4 q / r^6", sp.simplify(Rs_lm + 4 * q / r**6) == 0)

# ---------------------------------------------------------------- 2. white while above the line
print("\n2. After the bounce the edge is anti-trapped exactly while M > M_HS, and M_HS -> M_H away from it (A2)")
for mu in (1.2, 10.0, 1e3, 1e6, 1e9):
    M = mu * K                                             # in units of M_H(rho_b)
    x2 = brentq(lambda x: x**-0.5 * (1 - x)**-1.5 - M, 1e-30, 0.25)
    print(f"  M = {mu:g} M_min: white stage ends at rho/rho_b = {x2:.3e}, where M_HS / M_H(rho) = {(1 - x2)**-1.5:.6f}")
    if mu >= 10:
        check(f"  for {mu:g} M_min the white stage ends within 0.2% of M = M_H(t)", (1 - x2)**-1.5 - 1 < 2e-3)
x2_10 = brentq(lambda x: x**-0.5 * (1 - x)**-1.5 - 10 * K, 1e-30, 0.25)
check("referee A's x = 1.06e-3 at the end of the white stage for 10 M_min", abs(x2_10 / 1.06e-3 - 1) < 0.01, f"{x2_10:.4e}")
plant("the white stage claimed to end at rho = rho_b/4 for 10 M_min", abs(x2_10 - 0.25) < 0.01)

# ---------------------------------------------------------------- 3. bounce temperature from black holes we see
print("\n3. In the model stellar collapse bounces at rho_b, so light black holes bound T_b (A1, B A3)")
S2tab = [(0.00, 10.71), (0.50, 10.74), (1.00, 10.76), (1.25, 11.09), (1.60, 13.68), (2.00, 17.61),
         (2.15, 24.07), (2.20, 29.84), (2.40, 47.83), (2.50, 53.04), (3.00, 73.48), (4.00, 83.10),
         (4.30, 85.56), (4.60, 91.97), (5.00, 102.17), (5.45, 104.98)]     # Borsanyi et al. Table S2
lx, gy = np.array(S2tab).T
spl = CubicSpline(lx, gy)
g_lat = lambda T: float(spl(np.log10(T)))


def rho_rad(T_MeV, g):
    T = T_MeV * 1e-3
    return (np.pi**2 / 30) * g * T**4 / cn.hbarc_GeV_m**3 * GeV / c**2


def M_H(rho):
    return c**3 / (2 * G * np.sqrt(8 * np.pi * G * rho / 3)) / Msun


def Tb_for(m):
    rho_b = 3 * (c**3 / (2 * G * (m / K) * Msun))**2 / (8 * np.pi * G)
    return brentq(lambda T: rho_rad(T, g_lat(T)) - rho_b, 20, 5000), rho_b


old = log("adjudicate_letter_mimo.log", r"m = 4\.5 Msun: T_b > [\d.]+ MeV \(g\* 61\.75\), (?P<T1>[\d.]+) MeV[\s\S]*"
                                         r"m = 2\.5 Msun: T_b > [\d.]+ MeV \(g\* 61\.75\), (?P<T2>[\d.]+) MeV")
for m in (2.5, 4.5, 5.0, 10.0):
    T, rho_b = Tb_for(m)
    print(f"  black hole of {m:4.1f} Msun: rho_b > {rho_b:.3e} kg/m^3, T_b > {T:.1f} MeV (lattice g* {g_lat(T):.2f})")
check("4.5 and 2.5 Msun reproduce adjudicate_letter_mimo.log", abs(Tb_for(4.5)[0] - float(old["T1"])) < 0.05
      and abs(Tb_for(2.5)[0] - float(old["T2"])) < 0.05)
plant("free-gas g* 61.75 read as the lattice bound for 4.5 Msun",
      abs(brentq(lambda T: rho_rad(T, 61.75) - Tb_for(4.5)[1], 20, 5000) - Tb_for(4.5)[0]) < 0.05)
for T in (220.0, 224.5, 290.7):
    print(f"  lattice g*({T} MeV) = {g_lat(T):.2f}")

# ---------------------------------------------------------------- 4. S1 inflow caps
print("\n4. Inflow through the edge in a radiation contraction and expansion (A3, B A8)")
rho, v, cs = sp.symbols("rho v c_s", positive=True)
flux = (rho + rho / 3) * v / (1 - v**2)                    # (rho + p) gamma^2 v, p = rho/3, c = 1
check("energy flux of radiation crossing at the sound speed is 2 rho c_s",
      sp.simplify(flux.subs(v, 1 / sp.sqrt(3)) - 2 * rho / sp.sqrt(3)) == 0, str(sp.simplify(flux.subs(v, 1 / sp.sqrt(3)))))
plant("S1's rho c_s read as the same flux", sp.simplify(flux.subs(v, 1 / sp.sqrt(3)) - rho / sp.sqrt(3)) == 0)
# d ln M / dt = 3 phi / R with flux phi rho; with (R|H|)^3 = M/M_H and |H| = 1/(2s): d(M^{1/3})/ds = (k/3) s^{-2/3}, k = 3 phi / 2
for label, phi in (("S1 as staged, flux rho c_s", 1 / np.sqrt(3)), ("perfect fluid at c_s, flux 2 rho c_s", 2 / np.sqrt(3)),
                   ("flux rho c", 1.0)):
    k = 1.5 * phi
    pre = (1 + k)**3
    post = (1 - k)**-3 if k < 1 else np.inf
    print(f"  {label}: k = {k:.4f}; before the bounce, from M = M_H to s = 0: factor {pre:.3f}; "
          f"after it, until re-entry: {'at most %.1f' % post if np.isfinite(post) else 'no limit (k >= 1)'}")


def post_bounce(k, s_end=1e12):
    """Saturated growth after the bounce, from M = 1 at s = 1e-12: dM/ds = k M^(2/3) s^(-2/3); stop when M = s."""
    ev = lambda s, y: y[0] - s
    ev.terminal, ev.direction = True, 0
    sol = solve_ivp(lambda s, y: [k * y[0]**(2 / 3) * s**(-2 / 3)], (1e-12, s_end), [1.0], events=ev, rtol=1e-10, atol=1e-14,
                    max_step=np.inf)
    return sol.y_events[0][0][0] if sol.t_events[0].size else None


exact = lambda k, s0=1e-12: ((1 - k * s0**(1 / 3)) / (1 - k))**3     # M^(1/3) = 1 + k (s^(1/3) - s0^(1/3)), re-entry at M = s
num = post_bounce(0.5)
check("integrator control: k = 0.5 re-enters at the exact ((1 - k s0^(1/3))/(1 - k))^3, about 8", num is not None
      and abs(num / exact(0.5) - 1) < 1e-6, f"{num:.6f} vs exact {exact(0.5):.6f}")
plant("the control read against 8.1", num is not None and abs(num / 8.1 - 1) < 1e-6)
num = post_bounce(np.sqrt(3) / 2)
check("S1's own flux: after the bounce the hole can grow 416-fold before re-entry", num is not None
      and abs(num / exact(np.sqrt(3) / 2) - 1) < 1e-6 and abs(exact(np.sqrt(3) / 2, 0.0) - 415.8) < 0.1,
      f"{num:.2f} vs exact {exact(np.sqrt(3) / 2):.2f}; from s = 0, {exact(np.sqrt(3) / 2, 0.0):.2f}")
plant("S1's 'same caps hold after it' (6.5) against the integration", num is not None and abs(num - 6.498) < 1)
check("full flux (k = sqrt3): no re-entry up to s = 1e12 M_b, so no cap", post_bounce(np.sqrt(3)) is None)
check("before the bounce the full-flux cap is (1 + sqrt3)^3 = 20.4", abs((1 + np.sqrt(3))**3 - 20.39) < 0.01, f"{(1 + np.sqrt(3))**3:.3f}")
print("  plane rarefaction of radiation (p = rho/3) into near-vacuum, solved by an HLL finite-volume scheme")


def rarefaction(n=4000, rho_r=1e-9, t_end=0.4, cfl=0.4):
    """Riemann problem on x in [-1, 1]: radiation at rest with rho = 1 for x < 0, near-vacuum for x > 0.
    Conserved E = (4/3) rho g^2 - rho/3, S = (4/3) rho g^2 v; fluxes S and S v + rho/3."""
    x = np.linspace(-1, 1, n + 1)
    xc = 0.5 * (x[1:] + x[:-1])
    dx = x[1] - x[0]
    rho = np.where(xc < 0, 1.0, rho_r)
    v = np.zeros_like(rho)
    g2 = 1 / (1 - v**2)
    E, S = 4 / 3 * rho * g2 - rho / 3, 4 / 3 * rho * g2 * v

    def prim(E, S):
        Ss = np.where(np.abs(S) < 1e-300, 1e-300, S)
        vv = np.where(np.abs(S) < 1e-14 * E, 3 * S / (4 * E), (2 * E - np.sqrt(np.maximum(4 * E**2 - 3 * S**2, 0))) / Ss)
        vv = np.clip(vv, -1 + 1e-12, 1 - 1e-12)
        return E - S * vv, vv

    cs = 1 / np.sqrt(3)
    t = 0.0
    while t < t_end:
        rho, v = prim(E, S)
        dt = min(cfl * dx, t_end - t)
        EL, ER = np.concatenate([[E[0]], E]), np.concatenate([E, [E[-1]]])          # interfaces, copy boundaries
        SL, SR = np.concatenate([[S[0]], S]), np.concatenate([S, [S[-1]]])
        rL, vL = prim(EL, SL)
        rR, vR = prim(ER, SR)
        lam = lambda vv, sgn: (vv + sgn * cs) / (1 + sgn * vv * cs)
        sL = np.minimum(np.minimum(lam(vL, -1), lam(vR, -1)), 0)
        sR = np.maximum(np.maximum(lam(vL, 1), lam(vR, 1)), 0)
        FEL, FER = SL, SR
        FSL, FSR = SL * vL + rL / 3, SR * vR + rR / 3
        FE = (sR * FEL - sL * FER + sL * sR * (ER - EL)) / (sR - sL)
        FS = (sR * FSL - sL * FSR + sL * sR * (SR - SL)) / (sR - sL)
        E = E - dt / dx * (FE[1:] - FE[:-1])
        S = S - dt / dx * (FS[1:] - FS[:-1])
        t += dt
    rho, v = prim(E, S)
    i0 = np.searchsorted(xc, 0.0)
    return 0.5 * (rho[i0 - 1] + rho[i0]), 0.5 * (v[i0 - 1] + v[i0])


rho0, v0 = rarefaction()
rho_exact = np.exp(-np.arctanh(1 / np.sqrt(3)) * 4 / np.sqrt(3))       # Riemann invariant arctanh v + (sqrt3/4) ln rho
flux_ratio = (4 / 3) * rho0 * v0 / (1 - v0**2) / (2 / np.sqrt(3))
print(f"  at the initial boundary: v = {v0:.4f} (sound speed {1 / np.sqrt(3):.4f}), rho = {rho0:.4f} of the surrounding "
      f"(simple-wave value {rho_exact:.4f}); energy flux = {flux_ratio:.3f} of 2 rho c_s")
check("plane rarefaction: the flow across the initial boundary is sonic, at a density below the surrounding one",
      abs(v0 - 1 / np.sqrt(3)) < 0.01 and abs(rho0 - rho_exact) < 0.01 and flux_ratio < 1)
plant("the same flow read as moving at the speed of light", abs(v0 - 1) < 0.01)
s_, Me = sp.symbols("s M_e", positive=True)
Mc = ((1 + sp.sqrt(3)) * Me**sp.Rational(1, 3) - sp.sqrt(3) * s_**sp.Rational(1, 3))**3
pts = [(1.0, 0.3), (2.0, 0.9), (5.0, 4.0)]
resid = max(abs(float((-sp.diff(Mc, s_) - sp.sqrt(3) * Mc * (s_ / Mc)**sp.Rational(1, 3) / s_).subs({Me: a, s_: b}))) for a, b in pts)
check("closed form M^(1/3) = (1+sqrt3) M_e^(1/3) - sqrt3 s^(1/3) solves d ln M/d(-s) = sqrt3 (M_H/M)^(1/3)/s, M(M_e) = M_e",
      resid < 1e-12 and sp.simplify(Mc.subs(s_, Me) - Me) == 0, f"residual {resid:.1e}")

# ---------------------------------------------------------------- 5. matter that came through limits inflation
print("\n5. If our matter came through, it alone limits inflation after the bounce (A4, B A1, B A2)")
rho_c_eV_cm3 = cn.rho_crit * c**2 / 1.602176634e-19 / 1e6
s0_cm3 = cn.s0 / 1e6
Oc = 0.120 / cn.h**2
mps_all = cn.Om * rho_c_eV_cm3 / s0_cm3
mps_dm = Oc * rho_c_eV_cm3 / s0_cm3
print(f"  rho_c = {rho_c_eV_cm3:.1f} eV/cm^3, s0 = {s0_cm3:.1f}/cm^3: matter per unit entropy {mps_all:.4f} eV (all), {mps_dm:.4f} eV (dark)")
check("dark matter per unit entropy is referee A's 0.437 eV", abs(mps_dm - 0.437) < 0.002, f"{mps_dm:.4f}")


def a_reh(T_GeV, g):
    return (cn.gs0 / g)**(1 / 3) * cn.T0_GeV / T_GeV


def H_reh(T_GeV, g):
    return 1.66 * np.sqrt(g) * T_GeV**2 / cn.M_Pl_GeV / cn.hbar_GeV_s       # 1/s


worst = 0.0
for T_MeV in (1.8, 4.1, 10.0, 100.0, 1000.0, 1e6):
    T = T_MeV * 1e-3
    g = 10.75 if T_MeV < 10 else g_lat(T_MeV) if T_MeV < 2.8e5 else 106.75
    Nmax = np.log(0.75 * T * 1e9 / mps_all) / 3
    comov_reh = c / (a_reh(T, g) * H_reh(T, g)) / Mpc                    # comoving Hubble radius at reheating, Mpc
    supplied = comov_reh * np.exp(Nmax)
    Nneed = np.log(cn.chi_need / comov_reh)
    worst = max(worst, supplied)
    print(f"  T_reh = {T_MeV:g} MeV: at most {Nmax:.2f} e-folds against {Nneed:.2f} needed; they supply {supplied * 1000:.2f} kpc")
    if T_MeV == 4.1:
        Nmax_dm = np.log(0.75 * T * 1e9 / mps_dm) / 3
        check("dark matter alone at 4.1 MeV: referee A's N <= 5.26", abs(Nmax_dm - 5.26) < 0.01, f"{Nmax_dm:.3f}")
        plant("the same without the cube root (N = ln of the ratio)", abs(3 * Nmax_dm - 5.26) < 0.01)
check("for every T_reh >= 1.8 MeV inflation after the bounce supplies under 10 kpc of the 13.6 Gpc", worst * 1000 < 10,
      f"largest {worst * 1000:.2f} kpc")
fl = cn.floor_matter(cn.chi_need - worst)
print(f"  floor with that inflation allowed: {fl:.4f} Gyr (pure matter, against {cn.floor_matter(cn.chi_need):.4f} with none)")
check("so the floor is 10.85 Gyr whatever the relics weigh", abs(fl - 10.848) < 0.001, f"{fl:.4f}")

print("\n   The floor needs all our matter: dark matter alone (B A1)")
tau_dm = Oc * cn.H0**2 * (cn.chi_need * Mpc)**3 / (12 * c**3) / Gyr
tau_all = cn.Om * cn.H0**2 * (cn.chi_need * Mpc)**3 / (12 * c**3) / Gyr
print(f"  Omega_c = {Oc:.4f}: floor {tau_dm:.3f} Gyr, history {cn.age_0 + tau_dm:.2f} Gyr; Omega_m = {cn.Om}: "
      f"{tau_all:.3f} Gyr, history {cn.age_0 + tau_all:.2f} Gyr")
check("dark matter alone gives referee B's 9.10 and 22.9 Gyr", abs(tau_dm - 9.10) < 0.01 and abs(cn.age_0 + tau_dm - 22.9) < 0.05)
check("all matter gives the letter's 10.8 and 24.6 Gyr", abs(tau_all - 10.848) < 0.001 and abs(cn.age_0 + tau_all - 24.64) < 0.01)

print("\n   What relics alone give, without our matter (for the record)")
V = cn.V_obs / Mpc**3
seeds = 1e-5 * V * 1e4                                                    # Msun, one 1e4 seed per LRD
rho_seeds = seeds * Msun / (V * Mpc**3)
Om_rel = rho_seeds / cn.rho_crit
tau_rel = Om_rel * cn.H0**2 * (cn.chi_need * Mpc)**3 / (12 * c**3)
t_rad = (cn.chi_need * Mpc)**2 * cn.H0 * np.sqrt(cn.Or) / (2 * c**2) / Gyr
print(f"  seeds of 1e4 Msun at LRD abundance: Omega {Om_rel:.2e}, matter floor {tau_rel / 86400:.1f} days; "
      f"radiation alone with F = 1: {t_rad:.3f} Gyr")
check("radiation alone with F = 1 gives referee B's 0.65 Gyr", abs(t_rad - 0.65) < 0.01, f"{t_rad:.3f}")

# ---------------------------------------------------------------- 6. inflation ceiling with the S3 criterion
print("\n6. Inflation ceiling when inflation must supply chi_need, as S3 requires (A6, B A5, B A6)")
ratio = (cn.chi_0 / cn.chi_need)**3
print(f"  chi_0 = {cn.chi_0:.1f} Mpc, chi_need = {cn.chi_need:.1f} Mpc: (chi_0/chi_need)^3 = {ratio:.4f} Hubble volumes at the start of inflation")


def M_lim_need(T_MeV, g=10.75):
    T = T_MeV * 1e-3
    return c**3 / (2 * G * H_reh(T, g)) / Msun * ratio


def M_lim_need_eflods(T_MeV, g=10.75):
    """the same from (3/4) T s0 V e^(-3N) with e^N = chi_need a_reh H_reh / c"""
    T = T_MeV * 1e-3
    eN = cn.chi_need * Mpc * a_reh(T, g) * H_reh(T, g) / c
    return 0.75 * T * cn.s0 * cn.V_obs * eN**-3 / cn.Msun_GeV


for T in (1.8, 4.0, 4.1):
    a1, a2 = M_lim_need(T), M_lim_need_eflods(T)
    print(f"  T_reh = {T} MeV: M_lim = {a1:.4e} Msun (horizon masses), {a2:.4e} (e-folds); "
          f"/ Sgr A* 4.30e6 = {a1 / 4.30e6:.4f}; 1e4 seeds / M_lim = {1e-5 * V * 1e4 / a1:.3e}")
    check(f"  two routes agree at {T} MeV", abs(a1 / a2 - 1) < 1e-3)
old_lim = cn.M_lim(4e-3)
check("textbook ceiling x (c/H0 / chi_need)^3 gives the same at 4 MeV", abs(old_lim * (cn.hubble_Mpc / cn.chi_need)**3 / M_lim_need(4.0) - 1) < 2e-3,
      f"{old_lim:.4e} x {(cn.hubble_Mpc / cn.chi_need)**3:.4f}")
plant("the distance D to last scattering used in place of chi_need",
      abs(M_lim_need(4.0) / ratio * (cn.chi_0 / cn.chi_star)**3 / M_lim_need(4.0) - 1) < 1e-2)
print(f"  coefficient at 4 MeV, g* 10.75: {M_lim_need(4.0):.4e} Msun; textbook {old_lim:.4e}, ratio {old_lim / M_lim_need(4.0):.2f}")
check("the 1.8 MeV ceiling is about a hundredth of Sgr A*", 0.008 < M_lim_need(1.8) / 4.30e6 < 0.0125, f"{M_lim_need(1.8) / 4.30e6:.4f}")
check("seeds of 1e4 Msun outweigh the 1.8 MeV ceiling twenty million times", 2.0e7 <= 1e-5 * V * 1e4 / M_lim_need(1.8) < 2.5e7)

# ---------------------------------------------------------------- 7. width needs only that inflation did not do it
print("\n7. Width of the parent region (relics alone)")
check("chi_0 = D + chi_rec, so chi_0 + chi_need = 2 D", abs(cn.chi_0 + cn.chi_need - 2 * cn.chi_star) < 1e-6,
      f"{cn.chi_0 + cn.chi_need:.3f} vs {2 * cn.chi_star:.3f} Mpc")
w = 2 * cn.chi_star / cn.chi_0
print(f"  width 2D / chi_0 = {w:.4f}, volume {w**3:.3f}")
for Xr in (1e3, 2e7, 2.2e7):
    print(f"  relics X = {Xr:.1e} times the ceiling: inflation supplies at most {cn.chi_need * Xr**(-1 / 3):.1f} Mpc; width at least "
          f"{(cn.chi_0 + cn.chi_need * (1 - Xr**(-1 / 3))) / cn.chi_0:.4f}")
w2e7 = (cn.chi_0 + cn.chi_need * (1 - 2e7**(-1 / 3))) / cn.chi_0
check("relics alone (X >= 2e7) keep the region at least 1.95 times as wide as chi_0", w2e7 >= 1.95, f"{w2e7:.4f}")
plant("the same claimed at least 1.96 without the matter premise", w2e7 >= 1.96)

# ---------------------------------------------------------------- 8. Harada & Carr bounds at k = 1/3
print("\n8. Largest primordial black hole at formation (Harada & Carr 2005)")
th6 = lambda k: (2 / (1 + 3 * k))**3 * (3 * (1 + k) / (2 * (1 + np.sqrt(k))))**(3 * (1 + k) / (1 + 3 * k)) * k**1.5
th4 = lambda k: (2 / (1 + 3 * k))**3 * (3 * (1 + k) / 4)**(3 * (1 + k) / (1 + 3 * k))
best = minimize_scalar(lambda k: -th6(k), bounds=(0.01, 1), method="bounded")
print(f"  Theorem 6 at k = 1/3: {th6(1 / 3):.4f}; its maximum {th6(best.x):.4f} at k = {best.x:.3f}; Theorem 4 at k -> 1/3: {th4(1 / 3 + 1e-9):.4f}")
check("Theorem 6 reproduces the paper's 0.309 at k ~ 0.343", abs(th6(best.x) - 0.309) < 0.001 and abs(best.x - 0.343) < 0.003)
check("a hydrodynamically produced hole in radiation is under a third of the Hubble radius", th6(1 / 3) < 1 / 3, f"{th6(1 / 3):.4f}")
plant("the same claimed under a quarter", th6(1 / 3) < 0.25)

# ---------------------------------------------------------------- 9. re-entry of heavy relics
print("\n9. Re-entry times")
for m in (1e4, 5e7, 1e9, 1e10):
    print(f"  {m:.0e} Msun re-enters at t = GM/c^3 = {G * m * Msun / c**3:.4g} s = {G * m * Msun / c**3 / 3600:.3g} h")

print(f"\nfailures: {fails}")
