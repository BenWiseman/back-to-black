"""Arithmetic behind the answers to the CQG referees C and D (15 Dec 2026).

Each check prints PASS or FAIL; each plant is a deliberate error that must be caught.
Run: TMPDIR=... OPENBLAS_NUM_THREADS=4 .venv/bin/python adjudicate_cqg_referees.py > adjudicate_cqg_referees.log
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

fails = 0
caught = 0
planted = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  {name}: {'PASS' if ok else 'FAIL'}  {detail}")


def plant(name, ok_if_wrong):
    """ok_if_wrong is what the check above would say about the planted error; it must be False."""
    global caught, planted
    planted += 1
    caught += not ok_if_wrong
    print(f"  deliberate failure, {name}: {'caught' if not ok_if_wrong else 'MISSED'}")


c = 2.99792458e8
G = 6.67430e-11
Msun = 1.98892e30
Mpc = 3.0856775814913673e22
Gyr = 3.15576e16
GeV = 1.602176634e-10
hbarc_GeV_m = 1.973269804e-16

# ---------------------------------------------------------------- 1. fluid accretion before the bounce (D 1a)
print("1. Accretion of the radiation fluid during the contraction (referee D, 1a)")
alpha = 1 / 3
A = (1 + 3 * alpha) ** ((1 + 3 * alpha) / (2 * alpha)) / (4 * alpha ** 1.5)   # Babichev et al. 2004, eq. (9)
rate_fluid = 4 * np.pi * A * (1 + alpha)          # Mdot / (M^2 rho), G = c = 1
rate_capture = 27 * np.pi
k_fluid = rate_fluid * 3 / (32 * np.pi)           # rho = 3/(32 pi s^2) in a radiation contraction
check("A = 2 * 3^(3/2) = 10.392", abs(A - 2 * 3 ** 1.5) < 1e-12, f"{A:.4f}")
check("fluid rate / capture rate = 2.05", abs(rate_fluid / rate_capture - 2.053) < 5e-4, f"{rate_fluid / rate_capture:.4f}")
check("coefficient k = 3 sqrt3 = 5.196", abs(k_fluid - 3 * np.sqrt(3)) < 1e-12, f"{k_fluid:.4f}")
y1, y2 = 2 / (3 * np.sqrt(3)), 2 / 3      # capture radius = Hubble radius; sonic radius 3M = Hubble radius 2s
g1, g2 = 1 + k_fluid * y1, 1 + k_fluid * y2
check("growth by M = 0.385 M_H is exactly 3", abs(g1 - 3) < 1e-12, f"{g1:.4f}")
check("growth by M = (2/3) M_H is 1 + 2 sqrt3 = 4.46", abs(g2 - (1 + 2 * np.sqrt(3))) < 1e-12, f"{g2:.4f}")
# integrate dM/d(-s) = k M^2/s^2 numerically from M0 = 1e-4 s0
s0, M0 = 1.0, 1e-4


def rhs(u, y):          # u = -s runs from -s0 upward; y = [M]
    s = -u
    return [k_fluid * y[0] ** 2 / s ** 2]


for yend, gexp in ((y1, g1), (y2, g2)):
    ev = lambda u, y, ye=yend: y[0] / (-u) - ye
    ev.terminal = True
    sol = solve_ivp(rhs, (-s0, -1e-12), [M0], events=ev, rtol=1e-11, atol=1e-16)
    gnum = sol.y_events[0][0][0] / M0
    gfin = (1 + k_fluid * yend) / (1 + k_fluid * M0 / s0)    # same law, started at M0 = 1e-4 s0 instead of M0 -> 0
    check(f"numerical growth to M/M_H = {yend:.3f} matches the closed form {gfin:.4f} (-> {gexp:.4f} as M0/s0 -> 0)",
          abs(gnum / gfin - 1) < 1e-6, f"{gnum:.4f}")
plant("capture rate 81/32 read as the fluid rate (gives 1.974, not 3)", abs(1 + 81 / 32 * y1 - 3) < 1e-3)

# ---------------------------------------------------------------- 2. growth of inhomogeneity in the contraction (D 3)
print("\n2. Inhomogeneity and shear in a matter contraction (referee D, 3)")
H0 = 67.4e3 / Mpc
Om = 0.315
rho_c = 3 * H0 ** 2 / (8 * np.pi * G)
chi_need = 13584.2 * Mpc                              # closing_numbers.log
a_c = (chi_need * H0 * np.sqrt(Om) / (2 * c)) ** 2    # chi = 2c a^(1/2)/(H0 Om^(1/2))
check("a_c = 0.735 (start of the shortest contraction)", abs(a_c - 0.735) < 5e-4, f"{a_c:.4f}")
tau = 2 * a_c ** 1.5 / (3 * H0 * np.sqrt(Om)) / Gyr
check("that contraction lasts 10.85 Gyr (closing_numbers.log 10.848)", abs(tau - 10.848) < 2e-3, f"{tau:.3f}")
for rho_b in (8.629e18, 2.796e19):                    # bounds from 4.5 and 2.5 Msun (adjudicate_letter_referees.log)
    a_b = (Om * rho_c / rho_b) ** (1 / 3)
    gd, gs = (a_c / a_b) ** 1.5, (a_c / a_b) ** 3
    print(f"  rho_b = {rho_b:.3e} kg/m^3: a_b = {a_b:.3e}, density contrast x {gd:.2e} (a^-3/2), shear/matter x {gs:.2e} (a^-3)")
a_b = (Om * rho_c / 8.629e18) ** (1 / 3)
check("density contrast grows by at least 1e22", (a_c / a_b) ** 1.5 > 1e22, f"{(a_c / a_b) ** 1.5:.2e}")
check("shear relative to matter grows by at least 1e45", (a_c / a_b) ** 3 > 1e45, f"{(a_c / a_b) ** 3:.2e}")
plant("growth with a^-1 in place of a^-3/2 claimed above 1e22", (a_c / a_b) ** 1.0 > 1e22)

# ---------------------------------------------------------------- 3. Nariai mass at the start of inflation (D minor 2b)
print("\n3. Largest black hole an inflating Hubble patch can hold (referee D, minor 2b)")


def M_H_T(T_MeV, g=10.75):
    T = T_MeV * 1e-3
    rho = (np.pi ** 2 / 30) * g * T ** 4 / hbarc_GeV_m ** 3 * GeV / c ** 2
    H = np.sqrt(8 * np.pi * G * rho / 3)
    return c ** 3 / (2 * G * H) / Msun, H


for T in (4.0, 1.8):
    MH, H = M_H_T(T)
    MN = c ** 3 / (3 * np.sqrt(3) * G * H) / Msun
    print(f"  T_reh = {T} MeV: horizon mass {MH:.4e} Msun, Nariai mass {MN:.4e} Msun = {MN / MH:.4f} M_H")
MN18 = c ** 3 / (3 * np.sqrt(3) * G * M_H_T(1.8)[1]) / Msun
check("Nariai mass at 1.8 MeV rounds to 1.8e4 Msun", float(f"{MN18:.1e}") == 1.8e4, f"{MN18:.4e}")
check("horizon mass at 4 MeV is 9.4e3 Msun", abs(M_H_T(4.0)[0] / 9.4e3 - 1) < 0.01, f"{M_H_T(4.0)[0]:.4e}")
plant("Nariai mass taken as the horizon mass (4.6e4 claimed as 1.8e4)", abs(M_H_T(1.8)[0] / 1.8e4 - 1) < 0.01)

# ---------------------------------------------------------------- 4. lattice g* at the bounce bounds (D 4a)
print("\n4. Lattice g* at the bounce-temperature bounds (referee D, 4a)")
S2tab = [(0.00, 10.71), (0.50, 10.74), (1.00, 10.76), (1.25, 11.09), (1.60, 13.68), (2.00, 17.61),
         (2.15, 24.07), (2.20, 29.84), (2.40, 47.83), (2.50, 53.04), (3.00, 73.48), (4.00, 83.10),
         (4.30, 85.56), (4.60, 91.97), (5.00, 102.17), (5.45, 104.98)]     # Borsanyi et al. Table S2
lx, gy = np.array(S2tab).T
g_lat = lambda T: float(CubicSpline(lx, gy)(np.log10(T)))
for T in (150.0, 164.1, 214.8, 224.5, 290.7):
    print(f"  g*({T} MeV) = {g_lat(T):.2f}")
check("g* at 164.1 MeV is 31.6", abs(g_lat(164.1) - 31.6) < 0.05, f"{g_lat(164.1):.2f}")
check("g* at 150 MeV is about 27", abs(g_lat(150.0) - 27) < 0.5, f"{g_lat(150.0):.2f}")
plant("g* 35 at 164 MeV (referee's inversion of the rounded 160 MeV)", abs(g_lat(164.1) - 35) < 0.05)

# ---------------------------------------------------------------- 5. neutron-star cores against the bound (D 4c)
print("\n5. Neutron-star cores against the lowest allowed bounce density (referee D, 4c)")
rho_sat = 0.16e45 * 1.67492750e-27       # n_0 = 0.16 fm^-3 times the neutron mass
for k in (5, 8):
    print(f"  {k} x saturation = {k * rho_sat:.3e} kg/m^3 = {k * rho_sat / 8.629e18:.4f} of rho_b")
check("cores at 5 to 8 times saturation reach 16 to 25 percent of 8.6e18", abs(5 * rho_sat / 8.629e18 - 0.155) < 0.01
      and abs(8 * rho_sat / 8.629e18 - 0.248) < 0.01)

# ---------------------------------------------------------------- 6. heat at re-entry thermalises (D minor 6)
print("\n6. Time at z = 2e6, where thermalisation of injected heat starts to fail (referee D, minor 6)")
Tcmb, Neff, h = 2.7255, 3.046, 0.674
Og = 2.4728e-5 * (Tcmb / 2.7255) ** 4 / h ** 2
Or = Og * (1 + 0.2271 * Neff)
E = lambda a: Om / a ** 3 + Or / a ** 4 + (1 - Om - Or)
t2e6 = quad(lambda a: 1 / (a * H0 * np.sqrt(E(a))), 0, 1 / (1 + 2e6), epsrel=1e-10)[0]
check("z = 2e6 is reached at about 70 days", abs(t2e6 / 86400 - 70) < 3, f"{t2e6 / 86400:.1f} days")
check("re-entry of 5e7 Msun (246 s) is long before", 246 < t2e6 / 100)

# ---------------------------------------------------------------- 7. horizon of the lightest hole (C 4d, minor 2)
print("\n7. Horizon of the lightest black hole at threshold (referee C, 4d and minor 2)")
import contextlib
import io
with contextlib.redirect_stdout(io.StringIO()):
    import closing_numbers as cn
K = 16 / (3 * np.sqrt(3))
rho_b7 = 2e19
alpha7 = 3 * cn.c ** 2 / (2 * np.pi * cn.G * rho_b7)               # m^2
MH7 = cn.c ** 3 / (2 * cn.G * np.sqrt(8 * np.pi * cn.G * rho_b7 / 3))
m7 = cn.G * K * MH7 / cn.c ** 2                                     # GM_min/c^2 in metres
f7 = lambda r: 1 - 2 * m7 / r + alpha7 * m7 ** 2 / r ** 4
rf7 = lambda r: 2 * m7 / r - 4 * alpha7 * m7 ** 2 / r ** 4            # r f'(r)
r_ext = 1.5 * m7
check("at M_min, f and r f' vanish together at r = 1.5 GM/c^2", abs(f7(r_ext)) < 1e-9 and abs(rf7(r_ext)) < 1e-9,
      f"f = {f7(r_ext):.1e}, r f' = {rf7(r_ext):.1e}")
print(f"  rho_b = 2e19 kg/m^3: M_min = {K * MH7 / cn.Msun:.4f} Msun, merged horizon at 1.5 GM/c^2 = {r_ext / 1e3:.3f} km, "
      f"2GM/c^2 = {2 * m7 / 1e3:.3f} km")
check("merged horizon 6.5 km against a Schwarzschild radius of 8.7 km",
      round(r_ext / 1e3, 1) == 6.5 and round(2 * m7 / 1e3, 1) == 8.7, f"{r_ext / 1e3:.3f} km, {2 * m7 / 1e3:.3f} km")
plant("horizon at threshold taken at the Schwarzschild radius 2GM/c^2", abs(f7(2 * m7)) < 1e-9 and abs(rf7(2 * m7)) < 1e-9)

# ---------------------------------------------------------------- 8. growth up to the bounce (C minor 4, with the fluid rate)
print("\n8. Growth from the end of the fluid estimate to the bounce (referee C, minor 4)")
# M never falls and s only falls, so a hole of mass M1 at M1/s1 = y reaches M = M_H = s at some s_e <= s1,
# where M(s_e) = s_e <= s1 = M1/y: the growth from there to M_H is at most 1/y.
g_23 = 1 / y2
cap_edge = (1 + np.sqrt(3)) ** 3
total8 = g2 * g_23 * cap_edge
print(f"  from M/M_H = 2/3 to 1: at most {g_23:.4f}; from 0.385 to 1: at most {1 / y1:.4f}")
print(f"  inflow across the edge no faster than sound, from M = M_H to the bounce: at most {cap_edge:.4f}")
print(f"  in all, fluid estimate to 2/3 then both bounds: at most {total8:.1f}; by way of 0.385: {g1 / y1 * cap_edge:.1f}")
check("growth before the bounce is at most about 140 on the tighter route", 130 < total8 < 145 and total8 < g1 / y1 * cap_edge,
      f"{total8:.1f}")
plant("photon-capture growth 1.974 in place of the fluid's 4.46, claimed as about 140",
      130 < (1 + 81 / 32 * y1) / y1 * cap_edge * y1 / y2 * 1.0 < 145)

# ---------------------------------------------------------------- 9. bounce temperatures with lattice g*(T) (C minor 8, D 4a)
print("\n9. Least bounce temperature for each black-hole mass, lattice g*(T) (referee C minor 8, D 4a)")


def rho_rad9(T_MeV, g):
    T = T_MeV * 1e-3
    return (np.pi ** 2 / 30) * g * T ** 4 / cn.hbarc_GeV_m ** 3 * cn.GeV / cn.c ** 2


def Tb9(mass):
    rho_b = 3 * (cn.c ** 3 / (2 * cn.G * (mass / K) * cn.Msun)) ** 2 / (8 * np.pi * cn.G)
    return brentq(lambda T: rho_rad9(T, g_lat(T)) - rho_b, 20, 5000, xtol=1e-9), rho_b


T9 = {}
for mass in (10.0, 5.0, 4.5, 2.5):
    T9[mass] = Tb9(mass)
    print(f"  black hole of {mass:4.1f} Msun: rho_b > {T9[mass][1]:.4e} kg/m^3, T_b > {T9[mass][0]:.3f} MeV, "
          f"lattice g* {g_lat(T9[mass][0]):.2f}")
prev = {10.0: 164.1, 5.0: 214.8, 4.5: 224.5, 2.5: 290.7}          # adjudicate_letter_referees.log
check("each temperature reproduces adjudicate_letter_referees.log to 0.05 MeV",
      all(abs(T9[k][0] - v) < 0.05 for k, v in prev.items()))
plant("free-gas g* 61.75 for 10 Msun read as the lattice bound",
      abs(brentq(lambda T: rho_rad9(T, 61.75) - T9[10.0][1], 20, 5000) - T9[10.0][0]) < 0.05)

# ---------------------------------------------------------------- 10. the alpha term at a neutron star's surface (C 4c)
print("\n10. Size of the alpha term at the surface of a neutron star (referee C, 4c)")
# alpha G^2 M^2/(c^4 R^4) divided by 2GM/(c^2 R) is alpha G M/(2 c^2 R^3) = 3M/(4 pi rho_b R^3) = mean density / rho_b
for Mns, Rkm in ((1.4, 12.0), (2.0, 12.0)):
    rho_mean = Mns * cn.Msun / (4 / 3 * np.pi * (Rkm * 1e3) ** 3)
    for rb in (8.629e18, 2.796e19):
        al = 3 * cn.c ** 2 / (2 * np.pi * cn.G * rb)
        R = Rkm * 1e3
        direct = (al * cn.G ** 2 * (Mns * cn.Msun) ** 2 / (cn.c ** 4 * R ** 4)) / (2 * cn.G * Mns * cn.Msun / (cn.c ** 2 * R))
        print(f"  {Mns} Msun, radius {Rkm} km, rho_b {rb:.3e}: mean density {rho_mean:.3e} kg/m^3, "
              f"alpha term / Newtonian term = {direct * 100:.2f} % (mean density / rho_b = {rho_mean / rb * 100:.2f} %)")
r10 = 1.4 * cn.Msun / (4 / 3 * np.pi * 12e3 ** 3) / 8.629e18
check("1.4 Msun of radius 12 km at rho_b = 8.6e18: the alpha term is 4.5 % of the Newtonian term", abs(r10 * 100 - 4.5) < 0.05,
      f"{r10 * 100:.2f} %")
plant("radius in the mean density taken as 12 km diameter (6 km radius)",
      abs(1.4 * cn.Msun / (4 / 3 * np.pi * 6e3 ** 3) / 8.629e18 * 100 - 4.5) < 0.05)

print(f"\nchecks failed: {fails}; deliberate failures caught: {caught}/{planted}")
