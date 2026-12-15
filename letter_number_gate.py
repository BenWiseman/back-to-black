"""Number gate for letter_bh_older.tex and letter_supplement.tex.

Every number in the letter body (abstract to the end of the text, bibliography excluded) must be
claimed by one entry below. An entry names its source: a log line (whose value is compared with the
text, allowing only rounding to the digits the text shows), a reference in the bibliography, a
formula checked here with sympy, a definition, or a name. Whatever no entry claims is a failure, and
so is an entry that matches nothing (a stale entry hides a changed sentence).

The gate is then run on four planted copies of the letter, each of which must fail:
  P1 an extra sentence with a new number; P2 a logged value changed past rounding;
  P3 a headline age changed past rounding; P4 a number word changed.

    python letter_number_gate.py            (writes nothing; print to letter_number_gate.log)
"""
import os
import re
import sys
import tempfile

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "letter_bh_older.tex")
SUPP = os.path.join(HERE, "letter_supplement.tex")
SUPP_START = "\\appendix"
NUM = r"[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?"
WORDS = r"\b(twice|doubles?|thousand|million|billion|tenth|twentieth|hundredth|hundred|third|twenty|five|four|three|six|seven|eight|nine|ten|half)\b"


def normalize(src, start="\\begin{document}", end="\\begin{thebibliography}"):
    body = src[src.index(start):(src.index(end) if end else len(src))]
    t = re.sub(r"(?<!\\)%.*", "", body)
    t = re.sub(r"\\(cite|ref|label|eqref)\{[^}]*\}", " ", t)
    t = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\begin\{figure\}\[[^\]]*\]", " ", t)
    t = re.sub(r"\\times\s*10\^\{(-?\d+)\}", r"e\1", t)
    t = re.sub(r"\\times\s*10\^(\d)", r"e\1", t)
    t = re.sub(r"(?<![\d.])10\^\{(-?\d+)\}", r"1e\1", t)
    t = re.sub(r"(?<![\d.])10\^(\d)", r"1e\1", t)
    t = t.replace("\\,", " ").replace("~", " ").replace("--", "-").replace("\n", " ")
    return re.sub(r"\s+", " ", t)


def pat(template):
    """Literal text, flexible whitespace; {a}..{j} capture numbers."""
    r = re.escape(template)
    r = re.sub(r"(?:\\ )+", r"\\s*", r)
    for g in "abcdefghij":
        r = re.sub(r"(?<!\\frac)\\\{" + g + r"\\\}", f"(?P<{g}>{NUM})", r)
    return r


def rounds_to(text_num, value):
    """True if value rounds to text_num at the digits text_num shows (trailing integer zeros are not
    significant)."""
    m = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?(?:e(-?[0-9]+))?", text_num)
    ip, fp, ex = m.group(1), m.group(2) or "", int(m.group(3) or 0)
    if fp:
        unit = 10.0 ** (-len(fp))
    else:
        unit = 10.0 ** (len(ip) - len(ip.rstrip("0"))) if ip.rstrip("0") else 1.0
    unit *= 10.0 ** ex
    return abs(float(text_num) - value) <= 0.5 * unit * (1 + 1e-9)


def logline(name, regex):
    path = os.path.join(HERE, name)
    with open(path) as f:
        m = re.search(regex, f.read(), re.M)
    return m


# ---------------------------------------------------------------- formula checks (sympy)
G, c, rho, rhob, R, M, t, H, x = sp.symbols("G c rho rho_b R M t H x", positive=True)
alpha = 3 * c**2 / (2 * sp.pi * G * rhob)
H2 = sp.Rational(8, 3) * sp.pi * G * rho * (1 - rho / rhob)
MH = lambda r: c**3 / (2 * G * sp.sqrt(sp.Rational(8, 3) * sp.pi * G * r))
THR = sp.Rational(16, 3) / sp.sqrt(3)


def f_edge():
    f = 1 - 2 * G * M / (c**2 * R) + alpha * G**2 * M**2 / (c**4 * R**4)
    f = f.subs(M, sp.Rational(4, 3) * sp.pi * rho * R**3)
    return sp.simplify(f - (1 - H2 * R**2 / c**2)) == 0


def f_rb():
    return sp.simplify(3 * M / (4 * sp.pi * rhob) - alpha * G * M / (2 * c**2)) == 0


def f_MHS():
    MHS = sp.Rational(4, 3) * sp.pi * rho * (c / sp.sqrt(H2))**3
    ratio = sp.simplify((MHS / MH(rhob)).subs(rho, x * rhob))
    return sp.simplify(ratio - x**sp.Rational(-1, 2) * (1 - x)**sp.Rational(-3, 2)) == 0


def f_min():
    y = x**sp.Rational(-1, 2) * (1 - x)**sp.Rational(-3, 2)
    crit = sp.solve(sp.diff(sp.log(y), x), x)
    return crit == [sp.Rational(1, 4)] and sp.simplify(y.subs(x, sp.Rational(1, 4)) - THR) == 0


def f_lmyz():
    return sp.simplify(sp.Rational(4, 3) / sp.sqrt(3) * c**2 * sp.sqrt(alpha) / G - THR * MH(rhob)) == 0


def f_rs_hubble():
    Hcl = sp.sqrt(sp.Rational(8, 3) * sp.pi * G * rhob)
    return sp.simplify(2 * G * MH(rhob) / c**2 - c / Hcl) == 0


def f_MHt():
    return sp.simplify(c**3 / (2 * G * (1 / (2 * t))) - c**3 * t / G) == 0


def f_te():
    tt = sp.solve(sp.Eq(c * 2 * t, 2 * G * M / c**2), t)
    return tt == [G * M / c**3]


def f_scaling():
    return sp.simplify(sp.diff(sp.log(MH(rho)), rho) * rho) == sp.Rational(-1, 2)


def f_null():
    return sp.expand(-(H * R + c) * (H * R - c) / c**2 - (1 - H**2 * R**2 / c**2)) == 0


def f_gscale():
    T, g = sp.symbols("T g", positive=True)
    rho_T = sp.pi**2 / 30 * g * T**4
    Mm = THR * MH(rho_T)
    return (sp.simplify(sp.diff(sp.log(Mm), T) * T) == -2 and sp.simplify(sp.diff(sp.log(Mm), g) * g) == sp.Rational(-1, 2))


s_, M0, s0_, Me = sp.symbols("s M_0 s_0 M_e", positive=True)


def f_s1_setup():
    rho_r = 3 / (32 * sp.pi * s_**2)
    Hh = sp.sqrt(sp.Rational(8, 3) * sp.pi * rho_r)
    return sp.simplify(Hh - 1 / (2 * s_)) == 0 and sp.simplify(1 / (2 * Hh) - s_) == 0


def f_s1_capture():
    return sp.simplify(27 * sp.pi * M**2 * 3 / (32 * sp.pi * s_**2) - sp.Rational(81, 32) * M**2 / s_**2) == 0


def f_s1_solution():
    Ms = 1 / (1 / M0 - sp.Rational(81, 32) * (1 / s_ - 1 / s0_))
    return (sp.simplify(-sp.diff(Ms, s_) - sp.Rational(81, 32) * Ms**2 / s_**2) == 0
            and sp.simplify(Ms.subs(s_, s0_) - M0) == 0)


def f_s1_validity():
    return abs(float(2 / (3 * sp.sqrt(3))) - 0.385) < 5e-4


def f_s1_edge():
    Hh = sp.symbols("H_h", positive=True)
    Mv = sp.Rational(4, 3) * sp.pi * (3 * Hh**2 / (8 * sp.pi)) * R**3      # dust-free edge mass, rho = 3H^2/(8 pi)
    MHh = 1 / (2 * Hh)
    ok1 = sp.simplify(Mv / MHh - (R * Hh)**3) == 0
    rate = sp.sqrt(3) / ((M / MHh)**sp.Rational(1, 3) / Hh)               # 3 c_s / R with c_s = 1/sqrt3
    target = sp.sqrt(3) / 2 * (s_ / M)**sp.Rational(1, 3) / s_
    ok2 = sp.simplify(rate.subs(Hh, 1 / (2 * s_)) - target) == 0
    return ok1 and ok2


def f_s1_closed():
    Mc = ((1 + sp.sqrt(3) / 2) * Me**sp.Rational(1, 3) - sp.sqrt(3) / 2 * s_**sp.Rational(1, 3))**3
    lhs = -sp.diff(Mc, s_)
    rhs = sp.sqrt(3) / 2 * Mc * (s_ / Mc)**sp.Rational(1, 3) / s_
    pts = [(1.0, 0.3), (2.0, 0.9), (5.0, 4.0)]
    ok = all(abs(float((lhs - rhs).subs({Me: a, s_: b}))) < 1e-12 for a, b in pts)
    return ok and sp.simplify(Mc.subs(s_, Me) - Me) == 0 and abs(float((1 + sp.sqrt(3) / 2)**3) - 6.498) < 1e-3


def f_s1_edge2():
    Hh = sp.symbols("H_h", positive=True)
    Mv = sp.Rational(4, 3) * sp.pi * (3 * Hh**2 / (8 * sp.pi)) * R**3
    MHh = 1 / (2 * Hh)
    ok1 = sp.simplify(Mv / MHh - (R * Hh)**3) == 0
    rate = 6 / sp.sqrt(3) / ((M / MHh)**sp.Rational(1, 3) / Hh)                # 6 c_s / R with c_s = 1/sqrt3
    target = sp.sqrt(3) * (s_ / M)**sp.Rational(1, 3) / s_
    ok2 = sp.simplify(rate.subs(Hh, 1 / (2 * s_)) - target) == 0
    return ok1 and ok2


def f_s1_closed2():
    Mc = ((1 + sp.sqrt(3)) * Me**sp.Rational(1, 3) - sp.sqrt(3) * s_**sp.Rational(1, 3))**3
    lhs = -sp.diff(Mc, s_)
    rhs = sp.sqrt(3) * Mc * (s_ / Mc)**sp.Rational(1, 3) / s_
    pts = [(1.0, 0.3), (2.0, 0.9), (5.0, 4.0)]
    ok = all(abs(float((lhs - rhs).subs({Me: a, s_: b}))) < 1e-12 for a, b in pts)
    return ok and sp.simplify(Mc.subs(s_, Me) - Me) == 0 and abs(float((1 + sp.sqrt(3))**3) - 20.392) < 1e-3


def f_rad_s():
    T, g = sp.symbols("T g", positive=True)
    rho_r = sp.pi**2 / 30 * g * T**4
    s_ent = sp.Rational(4, 3) * rho_r / T
    return sp.simplify(rho_r - sp.Rational(3, 4) * T * s_ent) == 0


def f_hreh():
    return abs(float(sp.sqrt(8 * sp.pi**3 / 90)) - 1.66) < 0.005


def f_s3_pm():
    a, ac, H0s, Om = sp.symbols("a a_c H_0 Omega_m", positive=True)
    Hm = H0s * sp.sqrt(Om) * a**sp.Rational(-3, 2)
    chi = sp.integrate(c / (a**2 * Hm), (a, 0, ac))
    tau = sp.integrate(1 / (a * Hm), (a, 0, ac))
    ok = (sp.simplify(chi - 2 * c * sp.sqrt(ac) / (H0s * sp.sqrt(Om))) == 0
          and sp.simplify(tau - 2 * ac**sp.Rational(3, 2) / (3 * H0s * sp.sqrt(Om))) == 0)
    X_ = sp.symbols("chi", positive=True)
    ac_sol = sp.solve(sp.Eq(2 * c * sp.sqrt(ac) / (H0s * sp.sqrt(Om)), X_), ac)[0]
    return ok and sp.simplify(tau.subs(ac, ac_sol) - Om * H0s**2 * X_**3 / (12 * c**3)) == 0


def f_rhocrit():
    Gn, Mpc_m, Msun_kg = 6.67430e-11, 3.0856775814913673e22, 1.98847e30
    H100 = 1e5 / Mpc_m
    return abs(3 * H100**2 / (8 * 3.141592653589793 * Gn) * Mpc_m**3 / Msun_kg / 2.775e11 - 1) < 5e-4


def f_extremal():
    m, al, r = sp.symbols("m alpha r", positive=True)
    f = 1 - 2 * m / r + al * m**2 / r**4
    mmin = sp.Rational(4, 3) / sp.sqrt(3) * sp.sqrt(al)                 # LMYZ least mass, G = c = 1
    fs = f.subs(m, mmin)
    rr = sp.Rational(3, 2) * mmin
    return sp.simplify(fs.subs(r, rr)) == 0 and sp.simplify(sp.diff(fs, r).subs(r, rr)) == 0


def f_s1_fluid():
    w = sp.Rational(1, 3)
    A = (1 + 3 * w)**((1 + 3 * w) / (2 * w)) / (4 * w**sp.Rational(3, 2))  # Babichev et al. 2004
    k = sp.simplify(4 * sp.pi * A * (1 + w) * 3 / (32 * sp.pi))
    ratio = sp.simplify(4 * sp.pi * A * (1 + w) / (27 * sp.pi))
    return sp.simplify(A - 6 * sp.sqrt(3)) == 0 and sp.simplify(k - 3 * sp.sqrt(3)) == 0 and abs(float(ratio) - 2.0528) < 1e-4


def f_s1_solution2():
    w = sp.Rational(1, 3)
    A = (1 + 3 * w)**((1 + 3 * w) / (2 * w)) / (4 * w**sp.Rational(3, 2))  # Babichev et al. 2004
    rho = 3 / (32 * sp.pi * s_**2)                                           # radiation, G = c = 1
    k_text = 3 * sp.sqrt(3)                                                  # coefficient printed in the solution
    Ms = 1 / (1 / M0 - k_text * (1 / s_ - 1 / s0_))
    rate = 4 * sp.pi * A * Ms**2 * (1 + w) * rho                             # dM/d(-s) from the fluid rate itself
    return (sp.simplify(-sp.diff(Ms, s_) - rate) == 0 and sp.simplify(Ms.subs(s_, s0_) - M0) == 0)


def f_s1_growth():
    k = 3 * sp.sqrt(3)
    y = sp.symbols("y", positive=True)
    # 1/M = 1/M0 - k/s (s0 -> infinity) gives M/M0 = 1 + k M/s
    Mo = sp.symbols("M_o", positive=True)
    sol = sp.solve(sp.Eq(1 / M, 1 / Mo - k / s_), Mo)[0]
    growth = sp.simplify((M / sol).subs(M, y * s_))
    return (sp.simplify(growth - (1 + k * y)) == 0 and sp.simplify(growth.subs(y, 2 / (3 * sp.sqrt(3))) - 3) == 0
            and sp.simplify(growth.subs(y, sp.Rational(2, 3)) - (1 + 2 * sp.sqrt(3))) == 0)


def f_nariai():
    m, Hh, r = sp.symbols("m H r", positive=True)
    f = 1 - 2 * m / r - Hh**2 * r**2                                     # Schwarzschild-de Sitter, G = c = 1
    sol = sp.solve([f, sp.diff(f, r)], [m, r], dict=True)
    mN = [d[m] for d in sol if d[m].is_positive][0]
    return sp.simplify(mN - 1 / (3 * sp.sqrt(3) * Hh)) == 0 and sp.simplify(mN / (1 / (2 * Hh)) - 2 / (3 * sp.sqrt(3))) == 0


def f_fig_t():
    tt = sp.symbols("t", real=True)
    rho_t = rhob / (1 + 6 * sp.pi * G * rhob * tt**2)                   # dust through the bounce
    Ht = -sp.diff(rho_t, tt) / (3 * rho_t)
    ok = sp.simplify(Ht**2 - sp.Rational(8, 3) * sp.pi * G * rho_t * (1 - rho_t / rhob)) == 0
    t1 = sp.sqrt(3) / sp.sqrt(6 * sp.pi * G * rhob)
    return ok and sp.simplify(rho_t.subs(tt, t1) - rhob / 4) == 0 and sp.simplify(rho_t.subs(tt, -t1) - rhob / 4) == 0


def f_rad_edge():
    B, v, Hd, r = sp.symbols("B v H_dot r", positive=True)
    # 1. FLRW radial flux projection: G_uu = 3 H^2, G_ee = -2 Hd - 3 H^2
    Guu = 3 * H**2
    Gee = -2 * Hd - 3 * H**2
    proj = sp.simplify((Guu + Gee) * v / (1 - v**2))
    ok1 = sp.simplify(proj - (-2 * v * Hd / (1 - v**2))) == 0
    # 2. Comoving radiation metric function and Misner-Sharp mass
    C = sp.Rational(8, 3) * sp.pi * rhob * B**4
    rho_rad = rhob * (B / r)**4
    H2_rad = sp.Rational(8, 3) * sp.pi * rho_rad * (1 - rho_rad / rhob)
    f_rad = 1 - H2_rad * r**2
    ok2 = sp.simplify(f_rad - (1 - C / r**2 + C * B**4 / r**6)) == 0
    m_rad = sp.Rational(1, 2) * r * (1 - f_rad)
    ok3 = sp.simplify(m_rad - C * (1 - B**4 / r**4) / (2 * r)) == 0
    return ok1 and ok2 and ok3


def f_rad_ms():
    a, R_, H_, v, rho_ = sp.symbols("a R H v rho", real=True)
    # d/dt (4 pi / 3 rho R^3) with drho/dt = -4 H rho, dR/dt = H R + v, p = rho/3
    drho = -4 * H_ * rho_
    dR = H_ * R_ + v
    dm = sp.Rational(4, 3) * sp.pi * (drho * R_**3 + 3 * rho_ * R_**2 * dR)
    rhs = 4 * sp.pi * R_**2 * (rho_ * v - (rho_ / 3) * H_ * R_)
    return sp.simplify(dm - rhs) == 0


def f_nec_inf():
    Q, u = sp.symbols("Q u", positive=True)
    I_bound = sp.integrate(1, (u, 0, sp.log(Q))) + sp.integrate(Q * sp.exp(-u), (u, sp.log(Q), sp.oo))
    ok1 = sp.simplify(I_bound - (1 + sp.log(Q))) == 0
    ratio = (1 + sp.log(Q))**3 / Q
    crit = sp.solve(sp.diff(ratio, Q), Q)
    # critical points: Q = e^-1 (value 0) and Q = e^2 (maximum 27/e^2)
    peak = sp.simplify(ratio.subs(Q, sp.exp(2)))
    return ok1 and sp.exp(2) in crit and sp.simplify(peak - 27 / sp.exp(2)) == 0


def f_nec_early():
    ad, a = sp.symbols("a_d a", positive=True)
    val = sp.integrate(1 / (a**2 * (ad / a)**sp.Rational(3, 2)), (a, 0, ad)) + sp.integrate(1 / a**2, (a, ad, sp.oo))
    return sp.simplify(val - 3 / ad) == 0


def f_photon_ratio():
    val = 1 + sp.Rational(7, 8) * (sp.Rational(4, 11))**sp.Rational(4, 3) * sp.Rational(3046, 1000)
    return abs(float(val) - 1.6918) < 2e-4


def f_collision():
    m, al, r, tau, k_ = sp.symbols("m alpha r tau k", positive=True)
    rb = (al * m / 2)**sp.Rational(1, 3)
    f = 1 - 2 * m / r + al * m**2 / r**4
    w2 = sp.simplify(1 - f)
    ok1 = sp.simplify(w2 - (2 * m / r) * (1 - rb**3 / r**3)) == 0
    # Trajectory R(tau) = (rb^3 + 9/2 m tau^2)^(1/3) obeys dR/dtau = sqrt(1 - f)
    R_tau = (rb**3 + sp.Rational(9, 2) * m * tau**2)**sp.Rational(1, 3)
    dR2 = sp.diff(R_tau, tau)**2
    ok2 = sp.simplify(dR2 - w2.subs(r, R_tau)) == 0
    # Relative Lorentz factor: (1 + w^2)/f = 2/f - 1
    ok3 = sp.simplify((1 + (1 - f)) / f - (2 / f - 1)) == 0
    # Double root at al = 27/16 m^2, r_* = 3/2 m
    f_crit = f.subs(al, sp.Rational(27, 16) * m**2)
    r_star = sp.Rational(3, 2) * m
    ok4 = (sp.simplify(f_crit.subs(r, r_star)) == 0
           and sp.simplify(sp.diff(f_crit, r).subs(r, r_star)) == 0
           and sp.simplify(sp.diff(f_crit, r, 2).subs(r, r_star) - 4 / r_star**2) == 0)
    # Subcritical minimum at r_min = 3/2 k^(-2/3) m -> f_min = 1 - k^(2/3)
    f_sub = f.subs(al, sp.Rational(27, 16) * m**2 / k_**2)
    r_sub = sp.Rational(3, 2) * m * k_**sp.Rational(-2, 3)
    ok5 = sp.simplify(f_sub.subs(r, r_sub) - (1 - k_**sp.Rational(2, 3))) == 0
    return ok1 and ok2 and ok3 and ok4 and ok5


def f_bound_star():
    m, al, r, E1, E2, f_s, rh = sp.symbols("m alpha r E_1 E_2 f rho_c", positive=True)
    f_e = 1 - 2 * m / r + al * m**2 / r**4
    Rdot2 = E1**2 - f_e
    Rddot = sp.diff(Rdot2, r) / 2
    ok1 = sp.simplify((Rddot + sp.diff(f_e, r) / 2) / sp.sqrt(Rdot2 + f_e)) == 0
    w1, w2 = sp.sqrt(E1**2 - f_s), sp.sqrt(E2**2 - f_s)
    Ggen = sp.simplify(-(-f_s * (E1 / f_s) * (E2 / f_s) + (1 / f_s) * w1 * (-w2)))
    ok2 = sp.simplify(Ggen - (E1 * E2 + w1 * w2) / f_s) == 0 and sp.simplify(Ggen.subs({E1: 1, E2: 1}) - (2 / f_s - 1)) == 0
    rm_s = sp.symbols("r_m", positive=True)
    rb3 = al * m / 2
    # f(rm) = 0 => rb3 = rm^3 - rm^4/(2m)
    tau_sq = sp.simplify(2 * (rm_s**3 - (rm_s**3 - rm_s**4 / (2 * m))) / (9 * m))
    ok3 = sp.simplify(tau_sq - rm_s**4 / (9 * m**2)) == 0
    return ok1 and ok2 and ok3


def f_near_ext():
    y, yc, q = sp.symbols("y y_c q", positive=True)
    # integral from yc > 1 to oo of 1/(y^2 - 1) = (1/2) ln((yc+1)/(yc-1)) = acoth(yc)
    # setting acoth(yc) = q => yc = coth(q), so 1/(yc^2 - 1) = sinh^2(q)
    lhs = sp.simplify((sp.coth(q)**2 - 1)**(-1))
    return sp.simplify(lhs - sp.sinh(q)**2) == 0


FORMULAS = {"extremal": f_extremal, "s1_fluid": f_s1_fluid, "s1_solution2": f_s1_solution2, "s1_growth": f_s1_growth,
            "nariai": f_nariai, "fig_t": f_fig_t,
            "rad_edge": f_rad_edge, "rad_ms": f_rad_ms, "nec_inf": f_nec_inf,
            "nec_early": f_nec_early, "photon_ratio": f_photon_ratio, "collision": f_collision,
            "bound_star": f_bound_star, "near_ext": f_near_ext,
            "edge": f_edge, "rb": f_rb, "MHS": f_MHS, "min": f_min, "lmyz": f_lmyz,
            "rs_hubble": f_rs_hubble, "MHt": f_MHt, "te": f_te, "scaling": f_scaling,
            "null": f_null, "gscale": f_gscale, "s1_setup": f_s1_setup, "s1_capture": f_s1_capture,
            "s1_solution": f_s1_solution, "s1_validity": f_s1_validity, "s1_edge": f_s1_edge, "s1_closed": f_s1_closed,
            "s1_edge2": f_s1_edge2, "s1_closed2": f_s1_closed2,
            "rad_s": f_rad_s, "hreh": f_hreh, "s3_pm": f_s3_pm, "rhocrit": f_rhocrit}
import functools as _ft
FORMULAS = {k: _ft.lru_cache(maxsize=1)(v) for k, v in FORMULAS.items()}


# ---------------------------------------------------------------- registry
# (id, template, kind, source, check)
#   kind log:     source = (file, regex with named groups); check(text_groups, log_match) -> bool
#   kind cite:    source = bibitem key; check(text_groups) -> bool or None
#   kind formula: source = key of FORMULAS (or a list of keys)
#   kind def / name / unit: source = reason
R_ = rounds_to
fl = lambda m, k: float(m.group(k))

REG = [
    # abstract
    ("thr_abs", r"$16/(3\sqrt3)\approx{a}$ times the classical horizon mass", "log",
     ("swiss_bounce.log", r"threshold M_min = (?P<L>[\d.]+) M_H\(rho_b\)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["min"]()),
    ("coll_abs", r"reaching ${a}$ at ${b} M_\odot$ for a {c} ms delay, and exceeding the Planck density at {d} ms", "log",
     ("adjudicate_round2.log", r"a delay of 1 ms is [\d.]+ GM/c\^3, kappa_- Delta = [\d.]+, so Gamma = 10\^(?P<LG>[\d.]+)"
                                r"[\s\S]*Delta_Pl = (?P<DP>[\d.]+) ms"),
     lambda g, m: R_(g["a"], 10 ** fl(m, "LG")) and (g["b"], g["c"]) == ("10", "1") and R_(g["d"], fl(m, "DP"))),
    ("gw_abs", r"a {a}-{b} $M_\odot$ black hole in GW230529 puts $\rho_b$ above {c} to {d} times nuclear saturation density", "log",
     ("adjudicate_round2.log", r"M_min = 4\.5 Msun needs rho_b > [\d.e+]+ kg/m\^3 = (?P<R1>[\d.]+) times nuclear saturation[\s\S]*"
                                r"M_min = 2\.5 Msun needs rho_b > [\d.e+]+ kg/m\^3 = (?P<R2>[\d.]+) times nuclear saturation"),
     lambda g, m: (g["a"], g["b"]) == ("2.5", "4.5") and R_(g["c"], fl(m, "R1")) and R_(g["d"], fl(m, "R2"))),
    ("twent_abs", r"leaves at most a twentieth of our Galaxy's central black hole in relics", "log",
     ("adjudicate_round2.log", r"general NEC ceiling [\d.e+]+ Msun = (?P<L>[\d.]+) of Sgr A\*"),
     lambda g, m: 0.03 <= fl(m, "L") <= 0.07),
    ("floor_abs", r"no negative vacuum energy, contraction lasted at least {a} billion years", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+(?P<L>[\d.]+) Gyr"),
     lambda g, m: R_(g["a"], fl(m, "L"))),
    # opening
    ("qso1_z", r"lensed little red dot at redshift {a}", "cite", "Juodzbalis", lambda g: g["a"] == "7.04"),
    ("qso1_mass", r"at about ${a} M_\odot$, at least twice the mass of the stars around it", "cite", "Juodzbalis",
     lambda g: g["a"] == "5e7"),
    ("lrd_n", r"number about ${a}$ per comoving Mpc$^3$ at $z\approx{b}$", "cite", "Matthee",
     lambda g: g["a"] == "1e-5" and g["b"] == "5"),
    ("mu_open", r"those that formed between about ${a}$ and ${b} M_\odot$ would have distorted", "cite", "NakamaCarrSilk2018",
     lambda g: (g["a"], g["b"]) == ("1e5", "1e12")),
    ("cc_mh", r"which gives a least mass equal to the horizon mass at $\rho_b$", "log",
     ("adjudicate_letter_mimo.log", r"Carr-Coley: mean density 3M/\(4 pi R_S\^3\) = rho_b gives exactly M_H\(rho_b\): PASS"), None),
    ("thr_intro", r"$M_{\min}=\frac{16}{3\sqrt3}M_H(\rho_b)$, {a} times Carr and Coley's estimate", "log",
     ("swiss_bounce.log", r"threshold M_min = (?P<L>[\d.]+) M_H\(rho_b\)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["min"]()),
    # model
    ("ricci", r"$-6\alpha G^2M^2/(c^4r^6)$", "log",
     ("adjudicate_letter_referees.log", r"Eq\. \(2\): Ricci scalar -6 q / r\^6, singular at r = 0 \(q = alpha G\^2 M\^2 / c\^4\): PASS"), None),
    ("r0", r"$r=0$", "def", "centre of the vacuole", None),
    ("eq_bounce", r"\begin{equation} H^2=\frac{8\pi G}{3} \rho\left(1-\frac{\rho}{\rho_b}\right), \end{equation}",
     "def", "effective bounce law of loop quantum cosmology, as used by LMYZ", None),
    ("eq_f", r"\begin{equation} f(r)=1-\frac{2GM}{c^2r}+\frac{\alpha G^2M^2}{c^4r^4}. \end{equation}", "cite", "LMYZ", None),
    ("junction", r"$M=\frac{4\pi}{3}\rho R^3$", "def", "Einstein-Straus junction: mass of the dust removed", None),
    ("alpha", r"$\alpha=3c^2/(2\pi G\rho_b)$", "formula", "edge", None),
    ("eq_edge", r"\begin{equation} f(R)=1-\frac{H^2R^2}{c^2} \end{equation}", "formula", "edge", None),
    ("null", r"$f=-(HR+c)(HR-c)/c^2$", "formula", "null", None),
    ("rb", r"$r_b=(\alpha GM/2c^2)^{1/3}$", "formula", "rb", None),
    ("MHS_def", r"$M_{HS}=\frac{4\pi}{3}\rho (c/|H|)^3$", "def", "mass inside the Hubble radius", None),
    ("MH_def", r"$M_H(\rho)=c^3/(2GH_{\rm cl})$, $H_{\rm cl}^2=8\pi G\rho/3$", "def", "classical horizon mass", None),
    ("eq_MHS", r"\begin{equation} M_{HS}=M_H(\rho_b) x^{-1/2}(1-x)^{-3/2}, \end{equation}", "formula", "MHS", None),
    ("xmin", r"least value at $x=1/4$", "formula", "min", None),
    ("H0bounce", r"where $H=0$", "def", "the bounce", None),
    ("eq_Mmin", r"M_{\min}=\frac{16}{3\sqrt3} M_H(\rho_b)\approx{a} M_H(\rho_b),", "log",
     ("swiss_bounce.log", r"threshold M_min = (?P<L>[\d.]+) M_H\(rho_b\)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["min"]()),
    ("lmyz_min", r"$\frac{4}{3\sqrt3} c^2\sqrt\alpha/G$", "log",
     ("swiss_bounce.log", r"P2 M_min = \(4/\(3 sqrt3\)\) sqrt\(alpha\) = LMY Eq\. 8: PASS"),
     lambda g, m: FORMULAS["lmyz"]()),
    ("rs_hubble", r"Schwarzschild radius is {a} times the classical Hubble radius", "log",
     ("swiss_bounce.log", r"threshold M_min = (?P<L>[\d.]+) M_H\(rho_b\)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["rs_hubble"]()),
    ("example", r"At $\rho_b={a}$ kg m$^{-3}$ that Hubble radius is {b} km, and the lightest black hole weighs ${c} M_\odot$ "
                r"with a Schwarzschild radius of {d} km", "log",
     ("letter_numbers.log", r"example rho_b = 2e19 kg/m\^3: classical Hubble radius (?P<L>[\d.]+) km, M_min (?P<L2>[\d.]+) "
                            r"Msun, its Schwarzschild radius (?P<L3>[\d.]+) km"),
     lambda g, m: g["a"] == "2e19" and R_(g["b"], fl(m, "L")) and R_(g["c"], fl(m, "L2")) and R_(g["d"], fl(m, "L3"))),
    ("extremal", r"at that mass its two horizons merge at ${a} GM/c^2$, {b} km", "log",
     ("adjudicate_cqg_referees.log", r"merged horizon at 1\.5 GM/c\^2 = (?P<L>[\d.]+) km"),
     lambda g, m: g["a"] == "1.5" and R_(g["b"], fl(m, "L")) and FORMULAS["extremal"]()),
    ("twice_edge", r"only marginally trapped, twice.", "def", "two marginal crossings (before and after bounce)", None),
    ("seq_text", r"this sequence at ${a}$ and ${b} M_{\min}$, and at ${c} M_{\min}$", "log",
     ("swiss_bounce.log", r"sequence for 10\.0 M_min: PASS[\s\S]*sequence for 1\.2 M_min: PASS[\s\S]*sequence for 0\.8 M_min: PASS  \['A'\]"),
     lambda g, m: (g["a"], g["b"], g["c"]) == ("1.2", "10", "0.8")),
    # collapse
    ("coll_lag", r"the Killing time from $r_b$ to $r_c$ is $\Delta/{a}$", "formula", "collision", lambda g: g["a"] == "2"),
    ("coll_eq", r"\begin{equation} \Gamma=\frac{{a}}{f(r_c)}-{b} \end{equation}", "formula", "collision",
     lambda g: (g["a"], g["b"]) == ("2", "1")),
    ("coll_double", r"at $M=M_{\min}$ as $(c\Delta/r_*)^{a}$, with $r_*={b} GM/c^{c}$", "log",
     ("adjudicate_round2.log", r"at M = M_min the boost grows as \(Delta/r_\*\)\^2: PASS"),
     lambda g, m: (g["a"], g["b"], g["c"]) == ("2", "1.5", "2") and FORMULAS["collision"]()),
    ("coll_sub", r"below $M_{\min}$ it never exceeds ${a}/[{b}-(M/M_{\min})^{2/3}]-{c}$", "log",
     ("adjudicate_round2.log", r"below M_min the boost never exceeds 2/\(1 - k\^\(2/3\)\) - 1"),
     lambda g, m: (g["a"], g["b"], g["c"]) == ("2", "1", "1") and FORMULAS["collision"]()),
    ("coll_1ms", r"A ${a} M_\odot$ hole with $M_{\min}={b} M_\odot$ has $1/\kappa_-={c} \mu$s, so a delay of {d} ms gives "
                 r"$\kappa_-\Delta={e}$ and $\Gamma\approx{f}$", "log",
     ("adjudicate_round2.log", r"a delay of 1 ms is [\d.]+ GM/c\^3, kappa_- Delta = (?P<KD>[\d.]+), so Gamma = 10\^(?P<LG>[\d.]+)"
                                r"[\s\S]*1/kappa_- for 10 Msun at M_min = 4\.5 Msun: (?P<US>[\d.]+) microseconds"),
     lambda g, m: (g["a"], g["b"], g["d"]) == ("10", "4.5", "1") and R_(g["c"], fl(m, "US"))
     and R_(g["e"], fl(m, "KD")) and R_(g["f"], 10 ** fl(m, "LG"))),
    ("coll_planck", r"tending to $cr_-^2/(3GM)$ (${a} \mu$s for ${b} M_\odot$ at $M_{\min}={c} M_\odot$). In the centre-of-mass frame of the "
                    r"two dust flows, each of proper density $\rho_c=\rho_b(r_b/r_c)^3$, the invariant energy density is "
                    r"$\rho_{\rm CM}=\rho_c(\Gamma+1)=2\rho_c/f(r_c)$, which exceeds the Planck density at a delay of {d} ms ($\kappa_-\Delta={e}$)", "log",
     ("adjudicate_round2.log", r"\|tau_edge,c\| -> r_-\^2/\(3M\) = (?P<TC>[\d.]+) microseconds[\s\S]*"
                               r"kappa_- Delta_Pl = (?P<KP>[\d.]+), Delta_Pl = (?P<DP>[\d.]+) ms"),
     lambda g, m: (g["b"], g["c"]) == ("10", "4.5") and R_(g["a"], fl(m, "TC")) and R_(g["d"], fl(m, "DP"))
     and R_(g["e"], fl(m, "KP")) and FORMULAS["bound_star"]()),
    ("coll_bound", r"($0<E_1<1$) matches the same exterior metric ( ) with the same mass $M$ and threshold $M_{\min}$; either the faster edge catches "
                   r"it before $r_-$, or it turns inside $r_-$ and collides head-on with $\Gamma=[E_1E_2+\sqrt{(E_1^2-f)(E_2^2-f)}]/f(r_c)$",
     "formula", "bound_star", None),
    # caption
    ("cap_min", r"$16/(3\sqrt3)$ at $\rho=\rho_b/4$", "formula", "min", None),
    ("cap_seq", r"holes of {a} and {b} times it cross", "log",
     ("swiss_bounce.log", r"sequence for 10\.0 M_min: PASS[\s\S]*sequence for 1\.2 M_min: PASS"),
     lambda g, m: (g["a"], g["b"]) == ("10", "1.2")),
    ("cap_08", r"a vacuole of {a} times it never holds a black hole", "log",
     ("swiss_bounce.log", r"sequence for 0\.8 M_min: PASS  \['A'\]"), lambda g, m: g["a"] == "0.8"),
    ("MHt_def", r"$M_H(t)=c^3t/G$", "formula", "MHt", None),
    ("MHt", r"$c^3t/G$", "formula", "MHt", None),
    ("cap_dots", r"Relics of ${a}$, ${b}$ and ${c} M_\odot$ sit super-Hubble above it until the horizon mass reaches them at $t=GM/c^3$", "log",
     ("letter_figure.py", r"for M in \[1e4, 1e5, 5e7\]:"),
     lambda g, m: (g["a"], g["b"], g["c"]) == ("1e4", "1e5", "5e7") and FORMULAS["te"]()),
    ("cap_mu", r"excluded between about ${a}$ and ${b} M_\odot$ (dashed from ${c} M_\odot$)", "cite", "NakamaCarrSilk2018",
     lambda g: (g["a"], g["b"], g["c"]) == ("1e5", "1e12", "1e5")),
    ("seed", r"a ${a} M_\odot$ seed born at $z={b}$", "log",
     ("letter_numbers.log", r"100 Msun seed born at z = 30 \(t = 0\.0986 Gyr\) reaches (?P<L>[\d.e+]+) Msun by z = 7\.04"),
     lambda g, m: (g["a"], g["b"]) == ("100", "30")),
    # beyond dust
    ("rad_5e8", r"scaled back to ${a}$ kg m$^{-3}$, today's radiation would outweigh today's matter ${b}$ times", "log",
     ("adjudicate_round2.log", r"bounce at (?P<R>[\d.e+]+) kg/m\^3 with today's radiation: a_b = [\d.e-]+, radiation/matter there (?P<L>[\d.e+]+)"),
     lambda g, m: R_(g["a"], fl(m, "R")) and R_(g["b"], fl(m, "L"))),
    ("rad_poly", r"terms in $r^{-2}$ and $r^{-6}$", "formula", "rad_edge", None),
    ("rad_fluid", r"makes it {a} times heavier by the time it reaches {b} of the horizon mass", "log",
     ("adjudicate_cqg_referees.log", r"growth by M = 0\.385 M_H is exactly 3: PASS\s+(?P<G1>[\d.]+)"),
     lambda g, m: g["a"] == "3" and abs(fl(m, "G1") - 3) < 1e-3 and R_(g["b"], 2 / (3 * 3 ** 0.5)) and FORMULAS["s1_growth"]()),
    ("rad_comp", r"compression alone raises the energy inside a comoving sphere as $1/a$", "formula", "rad_ms", None),
    ("inner_twice", r"crosses the inner horizon twice", "log",
     ("swiss_bounce.log", r"regions A -> B -> C -> B' -> A"), None),
    # which holes
    ("rho_eq", r"$\rho_b\ge8c^6/(9\pi G^3M^2)$", "log",
     ("adjudicate_round2.log", r"M_min = 10\.0 Msun needs rho_b > (?P<L>[\d.e+]+) kg/m\^3"),
     lambda g, m: abs((8 * 299792458**6 / (9 * 3.141592653589793 * 6.6743e-11**3 * (10 * 1.98847e30)**2)) / fl(m, "L") - 1) < 1e-3),
    ("rho_10_5", r"A black hole of ${a} M_\odot$ needs $\rho_b\ge{b}$ kg m$^{-3}$, {c} times the density of nuclear matter at saturation, "
                 r"and one of ${d} M_\odot$ {e} times it", "log",
     ("adjudicate_round2.log", r"M_min = 10\.0 Msun needs rho_b > (?P<R10>[\d.e+]+) kg/m\^3 = (?P<S10>[\d.]+) times nuclear saturation[\s\S]*"
                                r"M_min = 5\.0 Msun needs rho_b > [\d.e+]+ kg/m\^3 = (?P<S5>[\d.]+) times nuclear saturation"),
     lambda g, m: (g["a"], g["d"]) == ("10", "5") and R_(g["b"], fl(m, "R10")) and R_(g["c"], fl(m, "S10")) and R_(g["e"], fl(m, "S5"))),
    ("gw_sat", r"{a} to {b} times saturation density", "log",
     ("adjudicate_round2.log", r"M_min = 4\.5 Msun needs rho_b > [\d.e+]+ kg/m\^3 = (?P<R1>[\d.]+) times nuclear saturation[\s\S]*"
                                r"M_min = 2\.5 Msun needs rho_b > [\d.e+]+ kg/m\^3 = (?P<R2>[\d.]+) times nuclear saturation"),
     lambda g, m: R_(g["a"], fl(m, "R1")) and R_(g["b"], fl(m, "R2"))),
    ("mmin_T", r"$M_{\min}={a} (4 \mathrm{MeV}/T_b)^2 (10.75/g_*)^{1/2} M_\odot$", "log",
     ("letter_numbers_fold1.log", r"M_min\(4 MeV, g\* 10\.75\) = (?P<L>[\d.]+) Msun[\s\S]*formula equals the direct value at 1000\.0 MeV: PASS"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["gscale"]()),
    ("gstar", r"species: {a} at a few MeV, about {b} at {c} MeV and {d} at {e} GeV", "log",
     ("adjudicate_letter_mimo.log", r"g_rho\(    4\.0 MeV\): spline\s+(?P<L>[\d.]+)[\s\S]*g_rho\(  150\.0 MeV\): spline\s+(?P<L2>[\d.]+)"
                                    r"[\s\S]*g_rho\( 1000\.0 MeV\): spline\s+(?P<L3>[\d.]+)[\s\S]*\nfailures: 0"),
     lambda g, m: R_(g["a"], fl(m, "L")) and R_(g["b"], fl(m, "L2")) and g["c"] == "150" and R_(g["d"], fl(m, "L3"))
     and g["e"] == "1"),
    ("tb_bounds", r"densities of radiation at {a} MeV ($g_*={b}$) for ${c} M_\odot$, {d} MeV ($g_*={e}$) for ${f} M_\odot$ "
                  r"and {g} to {h} MeV ($g_*$ from {i} to {j}) for", "log",
     ("adjudicate_cqg_referees.log", r"black hole of 10\.0 Msun: rho_b > [\d.e+]+ kg/m\^3, T_b > (?P<T10>[\d.]+) MeV, lattice g\* (?P<G10>[\d.]+)\n"
                                     r"\s+black hole of  5\.0 Msun: rho_b > [\d.e+]+ kg/m\^3, T_b > (?P<T5>[\d.]+) MeV, lattice g\* (?P<G5>[\d.]+)\n"
                                     r"\s+black hole of  4\.5 Msun: rho_b > [\d.e+]+ kg/m\^3, T_b > (?P<T45>[\d.]+) MeV, lattice g\* (?P<G45>[\d.]+)\n"
                                     r"\s+black hole of  2\.5 Msun: rho_b > [\d.e+]+ kg/m\^3, T_b > (?P<T25>[\d.]+) MeV, lattice g\* (?P<G25>[\d.]+)"),
     lambda g, m: (g["c"], g["f"]) == ("10", "5") and R_(g["a"], fl(m, "T10")) and R_(g["b"], fl(m, "G10"))
     and R_(g["d"], fl(m, "T5")) and R_(g["e"], fl(m, "G5")) and R_(g["g"], fl(m, "T45")) and R_(g["h"], fl(m, "T25"))
     and R_(g["i"], fl(m, "G45")) and R_(g["j"], fl(m, "G25"))),
    ("tb_4b", r"A bounce as dilute as radiation at {a} MeV, which would allow no black hole below ${b} M_\odot$, is ruled out", "log",
     ("letter_numbers.log", r"T_b =\s+4\.0 MeV \(g\* 10\.75\): .*M_min = (?P<L>[\d.e+]+) Msun"),
     lambda g, m: g["a"] == "4" and R_(g["b"], fl(m, "L")) and fl(m, "L") > 4.5),
    ("gw_mass", r"weighed {a}-{b} $M_\odot$", "cite", "GW230529", lambda g: (g["a"], g["b"]) == ("2.5", "4.5")),
    ("gw_bound", r"exceeds ${a}$ kg m$^{-3}$ for {b} $M_\odot$ and ${c}$ kg m$^{-3}$ for {d} $M_\odot$", "log",
     ("letter_numbers_extra.log", r"m = 2\.5 Msun: rho_b >= (?P<L2>[\d.e+]+) kg/m\^3[\s\S]*m = 4\.5 Msun: rho_b >= "
                                  r"(?P<L>[\d.e+]+) kg/m\^3"),
     lambda g, m: R_(g["a"], fl(m, "L")) and g["b"] == "4.5" and R_(g["c"], fl(m, "L2")) and g["d"] == "2.5"),
    ("ns", r"{a} \% for a star of ${b} M_\odot$ and radius {c} km at the least allowed $\rho_b$, and cores at five to eight times "
           r"nuclear saturation density would reach {d} to {e} \% of that density", "log",
     ("adjudicate_cqg_referees.log", r"1\.4 Msun, radius 12\.0 km, rho_b 8\.629e\+18: [^\n]*= (?P<P>[\d.]+) % \(mean density[\s\S]*"),
     lambda g, m: R_(g["a"], fl(m, "P")) and (g["b"], g["c"]) == ("1.4", "12")
     and R_(g["d"], 100 * fl(logline("adjudicate_cqg_referees.log", r"5 x saturation = [\d.e+]+ kg/m\^3 = (?P<L>[\d.]+) of rho_b"), "L"))
     and R_(g["e"], 100 * fl(logline("adjudicate_cqg_referees.log", r"8 x saturation = [\d.e+]+ kg/m\^3 = (?P<L>[\d.]+) of rho_b"), "L"))),
    # re-entry
    ("dust_reentry", r"about $4GM/(3c^3)$ after the bounce", "log",
     ("adjudicate_round2.log", r"a heavy hole's white stretch ends at about 4GM/\(3c\^3\) in a dust universe: PASS\s+(?P<L>[\d.]+)"),
     lambda g, m: abs(fl(m, "L") - 4 / 3) < 0.01),
    ("m_decay4", r"the horizon mass at that moment, ${a} M_\odot$ at {b} MeV", "log",
     ("adjudicate_round2.log", r"horizon mass c\^3/\(2GH\) at 4\.0 MeV: (?P<L>[\d.]+) Msun"),
     lambda g, m: g["b"] == "4" and R_(g["a"], fl(m, "L"))),
    ("third", r"has an apparent horizon at most about {a} of the cosmological one", "log",
     ("adjudicate_letter_referees.log", r"Theorem 6 at k = 1/3: (?P<L>[\d.]+)"), lambda g, m: R_(g["a"], fl(m, "L"))),
    ("thermal", r"long before $z\approx{a}$, about {b} days after the bang", "log",
     ("adjudicate_cqg_referees.log", r"z = 2e6 is reached at about 70 days: PASS\s+(?P<L>[\d.]+) days"),
     lambda g, m: g["a"] == "2e6" and R_(g["b"], fl(m, "L"))),
    ("damp_z", r"near $1+z={a}$ for ${b} M_\odot$", "log",
     ("adjudicate_round2.log", r"5e\+07 Msun: re-entry at [\d.]+ s, comoving wavenumber [\d.]+ Mpc\^-1, damps at 1\+z = (?P<L>[\d.e+]+)"),
     lambda g, m: g["b"] == "5e7" and R_(g["a"], fl(m, "L"))),
    ("MH_near", r"$c^3/(2G|H|)$", "formula", "MHt", None),
    ("rad_clock", r"clock ($H=1/(2t)$)", "formula", "MHt", None),
    ("MH1s", r"${a} M_\odot$ at one second", "log", ("pitch_numbers.log", r"P1 M_H\(1 s\) = (?P<L>[\d.e]+) Msun: PASS"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["MHt"]()),
    ("te", r"It reaches $M$ at $t=GM/c^3$: after {a} s for ${b} M_\odot$, {c} s for ${d} M_\odot$", "log",
     ("letter_numbers.log", r"M = 1e\+04 Msun: .*t_e = (?P<L>[\d.]+) s;[^\n]*\n\s+M = 1e\+05 Msun: .*t_e = (?P<L2>[\d.]+) s;"),
     lambda g, m: R_(g["a"], fl(m, "L")) and R_(g["c"], fl(m, "L2")) and (g["b"], g["d"]) == ("1e4", "1e5") and FORMULAS["te"]()),
    ("te_5e7", r"and {a} minutes for ${b} M_\odot$", "log",
     ("letter_numbers.log", r"K5 re-entry t_e = GM/c\^3 for 5e7 Msun, 246\.3 s: PASS  (?P<L>[\d.]+) s"),
     lambda g, m: R_(g["a"], fl(m, "L") / 60) and g["b"] == "5e7"),
    ("mu_range", r"make holes between about ${a}$ and ${b} M_\odot$ would have left a $\mu$-distortion", "cite", "NakamaCarrSilk2018",
     lambda g: (g["a"], g["b"]) == ("1e5", "1e12")),
    ("heat_photon", r"seeds of ${a}$-${b} M_\odot$ at the abundance of little red dots would add less than ${c}$ to the energy density "
                    r"of the photons, and holes born as heavy as QSO1's ${d}$, which makes $\mu$ at most ${e}$ , against FIRAS's limit of ${f}$", "log",
     ("adjudicate_round2.log", r"1e5 Msun: whole mass as heat at the horizon crossing adds [\d.e-]+ of all radiation = (?P<P1>[\d.e-]+) of the photons"
                                r"[\s\S]*5e7 Msun: whole mass as heat at the horizon crossing adds [\d.e-]+ of all radiation = (?P<P2>[\d.e-]+) of the photons; "
                                r"mu at most 1\.401 x that = (?P<MU>[\d.e-]+)"),
     lambda g, m: (g["a"], g["b"], g["f"]) == ("1e4", "1e5", "9e-5") and fl(m, "P1") < float(g["c"])
     and R_(g["d"], fl(m, "P2")) and R_(g["e"], fl(m, "MU")) and float(g["e"]) >= fl(m, "MU")),
    ("re_ratio", r"heavier than by the factor $GM/(c^3t)$", "formula", "MHt", None),
    ("req", r"long before matter dominates, when the horizon mass is about ${a} M_\odot$", "log",
     ("adjudicate_round2.log", r"at matter-radiation equality the Hubble mass c\^3/\(2GH\) is (?P<L>[\d.e+]+) Msun"),
     lambda g, m: R_(g["a"], fl(m, "L"))),
    # conformal bangs
    ("weyl_schw", r"$C_{abcd}C^{abcd}=48G^2M^2/(c^4R^6)$", "log",
     ("adjudicate_pass1.log", r"P Schwarzschild Weyl square = 48 M\^2/r\^6: PASS"), None),
    ("conf_def", r"Regularity of the rescaled cosmological metric $\tilde g=g/a^2$ as $a\to0$", "def", "conformally smooth bang", None),
    ("weyl_omega", r"forces $\Omega\propto 1/a$ at the edge by continuity", "log",
     ("adjudicate_pass1.log", r"P metric Omega\^2 g: Weyl square = Omega\^-4 x 48 M\^2/r\^6 \(Omega depends on t and r\): PASS"),
     None),
    ("eq_weyl", r"\begin{equation} \tilde C_{abcd}\tilde C^{abcd}=a^4 C_{abcd}C^{abcd}=\frac{48 G^2M^2}{c^4a^2r_v^6}, "
                r"\end{equation} which diverges as $a\to0$", "log",
     ("adjudicate_pass1.log", r"Weyl square = a\^4 x 48 M\^2/\(a r_v\)\^6 = 48 M\^2/\(a\^2 r_v\^6\)"), None),
    # how many
    ("census_1e4", r"one relic seed of ${a} M_\odot$, the seeds make up ${b}$ of the dark matter, a thousand times below the "
                   r"microwave-background limit on accreting holes of that mass, $f<{c}$", "log",
     ("letter_numbers.log", r"M = 1e\+04 Msun: f_DM = (?P<L>[\d.e-]+) \(3e-9 bound / f_DM = (?P<R>[\d.]+)\)"),
     lambda g, m: g["a"] == "1e4" and R_(g["b"], fl(m, "L")) and 950 <= fl(m, "R") <= 1050 and g["c"] == "3e-9"),
    ("census_1e5", r"Seeds of ${a} M_\odot$ would make up ${b}$", "log",
     ("letter_numbers.log", r"M = 1e\+05 Msun: f_DM = (?P<L>[\d.e-]+)"), lambda g, m: g["a"] == "1e5" and R_(g["b"], fl(m, "L"))),
    ("census_5e7", r"would make up ${a}$ at that abundance, though the limit is not computed above a few ${b} M_\odot$", "log",
     ("letter_numbers.log", r"M = 5e\+07 Msun: f_DM = (?P<L>[\d.e-]+)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and g["b"] == "1e4"),
    ("bondi_qso1", r"At $z={a}$, the Bondi accretion rate onto a ${b} M_\odot$ hole reaches {c} to {d} times the Eddington rate (for effective gas "
                   r"speeds of {e} to {f} km s$^{-1}$ and efficiency {g}), against {h} to {i} at ${j} M_\odot$", "log",
     ("adjudicate_round2.log", r"10000 Msun: (?P<L1>[\d.]+) to (?P<L2>[\d.]+) \(effective speed 30 to 20 km/s, efficiency 0\.1\)\n"
                               r"\s+5e\+07 Msun: (?P<H1>[\d.]+) to (?P<H2>[\d.]+)"),
     lambda g, m: (g["a"], g["b"], g["e"], g["f"], g["g"], g["j"]) == ("1000", "5e7", "30", "20", "0.1", "1e4")
     and R_(g["c"], fl(m, "H1")) and R_(g["d"], fl(m, "H2")) and R_(g["h"], fl(m, "L1")) and R_(g["i"], fl(m, "L2"))),
    ("census_total2", r"Seeds of ${a} M_\odot$ weigh ${b} M_\odot$ in all our visible universe, at least six million times", "log",
     ("letter_numbers_extra.log", r"seeds of 1e\+04 Msun, T_reh 4\.10 MeV: total (?P<L>[\d.e+]+) Msun"),
     lambda g, m: g["a"] == "1e4" and R_(g["b"], fl(m, "L"))
     and 6e6 <= fl(logline("adjudicate_round2.log", r"seeds of 1e4 Msun \(1\.1853e12 Msun\) exceed it (?P<R>[\d.e+]+) times"), "R")),
    ("entropy", r"$S=4\pi Gk_BM^2/(\hbar c)$, ${a} k_B$ for ${b} M_\odot$, so seeds of ${e}$ to ${f} M_\odot$ hold ${c}$ to ${d}$ times the entropy", "log",
     ("letter_numbers.log", r"K2 S_BH\(1 Msun\) = 1\.049e77 k_B \(pitch_numbers\.log P3\): PASS  (?P<S>[\d.e+]+)[\s\S]*"
                            r"M = 1e\+04 Msun: .*entropy / photons\+neutrinos = (?P<E1>[\d.e+]+);[^\n]*\n\s+M = 1e\+05 Msun: .*"
                            r"entropy / photons\+neutrinos = (?P<E2>[\d.e+]+);"),
     lambda g, m: R_(g["a"], fl(m, "S") * 1e8) and g["b"] == "1e4" and R_(g["c"], fl(m, "E1")) and R_(g["d"], fl(m, "E2"))
     and (g["e"], g["f"]) == ("1e4", "1e5")),
    # tests
    ("nt", r"$n_t=-r/8$", "def", "single-field inflation consistency relation", None),
    ("accretion_1000", r"Accretion limits a thousand times tighter near ${a} M_\odot$", "log",
     ("letter_numbers.log", r"M = 1e\+04 Msun: f_DM = [\d.e-]+ \(3e-9 bound / f_DM = (?P<R>[\d.]+)\)"),
     lambda g, m: g["a"] == "1e4" and 950 <= fl(m, "R") <= 1050),
    ("eddington", r"with radiative efficiency {a}, without pause, reaches ${b} M_\odot$ by $z={c}$ for pure hydrogen, close to QSO1's mass (Fig. b), and ${d} M_\odot$ with primordial helium", "log",
     ("letter_numbers.log", r"N4: EDDINGTON GROWTH \(eps = 0\.1, duty cycle 1\)\n\s+100 Msun seed born at z = 30 \(t = 0\.0986 Gyr\) "
                            r"reaches (?P<L>[\d.e+]+) Msun by z = 7\.04"),
     lambda g, m: g["a"] == "0.1" and R_(g["b"], fl(m, "L")) and g["c"] == "7.04"
     and R_(g["d"], fl(logline("adjudicate_round2.log", r"reaches [\d.e+]+ Msun with hydrogen alone and (?P<H>[\d.e+]+) Msun with primordial helium"), "H"))),
    # closing
    ("e3N", r"$e^{3N}$", "log", ("closing_numbers.log", r"K4 wrong \(e\^-2N for e\^-3N\) caught: YES"), None),
    ("cl_need", r"a shared past, {a} Gpc of extra comoving horizon", "log",
     ("closing_numbers.log", r"K2 chi_\* - chi_rec = 13584\.2 Mpc \(ideation_routes\.log B\): PASS  (?P<N>[\d.]+) Mpc"),
     lambda g, m: R_(g["a"], fl(m, "N") / 1000)),
    ("cl_ceiling", r"leaves at most ${a} (4 \mathrm{MeV}/T_{\rm reh})^{2} M_\odot$ of relics", "log",
     ("adjudicate_letter_referees.log", r"coefficient at 4 MeV, g\* 10\.75: (?P<L>[\d.e+]+) Msun"),
     lambda g, m: R_(g["a"], fl(m, "L"))),
    ("cl_twentieth", r"$T_{\rm reh}\gtrsim{a}$ MeV , which allows ${b} M_\odot$, and inflation whose Hubble rate falls, as the null energy condition requires, "
                     r"allows at most ${c}/e^{d}\approx{e}$ times more, about a twentieth of the mass", "log",
     ("adjudicate_round2.log", r"constant-H ceiling at 1\.8 MeV (?P<C>[\d.e+]+) Msun; general NEC ceiling [\d.e+]+ Msun = (?P<R>[\d.]+) of Sgr A\*"),
     lambda g, m: g["a"] == "1.8" and R_(g["b"], fl(m, "C")) and (g["c"], g["d"]) == ("27", "2")
     and R_(g["e"], 27 / 2.718281828459045**2) and 0.03 <= fl(m, "R") <= 0.07 and FORMULAS["nec_inf"]()),
    ("cl_kpc", r"at most {a} kpc of the {b} Gpc", "log",
     ("adjudicate_round2.log", r"the bounce-to-reheating path is at most 3 c/\(a_d H_reh\) = (?P<L>[\d.]+) kpc at 1\.8 MeV"),
     lambda g, m: float(g["a"]) >= fl(m, "L") and R_(g["a"], fl(m, "L")) and R_(g["b"], 13.5842) and FORMULAS["nec_early"]()),
    ("cl_floors", r"lasted at least {a} billion years, or {b} if the bounce made no entropy and {c} if the parent also had our dark energy", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+(?P<L>[\d.]+) Gyr\s+(?P<L2>[\d.]+) Gyr"),
     lambda g, m: R_(g["a"], fl(m, "L")) and R_(g["b"], fl(m, "L2"))
     and R_(g["c"], fl(logline("letter_numbers_extra.log", r"our Lambda: F -> infinity [\d.]+ Gyr; F = 1 (?P<L>[\d.]+) Gyr"), "L"))),
    ("total", r"With the {a} billion years since, the history is then at least {b} billion years long, and the part of the parent that could have influenced "
              r"our sky had at least {c} times the comoving radius of the universe we can see, {d} times its volume", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+[\d.]+ Gyr\s+[\d.]+ Gyr\s+(?P<L3>[\d.]+) Gyr\s+(?P<W>[\d.]+) x "
                             r"\((?P<V>[\d.]+) x volume\)"),
     lambda g, m: R_(g["a"], 13.7907) and R_(g["b"], fl(m, "L3")) and R_(g["c"], fl(m, "W")) and R_(g["d"], fl(m, "V"))),
    ("cl_uneven", r"by more than ${a}$ in density contrast and ${b}$ in shear relative to matter, so a sky smooth to ${c}$ needs contrasts below ${d}$", "log",
     ("adjudicate_cqg_referees.log", r"density contrast grows by at least 1e22: PASS\s+(?P<D>[\d.e+]+)\n\s+shear relative to matter grows by "
                                     r"at least 1e45: PASS\s+(?P<S>[\d.e+]+)"),
     lambda g, m: (g["a"], g["b"], g["c"]) == ("1e22", "1e45", "1e-5") and fl(m, "D") >= 1e22 and fl(m, "S") >= 1e45
     and R_(g["d"], fl(logline("adjudicate_round2.log", r"needs starting contrasts below (?P<C>[\d.e-]+)"), "C"))),
    ("cap_unit", r"in units of $(6\pi G\rho_b)^{-1/2}$, on an axis that is linear between $-{a}$ and ${b}$ and logarithmic beyond", "log",
     ("letter_figure.py", r'ax1\.set_xscale\("symlog", linthresh=(?P<L>[\d.]+)'),
     lambda g, m: float(g["a"]) == float(g["b"]) == fl(m, "L") and FORMULAS["fig_t"]()
     and logline("letter_figure.py", r"in units of \$\(6\\pi G\\rho_b\)\^\{-1/2\}\$") is not None),
    ("cap_t", r"reached at $t=\pm\sqrt3$", "formula", "fig_t", None),
    # names, last
    ("qso1_name", r"QSO1", "name", "the little red dot of Juodzbalis et al.", None),
    ("gw_name", r"GW230529", "name", "LVK event name", None),
    ("ai_names", r"Claude Opus 5\.5|MiniMax-M3\.1-Flash|MiMo-V2\.6-Pro|GPT-6\.3-Astra|Gemini 4 Neon", "name", "AI tool names and versions", None),
]

SREG = [
    # Appendix A
    ("sa_units", r"Work in units with $G=c=1$", "def", "unit convention", None),
    ("sa_gamma", r"$\gamma=(1-v^2)^{-1/2}$", "def", "Lorentz factor", None),
    ("sa_hdot0", r"$\dot H\ne0$", "def", "non-de-Sitter expansion/contraction", None),
    ("sa_flux", r"On the static vacuum side $ds^2=-f(r) dT^2+dr^2/f(r)+r^2d\Omega^2$, direct differentiation gives "
                r"$G^T {}_T=G^r {}_r=(rf'+f-1)/r^2$ with zero off-diagonal term, so $G_{ab}U^a n^b=0$ in every radial frame. "
                r"On the flat cosmological side, $G_{uu}=3H^2$ and $G_{ee}=-2\dot H-3H^2$, so $G_{ab}U^a n^b=-2\gamma^2 v\dot H$. "
                r"Continuity therefore forces $v=0$", "formula", "rad_edge", None),
    ("sa_ang", r"$f(R)=1-H^2R^2$. Conserved radiation obeys $\rho R^4=\rho_b B^4$", "formula", "rad_edge", None),
    ("sa_edge", r"\begin{equation} f(r)=1-\frac{C}{r^2}+\frac{CB^4}{r^6},\qquad C=\frac{8\pi}{3}\rho_b B^4, \end{equation}",
     "formula", "rad_edge", None),
    ("sa_mass", r"$m(r)=\frac{r}{2}[1-f(r)]=\frac{C}{2r}(1-B^4/r^4)$, falls to zero as $1/r$", "formula", "rad_edge", None),
    ("sa_setup", r"$\rho=3/(32\pi s^2)$, $|H|=1/(2s)$ and horizon mass $M_H=s$", "formula", "s1_setup", None),
    ("sa_fluid", r"($p=\rho/3$) accretes at the stationary rate $\dot M=4\pi AM^2(\rho+p)$ with $A=6\sqrt3$ , "
                 r"${a}$ times the rate at which free photons are captured, so $dM/d(-s)=3\sqrt3 M^2/s^2$", "log",
     ("adjudicate_cqg_referees.log", r"fluid rate / capture rate = 2\.05: PASS\s+(?P<L>[\d.]+)"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["s1_fluid"]()),
    ("sa_sol", r"\begin{equation} \frac1M=\frac1{M_0}-3\sqrt3\left(\frac1s-\frac1{s_0}\right). \end{equation}",
     "formula", "s1_solution2", None),
    ("sa_m0", r"$M_0\ll M_H$", "def", "small initial mass", None),
    ("sa_growth", r"$1+3\sqrt3 M/M_H$: ${a}$ times heavier when $M/M_H=2/(3\sqrt3)={b}$, where the accretion time "
                  r"$M/\dot M=s^2/(3\sqrt3 M)$ equals the background time $\rho/|\dot\rho|=s/2$", "log",
     ("adjudicate_cqg_referees.log", r"growth by M = 0\.385 M_H is exactly 3: PASS\s+(?P<G1>[\d.]+)"),
     lambda g, m: g["a"] == "3" and R_(g["b"], 2 / (3 * 3 ** 0.5)) and FORMULAS["s1_growth"]() and FORMULAS["s1_validity"]()),
    ("sa_ms", r"$m=\frac{4\pi}{3}\rho R^3$ gives $\dot m=4\pi R^2(\rho v-pHR)$, or \begin{equation} \frac{d\ln m}{dt}=\frac{3v}{R}+|H| \end{equation}",
     "formula", "rad_ms", None),
    ("sa_v0", r"Even at $v=0$, compression alone raises $m$ as $1/a$, multiplying $m$ between $M=M_H$ and the bounce by "
              r"$(M/M_H(\rho_b))^{1/2}$: ${a}$ for ${b} M_\odot$ at $\rho_b={c}$ kg m$^{-3}$ and ${d}$ at ${e} \rho_{\rm Pl}$", "log",
     ("adjudicate_round2.log", r"compression alone from M = M_H to the bounce: \(M/M_H\(rho_b\)\)\^\(1/2\) = (?P<C1>[\d.]+) for 1e4 Msun at "
                               r"8\.629e18 kg/m\^3; (?P<C2>[\d.e+]+) at 0\.41 rho_Pl"),
     lambda g, m: R_(g["a"], fl(m, "C1")) and g["b"] == "1e4" and g["c"] == "8.6e18" and R_(g["d"], fl(m, "C2")) and g["e"] == "0.41"),
    ("sa_sonic", r"sonic inflow $v=1/\sqrt3$ in the general-relativistic background, $m/m_e$ reaches ${a}$ at $s/s_e={b}$ and ${c}$ at $s/s_e={d}$", "log",
     ("adjudicate_round2.log", r"corrected \(3 c_s/R \+ \|H\|\): growth (?P<G1>[\d.]+), [\d.]+, [\d.e+]+, (?P<G4>[\d.e+]+) at s/s_e = 1e-2, 1e-4, 1e-8, 1e-12"),
     lambda g, m: R_(g["a"], fl(m, "G1")) and g["b"] == "1e-2" and R_(g["c"], fl(m, "G4")) and g["d"] == "1e-12"),
    # Appendix B
    ("sb_e3N", r"falls by $e^{-3N}$; between the end of inflation and reheating both fall as $a^{-3}$", "def", "dilution", None),
    ("sb_rho", r"$e^{-3N}\rho_{\rm reh}=\frac34T_{\rm reh}s_{\rm reh}e^{-3N}$, since radiation has $\rho=\frac34Ts$", "formula", "rad_s", None),
    ("sb_s0", r"entropy density $s_0$ today", "def", "symbol", None),
    ("sb_mlim", r"\begin{equation} M_{\rm lim}=\tfrac34 T_{\rm reh} s_0V_{\rm obs} e^{-3N}. \end{equation}", "log",
     ("closing_numbers.log", r"M_lim = \(3/4\) T_reh s0 V_obs e\^\(-3 N_req\(T_reh\)\)"), lambda g, m: FORMULAS["rad_s"]()),
    ("sb_need", r"is at least $\chi_{\rm need}={a}$ Gpc", "log",
     ("closing_numbers.log", r"K2 chi_\* - chi_rec = 13584\.2 Mpc \(ideation_routes\.log B\): PASS  (?P<L>[\d.]+) Mpc"),
     lambda g, m: R_(g["a"], fl(m, "L") / 1000)),
    ("sb_hreh", r"$H_i=H_{\rm reh}=1.66 g_*^{1/2}T_{\rm reh}^2/M_{\rm Pl}$ and $a_{\rm reh}/a_0=(g_{*s,0}/g_*)^{1/3}T_0/T_{\rm reh}$",
     "formula", "hreh", None),
    ("sb_ceiling", r"M_{\rm lim}={a}\left(\frac{4 {\rm MeV}}{T_{\rm reh}}\right)^2\left(\frac{10.75}{g_*}\right)^{1/2}M_\odot", "log",
     ("adjudicate_letter_referees.log", r"two routes agree at 4\.0 MeV: PASS[\s\S]*coefficient at 4 MeV, g\* 10\.75: (?P<L>[\d.e+]+) Msun"),
     lambda g, m: R_(g["a"], fl(m, "L"))),
    ("sb_equiv", r"Equivalently, $M_{\rm lim}=M_H(T_{\rm reh}) (\chi_0/\chi_{\rm need})^3$, where $M_H(T_{\rm reh})=c^3/(2GH_{\rm reh})$ is the "
                 r"horizon mass at reheating, ${a} M_\odot$ at {b} MeV, and $(\chi_0/\chi_{\rm need})^3={c}$", "log",
     ("adjudicate_letter_mimo.log", r"M_lim = M_H\(T_reh\) \(chi_0 H0/c\)\^3 at T_reh = 4 MeV: PASS  M_H = (?P<M>[\d.]+) Msun"),
     lambda g, m: R_(g["a"], fl(m, "M")) and g["b"] == "4"
     and R_(g["c"], fl(logline("adjudicate_letter_referees.log", r"\(chi_0/chi_need\)\^3 = (?P<N>[\d.]+) Hubble volumes"), "N"))),
    ("sb_hasegawa", r"$T_{\rm reh}\gtrsim{a}$ MeV even when decays are purely radiative , giving $M_{\rm lim}={b} M_\odot$", "log",
     ("adjudicate_letter_referees.log", r"T_reh = 1\.8 MeV: M_lim = (?P<L>[\d.e+]+) Msun \(horizon masses\)"),
     lambda g, m: g["a"] == "1.8" and R_(g["b"], fl(m, "L"))),
    ("sb_u0", r"for $u=\ln(a/a_i)$ from $0$ to $N$. Let $Q=H_i/H_{\rm reh}\ge1$", "def", "integration limits", None),
    ("sb_I", r"\mathcal I=\int_0^N e^{-u}\frac{H_i}{H(u)} du \le \int_0^{\ln Q} 1 du + \int_{\ln Q}^{\infty} Q e^{-u} du = 1+\ln Q,",
     "formula", "nec_inf", None),
    ("sb_int1", r"cannot exceed either $1$ or $Qe^{-u}$", "formula", "nec_inf", None),
    ("sb_chi0", r"radius $\chi_0$", "def", "visible comoving radius", None),
    ("sb_27e2", r"M_i \le \frac{\mathcal I^3}{Q} M_{\rm lim} \le \frac{(1+\ln Q)^3}{Q} M_{\rm lim} \le \frac{{a}}{e^{b}} M_{\rm lim} \approx {c} M_{\rm lim}, "
                r"\end{equation} attaining its peak at $Q=e^{d}\approx{e}$", "log",
     ("adjudicate_round2.log", r"largest (?P<M>[\d.]+) at Q = (?P<Q>[\d.]+) \(27/e\^2"),
     lambda g, m: (g["a"], g["b"], g["d"]) == ("27", "2", "2") and R_(g["c"], fl(m, "M")) and R_(g["e"], fl(m, "Q")) and FORMULAS["nec_inf"]()),
    ("sb_gen", r"At $T_{\rm reh}={a}$ MeV this general ceiling is ${b} M_\odot$, about ${c}$ (a twentieth) of the mass of Sgr A$^*$ "
               r"(${d} M_\odot$ ), which ${e} M_\odot$ seeds at ${f}$ Mpc$^{-3}$ (${g} M_\odot$) exceed by ${h}$ (more than six million times)", "log",
     ("adjudicate_round2.log", r"general NEC ceiling (?P<G>[\d.e+]+) Msun = (?P<R>[\d.]+) of Sgr A\*; seeds of 1e4 Msun "
                               r"\((?P<T>[\d.e+]+) Msun\) exceed it (?P<X>[\d.e+]+) times"),
     lambda g, m: g["a"] == "1.8" and R_(g["b"], fl(m, "G")) and R_(g["c"], fl(m, "R")) and g["d"] == "4.3e6"
     and g["e"] == "1e4" and g["f"] == "1e-5" and R_(g["g"], fl(m, "T")) and R_(g["h"], fl(m, "X")) and fl(m, "X") > 6e6),
    ("sb_X", r"For constant-$H$ inflation, if relics exceed $M_{\rm lim}$ by $X$, inflation supplies at most "
             r"$\chi_{\rm need}X^{-1/3}(\rho_{\rm reh}/\rho_i)^{1/6}\le\chi_{\rm need}X^{-1/3}$", "log",
     ("adjudicate_letter_m31f.log", r"\(rho_reh/rho_i\)\^\(1/6\) <= 1 for rho_i >= rho_reh: PASS"), None),
    ("sb_nariai", r"Nariai mass $M_N=c^3/(3\sqrt3 GH_\Lambda)$, which is $2/(3\sqrt3)={a}$ of the horizon mass "
                  r"(${b} M_\odot$ at {c} MeV and ${d} M_\odot$ at {e} MeV when $H_\Lambda=H_{\rm reh}$)", "log",
     ("adjudicate_cqg_referees.log", r"T_reh = 4\.0 MeV: horizon mass [\d.e+]+ Msun, Nariai mass (?P<N4>[\d.e+]+) Msun = (?P<R>[\d.]+) M_H\n"
                                     r"\s+T_reh = 1\.8 MeV: horizon mass [\d.e+]+ Msun, Nariai mass (?P<N18>[\d.e+]+) Msun"),
     lambda g, m: R_(g["a"], fl(m, "R")) and R_(g["b"], fl(m, "N4")) and g["c"] == "4" and R_(g["d"], fl(m, "N18"))
     and g["e"] == "1.8" and FORMULAS["nariai"]()),
    # Appendix C
    ("sc_need", r"$\chi_{\rm need}=D-\chi_{\rm rec}={a}$ Gpc", "log",
     ("closing_numbers.log", r"K2 chi_\* - chi_rec = 13584\.2 Mpc \(ideation_routes\.log B\): PASS  (?P<L>[\d.]+) Mpc"),
     lambda g, m: R_(g["a"], fl(m, "L") / 1000)),
    ("sc_premise", r"$\rho_m/s_0={a}$ eV) came through the bounce unchanged, then under the null energy condition $\rho(a)\ge\rho_{\rm reh}$ "
                   r"before reheating while matter contributes at least $\rho_{m,0}a^{-3}$, so $H(a)\ge H_{\rm reh}\max[1,(a_d/a)^{3/2}]$, "
                   r"where $a_d=a_{\rm reh}e^{-N_{\max}}$ and $N_{\max}=\frac13\ln(\frac34T_{\rm reh}s_0/\rho_m)$ "
                   r"(${b}$ at {c} MeV and ${d}$ at {e} MeV )", "log",
     ("adjudicate_letter_referees.log", r"matter per unit entropy (?P<A>[\d.]+) eV \(all\)[\s\S]*T_reh = 1\.8 MeV: at most (?P<N1>[\d.]+) e-folds"
                                       r"[\s\S]*T_reh = 4\.1 MeV: at most (?P<N2>[\d.]+) e-folds"),
     lambda g, m: R_(g["a"], fl(m, "A")) and R_(g["b"], fl(m, "N1")) and g["c"] == "1.8" and R_(g["d"], fl(m, "N2")) and g["e"] == "4.1"),
    ("sc_nec_int", r"Integrating $c da/(a^2H)$ from the bounce to $a_{\rm reh}$ gives \begin{equation} "
                   r"\Delta\chi \le \int_0^{a_d}\frac{c da}{a^2H_{\rm reh}(a_d/a)^{3/2}} + \int_{a_d}^{a_{\rm reh}}\frac{c da}{a^2H_{\rm reh}} < \frac{3c}{a_dH_{\rm reh}}, \end{equation}",
     "formula", "nec_early", None),
    ("sc_kpc", r"which is ${a}$ kpc (at most {b} kpc) at {c} MeV; for flat dust plus constant vacuum energy the integral is ${d}$ kpc at {e} MeV "
               r"and ${f}$ kpc at {g} MeV, approaching $B(1/6,1/3)/3={h}$ times $c/(a_dH_{\rm reh})$. The parent then supplies "
               r"$\chi=\chi_{\rm need}$ to within {i} kpc", "log",
     ("adjudicate_round2.log", r"T_reh = 1\.8 MeV: N <= [\d.]+; c/\(a H\) when matter and vacuum energy were equal = [\d.]+ kpc; "
                               r"bounce to reheating supplies [\d.]+ of that = (?P<E1>[\d.]+) kpc[\s\S]*"
                               r"T_reh = 4\.1 MeV: N <= [\d.]+; c/\(a H\) when matter and vacuum energy were equal = [\d.]+ kpc; "
                               r"bounce to reheating supplies [\d.]+ of that = (?P<E2>[\d.]+) kpc[\s\S]*"
                               r"the integral to infinity is B\(1/6,1/3\)/3 = (?P<B>[\d.]+): PASS"
                               r"[\s\S]*bounce-to-reheating path is at most 3 c/\(a_d H_reh\) = (?P<N>[\d.]+) kpc at 1\.8 MeV"),
     lambda g, m: R_(g["a"], fl(m, "N")) and float(g["b"]) >= fl(m, "N") and R_(g["b"], fl(m, "N")) and g["c"] == "1.8"
     and R_(g["d"], fl(m, "E1")) and g["e"] == "1.8" and R_(g["f"], fl(m, "E2")) and g["g"] == "4.1"
     and R_(g["h"], fl(m, "B")) and g["i"] == g["b"]),
    ("sc_factor", r"Near the bounce the factor $1-\rho/\rho_b$", "def", "bounce correction", None),
    ("sc_a0", r"instead of $a=0$", "def", "GR singularity", None),
    ("sc_matter", r"$\Omega_m\rho_c a^{-3}$", "def", "inherited matter", None),
    ("sc_rad", r"$\Omega_r\rho_c F^{-4/3}a^{-4}$", "def", "radiation with entropy multiplier F", None),
    ("sc_bounce", r"shorten $\chi$ by less than {a} kpc for any bounce hotter than {b} MeV", "log",
     ("adjudicate_letter_mimo.log", r"every mix of matter and radiation at a 4 MeV bounce shortens chi by under 6 kpc: PASS  largest (?P<L>[\d.]+) kpc"),
     lambda g, m: g["a"] == "6" and fl(m, "L") < 6 and g["b"] == "4"),
    ("sc_pm", r"$\chi=2c a_c^{1/2}/(H_0\Omega_m^{1/2})$ and $\tau=2a_c^{3/2}/(3H_0\Omega_m^{1/2})$", "formula", "s3_pm", None),
    ("sc_floor", r"\tau\ge\frac{\Omega_mH_0^2\chi^3}{12 c^3}={a}\ {\rm Gyr}", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+(?P<L>[\d.]+) Gyr"),
     lambda g, m: R_(g["a"], fl(m, "L")) and FORMULAS["s3_pm"]()),
    ("sc_dm", r"With dark matter alone ($\Omega_c h^2={a}$, so $\Omega_c={b}$ in place of $\Omega_m$) the floor is {c} Gyr", "log",
     ("adjudicate_round2.log", r"dark matter alone \(Omega_c = (?P<O>[\d.]+)\): floor (?P<L>[\d.]+) Gyr"),
     lambda g, m: g["a"] == "0.120" and R_(g["b"], fl(m, "O")) and R_(g["c"], fl(m, "L"))),
    ("sc_F1", r"With radiation kept ($F={a}$) it is {b} Gyr", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+[\d.]+ Gyr\s+(?P<L>[\d.]+) Gyr"),
     lambda g, m: g["a"] == "1" and R_(g["b"], fl(m, "L"))),
    ("sc_lambda", r"it is {a} Gyr for $F\to\infty$ and {b} Gyr for $F={c}$", "log",
     ("letter_numbers_extra.log", r"our Lambda: F -> infinity (?P<L>[\d.]+) Gyr; F = 1 (?P<L2>[\d.]+) Gyr"),
     lambda g, m: R_(g["a"], fl(m, "L")) and R_(g["b"], fl(m, "L2")) and g["c"] == "1"),
    ("sc_stiff", r"$F>1$ and today's radiation was carried before the bounce by a stiff component ($p=\rho c^2$, $\rho_s\propto a^{-6}$) "
                 r"that equalled today's radiation at the bounce ($\rho_b={a}$ kg m$^{-3}$, where scaled-back radiation outweighs matter ${b}$ times) "
                 r"and converted to radiation there, the floor stays within {c} Myr of the pure-matter value {d} Gyr", "log",
     ("adjudicate_round2.log", r"bounce at (?P<R>[\d.e+]+) kg/m\^3 with today's radiation: a_b = [\d.e-]+, radiation/matter there (?P<RM>[\d.e+]+)"
                               r"[\s\S]*stiff carrier minus pure matter: (?P<D>[-.\d]+) Myr"),
     lambda g, m: R_(g["a"], fl(m, "R")) and R_(g["b"], fl(m, "RM")) and abs(fl(m, "D")) < float(g["c"]) and g["d"] == "10.85"),
    ("sc_dustres", r"a separate dust reservoir that decays at {a} MeV requires comoving density ${b} \Omega_m$, raising the pure-dust floor to "
                   r"${c}$ yr (with $1/H={d}$ s at decay", "log",
     ("adjudicate_round2.log", r"dust decaying at 1\.8 MeV: comoving density (?P<OD>[\d.e+]+) Omega_m, floor (?P<Y>[\d.e+]+) yr, lifetime about 1/H = (?P<S>[\d.]+) s"),
     lambda g, m: g["a"] == "1.8" and R_(g["b"], fl(m, "OD")) and R_(g["c"], fl(m, "Y")) and R_(g["d"], fl(m, "S"))),
    ("sc_dustlam", r"supplies at most $\chi_{\max}=\frac{c}{3H_0}\Omega_d^{-1/3}\Omega_\Lambda^{-1/6}B(1/6,1/3)={a}$ Gpc for $\Omega_d=\Omega_m$, "
                   r"which falls below $\chi_{\rm need}$ once $\Omega_d>{b} \Omega_m$", "log",
     ("adjudicate_round2.log", r"dust \+ Lambda: most comoving horizon (?P<X>[\d.]+) Gpc \(numerical [\d.]+\); falls below [\d.]+ Gpc once dust exceeds (?P<D>[\d.]+) Omega_m"),
     lambda g, m: R_(g["a"], fl(m, "X")) and R_(g["b"], fl(m, "D"))),
    ("sc_hubble", r"multiplies $a_c$ by {a} (to ${b}$) and the pure-matter floor by {c}, to {d} Gyr; with our $\Lambda$, the classical comoving "
                  r"Hubble radius peaks at {e} Gpc (at $a={f}$)", "log",
     ("adjudicate_round2.log", r"scale chi_need inside one Hubble radius: a_c = (?P<AC>[\d.]+), floor (?P<FL>[\d.]+) Gyr; "
                               r"with Lambda the comoving Hubble radius never exceeds (?P<PK>[\d.]+) Gpc \(at a = (?P<AP>[\d.]+)\)"),
     lambda g, m: (g["a"], g["c"]) == ("4", "8") and R_(g["b"], fl(m, "AC")) and R_(g["d"], fl(m, "FL"))
     and R_(g["e"], fl(m, "PK")) and R_(g["f"], fl(m, "AP"))),
    ("sc_curv", r"$|\Omega_k|={a}$, about the uncertainty in its measured value , lowers the floor by {b} \%", "log",
     ("closing_numbers.log", r"\|Omega_k\| = 2e-03, pure matter: floor [\d.]+ Gyr \(flat [\d.]+\), change -(?P<L>[\d.]+)%"),
     lambda g, m: g["a"] == "2e-3" and R_(g["b"], fl(m, "L"))),
    ("sc_aniso", r"anisotropy energy grows as $a^{-6}$", "cite", "Erickson2004", None),
    ("sc_instab", r"at $a_c={a}$, to a bounce at $\rho_b={b}$ kg m$^{-3}$, density contrasts in the matter grow as $a^{-3/2}$, by ${c}$, "
                  r"and shear relative to matter as $a^{-3}$, by ${d}$", "log",
     ("adjudicate_cqg_referees.log", r"a_c = 0\.735 \(start of the shortest contraction\): PASS\s+(?P<A>[\d.]+)[\s\S]*rho_b = 8\.629e\+18 kg/m\^3: "
                                     r"a_b = [\d.e+-]+, density contrast x (?P<D>[\d.e+]+) \(a\^-3/2\), shear/matter x (?P<S>[\d.e+]+)"),
     lambda g, m: R_(g["a"], fl(m, "A")) and g["b"] == "8.6e18" and R_(g["c"], fl(m, "D")) and R_(g["d"], fl(m, "S"))),
    ("sc_region", r"comoving radius $\chi_0+\chi$", "def", "region of the parent inside past light cone", None),
    ("sc_chi0", r"$\chi_0={a}$ Gpc is our particle horizon after the bang. Since $\chi_0=D+\chi_{\rm rec}$, $\chi_0+\chi_{\rm need}=2D$, which is ${b}$ times $\chi_0$", "log",
     ("closing_numbers.log", r"inf\s+0\.0 Mpc\s+13584\.2 Mpc\s+[\d.]+ Gyr\s+[\d.]+ Gyr\s+[\d.]+ Gyr\s+(?P<W>[\d.]+) x[\s\S]*particle horizon after the bang chi_0 = (?P<L>[\d.]+) Mpc"),
     lambda g, m: R_(g["a"], fl(m, "L") / 1000) and R_(g["b"], fl(m, "W"))
     and logline("adjudicate_letter_referees.log", r"chi_0 = D \+ chi_rec, so chi_0 \+ chi_need = 2 D: PASS") is not None),
    ("sc_relic", r"at least $\chi_{\rm need}(1-X^{-1/3})$, more than {a} \% of $\chi_{\rm need}$ for ${b} M_\odot$ relic seeds ($X\ge{c}$)", "log",
     ("adjudicate_round2.log", r"seeds of 1e4 Msun \(1\.1853e12 Msun\) exceed it (?P<X>[\d.e+]+) times[\s\S]*"
                               r"relic-only parent share 1 - X\^\(-1/3\) = (?P<S>[\d.]+)"),
     lambda g, m: g["a"] == "99" and 100 * fl(m, "S") > 99 and g["b"] == "1e4" and fl(m, "X") >= float(g["c"])),
    ("sc_cosmo", r"$H_0={a}$ km s$^{-1}$ Mpc$^{-1}$, $\Omega_m={b}$, $z_*={c}$ , $T_0={d}$ K and $N_{\rm eff}={e}$", "log",
     ("closing_numbers.py", r"H0 = (?P<H>[\d.]+), Omega_m = (?P<O>[\d.]+), T_cmb = (?P<T>[\d.]+) K, N_eff = (?P<N>[\d.]+)"),
     lambda g, m: (g["a"], g["b"], g["d"], g["e"]) == (m.group("H"), m.group("O"), m.group("T"), m.group("N")) and g["c"] == "1089.9"),
    ("sc_D", r"these give $D={a}$ Gpc and $\chi_{\rm rec}={b}$ Gpc", "log",
     ("ideation_routes.log", r"chi_\* - chi_rec = (?P<D>[\d.]+) - (?P<R>[\d.]+) = 13584\.2 Mpc"),
     lambda g, m: R_(g["a"], fl(m, "D") / 1000) and R_(g["b"], fl(m, "R") / 1000)),
    # Appendix D
    ("sd_f", r"$f=nM/\rho_{\rm DM}$", "def", "dark-matter share", None),
    ("sd_rho", r"$\rho_{\rm DM}={a}\times{b} M_\odot {\rm Mpc}^{-3}$", "log",
     ("letter_numbers.py", r"Oc = (?P<O>[\d.]+) / h\*\*2"),
     lambda g, m: g["a"] == m.group("O") and g["b"] == "2.775e11" and FORMULAS["rhocrit"]()),
    ("sd_S", r"$nS(M)/s_0$", "def", "entropy ratio", None),
    ("sd_s0", r"$s_0={a} k_B {\rm cm}^{-3}$", "log",
     ("adjudicate_letter_m31f.log", r"photon \+ neutrino entropy today: (?P<L>[\d.]+) per cm\^3"), lambda g, m: R_(g["a"], fl(m, "L"))),
    ("sd_ratio", r"For ${a} M_\odot$, re-entry occurs at ${b}$ s ($T\approx{c}$ keV, after electron-positron annihilation), where "
                 r"$\Omega_r/\Omega_\gamma=1+\frac78(\frac{4}{11})^{4/3}N_{\rm eff}={d}$ (for $N_{\rm eff}={e}$ ) is exact, giving "
                 r"$\delta\rho_\gamma/\rho_\gamma\le{f}$ at $n={g}$ Mpc$^{-3}$", "log",
     ("adjudicate_round2.log", r"radiation-to-photon energy ratio Omega_r/Omega_gamma = (?P<R>[\d.]+) \(N_eff = 3\.046\)[\s\S]*"
                               r"5e7 Msun: whole mass as heat at the horizon crossing adds [\d.e-]+ of all radiation = (?P<P7>[\d.e-]+) of the photons[\s\S]*"
                               r"re-entry 5e\+07 Msun: t_e = (?P<TE>[\d.]+) s, T_e = (?P<TK>[\d.]+) MeV"),
     lambda g, m: g["a"] == "5e7" and R_(g["b"], fl(m, "TE")) and R_(g["c"], fl(m, "TK") * 1000) and R_(g["d"], fl(m, "R"))
     and g["e"] == "3.046" and R_(g["f"], fl(m, "P7")) and g["g"] == "1e-5" and FORMULAS["photon_ratio"]()),
    ("sd_mu", r"$\mu=[\frac{4\zeta(2)}{3\zeta(3)}-\frac{\zeta(3)}{\zeta(4)}]^{-1} \delta\rho_\gamma/\rho_\gamma={a} \delta\rho_\gamma/\rho_\gamma$ , "
              r"so $\mu\le{b}$ for ${c} M_\odot$", "log",
     ("adjudicate_round2.log", r"5e7 Msun: whole mass as heat at the horizon crossing adds [\d.e-]+ of all radiation = [\d.e-]+ of the photons; "
                               r"mu at most 1\.401 x that = (?P<MU>[\d.e-]+)[\s\S]*mu = (?P<C>[\d.]+) x \(energy added / photon energy\)"),
     lambda g, m: R_(g["a"], fl(m, "C")) and R_(g["b"], fl(m, "MU")) and float(g["b"]) >= fl(m, "MU") and g["c"] == "5e7"),
    ("sd_pre_ee", r"Seeds of ${a}$ and ${b} M_\odot$ re-enter near ${c}$ and ${d}$ MeV, before electron-positron annihilation finishes "
                  r"($g_*=g_{*s}={e}$); the degrees-of-freedom factor $[(g_{*,e}/g_{*,0})(g_{*s,0}/g_{*s,e})^{4/3}]^{-3/4}={f}$ and "
                  r"electromagnetic share ${g}/{h}={i}$ give electromagnetic energy fractions ${j}$", "log",
     ("adjudicate_round2.log", r"re-entry 10000 Msun: t_e = [\d.]+ s, T_e = (?P<T4>[\d.]+) MeV\n"
                               r"\s+re-entry 100000 Msun: t_e = [\d.]+ s, T_e = (?P<T5>[\d.]+) MeV[\s\S]*"
                               r"pre-e\+e- DoF shift = (?P<DF>[\d.]+), em share 10\.75/5\.5 = (?P<EM>[\d.]+); 1e4 Msun (?P<F4>[\d.e-]+), 1e5 Msun (?P<F5>[\d.e-]+)"),
     lambda g, m: (g["a"], g["b"], g["e"], g["g"], g["h"]) == ("1e4", "1e5", "10.75", "10.75", "5.5")
     and R_(g["c"], fl(m, "T4")) and R_(g["d"], fl(m, "T5")) and R_(g["f"], fl(m, "DF"))
     and R_(g["i"], fl(m, "EM")) and R_(g["j"], fl(m, "F4"))),
    ("sd_pre_ee2", r"and ${a}$, well below ${b}$", "log",
     ("adjudicate_round2.log", r"1e4 Msun [\d.e-]+, 1e5 Msun (?P<F5>[\d.e-]+)"),
     lambda g, m: R_(g["a"], fl(m, "F5")) and g["b"] == "1e-16" and fl(m, "F5") < 1e-16),
    ("sd_lower", r"the dot density, ${a}$ in the same units, is a lower bound on $n$", "cite", "Matthee", lambda g: g["a"] == "1e-5"),
    ("sd_mpc", r"per comoving Mpc$^3$", "def", "unit", None),
    # Appendix E
    ("se_units", r"For $f(r)=1-2M/r+\alpha M^2/r^4$ and turning radius $r_b=(\alpha M/2)^{1/3}$, $f(r_b)=1$",
     "formula", "collision", None),
    ("se_2M", r"$r_b<r_-<r_+<2M$", "def", "horizon ordering", None),
    ("se_fprime", r"with $f'(r_+)>0$, $f'(r_-)<0$", "def", "horizon derivative signs", None),
    ("se_kappa", r"$\kappa_\pm=|f'(r_\pm)|/2$", "def", "surface gravities", None),
    ("se_tort", r"$dr^\star/dr=1/f$", "def", "tortoise coordinate", None),
    ("se_match", r"($K^\theta {}_\theta=1/R$ against $\sqrt{\dot R^2+f}/R$ on the vacuum side) forces $E=f\dot T=1$ and $\dot R=\pm w$, "
                 r"where $w=\sqrt{1-f}=\sqrt{(2M/R)(1-r_b^3/R^3)}$", "formula", "collision", None),
    ("se_traj", r"Integrating $\dot R=\pm w$ from $\tau=0$ at $R=r_b$ gives \begin{equation} R^3=r_b^3+\frac{9M}{2}\tau^2. \end{equation}",
     "formula", "collision", None),
    ("se_uv", r"$\dot v=(1-w)/f=1/(1+w)>0$", "formula", "collision", None),
    ("se_u", r"$\dot u=1/(1+w)>0$", "formula", "collision", None),
    ("se_dust_t", r"$a\propto t^{2/3}$", "def", "late dust expansion", None),
    ("se_causal", r"In II$'$, $f<0$ and $dr^\star/dr=1/f<0$ (with $r^\star\to+\infty$ as $r\to r_-^+$ and $r^\star\to-\infty$ as $r\to r_+^-$), so "
                  r"future-directed causal curves with $dr>0$ satisfy $dr^\star<0$ and $du dv\le0$, hence $du\ge0$ and $dv\le0$",
     "def", "causal signs in II'", None),
    ("se_u_plus", r"($u=+\infty$)", "def", "future horizon u = +inf", None),
    ("se_r0", r"continuation to $r=0$, an ingoing null ray ($dv=0$) from $p_b$ reaches the timelike singularity $r=0$ at finite Killing time "
              r"$T_b+\int_0^{r_b}dr/f$", "def", "centre of vacuole", None),
    ("se_ray", r"(${a} GM/c^3$ at ${b} M_{\min}$ and ${c} GM/c^3$ at ${d} M_{\min}$)", "log",
     ("adjudicate_round2.log", r"k = 1\.2: int_0\^r_b dr/f = (?P<T1>[\d.]+) GM/c\^3[\s\S]*k = 10: int_0\^r_b dr/f = (?P<T2>[\d.]+) GM/c\^3"),
     lambda g, m: R_(g["a"], fl(m, "T1")) and g["b"] == "1.2" and R_(g["c"], fl(m, "T2")) and g["d"] == "10"),
    ("se_bound_star", r"a closed ($k>0$) dust star obeying $H^2=\frac{8\pi}{3}\rho(1-\rho/\rho_b)-k/a^2$ has angular extrinsic curvature "
                      r"$K^\theta {}_\theta=\sqrt{1-kr_s^2}/R=E_1/R$ ($0<E_1\le1$) against $\sqrt{\dot R^2+f}/R$ on the vacuum side, giving "
                      r"$\dot R^2=E_1^2-f(R)$ and $K^\tau {}_\tau=(\ddot R+f'/2)/E_1=0$ identically, so it matches Eq. ( ) with the same mass "
                      r"$M=\frac{4\pi}{3}\rho_j R_j^3$ and threshold $M_{\min}$. For $E_1=E_2=1$",
     "formula", "bound_star", None),
    ("se_lag", r"Killing time $\Delta>0$ ahead of the edge; because $dv/dr=-1/[w(1+w)]$ depends on $r$ alone", "def", "constant lag", None),
    ("se_ingoing", r"In ingoing coordinates $ds^2=-f dv^2+2 dv dr+r^2d\Omega^2$, the future null vectors $l=\partial_v+(f/2)\partial_r$ and "
                   r"$n=-\partial_r$ ($l\cdot n=-1$) have expansions $\theta_l=f/r$, $\theta_n=-2/r$ and $\mathcal L_n\theta_l|_{r_+}=-f'(r_+)/r_+<0$",
     "def", "outgoing and ingoing null expansions", None),
    ("se_J_def", r"define $J_E(r)=\int_{r_{b,E}}^r E dr'/[f(r')\sqrt{E^2-f(r')}]$ above the turning point $r_{b,E}$ where $f(r_{b,E})=E^2$",
     "def", "Killing-time integral", None),
    ("se_J", r"For $E_1=E_2=1$, $r_{b,1}=r_b$ and $J(r)=J_1(r)$ converges at $r_b$ because $1-f\simeq6M(r-r_b)/r_b^2$. Setting the star's turn "
             r"at $T=0$, the rebounding star follows $T=J(r)$ and the infalling edge follows $T=\Delta-J(r)$. They meet once at $T=\Delta/2$ "
             r"and the radius $r_c$ where $2J(r_c)=\Delta$. For general $(E_1,E_2)$, either the faster edge ($E_2=1$) catches the star before $r_-$, "
             r"or the star crosses $r_-$ ahead of the edge by $\Delta_->0$ and collides head-on inside $r_-$ where $J_{E_1}(r_c)+J_{E_2}(r_c)=\Delta_{\rm III}$",
     "formula", "collision", None),
    ("se_gen_gamma", r"Their four-velocities $U_1=(E_1/f,+\sqrt{E_1^2-f})$ and $U_2=(E_2/f,-\sqrt{E_2^2-f})$ give \begin{equation} "
                     r"\Gamma=-g_{ab}U_1^a U_2^b=\frac{E_1E_2+\sqrt{(E_1^2-f(r_c))(E_2^2-f(r_c))}}{f(r_c)}, \end{equation} "
                     r"reducing to $\Gamma=2/f(r_c)-1$ for $E_1=E_2=1$",
     "formula", "bound_star", None),
    ("se_exp", r"For $M>M_{\min}$, $f\simeq2\kappa_-(r_-r)$ near $r_-$ gives $2J(r)=\kappa_-^{-1}\ln[C/(r_-r)]+o(1)$ for a positive length $C$, "
               r"so $J\to\infty$ as $r\to r_-^-$, $r_-r_c\sim Ce^{-\kappa_-\Delta}$ and $\Gamma\sim(\kappa_-C)^{-1}e^{\kappa_-\Delta}$",
     "def", "near-horizon expansion", None),
    ("se_bound_vals", r"(for any $E_1>0$, $\Gamma\propto e^{\kappa_-\Delta_{\rm III}}$, with $\Gamma e^{-\kappa_-\Delta_{\rm III}}\to{a}$ at "
                      r"$E_1={b}$ and ${c}$ at $E_1={d}$ for ${e} M_\odot$ and $M_{\min}={f} M_\odot$)", "log",
     ("adjudicate_round2.log", r"bound star E1 = 0\.7 \(R_max = [\d.]+ GM/c\^2\): Gamma exp\(-kappa_- Delta_III\) = [\d.]+, [\d.]+, (?P<K1>[\d.]+)"
                               r"[\s\S]*bound star E1 = 0\.4 \(R_max = [\d.]+ GM/c\^2\): Gamma exp\(-kappa_- Delta_III\) = [\d.]+, [\d.]+, (?P<K2>[\d.]+)"),
     lambda g, m: (g["b"], g["d"], g["e"], g["f"]) == ("0.7", "0.4", "10", "4.5") and R_(g["a"], fl(m, "K1")) and R_(g["c"], fl(m, "K2"))),
    ("se_10msun", r"For ${a} M_\odot$ with $M_{\min}={b} M_\odot$ and $E_1=E_2={c}$, $\Gamma e^{-\kappa_-\Delta}\to{d}$, $1/\kappa_-={e} \mu$s "
                  r"and $\Delta={f}$ ms gives $\kappa_-\Delta={g}$ and $\Gamma\approx{h}$", "log",
     ("adjudicate_round2.log", r"10 Msun, delay 12/kappa_-: Gamma = [\d.e+]+, Gamma exp\(-kappa_- Delta\) = (?P<C>[\d.]+)[\s\S]*"
                               r"a delay of 1 ms is [\d.]+ GM/c\^3, kappa_- Delta = (?P<KD>[\d.]+), so Gamma = 10\^(?P<LG>[\d.]+)"
                               r"[\s\S]*1/kappa_- for 10 Msun at M_min = 4\.5 Msun: (?P<US>[\d.]+) microseconds"),
     lambda g, m: (g["a"], g["b"], g["c"], g["f"]) == ("10", "4.5", "1", "1") and R_(g["d"], fl(m, "C"))
     and R_(g["e"], fl(m, "US")) and R_(g["g"], fl(m, "KD")) and R_(g["h"], 10 ** fl(m, "LG"))),
    ("se_planck", r"Since $R^3=r_b^3+\frac{9}{2}M\tau^2$ and $f(r_-)=0$ implies $r_-^3-r_b^3=r_-^4/(2M)$, contact occurs before the "
                  r"undisturbed cosmic bounce at $|\tau_{\rm edge,c}|=\sqrt{2(r_c^3-r_b^3)/(9M)}\to r_-^2/(3M)$ (${a} \mu$s at ${b} M_\odot$). "
                  r"At contact each dust stream has proper density $\rho_c=\rho_b(r_b/r_c)^3$ (${c} \rho_b$ at $r_-$), giving centre-of-mass "
                  r"energy density $\rho_{\rm CM}=\rho_c(\Gamma+1)=2\rho_c/f(r_c)$ and invariant $T_{ab}T^{ab}=2\rho_c^2(1+\Gamma^2)$; "
                  r"$\rho_{\rm CM}$ reaches the Planck density $\rho_{\rm Pl}={d}$ kg m$^{-3}$ at $\kappa_-\Delta={e}$, $\Delta={f}$ ms", "log",
     ("adjudicate_round2.log", r"\|tau_edge,c\| -> r_-\^2/\(3M\) = (?P<TC>[\d.]+) microseconds[\s\S]*"
                               r"rho_c/rho_b at r_- = (?P<RC>[\d.]+); rho_Pl = (?P<RP>[\d.e+]+) kg/m\^3; kappa_- Delta_Pl = (?P<KP>[\d.]+), "
                               r"Delta_Pl = (?P<DP>[\d.]+) ms"),
     lambda g, m: g["b"] == "10" and R_(g["a"], fl(m, "TC")) and R_(g["c"], fl(m, "RC")) and R_(g["d"], fl(m, "RP"))
     and R_(g["e"], fl(m, "KP")) and R_(g["f"], fl(m, "DP")) and FORMULAS["bound_star"]()),
    ("se_double", r"$f\simeq2(r_*-r)^2/r_*^2$ near the double root $r_*=1.5 GM/c^2$ gives $2J(r)\sim r_*^2/(r_*-r)$, hence $r_*-r_c\sim r_*^2/\Delta$ "
                  r"and $\Gamma\sim(c\Delta/r_*)^2$", "formula", "collision", None),
    ("se_crossover", r"Writing $\epsilon=(M/M_{\min})^{2/3}-1\downarrow0$ with $q=\sqrt{\epsilon/2} (c\Delta/r_*)$ fixed, "
                     r"$f\simeq-\epsilon+2(r-r_*)^2/r_*^2$ gives $\epsilon(\Gamma+1)/2\to\sinh^2 q$", "formula", "near_ext", None),
    ("se_sub", r"$f_{\min}=1-(M/M_{\min})^{2/3}$ at $1.5 (M/M_{\min})^{-2/3}GM/c^2$ and $J\to\infty$ as $r\to\infty$, so "
               r"$\Gamma\le2/[1-(M/M_{\min})^{2/3}]-1$ (${a}$ at ${b} M_{\min}$)", "log",
     ("adjudicate_round2.log", r"0\.8 M_min: f is least at r = [\d.]+, f = [\d.]+ = 1 - k\^\(2/3\) = [\d.]+; largest boost over all delays (?P<B>[\d.]+)"),
     lambda g, m: R_(g["a"], fl(m, "B")) and g["b"] == "0.8" and FORMULAS["collision"]()),
]


def run(texfile, verbose=True, reg=None, start="\\begin{document}", end="\\begin{thebibliography}", bibsrc=None):
    reg = REG if reg is None else reg
    src = open(texfile).read()
    bibkeys = set(re.findall(r"\\bibitem\{([^}]*)\}", bibsrc if bibsrc is not None else src))
    text = normalize(src, start, end)
    fails = []
    claimed = 0
    for eid, template, kind, source, check in reg:
        rx = re.compile(pat(template) if kind != "name" else template)
        hits = list(rx.finditer(text))
        if not hits:
            fails.append(f"STALE {eid}: matches nothing")
            continue
        for h in hits:
            g = {k: v for k, v in h.groupdict().items() if v is not None}
            ok, why = True, ""
            if kind == "log":
                m = logline(*source)
                if m is None:
                    ok, why = False, f"log line missing in {source[0]}"
                elif check is not None and not check(g, m):
                    ok, why = False, f"text {g} disagrees with {source[0]}: {m.groupdict()}"
            elif kind == "cite":
                if source not in bibkeys:
                    ok, why = False, f"no bibitem {source}"
                elif check is not None and not check(g):
                    ok, why = False, f"text {g} differs from the value taken from {source}"
            elif kind == "formula":
                if not FORMULAS[source]():
                    ok, why = False, f"formula check {source} fails"
            if not ok:
                fails.append(f"FAIL {eid}: {why}")
            claimed += 1
        text = rx.sub(lambda h: " " * len(h.group()), text)
    for m in re.finditer(NUM, text):
        a, b = m.span()
        fails.append(f"UNCLAIMED number '{m.group()}' in: ...{text[max(0, a - 50):b + 30].strip()}...")
    for m in re.finditer(WORDS, text, re.I):
        a, b = m.span()
        fails.append(f"UNCLAIMED number word '{m.group()}' in: ...{text[max(0, a - 50):b + 30].strip()}...")
    if verbose:
        print(f"  {os.path.basename(texfile)}: {len(reg)} entries, {claimed} claims, {len(fails)} failures")
        for f in fails:
            print("    " + f)
    return len(fails)


if __name__ == "__main__":
    print("FORMULA CHECKS (sympy)")
    for k, f in FORMULAS.items():
        print(f"  {k}: {'PASS' if f() else 'FAIL'}")
    print("\nLETTER")
    n_real = run(TEX)
    print("\nSUPPLEMENT")
    n_supp = run(SUPP, reg=SREG, start=SUPP_START, end=None, bibsrc=open(TEX).read())
    print("\nPLANTS (each must fail)")
    src = open(TEX).read()
    plants = {
        "P1 extra sentence with a new number": src.replace("\\paragraph{Data and code availability.}", "The parent lasted 37 billion years.\n\n\\paragraph{Data and code availability.}", 1),
        "P2 black-hole mass 2.96 -> 2.99": src.replace("weighs $2.96\\,M_\\odot$", "weighs $2.99\\,M_\\odot$", 1),
        "P3 floor 10.8 -> 10.9 in the closing": src.replace("lasted at least 10.8 billion years", "lasted at least 10.9 billion years", 1),
        "P4 'six million' -> 'ten million'": src.replace("at least six million times", "at least ten million times", 1),
        "P5 g* about 27 -> about 21": src.replace("about 27 at 150", "about 21 at 150", 1),
        "P6 re-entry bound 3e17 -> 9e17": src.replace("about $3\\times10^{17}", "about $9\\times10^{17}", 1),
        "P7 5 Msun bound 215 -> 225 MeV": src.replace("215\\,MeV", "225\\,MeV", 1),
        "P8 GW bound 224 -> 234 (above the computed 224.5)": src.replace("224 to 291", "234 to 291", 1),
        "P9 abstract 'a twentieth' -> 'a tenth'": src.replace("at most a twentieth of our Galaxy's central black hole", "at most a tenth of our Galaxy's central black hole", 1),
        "P10 collision Gamma 10^39 -> 10^38": src.replace("\\Gamma\\approx10^{39}", "\\Gamma\\approx10^{38}", 1),
        "P11 kappa_- Delta 89 -> 80": src.replace("\\kappa_-\\Delta=89", "\\kappa_-\\Delta=80", 1),
        "P12 1/kappa_- 11 us -> 15 us": src.replace("1/\\kappa_-=11\\,\\mu$s", "1/\\kappa_-=15\\,\\mu$s", 1),
        "P13 GW230529 32 to 104 -> 20 to 104": src.replace("32 to 104 times saturation", "20 to 104 times saturation", 1),
        "P14 NEC factor 3.65 -> 3.95": src.replace("27/e^2\\approx3.65", "27/e^2\\approx3.95", 1),
        "P15 closing 20 kpc -> 15 kpc": src.replace("at most 20\\,kpc of the 13.6", "at most 15\\,kpc of the 13.6", 1),
        "P16 helium QSO1 track 2.9e8 -> 2.1e8": src.replace("2.9\\times10^8\\,M_\\odot$ with primordial helium", "2.1\\times10^8\\,M_\\odot$ with primordial helium", 1),
        "P17 photon mu 3.3e-13 -> 2.3e-13": src.replace("at most $3.3\\times10^{-13}$", "at most $2.3\\times10^{-13}$", 1),
        "P18 Harada-Carr 0.31 -> 0.21": src.replace("at most about 0.31 of", "at most about 0.21 of", 1),
        "P19 merged horizon 6.5 km -> 8.7 km": src.replace("merge at $1.5\\,GM/c^2$, 6.5\\,km", "merge at $1.5\\,GM/c^2$, 8.7\\,km", 1),
        "P20 neutron star 4.5 % -> 1.4 %": src.replace("4.5\\,\\% for a star", "1.4\\,\\% for a star", 1),
        "P21 lattice g* 31.6 -> 35.0 at 164 MeV": src.replace("($g_*=31.6$)", "($g_*=35.0$)", 1),
        "P22 mu range 10^5 -> 10^4": src.replace("between about $10^5$ and $10^{12}\\,M_\\odot$ would have left", "between about $10^4$ and $10^{12}\\,M_\\odot$ would have left", 1),
        "P23 Planck delay 2.0 ms -> 5.0 ms": src.replace("delay of 2.0\\,ms", "delay of 5.0\\,ms", 1),
        "P24 Planck kappa_- Delta 179 -> 150": src.replace("\\kappa_-\\Delta=179", "\\kappa_-\\Delta=150", 1),
        "P25 proper-time warning 6.5 us -> 9.5 us": src.replace("6.5\\,\\mu$s for $10\\,M_\\odot$", "9.5\\,\\mu$s for $10\\,M_\\odot$", 1),
        "P26 Bondi QSO1 140 to 470 -> 240 to 470": src.replace("140 to 470 times the Eddington rate", "240 to 470 times the Eddington rate", 1),
    }
    caught = 0
    for name, s in plants.items():
        if s == src:
            print(f"  {name}: PLANT NOT APPLIED")
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False, dir=HERE) as fh:
            fh.write(s)
            p = fh.name
        n = run(p, verbose=False)
        os.unlink(p)
        caught += n > 0
        print(f"  {name}: {'caught' if n > 0 else 'MISSED'} ({n} failures)")
    ssrc = open(SUPP).read()
    splants = {
        "S1 floor with radiation 11.50 -> 11.70": ssrc.replace("it is 11.50", "it is 11.70", 1),
        "S2 fluid coefficient 3 sqrt3 -> 2 sqrt3 in the solution": ssrc.replace("\\frac1{M_0}-3\\sqrt3\\left", "\\frac1{M_0}-2\\sqrt3\\left", 1),
        "S3 extra sentence with a new number": ssrc.replace("\\section{Census}", "The parent held 12 galaxies.\n\n\\section{Census}", 1),
        "S4 Hubble volumes 1.13 -> 1.31": ssrc.replace("(\\chi_0/\\chi_{\\rm need})^3=1.13$", "(\\chi_0/\\chi_{\\rm need})^3=1.31$", 1),
        "S5 dark-matter floor 9.10 -> 9.40": ssrc.replace("the floor is 9.10", "the floor is 9.40", 1),
        "S6 App A compression 83 -> 40": ssrc.replace("$83$ for $10^4\\,M_\\odot$", "$40$ for $10^4\\,M_\\odot$", 1),
        "S7 App A sonic 35.1 -> 25.1": ssrc.replace("reaches $35.1$ at $s/s_e=10^{-2}$", "reaches $25.1$ at $s/s_e=10^{-2}$", 1),
        "S8 App B general ceiling 1.9e5 -> 2.9e5": ssrc.replace("ceiling is $1.9\\times10^5\\,M_\\odot$", "ceiling is $2.9\\times10^5\\,M_\\odot$", 1),
        "S9 App C NEC 20 kpc -> 15 kpc": ssrc.replace("(at most 20\\,kpc)", "(at most 15\\,kpc)", 1),
        "S10 App C Hubble floor 86.8 -> 43.4": ssrc.replace("to 86.8\\,Gyr;", "to 43.4\\,Gyr;", 1),
        "S11 App C Omega_c 0.2642 -> 0.2500": ssrc.replace("\\Omega_c=0.2642$", "\\Omega_c=0.2500$", 1),
        "S12 App C stiff carrier 10.85 -> 10.95 Gyr": ssrc.replace("the pure-matter value 10.85\\,Gyr", "the pure-matter value 10.95\\,Gyr", 1),
        "S13 App D photon ratio 1.69 -> 1.50": ssrc.replace("N_{\\rm eff}=1.69$", "N_{\\rm eff}=1.50$", 1),
        "S14 App D mu coeff 1.401 -> 1.201": ssrc.replace("=1.401\\,\\delta\\rho_\\gamma", "=1.201\\,\\delta\\rho_\\gamma", 1),
        "S15 App E ingoing ray 0.121 -> 0.221": ssrc.replace("$0.121\\,GM/c^3$", "$0.221\\,GM/c^3$", 1),
        "S16 App E Gamma exp(-kappa_- Delta) 2.05 -> 3.05": ssrc.replace("\\to2.05$,", "\\to3.05$,", 1),
        "S17 App E subcritical bound 13.5 -> 18.5": ssrc.replace("($13.5$ at $0.8\\,M_{\\min}$)", "($18.5$ at $0.8\\,M_{\\min}$)", 1),
        "S18 App E bound star 1.56 -> 2.56": ssrc.replace("\\to1.56$", "\\to2.56$", 1),
        "S19 App E proper density 0.685 -> 0.500": ssrc.replace("$0.685\\,\\rho_b$", "$0.500\\,\\rho_b$", 1),
        "S20 App D DoF factor 1.15 -> 1.35": ssrc.replace("^{4/3}]^{-3/4}=1.15$", "^{4/3}]^{-3/4}=1.35$", 1),
        "S21 App D pre-ee 8.8e-19 -> 5.8e-19": ssrc.replace("$8.8\\times10^{-19}$", "$5.8\\times10^{-19}$", 1),
    }
    for name, s in splants.items():
        if s == ssrc:
            print(f"  {name}: PLANT NOT APPLIED")
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False, dir=HERE) as fh:
            fh.write(s)
            p = fh.name
        n = run(p, verbose=False, reg=SREG, start=SUPP_START, end=None, bibsrc=open(TEX).read())
        os.unlink(p)
        caught += n > 0
        print(f"  {name}: {'caught' if n > 0 else 'MISSED'} ({n} failures)")
    total = len(plants) + len(splants)
    print(f"\ngate failures: letter {n_real}, supplement {n_supp}; plants caught: {caught}/{total}")
    sys.exit(0 if (n_real == 0 and n_supp == 0 and caught == total) else 1)
