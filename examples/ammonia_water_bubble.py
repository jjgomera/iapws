# -*- coding: utf-8 -*-
"""Local bubble-point calculation for the ammonia-water equation of state."""

from math import exp, isinf, isnan, log, log1p

from scipy.optimize import least_squares

from iapws import IAPWS95
from iapws.ammonia import H2ONH3, NH3


def _isfinite(value):
    return not (isinf(value) or isnan(value))


def bubble_point(P, x, T0, c_liq0, y0):
    """Trace a well-separated liquid/vapour root near the supplied guesses.

    P is in MPa, T in K and molar densities in mol/dm³. x and y are
    liquid and vapour ammonia mole fractions. The vapour seed is ideal.
    This example is not a critical-point or global phase-stability solver.
    """
    R = 0.008314471  # MPa dm³ mol⁻¹ K⁻¹, IAPWS G4-01
    if not all(map(_isfinite, (P, x, T0, c_liq0, y0))) or not (
            0 < x < y0 < 1 and P > 0 and T0 > 0 and c_liq0 > 0):
        raise ValueError("Expected P, T0, c_liq0 > 0 and 0 < x < y0 < 1")
    if y0 >= 1 - 1e-12:
        raise ValueError("Vapour composition seed is too close to pure ammonia")
    ratio0 = (P/T0)/(R*c_liq0)
    if not 1e-12 <= ratio0 < 1:
        raise ValueError("Expected vapour/liquid density seed ratio in [1e-12, 1)")

    mix = H2ONH3()

    def phase(T, c, ammonia):
        rho = c*((1-ammonia)*IAPWS95.M + ammonia*NH3.M)
        a = mix._phir(rho, T, ammonia)
        d = a["delta"]
        z = 1+d*a["fird"]
        # Up to a component-specific function of T, log(f_i) equals
        # log(c*x_i) + alpha^r + (Z-1) + composition derivative term.
        # Unlike log(phi_i), this form is defined even if a trial Z <= 0.
        base = log(c) + a["fir"] + (z-1)
        water = log1p(-ammonia) + base - ammonia*a["F"]
        nh3 = log(ammonia) + base + (1-ammonia)*a["F"]
        slope = 1+2*d*a["fird"]+d*d*a["firdd"]
        return z, water, nh3, slope

    def unpack(u):
        T, ln_c, ratio, y = u
        c_liq = exp(ln_c)
        return T, c_liq, ratio*c_liq, y

    def residual(u):
        T, cl, cv, y = unpack(u)
        zl, wl, al, _ = phase(T, cl, x)
        zv, wv, av, _ = phase(T, cv, y)
        return zl-P/(R*T*cl), zv-P/(R*T*cv), wl-wv, al-av

    # Start on the dense liquid and dilute, ammonia-rich vapour branches.
    # The temperature and liquid-density bracket confines this local solve.
    fit = least_squares(
        residual, [T0, log(c_liq0), ratio0, y0],
        bounds=([0.85*T0, log(0.5*c_liq0), 1e-12, x],
                [1.15*T0, log(2*c_liq0), 1, 1-1e-12]),
        x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    T, cl, cv, y = unpack(fit.x)
    zl, wl, al, dl = phase(T, cl, x)
    zv, wv, av, dv = phase(T, cv, y)
    # Check physical pressures directly: small dimensionless least-squares
    # residuals need not imply small relative pressure error in a dense liquid.
    errors = (abs(zl*R*T*cl/P-1), abs(zv*R*T*cv/P-1),
              abs(wl-wv), abs(al-av))
    if (not fit.success or not all(map(_isfinite, errors + (dl, dv)))
            or max(errors) > 2e-7 or min(dl, dv) <= 0
            or 1-cv/cl < 1e-4 or y-x < 1e-6):
        raise ValueError("No separated, mechanically stable root near the guesses")
    return T, cl, cv, y


if __name__ == "__main__":
    T, _, _, y = bubble_point(3.5, 0.5, T0=383, c_liq0=40, y0=.95)
    print("T = %.4f K, vapour ammonia mole fraction = %.6f" % (T, y))
