"""Tests of gas/condensate saturation across the documented library range."""

import contextlib
import io
import unittest
import warnings

from iapws import HumidAir, IAPWS95
from iapws._iapws import _Sublimation_Pressure


class HumidAirSaturationTest(unittest.TestCase):
    def test_iapws_table_13_ice_equilibrium(self):
        # IAPWS G8-10 Table 13: p=1 Pa, T=200 K, A=0.892247719.
        a = HumidAir()._eq(200, 1e-6)
        self.assertAlmostEqual(a, 0.892247719, places=9)

    def test_compressed_states(self):
        # Independent TEOS-10 ice-air and liquid-air equilibrium routines.
        # Compare the wet fraction, not the nearly-one dry fraction.
        for T, P, expected_w in [
            (193, 5, 1.1052619370848236e-8),
            (310, 5, 8.8714979235267e-4),
        ]:
            with self.subTest(T=T, P=P):
                a = HumidAir()._eq(T, P)
                self.assertIsNotNone(a)
                self.assertAlmostEqual((1-a)/expected_w, 1.0, places=7)
                state = HumidAir(T=T, P=P, W=0.5*expected_w)
                self.assertEqual(state.status, 1)
                self.assertAlmostEqual(state.RH, 0.5, delta=3e-4)

    def test_liquid_branch_above_boiling_boundary(self):
        T = 373.15
        # 10 ppm above the IAPWS-95 pure-water saturation pressure.
        P = IAPWS95(T=T, x=0).P*1.00001
        self.assertAlmostEqual(HumidAir()._eq(T, P),
                               1.5818774283587827e-5, delta=1e-10)

    def test_phase_uses_pressure_dependent_melting_point(self):
        # At 272.9 K and 5 MPa liquid, not ice, is the stable condensate.
        self.assertAlmostEqual(HumidAir()._eq(272.9, 5),
                               0.9999102734869662, delta=1e-12)

    def test_sublimation_seed_near_boundary(self):
        T = 193
        # The correlation and direct equilibrium calculation differ by ~86 ppm.
        # At the correlation pressure there is a small positive air fraction.
        P = _Sublimation_Pressure(T)
        self.assertAlmostEqual(HumidAir()._eq(T, P),
                               1.378225791848812e-4, delta=1e-10)

    def test_below_condensed_phase_pressure(self):
        # There is no positive dry-air fraction at saturation when the total
        # pressure is already below the pure-condensate equilibrium pressure.
        out = io.StringIO()
        with warnings.catch_warnings(record=True) as caught:
            with contextlib.redirect_stdout(out):
                for T, P in [(200, 1e-8), (350, 0.01), (373.15, 0.101325)]:
                    with self.subTest(T=T, P=P):
                        self.assertIsNone(HumidAir()._eq(T, P))
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(caught, [])

    def test_ordinary_atmospheric_case_unchanged(self):
        state = HumidAir(T=295, P=0.101325, W=0.00858)
        self.assertAlmostEqual(state.RH, 0.52822983966008, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
