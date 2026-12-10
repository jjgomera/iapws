"""Tests for the optional steam-table report."""
import unittest

from steamtable import document, grid, rows


class SteamTables(unittest.TestCase):
    def test_range(self):
        self.assertEqual(list(grid(["0.1:0.3:0.1", "1", "2:2.5:1"])),
                         [0.1, 0.2, 0.3, 1.0, 2.0])

    def test_bad_input(self):
        for bad in ("water", "NaN", "Infinity", "1e-9999", "1:0.1:1",
                    "1:2:0", "1:2", "1:10001:1"):
            with self.assertRaises(ValueError):
                list(grid([bad]))
        with self.assertRaises(ValueError):
            list(rows([30]))  # supercritical pressure: no two endpoints

    def test_reference_states(self):
        # IAPWS R7-97(2012), Tables 5 and 15, independent verification values.
        for p, t, v, h, s in [(3, 300, .00100215168, 115.331273, .392294792),
                              (.0035, 700, 92.3015898, 3335.68375, 10.1749996)]:
            row, = rows([p], [t])
            self.assertEqual(row[:2], (p, t))
            for actual, reference in zip(row[3:], (v, h, s)):
                self.assertLess(abs(actual/reference - 1), 5e-9)

    def test_saturation_endpoints_and_table(self):
        liquid, vapor = list(rows([.1]))
        self.assertEqual(liquid[1], vapor[1])
        self.assertAlmostEqual(liquid[1], 372.756, places=3)
        self.assertGreater(vapor[3], liquid[3])
        self.assertAlmostEqual(vapor[4] - liquid[4], 2257.51, places=2)
        table = document([liquid, vapor])
        self.assertIn("Saturated liquid", table)
        self.assertIn("Saturated vapor", table)
        self.assertIn(r"\endhead", table)
        self.assertTrue(table.endswith(r"\end{document}"))


if __name__ == "__main__":
    unittest.main()
