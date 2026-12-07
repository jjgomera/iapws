#!/usr/bin/env python
"""Write printable IAPWS-IF97 steam tables to standard output as LaTeX."""
from __future__ import print_function

import argparse
from decimal import Decimal, InvalidOperation

from iapws import IAPWS97


MAX_ROWS = 10000


def grid(specifications):
    """Expand values or inclusive start:stop:step ranges in the given order."""
    for spec in specifications:
        try:
            nums = [Decimal(field) for field in spec.split(":")]
        except InvalidOperation:
            raise ValueError("invalid grid argument: " + spec)
        if not all(value.is_finite() and value > 0 for value in nums):
            raise ValueError("grid values and steps must be finite and positive")
        if any(not 0 < float(n) < float("inf") for n in nums):
            raise ValueError("grid arguments must fit a positive finite float")
        if len(nums) == 1:
            yield float(nums[0])
        elif len(nums) == 3 and nums[0] <= nums[1]:
            first, last, step = nums
            count = int((last - first) // step) + 1
            if count > MAX_ROWS:
                raise ValueError("grid is too large (maximum 10000 table rows)")
            for i in range(count):
                yield float(first + i*step)
        else:
            raise ValueError("expected a value or an increasing start:stop:step")


def rows(pressures, temperatures=None):
    """Return rows (P, T, state, v, h, s); saturation is explicit via x."""
    for p in pressures:
        if temperatures is None:
            states = [({"x": 0}, "Saturated liquid"),
                      ({"x": 1}, "Saturated vapor")]
        else:
            states = (({"T": t}, "$P,T$") for t in temperatures)
        for kwargs, label in states:
            try:
                state = IAPWS97(P=p, **kwargs)
                if state.status != 1:
                    raise ValueError(state.msg)
            except (NotImplementedError, ValueError) as exc:
                raise ValueError("invalid IF97 state P={0} MPa, {1}: {2}"
                                 .format(p, kwargs, exc))
            yield p, state.T, label, state.v, state.h, state.s


def document(data):
    """Generate a stand-alone, page-breaking table with repeated column heads."""
    head = (r"$P$ (MPa) & $T$ (K) & Input & $v$ (m$^3$/kg) & "
            r"$h$ (kJ/kg) & $s$ (kJ/(kg K)) \\")
    lines = [r"\documentclass{article}", r"\usepackage{longtable}",
             r"\begin{document}", r"\section*{IAPWS-IF97 steam table}",
             r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{rrlrrr}", r"\hline",
             head, r"\hline\endhead"]
    for p, t, label, volume, enthalpy, entropy in data:
        lines.append((r"{0:.8g} & {1:.8g} & {2} & {3:.8g} & "
                      r"{4:.8g} & {5:.8g} \\")
                     .format(p, t, label, volume, enthalpy, entropy))
    lines.extend([r"\hline", r"\end{longtable}", r"\end{document}"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pressure", nargs="+", required=True,
                        help="MPa; values or inclusive start:stop:step ranges")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--temperature", nargs="+",
                      help="K; values or inclusive start:stop:step ranges")
    mode.add_argument("--saturated", action="store_true",
                      help="tabulate saturated liquid and vapor")
    args = parser.parse_args(argv)
    try:
        temperatures = list(grid(args.temperature)) if args.temperature else None
        pressures = list(grid(args.pressure))
        if len(pressures) * (2 if temperatures is None else len(temperatures)) > MAX_ROWS:
            raise ValueError("grid is too large (maximum 10000 table rows)")
        print(document(rows(pressures, temperatures)))
    except (ValueError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
