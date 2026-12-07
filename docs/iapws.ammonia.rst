iapws.ammonia module
======================

.. automodule:: iapws.ammonia
    :members:
    :private-members:
    :undoc-members:
    :member-order: bysource

Example: a bubble point at prescribed pressure
----------------------------------------------

Given a pressure and a liquid ammonia **mole** fraction, the unknowns are
temperature, liquid and vapour densities, and vapour composition. Each phase
must have the specified pressure. The component fugacities must also agree
between phases: for example, :math:`x \phi_{\rm NH_3}^{L}P =
y \phi_{\rm NH_3}^{V}P`. The properties named ``fugH2O`` and ``fugNH3``
are dimensionless fugacity **coefficients**, not fugacities. Equating the
coefficients themselves drops the composition dependence.

At 3.5 MPa and liquid ammonia mole fraction 0.5, this example gives
**396.7333 K**, with vapour ammonia mole fraction **0.963712**. Solving the
two phases simultaneously avoids inadvertently selecting the same density
root twice. Supply a liquid molar density in mol/dm³, not a mass density
in kg/m³; the example converts units before evaluating the Helmholtz energy.

From the source checkout, run ``python -m examples.ammonia_water_bubble``
to reproduce the calculation. The tests also compare against the six phase
boundary verification states in `IAPWS G4-01, Tables 7 and 8
<https://iapws.org/relguide/nh3h2o.pdf>`_.

.. literalinclude:: ../examples/ammonia_water_bubble.py
   :language: python

This is a local two-phase calculation. The initial temperature should be
within roughly 15% of the solution, with the liquid density within a factor
of two. Positive compressibilities and separated phases are checked; these
checks do not establish global stability. The example is not intended for
pure fluids, solid equilibria, or coalescing phases near the critical curve.
