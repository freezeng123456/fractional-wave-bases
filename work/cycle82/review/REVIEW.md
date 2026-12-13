# Independent review of the wave contour

Does the scalar certificate dominate the exact, time-weighted relative error on every prefix? I found no counterexample under the [stated assumptions](../fraction/CONTOUR.md). The two adjacent halfsteps in the nonuniform resolvent cancel against its two denominator factors. This justifies the weighted Frobenius constant even for alternating extremes. The tail comparison preserves the growth bound by rescaling the order only where the rescaled order stays below one. The logarithmic curvature allowances and underflow padding suffice.

[Arb checks](arb_grid.py) enclosed every grid product on four development inputs. All 658,948 wave values and 2,564 Green values rounded conservatively, including 433 floor-dominated rows. See [grid](arb_grid.log), [uncapped thin-case minimum](thin.log) and [tails](tails.log). The demonstration’s integral constant is below 15.503 against 17 allowed.

[Direct impulse interpolation](modal.py) brackets phase roots, constructs cardinal weights and checks the weighted error matrix on twelve order-mode pairs. A trial displacement gives a verified relative energy error above 2.71e-12. The largest [all-prefix upper](modal.log) on those pairs is below 2.74e-12. At the smallest order, 256-bit arithmetic resolved a [192-bit overlap](modal192.log). Only the analytic proof covers the continuum.

Rounded synthesis remains the decisive test. Pass identical validated binary64 arrays and endpoints to every stage. Charge node, solve, transform and reconstruction errors separately. Run the scripts with `work/venv/bin/python -B` from the workspace root.
