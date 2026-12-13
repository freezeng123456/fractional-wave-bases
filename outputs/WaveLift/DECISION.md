# C89 timing decision before any further variants

**Do not choose the one-signal time-block scan for a single history on this evidence.** The [frozen rule](PROTOCOL.md) requires a lower compiled first-history wall time than both the four-worker two-field method and the best serial control. The first comparison alone rules out a win. This timing decision is provisional with respect to independent verification. It supplies no accuracy claim.

The primary case has 999 sites, 256 halfsteps at 14 levels, two nearly dependent sources, spatial order one and stiffness scale 65536. The [two-field records](results/held/two4_0.json) and [scan records](results/held/scan4_0.json) use the same interpolation count and the same worker budget. Each first-history entry is the sum of complete setup, first query and pool release. Release was timed after nine calls. The three launches use different first histories in the same order across arms.

| Four workers | Launch 1 | Launch 2 | Launch 3 | Median | Median including compilation |
|---|---:|---:|---:|---:|---:|
| [Two fields](results/held/two4_1.json) | 37.73 ms | 33.91 ms | [3689.46 ms](results/held/two4_2.json) | 37.73 ms | 1572.12 ms |
| [Block scan](results/held/scan4_1.json) | 44.26 ms | 32.67 ms | [64.35 ms](results/held/scan4_2.json) | 44.26 ms | 3585.62 ms |

The scan won two paired launches, including one extreme host-load event. The median-of-levels rule was fixed in advance. These observations cannot support a stable ordering across machines. Median first-call synthesis fell from 7.85 to 5.18 ms. Reconstruction took 3.06 ms for the scan. Median setup was 32.49 versus 27.61 ms. Medians of components need not sum to median totals. Source transformation, cardinal mapping and verification deserve more attention for a single history than further output-coordinate savings.

The [method and proof](TRANSFER.md) and [blind benchmark review](../../work/cycle89/timingcheck/REVIEW.md) specify the arithmetic, parallel work and accounting limits. Scalar development cases and prior studies are separate from held outcomes. The complete audit and cost table will determine the final scope.
