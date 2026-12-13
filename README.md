# Shared spatial bases for fractional waves

**Internal AI-assisted research draft.** The proofs, implementations and measurements are available for review. Literature priority and independent peer review remain open.

How many vectors can one reuse when the forcing history and the spatial exponent change? The [rank analysis](outputs/WaveOrder/README.md) treats both displacement and velocity for a zero-start midpoint discretization. The same spatial space serves every supported request. Error is relative to the discrete solution in the accumulated physical energy norm on **every time prefix**.

## Main claims and evidence

- **Spatial dimension.** The proposed matching [lower](work/cycle83/rank/RANK.md) and [upper](work/cycle83/fourier/UPPER.md) bounds integrate the largest local phase speed across orders. The sharp leading formula assumes a fixed positive spectral band, halfsteps bounded away from zero, growing step count and vanishing tolerance with sublinear log inverse tolerance. See the [accuracy obstruction](work/cycle83/rank/ACCURACY.md). On the band [512, 2048] with halfstep 1/64, a [common denominator with nonpositive real poles](work/cycle83/poles/POLES.md) costs 53.61% more vectors asymptotically. The [rational checks](work/cycle83/poles/check.log) and [interval review](work/cycle83/polecritic/REVIEW.md) address the constants.
- **Finite solver.** A [repeated conjugate pole pair](outputs/WavePairs/README.md) used 189 columns per source on a 1,035-site grid, compared with 213 for a real shift and 256 for a polynomial basis. The [grid B timings](outputs/WavePairs/results/cost1.json) put the CPU crossover against polynomials at three queries with a prepared design, twelve when charging design, and 35 against the real shift with design. The smaller grid gave inconsistent rankings. The [numerical certificate](outputs/WavePairs/CERTIFICATE.md) covers qualifying requests under its arithmetic assumptions. All 32,768 distinct audited prefixes passed across the two grids.
- **Reconstruction.** The [variable-step experiment](outputs/WaveReset/README.md) recovered two fields from one signal on a 384-step alternating grid. Median single-thread query CPU time fell from 25.69 to 12.31 ms. Peak process memory rose from 69.1 to 78.1 MiB.

### The four-worker scan missed its timing target

The [predeclared test](outputs/WaveLift/PROTOCOL.md) required the scan to beat both the matched four-worker control and the fastest serial method. These medians cover setup, first query and release, with already compiled kernels, on the 999-site order-one case. Release was measured after nine calls. Each method had three launches.

| Method | Median wall time (ms) |
|---|---:|
| Serial two-field solver | 36.23 |
| Four-worker two-field solver | 37.73 |
| Four-worker one-signal scan | 44.26 |
| Four-worker causal ParaDiag implementation | 183.54 |

The [decision record](outputs/WaveLift/DECISION.md) documents large timing outliers and paired reversals. The [timings](outputs/WaveLift/results/pre_cost.csv) and final replay checks cover different questions. All 19,200 distinct prefixes passed the numerical audit. One uniform-grid ParaDiag replay initially disagreed, then passed on [retry](outputs/WaveLift/results/replay2.json). See the [scan proof](outputs/WaveLift/TRANSFER.md) and [test cases](work/cycle89/held/NOTE.md).

These tests use synthetic weighted graphs on one machine. Continuum PDE error, fixed-final-time mesh refinement and distributed scaling require separate evidence. A dimension bound alone does not predict runtime.

## Verify the records

Run from the repository root with Python 3.9 or later and assertions enabled. The first three commands use only the standard library. They check frozen source hashes, reconcile saved measurements with audit records and exercise finite examples. Reconstructing the numerical fields takes a separate run.

```sh
python3 -B verify.py
python3 -B work/cycle83/rank/check.py
python3 -B work/cycle83/poles/check.py
```

For interval replay and synthetic input generation, use an isolated Python 3.9 environment with the [recorded packages](requirements.txt).

```sh
python3 -m pip install -r requirements.txt
python3 -B work/cycle83/polecritic/replay.py
python3 -B rebuild_inputs.py
```

The generators compare their outputs against the original SHA-256 manifests. Large field arrays, compiled libraries and environments are omitted. The run directories preserve the original cycle identifiers and relative imports.

For a fresh grid B and grid A comparison, use a **disposable copy** after generating the inputs. Keep the frozen menu and move the archived timing and audit records aside. A C11 compiler available as `cc` is required. Numerical runs used macOS on Apple silicon. The parallel harness in particular checks macOS OpenBLAS library paths.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd outputs/WavePairs
mv results recorded-results
mkdir results
cp recorded-results/menu.jsonl results/
python3 -Bu launch84.py
python3 -Bu audit84.py
python3 -Bu summary84.py
```

The [frozen protocol](outputs/WavePairs/PROTOCOL.md) details the held-out histories, warm and cold clocks, and verification rules. Historical supporting studies under `work/` supply proofs and solver dependencies. Their standalone pilot campaigns are outside the replay scope.
