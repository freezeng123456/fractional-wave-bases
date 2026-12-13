# Code & Mathematical Proof Audit — `fractional-wave-bases`

**Audit Date:** 2026-12-13  
**Target Journals Assessed:** SISC (Primary), JCP (Secondary)  
**Overall Verdict:** **SISC Promising Seed (Requires Large-Scale 2D/3D Benchmarks & Removal/Repair of Failed Parallel Arm); JCP Low**

## 1. Automated Integrity & Verification Checks
- `shasum -a 256 -c RESEARCH.sha256`: **PASS**
- Python syntax (`py_compile`, 152 files) & C syntax (`clang -fsyntax-only`, 27 files): **PASS**
- `python3 -B verify.py`, `work/cycle83/rank/check.py`, `work/cycle83/poles/check.py`: **ALL PASS** (exact rational rank certificate $r \ge 6$ at $\varepsilon=1/15$; 32,768 C84 prefixes max error $8.06 \times 10^{-14}$; 17,280 C87 prefixes; 19,200 C89 prefixes; asymptotic real-pole penalty $Q/A \in [1.536074, 1.536075]$).

## 2. Mathematical Proof Audit (`work/cycle83/rank/RANK.md`, `outputs/WaveLift/DECISION.md`)
- **Strengths:** The discrete Wronskian velocity-orthogonality lower bound ($r_N \ge m - (E + \varepsilon B)^2$) and the exponential-accuracy obstruction ($\log(1/\varepsilon_N) = o(N)$ required for sharpness) are mathematically crisp and backed by exact rational arithmetic checks.
- **Key Gaps & Referee Risks:**
  1. **Discrete-Only Guarantee:** All error certificates measure distance to the *discrete* midpoint solution on a fixed positive spectral band $[a, b]$, omitting continuum PDE discretization error and mesh-refinement scaling.
  2. **Parallel Scan Failure (C89):** Per `outputs/WaveLift/DECISION.md`, the 4-worker one-signal scan (44.26 ms median) missed its predeclared timing target against both the 4-worker two-field solver (37.73 ms) and the serial two-field solver (36.23 ms), with severe host-load outliers (3689.46 ms on launch 3).

## 3. Code & Numerical Experiment Audit
- **Toy Scale & Modest Wall-Time Gain:** On the 1,035-site synthetic graph (`WavePairs`), conjugate poles reduce basis columns from 213 (real shift) to 189, but query CPU time drops only ~6.3% (120.2 ms $\to$ 112.6 ms), needing 35 queries to amortize design cost against real shifts.
- **Platform Coupling:** Build/runtime scripts assume macOS Apple Silicon (`cc`, macOS OpenBLAS/Accelerate paths) and lack Linux/CI portability.
- **Literature Positioning:** ParaDiag (SISC 2024) and WaveHoltz (JCP 2026) are tangential; direct numerical baselines should be Rational Krylov, AAA, and Zolotarev/contour methods for $A^\alpha$.

## 4. Actionable Recommendations Before SISC Submission
1. Cut the failed C89 parallel scan from the first manuscript; focus tightly on the sharp spatial rank theory + conjugate-pair rational basis solver.
2. Scale experiments to $10^5\text{–}10^6$ DoF 2D/3D heterogeneous fractional wave PDEs and benchmark against Rational Krylov / AAA.
3. Add a clean Linux/macOS cross-platform build script and decouple the core solver from historical `work/cycle*` paths.
