# v7 Experiments: Online-Certified Shared Real Rational Krylov Bases (`FixC_v3`)

## Overview

This directory contains the reproducible implementation, verification scripts, and single-threaded iso-error ($\le 10^{-6}$) benchmark artifacts for **`FixC_v3`**, developed and verified through 25 rounds of independent red-team audits on the original inhomogeneous fractional wave midpoint problem:

$$u' = v, \qquad v' = -A^\alpha u + B c(t), \qquad \alpha \in (0, 1], \qquad u(0) = v(0) = 0,$$

over $N = 256$ implicit midpoint steps ($h = 1/64$, $T = 8.0$) with $p = 4$ spatial sources ($B \in \mathbb{R}^{n \times 4}$), strict full-prefix accumulated physical energy norm error $\le 10^{-6}$, 100% preprocessing-inclusive `T_pre`, and full physical field recovery inside $t_q$.

## Key Algorithmic Components (`FixC_v3`)

1. **`FatBlock4 s_step` + QR Conditioning Guard**: Chains $b = 4$ rational shift solves ($4p = 16$ columns) with local thin-QR normalization before BLAS-3 CGS2 orthogonalization, automatically falling back to $b = 1$ whenever $\min(\mathrm{diag}(R_{\mathrm{qr}})) < 10^{-8} \max(\mathrm{diag}(R_{\mathrm{qr}}))$.
2. **Adaptive-Rank Collinear `ChoS1_ZeroLag` (Stage-1)**: Eigh-free Cholesky probe on $(I + h^2 H)$ with algebraic elimination of $H u$ inside the 256-step recurrence and geometric probe spacing. Extracts the residual basis $U_\perp \in \mathbb{R}^{n \times k_\perp}$ from the last 16-column block (thin SVD threshold $10^{-10}\sigma_1$, giving $k_\perp = 4$ on well-conditioned grids and $k_\perp = 6\text{–}7$ under high-contrast deflation).
3. **Adaptive-Rank Collinear `R6_reuse` (Stage-2, Strict $\eta_{R6} \le 1.0 \cdot \mathrm{tol}$)**: Reuses the 8 Arnoldi sparse LUs for Balakrishnan quadrature fractional residual certification using only $k_\perp \in [4, 7]$ right-hand sides per quadrature node (with thin QR of $Z_{\mathrm{all}}$ and zero SVD truncation), paired with a **2-column random sketch roundoff guard** ($O(2 n r)$) that falls back to dense residual evaluation if leakage exceeds $10^{-4}$.
4. **Log-Rate / Secant `S2` Step Predictor**: Predicts the required column increment from consecutive rejected `S2` checkpoints (clamped to $[16, 128]$ and aligned to 16-column multiples), breaking the `1.0x–3.0x * tol` narrow-band stall on high-contrast grids.

## Files

- `grids_v7.py`: Constructs the 5 unseen 4-source ($p=4$) physical grids (`U4_1`–`U4_5`) plus extreme-contrast adversarial layered benchmarks (`Weak3` $\kappa = 7.2 \times 10^7$, `Weak4` $\kappa = 7.2 \times 10^9$).
- `fixc_v2_benchmark.py`: Implements `FixC_v1`, `FixC_v2`, `Oracle_FatBlock4`, `exact_eigh_reuse`, `direct_sparse_mid` ($\alpha = 1$), `no_reuse_oracle`, and `partial_eigsh_reuse`.
- `fixc_v3_benchmark.py`: Implements `FixC_v3` (`R6ReuseGateV3`, adaptive-rank collinear `S1`/`S2`, 2-column sketch guard, secant `S2` step sizing) and back-to-back single-threaded benchmarking.
- `verify_collinearity.py`: Float64 singular-value verification of $(I - V V^\top) A V$ across all 7 grids.
- `audit24_results.json` & `audit25_results.json`: Exact single-threaded benchmark outputs (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).

## Summary of Verified Results (Audit #25, Single-Threaded, Strict $\le 10^{-6}$)

### Safety & Certification Overhead (`FixC_v3` vs `FixC_v2` vs `Oracle_FatBlock4`)

| Grid ($n$, $\kappa$) | `S1#`/`S2#` (`v3` vs `v2`) | $r_{\text{stop}}$ (`v3` / $r^*$) | `true_err` (`v3`) | `T_pre` (`v3` / `v2` / `Oracle`) | Cert `%` (`v3` vs `v2`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `U4_1_2D_AnisoRot` ($2500$, $4.0\times 10^3$) | `8/1` vs `8/1` | `948` / `804` | `1.35e-12` | **1.94 s** / 2.86 s / 0.53 s | `59.3%` vs `74.7%` |
| `U4_2_2D_MultiIncl` ($2704$, $2.0\times 10^5$) | `9/6` vs `9/14` | `1828` / `1604` | `1.85e-10` | **9.25 s** / 35.38 s / 2.58 s | `72.6%` vs `93.2%` |
| `U4_3_2D_Perforated` ($2546$, $3.8\times 10^3$) | `8/4` vs `8/3` | `1268` / `1236` | `1.00e-07` | **4.06 s** / 5.76 s / 1.42 s | `65.4%` vs `80.9%` |
| `U4_4_3D_Hetero` ($2197$, $1.8\times 10^3$) | `8/1` vs `8/1` | `948` / `932` | `2.78e-09` | **1.95 s** / 2.83 s / 0.81 s | `59.3%` vs `71.9%` |
| `U4_5_2D_Large` ($4096$, $7.2\times 10^4$) | `9/1` vs `9/1` | `1188` / `1092` | `3.35e-10` | **4.10 s** / 6.58 s / 2.19 s | `46.6%` vs `65.8%` |
| `Weak3_Extreme_1e6` ($784$, $7.2\times 10^7$) | `8/1` vs `8/1` | `784` (full) | `1.09e-07` | 1.45 s / 1.54 s / — | `84.0%` vs `85.1%` |
| `Weak4_Ultra_1e8` ($784$, $7.2\times 10^9$) | `8/0` vs `8/0` | `784` (full) | `1.22e-05` (no stop) | 1.10 s / 1.16 s / — | `50.2%` vs `53.0%` |

- **Zero false stops (`0/7`)**: `Weak4` hits the float64 conditioning floor ($\epsilon_{\mathrm{mach}}\kappa \sim 10^{-6}$) and honestly refuses to certify $\le 10^{-6}$.
- **Aggregate `U4_1`–`U4_5` speedup over `FixC_v2`**: `2.51x` faster `T_pre` (`53.41 s -> 21.29 s`) and `70.6%` reduction in online certification time (`46.14 s -> 13.59 s`).

### Win/Loss Scorecard vs External Baselines (`U4_1`–`U4_5`)

| Grid | vs `exact_eigh_reuse` (`Q*`, `C(64)`, `C(256)`) | vs `direct_sparse_mid` ($\alpha=1$) (`Q*`, `C(64)`, `C(256)`) | vs `no_reuse_oracle` (`Q*`, `C(64)`, `C(256)`) |
| :--- | :--- | :--- | :--- |
| `U4_1` | **ALWAYS (0)**, `2.34x`, `2.66x` | **60.6**, `1.02x`, `1.44x` | **4.2**, `6.55x`, `9.25x` |
| `U4_2` | **87.9**, `0.90x`, **1.31x** | NEVER, `0.28x`, `0.50x` | **4.1**, `9.83x`, `17.93x` |
| `U4_3` | **19.2**, `1.45x`, `1.95x` | 578.5, `0.55x`, `0.89x` | **3.1**, `11.05x`, `17.82x` |
| `U4_4` | **ALWAYS (0)**, `1.89x`, `2.29x` | **21.8**, `1.81x`, `2.63x` | **2.6**, `10.99x`, `16.03x` |
| `U4_5` | **ALWAYS (0)**, `3.22x`, `3.34x` | 261.0, `0.75x`, `1.00x` | **2.2**, `10.42x`, `13.92x` |
| **Aggregate** | `Q=64`: **4/5 (`1.89x`)** \| `Q=256`: **5/5 (`2.32x`)** | `Q=64`: **2/5 (`0.69x`)** \| `Q=256`: **2/5 (`1.07x`)** | `Q=64`: **5/5 (`9.96x`)** \| `Q=256`: **5/5 (`15.40x`)** |

## Reproduction

```bash
cd v7_experiments
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 verify_collinearity.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 fixc_v3_benchmark.py
```
