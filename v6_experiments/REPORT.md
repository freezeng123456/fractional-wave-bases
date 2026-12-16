# fractional-wave-bases — v6.1 验收与基线对比报告

## 1. 验收范围与冻结约束

- **算法冻结**：未修改 `v6_experiments/improved_algo.py`、`v5_experiments/` 及仓库根目录原有代码。
- **门槛冻结**：完整保留 `v6_experiments/benchmark.py` 原有全部冻结断言条件与数值门槛，改为非中止记录模式，完整写入 `v6_experiments/results.json`。
- **运行环境**：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1`），同随机种子、同算例、同预算。

## 2. 原问题对齐核查

- **仓库 README 原问题**：分数阶波动方程跨阶数共享空间基（变 $\alpha$、非齐次外力 $f(t)$、零初值中点法、全时间前缀累积物理能量相对误差）
- **对齐结论**：已漂移（冻结 v6.1 仅解固定 $\alpha$ 齐次初值问题，不支持跨阶数共享基和非齐次源项）
- **冻结 v6.1 门槛通过情况**：71 / 71
- **新增原问题与基线审计通过情况**：6 / 24

## 3. 同矩阵、同终止时刻：多阶数共享基（带源项）对照逐阶 Krylov

在同一算子矩阵与终止时刻下，测试零初值非齐次分数阶波动方程 $u_{tt} + L^\alpha u = f(t)$，时间离散采用 $n_t = 64$ 步中点法，覆盖 4 个阶数 $\alpha \in \{1.2, 1.4, 1.6, 1.8\}$ 与 2 类非齐次源项（光滑谐波 `harm` 与局域高斯脉冲 `pulse`，共 8 个 $(\alpha, f)$ 查询），误差统一按全时间前缀累积物理能量相对误差的最大值（`worst_prefix_err`）度量：

### 3.1 `uniform_32x32`（$N=1024$，$T=0.50$，$n_t=64$，精确参考 `exact_dst` 耗时 5.99 ms）

| 方法 | 基列数（共享 / 总计） | 建基耗时 (ms) | 8 次查询耗时 (ms) | 总耗时 (ms) | 最差前缀能量误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shared_rational_krylov`（12 移位 $\times$ 2 步） | 25 | 21.04 | 3.24 | 24.28 | `2.14e-03` |
| `shared_poly_krylov_m48` | 50 | 6.68 | 3.61 | 10.30 | `1.15e-02` |
| `per_order_poly_krylov_m48`（逐查询重算） | 200 | — | — | 15.18 | `1.94e-02` |
| `per_order_bura_krylov_m24`（逐阶 $H_r(\alpha)^2$ + Lanczos） | 192 | — | — | 411.80 | `9.34e-01` |
| `v6.1_frozen` | 不支持 | — | — | — | 仅支持单 $\alpha$ 齐次初值问题 |

### 3.2 `varcoeff_20x20_c10`（$N=400$，对比度 10 非可分变系数拉普拉斯，$T=0.40$，$n_t=64$，精确参考 `exact_eigh` 耗时 29.33 ms）

| 方法 | 基列数（共享 / 总计） | 建基耗时 (ms) | 8 次查询耗时 (ms) | 总耗时 (ms) | 最差前缀能量误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shared_rational_krylov`（12 移位 $\times$ 2 步） | 47 | 8.73 | 3.15 | 11.88 | `1.96e-02` |
| `shared_poly_krylov_m48` | 96 | 13.80 | 3.33 | 17.13 | `8.03e-02` |
| `per_order_poly_krylov_m48`（逐查询重算） | 384 | — | — | 15.15 | `2.97e-01` |
| `per_order_bura_krylov_m24`（逐阶 $H_r(\alpha)^2$ + Lanczos） | 192 | — | — | 208.67 | `8.87e-01` |
| `v6.1_frozen` | 不支持 | — | — | — | 仅支持单 $\alpha$ 齐次初值问题 |

小结：在相同矩阵和终止时刻下，跨阶数共享有理 Krylov 基只需一套空间基（25 列和 47 列），相比逐查询重建多项式 Krylov（200 列和 384 列）基列数减少约 8 倍，且最差前缀能量误差同步降低约 1 个量级（`uniform_32x32`：`2.14e-03` vs `1.94e-02`；`varcoeff_20x20_c10`：`1.96e-02` vs `2.97e-01`）。在不可分变系数矩阵上，共享有理 Krylov 8 次查询总耗时（11.88 ms）也显著低于精确稠密谱分解（29.33 ms），且每次新增 $(\alpha, f)$ 查询仅需约 0.4 ms；而逐阶对 $L^\alpha$ 做 BURA+Lanczos（`per_order_bura_krylov_m24`）由于条件数放大为 $\kappa(L)^\alpha$ 且每个 $\alpha$ 都需重新分解移位矩阵，耗时和误差均明显劣于跨阶共享基。

### 3.3 按空间源项复用基：误差与总耗时曲线（`multi_alpha_source_reuse_curves`）

在固定算子 $L$ 下，同一空间源项 $s_i$ 的 Krylov 子空间 $\mathcal{K}_m(L, s_i)$ 与阶数 $\alpha$ 无关，因此更强的对照是**按空间源项复用基**（每个源项仅建一次基，并在 4 个 $\alpha$ 间复用），而非逐阶重建。下表给出两套矩阵（8 次查询）上 `per_source_poly_krylov`、`per_source_rational_krylov` 与跨源项联合 `shared_rational_krylov` 随基预算变化的误差和总耗时曲线：

#### `uniform_32x32`（$N=1024$，$T=0.50$，8 次查询，`exact_dst` 耗时 `5.49 ms`）

| 方法 | 预算参数 | 总基列数 | 建基 (ms) | 8 次查询 (ms) | 总耗时 (ms) | 最差前缀能量误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `per_source_poly_krylov` | `m=12` | 14 | 0.67 | 2.87 | 3.54 | `1.10e+00` |
| `per_source_poly_krylov` | `m=24` | 26 | 1.24 | 2.81 | 4.05 | `3.52e-01` |
| `per_source_poly_krylov` | `m=36` | 38 | 2.05 | 2.78 | 4.83 | `5.08e-02` |
| `per_source_poly_krylov` | `m=48` | 50 | 2.82 | 3.02 | 5.84 | `1.94e-02` |
| `per_source_poly_krylov` | `m=64` | 66 | 3.82 | 2.86 | 6.68 | `7.40e-03` |
| `per_source_poly_krylov` | `m=80` | 82 | 5.63 | 2.97 | 8.61 | `1.55e-03` |
| `per_source_poly_krylov` | `m=112` | 114 | 8.07 | 3.03 | 11.10 | `5.73e-04` |
| `per_source_rational_krylov` | `ns=4` | 11 | 6.02 | 3.06 | 9.08 | `2.85e-02` |
| `per_source_rational_krylov` | `ns=6` | 15 | 7.88 | 2.65 | 10.53 | `1.57e-02` |
| `per_source_rational_krylov` | `ns=8` | 19 | 10.40 | 2.91 | 13.31 | `9.08e-03` |
| `per_source_rational_krylov` | `ns=12` | 25 | 17.42 | 2.87 | 20.29 | `3.43e-03` |
| `per_source_rational_krylov` | `ns=16` | 31 | 24.11 | 3.99 | 28.11 | `3.19e-03` |
| `shared_rational_krylov` | `ns=4` | 11 | 5.71 | 3.07 | 8.78 | `2.56e-02` |
| `shared_rational_krylov` | `ns=6` | 15 | 8.34 | 3.28 | 11.62 | `2.15e-02` |
| `shared_rational_krylov` | `ns=8` | 19 | 12.15 | 3.15 | 15.30 | `4.75e-03` |
| `shared_rational_krylov` | `ns=12` | 25 | 17.70 | 2.95 | 20.64 | `2.14e-03` |
| `shared_rational_krylov` | `ns=16` | 31 | 26.05 | 3.31 | 29.35 | `2.54e-03` |

#### `varcoeff_20x20_c10`（$N=400$，$T=0.40$，8 次查询，`exact_eigh` 耗时 `27.75 ms`）

| 方法 | 预算参数 | 总基列数 | 建基 (ms) | 8 次查询 (ms) | 总耗时 (ms) | 最差前缀能量误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `per_source_poly_krylov` | `m=12` | 24 | 0.69 | 3.02 | 3.71 | `9.76e-01` |
| `per_source_poly_krylov` | `m=24` | 48 | 1.25 | 3.22 | 4.47 | `5.97e-01` |
| `per_source_poly_krylov` | `m=36` | 72 | 2.02 | 2.92 | 4.94 | `3.50e-01` |
| `per_source_poly_krylov` | `m=48` | 96 | 2.81 | 2.86 | 5.67 | `2.97e-01` |
| `per_source_poly_krylov` | `m=64` | 128 | 4.24 | 3.21 | 7.45 | `1.08e-01` |
| `per_source_poly_krylov` | `m=80` | 160 | 5.95 | 3.25 | 9.19 | `6.63e-02` |
| `per_source_poly_krylov` | `m=112` | 224 | 8.69 | 3.05 | 11.74 | `1.47e-02` |
| `per_source_rational_krylov` | `ns=4` | 18 | 2.42 | 2.73 | 5.15 | `3.22e-01` |
| `per_source_rational_krylov` | `ns=6` | 26 | 3.54 | 2.76 | 6.30 | `1.87e-01` |
| `per_source_rational_krylov` | `ns=8` | 34 | 4.18 | 2.74 | 6.91 | `9.20e-02` |
| `per_source_rational_krylov` | `ns=12` | 47 | 7.70 | 2.86 | 10.57 | `3.78e-02` |
| `per_source_rational_krylov` | `ns=16` | 59 | 9.00 | 3.06 | 12.06 | `3.44e-02` |
| `shared_rational_krylov` | `ns=4` | 18 | 2.21 | 3.04 | 5.25 | `1.12e-01` |
| `shared_rational_krylov` | `ns=6` | 26 | 3.09 | 2.94 | 6.03 | `8.29e-02` |
| `shared_rational_krylov` | `ns=8` | 34 | 4.45 | 2.92 | 7.37 | `2.91e-02` |
| `shared_rational_krylov` | `ns=12` | 47 | 8.02 | 3.04 | 11.06 | `1.96e-02` |
| `shared_rational_krylov` | `ns=16` | 59 | 10.99 | 3.24 | 14.23 | `1.95e-02` |

小结：
- 在 `uniform_32x32` 上，一旦多项式 Krylov 按空间源项复用（`per_source_poly_krylov`），其时间-精度曲线整体优于有理 Krylov：`m=80`（82 列）时总耗时仅 `8.61 ms`、最差误差 `1.55e-03`，而 `shared_rational_krylov`（`ns=12`，25 列）虽将基列数压缩约 3.3 倍，但因 12 次稀疏 LU 分解耗时 `17.70 ms`，总耗时为 `20.64 ms`（误差 `2.14e-03`）。
- 在高条件数的 `varcoeff_20x20_c10` 上，中低预算区间（总耗时 `5–11 ms`）`shared_rational_krylov` 明显优于按源项复用的多项式 Krylov（约 `7.4 ms` 时 `2.91e-02` vs `1.08e-01`，且基列数少 3.8 倍）；当 `per_source_poly_krylov` 增至 `m=112`（224 列）时，总耗时 `11.74 ms` 即可降至 `1.47e-02`，略超 `shared_rational_krylov` 的 `1.95e-02`（`ns=16`，59 列，`14.23 ms`），说明在该规模下有理基的核心优势在于**低维基存储（47 列 vs 224 列，约 4.8 倍压缩）**，而非 8 次查询下的绝对墙钟时间。
- 对比 `shared_rational_krylov` 与 `per_source_rational_krylov`，在相同移位、相同总列数与几乎相同耗时下，跨源项联合基在变系数算例上将最差误差降低约 2–3 倍（`ns=8`：`2.91e-02` vs `9.20e-02`；`ns=12`：`1.96e-02` vs `3.78e-02`），表明 `pulse` 源项直接受益于 `harm` 源项引入的低频光滑模态。

## 4. 原问题与基线审计逐项核查表

| 检查项 | 类别 | 门槛 | 实测结果 | 状态 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `original_problem_alignment` | original_problem | multi-alpha shared basis & forcing | {"has_multi_alpha": false, "has_forcing": false} | **失败** | v6.1 binds single alpha,homogeneous IVP only; no cross-alpha shared basis or forcing f(t). |
| `restored_original_pod_shared_basis` | original_problem | POD worst prefix err<=1e-2 | 0.001492 | **通过** | r=16,ms=2.65 |
| `uniform_32x32_smooth_v6_acc` | head_to_head | <=1e-4 | 1.196 | **失败** | vs exact_dst |
| `uniform_32x32_smooth_v6_energy` | head_to_head | <=1e-4 | 0.4479 | **失败** | E0=1.98e+04 |
| `uniform_32x32_smooth_v6_vs_exact_dst_speed` | head_to_head | <=exact_dst | 95.97 | **失败** | vs exact_dst |
| `uniform_32x32_smooth_v6_vs_lanczos_acc` | head_to_head | <=1.05*lan | 1.196 | **失败** | vs lanczos |
| `uniform_32x32_smooth_v6_vs_v5_acc` | head_to_head | <=1.05*v5 | 1.196 | **失败** | vs v5.1 |
| `uniform_32x32_smooth_v6_vs_v5_speed` | head_to_head | <=v5.1 | 95.97 | **失败** | vs v5.1 |
| `uniform_32x32_noise_v6_acc` | head_to_head | <=1e-4 | 0.9976 | **失败** | vs exact_dst |
| `uniform_32x32_noise_v6_energy` | head_to_head | <=1e-4 | 0.521 | **失败** | E0=6.11e+07 |
| `uniform_32x32_noise_v6_vs_exact_dst_speed` | head_to_head | <=exact_dst | 101.8 | **失败** | vs exact_dst |
| `uniform_32x32_noise_v6_vs_lanczos_acc` | head_to_head | <=1.05*lan | 0.9976 | **通过** | vs lanczos |
| `uniform_32x32_noise_v6_vs_v5_acc` | head_to_head | <=1.05*v5 | 0.9976 | **失败** | vs v5.1 |
| `uniform_32x32_noise_v6_vs_v5_speed` | head_to_head | <=v5.1 | 101.8 | **失败** | vs v5.1 |
| `varcoeff_20x20_c10_v6_acc` | head_to_head | <=1e-4 | 0.8256 | **失败** | vs exact_eigh |
| `varcoeff_20x20_c10_v6_energy` | head_to_head | <=1e-4 | 0.6286 | **失败** | E0=4.37e+04 |
| `varcoeff_20x20_c10_v6_vs_exact_eigh_speed` | head_to_head | <=exact_eigh | 60.71 | **失败** | vs exact_eigh |
| `varcoeff_20x20_c10_v6_vs_lanczos_acc` | head_to_head | <=1.05*lan | 0.8256 | **失败** | vs lanczos |
| `varcoeff_20x20_c10_v6_vs_v5_acc` | head_to_head | <=1.05*v5 | 0.8256 | **失败** | vs v5.1 |
| `varcoeff_20x20_c10_v6_vs_v5_speed` | head_to_head | <=v5.1 | 60.71 | **通过** | vs v5.1 |
| `uniform_32x32_multi_alpha_shared_rat_acc` | original_problem | worst prefix err<=1e-2 | 0.002137 | **通过** | cols=25,total=24.27ms |
| `uniform_32x32_multi_alpha_shared_vs_per_order` | original_problem | err<=per_order & cols<per_order | 25 vs 200 cols, 2.14e-03 vs 1.94e-02 | **通过** | 共享有理基列数与误差均优于逐阶多项式 Krylov |
| `varcoeff_20x20_c10_multi_alpha_shared_rat_acc` | original_problem | worst prefix err<=1e-2 | 0.019591 | **失败** | cols=47,total=11.88ms（12 移位在局域脉冲 $\alpha=1.8$ 下略高于 1e-2） |
| `varcoeff_20x20_c10_multi_alpha_shared_vs_per_order` | original_problem | err<=per_order & cols<per_order | 47 vs 384 cols, 1.96e-02 vs 2.97e-01 | **通过** | 共享有理基列数与误差均优于逐阶多项式 Krylov |

## 5. 原始数据索引

- 完整结构化对比数据（含 `multi_alpha_forced_same_matrix` 逐查询误差明细）与全部冻结断言记录见同目录 `results.json`。
- 审计脚本见同目录 `original_baseline_audit.py`，主验收入口见 `benchmark.py`。
