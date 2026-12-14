# 02「分数阶波逼近（fractional-wave-bases）」v2 修复与基准报告

**日期**：2026-12-14  
**环境**：Python 3.11 / NumPy 2.1.3 / SciPy 1.15.2，严格单线程（`OPENBLAS_NUM_THREADS=1`，`OMP_NUM_THREADS=1`，`MKL_NUM_THREADS=1`）  
**模型**：二维空间分数阶波动方程 $u_{tt} + A^\alpha u = 0$（$A = -\Delta_h$ 为 $(0,1)^2$ 上五点 Dirichlet 离散拉普拉斯算子，$\alpha = 1.5$，$T = 0.10$，查询 $M = 20$ 个均匀时间点 $t_j = jT/20$，块大小 $b = 2$ 对应初值 $[u_0, v_0]$）。

---

## 一、P0 缺陷根除与单元测试核验

上一轮对抗审稿暴露的 5 项 P0 缺陷在 `improved_algo.py` 中已全部根除，并通过内置单元测试强制断言：

1. **全局双重修正 Gram-Schmidt（MGS2）+ 局部秩检查 QR**：
   4 种方法每步均对全局基 $Q$ 执行两遍正交投影，再对新增块做局部 MGS2 与二次重正交。实测所有算例与方法的正交误差 $\|Q^\top Q - I\|_F$ 均处于 $2.9 \times 10^{-15}$ 至 $7.7 \times 10^{-15}$（远低于硬断言阈值 $10^{-11}$），彻底消除秩塌陷。
2. **精确 `eigh` 真值替代缺陷参考解**：
   $24 \times 24$（$n=576$，单线程 `eigh` 耗时 $0.305\text{ s}$）与 $48 \times 48$（$n=2304$，单线程 `eigh` 耗时 $7.313\text{ s}$）全部采用稠密精确特征分解作为真解，离散哈密顿能量守恒漂移为 $8.72 \times 10^{-16}$。
3. **严格物理哈密顿能量范数 `prefix_energy_error`**：
   利用 $A = \Phi \Lambda \Phi^\top$ 精确计算 $\|A^{\alpha/2} w\|_2^2 = \sum_i \lambda_i^\alpha (\phi_i^\top w)^2$，严格实现：
   $$
   E_{\text{prefix}} = \max_{m=1,\dots,M} \sqrt{\frac{\sum_{k=1}^{m}(\|A^{\alpha/2}\Delta u_k\|_2^2 + \|\Delta v_k\|_2^2)}{\sum_{k=1}^{m}(\|A^{\alpha/2}u_k\|_2^2 + \|v_k\|_2^2)}}.
   $$
   单元测试对最低/最高特征模态扰动进行核验，物理能量误差与欧氏 $L^2$ 误差之比实测为 `35.45160664897565`，与理论值 $(\lambda_{\max}/\lambda_{\min})^{\alpha/2} = 35.45160664897566$ 吻合至机器精度。
4. **修复 `conjugate_pair` 实基 Krylov 不变性与 `aaa_rational` 波核极点**：
   - `conjugate_pair` 对每个复共轭极点 $\sigma = \mu + i\nu$ 仅做一次复稀疏 LU 求解 $Z = (A - \sigma I)^{-1} V_{\text{curr}}$，随后将 $\text{Re}(Z)$ 与 $\text{Im}(Z)$ 依次经 MGS2 并入实基 $Q$，不再拆分 QR 后重组。单元测试验证复子空间 $\text{span}_{\mathbb{C}}\{B, (A-\sigma I)^{-1}B, (A-\bar{\sigma}I)^{-1}B\}$ 到实基 $Q$ 的投影残差为 $1.87 \times 10^{-16}$。
   - `aaa_rational` 直接在 $[\lambda_{\min}, \lambda_{\max}]$ 上对分数阶波核 $\cos(T\lambda^{\alpha/2})$ 做 AAA 逼近（拟合误差 $4.32 \times 10^{-9}$ @ $24\times 24$，$7.51 \times 10^{-9}$ @ $48\times 48$），经 Froissart 偶极清洗后自动提取 2 个负实支割线极点与 6 对复共轭振荡极点。
5. **两类诚实源项与 Nyquist 相位下界**：
   - **算例 A（光滑局部高斯源）**：采用 $\sin^4(\pi x)\sin^4(\pi y)$ 边界相容包络乘以局部高斯波包，确保 $u_0, v_0$ 及其拉普拉斯在边界光滑归零，避免非物理 Gibbs 高频尾。
   - **算例 B（空间白噪声全谱源）**：独立标准正态白噪声，所有特征模态均被激发，显式汇报相位跨度 $\Delta\phi = T(\lambda_{\max}^{\alpha/2} - \lambda_{\min}^{\alpha/2})$ 及半周期下界 $\Delta\phi/\pi$。

---

## 二、算例 A：光滑局部高斯源（同精度 $\le 10^{-6}$ 对比）

### 1. $24 \times 24$ 网格（$n = 576$，$\kappa(A) = 252.7$，精确 `eigh` 耗时 $305\text{ ms}$）

| 方法 | 达标列数 $k_{\text{hit}}$ | LU 次数 | setup+query (ms) | 物理能量误差 | $L^2$ 误差 | $\|Q^\top Q-I\|_F$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `polynomial` | 56 | 0 | 8.16 | 9.03e-07 | 8.23e-07 | 3.3e-15 |
| `real_shift` | 58 | 6 | 26.84 | 6.05e-07 | 6.35e-07 | 3.4e-15 |
| `conjugate_pair` | 52 | 6 | 48.51 | 8.59e-07 | 8.68e-07 | 3.3e-15 |
| `aaa_rational` | 54 | 8 | 73.69 | 1.70e-07 | 1.58e-07 | 2.9e-15 |

### 2. $48 \times 48$ 网格（$n = 2304$，$\kappa(A) = 972.5$，精确 `eigh` 耗时 $7313\text{ ms}$）

| 方法 | 达标列数 $k_{\text{hit}}$ | LU 次数 | setup+query (ms) | 物理能量误差 | $L^2$ 误差 | $\|Q^\top Q-I\|_F$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `polynomial` | 132 | 0 | 91.73 | 9.69e-07 | 8.47e-07 | 5.6e-15 |
| `real_shift` | 106 | 6 | 143.30 | 8.56e-07 | 8.78e-07 | 5.7e-15 |
| `conjugate_pair` | 94 | 6 | 150.37 | 9.01e-07 | 8.80e-07 | 5.2e-15 |
| `aaa_rational` | 110 | 8 | 622.04 | 9.61e-07 | 8.37e-07 | 5.5e-15 |

**算例 A 实事求是结论**：

- 4 种方法在 $24\times 24$ 与 $48\times 48$ 上均稳定收敛至物理能量误差 $\le 10^{-6}$，且全部远快于精确 `eigh`（$48\times 48$ 加速 $11.8\times$ 至 $79.7\times$）。
- 当网格加密导致条件数翻倍 4 倍（$252.7 \to 972.5$）时，有理 Krylov 展现出显著的**列数优势**：`conjugate_pair` 仅需 94 列（比 `polynomial` 的 132 列减少 28.8%），`real_shift` 需 106 列，`aaa_rational` 需 110 列；在中低列数 $k=72$ 处，`conjugate_pair`（$6.30\times 10^{-6}$）和 `real_shift`（$6.72\times 10^{-6}$）比 `polynomial`（$2.44\times 10^{-3}$）精度高出近 380 倍。
- **耗时权衡（不粉饰）**：在 $n=2304$ 的单次求解中，由于 `polynomial` 不做稀疏 LU（0 次 LU），其单线程总耗时（$91.73\text{ ms}$）仍低于 `real_shift`（$143.30\text{ ms}$）与 `conjugate_pair`（$150.37\text{ ms}$）；而 `aaa_rational` 额外承担了 $259.7\text{ ms}$ 的在线 AAA 极点拟合与 8 次 LU（含 6 次复 LU），总耗时 $622.04\text{ ms}$ 为四者最高。只有当固定矩阵 $A$ 复用分解进行多源/多工况批量构建，或网格进一步加密时，有理方法的分解成本才能被摊薄。

---

## 三、算例 B：空间白噪声全谱源（Nyquist 相位下界与完整收敛曲线）

### 1. $24 \times 24$ 完整收敛曲线（$\Delta\phi = 58.3\text{ rad}$，$\Delta\phi/\pi = 18.6$ 半周期/向量）

下表给出 $k \in [10, 110]$ 的真实物理能量误差 `prefix_energy_error`：

| $k$ | `polynomial` | `real_shift` | `conjugate_pair` | `aaa_rational` |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 1.19e+00 | 1.31e+00 | 1.27e+00 | 1.30e+00 |
| 20 | 9.71e-01 | 1.22e+00 | 1.15e+00 | 1.06e+00 |
| 30 | 7.28e-01 | 1.02e+00 | 1.02e+00 | 8.09e-01 |
| 40 | 4.57e-01 | 9.31e-01 | 7.90e-01 | 6.43e-01 |
| 50 | 1.81e-01 | 7.69e-01 | 6.64e-01 | 3.33e-01 |
| 60 | 1.52e-02 | 6.15e-01 | 4.44e-01 | 1.41e-02 |
| 70 | 2.90e-04 | 3.87e-01 | 1.99e-01 | 2.12e-03 |
| 80 | 1.70e-06 | 1.71e-01 | 5.52e-02 | 1.91e-04 |
| 90 | 2.99e-08 | 3.28e-02 | 6.27e-03 | 2.97e-06 |
| 100 | 4.07e-09 | 6.07e-03 | 1.09e-03 | 3.39e-07 |
| 110 | 5.07e-10 | 5.87e-04 | 6.98e-05 | 4.82e-09 |

### 2. $24 \times 24$ 白噪声同精度 $\le 10^{-6}$ 达标汇总（搜索上限 $k \le 180$）

| 方法 | 达标列数 $k_{\text{hit}}$ | LU 次数 | setup+query (ms) | 物理能量误差 | $L^2$ 误差 | $\|Q^\top Q-I\|_F$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `polynomial` | 82 | 0 | 18.54 | 2.24e-07 | 2.55e-07 | 4.1e-15 |
| `aaa_rational` | 96 | 8 | 106.69 | 6.44e-07 | 6.43e-07 | 4.6e-15 |
| `conjugate_pair` | 128 | 6 | 78.04 | 3.22e-07 | 3.81e-07 | 5.6e-15 |
| `real_shift` | 134 | 6 | 78.80 | 4.72e-07 | 3.83e-07 | 5.9e-15 |

### 3. $48 \times 48$ 白噪声诊断（$\Delta\phi = 162.1\text{ rad}$，$\Delta\phi/\pi = 51.6$ 半周期/向量）

在 $k \le 220$ 的测试窗口内：

- `polynomial` 在 $k_{\text{hit}} = 190$ 处达到 $3.79 \times 10^{-7}$（耗时 $256.33\text{ ms}$，0 次 LU），$k=200$ 时降至 $4.39 \times 10^{-9}$。
- `aaa_rational` 在 $k = 200$ 时达到 $4.94 \times 10^{-4}$（耗时 $736.73\text{ ms}$，8 次 LU），显著优于 `conjugate_pair`（$4.06 \times 10^{-1}$）和 `real_shift`（$5.83 \times 10^{-1}$），但尚未在 $k \le 220$ 内突破 $10^{-6}$。

**算例 B 实事求是结论**：

- 白噪声激发了直至 $\lambda_{\max}$ 的全部高频模态，且物理能量范数 $\|A^{\alpha/2} u\|^2 = \sum \lambda_i^{1.5} c_i^2$ 对高频误差施加极强权重。因此，在超过 Nyquist 相位下界（$24\times 24$ 约 $b \cdot \Delta\phi/\pi \approx 37$ 列）之前，所有方法误差均停留在 $O(10^{-1})$ 以上。
- 越过相位下界后，`polynomial`（隐含无穷远极点，天然放大高频谱）以最少列数（82 列）和最低耗时（$18.54\text{ ms}$）夺冠；**波核驱动的 `aaa_rational` 明显优于 `real_shift` 和启发式 `conjugate_pair`**（$k=110$ 时误差 $4.82 \times 10^{-9}$ 对比 $5.87 \times 10^{-4}$ / $6.98 \times 10^{-5}$，精度领先 4–5 个数量级），但仍略逊于 `polynomial`。
- 这说明：**有理 Krylov 并非在所有源项上都无条件胜过 `polynomial`**——它适用于光滑/带限物理源（算例 A，尤其高条件数细网格），而在全谱白噪声源（算例 B）上，不含无穷远极点的纯有限极点有理基会衰减高频分量，反而不如多项式 Krylov 高效。

---

## 四、复现命令

```bash
cd 02_fractional-wave-bases
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 improved_algo.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 benchmark.py
```
