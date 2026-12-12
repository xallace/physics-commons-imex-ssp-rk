# Joint Strong-Stability-Preserving IMEX Runge–Kutta Methods (`IMEX-SSP`)

Companion benchmark, pure-standard-library 60-digit algebraic verifier (`check.py`), zero-tolerance exact rational certificate verifier (`certify_lower_bound.py`), and reference tableaux for the OpenRSI Physics Commons open problem:

> **Largest joint SSP coefficient $C_K^*(s, p)$ of third- and fourth-order $s$-stage IMEX Runge–Kutta methods with diagonally implicit (DIRK) implicit part at stiffness ratio $K = 1/10$**

## 1. Exact Algebraic Problem

Consider an additive ODE system $u'(t) = F(u) + G(u)$ where forward Euler satisfies contractivity in a convex functional $\|\cdot\|$ under independent step-size bounds
$$\|u + \Delta t\,F(u)\| \le \|u\| \quad (0 \le \Delta t \le \Delta t_{\mathrm{FE}}), \qquad \|u + \Delta t\,G(u)\| \le \|u\| \quad (0 \le \Delta t \le K\,\Delta t_{\mathrm{FE}}),$$
for a fixed stiffness ratio $K > 0$ (here $K = 1/10$, so $G$ is $10\times$ stiffer than $F$ under forward Euler).

An $s$-stage IMEX Runge–Kutta pair $(A, b; \tilde{A}, \tilde{b})$ consists of:
- an explicit tableau: strictly lower triangular $A \in \mathbb{R}^{s \times s}$ ($a_{ij} = 0$ for $j \ge i$) and $b \in \mathbb{R}^s$;
- a diagonally implicit (DIRK) tableau: lower triangular $\tilde{A} \in \mathbb{R}^{s \times s}$ ($\tilde{a}_{ij} = 0$ for $j > i$, allowing $\tilde{a}_{ii} \ge 0$) and $\tilde{b} \in \mathbb{R}^s$.

Form the $(s+1)\times(s+1)$ augmented matrices $S = \begin{pmatrix} A & \mathbf{0} \\ b^T & 0 \end{pmatrix}$ and $\tilde{S} = \begin{pmatrix} \tilde{A} & \mathbf{0} \\ \tilde{b}^T & 0 \end{pmatrix}$. Following Higueras (2006, 2009) and Conde, Gottlieb, Grant & Shadid (2017), the **joint SSP coefficient** at stiffness ratio $K > 0$ is
$$C_K(A, b; \tilde{A}, \tilde{b}) := \sup\Big\{r \ge 0 \;:\; G(r) := I + r S + \tfrac{r}{K}\tilde{S} \text{ invertible},\;\; G(r)^{-1}\mathbf{1} \ge 0,\;\; r\,G(r)^{-1} S \ge 0,\;\; \tfrac{r}{K}\,G(r)^{-1}\tilde{S} \ge 0\Big\}$$
(all inequalities entrywise). Every $0 \le r \le C_K$ expresses every internal stage and $u^{n+1}$ as a convex combination of forward Euler steps on $F$ (step $\Delta t / r$) and $G$ (step $\Delta t / (r/K)$), preserving $\|u^{(i)}\| \le \|u^n\|$ and $\|u^{n+1}\| \le \|u^n\|$ for all $0 \le \Delta t \le r\,\Delta t_{\mathrm{FE}}$.

**Order $p$:** Full classical coupled order $p$ requires ALL bicolored rooted-tree order conditions up to order $p$ (no artificial restriction $b = \tilde{b}$ or $c = \tilde{c}$):
- $p = 2$: **6** equations ($2 + 4$);
- $p = 3$: **20** equations ($2 + 4 + 14$);
- $p = 4$: **72** equations ($2 + 4 + 14 + 52$).

**Target optimum:**
$$C_K^*(s, p) := \sup\big\{C_K(A, b; \tilde{A}, \tilde{b}) : (A, b; \tilde{A}, \tilde{b}) \text{ is an } s\text{-stage DIRK-IMEX pair of coupled order } p\big\}.$$

## 2. Exact Structural Properties and Proved Upper Bounds

For any admissible $r > 0$ with $v = G(r)^{-1}\mathbf{1} \ge 0$, $P = r G(r)^{-1} S \ge 0$, $Q = \frac{r}{K} G(r)^{-1}\tilde{S} \ge 0$:

1. **Entrywise nonnegativity ($A, b, \tilde{A}, \tilde{b} \ge 0$ WLOG):** Since $G(r)^{-1} = I - P - Q$ is invertible and $P + Q \ge 0$ has $(P + Q)\mathbf{1} = \mathbf{1} - v \le \mathbf{1}$, Perron–Frobenius gives $\rho_{\mathrm{spec}}(P + Q) < 1$, so $G(r) = \sum_{k=0}^\infty (P + Q)^k \ge 0$, hence $r S = G(r) P \ge 0$ and $\frac{r}{K}\tilde{S} = G(r) Q \ge 0$.
2. **Higueras abscissa identity for $p \ge 3$:** Since $b, \tilde{b} \ge 0$, $\sum_i b_i (c_i - \tilde{c}_i)^2 = b^T c^2 - 2b^T(c\circ\tilde{c}) + b^T \tilde{c}^2 = \frac{1}{3} - \frac{2}{3} + \frac{1}{3} = 0$ (and similarly for $\tilde{b}$), so $c_i = \tilde{c}_i$ on every stage with $b_i > 0$ or $\tilde{b}_i > 0$. By contrast, $b \ne \tilde{b}$ is NOT forced — and at `IMEX-SSP-4-3-K01`, allowing $b \ne \tilde{b}$ strictly outperforms $b = \tilde{b}$ (`0.283670` vs. `0.280644`) via a rank-3 quadrature manifold where $[1, c, c^2, Ac, \tilde{A}c]$ has rank 3.
3. **Combined-operator DIRK upper bound (using Gottlieb et al., Nov 2026, `arXiv:2611.07981`):** Setting $\alpha = \frac{K}{1 + K}$ and $\hat{r} = r(1 + 1/K) = 11r$ (for $K = 1/10$), the convex combination $(\hat{A}, \hat{b}) = (\alpha A + (1-\alpha)\tilde{A},\; \alpha b + (1-\alpha)\tilde{b})$ is an $s$-stage order-$p$ DIRK method satisfying $(I + \hat{r}\hat{S})^{-1}\mathbf{1} = v \ge 0$ and $\hat{r}(I + \hat{r}\hat{S})^{-1}\hat{S} = P + Q \ge 0$, so $C(\hat{A}, \hat{b}) \ge \hat{r} = (1 + 1/K) r$. Applying the Lean-4-verified implicit SSP bounds of Gottlieb, Grant, Horesh, Lóczi, Shinnar & Trager (2026, `arXiv:2611.07981`) gives:
   - $p \ge 2$: $C_K^*(s, 2) \le \frac{2s K}{1 + K}$ (giving $4/11 \approx 0.363636$ at $s = 2, K = 1/10$);
   - $p \ge 3$: $C_K^*(s, 3) \le \frac{K}{1 + K}(s - 1 + \sqrt{s^2 - 1})$ (giving $(3 + \sqrt{15})/11 \approx 0.624817$ at $s = 4, K = 1/10$);
   - $p \ge 4$ (DIRK / acyclic hierarchy $k = 3$): $C_K^*(s, 4) \le \frac{K}{1 + K}\,r_3(s)$, where $r_3(s)$ is the unique positive root of $(s+2)(r^2+2r)(r^4+12r^3+36r^2+24r) = (s+3)(r^3+6r^2+6r)^2$ (giving $r_3(5)/11 \approx 0.731609$ at $s = 5, K = 1/10$, where $r_3(5)$ solves $r^4 - 2r^3 - 36r^2 - 96r - 48 = 0$).

## 3. Benchmark Instances and Verified Results

| Instance | $(s, p, K)$ | Order eqs | Explicit fallback ($\tilde{A}=A$) | Restricted $b=\tilde{b}, c=\tilde{c}$ | **Record `C_pinned`** (`check.py`) | **Zero-tolerance `Fraction` lower bound** | **Proved analytical UB** | Benchmark diff. vs. UB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`IMEX-SSP-4-3-K01`** | $(4, 3, 1/10)$ | 20 | `0.181818` ($2/11$) | `0.280644` | **`0.283670`** (`record/record_4_3_K01.json`) | **`>= 283670/1000000`** (`certify_lower_bound.py`) | **`0.624817`** ($(3+\sqrt{15})/11$) | `54.60%` below UB |
| **`IMEX-SSP-5-4-K01`** | $(5, 4, 1/10)$ | 72 | `0.137107` | **`0.200086`** | **`0.200086`** (`record/record_5_4_K01.json`) | *(60-digit numerical benchmark, res. `5.2e-59`)* | **`0.731609`** ($r_3(5)/11$) | `72.65%` below UB |
| `IMEX-SSP-2-2-K01` *(control)* | $(2, 2, 1/10)$ | 6 | `0.090909` ($1/11$) | `0.132391` | **`0.219473`** (`baseline/control_2_2_free.json`) | **`>= 219473/1000000`** (`certify_lower_bound.py`) | **`0.363636`** ($4/11$) | `39.64%` below UB |

Both open records reproduce the published 4-digit Table 4 benchmarks of Conde, Gottlieb, Grant & Shadid (2017, `arXiv:1702.04621`: `0.2837` for $s=4, p=3$ and `0.2001` for $s=5, p=4$ at $1/K = 10$) to full 60-digit precision (`max_order_residual <= 5.2e-59`). Note that the last column reports benchmark differences $(1 - C_{\mathrm{pinned}} / C_{\mathrm{UB}})\times 100\%$: the true optimal values $C_{1/10}^*(4, 3)$ and $C_{1/10}^*(5, 4)$ are open (Conde et al. 2017 explicitly noted their methods are optimized rather than proved optimal), and closing the bracket from below or above is the task.

## 4. Reproduction Commands (Python 3 Standard Library Only)

```bash
# Built-in self-test (< 0.1 s, zero third-party dependencies)
python3 -I check.py --selftest

# Zero-float, zero-tolerance exact Fraction lower-bound and upper-bound certification
python3 -I certify_lower_bound.py

# Full deterministic unittest suite (8 tests, ~0.3 s)
python3 -I -m unittest discover -s tests -v

# Check a single submission (prints single-line JSON verdict last)
python3 -I check.py record/record_4_3_K01.json
python3 -I check.py record/record_5_4_K01.json

# Reproduce full comparison table and refresh pinned verdicts
python3 -I compare.py

# Optional: rerun multistart optimizer (requires numpy + scipy)
python3 search/optimize_imex_ssp.py
```

## 5. References

- Kraaijevanger, J. F. B. M. (1991). *Contractivity of Runge–Kutta methods*. BIT Numerical Mathematics 31(3), 482–528. `https://doi.org/10.1007/BF01933264`
- Spiteri, R. J. & Ruuth, S. J. (2002). *A new class of optimal high-order strong-stability-preserving time discretization methods*. SIAM J. Numer. Anal. 40(2), 469–491. `https://doi.org/10.1137/S0036142901389025`
- Pareschi, L. & Russo, G. (2005). *Implicit–Explicit Runge–Kutta schemes and applications to hyperbolic systems with relaxation*. J. Sci. Comput. 25, 129–155. `https://doi.org/10.1007/s10915-004-4636-4` (`arXiv:1009.2757`)
- Higueras, I. (2006). *Strong stability for additive Runge–Kutta methods*. SIAM J. Numer. Anal. 44(4), 1735–1758. `https://doi.org/10.1137/040612968`
- Ferracina, L. & Spijker, M. N. (2008). *Strong stability of singly-diagonally-implicit Runge–Kutta methods*. Appl. Numer. Math. 58(11), 1675–1686. `https://doi.org/10.1016/j.apnum.2007.10.004`
- Higueras, I. (2009). *Characterizing strong stability preserving additive Runge–Kutta methods*. J. Sci. Comput. 39(1), 115–128. `https://doi.org/10.1007/s10915-008-9252-2`
- Ketcheson, D. I., Macdonald, C. B. & Gottlieb, S. (2009). *Optimal implicit strong stability preserving Runge–Kutta methods*. Appl. Numer. Math. 59(2), 373–392. `https://doi.org/10.1016/j.apnum.2008.03.034`
- Gottlieb, S., Ketcheson, D. I. & Shu, C.-W. (2011). *Strong Stability Preserving Runge–Kutta and Multistep Time Discretizations*. World Scientific. ISBN 978-981-4289-26-9.
- Higueras, I., Happenhofer, N., Koch, O. & Kupka, F. (2014). *Optimized strong stability preserving IMEX Runge–Kutta methods*. J. Comput. Appl. Math. 272, 116–140. `https://doi.org/10.1016/j.cam.2014.05.011`
- Conde, S., Gottlieb, S., Grant, Z. J. & Shadid, J. N. (2017). *Implicit and Implicit-Explicit Strong Stability Preserving Runge–Kutta Methods with High Linear Order*. J. Sci. Comput. 73(2–3), 667–690. `https://doi.org/10.1007/s10915-017-0560-2` (`arXiv:1702.04621`; companion repo `SSPmethods/imexLNL`)
- Gottlieb, S., Grant, Z., Horesh, L., Lóczi, L., Shinnar, A. & Trager, B. (2026). *A stability order barrier and SSP bound for Runge–Kutta methods with non-negative coefficients: AI-assisted proofs*. `arXiv:2611.07981`
