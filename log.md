# Work Log — Joint IMEX-SSP Runge–Kutta Benchmark (`IMEX-SSP`)

## 1. Overlap & Literature Audit (2026-12-12)

- Checked `OpenRSI-Foundation/physics-commons` (`problems/index.json`: 2,000 entries; GitHub issues #1–#621; GitHub code search):
  - Zero `IMEX`, zero `DIRK`, zero additive Runge–Kutta problems exist.
  - Only purely explicit `SSPRK(17,4)` (`#290` / `PC-90013`) is listed.
- Primary sources read directly (LaTeX sources and companion code inspected):
  - **Conde, Gottlieb, Grant & Shadid (2017)** (`arXiv:1702.04621`, `LinearImplicitRK.tex`, plus `SSPmethods/imexLNL` scripts `imex_ssp_op.m`, `ssp_cond_imex.m`, `unpack_imex.m`, `p3_nonlinear_couple.m`, `p4_nonlinear_couple.m`): Table 4 reports optimized joint IMEX-SSP coefficients at $1/K = 10$ ($K = 1/10$): `0.2837` for $(s=4, p=3)$ and `0.2001` for $(s=5, p=4)$, explicitly noting that convergence difficulties prevented claiming global optimality.
  - **Gottlieb, Grant, Horesh, Lóczi, Shinnar & Trager (Nov 2026)** (`arXiv:2611.07981`, `main_revised.tex`): Lean-4-verified proofs of $C(\tilde{A},\tilde{b}) \le 2s$ for $p \ge 2$, $C(\tilde{A},\tilde{b}) \le s - 1 + \sqrt{s^2 - 1}$ for $p \ge 3$, the acyclic phase-type moment hierarchy $(s+k-1)m_{k-1}m_{k+1} \ge (s+k)m_k^2$ for all $k \ge 1$ on triangular (DIRK) matrices (giving $r_3(5) \approx 8.047696$ at $s = 5, p = 4$), and impossibility of algebraic stability for $p \ge 3$ with $A, b \ge 0$ (plus noting an open conjecture against 3rd-order nonnegative A-stability).
  - **Pareschi & Russo (2005)** (`arXiv:1009.2757`, `imexrk-brown1.tex`): L-stable IMEX-SSP schemes (explicit SSP + signed L-stable SDIRK).

## 2. Formulation Audit & Dead-End Elimination

- **Dead-end 1 (Joint SSP + L-stability at $p \ge 3$):** Combining joint implicit SSP ($\tilde{r} > 0 \implies \tilde{A}, \tilde{b} \ge 0$) with A-/L-stability at $p \ge 3$ conflicts with the algebraic-stability barrier proved in `arXiv:2611.07981` and the conjectured non-existence of 3rd-order nonnegative A-stable RK methods. Excluded.
- **Dead-end 2 ($K = \infty$ explicit SSP + signed L-stable ESDIRK):** Numerical test on `s=5, p=4` showed a 5-stage L-stable ESDIRK ($\tilde{a}_{11} = 0$, signed $\tilde{A}$) pairs directly with the known purely explicit optimal `SSPRK(5,4)` ($C \approx 1.50818$, objective `2.56e-12`), collapsing the explicit-SSP optimization to the already-known purely explicit optimum. Excluded.
- **Selected formulation (`IMEX-SSP` at $K = 1/10$):** Joint nonlinear Kraaijevanger–Higueras SSP optimization over the full unrestricted $s$-stage DIRK-IMEX class of coupled classical order $p$, strictly exceeding the explicit fallback $\frac{K}{1+K}C^{*,\mathrm{exp}}_{s,p}$ by $+46\%$ to $+56\%$ and bounded rigorously above by our combined-operator DIRK reduction + `arXiv:2611.07981`.

## 3. Structural Findings & Exact Rational Certification

- **Higueras abscissa constraint for $p \ge 3$:** Because $b, \tilde{b} \ge 0$, $\sum_i b_i(c_i - \tilde{c}_i)^2 = 0$ forces $c_i = \tilde{c}_i$ on every stage with $b_i > 0$ or $\tilde{b}_i > 0$ (and $\tilde{a}_{11} = 0$ whenever $b_1 > 0$ or $\tilde{b}_1 > 0$). At $p = 2$, $c \ne \tilde{c}$ ($\tilde{a}_{11} > 0$) is allowed and strictly outperforms $c = \tilde{c}$ (`0.219473` vs `0.132391` / `0.1818` on `IMEX-SSP-2-2-K01`).
- **Rank-3 quadrature manifold at `IMEX-SSP-4-3-K01`:** Restricting to $b = \tilde{b}, c = \tilde{c}$ peaks at `0.2806446251` (`baseline/same_bc_4_3_K01.json`). Allowing $b \ne \tilde{b}$ with $c = \tilde{c}$ jumps to **`0.2836701380`** (`|b - bt| = 0.31164`, reproducing Conde et al. 2017 Table 4's `0.2837`). At this optimum, the $4 \times 5$ matrix $[1, c, c^2, Ac, \tilde{A}c]$ has exact rank 3 (4th singular value `6.96e-17`): $Ac = \alpha c + \beta c^2$ with $\beta = 1/(2 - 3c_2)$, $\alpha = -c_2 \beta$, and $\tilde{A}c = \tilde{\alpha} c + \tilde{\beta} c^2$ with $3\tilde{\alpha} + 2\tilde{\beta} = 1$.
- Exploiting this exact rank-3 structure in `certify_lower_bound.py` yields a **zero-float, zero-tolerance `fractions.Fraction` certificate** with literal `Fraction(0)` on all 20 coupled order-3 equations, proving $C_{1/10}^*(4, 3) \ge \frac{283670}{1000000}$ (and $C_{1/10}^*(2, 2) \ge \frac{219473}{1000000}$ on all 6 order-2 equations).
- For `IMEX-SSP-5-4-K01`, canonical $(P, Q)$ multistart optimization + 75-digit `Decimal` Gauss–Newton polishing yields **`C_pinned = 0.200086`** (`C_50 = 0.2000866057593167`, max order-4 residual `5.2e-59` across all 72 bicolored-tree equations, reproducing Conde et al. 2017 Table 4's `0.2001`). Free $b \ne \tilde{b}$ warm-started perturbations did not improve on `0.2000866`.

## 4. Final Verification Summary

- `python3 -I check.py --selftest`: `PASS` (Python 3.12 & 3.13, `< 0.1 s`, zero third-party deps).
- `python3 -I certify_lower_bound.py`: `CERTIFIED_ZERO_TOLERANCE` (zero floats, AST-verified).
- `python3 -I -m unittest discover -s tests -v`: `8/8 PASS` in `~0.3 s` on Python 3.12 & 3.13, `0` warnings.
- `python3 -I compare.py`: all 7 baselines/records verified, `record/verdict_4_3_K01.json` and `record/verdict_5_4_K01.json` match live CLI output bit-identically.
