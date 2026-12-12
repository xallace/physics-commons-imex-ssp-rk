#!/usr/bin/env python3
"""check.py: exact high-precision algebraic verifier for joint Strong Stability Preserving
Implicit-Explicit Runge-Kutta (IMEX-SSP-RK) pairs (A, b; At, bt).

Exact algebraic problem (Higueras 2006, 2009; Conde-Gottlieb-Grant-Shadid 2017):
  An s-stage IMEX Runge-Kutta pair consists of:
    - explicit tableau: strictly lower triangular A in R^{s x s} (a_ij = 0 for j >= i), b in R^s,
    - diagonally implicit (DIRK) tableau: lower triangular At in R^{s x s} (at_ij = 0 for j > i), bt in R^s.
  Form the (s+1) x (s+1) augmented matrices
      S  = [[A, 0], [b^T, 0]],     St = [[At, 0], [bt^T, 0]].
  At stiffness ratio K > 0 (Delta t_FE^G = K * Delta t_FE^F), the joint SSP coefficient is
      C_K(A, b; At, bt) = sup { r >= 0 : G(r) = I + r S + (r/K) St invertible,
                                         G(r)^{-1} 1 >= 0,
                                         r G(r)^{-1} S >= 0,
                                         (r/K) G(r)^{-1} St >= 0 }
  (all inequalities entrywise). Every pair with C_K > 0 necessarily satisfies A, b, At, bt >= 0
  entrywise (proved via G = (I - P - Q)^{-1} = sum_{k>=0} (P + Q)^k >= 0).

  Order p requires ALL classical coupled bicolored rooted-tree order conditions up to order p
  (with NO artificial restriction b = bt or c = ct):
    p = 2:  6 equations (2 + 4),
    p = 3: 20 equations (2 + 4 + 14),
    p = 4: 72 equations (2 + 4 + 14 + 52).

Pinned numerical benchmark score (NOT an exact-order proof):
  check.py uses Python 3 standard library only (50-digit Decimal arithmetic):
    - Parses exact integers, decimal strings, JSON numbers, or rational strings "p/q".
    - Rejects any tableau whose max coupled order-p residual exceeds TOL_ORDER = 1e-12.
    - Runs 90 bisection steps on [0, r_upper_bound] in 50-digit arithmetic, accepting r when
      all Kraaijevanger-Higueras entries are >= -TOL_SSP = -1e-30.
    - Reports C_pinned = floor_6(r_50digit) (conservative 6-decimal floor, ROUND_FLOOR).

Usage:
  python3 -I check.py <submission.json> [--quiet]
  python3 -I check.py --selftest
Prints a single-line JSON verdict as the final line of stdout.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, getcontext
from fractions import Fraction

# Use 60 working digits (> 50 required) so 50-digit bisection has comfortable guard digits
WORK_PREC = 60
getcontext().prec = WORK_PREC

SCHEMA_VERSION = "imex-ssp-v1"
MAX_BYTES = 2 * 2 ** 20
TOL_ORDER = Decimal("1e-12")
TOL_SSP = Decimal("1e-30")
BISECT_STEPS = 90

# Pinned instances (record_C and record_cutoff updated once benchmark records are finalized)
INSTANCES = {
    "IMEX-SSP-4-3-K01": {
        "id": "IMEX-SSP-4-3-K01",
        "s": 4,
        "p": 3,
        "K_str": "1/10",
        "K": Decimal("0.1"),
        "control": False,
        "upper_bound_exact_desc": "(3 + sqrt(15)) / 11",
        "upper_bound_num": Decimal("0.6248166678370378986526604908"),
        "record_C": "0.283670",
        "record_cutoff": "0.283671",
    },
    "IMEX-SSP-5-4-K01": {
        "id": "IMEX-SSP-5-4-K01",
        "s": 5,
        "p": 4,
        "K_str": "1/10",
        "K": Decimal("0.1"),
        "control": False,
        "upper_bound_exact_desc": "r_3(5) / 11, positive root of r^4 - 2r^3 - 36r^2 - 96r - 48 = 0",
        "upper_bound_num": Decimal("0.7316087125946411755657987607"),
        "record_C": "0.200086",
        "record_cutoff": "0.200087",
    },
    "IMEX-SSP-2-2-K01": {
        "id": "IMEX-SSP-2-2-K01",
        "s": 2,
        "p": 2,
        "K_str": "1/10",
        "K": Decimal("0.1"),
        "control": True,
        "upper_bound_exact_desc": "4 / 11",
        "upper_bound_num": Decimal(4) / Decimal(11),
        "record_C": "0.219473",
        "record_cutoff": None,
    },
}

ALLOWED_TOP_KEYS = {"schema_version", "instance", "A", "b", "At", "bt", "comment"}
_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_RAT_RE = re.compile(r"^[+-]?\d+/[+-]?\d+$")


class Invalid(Exception):
    pass


def parse_decimal(val, label: str) -> Decimal:
    """Losslessly parse a JSON number, decimal string, or rational string 'p/q' into Decimal."""
    if isinstance(val, bool):
        raise Invalid(f"{label}: boolean not allowed")
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            raise Invalid(f"{label}: non-finite float")
        return Decimal(repr(val))
    if isinstance(val, str):
        s = val.strip()
        if _RAT_RE.match(s):
            num_s, den_s = s.split("/", 1)
            den = int(den_s)
            if den == 0:
                raise Invalid(f"{label}: zero denominator in '{val}'")
            return Decimal(int(num_s)) / Decimal(den)
        if _NUM_RE.match(s):
            try:
                d = Decimal(s)
            except InvalidOperation as ex:
                raise Invalid(f"{label}: invalid decimal '{val}': {ex}")
            if not d.is_finite():
                raise Invalid(f"{label}: non-finite decimal '{val}'")
            return d
        raise Invalid(f"{label}: invalid numeric string '{val}'")
    raise Invalid(f"{label}: expected number or numeric/rational string")


def _check_matrix(raw, s: int, name: str, strictly_lower: bool) -> list[list[Decimal]]:
    if not isinstance(raw, list) or len(raw) != s:
        raise Invalid(f"'{name}' must be a {s}x{s} matrix")
    M: list[list[Decimal]] = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != s:
            raise Invalid(f"'{name}[{i}]' must have length {s}")
        r_dec: list[Decimal] = []
        for j, entry in enumerate(row):
            d = parse_decimal(entry, f"{name}[{i}][{j}]")
            if strictly_lower and j >= i:
                if d != 0:
                    raise Invalid(f"'{name}[{i}][{j}]' must be 0 (strictly lower triangular)")
            elif not strictly_lower and j > i:
                if d != 0:
                    raise Invalid(f"'{name}[{i}][{j}]' must be 0 (lower triangular DIRK)")
            if d < 0:
                raise Invalid(f"'{name}[{i}][{j}]' = {d} < 0 (entrywise nonnegativity required for C_K > 0)")
            r_dec.append(d)
        M.append(r_dec)
    return M


def _check_vector(raw, s: int, name: str) -> list[Decimal]:
    if not isinstance(raw, list) or len(raw) != s:
        raise Invalid(f"'{name}' must be a vector of length {s}")
    out: list[Decimal] = []
    for i, entry in enumerate(raw):
        d = parse_decimal(entry, f"{name}[{i}]")
        if d < 0:
            raise Invalid(f"'{name}[{i}]' = {d} < 0 (entrywise nonnegativity required for C_K > 0)")
        out.append(d)
    return out


# ---------------------------------------------------------------- exact Decimal linear algebra
def _matvec(M: list[list[Decimal]], v: list[Decimal]) -> list[Decimal]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in M]


def _dot(u: list[Decimal], v: list[Decimal]) -> Decimal:
    return sum((u[i] * v[i] for i in range(len(u))), Decimal(0))


def _hadamard(u: list[Decimal], v: list[Decimal]) -> list[Decimal]:
    return [u[i] * v[i] for i in range(len(u))]


def coupled_order_residuals(
    A: list[list[Decimal]],
    b: list[Decimal],
    At: list[list[Decimal]],
    bt: list[Decimal],
    p: int,
) -> list[tuple[str, Decimal]]:
    """Evaluate ALL classical coupled bicolored rooted-tree order conditions up to order p.

    Counts:
      p = 2:  6 equations (2 order-1 + 4 order-2)
      p = 3: 20 equations (6 + 8 tall + 6 bushy)
      p = 4: 72 equations (20 + 16 tall + 8 bushy + 12 Y-trees + 16 fork-at-root)
    """
    s = len(b)
    one = [Decimal(1)] * s
    c = _matvec(A, one)
    ct = _matvec(At, one)
    bs = [("b", b), ("bt", bt)]
    As = [("A", A), ("At", At)]
    cs = [("c", c), ("ct", ct)]

    half = Decimal(1) / Decimal(2)
    third = Decimal(1) / Decimal(3)
    sixth = Decimal(1) / Decimal(6)
    quarter = Decimal(1) / Decimal(4)
    eighth = Decimal(1) / Decimal(8)
    twelfth = Decimal(1) / Decimal(12)
    twentyfourth = Decimal(1) / Decimal(24)

    res: list[tuple[str, Decimal]] = []

    # Order 1 (2 equations)
    for bname, bv in bs:
        res.append((f"{bname}^T 1 = 1", _dot(bv, one) - Decimal(1)))

    # Order 2 (4 equations)
    if p >= 2:
        for bname, bv in bs:
            for cname, cv in cs:
                res.append((f"{bname}^T {cname} = 1/2", _dot(bv, cv) - half))

    # Order 3 (14 equations: 8 tall + 6 bushy)
    if p >= 3:
        for bname, bv in bs:
            for Aname, Am in As:
                for cname, cv in cs:
                    res.append((f"{bname}^T {Aname} {cname} = 1/6", _dot(bv, _matvec(Am, cv)) - sixth))
        pairs = [("c^2", _hadamard(c, c)), ("c*ct", _hadamard(c, ct)), ("ct^2", _hadamard(ct, ct))]
        for bname, bv in bs:
            for pname, pv in pairs:
                res.append((f"{bname}^T ({pname}) = 1/3", _dot(bv, pv) - third))

    # Order 4 (52 equations: 16 tall + 8 bushy + 12 Y-trees + 16 fork-at-root)
    if p >= 4:
        # 16 tall chains: b1^T A1 A2 c1 = 1/24
        for bname, bv in bs:
            for A1n, A1 in As:
                for A2n, A2 in As:
                    for cname, cv in cs:
                        v = _matvec(A1, _matvec(A2, cv))
                        res.append((f"{bname}^T {A1n} {A2n} {cname} = 1/24", _dot(bv, v) - twentyfourth))
        # 8 bushy stars: b1^T (c^k * ct^{3-k}) = 1/4
        c2 = _hadamard(c, c)
        cct = _hadamard(c, ct)
        ct2 = _hadamard(ct, ct)
        triples = [
            ("c^3", _hadamard(c2, c)),
            ("c^2*ct", _hadamard(c2, ct)),
            ("c*ct^2", _hadamard(c, ct2)),
            ("ct^3", _hadamard(ct2, ct)),
        ]
        for bname, bv in bs:
            for tname, tv in triples:
                res.append((f"{bname}^T ({tname}) = 1/4", _dot(bv, tv) - quarter))
        # 12 Y-trees: b1^T A1 (c^k * ct^{2-k}) = 1/12
        pairs = [("c^2", c2), ("c*ct", cct), ("ct^2", ct2)]
        for bname, bv in bs:
            for A1n, A1 in As:
                for pname, pv in pairs:
                    res.append((f"{bname}^T {A1n} ({pname}) = 1/12", _dot(bv, _matvec(A1, pv)) - twelfth))
        # 16 fork-at-root: b1^T (c1 * (A1 c2)) = 1/8
        for bname, bv in bs:
            for c1n, c1 in cs:
                for A1n, A1 in As:
                    for c2n, c2v in cs:
                        v = _hadamard(c1, _matvec(A1, c2v))
                        res.append((f"{bname}^T ({c1n} * {A1n} {c2n}) = 1/8", _dot(bv, v) - eighth))

    return res


def joint_ssp_min_margin(
    A: list[list[Decimal]],
    b: list[Decimal],
    At: list[list[Decimal]],
    bt: list[Decimal],
    K: Decimal,
    r: Decimal,
) -> Decimal:
    """Exact lower-triangular forward-substitution evaluation of the minimum entry across
    G(r)^{-1} 1, r G(r)^{-1} S, and (r/K) G(r)^{-1} St, where G(r) = I + r S + (r/K) St.

    Since A is strictly lower triangular and At is lower triangular with At >= 0, G(r) is lower
    triangular with diagonal entries 1 + (r/K)*At[i][i] >= 1 (for i < s) and 1 (for i = s),
    so G(r) is strictly invertible for every r >= 0.
    """
    s = len(b)
    n = s + 1
    rt = r / K

    # Build lower triangular G = I + r S + rt St, and scaled RHS matrices r*S, rt*St
    G = [[Decimal(0)] * n for _ in range(n)]
    rS = [[Decimal(0)] * n for _ in range(n)]
    rtSt = [[Decimal(0)] * n for _ in range(n)]
    for i in range(s):
        G[i][i] = Decimal(1) + rt * At[i][i]
        rtSt[i][i] = rt * At[i][i]
        for j in range(i):
            rS[i][j] = r * A[i][j]
            rtSt[i][j] = rt * At[i][j]
            G[i][j] = rS[i][j] + rtSt[i][j]
    G[s][s] = Decimal(1)
    for j in range(s):
        rS[s][j] = r * b[j]
        rtSt[s][j] = rt * bt[j]
        G[s][j] = rS[s][j] + rtSt[s][j]

    # Solve G * X = RHS by exact forward substitution (row by row)
    def solve_col(rhs: list[Decimal]) -> list[Decimal]:
        x = [Decimal(0)] * n
        for i in range(n):
            acc = rhs[i]
            row = G[i]
            for j in range(i):
                acc -= row[j] * x[j]
            x[i] = acc / row[i]
        return x

    # 1. v = G^{-1} 1
    v = solve_col([Decimal(1)] * n)
    min_val = min(v)

    # 2. Columns j = 0..s-1 of P = G^{-1} (r S) and Q = G^{-1} (rt St) (col s is identically 0)
    for j in range(s):
        col_p = solve_col([rS[i][j] for i in range(n)])
        # Entries above diagonal (i <= j) are identically 0 for strictly lower S
        for i in range(j + 1, n):
            if col_p[i] < min_val:
                min_val = col_p[i]
        col_q = solve_col([rtSt[i][j] for i in range(n)])
        # Entries above diagonal (i < j) are identically 0 for lower St
        for i in range(j, n):
            if col_q[i] < min_val:
                min_val = col_q[i]

    return min_val


def pin_lower(x: Decimal) -> str:
    return str(x.quantize(Decimal("0.000001"), rounding=ROUND_FLOOR))


def load_submission(path: str) -> tuple[dict, str]:
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) > MAX_BYTES:
        raise Invalid(f"file larger than {MAX_BYTES} bytes")
    sha256 = hashlib.sha256(raw).hexdigest()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    def bad_const(name):
        raise Invalid(f"non-finite JSON constant '{name}'")

    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=bad_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise Invalid(f"invalid UTF-8 JSON: {ex}")
    if not isinstance(data, dict):
        raise Invalid("top level must be a JSON object")
    extra = set(data) - ALLOWED_TOP_KEYS
    if extra:
        raise Invalid(f"unknown top-level keys {sorted(extra)}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise Invalid(f"schema_version must be '{SCHEMA_VERSION}'")
    inst_id = data.get("instance")
    if inst_id not in INSTANCES:
        raise Invalid(f"unknown instance '{inst_id}'; expected one of {sorted(INSTANCES)}")
    if "comment" in data:
        if not isinstance(data["comment"], str) or len(data["comment"]) > 2000:
            raise Invalid("'comment' must be a string of at most 2000 characters")
    inst = INSTANCES[inst_id]
    s = inst["s"]
    for req in ("A", "b", "At", "bt"):
        if req not in data:
            raise Invalid(f"missing required key '{req}'")
    A = _check_matrix(data["A"], s, "A", strictly_lower=True)
    b = _check_vector(data["b"], s, "b")
    At = _check_matrix(data["At"], s, "At", strictly_lower=False)
    bt = _check_vector(data["bt"], s, "bt")
    return {"instance": inst_id, "A": A, "b": b, "At": At, "bt": bt}, sha256


def evaluate_tableau(inst: dict, A, b, At, bt) -> dict:
    t0 = time.time()
    p = inst["p"]
    K = inst["K"]
    res_list = coupled_order_residuals(A, b, At, bt, p)
    max_res = Decimal(0)
    worst_eq = ""
    for name, val in res_list:
        av = abs(val)
        if av > max_res:
            max_res = av
            worst_eq = name
    if max_res > TOL_ORDER:
        raise Invalid(f"order-{p} residual {max_res:.3e} exceeds TOL_ORDER={TOL_ORDER} (worst: {worst_eq})")

    # Bisection on [0, upper_bound_num] in 60-digit Decimal arithmetic (90 steps -> < 1e-27 width)
    lo = Decimal(0)
    hi = inst["upper_bound_num"] + Decimal("0.01")
    for _ in range(BISECT_STEPS):
        mid = (lo + hi) / Decimal(2)
        if joint_ssp_min_margin(A, b, At, bt, K, mid) >= -TOL_SSP:
            lo = mid
        else:
            hi = mid

    margin_at_lo = joint_ssp_min_margin(A, b, At, bt, K, lo)
    c_pinned_str = pin_lower(lo)
    rec = inst["record_C"]
    cut = inst["record_cutoff"]
    new_rec = None if (cut is None or inst["control"]) else (Decimal(c_pinned_str) >= Decimal(cut))

    return {
        "instance": inst["id"],
        "s": inst["s"],
        "p": p,
        "K": inst["K_str"],
        "control_instance": inst["control"],
        "n_order_conditions": len(res_list),
        "max_order_residual": f"{max_res:.3e}",
        "worst_order_condition": worst_eq,
        "C_50digit": f"{lo:.16f}",
        "C_eff": f"{lo / Decimal(inst['s']):.10f}",
        "C_pinned": c_pinned_str,
        "min_ssp_margin_at_C": f"{margin_at_lo:.3e}",
        "upper_bound_exact": inst["upper_bound_exact_desc"],
        "upper_bound_num": f"{inst['upper_bound_num']:.6f}",
        "record_C": rec,
        "record_cutoff": cut,
        "new_record": new_rec,
        "seconds": round(time.time() - t0, 3),
    }


def run_selftest() -> int:
    # 1. Exact rational explicit fallback: At = A = SSPRK(4,3) (C_exp = 2) at K = 1/10 => C_K = 2/11 = 0.181818...
    A43 = [
        [Decimal(0), Decimal(0), Decimal(0), Decimal(0)],
        [Decimal(1) / Decimal(2), Decimal(0), Decimal(0), Decimal(0)],
        [Decimal(1) / Decimal(2), Decimal(1) / Decimal(2), Decimal(0), Decimal(0)],
        [Decimal(1) / Decimal(6), Decimal(1) / Decimal(6), Decimal(1) / Decimal(6), Decimal(0)],
    ]
    b43 = [Decimal(1) / Decimal(6), Decimal(1) / Decimal(6), Decimal(1) / Decimal(6), Decimal(1) / Decimal(2)]
    ev = evaluate_tableau(INSTANCES["IMEX-SSP-4-3-K01"], A43, b43, A43, b43)
    assert ev["n_order_conditions"] == 20
    assert Decimal(ev["max_order_residual"]) < Decimal("1e-55")
    assert ev["C_pinned"] == "0.181818", f"Expected 0.181818, got {ev['C_pinned']}"
    assert abs(Decimal(ev["C_50digit"]) - Decimal(2) / Decimal(11)) < Decimal("1e-15")

    # 2. Check exact order-condition counts: p=2 -> 6, p=3 -> 20, p=4 -> 72
    A2 = [[Decimal(0), Decimal(0)], [Decimal(1), Decimal(0)]]
    b2 = [Decimal("0.5"), Decimal("0.5")]
    assert len(coupled_order_residuals(A2, b2, A2, b2, 2)) == 6
    A5 = [[Decimal(0)] * 5 for _ in range(5)]
    b5 = [Decimal(0)] * 5
    assert len(coupled_order_residuals(A5, b5, A5, b5, 4)) == 72

    # 3. Verify exact analytical upper bound roots in high precision:
    #    s=4, p=3: (3 + sqrt(15))/11; s=5, p=4: r_3(5)/11
    ub43 = (Decimal(3) + Decimal(15).sqrt()) / Decimal(11)
    assert abs(ub43 - INSTANCES["IMEX-SSP-4-3-K01"]["upper_bound_num"]) < Decimal("1e-18")
    r5 = INSTANCES["IMEX-SSP-5-4-K01"]["upper_bound_num"] * Decimal(11)
    poly5 = r5 ** 4 - 2 * r5 ** 3 - 36 * r5 ** 2 - 96 * r5 - 48
    assert abs(poly5) < Decimal("1e-14"), f"r3(5) quartic residual: {poly5}"

    print(json.dumps({"selftest": "PASS", "fallback_4_3_C_pinned": ev["C_pinned"], "order_counts": [6, 20, 72]}))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    if argv[1] == "--selftest":
        return run_selftest()
    quiet = "--quiet" in argv
    verdict: dict = {"valid": False}
    try:
        sub, sha256 = load_submission(argv[1])
        inst = INSTANCES[sub["instance"]]
        res = evaluate_tableau(inst, sub["A"], sub["b"], sub["At"], sub["bt"])
        verdict.update(valid=True, submission_sha256=sha256, **res)
        if not quiet:
            print(
                f"[{res['instance']}] C_pinned={res['C_pinned']} (C_50={res['C_50digit']}, "
                f"max_order_res={res['max_order_residual']}, ub={res['upper_bound_num']}, {res['seconds']}s)"
            )
    except Invalid as ex:
        verdict["reason"] = str(ex)
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
