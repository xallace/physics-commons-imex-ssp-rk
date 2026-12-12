#!/usr/bin/env python3
"""tests/test_check.py: deterministic Python 3 standard-library test suite for
check.py and certify_lower_bound.py (zero external dependencies).

Run with: python3 -I -m unittest discover -s tests -v
      or: python3 -I tests/test_check.py
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import certify_lower_bound  # noqa: E402
import check  # noqa: E402


class TestImexSspChecker(unittest.TestCase):
    def test_01_order_condition_counts(self):
        for s, p, expected in [(2, 2, 6), (4, 3, 20), (5, 4, 72)]:
            Z = [[Decimal(0)] * s for _ in range(s)]
            z = [Decimal(0)] * s
            self.assertEqual(len(check.coupled_order_residuals(Z, z, Z, z, p)), expected)

    def test_02_exact_explicit_fallback_4_3(self):
        sub, _ = check.load_submission(str(ROOT / "baseline" / "explicit_fallback_4_3.json"))
        ev = check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])
        self.assertEqual(ev["C_pinned"], "0.181818")
        self.assertLess(abs(Decimal(ev["C_50digit"]) - Decimal(2) / Decimal(11)), Decimal("1e-15"))
        self.assertLess(Decimal(ev["max_order_residual"]), Decimal("1e-55"))

    def test_03_coupled_order_distinguished_from_uncoupled(self):
        """Two individually order-3 tableaux whose coupled trees fail must be rejected."""
        # Explicit SSPRK(4,3) (order 3) paired with a valid order-3 DIRK with different abscissas
        # that violates coupled order-2 condition b^T ct = 1/2
        A43 = [
            ["0", "0", "0", "0"],
            ["1/2", "0", "0", "0"],
            ["1/2", "1/2", "0", "0"],
            ["1/6", "1/6", "1/6", "0"],
        ]
        b43 = ["1/6", "1/6", "1/6", "1/2"]
        # Reordered / shifted explicit SSPRK(4,3) with stage 2 and 3 swapped in At? Simply use a different
        # valid order-3 method (e.g., SSPRK(3,3) padded at the start vs end -> different c vs ct!)
        At_bad = [
            ["0", "0", "0", "0"],
            ["0", "0", "0", "0"],
            ["0", "1", "0", "0"],
            ["0", "1/4", "1/4", "0"],
        ]
        bt_bad = ["0", "1/6", "1/6", "2/3"]
        obj = {
            "schema_version": check.SCHEMA_VERSION,
            "instance": "IMEX-SSP-4-3-K01",
            "A": A43, "b": b43, "At": At_bad, "bt": bt_bad,
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "uncoupled_only.json"
            p.write_text(json.dumps(obj), encoding="utf-8")
            sub, _ = check.load_submission(str(p))
            with self.assertRaises(check.Invalid):
                check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])

    def test_04_schema_and_structure_rejection(self):
        good = json.loads((ROOT / "baseline" / "explicit_fallback_4_3.json").read_text(encoding="utf-8"))
        bad_cases = []

        # Wrong schema_version
        c1 = dict(good, schema_version="wrong")
        bad_cases.append(c1)

        # Unknown instance
        c2 = dict(good, instance="IMEX-SSP-99-9-K01")
        bad_cases.append(c2)

        # Non-strictly-lower A (nonzero diagonal)
        c3 = json.loads(json.dumps(good))
        c3["A"][0][0] = "0.1"
        bad_cases.append(c3)

        # Non-lower-triangular At (nonzero upper entry)
        c4 = json.loads(json.dumps(good))
        c4["At"][0][1] = "0.1"
        bad_cases.append(c4)

        # Negative entry in At
        c5 = json.loads(json.dumps(good))
        c5["At"][1][0] = "-0.1"
        bad_cases.append(c5)

        # Unknown top-level key
        c6 = dict(good, extra=123)
        bad_cases.append(c6)

        # Zero denominator rational
        c7 = json.loads(json.dumps(good))
        c7["b"][0] = "1/0"
        bad_cases.append(c7)

        with tempfile.TemporaryDirectory() as td:
            for idx, obj in enumerate(bad_cases):
                p = Path(td) / f"bad_{idx}.json"
                p.write_text(json.dumps(obj), encoding="utf-8")
                with self.assertRaises(check.Invalid, msg=f"Bad case {idx} accepted"):
                    check.load_submission(str(p))

    def test_05_order_tolerance_boundary(self):
        """Perturb a weight by 2e-12 (> TOL_ORDER=1e-12) -> rejected; by 1e-13 -> accepted."""
        good = json.loads((ROOT / "baseline" / "explicit_fallback_4_3.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            c_fail = json.loads(json.dumps(good))
            c_fail["b"][0] = str(Decimal(1) / Decimal(6) + Decimal("2e-12"))
            p_fail = Path(td) / "fail.json"
            p_fail.write_text(json.dumps(c_fail), encoding="utf-8")
            sub, _ = check.load_submission(str(p_fail))
            with self.assertRaises(check.Invalid):
                check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])

            c_ok = json.loads(json.dumps(good))
            c_ok["b"][0] = str(Decimal(1) / Decimal(6) + Decimal("1e-13"))
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps(c_ok), encoding="utf-8")
            sub2, _ = check.load_submission(str(p_ok))
            ev = check.evaluate_tableau(check.INSTANCES[sub2["instance"]], sub2["A"], sub2["b"], sub2["At"], sub2["bt"])
            self.assertEqual(ev["C_pinned"], "0.181818")

    def test_06_hierarchy_and_cli_verdict_replay(self):
        # Monotonic hierarchy for 4-3: explicit_fallback < same_bc < record < UB
        p_fb43 = ROOT / "baseline" / "explicit_fallback_4_3.json"
        p_bc43 = ROOT / "baseline" / "same_bc_4_3_K01.json"
        p_rec43 = ROOT / "record" / "record_4_3_K01.json"
        vals43 = []
        for p in (p_fb43, p_bc43, p_rec43):
            sub, _ = check.load_submission(str(p))
            ev = check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])
            vals43.append(Decimal(ev["C_pinned"]))
        self.assertLess(vals43[0], vals43[1])
        self.assertLess(vals43[1], vals43[2])
        self.assertLess(vals43[2], check.INSTANCES["IMEX-SSP-4-3-K01"]["upper_bound_num"])

        # Monotonic hierarchy for 5-4: explicit_fallback < record < UB
        p_fb54 = ROOT / "baseline" / "explicit_fallback_5_4.json"
        p_rec54 = ROOT / "record" / "record_5_4_K01.json"
        vals54 = []
        for p in (p_fb54, p_rec54):
            sub, _ = check.load_submission(str(p))
            ev = check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])
            vals54.append(Decimal(ev["C_pinned"]))
        self.assertLess(vals54[0], vals54[1])
        self.assertLess(vals54[1], check.INSTANCES["IMEX-SSP-5-4-K01"]["upper_bound_num"])

        # Control 2-2: same_bc < free (At[0,0]>0) < 4/11
        p_22s = ROOT / "baseline" / "control_2_2_same_bc.json"
        p_22f = ROOT / "baseline" / "control_2_2_free.json"
        vals22 = []
        for p in (p_22s, p_22f):
            sub, _ = check.load_submission(str(p))
            ev = check.evaluate_tableau(check.INSTANCES[sub["instance"]], sub["A"], sub["b"], sub["At"], sub["bt"])
            vals22.append(Decimal(ev["C_pinned"]))
        self.assertLess(vals22[0], vals22[1])
        self.assertLess(vals22[1], check.INSTANCES["IMEX-SSP-2-2-K01"]["upper_bound_num"])

        # Bit-identical CLI replay against pinned verdicts
        for rec_file, verd_file in [
            (p_rec43, ROOT / "record" / "verdict_4_3_K01.json"),
            (p_rec54, ROOT / "record" / "verdict_5_4_K01.json"),
        ]:
            saved = json.loads(verd_file.read_text(encoding="utf-8"))
            out = subprocess.check_output(
                [sys.executable, "-I", str(ROOT / "check.py"), str(rec_file), "--quiet"],
                text=True,
            ).strip().splitlines()[-1]
            live = json.loads(out)
            self.assertTrue(live["valid"])
            self.assertEqual(live["submission_sha256"], saved["submission_sha256"])
            self.assertEqual(live["C_pinned"], saved["C_pinned"])
            self.assertEqual(live["C_50digit"], saved["C_50digit"])
            self.assertFalse(live["new_record"])

    def test_07_exact_rational_certificate_and_no_floats(self):
        # AST audit: certify_lower_bound.py must not contain float literals or float() calls
        src = (ROOT / "certify_lower_bound.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                self.fail(f"Float literal found in certify_lower_bound.py: {node.value}")
            if isinstance(node, ast.Name) and node.id == "float":
                self.fail("Reference to float found in certify_lower_bound.py")

        c43 = certify_lower_bound.build_exact_4_3_certificate()
        self.assertEqual(c43["certified_lower_bound"], "283670/1000000")
        self.assertTrue(c43["all_order_residuals_exact_zero"])
        self.assertTrue(c43["nonnegative_at_lower"])
        self.assertGreater(c43["neg_entries_at_upper"], 0)
        self.assertTrue(c43["max_rational_adjustment_lt_1e50"])

        c22 = certify_lower_bound.build_exact_2_2_certificate()
        self.assertEqual(c22["certified_lower_bound"], "219473/1000000")
        self.assertTrue(c22["all_order_residuals_exact_zero"])

        ub = certify_lower_bound.verify_exact_upper_bounds()
        self.assertEqual(ub["explicit_fallback_4_3_exact"], "2/11")

    def test_08_combined_operator_reduction_identity(self):
        """Verify our combined-operator theorem directly on record_4_3_K01 and record_5_4_K01:
        hat_S = (K/(1+K)) S + (1/(1+K)) St is an s-stage order-p DIRK with C(hat_A, hat_b) >= 11*C_K.
        """
        for path in [ROOT / "record" / "record_4_3_K01.json", ROOT / "record" / "record_5_4_K01.json"]:
            sub, _ = check.load_submission(str(path))
            inst = check.INSTANCES[sub["instance"]]
            s, p, K = inst["s"], inst["p"], inst["K"]
            alpha = K / (Decimal(1) + K)
            one_m = Decimal(1) - alpha
            Ah = [[alpha * sub["A"][i][j] + one_m * sub["At"][i][j] for j in range(s)] for i in range(s)]
            bh = [alpha * sub["b"][i] + one_m * sub["bt"][i] for i in range(s)]
            # Order p of (Ah, bh) verified by passing (Ah, bh, Ah, bh) into coupled_order_residuals:
            res = check.coupled_order_residuals(Ah, bh, Ah, bh, p)
            self.assertLess(max(abs(v) for _, v in res), Decimal("1e-55"))
            # Implicit SSP admissibility at r_hat = (1 + 1/K) * C_pinned = 11 * C_pinned:
            r_hat = (Decimal(1) + Decimal(1) / K) * Decimal(inst["record_C"])
            # Evaluate single-operator implicit SSP by passing A_zero=0, At=Ah at K_eff=1, r=r_hat:
            Z = [[Decimal(0)] * s for _ in range(s)]
            z = [Decimal(0)] * s
            m = check.joint_ssp_min_margin(Z, z, Ah, bh, Decimal(1), r_hat)
            self.assertGreaterEqual(m, -Decimal("1e-30"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
