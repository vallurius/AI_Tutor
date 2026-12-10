"""Safe deterministic mathematical expression, numerical, inequality, and unit evaluator using SymPy."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from config import NUMERICAL_TOLERANCE

_FORBIDDEN_RE = re.compile(
    r"(__|import|exec|eval|open|lambda|os\.|sys\.|subprocess|globals|locals|getattr|setattr|;|`|\{|\})",
    flags=re.IGNORECASE,
)

_SAFE_SYMBOLS: Dict[str, Any] = {
    "x": sp.Symbol("x", real=True),
    "y": sp.Symbol("y", real=True),
    "z": sp.Symbol("z", real=True),
    "t": sp.Symbol("t", real=True),
    "n": sp.Symbol("n", real=True),
    "a": sp.Symbol("a", real=True),
    "b": sp.Symbol("b", real=True),
    "c": sp.Symbol("c", real=True),
    "m": sp.Symbol("m", real=True),
    "k": sp.Symbol("k", real=True),
    "r": sp.Symbol("r", real=True),
    "h": sp.Symbol("h", real=True),
    "pi": sp.pi,
    "e": sp.E,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "ln": sp.log,
}

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_UNIT_SUFFIX_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?)\s*([a-zA-Z%°][a-zA-Z%/^23°]*(?:\s*/\s*[a-zA-Z]+)?)\s*$"
)
_COORD_POINT_RE = re.compile(r"^\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*\)\s*$")
_INEQ_RE = re.compile(r"(<=|>=|<|>)")


@dataclass
class MathCheckResult:
    """Outcome of deterministic mathematical equivalence checking."""

    is_equivalent: bool
    parse_succeeded: bool
    method: str = "sympy"
    detected_error_hint: str = ""
    detail: str = ""


def _latex_to_sympy_str(raw: str) -> str:
    """Convert common student/LaTeX math formatting into safe SymPy syntax."""
    text = (raw or "").strip()
    if text.startswith("$$") and text.endswith("$$"):
        text = text[2:-2].strip()
    elif text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()

    # Normalize Unicode math symbols
    replacements = {
        "−": "-",
        "–": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "π": "pi",
        "√": "sqrt",
        "\\left": "",
        "\\right": "",
        "\\cdot": "*",
        "\\times": "*",
        "\\div": "/",
        "\\le": "<=",
        "\\leq": "<=",
        "\\ge": ">=",
        "\\geq": ">=",
        "\\pi": "pi",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Convert \frac{a}{b} -> ((a)/(b)) iteratively for simple nested fractions
    for _ in range(4):
        updated = re.sub(
            r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
            r"((\1)/(\2))",
            text,
        )
        if updated == text:
            break
        text = updated

    # Convert \sqrt{a} -> sqrt(a)
    for _ in range(4):
        updated = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
        if updated == text:
            break
        text = updated

    # Convert simple scientific notation like 2.5 x 10^4 -> 2.5*10**4
    text = re.sub(
        r"(\d(?:\.\d+)?)\s*[xX]\s*10\s*\^\s*\(?([+-]?\d+)\)?",
        r"(\1*10**(\2))",
        text,
    )
    text = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", text)

    # Convert absolute value bars |expr| -> Abs(expr)
    for _ in range(4):
        updated = re.sub(r"\|([^|]+)\|", r"Abs(\1)", text)
        if updated == text:
            break
        text = updated

    # Strip remaining harmless LaTeX spacing macros
    text = re.sub(r"\\[,;! ]", " ", text)
    return text.strip()


_SAFE_GLOBALS: Dict[str, Any] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Function": sp.Function,
    "Mul": sp.Mul,
    "Add": sp.Add,
    "Pow": sp.Pow,
    "Abs": sp.Abs,
    "sqrt": sp.sqrt,
    "pi": sp.pi,
    "E": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
}


class MathEvaluator:
    """Safely parses and compares mathematical answers without arbitrary code execution."""

    def __init__(self, tolerance: float = NUMERICAL_TOLERANCE) -> None:
        self.tolerance = float(tolerance)

    def parse_safe_expression(self, raw: str) -> Optional[sp.Expr]:
        """Parse a mathematical expression safely into a SymPy Expr, or return None."""
        cleaned = _latex_to_sympy_str(raw)
        if not cleaned or len(cleaned) > 250:
            return None
        if _FORBIDDEN_RE.search(cleaned):
            return None
        try:
            expr = parse_expr(
                cleaned,
                local_dict=_SAFE_SYMBOLS,
                global_dict=_SAFE_GLOBALS,
                transformations=_TRANSFORMS,
                evaluate=True,
            )
            if isinstance(expr, sp.Basic):
                return expr  # type: ignore[return-value]
            return sp.sympify(expr)
        except Exception:
            return None

    def _expressions_equal(self, expr_a: sp.Expr, expr_b: sp.Expr) -> bool:
        """Check symbolic or numerical equivalence between two SymPy expressions."""
        try:
            diff = sp.simplify(expr_a - expr_b)
            if diff == 0:
                return True
        except Exception:
            pass

        # Pure numerical comparison with tolerance
        try:
            if not expr_a.free_symbols and not expr_b.free_symbols:
                val_a = complex(expr_a.evalf())
                val_b = complex(expr_b.evalf())
                if abs(val_a.imag) < 1e-9 and abs(val_b.imag) < 1e-9:
                    return math.isclose(
                        val_a.real,
                        val_b.real,
                        rel_tol=self.tolerance,
                        abs_tol=self.tolerance,
                    )
        except Exception:
            pass

        # Randomized numeric probing for equivalent symbolic expressions (e.g., factored vs expanded)
        free_syms = sorted(
            list(expr_a.free_symbols | expr_b.free_symbols), key=lambda s: s.name
        )
        if free_syms and len(free_syms) <= 3:
            sample_vals = (-2.3, -0.7, 0.4, 1.5, 3.2)
            matched_points = 0
            for idx in range(len(sample_vals)):
                subs_map = {
                    sym: sample_vals[(idx + s_idx) % len(sample_vals)]
                    for s_idx, sym in enumerate(free_syms)
                }
                try:
                    va = complex(expr_a.subs(subs_map).evalf())
                    vb = complex(expr_b.subs(subs_map).evalf())
                    if math.isnan(va.real) or math.isnan(vb.real):
                        continue
                    if not math.isclose(
                        va.real, vb.real, rel_tol=self.tolerance, abs_tol=self.tolerance
                    ) or not math.isclose(
                        va.imag, vb.imag, rel_tol=self.tolerance, abs_tol=self.tolerance
                    ):
                        return False
                    matched_points += 1
                except Exception:
                    continue
            if matched_points >= 3:
                return True

        return False

    def _compare_coordinate_points(self, student_raw: str, expected_raw: str) -> Optional[MathCheckResult]:
        m_s = _COORD_POINT_RE.match(_latex_to_sympy_str(student_raw))
        m_e = _COORD_POINT_RE.match(_latex_to_sympy_str(expected_raw))
        if not (m_s and m_e):
            return None

        sx = self.parse_safe_expression(m_s.group(1))
        sy = self.parse_safe_expression(m_s.group(2))
        ex = self.parse_safe_expression(m_e.group(1))
        ey = self.parse_safe_expression(m_e.group(2))
        if None in (sx, sy, ex, ey):
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy_point")

        x_ok = self._expressions_equal(sx, ex)  # type: ignore[arg-type]
        y_ok = self._expressions_equal(sy, ey)  # type: ignore[arg-type]
        if x_ok and y_ok:
            return MathCheckResult(is_equivalent=True, parse_succeeded=True, method="sympy_point")

        # Detect sign flip or swapped coordinates
        hint = ""
        if self._expressions_equal(sx, -ex) or self._expressions_equal(sy, -ey):  # type: ignore[operator,arg-type]
            hint = "sign_error"
        elif self._expressions_equal(sx, ey) and self._expressions_equal(sy, ex):  # type: ignore[arg-type]
            hint = "swapped_coordinates"
        return MathCheckResult(
            is_equivalent=False,
            parse_succeeded=True,
            method="sympy_point",
            detected_error_hint=hint,
        )

    def _normalize_inequality(
        self, raw: str
    ) -> Optional[Tuple[sp.Expr, str, sp.Expr]]:
        cleaned = _latex_to_sympy_str(raw)
        parts = _INEQ_RE.split(cleaned)
        if len(parts) != 3:
            return None
        lhs = self.parse_safe_expression(parts[0])
        op = parts[1].strip()
        rhs = self.parse_safe_expression(parts[2])
        if lhs is None or rhs is None:
            return None
        return lhs, op, rhs

    def _compare_inequalities(self, student_raw: str, expected_raw: str) -> Optional[MathCheckResult]:
        s_ineq = self._normalize_inequality(student_raw)
        e_ineq = self._normalize_inequality(expected_raw)
        if e_ineq is None:
            return None
        if s_ineq is None:
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy_inequality")

        s_lhs, s_op, s_rhs = s_ineq
        e_lhs, e_op, e_rhs = e_ineq

        flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}

        # Canonicalize into (expr OP 0) form where OP is > or >=
        def to_positive_form(lhs: sp.Expr, op: str, rhs: sp.Expr) -> Tuple[sp.Expr, bool]:
            strict = op in ("<", ">")
            if op in (">", ">="):
                return sp.simplify(lhs - rhs), strict
            return sp.simplify(rhs - lhs), strict

        s_expr, s_strict = to_positive_form(s_lhs, s_op, s_rhs)
        e_expr, e_strict = to_positive_form(e_lhs, e_op, e_rhs)

        # Check positive scalar multiple equivalence: s_expr = k * e_expr with k > 0
        ratio = None
        try:
            if e_expr != 0:
                ratio = sp.simplify(s_expr / e_expr)
        except Exception:
            ratio = None

        if ratio is not None and ratio.is_number:
            try:
                r_val = float(ratio.evalf())
                if r_val > 0 and s_strict == e_strict:
                    return MathCheckResult(
                        is_equivalent=True,
                        parse_succeeded=True,
                        method="sympy_inequality",
                    )
                if r_val < 0:
                    return MathCheckResult(
                        is_equivalent=False,
                        parse_succeeded=True,
                        method="sympy_inequality",
                        detected_error_hint="inequality_sign_not_reversed",
                    )
                if r_val > 0 and s_strict != e_strict:
                    return MathCheckResult(
                        is_equivalent=False,
                        parse_succeeded=True,
                        method="sympy_inequality",
                        detected_error_hint="strict_vs_inclusive_inequality",
                    )
            except Exception:
                pass

        # Also check flipped operator directly on identical expressions
        if s_op == flip.get(e_op) and self._expressions_equal(s_lhs, e_lhs) and self._expressions_equal(s_rhs, e_rhs):
            return MathCheckResult(
                is_equivalent=False,
                parse_succeeded=True,
                method="sympy_inequality",
                detected_error_hint="inequality_sign_not_reversed",
            )

        return MathCheckResult(
            is_equivalent=False,
            parse_succeeded=True,
            method="sympy_inequality",
        )

    def _compare_equations(self, student_raw: str, expected_raw: str) -> Optional[MathCheckResult]:
        s_clean = _latex_to_sympy_str(student_raw)
        e_clean = _latex_to_sympy_str(expected_raw)
        if "=" not in e_clean or _INEQ_RE.search(e_clean):
            return None
        if "=" not in s_clean or _INEQ_RE.search(s_clean):
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy_equation")

        s_parts = s_clean.split("=")
        e_parts = e_clean.split("=")
        if len(s_parts) != 2 or len(e_parts) != 2:
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy_equation")

        s_lhs = self.parse_safe_expression(s_parts[0])
        s_rhs = self.parse_safe_expression(s_parts[1])
        e_lhs = self.parse_safe_expression(e_parts[0])
        e_rhs = self.parse_safe_expression(e_parts[1])
        if None in (s_lhs, s_rhs, e_lhs, e_rhs):
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy_equation")

        s_diff = sp.simplify(s_lhs - s_rhs)  # type: ignore[operator]
        e_diff = sp.simplify(e_lhs - e_rhs)  # type: ignore[operator]

        if self._expressions_equal(s_diff, e_diff) or self._expressions_equal(s_diff, -e_diff):
            return MathCheckResult(is_equivalent=True, parse_succeeded=True, method="sympy_equation")

        try:
            if e_diff != 0:
                ratio = sp.simplify(s_diff / e_diff)
                if ratio.is_number and float(ratio.evalf()) != 0.0:
                    return MathCheckResult(
                        is_equivalent=True, parse_succeeded=True, method="sympy_equation"
                    )
        except Exception:
            pass

        return MathCheckResult(is_equivalent=False, parse_succeeded=True, method="sympy_equation")

    @staticmethod
    def _split_unit(raw: str) -> Tuple[str, str]:
        """Extract numeric value and optional trailing unit (e.g., '12 m/s' -> ('12', 'm/s'))."""
        m = _UNIT_SUFFIX_RE.match((raw or "").strip())
        if not m:
            return raw.strip(), ""
        num_part = m.group(1).strip()
        unit_part = re.sub(r"\s+", "", m.group(2).strip().lower())
        return num_part, unit_part

    def check_equivalence(
        self,
        student_answer: str,
        expected_answer: str,
        accepted_alternatives: Optional[List[str]] = None,
    ) -> MathCheckResult:
        """Compare a student's math/numeric answer against expected + accepted alternatives."""
        candidates = [expected_answer] + list(accepted_alternatives or [])
        best_failure: Optional[MathCheckResult] = None

        for target in candidates:
            res = self._check_single(student_answer, target)
            if res.is_equivalent:
                return res
            if best_failure is None or (res.detected_error_hint and not best_failure.detected_error_hint):
                best_failure = res

        return best_failure or MathCheckResult(
            is_equivalent=False, parse_succeeded=False, method="sympy"
        )

    def _check_single(self, student_raw: str, expected_raw: str) -> MathCheckResult:
        s_str = (student_raw or "").strip()
        e_str = (expected_raw or "").strip()
        if not s_str or not e_str:
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy")

        # 1. Coordinate points like (2, -3)
        pt_res = self._compare_coordinate_points(s_str, e_str)
        if pt_res is not None:
            return pt_res

        # 2. Inequalities like x <= -4
        ineq_res = self._compare_inequalities(s_str, e_str)
        if ineq_res is not None:
            return ineq_res

        # 3. Equations like y = 2x - 3
        eq_res = self._compare_equations(s_str, e_str)
        if eq_res is not None:
            return eq_res

        # 4. Units handling (e.g. '12 cm' vs '12 cm', or '50%' vs '0.5')
        s_val_str, s_unit = self._split_unit(s_str)
        e_val_str, e_unit = self._split_unit(e_str)

        if e_unit and s_unit:
            if e_unit == "%" and s_unit == "%":
                pass
            elif e_unit != s_unit:
                return MathCheckResult(
                    is_equivalent=False,
                    parse_succeeded=True,
                    method="sympy_units",
                    detected_error_hint="unit_mismatch",
                    detail=f"Expected unit '{e_unit}', received '{s_unit}'.",
                )
            s_expr = self.parse_safe_expression(s_val_str)
            e_expr = self.parse_safe_expression(e_val_str)
        elif e_unit == "%" and not s_unit:
            # Allow 0.5 == 50% if exact
            s_expr = self.parse_safe_expression(s_str)
            e_num = self.parse_safe_expression(e_val_str)
            e_expr = (e_num / 100) if e_num is not None else None
        elif s_unit == "%" and not e_unit:
            s_num = self.parse_safe_expression(s_val_str)
            s_expr = (s_num / 100) if s_num is not None else None
            e_expr = self.parse_safe_expression(e_str)
        elif e_unit and not s_unit:
            # Numeric value matches without unit -> note missing unit if value matches
            s_expr = self.parse_safe_expression(s_str)
            e_expr = self.parse_safe_expression(e_val_str)
            if s_expr is not None and e_expr is not None and self._expressions_equal(s_expr, e_expr):
                return MathCheckResult(
                    is_equivalent=True,
                    parse_succeeded=True,
                    method="sympy_numeric_unit_optional",
                )
        else:
            s_expr = self.parse_safe_expression(s_str)
            e_expr = self.parse_safe_expression(e_str)

        if s_expr is None or e_expr is None:
            return MathCheckResult(is_equivalent=False, parse_succeeded=False, method="sympy")

        if self._expressions_equal(s_expr, e_expr):
            return MathCheckResult(is_equivalent=True, parse_succeeded=True, method="sympy")

        # Detect sign error (student answered exact opposite sign: -expected)
        hint = ""
        try:
            if e_expr != 0 and self._expressions_equal(s_expr, -e_expr):
                hint = "sign_error"
        except Exception:
            pass

        return MathCheckResult(
            is_equivalent=False,
            parse_succeeded=True,
            method="sympy",
            detected_error_hint=hint,
        )
