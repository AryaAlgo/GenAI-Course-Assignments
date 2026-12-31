"""Deterministic Math Engine (Safe AST Calculator & Simple Algebra Solver)."""

import ast
import math
import operator
import re

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
}


def _eval_ast_node(node):
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        return _SAFE_BIN_OPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name) and node.id in ("pi", "e"):
        return getattr(math, node.id)
    raise ValueError(f"Unsupported math operation: {type(node).__name__}")


def _format_number(val: float) -> str:
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return str(round(val, 6))
    return str(val)


def evaluate_math_expression(expression: str) -> str:
    """Safely evaluate arithmetic, percentage, and scientific expressions via Python AST."""
    cleaned = expression.strip().replace("^", "**").replace(",", "")
    # Support shorthand percentages like "15%" -> "(15/100)"
    cleaned = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", cleaned)
    tree = ast.parse(cleaned, mode="eval")
    result = _eval_ast_node(tree)
    return _format_number(result)


def solve_simple_equation(equation: str) -> str:
    """Solve single-variable linear or quadratic equations (e.g., '4x + 9 = 37' or 'x^2 - 5x + 6 = 0')."""
    if "=" not in equation:
        raise ValueError("Equation must contain '=' (for example: '4x + 9 = 37').")

    lhs_raw, rhs_raw = equation.split("=", 1)
    vars_found = sorted(set(re.findall(r"[a-zA-Z]", lhs_raw + rhs_raw)))
    if len(vars_found) != 1:
        raise ValueError(f"Expected exactly 1 variable, found: {vars_found}")
    var = vars_found[0]

    def _prep(expr: str) -> str:
        s = expr.strip().replace("^", "**").replace(",", "")
        s = re.sub(rf"(\d)\s*({var})", r"\1*\2", s)
        s = re.sub(r"(\d)\s*\(", r"\1*(", s)
        s = re.sub(rf"\)\s*({var})", r")*\1", s)
        return s

    expr_str = f"({_prep(lhs_raw)}) - ({_prep(rhs_raw)})"

    def _f(val: float) -> float:
        env = {var: val}
        tree = ast.parse(expr_str, mode="eval")

        def _eval_with_var(node):
            if isinstance(node, ast.Expression):
                return _eval_with_var(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name) and node.id in env:
                return float(env[node.id])
            if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
                return _SAFE_BIN_OPS[type(node.op)](_eval_with_var(node.left), _eval_with_var(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
                return _SAFE_UNARY_OPS[type(node.op)](_eval_with_var(node.operand))
            raise ValueError(f"Unsupported element in equation: {type(node).__name__}")

        return _eval_with_var(tree)

    # Fit f(x) = a*x^2 + b*x + c using 3 sample evaluations (exact for linear & quadratic polynomials)
    f0 = _f(0.0)
    f1 = _f(1.0)
    fm1 = _f(-1.0)

    c = f0
    a = (f1 + fm1 - 2.0 * f0) / 2.0
    b = (f1 - fm1) / 2.0

    if abs(_f(2.0) - (4.0 * a + 2.0 * b + c)) > 1e-6:
        raise ValueError("Only linear and quadratic single-variable equations are supported.")

    if abs(a) < 1e-9:
        if abs(b) < 1e-9:
            return "Infinite solutions (identity)" if abs(c) < 1e-9 else "No solution"
        root = -c / b
        return f"{var} = {_format_number(root)}"

    disc = b * b - 4.0 * a * c
    if disc < -1e-9:
        return "No real solutions"
    if abs(disc) <= 1e-9:
        root = -b / (2.0 * a)
        return f"{var} = {_format_number(root)}"
    sqrt_d = math.sqrt(disc)
    r1 = (-b - sqrt_d) / (2.0 * a)
    r2 = (-b + sqrt_d) / (2.0 * a)
    return f"{var} = {_format_number(r1)} or {var} = {_format_number(r2)}"
