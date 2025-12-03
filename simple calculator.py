# calculator.py
# Simple calculator Streamlit app
# Drop this file into a GitHub repo and deploy on share.streamlit.io (Streamlit Community Cloud).
#
# Usage:
# 1. `pip install streamlit`
# 2. `streamlit run calculator.py`
#
# This single-file app provides:
# - basic two-number operations (+, -, *, /, %, **)
# - a safe expression evaluator (supports math.* functions)
# - history saved in Streamlit session state
# - copy/download history button

import ast
import math
import operator as op
from typing import Any, Dict

import streamlit as st

# ----------------------------
# Safe expression evaluator
# ----------------------------
# We parse the expression into an AST and evaluate only a safe subset of nodes.
# Supported operators: +, -, *, /, %, **, unary +/-
# Supported functions: math module functions (sin, cos, sqrt, etc.) and a few aliases
# Supported names: constants from math (pi, e)
# This avoids using eval() directly for security.

# allowed binary operators mapping
_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}

# allowed unary operators mapping
_UNARY_OPS = {
    ast.UAdd: lambda x: +x,
    ast.USub: lambda x: -x,
}

# Build allowed functions from math module
_ALLOWED_FUNCS = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_")
}
# Add a few friendly aliases
_ALLOWED_FUNCS.update(
    {
        "sqrt": math.sqrt,
        "abs": abs,
        "round": round,
        "log": math.log,  # natural log; log(x, base) also supported in math.log
        "ln": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "degrees": math.degrees,
        "radians": math.radians,
        "exp": math.exp,
        "max": max,
        "min": min,
    }
)

# Allowed names: math constants + these function names (Name nodes allowed only for constants in this evaluator)
_ALLOWED_NAMES = {**{k: v for k, v in math.__dict__.items() if k in ("pi", "e", "tau")}, **{}}


class SafeEval(ast.NodeVisitor):
    def __init__(self, expr: str):
        self.expr = expr

    def visit(self, node: ast.AST) -> Any:
        method = "visit_" + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)

    def visit_Expression(self, node: ast.Expression):
        return self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp):
        left = self.visit(node.left)
        right = self.visit(node.right)
        op_type = type(node.op)
        if op_type in _BIN_OPS:
            try:
                return _BIN_OPS[op_type](left, right)
            except Exception as e:
                raise ValueError(f"Error in binary operation: {e}")
        raise ValueError(f"Unsupported binary operator: {op_type.__name__}")

    def visit_UnaryOp(self, node: ast.UnaryOp):
        operand = self.visit(node.operand)
        op_type = type(node.op)
        if op_type in _UNARY_OPS:
            try:
                return _UNARY_OPS[op_type](operand)
            except Exception as e:
                raise ValueError(f"Error in unary operation: {e}")
        raise ValueError(f"Unsupported unary operator: {op_type.__name__}")

    def visit_Call(self, node: ast.Call):
        # Only allow simple function names (no attribute access)
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in _ALLOWED_FUNCS:
                func = _ALLOWED_FUNCS[func_name]
                args = [self.visit(a) for a in node.args]
                # kwargs not supported
                try:
                    return func(*args)
                except Exception as e:
                    raise ValueError(f"Function '{func_name}' error: {e}")
            else:
                raise ValueError(f"Function '{func_name}' is not allowed.")
        else:
            raise ValueError("Only direct function calls are allowed (e.g., sin(x)).")

    def visit_Name(self, node: ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        # allow referencing a function name as value? no — disallow
        raise ValueError(f"Name '{node.id}' is not allowed.")

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Constants of type {type(node.value).__name__} are not allowed.")

    # For Python <3.8 compatibility
    def visit_Num(self, node: ast.Num):
        return node.n

    def generic_visit(self, node):
        raise ValueError(f"Unsupported expression: {node.__class__.__name__}")


def safe_eval(expr: str) -> float:
    """
    Safely evaluate a numeric expression using a whitelist of operations and functions.
    """
    try:
        parsed = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Syntax error: {e}")

    evaluator = SafeEval(expr)
    return evaluator.visit(parsed)


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Simple Calculator", page_icon="🧮", layout="centered")

st.title("🧮 Simple Calculator")
st.write("A compact, safe calculator you can deploy to share.streamlit.io. — Enter numbers or full expressions.")

# Initialize history in session state
if "history" not in st.session_state:
    st.session_state.history = []  # list of (expression, result or error)

# Layout: two-column basic calculator + expression evaluator
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Basic two-number operations")
    a = st.number_input("First number (A)", value=0.0, format="%.10g")
    b = st.number_input("Second number (B)", value=0.0, format="%.10g")

    op = st.selectbox("Operation", ["+", "-", "*", "/", "% (mod)", "** (power)"])
    calc_btn = st.button("Calculate (A op B)")

    if calc_btn:
        expr = ""
        try:
            if op == "+":
                res = a + b
                expr = f"{a} + {b}"
            elif op == "-":
                res = a - b
                expr = f"{a} - {b}"
            elif op == "*":
                res = a * b
                expr = f"{a} * {b}"
            elif op == "/":
                if b == 0:
                    raise ZeroDivisionError("Division by zero")
                res = a / b
                expr = f"{a} / {b}"
            elif op == "% (mod)":
                res = a % b
                expr = f"{a} % {b}"
            elif op == "** (power)":
                res = a ** b
                expr = f"{a} ** {b}"
            else:
                raise ValueError("Unsupported operation")
            st.success(f"Result: {res}")
            st.write(f"Expression: `{expr}`")
            st.session_state.history.insert(0, (expr, str(res)))
        except Exception as e:
            st.error(f"Error: {e}")
            st.session_state.history.insert(0, (expr or f"{a} {op} {b}", f"Error: {e}"))

with col2:
    st.subheader("Expression evaluator")
    st.markdown(
        "Enter a full math expression (e.g. `2*(3+4)`, `sin(pi/2) + sqrt(16)`).\n\n"
        "Supported: `+ - * / % **` and math functions like `sin`, `cos`, `sqrt`, `log`, `pi`, `e`."
    )
    expr_input = st.text_input("Expression", value="(1+2)*3")
    eval_btn = st.button("Evaluate expression")

    if eval_btn:
        try:
            result = safe_eval(expr_input)
            st.success(f"Result: {result}")
            st.session_state.history.insert(0, (expr_input, str(result)))
        except Exception as e:
            st.error(f"Error: {e}")
            st.session_state.history.insert(0, (expr_input, f"Error: {e}"))

st.markdown("---")
# History and utilities
st.subheader("History")
if st.session_state.history:
    # limit shown entries
    max_show = st.slider("Entries to show", min_value=1, max_value=min(50, len(st.session_state.history)), value=min(10, len(st.session_state.history)))
    for i, (expression, result) in enumerate(st.session_state.history[:max_show], start=1):
        st.write(f"**{i}.** `{expression}`  →  `{result}`")

    clear_col, export_col = st.columns([1, 1])
    with clear_col:
        if st.button("Clear history"):
            st.session_state.history = []
            st.experimental_rerun()
    with export_col:
        # prepare CSV/text for download
        export_text = "\n".join(f"{expr} , {res}" for expr, res in st.session_state.history)
        st.download_button("Download history (.txt)", data=export_text, file_name="calc_history.txt", mime="text/plain")

else:
    st.info("No history yet. Perform a calculation to populate history.")

st.markdown("---")
st.caption("This app is safe to deploy. Push this file to a GitHub repo and connect it to share.streamlit.io to publish.")

# Helpful examples and tips (collapsible)
with st.expander("Examples & tips"):
    st.markdown(
        """
- Try expressions: `2+3*4`, `(2+3)*4`, `sqrt(16)`, `sin(pi/2)`, `log(100,10)`, `exp(2)`.
- Use `pi` and `e` constants.
- This evaluator intentionally disallows variable assignment, attribute access, imports, and other unsafe operations.
- If you want to add more functions, update the `_ALLOWED_FUNCS` mapping in the file.
"""
    )

# Footer small print
st.markdown(
    """
---
Made with ❤️ — single-file Streamlit app.  
To deploy on Streamlit Community Cloud:
1. Create a new GitHub repo containing this `calculator.py`.  
2. Go to https://share.streamlit.io and select your repo & branch.  
3. Streamlit will run `streamlit run calculator.py` automatically.
"""
)
