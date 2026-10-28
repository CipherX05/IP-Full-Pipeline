"""Module 3 (replaces RL refinement): a scoring function ranks candidates. Nothing is trained on it.

Default: fixed weights (PLACEHOLDERS, not tuned). Optional: an LLM writes `def score(row)` as code and a
rule validator checks it (AST whitelist, finite output, monotonic direction, ranking of known good vs bad
peptides). If validation keeps failing the default function is used.

Row keys used: pmic_pred (higher = more potent), amp_prob, tox_prob, plddt, meta (0-1). Missing values are
skipped and the remaining weights renormalised.
"""
from __future__ import annotations

import ast
import math
import sys
import threading

DEFAULT_WEIGHTS = {"pmic": 0.4, "amp": 0.2, "tox": 0.2, "meta": 0.2, "plddt": 0.0}


def _ok(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and not math.isnan(x)


def make_default_scorer(pmic_lo: float, pmic_hi: float, weights: dict | None = None):
    """pmic_lo / pmic_hi: training pMIC range, used to put pMIC on 0-1."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    def score(row: dict) -> float:
        parts = []
        if _ok(row.get("pmic_pred")):
            parts.append((w["pmic"], min(1.0, max(0.0, (row["pmic_pred"] - pmic_lo) / (pmic_hi - pmic_lo)))))
        if _ok(row.get("amp_prob")):
            parts.append((w["amp"], row["amp_prob"]))
        if _ok(row.get("tox_prob")):
            parts.append((w["tox"], 1.0 - row["tox_prob"]))
        if _ok(row.get("meta")):
            parts.append((w["meta"], row["meta"]))
        if _ok(row.get("plddt")) and w["plddt"] > 0:
            parts.append((w["plddt"], row["plddt"] / 100.0))
        tot = sum(p[0] for p in parts)
        return sum(a * b for a, b in parts) / tot if tot > 0 else float("nan")

    return score


# ---------------------------------------------------------------- agent-written scoring function
_ALLOWED_CALLS = {"min", "max", "abs", "sum", "len", "float", "round", "range", "sqrt", "exp", "log", "isnan"}
import builtins as _b

_SAFE_BUILTINS = {n: getattr(_b, n) for n in ("min", "max", "abs", "sum", "len", "float", "round", "range")}
_NAMESPACE = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "isnan": math.isnan}


class ValidationError(Exception):
    pass


def check_ast(code: str):
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(tree.body) != len(funcs) or [f.name for f in funcs].count("score") != 1:
        raise ValidationError("code must contain only function definitions, including exactly one `score(row)`")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda, ast.While, ast.Try, ast.With)):
            raise ValidationError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or not isinstance(node.value, ast.Name)):
            raise ValidationError("attribute access is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValidationError("dunder names are not allowed")
        if isinstance(node, ast.Call):
            f = node.func
            if not (isinstance(f, ast.Name) and (f.id in _ALLOWED_CALLS or f.id in {x.name for x in funcs})):
                raise ValidationError("only whitelisted calls are allowed: " + ", ".join(sorted(_ALLOWED_CALLS)))
    return tree


_MAX_STEPS = 200_000  # traced lines/calls allowed per score() call


def _call_with_timeout(fn, arg, seconds=2.0):
    """Run fn(arg) in a worker thread with a time limit and a step limit. Works on Windows (no SIGALRM).

    The step counter ends a runaway Python loop (`for i in range(10**9)`). A single long C-level call such as
    `sum(range(10**12))` cannot be interrupted: the caller still gets the timeout error, but the daemon thread keeps
    running until the process exits. This is a guardrail against mistakes, not a security sandbox."""
    box = {}

    def worker():
        steps = 0

        def tracer(frame, event, arg_):
            nonlocal steps
            steps += 1
            if steps > _MAX_STEPS:
                raise ValidationError("score() ran too many steps")
            return tracer

        sys.settrace(tracer)
        try:
            box["value"] = fn(arg)
        except BaseException as e:  # handed back to the caller below
            box["error"] = e
        finally:
            sys.settrace(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise ValidationError("score() timed out")
    if "error" in box:
        raise box["error"]
    return box["value"]


def guard(fn, seconds: float = 2.0):
    """Wrap a compiled agent scorer so every call has the time and step limits."""
    def guarded(row):
        return _call_with_timeout(fn, dict(row), seconds)
    return guarded


def compile_scorer(code: str):
    check_ast(code)
    ns = dict(_NAMESPACE)
    exec(compile(code, "<agent_score>", "exec"), {"__builtins__": _SAFE_BUILTINS, **_NAMESPACE}, ns)
    return ns["score"]


def validate_scorer(code: str, sample_rows: list[dict], good_rows: list[dict] | None = None,
                    bad_rows: list[dict] | None = None, min_pair_acc: float = 0.7):
    """Return the compiled function or raise ValidationError with a message the LLM can act on."""
    try:
        fn = guard(compile_scorer(code))
    except ValidationError:
        raise
    except Exception as e:
        raise ValidationError(f"does not compile or run: {e}")

    def run(row: dict) -> float:
        try:
            v = fn(row)
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"score() raised {type(e).__name__}: {e} on row {row}")
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValidationError(f"score() returned {v!r}; it must return a finite number (handle missing values)")
        return v

    for r in sample_rows:
        run(r)
    for r in sample_rows:
        if _ok(r.get("pmic_pred")):
            if run({**r, "pmic_pred": r["pmic_pred"] + 1.0}) < run(r) - 1e-9:
                raise ValidationError("a higher predicted pMIC (more potent) must not lower the score")
        if _ok(r.get("tox_prob")):
            if run({**r, "tox_prob": min(1.0, r["tox_prob"] + 0.2)}) > run(r) + 1e-9:
                raise ValidationError("a higher toxicity probability must not raise the score")
    if good_rows and bad_rows:
        wins = sum(run(g) > run(b) for g in good_rows for b in bad_rows)
        acc = wins / (len(good_rows) * len(bad_rows))
        if acc < min_pair_acc:
            raise ValidationError(f"ranks known good above known bad peptides only {acc:.0%} of the time (need {min_pair_acc:.0%})")
    return fn


SCORER_SYSTEM = ("You write a Python scoring function for ranking candidate antimicrobial peptides. "
                 "Define `def score(row):` returning a float, higher = better. `row` is a dict with keys pmic_pred "
                 "(predicted pMIC, HIGHER = MORE POTENT, typical range given), amp_prob (0-1), tox_prob (0-1, lower is better), "
                 "plddt (0-100, may be NaN), meta (0-1 reviewer score, may be NaN). Values can be NaN: use isnan and skip them. "
                 "Allowed: arithmetic, if/else, for, min, max, abs, sum, len, float, round, sqrt, exp, log, isnan. No imports, no attributes. "
                 "Reply with the code only.")


def propose_scorer(llm, sample_rows, pmic_range, good_rows=None, bad_rows=None, max_tries=3):
    """Ask the LLM for a scoring function; feed validator errors back. Returns (fn, code, history)."""
    history, feedback = [], ""
    for t in range(max_tries):
        user = f"pMIC range in training data: {pmic_range[0]:.2f} to {pmic_range[1]:.2f}. Example rows:\n{sample_rows[:3]}\n{feedback}"
        code = llm.chat(SCORER_SYSTEM, user)
        code = code.replace("```python", "").replace("```", "").strip()
        try:
            fn = validate_scorer(code, sample_rows, good_rows, bad_rows)
            history.append((t, "accepted", ""))
            return fn, code, history
        except ValidationError as e:
            history.append((t, "rejected", str(e)))
            feedback = f"Your previous code was rejected: {e}. Fix it."
    return None, None, history
