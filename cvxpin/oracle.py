"""The pinning oracle.

Let e(X) be convex and w > 0. The problem  min sum(w * e(X))  s.t.  X == X0  has one feasible X, so its optimum is known without solving:
sum(w * e(X0)), computed by NumPy. CVXPY still has to compile e(X) into the solver's standard form, so a wrong optimum is a fault of the
compilation. Read the solver's own optimum, never Problem.value: CVXPY recomputes Problem.value from the atoms' .value, and that hides the fault.

Two forms are solved: "plain" as above, and "epi", where the objective is a variable t bounded by the expression."""
import json
import os
import sys
import traceback
import warnings

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import scipy.special as ss

from .recipe import Invalid, const, numpy_value, source, weights

ROUTES = ("default", "SCIPY", "COO")      # "CPP" (deprecated, native code) only on request
TOL = 1e-3
UNSUPPORTED = ("CPP backend cannot be used", "Only the COO and SCIPY")


def deepest_frame(x):
    """file:function of the deepest CVXPY frame of an exception."""
    out = "outside cvxpy"
    root = os.path.dirname(cp.__file__)
    for f in traceback.extract_tb(x.__traceback__):
        if f.filename.startswith(root):
            out = os.path.relpath(f.filename, root).replace(os.sep, "/") + ":" + f.name
    return out


def failure(kind, route=None, form=None, x=None, **kw):
    f = {"kind": kind, "route": route, "form": form, **kw}
    if x is not None:
        f.update(exc=type(x).__name__, frame=deepest_frame(x), msg=str(x)[:160])
    return f


def signature(f):
    """What must stay the same while a recipe is shrunk."""
    return (f["kind"], f.get("route"), f.get("exc"), f.get("frame"))


def build(rec):
    X = cp.Variable(np.shape(rec["x0"]), name="X")
    e, params = X, []
    for i, st in enumerate(rec["steps"]):
        ns = {"cp": cp, "np": np, "sp": sp, "ss": ss, "e": e, f"C{i}": const(st)}
        if st.get("param"):
            c = const(st)
            ns[f"P{i}"] = p = cp.Parameter(c.shape, value=c)
            params.append((p, c))
        e = eval(source(st, i)[0], ns)
    return X, e, params


def far(a, b, tol=TOL):
    return not abs(a - b) <= tol * (1 + abs(b))


def check(rec, routes=ROUTES, tol=TOL):
    """Run one recipe. Returns {"fails": [...], "solves": n, "ablation": [...], "dcp": bool}. Raises Invalid when NumPy has no answer."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _check(rec, routes, tol)


def _check(rec, routes, tol):
    v = numpy_value(rec)
    w = weights(rec, v)
    fails, solves = [], 0
    try:
        X, e, params = build(rec)
    except Exception as x:
        return {"fails": [failure("build", x=x)], "solves": 0, "ablation": [], "dcp": None}

    # --- what CVXPY says about the expression without solving
    X.value = X0 = np.asarray(rec["x0"], float)   # never hand CVXPY a nested list: it reads lists column by column
    shape_ok = tuple(e.shape) == v.shape
    if not shape_ok:
        fails.append(failure("shape", detail=f"cvxpy {tuple(e.shape)} numpy {v.shape}"))
    try:
        val = e.value
        if tuple(np.shape(val)) != tuple(e.shape):
            fails.append(failure("value_shape", detail=f"declared {tuple(e.shape)} value {np.shape(val)}"))
        val = val.toarray() if sp.issparse(val) else np.asarray(val, float)
        if val.size == v.size and shape_ok and not np.allclose(val.reshape(v.shape), v, rtol=1e-6, atol=1e-7):
            fails.append(failure("value", detail=f"cvxpy {val.tolist()} numpy {v.tolist()}"[:300]))
    except Exception as x:
        fails.append(failure("value_raise", x=x))
    if e.is_nonneg() and v.min() < -1e-7 or e.is_nonpos() and v.max() > 1e-7:
        fails.append(failure("sign", detail=f"{e.sign} but min {v.min()} max {v.max()}"))
    dotvalue = any(f["kind"].startswith("value") for f in fails)

    convex, concave = e.is_convex(), e.is_concave()
    if not shape_ok or not (convex or concave):
        return {"fails": fails, "solves": 0, "ablation": ["dotvalue"] if dotvalue else [], "dcp": convex or concave}

    # --- what the solver gets
    want = float((w * v).sum())
    obj = cp.sum(cp.multiply(w, e))
    sense, t = (cp.Minimize if convex else cp.Maximize), cp.Variable()
    forms = {"plain": cp.Problem(sense(obj), [X == X0]),
             "epi": cp.Problem(sense(t), [obj <= t if convex else obj >= t, X == X0])}
    seen, selfcheck = {}, False
    for route in routes:
        kw = {"solver": cp.CLARABEL, **({} if route == "default" else {"canon_backend": route})}
        for form, prob in forms.items():
            for turn in range(2 if params else 1):
                if turn:                         # other parameter values in between, then the first ones again: the cached path must not remember
                    for p, c in params:
                        p.value = c * 1.7 + .3
                    try:
                        prob.solve(**kw)
                    except Exception:
                        pass
                    for p, c in params:
                        p.value = c
                try:
                    prob.solve(**kw)
                except Exception as x:
                    if any(u in str(x) for u in UNSUPPORTED):
                        continue
                    seen.setdefault(form, []).append(type(x).__name__)
                    fails.append(failure("raise", route, form, x, turn=turn))
                    continue
                solves += 1
                if prob.status != "optimal":
                    # an inaccurate status is about the solver's precision, any other one is a wrong answer: the problem is feasible and bounded
                    fails.append(failure("inaccurate" if "inaccurate" in prob.status else "status", route, form, turn=turn, detail=prob.status))
                    continue
                got = float(t.value) if form == "epi" else float(prob.solution.opt_val)
                if form == "plain" and not convex and abs(-got - want) < abs(got - want):
                    got = -got                   # some routes store the optimum of the equivalent minimisation
                seen.setdefault(form, []).append(got)
                if form == "plain" and prob.value is not None and far(float(prob.value), got, tol):
                    selfcheck = True
                if far(got, want, tol):
                    fails.append(failure("optimum", route, form, turn=turn, got=got, want=want))
    routes_differ = any(any(type(a) is not type(b) or (isinstance(a, float) and far(a, b, tol)) or (isinstance(a, str) and a != b) for a in s for b in s)
                        for s in seen.values())
    abl = [n for n, on in (("dotvalue", dotvalue), ("routes", routes_differ), ("selfcheck", selfcheck)) if on]
    return {"fails": fails, "solves": solves, "ablation": abl, "dcp": True}


def main():
    """One recipe from stdin, the result to stdout: used when native code may take the process down."""
    from . import faults
    job = json.load(sys.stdin)
    faults.apply(job.get("patch"))
    try:
        out = check(job["recipe"], job["routes"])
    except Invalid as x:
        out = {"invalid": str(x)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
