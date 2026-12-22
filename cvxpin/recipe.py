"""A test case is plain JSON data, not a seed:

  {"x0": nested list, "steps": [{"op": "diag", "k": 1}, {"op": "add", "c": [[..]], "param": true}, ..], "w": nested list or null}

The variable X has the shape of x0 and is pinned to it. Data can be shrunk, stored and replayed after the generator has changed."""
import json

import numpy as np
import scipy.sparse as sp
import scipy.special as ss

from .ops import AFFINE, ATOMS, MAX_SIZE, OPS, OPTIONAL


class Invalid(Exception):
    """The recipe has no finite NumPy value of a reasonable size, so there is nothing to compare with."""


def literal(args, i, name="C"):
    return {**{k: (tuple(v) if isinstance(v, list) and k == "t" else v) for k, v in args.items() if k not in ("op", "param")}, "c": f"{name}{i}"}


def source(step, i):
    """(CVXPY source, NumPy source) of step number i."""
    o = OPS[step["op"]]
    return o.cvx.format(**literal(step, i, "P" if step.get("param") else "C")), o.num.format(**literal(step, i))


def const(step):
    c = step.get("c")
    return None if c is None else np.asarray(c) if np.asarray(c).dtype == bool else np.asarray(c, float)


def apply_numpy(step, i, v):
    ns = {"np": np, "ss": ss, "v": v, f"C{i}": const(step)}
    try:
        with np.errstate(all="ignore"):
            out = np.asarray(eval(source(step, i)[1], ns), float)
    except Exception as x:
        raise Invalid(f"NumPy: {type(x).__name__}: {x}") from None
    if not 0 < out.size <= MAX_SIZE or not np.isfinite(out).all():
        raise Invalid("empty, too large or not finite")
    return out


def numpy_value(rec):
    v = np.asarray(rec["x0"], float)
    for i, st in enumerate(rec["steps"]):
        v = apply_numpy(st, i, v)
    return v


def weights(rec, v):
    return np.ones(v.shape) if rec.get("w") is None else np.asarray(rec["w"], float)


def plain(x):
    """To JSON types."""
    if isinstance(x, dict):
        return {k: plain(y) for k, y in x.items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (tuple, list)):
        return [plain(y) for y in x]
    return x.item() if isinstance(x, np.generic) else x


def ops_of(rec):
    return [s["op"] for s in rec["steps"]]


def generate(seed, upper_tri=False, only=None):
    """The random case of a seed. NumPy only: CVXPY cannot influence what is generated."""
    r = np.random.default_rng(seed)
    n = int(r.choice(5, p=[.05, .25, .4, .22, .08]))
    v = (r.normal(size=tuple(int(d) for d in r.integers(1, 4, size=n))) * 1.5).round(2)
    rec = {"x0": plain(np.asarray(v)), "steps": []}
    params = r.random() < 1 / 3
    affine = [k for k in AFFINE if upper_tri or k not in OPTIONAL]

    def add(names, v, param):
        for _ in range(40):
            o = OPS[str(r.choice(names))]
            args = o.propose(r, v)
            if args is None:
                continue
            step = plain({"op": o.name, **args, **({"param": True} if param and o.param else {})})
            try:
                w = apply_numpy(step, len(rec["steps"]), v)
            except Invalid:
                continue
            rec["steps"].append(step)
            return w
        return v

    v = np.asarray(v, float)
    for _ in range(int(r.integers(0, 4))):
        v = add(affine, v, params)
    v = add(only or ATOMS, v, False)
    if r.random() < .5:
        v = add(affine, v, False)
    rec["w"] = plain((r.random(v.shape) + .2).round(2))
    return rec


def refit(rec):
    """Adapt constants and weights after a step or an axis was removed; Invalid when that is impossible."""
    v, steps = np.asarray(rec["x0"], float), []
    for i, st in enumerate(rec["steps"]):
        fit = OPS[st["op"]].fit
        if fit:
            args = {k: x for k, x in st.items() if k not in ("op", "param")}
            try:
                st = {**st, **plain(fit(args, v))}
            except (IndexError, ValueError) as x:
                raise Invalid(str(x)) from None
        v = apply_numpy(st, i, v)
        steps.append(st)
    w = rec.get("w")
    if w is not None and np.shape(w) != v.shape:
        w = None
    return {"x0": rec["x0"], "steps": steps, "w": w}


def array_src(a):
    a = np.asarray(a)
    return f"np.array({json.dumps(a.tolist()).replace('true', 'True').replace('false', 'False')})"


def script(rec, route=None, form="epi", kind="optimum", patch=None):
    """A standalone script that shows the failure with CVXPY and NumPy only."""
    v = numpy_value(rec)
    L = ["import cvxpy as cp", "import numpy as np"]
    body = " ".join(" ".join(source(s, i)) for i, s in enumerate(rec["steps"]))
    if "sp." in body:
        L.append("import scipy.sparse as sp")
    if "ss." in body:
        L.append("import scipy.special as ss")
    L += ["", f"X0 = {array_src(rec['x0'])}", f"X = cp.Variable({np.shape(rec['x0'])})", "e, v = X, X0        # the same expression in CVXPY and in NumPy"]
    for i, st in enumerate(rec["steps"]):
        if "c" in st:
            L.append(f"C{i} = {array_src(st['c'])}")
            if st.get("param"):
                L.append(f"P{i} = cp.Parameter(C{i}.shape, value=C{i})")
        a, b = source(st, i)
        L += [f"e = {a}", f"v = {b}"]
    if kind.startswith("value") or kind == "shape":
        L += ["", "X.value = X0", 'print("CVXPY", e.shape, e.value)', 'print("NumPy", np.shape(v), v)']
        return "\n".join(L) + "\n"
    if rec.get("w") is None:
        L += ["", "obj, want = cp.sum(e), np.sum(v)"]
    else:
        L += ["", f"w = {array_src(rec['w'])}", "obj, want = cp.sum(cp.multiply(w, e)), np.sum(w * v)"]
    kw = "solver=cp.CLARABEL" + (f", canon_backend={route!r}" if route else "")
    if form == "epi":
        L += ["t = cp.Variable()", "convex = e.is_convex()",
              "p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])"]
        got = "t.value"
    else:
        L += ["p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])"]
        got = "p.solution.opt_val"
    L += [f"p.solve({kw})", f'print("cvxpy", cp.__version__, p.status)', f'print("solver optimum:", {got}, " true optimum (NumPy, X is pinned):", want)']
    return "\n".join(L) + "\n"
