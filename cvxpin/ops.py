"""The operations the fuzzer knows.

Every operation is a pair of source templates, one for CVXPY (acting on `e`) and one for NumPy (acting on `v`). The oracle evaluates these
templates and the script writer prints the same ones, so the script a user gets is exactly what was tested. The NumPy side never touches
CVXPY's own `.value`: that would let a CVXPY fault agree with itself.

In a template `{c}` is the constant of the step (an array, or a cp.Parameter on the CVXPY side); every other `{name}` is a literal argument.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

MAX_SIZE = 60


@dataclass(frozen=True)
class Op:
    name: str
    cvx: str
    num: str
    propose: Callable            # (rng, v) -> dict of arguments, or None when the op does not apply to v
    curv: int = 0                # 0 affine, +1 convex, -1 concave
    param: bool = False          # may the constant be a cp.Parameter?
    fit: Optional[Callable] = None   # (args, v) -> args adapted to an input of another shape (used while shrinking)


OPS = {}


def op(name, cvx, num, propose=lambda r, v: {}, **kw):
    OPS[name] = Op(name, cvx, num, propose, **kw)


def when(test, make=lambda r, v: {}):
    return lambda r, v: make(r, v) if test(v) else None


def normal(r, shape):
    return r.normal(size=shape).round(2)


def bcast_const(r, v):
    """A constant of the shape of v, or with some axes of length 1."""
    s = v.shape if r.random() < .5 else tuple(1 if r.random() < .5 else d for d in v.shape)
    return {"c": normal(r, s)}


def fit_bcast(a, v):
    c = np.asarray(a["c"])
    while c.ndim > v.ndim:
        c = c[0]
    for i in range(1, c.ndim + 1):
        if c.shape[-i] > v.shape[-i]:
            c = np.take(c, range(v.shape[-i]), axis=c.ndim - i)
    return {**a, "c": c}


def fit_crop(rows, cols=None):
    """Crop the constant: rows(v), cols(v) give the length its axes must have (None = leave)."""
    def fit(a, v):
        c = np.asarray(a["c"])
        if rows(v) is not None:
            c = c[:rows(v)]
        if cols and cols(v) is not None:
            c = c[:, :cols(v)]
        return {**a, "c": c}
    return fit


def axis_kw(r, v, two=False):
    """axis / keepdims as source text."""
    n = v.ndim
    choices = [None] + ([int(r.integers(n))] if n else [])
    if two and n > 1:
        choices.append(tuple(sorted(int(i) for i in r.permutation(n)[:2])))
    ax = choices[r.integers(len(choices))]
    return {"axis": ax, "kd": bool(r.integers(2)) and (ax is not None or (two and n > 0))}


def fit_axis(a, v):
    a = dict(a)
    if isinstance(a["axis"], (tuple, list)):
        a["axis"] = tuple(i for i in a["axis"] if i < v.ndim) or None
    elif a["axis"] is not None and a["axis"] >= v.ndim:
        a["axis"] = v.ndim - 1 if v.ndim else None
    return a


AX = "axis={axis}, keepdims={kd}"
dim = lambda n: (lambda v: v.ndim == n)
some = lambda v: v.ndim >= 1
square = lambda v: v.ndim == 2 and v.shape[0] == v.shape[1]
one_axis = lambda r, v: {"x": int(r.integers(v.ndim))}

# --- affine -------------------------------------------------------------------------------------------------------------------------------
op("add", "e + {c}", "v + {c}", bcast_const, param=True, fit=fit_bcast)
op("mul", "cp.multiply({c}, e)", "{c} * v", bcast_const, param=True, fit=fit_bcast)
op("scale", "{c} * e", "{c} * v", lambda r, v: {"c": normal(r, ())}, param=True)
op("div", "e / {c}", "v / {c}", lambda r, v: {"c": (r.random(v.shape) + .5).round(2)}, fit=fit_bcast)
op("neg", "-e", "-v")
op("sparse_mul", "cp.multiply(sp.csr_array({c}), e)", "{c} * v",
   when(dim(2), lambda r, v: {"c": normal(r, v.shape) * (r.random(v.shape) < .4)}), fit=fit_bcast)
op("matmul_right", "e @ {c}", "v @ {c}", when(some, lambda r, v: {"c": normal(r, (v.shape[-1], int(r.integers(1, 4))))}), param=True,
   fit=fit_crop(lambda v: v.shape[-1]))
LEFT = lambda v: v.shape[-2] if v.ndim > 1 else v.shape[0]
op("matmul_left", "{c} @ e", "{c} @ v", when(some, lambda r, v: {"c": normal(r, (int(r.integers(1, 4)), LEFT(v)))}), param=True,
   fit=fit_crop(lambda v: None, LEFT))
op("sparse_left", "sp.csr_array({c}) @ e", "{c} @ v",
   when(dim(2), lambda r, v: {"c": normal(r, (2, v.shape[0])) * (r.random((2, v.shape[0])) < .6)}), fit=fit_crop(lambda v: None, LEFT))
op("sum", f"cp.sum(e, {AX})", f"np.sum(v, {AX})", when(some, lambda r, v: axis_kw(r, v, True)), fit=fit_axis)
op("mean", f"cp.mean(e, {AX})", f"np.mean(v, {AX})", when(some, lambda r, v: axis_kw(r, v, True)), fit=fit_axis)


def reshape_args(r, v):
    pick = lambda z: int(r.choice([d for d in range(1, z + 1) if z % d == 0]))
    z = v.size
    a = pick(z)
    b = pick(z // a)
    return {"t": [(z,), (a, z // a), (a, b, z // a // b)][r.integers(3)], "o": "FC"[r.integers(2)]}


def fit_reshape(a, v):
    t = tuple(a["t"])
    return a if np.prod(t) == v.size else {**a, "t": (1,) * (len(t) - 1) + (v.size,) if t[0] == 1 else (v.size,) + (1,) * (len(t) - 1)}


op("reshape", "cp.reshape(e, {t}, order={o!r})", "v.reshape({t}, order={o!r})", reshape_args, fit=fit_reshape)
op("vec", "cp.vec(e, order={o!r})", "v.flatten(order={o!r})", lambda r, v: {"o": "FC"[r.integers(2)]})
op("transpose", "e.T", "v.T")
op("permute", "cp.permute_dims(e, {p})", "np.transpose(v, {p})", when(lambda v: v.ndim > 1, lambda r, v: {"p": [int(i) for i in r.permutation(v.ndim)]}))
op("swapaxes", "cp.swapaxes(e, {p[0]}, {p[1]})", "np.swapaxes(v, {p[0]}, {p[1]})",
   when(lambda v: v.ndim > 1, lambda r, v: {"p": [int(i) for i in r.permutation(v.ndim)[:2]]}))


def index_args(r, v):
    def one(d):
        a = int(r.integers(d))
        return [":", str(a), f"{a}:", "::-1", str(-1 - a)][r.integers(5)]
    return {"i": ", ".join(one(d) for d in v.shape)}


def fancy_args(r, v):
    s = v.shape
    i = r.integers(-s[0], s[0], size=int(r.integers(1, 4)))
    if v.ndim > 1 and r.random() < .5:
        return {"i": f"{i.tolist()}, {r.integers(-s[1], s[1], size=i.size).tolist()}"}
    return {"i": str(i.tolist())}


op("index", "e[{i}]", "v[{i}]", when(some, index_args))
op("step", "e[{i}]", "v[{i}]", when(some, lambda r, v: {"i": ["::2", "::-1", "::-2"][r.integers(3)]}))
op("fancy", "e[{i}]", "v[{i}]", when(some, fancy_args))
op("mask", "e[{c}]", "v[{c}]", when(some, lambda r, v: (lambda m: {"c": m} if m.any() else None)(r.random(v.shape) < .6)), fit=fit_bcast)
op("hstack", "cp.hstack([e, 2 * e - 1])", "np.hstack([v, 2 * v - 1])", when(some))
op("vstack", "cp.vstack([e, 2 * e - 1])", "np.vstack([v, 2 * v - 1])", when(some))
op("concat", "cp.concatenate([e, 2 * e - 1], axis={x})", "np.concatenate([v, 2 * v - 1], axis={x})", when(some, one_axis))
op("stack", "cp.stack([e, 2 * e - 1], axis={x})", "np.stack([v, 2 * v - 1], axis={x})", when(some, lambda r, v: {"x": int(r.integers(v.ndim + 1))}))
op("cumsum", "cp.cumsum(e, axis={x})", "np.cumsum(v, axis={x})", when(some, one_axis))
op("diff", "cp.diff(e, axis={x})", "np.diff(v, axis={x})", when(some, lambda r, v: (lambda a: a if v.shape[a["x"]] > 1 else None)(one_axis(r, v))))
KRON = when(dim(2), lambda r, v: {"c": normal(r, (2, int(r.integers(1, 3))))})
op("kron_left", "cp.kron({c}, e)", "np.kron({c}, v)", KRON, param=True)
op("kron_right", "cp.kron(e, {c})", "np.kron(v, {c})", KRON, param=True)
op("convolve", "cp.convolve({c}, e)", "np.convolve({c}, v)", when(dim(1), lambda r, v: {"c": normal(r, int(r.integers(1, 4)))}), param=True)
op("outer", "cp.outer({c}, e)", "np.outer({c}, v)", when(dim(1), lambda r, v: {"c": normal(r, 2)}), param=True)
op("diag", "cp.diag(e, {k})", "np.diag(v, {k})", when(lambda v: v.ndim == 1 or square(v) and v.shape[0] > 1, lambda r, v: {"k": int(r.integers(-1, 2))}))
op("trace", "cp.trace(e)", "np.trace(v)", when(square))
op("trace_mul", "cp.trace(e @ {c})", "np.trace(v @ {c})", when(dim(2), lambda r, v: {"c": normal(r, v.shape[::-1])}), param=True,
   fit=fit_crop(lambda v: v.shape[1], lambda v: v.shape[0]))
op("upper_tri", "cp.upper_tri(e)", "v[np.triu_indices(v.shape[0], 1)]", when(lambda v: square(v) and v.shape[0] > 1))
op("broadcast_to", "cp.broadcast_to(e, {t})", "np.broadcast_to(v, {t})", when(lambda v: v.ndim < 3, lambda r, v: {"t": (int(r.integers(1, 4)),) + v.shape}),
   fit=lambda a, v: {"t": (a["t"][0],) + v.shape})
op("add_transpose", "e + e.T", "v + v.T", when(square))
AFFINE = [k for k in OPS]
OPTIONAL = {"upper_tri"}     # known open fault (#3558): only with --upper-tri

# --- nonlinear ----------------------------------------------------------------------------------------------------------------------------
SHIFT = lambda r, v: {"a": round(.7 - float(v.min()), 2)}            # e + a is positive at the pinned point
SHIFT_AX = lambda r, v: {**SHIFT(r, v), **axis_kw(r, v)}


def pnorm_args(r, v):
    q, a = float(r.choice([1.5, 2, 3, 4])), axis_kw(r, v)
    return {"q": q, **(a if q == 2 else {"axis": None, "kd": False})}       # CVXPY documents axis for p = 2 only


SAME = lambda r, v: {"c": normal(r, v.shape)}
two = lambda v: v.size >= 2
A = "(v + {a})"

op("abs", "cp.abs(e)", "np.abs(v)", curv=1)
op("square", "cp.square(e)", "v ** 2", curv=1)
op("exp", "cp.exp(e / 4)", "np.exp(v / 4)", curv=1)
op("norm1", f"cp.norm1(e, {AX})", f"np.abs(v).sum({AX})", axis_kw, curv=1, fit=fit_axis)
op("norm_inf", f"cp.norm_inf(e, {AX})", f"np.abs(v).max({AX})", axis_kw, curv=1, fit=fit_axis)
op("norm2_axis", f"cp.norm(e, 2, {AX})", f"np.sqrt((v ** 2).sum({AX}))",
   lambda r, v: (lambda a: a if v.ndim == 1 or a["axis"] is not None else None)(axis_kw(r, v)), curv=1, fit=fit_axis)
op("norm2", "cp.norm(cp.vec(e, order='F'), 2)", "np.sqrt((v ** 2).sum())", curv=1)
op("pnorm", f"cp.pnorm(e, {{q}}, {AX})", f"(np.abs(v) ** {{q}}).sum({AX}) ** (1 / {{q}})", pnorm_args, curv=1, fit=fit_axis)
op("max", f"cp.max(e, {AX})", f"v.max({AX})", axis_kw, curv=1, fit=fit_axis)
op("min", f"cp.min(e, {AX})", f"v.min({AX})", axis_kw, curv=-1, fit=fit_axis)
op("log_sum_exp", f"cp.log_sum_exp(e, {AX})", f"ss.logsumexp(v, {AX})", axis_kw, curv=1, fit=fit_axis)
op("maximum", "cp.maximum(e, {c}, 0.1)", "np.maximum(np.maximum(v, {c}), 0.1)", SAME, curv=1, fit=fit_bcast)
op("minimum", "cp.minimum(e, {c})", "np.minimum(v, {c})", SAME, curv=-1, fit=fit_bcast)
op("huber", "cp.huber(e, 0.8)", "np.where(np.abs(v) <= 0.8, v ** 2, 1.6 * np.abs(v) - 0.64)", curv=1)
op("logistic", "cp.logistic(e)", "np.logaddexp(0, v)", curv=1)
op("log", "cp.log(e + {a})", f"np.log{A}", SHIFT, curv=-1)
op("log1p", "cp.log1p(e + {a})", f"np.log1p{A}", SHIFT, curv=-1)
op("sqrt", "cp.sqrt(e + {a})", f"np.sqrt{A}", SHIFT, curv=-1)
op("entr", "cp.entr(e + {a})", f"-{A} * np.log{A}", SHIFT, curv=-1)
op("inv_pos", "cp.inv_pos(e + {a})", f"1 / {A}", SHIFT, curv=1)
op("power", "cp.power(e + {a}, {q})", f"{A} ** {{q}}", lambda r, v: {**SHIFT(r, v), "q": float(r.choice([1.5, 2, 3, 4, -1.5]))}, curv=1)
op("power_frac", "cp.power(e + {a}, 0.3)", f"{A} ** 0.3", SHIFT, curv=-1)
op("xexp", "cp.xexp((e + {a}) / 4)", f"{A} / 4 * np.exp({A} / 4)", SHIFT, curv=1)
op("kl_div", "cp.kl_div(e + {a}, e + {a} + 1)", f"ss.kl_div({A}, {A} + 1)", SHIFT, curv=1)
op("rel_entr", "cp.rel_entr(e + {a}, 2 * e + 2 * {a} + 1)", f"ss.rel_entr({A}, 2 * {A} + 1)", SHIFT, curv=1)
op("sum_squares", f"cp.sum_squares(e, {AX})", f"(v ** 2).sum({AX})", axis_kw, curv=1, fit=fit_axis)
op("quad_over_lin", f"cp.quad_over_lin(e, 2.5, {AX})", f"(v ** 2).sum({AX}) / 2.5", axis_kw, curv=1, fit=fit_axis)
op("sum_largest", "cp.sum_largest(e, 2)", "np.sort(v, None)[-2:].sum()", when(two), curv=1)
op("sum_smallest", "cp.sum_smallest(e, 2)", "np.sort(v, None)[:2].sum()", when(two), curv=-1)
op("sum_largest_frac", "cp.sum_largest(e, 1.5)", "np.sort(v, None)[-1] + 0.5 * np.sort(v, None)[-2]", when(two), curv=1)
op("ptp", f"cp.ptp(e, {AX})", f"np.ptp(v, {AX})", axis_kw, curv=1, fit=fit_axis)
op("std", f"cp.std(e, {AX})", f"v.std({AX})", axis_kw, curv=1, fit=fit_axis)
op("var", "cp.var(e)", "v.var()", curv=1)
op("geo_mean", "cp.geo_mean(cp.vec(e + {a}, order='F'))", f"np.exp(np.log{A}.mean())", SHIFT, curv=-1)
op("geo_mean_axis", f"cp.geo_mean(e + {{a}}, {AX})", f"np.exp(np.log{A}.mean({AX}))", SHIFT_AX, curv=-1, fit=fit_axis)
op("harmonic_mean", "cp.harmonic_mean(cp.vec(e + {a}, order='F'))", f"1 / (1 / {A}).mean()", SHIFT, curv=-1)
op("cummax", "cp.cummax(e, axis={x})", "np.maximum.accumulate(v, axis={x})", when(lambda v: v.ndim in (1, 2), one_axis), curv=1)
op("dotsort", "cp.dotsort(cp.vec(e, order='F'), {c})", "np.dot(np.sort(v, None), np.sort({c}))", lambda r, v: {"c": normal(r, v.size)}, curv=1,
   fit=fit_crop(lambda v: v.size))
op("pos", "cp.pos(e)", "np.maximum(v, 0)", curv=1)
op("neg_part", "cp.neg(e)", "np.maximum(-v, 0)", curv=1)
op("scalene", "cp.scalene(e, 1.3, 0.4)", "1.3 * np.maximum(v, 0) + 0.4 * np.maximum(-v, 0)", curv=1)
op("tv", "cp.tv(e)", "np.abs(np.diff(v)).sum()", when(lambda v: v.ndim == 1 and v.size > 1), curv=1)
op("norm_nuc", "cp.normNuc(e)", "np.linalg.norm(v, 'nuc')", when(dim(2)), curv=1)
op("sigma_max", "cp.sigma_max(e)", "np.linalg.norm(v, 2)", when(dim(2)), curv=1)
op("norm_fro", "cp.norm(e, 'fro')", "np.linalg.norm(v)", when(dim(2)), curv=1)
op("mixed_norm", "cp.mixed_norm(e, 2, 1)", "np.sqrt((v ** 2).sum(1)).sum()", when(dim(2)), curv=1)
op("lambda_max", "cp.lambda_max(e + e.T)", "np.linalg.eigvalsh(v + v.T)[-1]", when(square), curv=1)
op("quad_form", "cp.quad_form(cp.vec(e, order='F'), {c})", "v.flatten('F') @ {c} @ v.flatten('F')",
   lambda r, v: {"c": (np.diag(np.abs(normal(r, v.size))) + .1).round(2)}, curv=1, fit=fit_crop(lambda v: v.size, lambda v: v.size))
B = "(np.abs(v) + 0.5)"
op("square_of_abs", "cp.square(cp.abs(e) + 0.5)", f"{B} ** 2", curv=1)
op("lse_of_abs", f"cp.log_sum_exp(cp.abs(e) + 0.5, {AX})", f"ss.logsumexp({B}, {AX})", axis_kw, curv=1, fit=fit_axis)
op("pnorm_of_abs", f"cp.pnorm(cp.abs(e) + 0.5, {{q}}, {AX})", f"({B} ** {{q}}).sum({AX}) ** (1 / {{q}})", pnorm_args, curv=1, fit=fit_axis)
ATOMS = [k for k in OPS if OPS[k].curv]
