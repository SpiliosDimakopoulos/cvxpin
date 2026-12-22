"""Pinning oracle for CVXPY.  pin.py SECONDS SEED0 OUT
Build a random expression e(X) twice from one recipe: in CVXPY, and in plain NumPy written here (never CVXPY's own .value code).
 V  e.value at X=X0 equals the NumPy value.
 P  min sum(w*e) s.t. X == X0 (max when concave) has the known optimum sum(w*np_e): any gap is a compilation fault, for each backend.
 D  the same with constants given as Parameters (DPP path), solved twice with different values.
Shapes, sign, curvature reported by CVXPY are checked too (S)."""
import json, sys, time, traceback, warnings
import numpy as np, scipy.sparse as sp, scipy.special as ss
import cvxpy as cp
warnings.filterwarnings("ignore")

import os
SPARSE = bool(os.environ.get("SPARSE")); MUT = os.environ.get("MUT", "")
if MUT:   # deliberate faults: the oracle must fire on these
    from cvxpy.reductions.dcp2cone.canonicalizers import CANON_METHODS as CM
    from cvxpy.reductions.dcp2cone.canonicalizers.quad import QUAD_CANON_METHODS as QM
    def wrap(T, k, g):
        o = T[k]; T[k] = lambda *a, **kw: (lambda r: (g(r[0]), r[1]))(o(*a, **kw))
    if MUT == "cone": wrap(CM, cp.exp, lambda t: 1.1 * t)
    if MUT == "quad": wrap(QM, cp.quad_over_lin, lambda t: 1.1 * t)
class Skip(Exception): pass

def affine(r, e, v, const):
    """One random affine step: returns (cvxpy expr, numpy value, text)."""
    s, n = v.shape, v.ndim
    k = r.choice(["add", "mulc", "rmat", "lmat", "sum", "mean", "resh", "T", "perm", "idx", "fancy", "bool", "hst", "vst", "concat", "stack", "cumsum", "diff", "kron", "conv",
                  "diag", "trace", "utri", "bcast", "neg", "div", "vec", "outer", "spmul", "swap", "selfadd", "step", "einsum_trace", "smul"])
    ax = int(r.integers(n)) if n else None
    if k == "add":
        t = s if r.random() < .5 else tuple(1 if r.random() < .5 else d for d in s)
        c = r.normal(size=t).round(2); return e + const(c), v + c, f"+c{t}"
    if k == "mulc":
        t = s if r.random() < .5 else tuple(1 if r.random() < .5 else d for d in s)
        c = r.normal(size=t).round(2); return cp.multiply(const(c), e), c * v, f"*c{t}"
    if k == "smul": c = np.array(r.normal().__round__(2)); return const(c) * e, c * v, "scalar*"
    if k == "spmul" and n == 2 and SPARSE:
        c = r.normal(size=s).round(2) * (r.random(s) < .4); return cp.multiply(sp.csr_array(c), e), c * v, "*sparse"
    if k == "rmat" and n >= 1:
        c = r.normal(size=(s[-1], int(r.integers(1, 4)))).round(2); return e @ const(c), v @ c, f"@c{c.shape}"
    if k == "lmat" and n >= 1:
        d = s[-2] if n > 1 else s[0]; c = r.normal(size=(int(r.integers(1, 4)), d)).round(2); return const(c) @ e, c @ v, f"c{c.shape}@"
    if k in ("sum", "mean") and n:
        axs = r.choice([None, ax, tuple(sorted(r.permutation(n)[:2].tolist())) if n > 1 else ax], p=[.2, .5, .3]) if False else [None, ax, tuple(sorted(r.permutation(n)[:2].tolist())) if n > 1 else -1][r.integers(3)]
        kd = bool(r.integers(2)); f, g = (cp.sum, np.sum) if k == "sum" else (cp.mean, np.mean)
        return f(e, axis=axs, keepdims=kd), np.asarray(g(v, axis=axs, keepdims=kd)), f"{k}(axis={axs},kd={kd})"
    if k == "resh" and v.size:
        o = "FC"[r.integers(2)]; z = v.size; ds = [d for d in range(1, z + 1) if z % d == 0]; a = int(r.choice(ds)); b = [d for d in range(1, z // a + 1) if (z // a) % d == 0]; b = int(r.choice(b))
        t = [(z,), (a, z // a), (a, b, z // a // b)][r.integers(3)]; return cp.reshape(e, t, order=o), v.reshape(t, order=o), f"reshape({t},{o})"
    if k == "vec": o = "FC"[r.integers(2)]; return cp.vec(e, order=o), v.flatten(order=o), f"vec({o})"
    if k == "T": return e.T, v.T, "T"
    if k == "perm" and n > 1: p = r.permutation(n).tolist(); return cp.permute_dims(e, p), np.transpose(v, p), f"perm{p}"
    if k == "swap" and n > 1: a, b = r.permutation(n)[:2].tolist(); return cp.swapaxes(e, a, b), np.swapaxes(v, a, b), f"swap({a},{b})"
    if k == "idx" and n:
        ix = []
        for d in s:
            q = r.integers(5); a = int(r.integers(d)); ix.append([slice(None), a, slice(a, None), slice(None, None, -1), -1 - a][q])
        ix = tuple(ix); return e[ix], np.asarray(v[ix]), f"[{ix}]"
    if k == "step" and n: ix = (slice(None, None, [2, -1, -2][r.integers(3)]),); return e[ix], v[ix], f"[{ix}]"
    if k == "fancy" and n:
        i = r.integers(-s[0], s[0], size=int(r.integers(1, 4)))
        if n > 1 and r.random() < .5: j = r.integers(-s[1], s[1], size=i.size); return e[i, j], v[i, j], f"[{i.tolist()},{j.tolist()}]"
        return e[i], v[i], f"[{i.tolist()}]"
    if k == "bool" and n:
        m = r.random(s) < .6
        if not m.any(): raise Skip
        return e[m], v[m], f"[mask {m.astype(int).tolist()}]"
    if k in ("hst", "vst", "concat", "stack") and n:
        w = (e * 2 - 1, v * 2 - 1)
        if k == "hst": return cp.hstack([e, w[0]]), np.hstack([v, w[1]]), "hstack"
        if k == "vst": return cp.vstack([e, w[0]]), np.vstack([v, w[1]]), "vstack"
        if k == "concat": return cp.concatenate([e, w[0]], axis=ax), np.concatenate([v, w[1]], axis=ax), f"concat({ax})"
        a = int(r.integers(n + 1)); return cp.stack([e, w[0]], axis=a), np.stack([v, w[1]], axis=a), f"stack({a})"
    if k == "cumsum" and n: return cp.cumsum(e, axis=ax), np.cumsum(v, axis=ax), f"cumsum({ax})"
    if k == "diff" and n and s[ax] > 1: return cp.diff(e, axis=ax), np.diff(v, axis=ax), f"diff({ax})"
    if k == "kron" and n == 2:
        c = r.normal(size=(2, int(r.integers(1, 3)))).round(2)
        return (cp.kron(const(c), e), np.kron(c, v), "kron(c,e)") if r.random() < .5 else (cp.kron(e, const(c)), np.kron(v, c), "kron(e,c)")
    if k == "conv" and n == 1: c = r.normal(size=int(r.integers(1, 4))).round(2); return cp.convolve(const(c), e), np.convolve(c, v), "convolve"
    if k == "diag" and n in (1, 2):
        o = int(r.integers(-1, 2))
        if n == 2 and (s[0] != s[1] or s[0] < 2): raise Skip
        return cp.diag(e, o), np.diag(v, o), f"diag({o})"
    if k == "trace" and n == 2 and s[0] == s[1]: return cp.trace(e), np.asarray(np.trace(v)), "trace"
    if k == "einsum_trace" and n == 2:
        c = r.normal(size=(s[1], s[0])).round(2); return cp.trace(e @ const(c)), np.asarray(np.trace(v @ c)), "trace(e@c)"
    if k == "utri" and n == 2 and s[0] == s[1] and s[0] > 1: raise Skip  # known: cvxpy #3558
    if k == "bcast" and n < 3: t = (int(r.integers(1, 4)),) + s; return cp.broadcast_to(e, t), np.broadcast_to(v, t).copy(), f"broadcast{t}"
    if k == "outer" and n == 1: c = r.normal(size=2).round(2); return cp.outer(const(c), e), np.outer(c, v), "outer"
    if k == "neg": return -e, -v, "neg"
    if k == "div": c = (r.random(s) + .5).round(2); return e / c, v / c, "/c"
    if k == "selfadd" and n == 2 and s[0] == s[1]: return e + e.T, v + v.T, "e+e.T"
    raise Skip

def atom(r, e, v):
    """One nonlinear atom of an affine argument: (expr, value, text, +1 convex / -1 concave)."""
    n, s = v.ndim, v.shape
    ax = [None, int(r.integers(n)) if n else None][r.integers(2)]; kd = bool(r.integers(2)) and ax is not None
    ex, vx = cp.abs(e) + .5, np.abs(v) + .5                                   # convex positive argument, only for increasing convex atoms
    pe, pv = e - float(v.min()) + .7, v - v.min() + .7                         # affine and positive at the pinned point
    K = dict(axis=ax, keepdims=kd); q = float(r.choice([1.5, 2, 3, 4])); c = r.normal(size=s).round(2)
    T = {
     "abs": lambda: (cp.abs(e), np.abs(v), 1), "square": lambda: (cp.square(e), v**2, 1), "exp": lambda: (cp.exp(e / 4), np.exp(v / 4), 1),
     "norm1": lambda: (cp.norm1(e, **K), np.abs(v).sum(**K), 1), "norm_inf": lambda: (cp.norm_inf(e, **K), np.abs(v).max(**K), 1),
     "norm2": lambda: (cp.norm(e, 2, **K) if n == 1 or ax is not None else cp.norm(cp.vec(e, order="F"), 2), np.sqrt((v**2).sum(**(K if n > 1 else dict(axis=ax, keepdims=kd)))), 1),
     "pnorm": lambda: (cp.pnorm(e, q, **K), (np.abs(v)**q).sum(**K)**(1 / q), 1), "max": lambda: (cp.max(e, **K), v.max(**K), 1), "min": lambda: (cp.min(e, **K), v.min(**K), -1),
     "lse": lambda: (cp.log_sum_exp(e, **K), ss.logsumexp(v, **K), 1), "maximum": lambda: (cp.maximum(e, c, 0.1), np.maximum(np.maximum(v, c), .1), 1),
     "minimum": lambda: (cp.minimum(e, c), np.minimum(v, c), -1), "huber": lambda: (cp.huber(e, .8), np.where(np.abs(v) <= .8, v**2, 1.6 * np.abs(v) - .64), 1),
     "logistic": lambda: (cp.logistic(e), np.logaddexp(0, v), 1), "log": lambda: (cp.log(pe), np.log(pv), -1), "sqrt": lambda: (cp.sqrt(pe), np.sqrt(pv), -1),
     "entr": lambda: (cp.entr(pe), -pv * np.log(pv), -1), "inv": lambda: (cp.inv_pos(pe), 1 / pv, 1), "pow": lambda: (cp.power(pe, q), pv**q, 1),
     "pow_neg": lambda: (cp.power(pe, -1.5), pv**-1.5, 1), "pow_frac": lambda: (cp.power(pe, .3), pv**.3, -1), "log1p": lambda: (cp.log1p(pe), np.log1p(pv), -1),
     "xexp": lambda: (cp.xexp(pe / 4), pv / 4 * np.exp(pv / 4), 1), "kl": lambda: (cp.kl_div(pe, pe + 1 + 0 * e), ss.kl_div(pv, pv + 1), 1), "rel": lambda: (cp.rel_entr(pe, 2 * pe + 1), ss.rel_entr(pv, 2 * pv + 1), 1),
     "sumsq": lambda: (cp.sum_squares(e, **K), (v**2).sum(**K), 1), "qol": lambda: (cp.quad_over_lin(e, 2.5, **K), (v**2).sum(**K) / 2.5, 1),
     "sum_largest": lambda: (cp.sum_largest(e, min(2, v.size)), np.sort(v, None)[-2:].sum(), 1), "sum_smallest": lambda: (cp.sum_smallest(e, min(2, v.size)), np.sort(v, None)[:2].sum(), -1),
     "sum_largest_frac": lambda: (cp.sum_largest(e, 1.5), np.sort(v, None)[-1] + .5 * np.sort(v, None)[-2], 1),
     "ptp": lambda: (cp.ptp(e, **K), np.ptp(v, **K), 1), "std": lambda: (cp.std(e, **K), v.std(**K), 1), "var": lambda: (cp.var(e), v.var(), 1),
     "geo": lambda: (cp.geo_mean(cp.vec(pe, order="F")), np.exp(np.log(pv).mean()), -1), "geo_ax": lambda: (cp.geo_mean(pe, **K), np.exp(np.log(pv).mean(**K)), -1),
     "harm": lambda: (cp.harmonic_mean(cp.vec(pe, order="F")), 1 / (1 / pv).mean(), -1), "cummax": lambda: (cp.cummax(e, axis=ax or 0), np.maximum.accumulate(v, axis=ax or 0), 1),
     "dotsort": lambda: (cp.dotsort(cp.vec(e, order="F"), c.flatten()), np.dot(np.sort(v, None), np.sort(c, None)), 1), "pos": lambda: (cp.pos(e), np.maximum(v, 0), 1), "neg": lambda: (cp.neg(e), np.maximum(-v, 0), 1),
     "comp_sq": lambda: (cp.square(ex), vx**2, 1), "comp_lse": lambda: (cp.log_sum_exp(ex, **K), ss.logsumexp(vx, **K), 1), "comp_pnorm": lambda: (cp.pnorm(ex, q, **K), (vx**q).sum(**K)**(1 / q), 1),
     "tv": lambda: (cp.tv(e), np.abs(np.diff(v)).sum(), 1) if n == 1 and s[0] > 1 else 1 / 0,
     "scalene": lambda: (cp.scalene(e, 1.3, .4), 1.3 * np.maximum(v, 0) + .4 * np.maximum(-v, 0), 1), "loggamma": lambda: 1 / 0,
     "nuc": lambda: (cp.normNuc(e), np.linalg.norm(v, "nuc"), 1), "sigma": lambda: (cp.sigma_max(e), np.linalg.norm(v, 2), 1), "fro": lambda: (cp.norm(e, "fro"), np.linalg.norm(v), 1),
     "lmax": lambda: (cp.lambda_max(e @ np.eye(s[0]) + e.T), np.linalg.eigvalsh(v + v.T)[-1], 1), "mixed": lambda: (cp.mixed_norm(e, 2, 1), np.sqrt((v**2).sum(1)).sum(), 1),
     "qf": lambda: (cp.quad_form(cp.vec(e, order="F"), np.diag(np.abs(c).flatten()) + .1), v.flatten("F") @ (np.diag(np.abs(c).flatten()) + .1) @ v.flatten("F"), 1),
     "prod_affine": lambda: (e + 0, v + 0., 1)}
    k = str(r.choice([x for x in T if x != "loggamma"]))
    if k in ("nuc", "sigma", "fro", "mixed") and n != 2 or k == "lmax" and (n != 2 or s[0] != s[1]) or k == "sum_largest_frac" and v.size < 2 or k in ("cummax",) and (n == 0 or n > 2): raise Skip
    a, b, cv = T[k](); return a, np.asarray(b, float), f"{k}(axis={ax},kd={kd},q={q})", cv

BACK = [None, "CPP", "SCIPY", "COO"]
def case(seed, params=False):
    r = np.random.default_rng(seed); n = int(r.choice([0, 1, 2, 3, 4], p=[.05, .25, .4, .22, .08]))
    s = tuple(int(x) for x in r.integers(1, 4, size=n)); X = cp.Variable(s, name="X"); X0 = r.normal(size=s).round(2) * 1.5
    plist = []
    def const(c):
        if not params: return c
        p = cp.Parameter(np.shape(c)); plist.append((p, np.asarray(c, float))); return p
    e, v, log = X + 0, np.asarray(X0, float), [f"X{s}"]
    def chain(m, e, v):
        for _ in range(m):
            for _ in range(20):
                st = r.bit_generator.state; np_ = len(plist)
                try: e2, v2, t = affine(r, e, v, const)
                except Skip: del plist[np_:]; continue
                if v2.size > 60 or v2.size == 0: del plist[np_:]; continue
                e, v = e2, np.asarray(v2, float); log.append(t); break
        return e, v
    e, v = chain(int(r.integers(0, 4)), e, v); cv = 0
    for _ in range(20):
        try: e, v, t, cv = atom(r, e, v); log.append(t); break
        except (Skip, ZeroDivisionError): continue
    if cv == 0: raise Skip
    if r.random() < .5: params, was = False, params; e, v = chain(1, e, v)
    return X, X0, e, v, log, cv, plist, r

def run(seed, params, f, stat):
    log = ["?"]
    try:
        try: X, X0, e, v, log, cv, plist, r = case(seed, params)
        except Skip: return
        except Exception as x:
            # building the expression failed: only interesting when NumPy accepts it; recorded by message for triage
            k = f"build {type(x).__name__}: {str(x)[:90]}"; stat[k] = stat.get(k, 0) + 1
            if stat[k] == 1: f.write(json.dumps({"seed": seed, "params": params, "kind": k, "tb": traceback.format_exc()[-700:]}) + "\n"); f.flush()
            return
        stat["cases"] = stat.get("cases", 0) + 1
        for p, c in plist: p.value = c
        X.value = X0; out = []
        if tuple(e.shape) != v.shape: out.append(("S shape", f"{e.shape} np {v.shape}"))
        try: val = e.value
        except Exception as x: out.append((f"V raise {type(x).__name__} {str(x)[:50]}", traceback.format_exc()[-300:])); val = v
        if tuple(np.shape(val)) != tuple(e.shape): out.append(("V shape", f"declared {e.shape} value {np.shape(val)}"))
        val = val.toarray() if sp.issparse(val) else np.asarray(val, float)
        if tuple(e.shape) == v.shape and val.size == v.size and not np.allclose(val.reshape(v.shape), v, rtol=1e-6, atol=1e-7): out.append(("V value", f"cvxpy {val.tolist()} numpy {v.tolist()}"))
        if e.is_nonneg() and v.min() < -1e-7 or e.is_nonpos() and v.max() > 1e-7: out.append(("S sign", f"{e.sign} {v.min()} {v.max()}"))
        if tuple(e.shape) == v.shape and (e.is_convex() or e.is_concave()):
            w = (r.random(v.shape) + .2).round(2); want = float((w * v).sum()); obj = cp.sum(cp.multiply(w, e))
            sense, t = (cp.Minimize if e.is_convex() else cp.Maximize), cp.Variable()
            # Problem.value is recomputed from the atoms' own .value, so it proves nothing: read the solver's optimum and an epigraph variable
            plain, epi = cp.Problem(sense(obj), [X == X0]), cp.Problem(sense(t), [obj <= t if e.is_convex() else obj >= t, X == X0])
            for b in BACK:
                for nm, pr in (("plain", plain), ("epi", epi)):
                    for turn in ((0, 1) if plist else (0,)):
                        if turn:   # D: other parameter values in between, then the original ones again
                            for p, c in plist: p.value = c * 1.7 + .3
                            try: pr.solve(solver=cp.CLARABEL, **({"canon_backend": b} if b else {}))
                            except Exception: pass
                            for p, c in plist: p.value = c
                        try: pr.solve(solver=cp.CLARABEL, **({"canon_backend": b} if b else {}))
                        except Exception as x:
                            m = str(x)
                            if "CPP backend cannot be used" in m or "Only the COO and SCIPY" in m: stat["cpp unsupported"] = stat.get("cpp unsupported", 0) + 1
                            else: out.append((f"P {b} raise {type(x).__name__} {m[:50]}", traceback.format_exc()[-400:]))
                            continue
                        stat["solves"] = stat.get("solves", 0) + 1
                        if pr.status != "optimal": out.append((f"P {b} {nm} status {pr.status}", "")); continue
                        got = float(t.value) if nm == "epi" else float(pr.solution.opt_val)
                        if nm == "plain" and not e.is_convex() and abs(-got - want) < abs(got - want): got = -got
                        if abs(got - want) > 1e-3 * (1 + abs(want)): out.append((f"P {b} {nm} optimum turn{turn}", f"{got} want {want}"))
        elif not (e.is_convex() or e.is_concave()): stat["not dcp"] = stat.get("not dcp", 0) + 1
        at = next((t.split("(")[0] for t in reversed(log) if "(axis=" in t and ",q=" in t), "?")
        for k, d in out:
            key = f"{k} | {at}"; stat[key] = stat.get(key, 0) + 1
            if stat[key] <= 4: f.write(json.dumps({"seed": seed, "params": params, "kind": key, "detail": d[:500], "recipe": log}) + "\n"); f.flush()
    except Exception as x:
        k = f"harness {type(x).__name__}: {str(x)[:90]}"; stat[k] = stat.get(k, 0) + 1
        if stat[k] == 1: f.write(json.dumps({"seed": seed, "kind": k, "recipe": log, "tb": traceback.format_exc()[-900:]}) + "\n"); f.flush()

if __name__ == "__main__":
    end, seed, stat = time.time() + float(sys.argv[1]), int(sys.argv[2]), {}
    with open(sys.argv[3], "a") as f:
        while time.time() < end: run(seed, seed % 3 == 0, f, stat); seed += 1
    print(json.dumps(stat))
