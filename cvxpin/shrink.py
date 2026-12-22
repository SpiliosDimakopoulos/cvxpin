"""Make a failing recipe small. A smaller recipe is accepted only when the same failure is still there: same kind, same route, same exception
type, same deepest CVXPY frame. Two different faults with one signature can still be confused; the report therefore names it a failure
class, not a cause."""
import copy
import json
import subprocess
import sys

import numpy as np

from .oracle import check, signature
from .ops import OPS
from .recipe import Invalid, apply_numpy, plain, refit
from .runner import NO_WINDOW


def cost(rec):
    """Fewer steps first, then fewer numbers, then shorter text. Every accepted step lowers it, so shrinking ends."""
    n = np.size(rec["x0"]) + sum(np.size(s["c"]) for s in rec["steps"] if "c" in s) + (np.size(rec["w"]) if rec["w"] is not None else 0)
    return len(rec["steps"]), n + sum(bool(s.get("param")) for s in rec["steps"]), len(json.dumps(rec))


def simpler_arrays(a):
    a = np.asarray(a)
    if a.dtype == bool:
        yield np.ones_like(a)
        return
    yield np.ones(a.shape)
    yield np.arange(1., a.size + 1).reshape(a.shape)
    yield np.where(np.arange(a.size).reshape(a.shape) % 2, -1., 1.)
    yield np.rint(a)
    for i in range(a.size):
        for x in (0., 1., float(np.rint(a.flat[i]))):
            b = np.array(a, float)
            b.flat[i] = x
            yield b


def shorter_text(a):
    """Integers are written without the trailing .0: the same number, easier to read."""
    a = np.asarray(a)
    return a.astype(int).tolist() if a.dtype != bool and np.all(a == np.rint(a)) else a.tolist()


def candidates(rec):
    n = len(rec["steps"])
    x = np.asarray(rec["x0"])
    distinct = np.arange(1, x.size + 1).reshape(x.shape).tolist()
    for i in reversed(range(n)):
        less = {**rec, "steps": rec["steps"][:i] + rec["steps"][i + 1:]}
        yield less
        yield {**less, "x0": distinct, "w": None}          # the present X0 may hide the failure once the step is gone
    if rec["w"] is not None:
        yield {**rec, "w": None}
    for ax in range(x.ndim):
        yield {**rec, "x0": np.take(x, 0, axis=ax).tolist()}
        if x.shape[ax] > 1:
            yield {**rec, "x0": np.take(x, range(x.shape[ax] - 1), axis=ax).tolist()}
    if x.ndim == 2 and x.shape[0] == x.shape[1] > 1:
        yield {**rec, "x0": x[:-1, :-1].tolist()}

    def with_step(i, **kw):
        r = copy.deepcopy(rec)
        r["steps"][i].update(plain(kw))
        return r
    for i, st in enumerate(rec["steps"]):
        if st.get("param"):
            r = copy.deepcopy(rec)
            del r["steps"][i]["param"]
            yield r
        if "c" in st:
            c = np.asarray(st["c"])
            for ax in range(c.ndim):
                if c.shape[ax] > 1:
                    yield with_step(i, c=np.take(c, range(c.shape[ax] - 1), axis=ax))
                    yield with_step(i, c=np.take(c, [0], axis=ax))
        if st.get("kd"):
            yield with_step(i, kd=False)
        if st.get("axis") is not None:
            yield with_step(i, axis=None, kd=False)
        if st.get("k"):
            yield with_step(i, k=0)
        if st.get("k", 0) < 0:
            yield with_step(i, k=-st["k"])
        if st["op"] == "broadcast_to" and st["t"][0] > 1:
            yield with_step(i, t=[st["t"][0] - 1] + st["t"][1:])
        if "c" in st:
            for a in simpler_arrays(st["c"]):
                yield with_step(i, c=shorter_text(a))
    for a in list(simpler_arrays(rec["x0"]))[1:]:           # not all ones: equal entries hide a misplaced one
        yield {**rec, "x0": shorter_text(a)}


def applicable(rec):
    """Would the generator have used each operation on this input? The NumPy template is only right there: np.diff is the total variation of a
    vector, not of a 1 x 2 matrix. A few draws, because an operation may also decline by chance."""
    r, v = np.random.default_rng(0), np.asarray(rec["x0"], float)
    for i, st in enumerate(rec["steps"]):
        if all(OPS[st["op"]].propose(r, v) is None for _ in range(20)):
            return False
        v = apply_numpy(st, i, v)
    return True


def isolated(rec, routes, patch=None, timeout=120):
    """check() in its own process. A dead process is itself a failure of kind "crash"."""
    try:
        p = subprocess.run([sys.executable, "-m", "cvxpin.oracle"], input=json.dumps({"recipe": rec, "routes": routes, "patch": patch}).encode(),
                           capture_output=True, timeout=timeout, **NO_WINDOW)
        code = p.returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    if code != 0:
        return {"fails": [{"kind": "crash", "route": routes[0] if len(routes) == 1 else None}], "solves": 0, "ablation": [], "dcp": None}
    out = json.loads(p.stdout.decode().strip().splitlines()[-1])
    if "invalid" in out:
        raise Invalid(out["invalid"])
    return out


def shrink(rec, fail, budget=1500, run=None):
    """Returns (smaller recipe, number of trials). `fail` is one failure of rec; `run` may be isolated()."""
    want = signature(fail)
    route = fail.get("route")
    routes = [route] if route else ["default"]
    run = run or check
    trials = 0

    def holds(r):
        for f in run(r, routes)["fails"]:
            # keep a clear gap: a recipe near the tolerance is a poor example
            if signature(f) == want and f.get("form") == fail.get("form") and (f["kind"] != "optimum" or abs(f["got"] - f["want"]) > 1e-2 * (1 + abs(f["want"]))):
                return True
        return False
    again = True
    while again:
        again = False
        for cand in candidates(rec):
            try:
                cand = refit(cand)
                if cost(cand) >= cost(rec) or not applicable(cand):
                    continue
                trials += 1
                if trials > budget:
                    return rec, budget
                if holds(cand):
                    rec, again = cand, True
                    break
            except Invalid:
                continue
    return rec, trials
