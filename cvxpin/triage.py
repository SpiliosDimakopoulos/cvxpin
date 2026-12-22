"""From many failing cases to a few failure classes.

Exceptions are grouped by type and deepest CVXPY frame. Wrong optima have no frame, so they are shrunk first and grouped by the operations
that are left. Then the class representative is run once more with the diag repair on: this is the one causal test in the report, all the rest
is a heuristic."""
import math
import subprocess
import sys
from collections import Counter

from .known import label
from .oracle import far, signature
from .recipe import Invalid, ops_of, script
from .runner import NO_WINDOW
from .shrink import isolated, shrink


def group_key(f, rec):
    return ("crash",) if f["kind"] == "crash" else (f["kind"], f["exc"], f["frame"]) if f.get("exc") else (f["kind"], "+".join(sorted(set(ops_of(rec)))))


def reproduces(text, f):
    """Run the printed script in its own process: does it show the recorded failure? None for kinds the script only prints."""
    if f["kind"] not in ("optimum", "raise", "build"):
        return None
    p = subprocess.run([sys.executable, "-c", text], capture_output=True, timeout=120, **NO_WINDOW)
    if f["kind"] != "optimum":
        return p.returncode == 1 and f["exc"] in p.stderr.decode(errors="replace").strip().splitlines()[-1]
    if p.returncode:
        return False
    got, want = p.stdout.decode().splitlines()[-1].split("true optimum (NumPy, X is pinned):")
    return far(float(got.split(":")[1]), float(want))


def ochiai(cases, kind="optimum"):
    """Suspiciousness of every operation: failing cases with it / sqrt(all failing cases * all cases with it)."""
    bad, total, nbad = Counter(), Counter(), 0
    for c in cases:
        if "ops" not in c or not c.get("solves"):
            continue
        failed = any(f["kind"] == kind for f in c.get("fails", []))
        nbad += failed
        for o in set(c["ops"]):
            total[o] += 1
            bad[o] += failed
    return sorted(((round(bad[o] / math.sqrt(nbad * total[o]), 3), o, bad[o], total[o]) for o in bad if bad[o]), reverse=True), nbad


def classes(cases, per_kind=25, log=lambda s: None):
    """Shrinks at most per_kind wrong optima / silent failures of each kind and one representative of each exception class."""
    groups, done = {}, Counter()

    def add(key, f, rec, seed, small, trials):
        g = groups.setdefault(key, {"key": list(key), "count": 0, "seed": seed, "fail": f, "recipe": rec, "small": small, "trials": trials})
        g["count"] += 1
    pending = Counter()
    for c in cases:
        if "crash" in c:
            add(("crash",), {"kind": "crash", "detail": c["crash"]}, None, c["seed"], None, 0)
            continue
        seen = set()
        for f in c.get("fails", []):
            rec = c["recipe"]
            if f.get("exc"):
                key = group_key(f, rec)
                if key in seen:
                    continue
                seen.add(key)
                if key in groups:
                    groups[key]["count"] += 1
                else:
                    small, n = shrink(rec, f)
                    add(key, f, rec, c["seed"], small, n)
                    log(f"seed {c['seed']}: {key}")
            elif f["kind"] not in seen:
                seen.add(f["kind"])
                if f["kind"] == "inaccurate":
                    pending["inaccurate"] += 1
                    continue
                if done[f["kind"]] >= per_kind:
                    pending[f["kind"]] += 1
                    continue
                done[f["kind"]] += 1
                small, n = shrink(rec, f)
                key = group_key(f, small)
                add(key, f, rec, c["seed"], small, n)
                log(f"seed {c['seed']}: {key}")
                g = groups[key]
                if len(str(small)) < len(str(g["small"])):
                    g.update(small=small, seed=c["seed"], fail=f, recipe=rec)
    for g in groups.values():
        if g["small"] is None:
            continue
        g["known"] = label(g["fail"], g["small"])
        route = g["fail"].get("route") or "default"
        try:
            after = isolated(g["small"], [route], patch="diag")["fails"]
            now = {signature(f) for f in after}       # any new exception, bad status or dead process leaves the question open
            g["gone_with_diag_patch"] = False if signature(g["fail"]) in now else None if {"crash", "raise", "build", "status", "optimum"} & {s[0] for s in now} else True
        except Invalid:
            g["gone_with_diag_patch"] = None
        g["script"] = script(g["small"], None if route == "default" else route, g["fail"].get("form") or "epi", g["fail"]["kind"])
        g["script_shows_it"] = reproduces(g["script"], g["fail"])
    return sorted(groups.values(), key=lambda g: -g["count"]), dict(pending)


def report(head, cases, per_kind=25, log=lambda s: None):
    groups, pending = classes(cases, per_kind, log)
    sus, nbad = ochiai(cases)
    v = head["versions"]
    n = sum("ops" in c for c in cases)
    L = ["# cvxpin report", "", f"cvxpy {v['cvxpy']}, numpy {v['numpy']}, scipy {v['scipy']}, clarabel {v['clarabel']}, Python {v['python']} on {v['machine']} {v['system']}",
         f"seeds {head['seed0']}..{head['seed0'] + head['cases'] - 1}, generator {head['generator']}, routes {', '.join(head['routes'])}, patch {head['patch']}, "
         f"upper_tri {head['upper_tri']}", "",
         f"{n} cases, {sum(c.get('solves', 0) for c in cases)} solves, {nbad} cases with a wrong optimum, {sum('crash' in c for c in cases)} crashes", ""]
    if pending:
        L += ["Counted but not shrunk: " + ", ".join(f"{k} {n}" for k, n in pending.items()), ""]
    if sus:
        L += ["## Operations by suspicion (Ochiai, wrong optima only)", ""] + [f"- {s:.3f} `{o}`: {b} of its {t} cases" for s, o, b, t in sus[:6]] + [""]
    L += ["## Failure classes", "", f"Exceptions: every case is counted. Other kinds: the first {per_kind} cases of a kind are shrunk and counted, the rest is above. "
          "\"Known\" is a possible match in the tracker. The repair is tried on the shrunk case only.", ""]
    for g in groups:
        L.append(f"### {' | '.join(map(str, g['key']))}: {g['count']} cases")
        L.append(f"- first shown by seed {g['seed']}; route {g['fail'].get('route')}; known: {g.get('known') or 'no label'}; gone with the diag repair: "
                 f"{ {True: 'yes', False: 'no', None: 'n/a'}[g.get('gone_with_diag_patch')]}; "
                 f"script checked: { {True: 'shows the failure', False: 'DOES NOT show it', None: 'n/a'}[g.get('script_shows_it')]}")
        if g["fail"].get("msg"):
            L.append(f"- message: `{g['fail']['msg']}`")
        if g.get("script"):
            L += ["", "```python", g["script"].rstrip(), "```"]
        L.append("")
    return "\n".join(L), groups
