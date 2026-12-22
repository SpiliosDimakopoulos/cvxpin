"""The controlled evaluation: does the oracle notice faults we know are there, and is it silent when they are gone?"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import subprocess

from .runner import NO_WINDOW, ONE_THREAD, load, versions


def one_mutant(table, atom, seed0, cases):
    """Corrupt one compilation rule and fuzz until the oracle fires. Faults that exist anyway are kept out: the same case must be clean without it."""
    from . import faults
    from .oracle import ROUTES, check, signature
    from .recipe import Invalid, generate
    faults.patch_diag()
    t0, calls, firsts, used = time.time(), 0, {}, 0
    for i in range(cases):
        rec = generate(seed0 + i)
        try:
            with faults.Injected(table, atom) as inj:
                res = check(rec)
        except Invalid:
            continue
        calls += inj.calls
        used += inj.calls > 0
        new = [f for f in res["fails"] if f["kind"] in ("optimum", "status") and f["route"] not in firsts]
        if inj.calls and new:
            clean = {signature(f) for f in check(rec)["fails"]}
            for f in new:
                if signature(f) not in clean:
                    firsts.setdefault(f["route"], {"cases": i + 1, "seed": seed0 + i, "kind": f["kind"], "form": f["form"]})
            if set(firsts) >= set(ROUTES):
                break
    return {"table": table, "atom": atom, "cases_run": i + 1, "cases_using_rule": used, "calls": calls, "first": firsts, "seconds": round(time.time() - t0, 1)}


def mutants(out, seed0, cases, workers):
    from .faults import canonicalizers
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "mutants.jsonl")
    jobs = [(t, k.__name__) for t, d in canonicalizers().items() for k in d]

    def run(job):
        p = subprocess.run([sys.executable, "-m", "cvxpin.evaluate", *job, str(seed0), str(cases)], capture_output=True, env={**os.environ, **ONE_THREAD}, **NO_WINDOW)
        r = json.loads(p.stdout) if p.returncode == 0 else {"table": job[0], "atom": job[1], "error": p.stderr.decode(errors="replace")[-500:]}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(job, "error" if "error" in r else r["first"] or f"missed, rule used in {r['cases_using_rule']} cases", flush=True)
        return r
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"seed0": seed0, "cases": cases, "versions": versions()}) + "\n")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, jobs))


def first_hits(cases, seed0, total, block, hit):
    """Split the run in blocks of fresh seeds: how many cases does each block need until the first hit?"""
    out = []
    by = {c["seed"]: c for c in cases}
    for b in range(seed0, seed0 + total - block + 1, block):
        out.append(next((s - b + 1 for s in range(b, b + block) if s in by and hit(by[s])), None))
    return out


HARD = {"optimum", "status", "raise", "build", "crash"}


def failure_lines(cases):
    """{seed: one JSON-able line for each failing case}: kind | exception | known tracker entry | routes."""
    from .known import label
    lines = {}
    for c in cases:
        groups = {}
        for f in c.get("fails", []):
            groups.setdefault((f["kind"], f.get("exc") or "", (label(f, c["recipe"]) or "").split(": ")[-1]), set()).add(f.get("route") or "-")
        if groups:
            lines[c["seed"]] = {"seed": c["seed"], "ops": " ".join(c["ops"]), "solves": c.get("solves", 0),
                                "fails": sorted(" | ".join(k) + " | " + " ".join(sorted(v)) for k, v in groups.items())}
    return lines


def export(out, name, cases):
    lines = failure_lines(cases)
    with open(os.path.join(out, f"failures-{name}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(l) + "\n" for l in lines.values())
    return lines


def summary(out, clean, patched, block=4000):
    from .known import label
    res = {}
    path = os.path.join(out, "mutants.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            head, *rows = [json.loads(l) for l in f]
        reached = [r for r in rows if r.get("cases_using_rule")]
        res["mutants"] = {"setup": head, "total": len(rows), "errors": [f"{r['table']}:{r['atom']}" for r in rows if "error" in r],
                          "rule_never_used": [f"{r['table']}:{r['atom']}" for r in rows if r.get("cases_using_rule") == 0], "rule_used": len(reached),
                          "caught_any_route": sum(bool(r["first"]) for r in reached),
                          "caught_by_route": {k: sum(k in r["first"] for r in reached) for k in ("default", "SCIPY", "COO")},
                          "missed_though_used": {f"{r['table']}:{r['atom']}": r["cases_using_rule"] for r in reached if not r["first"]},
                          "median_cases_to_first_catch": statistics.median([min(x["cases"] for x in r["first"].values()) for r in reached if r["first"]] or [0])}
    kinds = lambda c: {f["kind"] for f in c.get("fails", [])}
    if clean:
        head, cases = load(clean)
        pcases = {c["seed"]: c for c in load(patched)[1]} if patched else {}

        def repaired(kind):
            """The case fails in this way, and with the repair the same case is solved at least as often and has no hard failure at all."""
            def hit(c):
                q = pcases.get(c["seed"], {})
                return kind in kinds(c) and "crash" not in q and q.get("ops") == c.get("ops") and q.get("solves", 0) >= max(c.get("solves", 0), 1) and not HARD & kinds(q)
            return hit
        diag = repaired("optimum")
        tag = lambda n: lambda c: any(n in (label(f, c["recipe"]) or "") for f in c.get("fails", []))
        res["clean"] = {"setup": head, "cases": sum("ops" in c for c in cases), "solves": sum(c.get("solves", 0) for c in cases),
                        "wrong_optimum_cases": sum("optimum" in kinds(c) for c in cases), "crashes": sum("crash" in c for c in cases)}
        res["cases_to_first_hit"] = {}
        for name, hit in (("diag (wrong optimum, gone with the repair)", diag), ("diag (exception, gone with the repair)", repaired("raise")),
                          ("broadcast_to 1-D (#3767)", tag("#3767")), ("upper_tri (#3558)", tag("#3558"))):
            h = first_hits(cases, head["seed0"], head["cases"], block, hit)
            got = [x for x in h if x]
            res["cases_to_first_hit"][name] = {"blocks": len(h), "block_size": block, "blocks_with_hit": len(got), "median": statistics.median(got) if got else None, "all": h}
        wrong = [c for c in cases if "optimum" in kinds(c)]
        res["wrong_optima"] = [{"seed": c["seed"], "ops": c["ops"], "gone_with_repair": diag(c) if patched else None, "flagged_by": c["ablation"],
                                "label": label(next(f for f in c["fails"] if f["kind"] == "optimum"), c["recipe"])} for c in wrong]
        res["exceptions_gone_with_repair"] = sum(map(repaired("raise"), cases)) if patched else None
        res["other_checks_that_flag_the_same_case"] = {"wrong_optimum_cases": len(wrong), "none_of_the_three": sum(not c.get("ablation") for c in wrong),
                                                         **{k: sum(k in c["ablation"] for c in wrong) for k in ("dotvalue", "routes", "selfcheck")}}
        hard = [c for c in cases if HARD & kinds(c)]
        res["hard_failures"] = {"cases": len(hard), "with_a_known_label": sum(any(label(f, c["recipe"]) for f in c["fails"] if f["kind"] in HARD) for c in hard)}
        res["cases_with_diag"] = sum("diag" in c.get("ops", []) for c in cases)
        lines = export(out, "clean", cases)
    if patched:
        head, cases = load(patched)
        after = export(out, "patched", cases)
        if clean:
            fails = lambda d, s: d.get(s, {}).get("fails")
            res["cases_whose_failures_differ"] = [s for s in sorted(lines.keys() | after.keys()) if fails(lines, s) != fails(after, s)]
        res["patched"] = {"setup": head, "cases": sum("ops" in c for c in cases), "solves": sum(c.get("solves", 0) for c in cases),
                          "wrong_optimum_cases": sum("optimum" in kinds(c) for c in cases), "wrong_optimum_seeds": [c["seed"] for c in cases if "optimum" in kinds(c)][:20],
                          "crashes": sum("crash" in c for c in cases)}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    t, a, s, n = sys.argv[1:]
    print(json.dumps(one_mutant(t, a, int(s), int(n))))
