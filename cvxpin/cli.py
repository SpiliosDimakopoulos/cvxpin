import argparse
import json
import os

from .runner import fuzz, load, versions


def read_case(args):
    """A seed, or a JSON file: a recipe, or anything with a "recipe" in it."""
    from .recipe import generate
    if os.path.exists(args.case):
        with open(args.case, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("recipe", d)
    return generate(int(args.case), upper_tri=args.upper_tri)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cvxpin", description="Differential fuzzing of CVXPY's compilation, with a known optimum for every problem.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--routes", default="default,SCIPY,COO", help="comma list of default, SCIPY, COO, CPP (CPP is deprecated native code and may kill the process)")
        q.add_argument("--patch", choices=["diag"], help="change CVXPY in memory first: the repair of the diag fault")
        q.add_argument("--upper-tri", action="store_true", help="also generate upper_tri (known open fault #3558)")
    q = sub.add_parser("fuzz", help="run a range of seeds")
    q.add_argument("--cases", type=int, default=1000)
    q.add_argument("--seed0", type=int, default=1)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--out", required=True)
    common(q)
    for name, text in (("replay", "run one seed or recipe file and print its failures"), ("shrink", "make one failing seed or recipe small and print a script")):
        q = sub.add_parser(name, help=text)
        q.add_argument("case")
        q.add_argument("--save", help="write the result as JSON")
        common(q)
    q = sub.add_parser("report", help="failure classes of a finished run")
    q.add_argument("out")
    q.add_argument("--per-kind", type=int, default=25)
    q = sub.add_parser("eval", help="the controlled evaluation")
    q.add_argument("what", choices=["mutants", "summary"])
    q.add_argument("--out", required=True)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--cases", type=int, default=600)
    q.add_argument("--seed0", type=int, default=500_000_000)
    q.add_argument("--clean", help="summary: run directory on the unpatched CVXPY")
    q.add_argument("--patched", help="summary: run directory with --patch diag")
    a = p.parse_args(argv)
    if a.cmd == "fuzz":
        fuzz(a.out, a.seed0, a.cases, a.workers, routes=a.routes.split(","), patch=a.patch, upper_tri=a.upper_tri, log=lambda s: print(s, flush=True))
    elif a.cmd == "report":
        from .triage import report
        text, groups = report(*load(a.out), per_kind=a.per_kind, log=lambda s: print(s, flush=True))
        for name, body in (("report.md", text), ("classes.json", json.dumps(groups, indent=1))):
            with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
                f.write(body)
        print(text)
    elif a.cmd == "eval":
        from . import evaluate
        evaluate.mutants(a.out, a.seed0, a.cases, a.workers) if a.what == "mutants" else evaluate.summary(a.out, a.clean, a.patched)
    else:
        from .recipe import script
        from .shrink import isolated, shrink
        rec, routes = read_case(a), a.routes.split(",")
        run = lambda r, rt: isolated(r, rt, a.patch)
        res = run(rec, routes)
        out = {"case": a.case, "versions": versions(), "patch": a.patch, "routes": routes, "recipe": rec, "fails": res["fails"]}
        if a.cmd == "shrink" and res["fails"]:
            f = next((f for f in res["fails"] if f["kind"] == "optimum"), res["fails"][0])
            if f["kind"] == "crash" or a.patch:
                small, n = shrink(rec, f, budget=200, run=run)
            else:
                small, n = shrink(rec, f)
            route = f.get("route")
            out.update(shrunk=small, trials=n, shrunk_for=f,
                       script=script(small, None if route in (None, "default") else route, f.get("form") or "epi", f["kind"]))
            print(f"# {len(rec['steps'])} steps -> {len(small['steps'])} in {n} trials; failure: {f['kind']} on route {route}\n{out['script']}")
        else:
            print(json.dumps({"steps": [s["op"] for s in rec["steps"]], "solves": res["solves"], "fails": res["fails"]}, indent=1))
        if a.save:
            with open(a.save, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
