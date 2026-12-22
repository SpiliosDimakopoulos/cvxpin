"""Runs seeds in child processes, because a fault in native code can take a whole Python process down.

Each child handles one chunk of seeds and writes chunk-<first seed>.jsonl: a header, then one line per case. The line {"begin": seed} is
written and flushed before the case runs, so when a child dies or hangs the parent knows the seed, records a "crash" and goes on after it."""
import glob
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata

from . import GENERATOR_VERSION

NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
CASE_TIMEOUT = 120


def versions():
    out = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()}
    for p in ("cvxpy", "numpy", "scipy", "clarabel", "sparsediffpy"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def child(spec):
    from . import faults
    from .oracle import check
    from .recipe import Invalid, generate, ops_of
    faults.apply(spec["patch"])
    with open(spec["file"], "a", encoding="utf-8") as f:
        def put(d):
            f.write(json.dumps(d) + "\n")
            f.flush()
        for seed in range(spec["first"], spec["stop"]):
            put({"begin": seed})
            rec = generate(seed, upper_tri=spec["upper_tri"])
            try:
                res = check(rec, spec["routes"])
            except Invalid as x:
                put({"seed": seed, "invalid": str(x)})
                continue
            line = {"seed": seed, "ops": ops_of(rec), "solves": res["solves"], "dcp": res["dcp"]}
            if res["fails"] or res["ablation"]:
                line.update(fails=res["fails"], ablation=res["ablation"], recipe=rec)
            put(line)
        put({"done": True})


def last_state(path):
    """(seed that was running or None, finished?)"""
    begun, done = None, False
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for l in f:
                try:
                    d = json.loads(l)
                except ValueError:      # the line a dying child did not finish
                    continue
                if "begin" in d:
                    begun = d["begin"]
                elif "seed" in d:
                    begun = None
                done = done or "done" in d
    return begun, done


def run_chunk(spec, log):
    path, first, start_failures = spec["file"], spec["first"], 0
    while first < spec["stop"]:
        p = subprocess.Popen([sys.executable, "-m", "cvxpin.runner", json.dumps({**spec, "first": first})], stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, env={**os.environ, **ONE_THREAD}, **NO_WINDOW)
        why = None
        stuck = [None, time.time()]
        while why is None:
            try:
                err = p.communicate(timeout=10)[1]
                why = p.returncode
            except subprocess.TimeoutExpired:
                size = os.path.getsize(path) if os.path.exists(path) else 0
                if size != stuck[0]:
                    stuck = [size, time.time()]
                elif time.time() - stuck[1] > CASE_TIMEOUT:
                    p.kill()
                    err, why = p.communicate()[1], "timeout"
        begun, done = last_state(path)
        if done:
            return
        if begun is None:               # it died before the first case: not a finding, the installation is broken
            start_failures += 1
            if start_failures > 1:
                raise RuntimeError(f"child cannot start: {err.decode(errors='replace')[-800:]}")
            continue
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n" + json.dumps({"seed": begun, "crash": why, "stderr": err.decode(errors="replace")[-600:]}) + "\n")
        log(f"seed {begun}: child ended with {why}")
        first = begun + 1


def fuzz(out, seed0, cases, workers=1, chunk=250, routes=("default", "SCIPY", "COO"), patch=None, upper_tri=False, log=print):
    if os.path.exists(os.path.join(out, "run.json")):
        raise SystemExit(f"{out} already holds a run: choose another --out")
    os.makedirs(out, exist_ok=True)
    head = {"generator": GENERATOR_VERSION, "seed0": seed0, "cases": cases, "routes": list(routes), "patch": patch, "upper_tri": upper_tri, "versions": versions()}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(head, f, indent=1)
    t0 = time.time()
    specs = [{"first": s, "stop": min(s + chunk, seed0 + cases), "file": os.path.join(out, f"chunk-{s}.jsonl"), "routes": list(routes),
              "patch": patch, "upper_tri": upper_tri} for s in range(seed0, seed0 + cases, chunk)]
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(lambda s: run_chunk(s, log), specs), 1):
            if i % 10 == 0 or i == len(specs):
                log(f"{i}/{len(specs)} chunks, {time.time() - t0:.0f} s")
    head["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(head, f, indent=1)


def load(out):
    """(header, case lines in seed order)"""
    with open(os.path.join(out, "run.json"), encoding="utf-8") as f:
        head = json.load(f)
    cases = []
    for p in glob.glob(os.path.join(out, "chunk-*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for l in f:
                try:
                    d = json.loads(l)
                except ValueError:
                    continue
                if "seed" in d:
                    cases.append(d)
    return head, sorted(cases, key=lambda d: d["seed"])


if __name__ == "__main__":
    child(json.loads(sys.argv[1]))
