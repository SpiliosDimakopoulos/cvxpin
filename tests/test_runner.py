import json
import subprocess

import pytest

from cvxpin import runner
from cvxpin.cli import main
from cvxpin.triage import ochiai, report

CRASHING = """
import json, os, sys
import cvxpin.oracle as o
from cvxpin.recipe import generate
from cvxpin.runner import child
real, bad = o.check, generate({seed})
def check(rec, routes):
    if rec == bad: os._exit(3)
    return real(rec, routes)
o.check = check
child(json.loads(sys.argv[1]))
"""


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]


def test_a_dead_child_is_recorded_and_the_run_goes_on(tmp_path, monkeypatch):
    real = subprocess.Popen

    def popen(cmd, **kw):
        return real([cmd[0], "-c", CRASHING.format(seed=503), cmd[-1]], **kw)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    runner.fuzz(str(tmp_path / "run"), 500, 8, chunk=8, log=lambda s: None)
    head, cases = runner.load(str(tmp_path / "run"))
    assert [c["seed"] for c in cases] == list(range(500, 508))
    assert {c["seed"]: c["crash"] for c in cases if "crash" in c} == {503: 3}
    text, groups = report(head, cases)
    assert "1 crashes" in text and any(g["key"] == ["crash"] for g in groups)


def test_a_child_that_cannot_start_stops_the_run(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd, **kw: real([cmd[0], "-c", "raise SystemExit('broken installation')"], **kw))
    with pytest.raises(RuntimeError, match="broken installation"):
        runner.fuzz(str(tmp_path / "run"), 1, 2, log=lambda s: None)


def test_workers_do_not_change_the_result(tmp_path):
    for name, workers in (("one", 1), ("two", 2)):
        runner.fuzz(str(tmp_path / name), 900, 16, workers, chunk=8, log=lambda s: None)
    drop = lambda out: [(c["seed"], c.get("ops"), c.get("solves"), [f["kind"] for f in c.get("fails", [])]) for c in runner.load(str(out))[1]]
    assert drop(tmp_path / "one") == drop(tmp_path / "two")
    with pytest.raises(SystemExit):
        runner.fuzz(str(tmp_path / "one"), 900, 16, log=lambda s: None)


def test_command_line_shrink_writes_a_script(tmp_path, capsys, data):
    out = tmp_path / "small.json"
    recipe = tmp_path / "in.json"
    recipe.write_text(json.dumps(data("diag_chain.json")), encoding="utf-8")
    main(["shrink", str(recipe), "--save", str(out)])
    assert "cp.diag(e" in capsys.readouterr().out
    d = json.loads(out.read_text(encoding="utf-8"))
    assert len(d["shrunk"]["steps"]) < len(d["recipe"]["steps"]) and d["versions"]["cvxpy"]


def test_suspicion_ranks_the_guilty_operation_first():
    bad = {"fails": [{"kind": "optimum"}], "solves": 4}
    cases = [{"ops": ["diag", "abs"], **bad}, {"ops": ["diag", "vstack"], **bad}, {"ops": ["abs"], "solves": 4}, {"ops": ["vstack"], "solves": 4}]
    ranked, n = ochiai(cases)
    assert n == 2 and ranked[0][:2] == (1.0, "diag")
