"""The repaired CVXPY is always tried in another process: the repair cannot be undone, so it must not leak into the other tests."""
import cvxpy as cp
import pytest

from cvxpin.faults import Injected
from cvxpin.known import label
from cvxpin.oracle import ROUTES, check, signature
from cvxpin.recipe import Invalid, generate
from cvxpin.shrink import isolated, shrink


def optima(res):
    return [f for f in res["fails"] if f["kind"] == "optimum"]


def test_silent_on_sound_cases():
    solves = 0
    for seed in range(700_000, 700_060):
        try:
            res = check(generate(seed))
        except Invalid:
            continue
        solves += res["solves"]
        assert not optima(res), seed
    assert solves > 200


@pytest.mark.parametrize("table,atom,step", [("cone", "exp", {"op": "exp"}), ("cone", "abs", {"op": "abs"}), ("quad", "quad_over_lin", {"op": "sum_squares", "axis": None, "kd": False})])
def test_fires_on_an_injected_fault_and_is_silent_after_it(table, atom, step):
    rec = {"x0": [[1.0, -2.0], [0.5, 3.0]], "steps": [step], "w": None}
    with Injected(table, atom) as inj:
        res = check(rec)
    assert inj.calls and {f["route"] for f in optima(res)} == set(ROUTES)
    assert not check(rec)["fails"]


def test_diag_fault_fires_on_every_route_and_the_repair_silences_it(diag_recipe):
    before = check(diag_recipe)
    assert {f["route"] for f in optima(before)} == set(ROUTES) and "dotvalue" not in before["ablation"]
    after = isolated(diag_recipe, list(ROUTES), patch="diag")
    assert after["fails"] == [] and after["solves"] == before["solves"]


def test_the_repair_does_not_leak():
    from cvxpy.lin_ops import lin_utils
    assert not getattr(lin_utils.diag_mat, "patched", False)


def test_shrinking_keeps_the_failure_and_makes_it_smaller(diag_recipe):
    fail = optima(check(diag_recipe))[0]
    small, trials = shrink(diag_recipe, fail)
    assert trials and len(small["steps"]) < len(diag_recipe["steps"]) and "diag" in [s["op"] for s in small["steps"]]
    assert signature(fail) in {signature(f) for f in check(small)["fails"]}
    assert isolated(small, list(ROUTES), patch="diag")["fails"] == []


def test_known_tracker_failures_are_labelled():
    wide = {"x0": [1.0], "steps": [{"op": "broadcast_to", "t": [3, 1]}, {"op": "abs"}], "w": None}
    assert check(wide)["fails"] == []
    x = {"x0": 1.0, "steps": [{"op": "broadcast_to", "t": [3]}, {"op": "abs"}], "w": None}
    f = next(f for f in check(x)["fails"] if f["kind"] == "raise")
    assert f["route"] == "default" and "#3767" in label(f, x)
    x = {"x0": [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], "steps": [{"op": "upper_tri"}, {"op": "abs"}], "w": None}
    fails = check(x)["fails"]
    assert fails and all("#3558" in (label(f, x) or "") for f in fails)
    assert label({"kind": "optimum"}, {"steps": [{"op": "diag", "k": 1}]}) is None


def test_witness():
    import runpy
    from pathlib import Path
    solve = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "diag_witness.py"))["solve"]
    for solver in (None, cp.CLARABEL):
        status, v, objective, violation = solve(solver=solver)
        assert status == "optimal" and violation == pytest.approx(.5, abs=1e-3) and objective == pytest.approx(1.0625, abs=1e-3)
