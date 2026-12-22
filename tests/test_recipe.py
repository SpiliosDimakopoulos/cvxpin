import contextlib
import io
import json

import numpy as np
import pytest

from cvxpin.ops import ATOMS, OPS
from cvxpin.oracle import build, check
from cvxpin.recipe import Invalid, generate, numpy_value, ops_of, script


def printed_optima(rec, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(script(rec, **kw), {})
    a, b = out.getvalue().splitlines()[-1].split("true optimum (NumPy, X is pinned):")
    return float(a.split(":")[1]), float(b)


def test_generation_is_deterministic_and_plain_json():
    for seed in range(300):
        rec = generate(seed)
        assert rec == generate(seed) == json.loads(json.dumps(rec))
    assert generate(1) != generate(2)


def test_seeds_mean_the_same_on_every_machine(data):
    """Recorded once. If this fails, the generator changed: raise GENERATOR_VERSION."""
    for seed, rec in data("golden_recipes.json").items():
        assert generate(int(seed)) == rec


def test_the_generator_still_makes_the_cases_of_the_recorded_run(data):
    """Recipes stored in the raw data of the evaluation (README), not made again here."""
    recorded = data("recorded_run.json")
    assert recorded
    for seed, rec in recorded.items():
        assert generate(int(seed), upper_tri=True) == rec


def test_every_operation_is_generated():
    seen = {s["op"] for seed in range(6000) for s in generate(seed, upper_tri=True)["steps"]}
    assert seen == set(OPS)


def test_upper_tri_only_on_request():
    assert not any(s["op"] == "upper_tri" for seed in range(3000) for s in generate(seed)["steps"])


NEVER_SOLVED = {"xexp"}    # CVXPY calls it convex only when it can prove the argument nonnegative, and e + a is not provably so


@pytest.mark.parametrize("op", ATOMS)
def test_curvature_declared_by_each_atom_is_what_cvxpy_infers(op):
    rec = next(r for r in (generate(s, only=[op]) for s in range(200)) if op in ops_of(r))
    i = ops_of(rec).index(op)
    before = numpy_value({**rec, "steps": rec["steps"][:i]})
    _, e, _ = build({"x0": before.tolist(), "steps": [rec["steps"][i]], "w": None})
    assert (e.is_convex() if OPS[op].curv > 0 else e.is_concave()) == (op not in NEVER_SOLVED)


@pytest.mark.parametrize("form", ["plain", "epi"])
@pytest.mark.parametrize("step", [{"op": "abs"}, {"op": "min", "axis": None, "kd": False}, {"op": "log", "a": 1.2}])
def test_script_of_a_sound_case_prints_equal_optima(step, form):
    """Convex and concave: the script must not show a gap that is only a sign convention."""
    got, want = printed_optima({"x0": [[1.2, -.5], [.3, 1.7]], "steps": [step], "w": [[1, 2], [3, 4]] if step["op"] == "abs" else None}, form=form)
    assert got == pytest.approx(want, abs=1e-4)


@pytest.mark.parametrize("route", [None, "SCIPY", "COO"])
def test_script_shows_the_gap_of_the_diag_fault(diag_recipe, route):
    fail = next(f for f in check(diag_recipe)["fails"] if f["kind"] == "optimum" and f["route"] == (route or "default"))
    got, want = printed_optima(diag_recipe, route=route, form=fail["form"])
    assert got == pytest.approx(fail["got"], abs=1e-3) and want == pytest.approx(fail["want"])
    assert abs(got - want) > .01


def test_numpy_side_is_numpy():
    rec = {"x0": [[1, 2], [3, 4]], "steps": [{"op": "diag", "k": 1}, {"op": "scale", "c": 2}], "w": None}
    assert numpy_value(rec).tolist() == [4]
    with pytest.raises(Invalid):
        numpy_value({"x0": [[1, 2]], "steps": [{"op": "log", "a": -1.0}], "w": None})
    assert np.shape(numpy_value({"x0": 3.0, "steps": [], "w": None})) == ()
