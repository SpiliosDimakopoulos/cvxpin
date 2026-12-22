"""Wrong optima of the evaluation that are not the diag fault, and the shrinker's limits."""
import dataclasses
import json

import pytest

from cvxpin import ops
from cvxpin.evaluate import failure_lines, summary
from cvxpin.known import label
from cvxpin.oracle import check
from cvxpin.recipe import generate, ops_of, script
from cvxpin.shrink import applicable, shrink
from cvxpin.triage import reproduces

UPPER_TRI_SEEDS = [200005099, 200006701, 200011075, 200017449, 200030007, 200045111]


def wrong_optima(rec):
    return [f for f in check(rec)["fails"] if f["kind"] == "optimum"]


@pytest.mark.parametrize("seed", UPPER_TRI_SEEDS)
def test_upper_tri_optima_come_from_the_declared_column(seed, monkeypatch):
    """Flatten upper_tri(X) to the 1-D vector its .value has, change nothing else, and the optimum is right."""
    rec = generate(seed, upper_tri=True)
    fails = wrong_optima(rec)
    assert fails and all("#3558" in label(f, rec) for f in fails)
    monkeypatch.setitem(ops.OPS, "upper_tri", dataclasses.replace(ops.OPS["upper_tri"], cvx="cp.vec(cp.upper_tri(e), order='F')"))
    assert not wrong_optima(rec)


def test_shrinking_stays_where_the_numpy_template_is_right():
    assert not applicable({"x0": [[1, 2]], "steps": [{"op": "tv"}], "w": None})
    assert applicable({"x0": [1, 2], "steps": [{"op": "tv"}], "w": None})
    rec = generate(200005099, upper_tri=True)
    small, _ = shrink(rec, wrong_optima(rec)[0])
    assert applicable(small) and "upper_tri" in ops_of(small)


def test_a_printed_script_is_run_before_it_is_trusted(diag_recipe):
    f = wrong_optima(diag_recipe)[0]
    text = script(diag_recipe, None if f["route"] == "default" else f["route"], f["form"])
    assert reproduces(text, f) is True
    assert reproduces("print('solver optimum:', 1.0, ' true optimum (NumPy, X is pinned):', 1.0)", f) is False


def test_a_repair_counts_only_when_the_case_is_really_solved(tmp_path):
    """A crash, an exception or a skipped solve in the patched run is not a repair."""
    bad = {"kind": "optimum", "route": "default"}
    clean = [{"seed": s, "ops": ["diag"], "solves": 6, "dcp": True, "fails": [bad], "ablation": [], "recipe": {"steps": []}} for s in range(1, 5)]
    ok = {"ops": ["diag"], "solves": 6, "dcp": True}
    patched = [{"seed": 1, **ok}, {"seed": 2, "crash": 1}, {"seed": 3, **ok, "solves": 2}, {"seed": 4, **ok, "fails": [{"kind": "raise"}], "recipe": {"steps": []}}]
    for name, rows in (("a", clean), ("b", patched)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps({"seed0": 1, "cases": 4}))
        (tmp_path / name / "chunk-1.jsonl").write_text("\n".join(map(json.dumps, rows)))
    summary(str(tmp_path), str(tmp_path / "a"), str(tmp_path / "b"), block=4)
    res = json.loads((tmp_path / "summary.json").read_text())
    assert [w["gone_with_repair"] for w in res["wrong_optima"]] == [True, False, False, False]


def test_failure_lines_group_routes_and_skip_sound_cases():
    rec = generate(200036449, upper_tri=True)
    lines = failure_lines([{"seed": 1, "ops": ["neg"], "solves": 6}, {"seed": 2, "ops": ["diag"], "recipe": rec, **check(rec)}])
    assert list(lines) == [2] and lines[2]["fails"] == ["optimum |  |  | COO SCIPY"]
