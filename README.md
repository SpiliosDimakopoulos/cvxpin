# cvxpin

[![tests](https://github.com/SpiliosDimakopoulos/cvxpin/actions/workflows/tests.yml/badge.svg)](https://github.com/SpiliosDimakopoulos/cvxpin/actions/workflows/tests.yml)

A solve-level differential fuzzer for [CVXPY](https://github.com/cvxpy/cvxpy). Every problem it solves has an optimum that is known before
solving, so it finds the quiet kind of fault: status `optimal`, wrong answer.

## How it knows the right answer

Take a random convex expression `e(X)` and positive weights `w`, and solve

    minimise sum(w * e(X))   subject to   X == X0

Only one `X` is feasible, so the optimum is `sum(w * e(X0))`, one NumPy evaluation. CVXPY does not take that shortcut: it has to compile `e` into the
solver's standard form. (Concave expressions are maximised.) A clearly different optimum with status `optimal` means that the problem CVXPY built is not
the one NumPy reads, or that something else is off (the declared shape, the solver); each kind of finding has to be confirmed by hand. Two details matter:

- The optimum is read from the solver's result (its optimal value, or the bound variable `t` in the second form), not from `Problem.value`. CVXPY recomputes `Problem.value` from the atoms, and that can hide a fault.
- Each problem is solved in two forms (expression in the objective, expression in a constraint) over the compilation routes `default`, `SCIPY` and
  `COO`; expressions with `Parameter`s are solved again after the parameters have changed and come back.

A failing case is shrunk while its failure stays the same, and printed as a short script that needs only CVXPY, NumPy and SciPy. The report runs each such script
for a wrong optimum or an exception and says whether it shows the failure. Chunks of seeds run in child
processes, so native code that dies costs one case, not the run.

## What it found: `cp.diag(X, k)` combined with a matrix

    $ python examples/diag_witness.py
    cvxpy 1.10.0: optimal, d = [-1.   -0.25], objective 1.0625, constraint violated by 0.5000
    right answer:         d = [-1.  -0.5], objective 1.2500, constraint violated by 0.0000

Default settings, status `optimal`; the only warning is about the choice of compilation backend. The case is small enough to check by hand (see
the docstring).

Cause: `lin_utils.diag_mat` declares its result as a column `(n, 1)`, while the atom, like NumPy, says `(n,)`. Broadcasting then repeats the vector
along the wrong axis. `patches/diag_mat.patch` changes that line, adds two behaviour tests, and changes the line of
`test_lin_ops.test_constructors` that asserted the old shape.

- Seen with 1.9.2, 1.10.0 and a build of main at `42f0010` (22 Dec 2026). Versions before 1.9.2 behave differently in the details and are not covered here.
- With the patch on that build, CVXPY's own test suite gives 3185 passed, 936 skipped, 0 failed (3183 passed and 936 skipped without it; the 2 extra are the new tests).
- The first version of the fuzzer (`history/pin4.py`) found it with 7 seeds, on the CPP, SCIPY and COO routes. Replayed on the default route of
  1.10.0, 6 give a wrong optimum and 1 a `ValueError`; with the repair, none fails: `pytest tests/test_history.py`.

Reported as [#3813](https://github.com/cvxpy/cvxpy/issues/3813), with the repair in PR [#3814](https://github.com/cvxpy/cvxpy/pull/3814) (open on 22 Dec 2026).

Related work in CVXPY: PR [#3768](https://github.com/cvxpy/cvxpy/pull/3768) (open on 22 Dec 2026) meets the same `(n, 1)` declaration while fixing 1-D
indexing and leaves it in place. Built and tried on main, it leaves the cases here unchanged. No issue or PR for the wrong optimum was found, before that report, in a
search of the tracker on 22 Dec 2026; that is a statement about the search, not a claim of priority. PR [#3808](https://github.com/cvxpy/cvxpy/pull/3808)
(21 Dec 2026, by another contributor) reports a different silent wrong answer: `cp.diag` of a vector in geometric (DGP) programs.

## Install and use

    uv sync
    uv run pytest                                                          # about a minute
    uv run python -m cvxpin fuzz --out runs/a --cases 2000 --workers 2      # seeds 1..2000
    uv run python -m cvxpin report runs/a                                  # failure classes, each with a small script
    uv run python -m cvxpin replay tests/data/diag_chain.json              # one recipe (a file or a seed)
    uv run python -m cvxpin shrink tests/data/diag_chain.json              # make it small, print the script
    uv run python -m cvxpin replay tests/data/diag_chain.json --patch diag # the same with the repair, in memory

The `CPP` route is off by default: it is deprecated native code and can end the process. Turn it on with `--routes default,SCIPY,COO,CPP`.

## Evaluation

Seeds and sizes were fixed before the run. The raw data come from commit `a7c0039` on one 2-core ARM server (Neoverse-N1, Linux, Python 3.12.3, CVXPY 1.10.0); generator, oracle, injected faults and runner are
unchanged since. Summary and report were made from the raw data with the code of this version. Results are in `results/`.

    python -m cvxpin eval mutants --out ev --workers 2 --cases 600 --seed0 500000000
    python -m cvxpin fuzz --out ev-clean   --cases 60000 --seed0 200000000 --workers 2 --upper-tri
    python -m cvxpin fuzz --out ev-patched --cases 60000 --seed0 200000000 --workers 2 --upper-tri --patch diag
    python -m cvxpin eval summary --out ev --clean ev-clean --patched ev-patched
    python -m cvxpin report ev-clean

**Injected faults.** Each of the 52 entries of CVXPY's two canonicalization tables was scaled by 1.1, one at a time, for at most 600 cases. The generator
reached 33 of them, and all 33 were caught, on each of the three routes. The other 19 were never used, so they are **not tested** (`log_det`, `MatrixFrac`,
`PerspectiveAtom`, `von_neumann_entr`, the logic atoms and others; the list is in `results/summary.json`). Read this as a check that the oracle
works, not as a detection rate: a factor of 1.1 is an easy fault, and each one was caught by the first case that used the rule, so the number
of cases (median 18) measures how often the generator reaches a rule, not how sharp the oracle is.

**Real faults.** 60,000 cases, 369,956 solves in 27 minutes; no crash, and 7 cases whose optimum differs from NumPy's:

- 1 is the diag fault (seed 200036449): 2.0432 instead of 2.1374 on the SCIPY and COO routes, right on the default route. 4 more cases raise an exception because
  of the same fault, 3 of them on the default route too. (These 4 were counted with a summary line added after the run had been looked at.) So the generator meets this fault
  **rarely**: 5 of the 1,274 cases that contain `diag`, 1 of them silent.
- 6 contain `upper_tri`, which is why it is only generated on request. CVXPY declares it `(n, 1)` while its `.value` is `(n,)`, the open issue #3558. The solver
  answers for the declared column and the NumPy side reads the vector; with the result flattened by hand all six agree (`tests/test_triage.py`). So this is that known
  disagreement about the shape, not a wrong solve, and not a finding of this project.

1,766 cases have some hard failure, nearly all of them exceptions; 1,606 carry a label of the known ones listed below. Classes that match nothing known carry "no label" in
`results/report-clean.md`. They were not looked into, and nothing is claimed about them.

**The same cases with the repair.** 60,000 cases, 369,978 solves, no crash. The recorded failures differ from the first run in exactly 5 cases, the 5 above: all of them are
now solved without any failure. The 6 `upper_tri` cases still differ, as expected, since the repair does not touch them. `eval summary` counts all this; compare
`results/failures-clean.jsonl` with `results/failures-patched.jsonl`, one line for each failing case.

**Would something simpler have noticed?** With 7 cases this says little, so here are the cases and no percentages. Comparing `.value` with NumPy, without solving, notices the
6 `upper_tri` cases and misses the diag one. Comparing the routes with each other notices the diag case, because the default route was right there, and misses the other
6. Comparing `Problem.value` with the solver's own optimum notices the diag case and 2 of the 6. So each of these 7 would have been noticed by one of the three
simpler checks, and none of the three notices all of them. The list is under `wrong_optima` (the tool's name for any optimum that differs) in `results/summary.json`.

## Failures that were already known

The report labels possible matches instead of hiding them: 1-D `broadcast_to` on the default route (PR #3767), `keepdims` on a 1-D norm (issue #3700, PR #3617),
the `.value` of `upper_tri` (issue #3558, PR #3561), numeric methods on sparse values (PR #3614). The fuzzer reached them by itself, but they are not
findings of this project.

## Limits

- Only the operations in `cvxpin/ops.py`; small dense problems, up to 60 entries, plus sparse constants.
- One solver (CLARABEL), tolerance 1e-3. `optimal_inaccurate` is counted apart and is not treated as a fault.
- Pinning `X` says nothing about dual values, infeasible or unbounded problems, or how a fault shows when `X` is free.
- `xexp` is generated but never solved: CVXPY cannot prove its argument nonnegative, so it is not DCP. A test pins this.
- Failure classes, labels and the suspicion ranking are heuristics. Only the shrunk representative of a class is rerun with the diag repair.
- For a concave expression in the objective, some routes report the optimum with the opposite sign; the oracle accepts either sign there. The second form
  has no such freedom.

## Prior art

CVXPY has property tests with hypothesis (`test_fuzz_reshape.py`, `test_shape.py`, `test_expressions.py`); in a limited search no solve-level
differential test was found there. Fuzzing of modelling tools has been studied before, for example for constraint modellers such as CPMpy
([LIPIcs.CP.2024.29](https://doi.org/10.4230/LIPIcs.CP.2024.29)).

## License

Apache 2.0, the license of CVXPY.
