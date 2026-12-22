"""The seven cases with which the first version of the fuzzer (history/pin4.py, kept word for word) found the diag fault.

They were found on the CPP, SCIPY and COO routes. Here they run on the default route and on SCIPY, before and after the repair."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CODE = """
import json, sys
sys.path.insert(0, 'history')
if sys.argv[1] == 'diag':
    from cvxpin import faults; faults.apply('diag')
import pin4
pin4.BACK = [None, 'SCIPY']
class Sink:
    lines = []
    def write(self, s): self.lines.append(json.loads(s))
    def flush(self): pass
out = {}
for c in json.load(open('history/provenance.json')):
    s, f, st = c['seed'], Sink(), {}
    f.lines = []
    pin4.run(s, c['params'], f, st)
    out[s] = {'recipe': pin4.case(s, c['params'])[4], 'kinds': [k for k in st if k.startswith('P ')], 'details': [l['detail'] for l in f.lines]}
print(json.dumps(out))
"""


def replay(patch):
    p = subprocess.run([sys.executable, "-c", CODE, patch], cwd=ROOT, env={**os.environ, "SPARSE": "1", "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def test_original_findings_replay_and_the_repair_silences_them():
    seeds = {str(c["seed"]): c for c in json.loads((ROOT / "history" / "provenance.json").read_text())}
    before, after = replay("none"), replay("diag")
    wrong = 0
    for s, c in seeds.items():
        assert before[s]["recipe"] == c["recipe"]
        assert after[s]["kinds"] == []
        optimum = [d for d, k in zip(before[s]["details"], before[s]["kinds"]) if "optimum" in k]
        if optimum:
            wrong += 1
            got, want = map(float, optimum[0].split(" want "))
            assert got == pytest.approx(c["solver_optimum"], rel=1e-4) and want == pytest.approx(c["true_optimum"], rel=1e-9)
        else:
            assert before[s]["kinds"] and all("raise ValueError" in k for k in before[s]["kinds"])
    assert len(seeds) == 7 and wrong == 6
