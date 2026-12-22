"""Failures the CVXPY tracker already has (searched on 22 Dec 2026). They are labelled in the report, not hidden."""
from .recipe import ops_of

SPARSE = {"sparse_mul", "sparse_left"}

RULES = [
    ("broadcast_to 1-D on the default route: PR #3767", lambda f, r: "convert_broadcast" in (f.get("frame") or "")),
    ("axis with keepdims on a 1-D norm: issue #3700, PR #3617", lambda f, r: f.get("exc") == "AssertionError" and "pnorm_canon" in (f.get("frame") or "")),
    ("upper_tri .value: issue #3558, PR #3561", lambda f, r: f["kind"].startswith(("value", "shape")) and "upper_tri" in ops_of(r)),
    ("numeric methods on sparse values: PR #3614", lambda f, r: bool(SPARSE & set(ops_of(r))) and (f["kind"].startswith("value") or (f.get("frame") or "").endswith(":numeric"))),
]


def label(fail, rec):
    for text, test in RULES:
        if rec is not None and test(fail, rec):
            return text
    return None
