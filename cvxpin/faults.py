"""Two switches that change CVXPY in memory, never on disk: the proposed repair of the diag fault, and deliberate faults for the evaluation."""


def patch_diag():
    """lin_utils.diag_mat declares the result (m, 1) while the atom, and NumPy, say (m,). Declare (m,)."""
    from cvxpy.lin_ops import lin_op, lin_utils
    old = lin_utils.diag_mat
    if getattr(old, "patched", False):
        return

    def diag_mat(*a, **kw):
        op = old(*a, **kw)
        if len(op.shape) != 2 or op.shape[1] != 1:
            raise RuntimeError(f"the diag patch does not apply to this CVXPY: shape is already {op.shape}")
        return lin_op.LinOp(op.type, (op.shape[0],), op.args, op.data)
    diag_mat.patched = True
    lin_utils.diag_mat = diag_mat


def apply(name):
    if name == "diag":
        patch_diag()
    elif name:
        raise SystemExit(f"unknown patch {name!r}")


def canonicalizers():
    """Every (table name, atom) whose compilation rule can be corrupted."""
    from cvxpy.reductions.dcp2cone.canonicalizers import CANON_METHODS
    from cvxpy.reductions.dcp2cone.canonicalizers.quad import QUAD_CANON_METHODS
    return {"cone": CANON_METHODS, "quad": QUAD_CANON_METHODS}


class Injected:
    """Scale the result of one compilation rule by 1.1 and count how often the rule was used."""

    def __init__(self, table, atom_name):
        self.table = canonicalizers()[table]
        self.key = next(k for k in self.table if k.__name__ == atom_name)
        self.calls = 0

    def __enter__(self):
        self.old = old = self.table[self.key]

        def wrong(*a, **kw):
            expr, constraints = old(*a, **kw)
            self.calls += 1
            return 1.1 * expr, constraints
        self.table[self.key] = wrong
        return self

    def __exit__(self, *_):
        self.table[self.key] = self.old
